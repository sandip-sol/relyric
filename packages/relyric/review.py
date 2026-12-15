"""Local, versioned human annotations; automated estimates are never answer keys."""

import json
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Literal

import soundfile as sf
from filelock import FileLock
from pydantic import Field, model_validator

from . import evaluation as score
from .contracts import (
    Contract,
    Estimate,
    MusicAnalysis,
    RightsManifest,
    TimeRange,
    TranscriptionSegment,
    now,
)
from .errors import ReLyricError
from .ingest import align_stem, decode, validate_file
from .pipeline import read_project
from .rights import require_processing
from .storage import artifact, atomic_json, config_hash, project_dir, safe_path, sha256

ANNOTATION_FIELDS = (
    "bpm",
    "key",
    "beats",
    "downbeats",
    "sections",
    "chords",
    "vocal_phrases",
    "transcription",
)
MAX_JSON_BYTES = 4 * 1024 * 1024


class ListeningReview(Contract):
    reviewed_on: date
    singer_in_instrumental: Literal["none", "faint", "obvious"]
    instrumental_quality: Literal["clean", "slightly damaged", "badly damaged"]
    vocal_clarity: Literal["clear", "partly clear", "unclear"]


class AnalysisReview(Contract):
    input_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    analysis_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    basis: Literal["draft", "human", "synthetic_fixture"] = "draft"
    material_kind: Literal["real_singing", "synthetic_dsp", "unknown"] = "unknown"
    reviewer: str | None = Field(default=None, min_length=1, max_length=200)
    evidence: str | None = Field(default=None, min_length=1, max_length=4000)
    bpm: float | None = Field(default=None, gt=0, le=1000)
    key: str | None = Field(default=None, min_length=1, max_length=100)
    beats: list[float] | None = Field(default=None, max_length=10000)
    downbeats: list[float] | None = Field(default=None, max_length=10000)
    sections: list[TimeRange] | None = Field(default=None, max_length=10000)
    chords: list[TimeRange] | None = Field(default=None, max_length=10000)
    vocal_phrases: list[TimeRange] | None = Field(default=None, max_length=10000)
    transcription: list[TranscriptionSegment] | None = Field(default=None, max_length=10000)
    listening: ListeningReview | None = None

    @model_validator(mode="after")
    def provenance(self):
        if self.basis != "draft":
            if not self.reviewer or not self.reviewer.strip() or not self.evidence:
                raise ValueError("Reviewed annotations require reviewer and evidence")
            if not self.evidence.strip():
                raise ValueError("Evidence must not be blank")
            if not self.fields_present() and self.listening is None:
                raise ValueError("No reviewed fields supplied")
        if self.basis == "synthetic_fixture" and self.material_kind != "synthetic_dsp":
            raise ValueError("Synthetic references cannot establish real singing quality")
        if self.listening is not None and self.basis != "human":
            raise ValueError("Listening requires a human reviewer")
        if self.transcription is not None and any(
            not s.human_corrected or not s.text.strip() for s in self.transcription
        ):
            raise ValueError("Imported review transcript must be explicitly human corrected")
        return self

    def fields_present(self) -> list[str]:
        return [name for name in ANNOTATION_FIELDS if getattr(self, name) is not None]


def read_json(path: Path) -> dict:
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ReLyricError("SIZE_LIMIT", "Review/reference JSON exceeds 4 MiB")
    return json.loads(raw)


@contextmanager
def checked_project(settings, project_id):
    root = project_dir(settings.workspace, project_id)
    if not root.is_dir():
        raise ReLyricError("PROJECT_MISSING", "Project does not exist")
    with FileLock(safe_path(root, ".lock"), timeout=0):
        manifest = read_project(settings, project_id)
        if manifest.project_id != project_id:
            raise ReLyricError("INTEGRITY_ERROR", "Project identity differs from manifest")
        for item in manifest.artifacts.values():
            path = safe_path(root, item.storage_key)
            if not path.is_file() or sha256(path) != item.sha256:
                raise ReLyricError("INTEGRITY_ERROR", "Project artifact failed checksum")
        if "analysis" not in manifest.artifacts:
            raise ReLyricError("ANALYSIS_REQUIRED", "Finish analyze before reviewing")
        require_processing(manifest.rights, [manifest.input_sha256])
        # Checksum-verified local output; long recordings may exceed the import limit.
        analysis = MusicAnalysis.model_validate_json(
            safe_path(root, manifest.artifacts["analysis"].storage_key).read_text()
        )
        yield root, manifest, analysis


def store_document(root, manifest, name, document):
    """Content-addressed immutable history plus a current manifest pointer."""
    digest = config_hash(document)
    path = safe_path(root, f"analysis/{name}/{digest}.json")
    if path.exists():
        if json.loads(path.read_text()) != document:
            raise ReLyricError("INTEGRITY_ERROR", "Existing version differs")
    else:
        atomic_json(path, document)
    entry = artifact(root, path, "review" if name != "benchmark" else "benchmark")
    manifest.artifacts[f"{name}_{digest}"] = entry
    manifest.artifacts[name] = entry
    return entry


def save_manifest(root, manifest):
    manifest.updated_at = now()
    atomic_json(safe_path(root, "manifest.json"), manifest.model_dump(mode="json"))


def apply_review(analysis: MusicAnalysis, review: AnalysisReview) -> MusicAnalysis:
    data = analysis.model_dump(mode="json")
    for name in review.fields_present():
        value = getattr(review, name)
        if name in ("bpm", "key"):
            data[name] = Estimate(value=value, method=f"review:{review.basis}").model_dump()
        elif name in ("beats", "downbeats"):
            if any(t < 0 or t >= analysis.duration for t in value):
                raise ValueError("Reviewed event outside recording")
            if value != sorted(set(value)):
                raise ValueError("Reviewed events must be strictly increasing")
            data[name] = value
        else:
            ids = [item.id for item in value]
            if any(not identifier.strip() for identifier in ids) or len(ids) != len(set(ids)):
                raise ValueError("Reviewed ranges require unique nonempty IDs")
            if any(item.end > analysis.duration for item in value):
                raise ValueError("Reviewed range outside recording")
            if any(left.end > right.start for left, right in zip(value, value[1:], strict=False)):
                raise ValueError("Reviewed ranges must be ordered and nonoverlapping")
            if name in ("sections", "chords") and any(
                not item.label or not item.label.strip() for item in value
            ):
                raise ValueError("Sections/chords require labels")
            data[name] = [item.model_dump(mode="json") for item in value]
        data["unavailable"].pop(name, None)
    data["warnings"].append(
        "Reviewed fields: "
        + (", ".join(review.fields_present()) or "listening only")
        + ". Other fields retain their original uncertainty; raw analysis is preserved."
    )
    return MusicAnalysis.model_validate(data)


def current_review(root, manifest) -> AnalysisReview | None:
    entry = manifest.artifacts.get("review")
    if entry is None:
        return None
    review = AnalysisReview.model_validate_json(safe_path(root, entry.storage_key).read_text())
    if review.analysis_sha256 != manifest.artifacts["analysis"].sha256:
        raise ReLyricError("STALE_REVIEW", "Review refers to a different analysis")
    return review


def make_review_template(settings, project_id) -> dict:
    with checked_project(settings, project_id) as (root, manifest, analysis):
        draft = safe_path(root, "analysis/review-draft.json")
        checklist = safe_path(root, "analysis/review-checklist.md")
        if draft.exists() or checklist.exists():
            raise ReLyricError("REVIEW_EXISTS", "Review draft/checklist already exists; edit it")
        review = current_review(root, manifest)
        if review is None:
            # Do not prefill reference values with the estimator being evaluated.
            review = AnalysisReview(
                input_sha256=manifest.input_sha256,
                analysis_sha256=manifest.artifacts["analysis"].sha256,
            )
        atomic_json(draft, review.model_dump(mode="json"))
        suggestions = {name: analysis.model_dump(mode="json")[name] for name in ANNOTATION_FIELDS}
        checklist.write_text(
            "# Phase 1 review checklist\n\n"
            "Edit analysis/review-draft.json. All times are seconds from this input's start "
            "(not the full song if this input is an excerpt). Keep unknown fields null. "
            "An empty list explicitly asserts no events; it does not mean unknown. "
            "Each import replaces the current review, so keep earlier reviewed values in "
            "the draft when adding more.\n\n"
            "- Set basis to human, material_kind, reviewer and evidence only for an actual "
            "review. Do not copy estimates below into reference fields without checking.\n"
            "- Listen to source/working.wav and both stems. Record audible leakage, "
            "instrumental damage and vocal clarity in listening, with reviewed_on.\n"
            "- Check transcript words and line start/end times against vocals. Each "
            "corrected segment needs a unique id and human_corrected: true.\n"
            "- Have a musician check tempo/key, beat/downbeat times, sections, chords "
            "and vocal phrases. Section/chord ranges need labels; ranges cannot overlap.\n"
            "- For quantitative separation checks, obtain independently recorded, "
            "authorised clean stems on the same timeline. Separated estimates are not "
            "reference stems. Pass them to relyric benchmark with --reference-vocals, "
            "--reference-instrumental and --reference-rights.\n"
            "- Import with relyric review-import PROJECT --annotations "
            "analysis/review-draft.json, then run relyric benchmark PROJECT.\n\n"
            "## Automated suggestions — UNVERIFIED, not benchmark ground truth\n\n"
            "```json\n" + json.dumps(suggestions, indent=2, ensure_ascii=False) + "\n```\n",
            encoding="utf-8",
        )
        return {"draft": str(draft), "checklist": str(checklist)}


def import_review(settings, project_id, annotations: str) -> dict:
    with checked_project(settings, project_id) as (root, manifest, analysis):
        review = AnalysisReview.model_validate(read_json(safe_path(root, annotations)))
        if review.basis == "draft":
            raise ReLyricError("REVIEW_REQUIRED", "Drafts cannot be imported as reviewed evidence")
        if (
            review.input_sha256 != manifest.input_sha256
            or review.analysis_sha256 != manifest.artifacts["analysis"].sha256
        ):
            raise ReLyricError("STALE_REVIEW", "Review refers to different audio or analysis")
        curated = apply_review(analysis, review)
        entry = store_document(root, manifest, "review", review.model_dump(mode="json"))
        result = store_document(
            root, manifest, "reviewed_analysis", curated.model_dump(mode="json")
        )
        # A previous benchmark remains in history but is not current for this review.
        manifest.artifacts.pop("benchmark", None)
        save_manifest(root, manifest)
        return {
            "review": entry.storage_key,
            "reviewed_analysis": result.storage_key,
            "reviewed_fields": review.fields_present(),
            "listening_recorded": review.listening is not None,
        }


def annotation_metrics(analysis: MusicAnalysis, review: AnalysisReview) -> dict:
    """Score the preserved raw estimates against reviewed fields only."""
    metrics = {}
    if review.bpm is not None:
        metrics["bpm"] = score.tempo_metrics(analysis.bpm.value, review.bpm)
    if review.key is not None:
        metrics["key"] = score.key_metrics(analysis.key.value, review.key)
    for name in ("beats", "downbeats"):
        reference, estimate = getattr(review, name), getattr(analysis, name)
        if reference is None:
            continue
        metrics[name] = (
            {"f1": None, "reason": analysis.unavailable.get(name, "No estimate")}
            if estimate is None
            else score.event_metrics(estimate, reference, 0.07)
        )
    if review.sections is not None:
        metrics["sections"] = (
            {
                # The first start is not a detected boundary.
                "boundaries": score.event_metrics(
                    [s.start for s in analysis.sections[1:]],
                    [s.start for s in review.sections[1:]],
                    3.0,
                ),
                "note": "Boundary times only; neutral labels are not compared with names",
            }
            if analysis.sections
            else {"boundaries": None, "reason": analysis.unavailable.get("sections", "None")}
        )
    if review.chords is not None:
        metrics["chords"] = score.chord_metrics(analysis.chords, review.chords)
    if review.vocal_phrases is not None:
        metrics["vocal_phrases"] = score.activity_metrics(
            analysis.vocal_phrases, review.vocal_phrases
        )
    if review.transcription is not None:
        metrics["transcription"] = (
            {"wer": None, "reason": analysis.unavailable.get("transcription", "No transcript")}
            if analysis.transcription is None
            else score.word_error_rate(
                " ".join(s.text for s in analysis.transcription),
                " ".join(s.text for s in review.transcription),
            )
        )
    return metrics


def reference_separation(settings, root, manifest, references: dict, rights_path: Path) -> dict:
    if not manifest.provenance.get("separation", {}).get("estimated"):
        raise ReLyricError(
            "SEPARATION_NOT_ESTIMATED", "This project used supplied stems; nothing was separated"
        )
    for path in references.values():
        validate_file(path, settings)
    hashes = {name: sha256(path) for name, path in references.items()}
    if set(hashes.values()) & {manifest.artifacts[name].sha256 for name in references}:
        raise ReLyricError("REFERENCE_NOT_INDEPENDENT", "References are this project's own stems")
    rights = RightsManifest.model_validate(read_json(rights_path))
    require_processing(rights, list(hashes.values()))
    mixture, rate = sf.read(safe_path(root, "source/working.wav"), always_2d=True)
    clean = {}
    with tempfile.TemporaryDirectory(prefix=".reference-", dir=root) as temp:
        for name, source in references.items():
            target = Path(temp) / f"{name}.wav"
            decode(source, target, settings)
            align_stem(target, len(mixture), mixture.shape[1], rate)
            clean[name] = sf.read(target, always_2d=True)[0]
    total = clean["vocals"] + clean["instrumental"]
    consistency = score.db((total**2).sum(), ((mixture - total) ** 2).sum())
    if consistency < 10:
        raise ReLyricError(
            "REFERENCE_MISMATCH", "Reference stems do not add up to this recording; check timing"
        )
    estimates = {
        name: sf.read(safe_path(root, manifest.artifacts[name].storage_key), always_2d=True)[0]
        for name in clean
    }
    return {
        "provider": manifest.provenance["separation"]["provider"],
        "references_sum_to_mixture_db": consistency,
        "reference_sha256": hashes,
        "reference_source": rights.source,
        **score.separation_metrics(estimates, clean, mixture, rate),
    }


def benchmark(
    settings,
    project_id,
    reference_vocals: Path | None = None,
    reference_instrumental: Path | None = None,
    reference_rights: Path | None = None,
) -> dict:
    references = {"vocals": reference_vocals, "instrumental": reference_instrumental}
    supplied = [*references.values(), reference_rights]
    if any(supplied) and not all(supplied):
        raise ReLyricError(
            "REFERENCES_REQUIRED", "Supply both reference stems and their rights manifest"
        )
    with checked_project(settings, project_id) as (root, manifest, analysis):
        review = current_review(root, manifest)
        lyrics = manifest.artifacts.get("supplied_lyrics")
        if review is None and lyrics is None and not any(supplied):
            raise ReLyricError("REVIEW_REQUIRED", "Import a review or supply reference stems")
        metrics = annotation_metrics(analysis, review) if review else {}
        if lyrics and analysis.transcription is not None:
            metrics["transcription_vs_supplied_lyrics"] = score.word_error_rate(
                " ".join(s.text for s in analysis.transcription),
                safe_path(root, lyrics.storage_key).read_text(encoding="utf-8"),
            )
        separation = (
            reference_separation(settings, root, manifest, references, reference_rights)
            if all(supplied)
            else None
        )
        unmeasured = {
            name: "No reviewed annotation" for name in ANNOTATION_FIELDS if name not in metrics
        }
        if separation is None:
            unmeasured["separation"] = "No independent clean reference stems supplied"
        if review is None or review.listening is None:
            unmeasured["listening"] = "No human listening review imported"
        report = {
            "schema_version": "1.0",
            "project_id": project_id,
            "input_sha256": manifest.input_sha256,
            "analysis_sha256": manifest.artifacts["analysis"].sha256,
            "review_sha256": manifest.artifacts["review"].sha256 if review else None,
            "basis": review.basis if review else None,
            "material_kind": review.material_kind if review else "unknown",
            "metrics": metrics,
            "separation": separation,
            "residual_vocals_estimate": manifest.provenance["separation"]["residual_vocals"],
            "listening": review.listening.model_dump(mode="json")
            if review and review.listening
            else None,
            "not_measured": unmeasured,
            "notice": "Scores apply to this recording and reference only",
        }
        entry = store_document(root, manifest, "benchmark", report)
        save_manifest(root, manifest)
        return {"benchmark": entry.storage_key, **report}
