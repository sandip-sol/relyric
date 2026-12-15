import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from filelock import FileLock, Timeout

from . import __version__
from .analysis import analyze_music
from .config import Settings
from .contracts import (
    Job,
    MusicAnalysis,
    ProjectManifest,
    RightsManifest,
    TranscriptionSegment,
    now,
)
from .errors import ReLyricError
from .evaluation import residual_vocals
from .ingest import decode, validate_file
from .providers import DemucsResearch, LocalWhisper, SuppliedStems, package_version
from .rights import require_processing
from .storage import artifact, atomic_json, config_hash, preserve, project_dir, safe_path, sha256

MAX_LYRICS_BYTES = 256 * 1024


def analyze(
    input_path: Path,
    project_id: str,
    rights_path: Path,
    settings: Settings,
    instrumental: Path | None = None,
    vocals: Path | None = None,
    checkpoint: Path | None = None,
    scientific_use: bool = False,
    whisper_checkpoint: Path | None = None,
    transcript: Path | None = None,
    language: str | None = None,
    lyrics: Path | None = None,
    emit=lambda event: None,
) -> ProjectManifest:
    if (instrumental is None) != (vocals is None):
        raise ReLyricError("STEMS_REQUIRED", "Supply both --instrumental and --vocals")
    if instrumental and checkpoint:
        raise ReLyricError("INVALID_OPTIONS", "Choose supplied stems or Demucs, not both")
    if transcript and whisper_checkpoint:
        raise ReLyricError("INVALID_OPTIONS", "Choose imported transcript or Whisper, not both")
    root = project_dir(settings.workspace, project_id)
    sources = {"original": input_path}
    if instrumental:
        sources.update(instrumental=instrumental, vocals=vocals)
    for path in sources.values():
        validate_file(path, settings)
    rights = RightsManifest.model_validate_json(rights_path.read_text())
    hashes = {name: sha256(path) for name, path in sources.items()}
    require_processing(rights, list(hashes.values()))
    if not instrumental and "separation" not in rights.allowed_modifications:
        raise ReLyricError("RIGHTS_REQUIRED", "Rights must allow separation")
    if lyrics:
        check_lyrics(lyrics)
    options = {
        **settings.model_dump(mode="json", exclude={"workspace"}),
        "sources": hashes,
        "provider": "supplied" if instrumental else "demucs",
        "checkpoint": sha256(checkpoint) if checkpoint and checkpoint.is_file() else None,
        "whisper": sha256(whisper_checkpoint)
        if whisper_checkpoint and whisper_checkpoint.is_file()
        else None,
        "transcript": sha256(transcript) if transcript else None,
        "lyrics": sha256(lyrics) if lyrics else None,
        "language": language,
        "scientific_use": scientific_use,
        "engine": __version__,
        "versions": {
            n: package_version(n)
            for n in ("numpy", "librosa", "scipy", "soundfile", "demucs", "torch", "openai-whisper")
        },
    }
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with FileLock(safe_path(root, ".lock"), timeout=0):
            return _run(
                root,
                project_id,
                sources,
                hashes,
                rights,
                settings,
                options,
                checkpoint,
                whisper_checkpoint,
                transcript,
                lyrics,
                emit,
            )
    except Timeout as exc:
        raise ReLyricError("PROJECT_BUSY", "Another process is using this project") from exc


def fit_segments(segments: list[dict], duration: float) -> tuple[list[dict], int]:
    """Whisper pads its window, so its final timestamps can overrun the real recording."""
    fitted = [{**s, "end": min(s["end"], duration)} for s in segments if s["start"] < duration]
    return fitted, sum(s["end"] > duration for s in segments)


def check_lyrics(path: Path):
    """Supplied lyrics are stored as data only; they are never executed or interpreted."""
    with path.open("rb") as handle:
        raw = handle.read(MAX_LYRICS_BYTES + 1)
    if len(raw) > MAX_LYRICS_BYTES:
        raise ReLyricError("SIZE_LIMIT", "Supplied lyrics exceed 256 KiB")
    try:
        if not raw.decode("utf-8").strip():
            raise ReLyricError("INVALID_LYRICS", "Supplied lyrics are blank")
    except UnicodeDecodeError as exc:
        raise ReLyricError("INVALID_LYRICS", "Supplied lyrics must be UTF-8 text") from exc


def _run(
    root,
    project_id,
    sources,
    hashes,
    rights,
    settings,
    options,
    checkpoint,
    whisper_checkpoint,
    transcript,
    lyrics,
    emit,
):
    manifest_path = safe_path(root, "manifest.json")
    if manifest_path.exists():
        manifest = ProjectManifest.model_validate_json(manifest_path.read_text())
        if manifest.input_sha256 != hashes["original"] or manifest.settings != options:
            raise ReLyricError("PROJECT_CONFLICT", "Inputs/settings changed; use a new project ID")
        for item in manifest.artifacts.values():
            path = safe_path(root, item.storage_key)
            if not path.is_file() or sha256(path) != item.sha256:
                raise ReLyricError(
                    "INTEGRITY_ERROR", f"Artifact failed checksum: {item.storage_key}"
                )
        manifest.rights = rights  # Revalidate current permission on every resume.
        manifest.owner = rights.owner
    else:
        manifest = ProjectManifest(
            project_id=project_id,
            input_sha256=hashes["original"],
            original_source=sources["original"].name,
            owner=rights.owner,
            rights_status="approved for private analysis",
            rights=rights,
            language=options["language"],
            settings=options,
        )
    for directory in ("source", "stems", "analysis", "lyrics", "melody", "vocals", "mixes", "jobs"):
        safe_path(root, directory).mkdir(exist_ok=True)

    def save():
        manifest.updated_at = now()
        atomic_json(manifest_path, manifest.model_dump(mode="json"))

    def stage(name, task):
        old = manifest.stages.get(name)
        if old and old.state == "succeeded":
            emit({"stage": name, "state": "cached", "progress": 1})
            return
        if old and old.state in ("queued", "running"):
            old.state = "failed"
            old.error = {"code": "INTERRUPTED", "message": "Recovered abandoned local attempt"}
            old.updated_at = now()
            atomic_json(safe_path(root, f"jobs/{old.job_id}.json"), old.model_dump(mode="json"))
        job = Job(
            job_id=str(uuid.uuid4()),
            stage=name,
            state="running",
            progress=0,
            attempt=old.attempt + 1 if old else 1,
            input_config_hash=config_hash(options),
            versions=options["versions"],
            dependency_ids=[j.job_id for j in manifest.stages.values() if j.state == "succeeded"],
        )
        manifest.stages[name] = job
        save()
        job_path = safe_path(root, f"jobs/{job.job_id}.json")
        atomic_json(job_path, job.model_dump(mode="json"))
        emit({"stage": name, "state": "running", "attempt": job.attempt, "progress": 0})
        started = time.monotonic()
        try:
            task()
            job.state, job.progress = "succeeded", 1
        except KeyboardInterrupt:
            job.state = "cancelled"
            job.error = {"code": "CANCELLED", "message": "Interrupted by user"}
            raise
        except Exception as exc:
            job.state = "failed"
            job.error = (
                exc.as_dict()
                if isinstance(exc, ReLyricError)
                else {"code": "STAGE_FAILED", "message": f"{name}: {type(exc).__name__}"}
            )
            raise
        finally:
            job.updated_at = now()
            manifest.provenance[f"{name}_seconds"] = round(time.monotonic() - started, 3)
            atomic_json(job_path, job.model_dump(mode="json"))
            save()
            emit({"stage": name, "state": job.state, "progress": job.progress, "error": job.error})

    def ingest():
        for name, path in sources.items():
            target = safe_path(root, f"source/{name}.asset")
            preserve(path, target, hashes[name])
            manifest.artifacts[f"source_{name}"] = artifact(root, target, "ingest")
        working = safe_path(root, "source/working.wav")
        metadata, info = decode(safe_path(root, "source/original.asset"), working, settings)
        manifest.original_metadata = metadata
        manifest.sample_rate, manifest.channels = info["sample_rate"], info["channels"]
        manifest.duration = info["duration"]
        manifest.provenance["working_audio"] = info
        manifest.provenance["conversion"] = "Float32 PCM; configured rate; channels retained"
        manifest.artifacts["working"] = artifact(root, working, "ingest")

    def separation():
        provider = (
            SuppliedStems(
                safe_path(root, "source/instrumental.asset"), safe_path(root, "source/vocals.asset")
            )
            if "instrumental" in sources
            else DemucsResearch(checkpoint, options["scientific_use"])
        )
        with tempfile.TemporaryDirectory(prefix=".stems-", dir=root) as temp:
            report = provider.separate(
                safe_path(root, "source/working.wav"),
                Path(temp),
                manifest.provenance["working_audio"],
                settings,
            )
            for name in ("instrumental", "vocals"):
                destination = safe_path(root, f"stems/{name}.wav")
                if destination.exists():
                    # An interrupted stage may have published one stem. Identical
                    # regenerated bytes are reusable; never silently overwrite.
                    if sha256(destination) != sha256(Path(temp) / f"{name}.wav"):
                        raise ReLyricError("INTEGRITY_ERROR", "Incomplete stem output differs")
                else:
                    os.replace(Path(temp) / f"{name}.wav", destination)
                manifest.artifacts[name] = artifact(root, destination, "separation")
        report["residual_vocals"] = residual_vocals(
            safe_path(root, "stems/instrumental.wav"), safe_path(root, "stems/vocals.wav")
        )
        report["residual_reason"] = report["residual_vocals"]["reason"]
        manifest.provenance["separation"] = report

    def analysis():
        result = analyze_music(
            safe_path(root, "stems/instrumental.wav"),
            safe_path(root, "stems/vocals.wav"),
            manifest.sample_rate,
        )
        target = safe_path(root, "analysis/dsp.json")
        atomic_json(target, result.model_dump(mode="json"))
        manifest.artifacts["dsp"] = artifact(root, target, "analysis")

    def transcription():
        result = MusicAnalysis.model_validate_json(safe_path(root, "analysis/dsp.json").read_text())
        if transcript:
            raw = json.loads(transcript.read_text())
            result.transcription = [TranscriptionSegment.model_validate(s) for s in raw]
            if any(not s.human_corrected for s in result.transcription):
                result.warnings.append("Imported transcript includes unreviewed segments")
            result.unavailable.pop("transcription", None)
            manifest.provenance["transcription"] = {
                "provider": "user-import",
                "sha256": options["transcript"],
            }
        elif whisper_checkpoint:
            with tempfile.TemporaryDirectory(prefix=".asr-", dir=root) as temp:
                report = LocalWhisper(whisper_checkpoint).transcribe(
                    safe_path(root, "stems/vocals.wav"), Path(temp), settings, options["language"]
                )
            segments, adjusted = fit_segments(report.pop("segments"), result.duration)
            result.transcription = [TranscriptionSegment.model_validate(s) for s in segments]
            if adjusted:
                report["warnings"].append(
                    f"{adjusted} ASR segment(s) ran past the recording and were trimmed or dropped"
                )
            result.unavailable.pop("transcription", None)
            result.warnings.extend(report["warnings"])
            manifest.provenance["transcription"] = report
        if lyrics:
            target = safe_path(root, "lyrics/supplied.txt")
            preserve(lyrics, target, options["lyrics"])
            manifest.artifacts["supplied_lyrics"] = artifact(root, target, "transcription")
            result.warnings.append("Supplied lyrics are untimed reference text, not a transcript")
        result = MusicAnalysis.model_validate(result.model_dump())
        target = safe_path(root, "analysis/analysis.json")
        atomic_json(target, result.model_dump(mode="json"))
        manifest.artifacts["analysis"] = artifact(root, target, "transcription")

    stage("ingest", ingest)
    stage("separation", separation)
    stage("analysis", analysis)
    stage("transcription", transcription)
    # Verify sources and Music Lock again before returning success.
    for item in manifest.artifacts.values():
        if sha256(safe_path(root, item.storage_key)) != item.sha256:
            raise ReLyricError("INTEGRITY_ERROR", "Artifact changed during processing")
    save()
    return manifest


def read_project(settings: Settings, project_id: str) -> ProjectManifest:
    root = project_dir(settings.workspace, project_id)
    path = safe_path(root, "manifest.json")
    if not path.is_file():
        raise ReLyricError("PROJECT_MISSING", "Project does not exist")
    return ProjectManifest.model_validate_json(path.read_text())


def delete_project(settings: Settings, project_id: str):
    root = project_dir(settings.workspace, project_id)
    if not root.is_dir():
        raise ReLyricError("PROJECT_MISSING", "Project does not exist")
    with FileLock(safe_path(root, ".lock"), timeout=0):
        # Windows cannot remove a held lock file. Move contents except the lock,
        # release it, then remove the empty project in this local-only command.
        for child in root.iterdir():
            if child.name == ".lock":
                continue
            safe_path(root, child.name)
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    (root / ".lock").unlink(missing_ok=True)
    root.rmdir()
