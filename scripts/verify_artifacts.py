"""Verify actual project artifacts; emit metrics without publishing lyrics/audio."""

import argparse
import json
from pathlib import Path

from relyric.contracts import MusicAnalysis, ProjectManifest
from relyric.ingest import inspect_audio
from relyric.storage import atomic_json, safe_path, sha256


def verify(root: Path) -> dict:
    manifest = ProjectManifest.model_validate_json((root / "manifest.json").read_text())
    analysis = MusicAnalysis.model_validate_json((root / "analysis/analysis.json").read_text())
    checksums = {
        name: sha256(safe_path(root, entry.storage_key)) == entry.sha256
        for name, entry in manifest.artifacts.items()
    }
    audio = {
        name: inspect_audio(root / "stems" / f"{name}.wav", allow_silent=True)
        for name in ("instrumental", "vocals")
    }
    assert all(checksums.values()), "Artifact checksum mismatch"
    assert all(
        info["frames"] == round(manifest.duration * manifest.sample_rate) for info in audio.values()
    ), "Duration mismatch"
    assert all(info["samples_at_or_above_full_scale"] == 0 for info in audio.values()), "Clipping"
    assert manifest.input_sha256 == sha256(root / "source/original.asset"), "Input changed"
    scored = manifest.artifacts.get("benchmark")
    benchmark = (
        json.loads(safe_path(root, scored.storage_key).read_text())
        if scored
        else {"listening": None, "metrics": {}, "separation": None, "not_measured": "all"}
    )
    return {
        "project_id": manifest.project_id,
        "engineering_checks": "PASS",
        "duration": manifest.duration,
        "sample_rate": manifest.sample_rate,
        "channels": manifest.channels,
        "input_sha256": manifest.input_sha256,
        "artifact_hashes": {name: entry.sha256 for name, entry in manifest.artifacts.items()},
        "checksum_verified": checksums,
        "audio": audio,
        "bpm": analysis.bpm.model_dump(mode="json"),
        "key": analysis.key.model_dump(mode="json"),
        "transcription_segment_count": len(analysis.transcription or []),
        "pitch_point_count": len(analysis.pitch_contour),
        "phrase_count": len(analysis.vocal_phrases),
        "unavailable": analysis.unavailable,
        "stage_seconds": {
            key: value for key, value in manifest.provenance.items() if key.endswith("_seconds")
        },
        "section_count": len(analysis.sections),
        "residual_vocals_estimate": manifest.provenance["separation"].get("residual_vocals"),
        "listening_review": benchmark["listening"] or "NOT RUN — requires human reviewer",
        "annotation_scores": benchmark["metrics"],
        "reference_separation_scores": benchmark["separation"],
        "not_measured": benchmark["not_measured"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"schema_version": "1.0", "projects": [verify(root) for root in args.projects]}
    if args.output:
        atomic_json(args.output, report)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
