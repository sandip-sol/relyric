import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

from filelock import Timeout
from pydantic import ValidationError

from . import __version__
from .config import Settings
from .errors import ReLyricError
from .ingest import check_tools, run
from .providers import package_version


def output(data, stream=None):
    print(json.dumps(data, indent=2, default=str, ensure_ascii=False), file=stream or sys.stdout)


def doctor(settings: Settings) -> dict:
    binaries = {}
    for name in ("ffmpeg", "ffprobe"):
        binaries[name] = (
            run([name, "-version"], 10).stdout.splitlines()[0]
            if shutil.which(name)
            else "unavailable; install and add to PATH"
        )
    return {
        "relyric": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "binaries": binaries,
        "packages": {
            n: package_version(n)
            for n in (
                "numpy",
                "scipy",
                "soundfile",
                "librosa",
                "pydantic",
                "torch",
                "demucs",
                "openai-whisper",
            )
        },
        "device": settings.device,
        "workspace": str(settings.workspace.resolve()),
        "capabilities": {
            "supplied_stems": True,
            "dsp_analysis": True,
            "demucs": "Local checkpoint + scientific-use declaration required",
            "transcription": "Manual JSON or optional local Whisper",
            "sections": "Contrast heuristic; neutral labels, musician review required",
            "downbeats": "Manual review only; no verified estimator",
            "human_review_and_benchmark": True,
            "lyrics_generation": False,
            "singing": False,
            "web_studio": False,
        },
        "ffmpeg_ready": all(shutil.which(n) is not None for n in ("ffmpeg", "ffprobe")),
    }


def parser():
    root = argparse.ArgumentParser(prog="relyric", description="ReLyric local audio intelligence")
    root.add_argument("--version", action="version", version=__version__)
    root.add_argument("--config", type=Path)
    root.add_argument("--workspace", type=Path)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check dependencies and real capabilities")
    fixture = commands.add_parser("fixture", help="Generate DSP tones (not singing)")
    fixture.add_argument("--output", type=Path, default=Path("workspace/fixtures/synthetic"))
    analyze = commands.add_parser("analyze", help="Ingest, separate and analyze authorised audio")
    analyze.add_argument("input", type=Path)
    analyze.add_argument("--project-id", required=True)
    analyze.add_argument("--rights-manifest", type=Path, required=True)
    analyze.add_argument("--instrumental", type=Path)
    analyze.add_argument("--vocals", type=Path)
    analyze.add_argument("--checkpoint", type=Path, help="Official local htdemucs checkpoint")
    analyze.add_argument(
        "--scientific-use",
        action="store_true",
        help="Declare scientific model validation only; not commercial use",
    )
    analyze.add_argument("--whisper-checkpoint", type=Path)
    analyze.add_argument(
        "--transcript", type=Path, help="JSON array of timestamped corrected segments"
    )
    analyze.add_argument("--language", help="Language hint, e.g. en; no automatic language claim")
    analyze.add_argument("--lyrics", type=Path, help="Optional untimed UTF-8 lyrics text")
    template = commands.add_parser("review-template", help="Write a human annotation draft")
    template.add_argument("project_id")
    review = commands.add_parser("review-import", help="Import reviewed annotations")
    review.add_argument("project_id")
    review.add_argument(
        "--annotations",
        default="analysis/review-draft.json",
        help="Project-relative JSON path (default: %(default)s)",
    )
    bench = commands.add_parser("benchmark", help="Score estimates against reviewed references")
    bench.add_argument("project_id")
    bench.add_argument("--reference-vocals", type=Path, help="Independent clean vocal recording")
    bench.add_argument("--reference-instrumental", type=Path)
    bench.add_argument("--reference-rights", type=Path)
    status = commands.add_parser("status", help="Show persisted project/job state")
    status.add_argument("project_id")
    delete = commands.add_parser("delete", help="Delete a local project's private artifacts")
    delete.add_argument("project_id")
    delete.add_argument("--confirm", required=True, help="Repeat the exact project ID")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        settings = Settings.load(args.config, args.workspace)
        if args.command == "doctor":
            report = doctor(settings)
            output(report)
            return 0 if report["ffmpeg_ready"] else 1
        if args.command == "fixture":
            from .fixtures import make_fixture

            output(make_fixture(args.output))
        elif args.command == "analyze":
            from .pipeline import analyze

            check_tools()
            result = analyze(
                args.input,
                args.project_id,
                args.rights_manifest,
                settings,
                args.instrumental,
                args.vocals,
                args.checkpoint,
                args.scientific_use,
                args.whisper_checkpoint,
                args.transcript,
                args.language,
                args.lyrics,
                emit=lambda event: print(json.dumps(event), file=sys.stderr),
            )
            output(
                {
                    "project_id": result.project_id,
                    "manifest": str(
                        settings.workspace / "projects" / args.project_id / "manifest.json"
                    ),
                    "state": "succeeded",
                    "analysis": result.artifacts["analysis"].storage_key,
                    "notice": "Processing success is not musical-quality or release approval",
                }
            )
        elif args.command == "review-template":
            from .review import make_review_template

            output(make_review_template(settings, args.project_id))
        elif args.command == "review-import":
            from .review import import_review

            output(import_review(settings, args.project_id, args.annotations))
        elif args.command == "benchmark":
            from .review import benchmark

            output(
                benchmark(
                    settings,
                    args.project_id,
                    args.reference_vocals,
                    args.reference_instrumental,
                    args.reference_rights,
                )
            )
        elif args.command == "status":
            from .pipeline import read_project

            output(read_project(settings, args.project_id).model_dump(mode="json"))
        elif args.command == "delete":
            from .pipeline import delete_project

            if args.confirm != args.project_id:
                raise ReLyricError("CONFIRMATION_REQUIRED", "--confirm must equal the project ID")
            delete_project(settings, args.project_id)
            output({"deleted": args.project_id})
        return 0
    except ReLyricError as exc:
        output({"error": exc.as_dict()}, sys.stderr)
        return 1
    except (ValidationError, ValueError) as exc:
        # Pydantic's full message can echo private input; expose fields/types only.
        details = (
            [{"field": ".".join(map(str, e["loc"])), "type": e["type"]} for e in exc.errors()]
            if isinstance(exc, ValidationError)
            else []
        )
        output(
            {
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Invalid configuration or JSON",
                    "details": details,
                }
            },
            sys.stderr,
        )
        return 1
    except Timeout:
        output({"error": {"code": "PROJECT_BUSY", "message": "Project is in use"}}, sys.stderr)
        return 1
    except OSError as exc:
        output({"error": {"code": "IO_ERROR", "message": type(exc).__name__}}, sys.stderr)
        return 1
    except KeyboardInterrupt:
        output(
            {"error": {"code": "CANCELLED", "message": "Interrupted; completed stages retained"}},
            sys.stderr,
        )
        return 130
    except Exception as exc:
        output({"error": {"code": "INTERNAL_ERROR", "message": type(exc).__name__}}, sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
