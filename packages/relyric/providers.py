import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol

from .config import Settings
from .errors import ReLyricError
from .ingest import align_stem, decode
from .storage import sha256


class SeparationProvider(Protocol):
    def separate(self, working: Path, output: Path, info: dict, settings: Settings) -> dict: ...


class SuppliedStems:
    def __init__(self, instrumental: Path, vocals: Path):
        self.instrumental, self.vocals = instrumental, vocals

    def separate(self, working: Path, output: Path, info: dict, settings: Settings) -> dict:
        report = {
            "provider": "supplied-stems",
            "version": "1",
            "estimated": False,
            "residual_vocals": None,
            "residual_reason": "Not measured; human listening required",
        }
        for name, source in (("instrumental", self.instrumental), ("vocals", self.vocals)):
            target = output / f"{name}.wav"
            decode(source, target, settings, allow_silent=True)
            report[name] = align_stem(target, info["frames"], info["channels"], info["sample_rate"])
        return report


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"


def model_worker(
    kind: str,
    working: Path,
    output: Path,
    model: Path,
    settings: Settings,
    language: str | None = None,
):
    args = [
        sys.executable,
        "-m",
        "relyric.model_worker",
        kind,
        str(working.resolve()),
        str(output.resolve()),
        str(model.resolve()),
        "--device",
        settings.device,
        "--threads",
        str(settings.threads),
    ]
    if language:
        args += ["--language", language]
    try:
        result = subprocess.run(
            args, timeout=settings.model_timeout, capture_output=True, text=True
        )
    except subprocess.TimeoutExpired as exc:
        raise ReLyricError("MODEL_TIMEOUT", f"{kind} exceeded {settings.model_timeout}s") from exc
    if result.returncode:
        # Do not surface arbitrary third-party stderr containing paths or transcript text.
        try:
            error = json.loads(result.stdout)
            raise ReLyricError(error["code"], error["message"])
        except (ValueError, KeyError) as exc:
            raise ReLyricError(
                "MODEL_FAILED", f"{kind} worker failed (exit {result.returncode})"
            ) from exc


class DemucsResearch:
    """Only the official htdemucs checkpoint, explicit scientific validation use."""

    def __init__(self, checkpoint: Path | None, scientific_use: bool):
        self.checkpoint, self.scientific_use = checkpoint, scientific_use

    def separate(self, working: Path, output: Path, info: dict, settings: Settings) -> dict:
        if not self.scientific_use:
            raise ReLyricError(
                "MODEL_LICENSE_BLOCKED",
                "Demucs weights are research-only; supply licensed stems or use "
                "--scientific-use for a scientific validation project",
            )
        if self.checkpoint is None or not self.checkpoint.is_file():
            raise ReLyricError("MODEL_UNAVAILABLE", "Provide local official htdemucs --checkpoint")
        digest = sha256(self.checkpoint)
        if digest != "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4":
            raise ReLyricError("MODEL_CHECKSUM", "Expected official 955717e8-8726e21a.th checksum")
        if package_version("demucs") != "4.0.1":
            raise ReLyricError("MODEL_UNAVAILABLE", "Install the optional Demucs 4.0.1 environment")
        model_worker("demucs", working, output, self.checkpoint, settings)
        report = {
            "provider": "demucs",
            "version": "4.0.1",
            "model": "htdemucs",
            "checkpoint_sha256": digest,
            "estimated": True,
            "scientific_use_only": True,
            "device": settings.device,
            "residual_vocals": None,
            "residual_reason": "No reference vocals for leakage metric; listen for artifacts",
            "warnings": ["Separated accompaniment is an estimate; leakage/artifacts possible"],
            "torch": package_version("torch"),
        }
        for name in ("instrumental", "vocals"):
            report[name] = align_stem(
                output / f"{name}.wav", info["frames"], info["channels"], info["sample_rate"]
            )
        return report


class TranscriptionProvider(Protocol):
    def transcribe(
        self, vocals: Path, output: Path, settings: Settings, language: str | None
    ) -> dict: ...


class LocalWhisper:
    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint

    def transcribe(
        self, vocals: Path, output: Path, settings: Settings, language: str | None
    ) -> dict:
        if not self.checkpoint.is_file() or package_version("openai-whisper") != "20250625":
            raise ReLyricError(
                "MODEL_UNAVAILABLE", "Whisper 20250625 and local checkpoint required"
            )
        model_worker("whisper", vocals, output, self.checkpoint, settings, language)
        data = json.loads((output / "transcription.json").read_text())
        data["checkpoint_sha256"] = sha256(self.checkpoint)
        data["version"] = package_version("openai-whisper")
        return data
