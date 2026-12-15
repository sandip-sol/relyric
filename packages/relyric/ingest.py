import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import Settings
from .errors import ReLyricError
from .storage import write_audio


def run(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise ReLyricError("DEPENDENCY_MISSING", f"Install {args[0]} and add it to PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ReLyricError("TIMEOUT", f"{args[0]} exceeded {timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        raise ReLyricError("DECODE_FAILED", f"{args[0]} could not process the audio") from exc


def check_tools():
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise ReLyricError("DEPENDENCY_MISSING", f"Install {name} and add it to PATH")


def validate_file(path: Path, settings: Settings):
    if not path.is_file():
        raise ReLyricError("INPUT_MISSING", "Input must be a local regular file")
    if not 0 < path.stat().st_size <= settings.max_bytes:
        raise ReLyricError("SIZE_LIMIT", f"Input must be 1–{settings.max_bytes} bytes")


def probe(path: Path, settings: Settings) -> dict:
    validate_file(path, settings)
    check_tools()
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path.resolve()),
        ],
        settings.decode_timeout,
    )
    try:
        data = json.loads(result.stdout)
        streams = [s for s in data["streams"] if s.get("codec_type") == "audio"]
        fmt = data["format"]
        if len(streams) != 1 or not set(fmt["format_name"].split(",")) & {"wav", "mp3", "flac"}:
            raise ReLyricError("UNSUPPORTED_AUDIO", "One WAV, MP3 or FLAC audio stream required")
        stream = streams[0]
        duration = float(fmt.get("duration", stream.get("duration", 0)))
        channels = int(stream["channels"])
        if channels not in (1, 2):
            raise ReLyricError("UNSUPPORTED_CHANNELS", "Only mono and stereo are supported")
        if not np.isfinite(duration) or duration <= 0 or duration > settings.max_duration:
            raise ReLyricError("DURATION_LIMIT", f"Duration must be 0–{settings.max_duration}s")
        return {
            "format": fmt["format_name"],
            "codec": stream["codec_name"],
            "sample_rate": int(stream["sample_rate"]),
            "channels": channels,
            "duration": duration,
        }
    except (KeyError, ValueError, TypeError) as exc:
        raise ReLyricError("INVALID_METADATA", "Audio metadata is missing or malformed") from exc


def inspect_audio(path: Path, allow_silent: bool = False) -> dict:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ReLyricError("INVALID_SAMPLES", "Audio is empty or contains non-finite samples")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < 1e-7 and not allow_silent:
        raise ReLyricError("SILENT_AUDIO", "Audio contains no usable signal")
    return {
        "sample_rate": sr,
        "channels": audio.shape[1],
        "frames": len(audio),
        "duration": len(audio) / sr,
        "peak": peak,
        "rms": rms,
        "samples_at_or_above_full_scale": int(np.sum(np.abs(audio) >= 1)),
    }


def decode(
    source: Path, destination: Path, settings: Settings, allow_silent: bool = False
) -> tuple[dict, dict]:
    metadata = probe(source, settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(suffix=".wav", dir=destination.parent)
    os.close(fd)
    try:
        # Decode at most one sample beyond the limit, so falsified metadata cannot
        # cause an unbounded allocation. Restrict demuxer as well as protocols.
        run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-y",
                "-protocol_whitelist",
                "file,pipe",
                "-f",
                metadata["format"],
                "-i",
                str(source.resolve()),
                "-map",
                "0:a:0",
                "-vn",
                "-t",
                str(settings.max_duration + 1 / settings.sample_rate),
                "-ar",
                str(settings.sample_rate),
                "-c:a",
                "pcm_f32le",
                temp,
            ],
            settings.decode_timeout,
        )
        info = inspect_audio(Path(temp), allow_silent)
        if info["frames"] > round(settings.max_duration * settings.sample_rate):
            raise ReLyricError("DURATION_LIMIT", "Decoded audio exceeds duration limit")
        os.replace(temp, destination)
        return metadata, info
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def align_stem(path: Path, frames: int, channels: int, sample_rate: int) -> dict:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != sample_rate or audio.shape[1] != channels:
        raise ReLyricError(
            "STEM_FORMAT_MISMATCH", "Stem rate and channels must match working audio"
        )
    difference = len(audio) - frames
    if abs(difference) > 1:
        raise ReLyricError(
            "STEM_ALIGNMENT", "Stem duration differs by more than one working sample"
        )
    if difference:
        audio = audio[:frames] if difference > 0 else np.pad(audio, ((0, -difference), (0, 0)))
        write_audio(path, audio, sr)
    return {
        **inspect_audio(path, allow_silent=True),
        "trimmed_samples": max(0, difference),
        "padded_samples": max(0, -difference),
        "onset_alignment": "User/model timeline assumed; equal duration cannot verify offsets",
    }
