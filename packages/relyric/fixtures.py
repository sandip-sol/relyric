"""Deterministic DSP-only fixture, not singing or evidence of separation quality."""

from pathlib import Path

import numpy as np
import soundfile as sf

from .contracts import RightsManifest
from .storage import atomic_json, sha256


def make_fixture(output: Path, duration: float = 24, sample_rate: int = 44100) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    t = np.arange(round(duration * sample_rate)) / sample_rate
    backing = np.zeros(len(t))
    # C major tonic/third/fifth with tonic emphasis.
    for frequency, amplitude in ((261.6256, 0.11), (329.6276, 0.06), (391.9954, 0.08)):
        backing += amplitude * np.sin(2 * np.pi * frequency * t)
    for beat in np.arange(0.5, duration, 0.5):
        start = round(beat * sample_rate)
        n = min(round(0.03 * sample_rate), len(t) - start)
        tick = np.arange(n) / sample_rate
        backing[start : start + n] += 0.3 * np.exp(-tick * 120) * np.sin(2 * np.pi * 1800 * tick)
    envelope = (np.sin(2 * np.pi * t / 4) > -0.2).astype(float)
    voice = 0.08 * np.sin(2 * np.pi * 440 * t) * envelope
    files = {"instrumental": backing, "vocals": voice, "original": backing + voice}
    paths = {}
    for name, signal in files.items():
        path = output / f"{name}.wav"
        sf.write(path, np.column_stack((signal, signal * 0.95)), sample_rate, subtype="FLOAT")
        paths[name] = str(path)
    rights = RightsManifest(
        owner="ReLyric generated DSP fixture",
        track="120 BPM C-major tones",
        source="packages/relyric/fixtures.py",
        recording_permission=True,
        composition_permission=True,
        lyrics_adaptation_permission=True,
        private_processing=True,
        recording_reuse=True,
        allowed_modifications=["analysis", "separation"],
        evidence="Deterministic mathematical signals; no recorded performer",
        reviewer="Fixture generator",
        approval_state="approved",
        asset_sha256=[sha256(Path(path)) for path in paths.values()],
    )
    atomic_json(output / "rights.json", rights.model_dump(mode="json"))
    atomic_json(
        output / "expected.json",
        {
            "bpm": 120,
            "key": "C major",
            "duration": duration,
            "kind": "synthetic DSP only; NOT singing",
        },
    )
    return {**paths, "rights": str(output / "rights.json")}
