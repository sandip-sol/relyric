"""Deterministic DSP-only fixture, not singing or evidence of separation quality."""

from pathlib import Path

import numpy as np

from .analysis import PITCH_CLASSES
from .contracts import RightsManifest
from .storage import atomic_json, sha256, write_audio


def make_fixture(
    output: Path,
    duration: float = 24,
    sample_rate: int = 44100,
    bpm: float = 120,
    tonic: int = 0,
    mode: str = "major",
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    t = np.arange(round(duration * sample_rate)) / sample_rate
    backing = np.zeros(len(t))
    # Tonic/third/fifth with tonic emphasis; tonic 0 is middle C.
    third = {"major": 4, "minor": 3}[mode]
    for semitones, amplitude in ((0, 0.11), (third, 0.06), (7, 0.08)):
        frequency = round(440 * 2 ** ((tonic + semitones - 9) / 12), 4)
        backing += amplitude * np.sin(2 * np.pi * frequency * t)
    for beat in np.arange(60 / bpm, duration, 60 / bpm):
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
        write_audio(path, np.column_stack((signal, signal * 0.95)), sample_rate)
        paths[name] = str(path)
    rights = RightsManifest(
        owner="ReLyric generated DSP fixture",
        track=f"{bpm:g} BPM {PITCH_CLASSES[tonic % 12]}-{mode} tones",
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
            "bpm": bpm,
            "key": f"{PITCH_CLASSES[tonic % 12]} {mode}",
            "duration": duration,
            "kind": "synthetic DSP only; NOT singing",
        },
    )
    return {**paths, "rights": str(output / "rights.json")}
