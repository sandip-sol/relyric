from importlib.metadata import version
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .contracts import Estimate, MusicAnalysis, PitchPoint, TimeRange

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PROFILES = {
    "major": np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
    "minor": np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
}


def key_estimate(chroma: np.ndarray) -> Estimate:
    profile = chroma.mean(axis=1)
    if np.std(profile) < 1e-6:
        return Estimate(method="Krumhansl chroma correlation", reason="No tonal contrast")
    scores = sorted(
        [
            (
                float(np.corrcoef(profile, np.roll(template, tonic))[0, 1]),
                f"{PITCH_CLASSES[tonic]} {mode}",
            )
            for mode, template in PROFILES.items()
            for tonic in range(12)
        ],
        reverse=True,
    )
    margin = max(0, scores[0][0] - scores[1][0])
    if scores[0][0] < 0.35:
        return Estimate(method="Krumhansl chroma correlation", reason="Weak major/minor fit")
    return Estimate(
        value=scores[0][1],
        confidence=min(1, margin * 3),
        method="Krumhansl chroma correlation; confidence is uncalibrated margin",
        reason="Western major/minor hypothesis; may not describe modal or raga music",
    )


def analyze_music(instrumental: Path, vocals: Path, sample_rate: int) -> MusicAnalysis:
    backing, sr = sf.read(instrumental, dtype="float32", always_2d=True)
    voice, voice_sr = sf.read(vocals, dtype="float32", always_2d=True)
    duration = len(backing) / sr
    # Downmix for DSP only; stored source and working channels remain intact.
    analysis_sr = 22050
    y = librosa.resample(backing.mean(axis=1), orig_sr=sr, target_sr=analysis_sr)
    v = librosa.resample(voice.mean(axis=1), orig_sr=voice_sr, target_sr=analysis_sr)
    hop = 256
    envelope = librosa.onset.onset_strength(y=y, sr=analysis_sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=envelope, sr=analysis_sr, hop_length=hop, trim=False
    )
    beats = librosa.frames_to_time(beat_frames, sr=analysis_sr, hop_length=hop)
    beats = beats[(beats >= 0) & (beats < duration)]
    if len(beats) >= 3 and np.max(envelope) > 0:
        intervals = np.diff(beats)
        stability = float(np.clip(1 - np.std(intervals) / np.mean(intervals), 0, 1))
        bpm = Estimate(
            value=float(np.asarray(tempo).item()),
            confidence=stability,
            method="librosa beat tracker; confidence is interval regularity",
            reason="Uncalibrated confidence; half/double-tempo ambiguity remains",
        )
    else:
        bpm = Estimate(method="librosa beat tracker", reason="Insufficient rhythmic evidence")
    chroma = librosa.feature.chroma_stft(y=y, sr=analysis_sr, hop_length=hop)
    key = key_estimate(chroma)
    # Chord hypotheses are coarse two-second triad matches, not model predictions.
    chords = []
    templates = []
    for root in range(12):
        for quality, third in (("maj", 4), ("min", 3)):
            template = np.zeros(12)
            template[[root, (root + third) % 12, (root + 7) % 12]] = 1 / np.sqrt(3)
            templates.append((f"{PITCH_CLASSES[root]}:{quality}", template))
    for i, start in enumerate(np.arange(0, duration, 2)):
        end = min(float(start + 2), duration)
        left = int(start * analysis_sr / hop)
        right = max(left + 1, int(end * analysis_sr / hop))
        profile = chroma[:, left:right].mean(axis=1)
        norm = np.linalg.norm(profile)
        if norm < 1e-7:
            continue
        scores = sorted(
            [(float(np.dot(profile / norm, t)), name) for name, t in templates], reverse=True
        )
        margin = scores[0][0] - scores[1][0]
        chords.append(
            TimeRange(
                id=f"chord-{i}",
                start=float(start),
                end=end,
                label=scores[0][1] if margin > 0.03 else None,
                confidence=float(np.clip(margin * 4, 0, 1)),
            )
        )
    phrases = []
    contour = []
    if np.max(np.abs(v)) > 1e-6:
        intervals = librosa.effects.split(v, top_db=30, frame_length=1024, hop_length=hop)
        for start, end in intervals:
            if (end - start) / analysis_sr >= 0.15:
                phrases.append(
                    TimeRange(
                        id=f"phrase-{len(phrases)}",
                        start=start / analysis_sr,
                        end=min(end / analysis_sr, duration),
                        confidence=None,
                    )
                )
        # YIN is monophonic: mask low-energy frames; avoid pretending leakage is voiced.
        f0 = librosa.yin(v, fmin=65, fmax=1000, sr=analysis_sr, frame_length=2048, hop_length=hop)
        rms = librosa.feature.rms(y=v, frame_length=2048, hop_length=hop)[0]
        for i in range(0, min(len(f0), len(rms)), 4):
            time = i * hop / analysis_sr
            if time < duration and rms[i] > max(1e-5, rms.max() * 0.08):
                sample = round(time * sample_rate)
                contour.append(
                    PitchPoint(sample_index=sample, time=sample / sample_rate, hz=float(f0[i]))
                )
    return MusicAnalysis(
        duration=duration,
        sample_rate=sample_rate,
        bpm=bpm,
        key=key,
        beats=beats.tolist(),
        chords=chords,
        vocal_phrases=phrases,
        pitch_contour=contour,
        unavailable={
            "downbeats": "No verified metre/downbeat estimator",
            "sections": "No verified structural segmentation model",
            "transcription": "Transcription was not requested",
        },
        warnings=[
            "Estimates need musician review; confidence is not probability.",
            "Two-second triad heuristic is not a verified chord chart.",
            "Energy activity is not semantic vocal phrase detection.",
            "YIN pitch can follow accompaniment leakage or octave errors.",
        ],
        versions={name: version(name) for name in ("librosa", "numpy", "scipy")},
    )
