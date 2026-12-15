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


def refine_tempo(coarse: float, beats: np.ndarray) -> float:
    """Average tempo from a line through the beats; the tracker's lag grid is ~3 BPM wide.

    Skipped beats advance the index by more than one. The tracker value is kept when
    beats stray from the line (RMS over 0.15 beat) or the fit moves it over four percent.
    The 0.15 limit was set while inspecting the Phase 1 benchmark, not on unseen music.
    """
    intervals = np.diff(beats)
    steps = np.maximum(1, np.round(intervals / np.median(intervals)))
    index = np.concatenate(([0], np.cumsum(steps)))
    line = np.polyfit(index, beats, 1)
    fitted = 60 / float(line[0])
    steady = np.std(beats - np.polyval(line, index)) <= 0.15 * line[0]
    return fitted if steady and abs(fitted / coarse - 1) <= 0.04 else coarse


def estimate_sections(y: np.ndarray, sr: int, chroma: np.ndarray, hop: int) -> list[TimeRange]:
    """Contrast-based boundaries with neutral repeat labels (A, B, ...), never verse/chorus.

    One-second harmony and timbre blocks are compared across every candidate boundary.
    Returns nothing when the recording is short or no change is strong enough.
    """
    half, threshold = 8, 0.45
    blocks = int(len(y) / sr)
    if blocks < 2 * half:
        return []
    timbre = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)
    parts = []
    # Floors stop tiny numerical variation in a steady signal being inflated into structure.
    for feature, floor in ((chroma, 0.05), (timbre, 4.0)):
        edges = (np.arange(blocks + 1) * sr / hop).astype(int)
        seconds = np.stack(
            [feature[:, a:b].mean(axis=1) for a, b in zip(edges, edges[1:], strict=False)]
        )
        spread = np.maximum(seconds.std(axis=0), floor)
        parts.append((seconds - seconds.mean(axis=0)) / spread / np.sqrt(seconds.shape[1]))
    vectors = np.hstack(parts)
    norms = np.linalg.norm(vectors, axis=1)
    similarity = vectors @ vectors.T / (np.outer(norms, norms) + 0.1)
    contrast = {}
    for t in range(half, blocks - half + 1):
        left, right = slice(t - half, t), slice(t, t + half)
        within = (similarity[left, left].mean() + similarity[right, right].mean()) / 2
        contrast[t] = float(within - similarity[left, right].mean())
    chosen = []
    for t in sorted(contrast, key=contrast.get, reverse=True):
        if contrast[t] >= threshold and all(abs(t - other) >= half for other in chosen):
            chosen.append(t)
    if not chosen:
        return []
    chosen.sort()
    edges = [0, *chosen, blocks]
    sections, centroids = [], []
    for i, (start, end) in enumerate(zip(edges, edges[1:], strict=False)):
        centre = vectors[start:end].mean(axis=0)
        matches = [
            float(centre @ c / (np.linalg.norm(centre) * np.linalg.norm(c) + 0.1))
            for c in centroids
        ]
        if matches and max(matches) > 0.5:
            group = int(np.argmax(matches))
        else:
            group = len(centroids)
            centroids.append(centre)
        nearby = [contrast[t] for t in (start, end) if t in chosen]
        sections.append(
            TimeRange(
                id=f"section-{i}",
                start=float(start),
                end=len(y) / sr if end == blocks else float(end),
                label=chr(65 + group) if group < 26 else f"S{group}",
                confidence=float(np.clip(min(nearby), 0, 1)),
            )
        )
    return sections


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
            value=refine_tempo(float(np.asarray(tempo).item()), beats),
            confidence=stability,
            method="librosa beat tracker, line fit; confidence is interval regularity",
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
    sections = estimate_sections(y, analysis_sr, chroma, hop)
    unavailable = {
        "downbeats": "No verified metre/downbeat estimator; supply a musician's review",
        "transcription": "Transcription was not requested",
    }
    if not sections:
        unavailable["sections"] = "Recording too short or no boundary passed the contrast threshold"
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
        sections=sections,
        unavailable=unavailable,
        warnings=[
            "Estimates need musician review; confidence is not probability.",
            "Two-second triad heuristic is not a verified chord chart.",
            "Sections are contrast-based repeat groups, not verified verse/chorus labels.",
            "Energy activity is not semantic vocal phrase detection.",
            "YIN pitch can follow accompaniment leakage or octave errors.",
        ],
        versions={name: version(name) for name in ("librosa", "numpy", "scipy")},
    )
