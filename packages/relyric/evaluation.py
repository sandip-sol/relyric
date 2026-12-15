"""Objective diagnostics. Scores describe the material measured, never arbitrary songs."""

import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

PITCHES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITIES = {
    "": "maj", "maj": "maj", "major": "maj", "M": "maj",
    "m": "min", "min": "min", "minor": "min",
}  # fmt: skip
TEMPO_TOLERANCE_BPM = 2.0
CEILING_DB = 100.0  # JSON cannot hold infinity; a perfect reconstruction is reported as this.


def db(numerator: float, denominator: float) -> float:
    ratio = max(float(numerator), 1e-20) / max(float(denominator), 1e-20)
    return round(float(np.clip(10 * np.log10(ratio), -CEILING_DB, CEILING_DB)), 3)


def parse_tonality(label: str | None) -> tuple[int, str] | None:
    """Major/minor label to (pitch class, quality); anything else is not scorable."""
    match = re.fullmatch(r"\s*([A-G])([#b♯♭]?)[\s:]*([A-Za-z]*)\s*", label or "")
    if not match or match[3] not in QUALITIES:
        return None
    shift = {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}[match[2]]
    return (PITCHES[match[1]] + shift) % 12, QUALITIES[match[3]]


def tempo_metrics(estimate: float | None, reference: float) -> dict:
    if estimate is None:
        return {"estimate": None, "reference": reference, "reason": "No tempo estimate"}
    errors = {factor: abs(estimate / factor - reference) for factor in (0.5, 1.0, 2.0)}
    factor = min(errors, key=errors.get)
    return {
        "estimate": round(estimate, 4),
        "reference": reference,
        "error_bpm": round(errors[1.0], 4),
        "octave_adjusted_error_bpm": round(errors[factor], 4),
        "octave_factor": factor,
        "within_2_bpm": errors[factor] <= TEMPO_TOLERANCE_BPM,
    }


def key_metrics(estimate: str | None, reference: str) -> dict:
    result = {"estimate": estimate, "reference": reference}
    expected, actual = parse_tonality(reference), parse_tonality(estimate)
    if expected is None:
        return {**result, "score": None, "reason": "Reference is not a major/minor key"}
    if actual is None:
        return {**result, "score": 0.0, "exact": False, "relation": "no estimate"}
    interval, same_mode = (actual[0] - expected[0]) % 12, actual[1] == expected[1]
    relation, score = "other", 0.0
    if interval == 0:
        relation, score = ("exact", 1.0) if same_mode else ("parallel", 0.2)
    elif same_mode and interval == 7:
        relation, score = "fifth", 0.5
    elif not same_mode and interval == (9 if expected[1] == "maj" else 3):
        relation, score = "relative", 0.3
    return {**result, "score": score, "exact": relation == "exact", "relation": relation}


def f_measure(matched: float, estimated: float, reference: float) -> dict:
    if not estimated and not reference:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    precision = matched / estimated if estimated else 0.0
    recall = matched / reference if reference else 0.0
    total = precision + recall
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / total, 4) if total else 0.0,
    }


def event_metrics(estimate: list[float], reference: list[float], window: float) -> dict:
    """One-to-one matching of sorted events; a two-pointer pass is optimal here."""
    i = j = matched = 0
    while i < len(estimate) and j < len(reference):
        if abs(estimate[i] - reference[j]) <= window + 1e-9:
            matched, i, j = matched + 1, i + 1, j + 1
        elif estimate[i] < reference[j]:
            i += 1
        else:
            j += 1
    return {
        **f_measure(matched, len(estimate), len(reference)),
        "window_seconds": window,
        "estimated_count": len(estimate),
        "reference_count": len(reference),
    }


def overlap(left, right) -> float:
    return max(0.0, min(left.end, right.end) - max(left.start, right.start))


def chord_metrics(estimate, reference) -> dict:
    scorable = [(r, parse_tonality(r.label)) for r in reference]
    scorable = [(r, value) for r, value in scorable if value is not None]
    total = sum(r.end - r.start for r, _ in scorable)
    if not total:
        return {"overlap_ratio": None, "reason": "No major/minor triads in the reference"}
    correct = sum(
        overlap(e, r) for r, value in scorable for e in estimate if parse_tonality(e.label) == value
    )
    return {
        "overlap_ratio": round(correct / total, 4),
        "scored_seconds": round(total, 4),
        "unscored_labels": sorted({r.label for r in reference if parse_tonality(r.label) is None}),
    }


def activity_metrics(estimate, reference) -> dict:
    matched = sum(overlap(e, r) for e in estimate for r in reference)
    return f_measure(
        matched, sum(e.end - e.start for e in estimate), sum(r.end - r.start for r in reference)
    )


def words(text: str) -> list[str]:
    """Casefolded words; keeps combining marks so Indic vowel signs are not dropped."""
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    kept = "".join(c if c == "'" or unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return [w for w in (token.strip("'") for token in kept.split()) if w]


def word_error_rate(estimate: str, reference: str) -> dict:
    expected, actual = words(reference), words(estimate)
    if not expected:
        return {"wer": None, "reason": "Reference contains no words"}
    row = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(actual, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (word != other)),
            )
    return {
        "wer": round(row[-1] / len(expected), 4),
        "word_errors": row[-1],
        "reference_words": len(expected),
        "estimated_words": len(actual),
    }


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    scale = np.vdot(reference, estimate) / max(np.vdot(reference, reference), 1e-20)
    target = scale * reference
    return db(np.sum(target**2), np.sum((estimate - target) ** 2))


def interference(estimate, target, other, sample_rate: int) -> dict:
    """Split an estimate into target/other/artifact parts by one-second least squares."""
    energy = np.zeros(3)
    for start in range(0, len(estimate), sample_rate):
        part = slice(start, start + sample_rate)
        basis = np.column_stack((target[part].ravel(), other[part].ravel()))
        observed = estimate[part].ravel()
        gains = np.linalg.lstsq(basis, observed, rcond=None)[0]
        pieces = basis * gains
        energy += (*np.sum(pieces**2, axis=0), np.sum((observed - pieces.sum(axis=1)) ** 2))
    return {
        "sir_db": db(energy[0], energy[1]),
        "sar_db": db(energy[0] + energy[1], energy[2]),
        "leakage_relative_to_true_source_db": db(energy[1], np.sum(other**2)),
    }


def separation_metrics(estimates: dict, references: dict, mixture, sample_rate: int) -> dict:
    """Reference-based scores; arrays are [frames, channels] on one shared timeline."""
    estimates = {k: np.asarray(v, dtype=np.float64) for k, v in estimates.items()}
    references = {k: np.asarray(v, dtype=np.float64) for k, v in references.items()}
    mixture = np.asarray(mixture, dtype=np.float64)
    report = {}
    for name, other in (("instrumental", "vocals"), ("vocals", "instrumental")):
        target, estimate = references[name], estimates[name]
        score, baseline = si_sdr(estimate, target), si_sdr(mixture, target)
        report[name] = {
            "si_sdr_db": score,
            "unprocessed_mixture_si_sdr_db": baseline,
            "si_sdr_improvement_db": round(score - baseline, 3),
            "sdr_db": db(np.sum(target**2), np.sum((estimate - target) ** 2)),
            **interference(estimate, target, references[other], sample_rate),
        }
    return report


def residual_vocals(instrumental: Path, vocals: Path) -> dict:
    """Reference-free cross-stem bleed; a diagnostic, not a measured leakage score.

    Phase-coherent energy shared by both stems is accumulated in two-second blocks, less
    the energy expected by chance. Shared content cannot exceed the quieter stem, so a
    trace of an instrument in the vocal stem is not counted as that whole instrument.
    Repeating with deliberately misaligned stems gives the floor below which steady or
    repeated notes alone can explain the value. Direction of bleed is not identified.
    """
    from scipy.signal import stft

    method = "Phase-coherent energy shared by both stems while the vocal stem is active"
    backing, sr = sf.read(instrumental, dtype="float32", always_2d=True)
    voice, _ = sf.read(vocals, dtype="float32", always_2d=True)
    size, hop = 2048, 1024
    length = round(2 * sr / hop) * hop
    shifts = (0, -20, -13, 13, 20)  # STFT frames: aligned, then 0.3-0.45 s misalignments.
    shared = np.zeros(len(shifts))
    backing_energy = voice_energy = 0.0
    threshold = max(float(np.sqrt(np.mean(voice.astype(np.float64) ** 2))) * 0.1, 1e-6)
    for start in range(0, len(voice) - size, length):
        v, b = voice[start : start + length], backing[start : start + length]
        if len(v) < length // 2 or np.sqrt(np.mean(v.astype(np.float64) ** 2)) <= threshold:
            continue
        for channel in range(v.shape[1]):
            spectra_v, spectra_b = (
                stft(x[:, channel], sr, nperseg=size, noverlap=size - hop, boundary=None)[2]
                for x in (v, b)
            )
            power_v, power_b = np.abs(spectra_v) ** 2, np.abs(spectra_b) ** 2
            louder = np.maximum(np.maximum(power_v.sum(axis=1), power_b.sum(axis=1)), 1e-20)
            for i, shift in enumerate(shifts):
                moved = np.roll(spectra_v, shift, axis=1)
                cross = np.abs((spectra_b * moved.conj()).sum(axis=1)) ** 2
                chance = (np.abs(moved) ** 2 * power_b).sum(axis=1)
                shared[i] += float(((cross - chance) / louder).sum())
            backing_energy += float(power_b.sum())
            voice_energy += float(power_v.sum())
    if not voice_energy or not backing_energy:
        return {
            "relative_to_vocals_db": None,
            "relative_to_instrumental_db": None,
            "floor_relative_to_vocals_db": None,
            "above_floor": None,
            "method": method,
            "reason": "No active vocal/instrumental overlap to compare",
        }
    value, floor = db(max(shared[0], 0), voice_energy), db(max(*shared[1:], 0), voice_energy)
    return {
        "relative_to_vocals_db": value,
        "relative_to_instrumental_db": db(max(shared[0], 0), backing_energy),
        "floor_relative_to_vocals_db": floor,
        "above_floor": value > floor,
        "method": method,
        "reason": "Estimate without clean references; human listening still required. "
        "At or below the floor, treat the floor as an upper bound",
    }
