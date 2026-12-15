import numpy as np
import pytest
import soundfile as sf
from relyric import evaluation as score
from relyric.analysis import analyze_music, estimate_sections, key_estimate, refine_tempo
from relyric.contracts import TimeRange
from relyric.fixtures import make_fixture


def ranges(*items):
    return [TimeRange(id=str(i), start=a, end=b, label=c) for i, (a, b, c) in enumerate(items)]


def test_tempo_accounts_for_octave_errors():
    half = score.tempo_metrics(60.5, 120)
    assert half["octave_factor"] == 0.5 and half["octave_adjusted_error_bpm"] == 1
    assert half["within_2_bpm"] and half["error_bpm"] == 59.5
    assert not score.tempo_metrics(110, 120)["within_2_bpm"]
    assert score.tempo_metrics(None, 120)["estimate"] is None


@pytest.mark.parametrize(
    "estimate,reference,relation,value",
    [
        ("A# major", "Bb major", "exact", 1.0),
        ("G major", "C major", "fifth", 0.5),
        ("A minor", "C major", "relative", 0.3),
        ("C major", "A minor", "relative", 0.3),
        ("C minor", "C major", "parallel", 0.2),
        ("D major", "C major", "other", 0.0),
        (None, "C major", "no estimate", 0.0),
    ],
)
def test_key_relations(estimate, reference, relation, value):
    result = score.key_metrics(estimate, reference)
    assert (result["relation"], result["score"]) == (relation, value)


def test_non_western_key_reference_is_unscored_not_wrong():
    assert score.key_metrics("C major", "Raga Yaman")["score"] is None


def test_events_match_once():
    result = score.event_metrics([1.0, 1.05, 2.0], [1.02, 2.2], 0.07)
    assert result["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert result["recall"] == 0.5
    assert score.event_metrics([], [], 0.07)["f1"] == 1
    assert score.event_metrics([], [1.0], 0.07)["f1"] == 0


def test_chords_and_activity():
    estimate = ranges((0, 2, "A#:maj"), (2, 4, None))
    reference = ranges((0, 1, "Bb"), (1, 3, "Cm"), (3, 4, "N.C."))
    chords = score.chord_metrics(estimate, reference)
    assert chords["overlap_ratio"] == pytest.approx(1 / 3, abs=1e-4)
    assert chords["unscored_labels"] == ["N.C."]
    activity = score.activity_metrics(ranges((0, 2, None)), ranges((1, 3, None)))
    assert activity["f1"] == 0.5


def test_word_error_rate_normalises_text_and_keeps_indic_vowels():
    assert score.word_error_rate("Row, ROW your boat!", "row row your boat")["wer"] == 0
    assert score.word_error_rate("row your goat", "row row your boat")["wer"] == 0.5
    assert score.word_error_rate("की", "का")["wer"] == 1
    assert score.word_error_rate("anything", "...")["wer"] is None


def test_separation_scores_recover_known_leakage():
    rng = np.random.default_rng(1)
    rate = 8000
    vocals, backing = (rng.normal(0, 0.1, (rate * 4, 2)) for _ in range(2))
    estimates = {"instrumental": backing + 0.1 * vocals, "vocals": vocals}
    references = {"instrumental": backing, "vocals": vocals}
    result = score.separation_metrics(estimates, references, vocals + backing, rate)
    leaked = result["instrumental"]
    assert leaked["leakage_relative_to_true_source_db"] == pytest.approx(-20, abs=0.3)
    assert leaked["sir_db"] == pytest.approx(20, abs=0.3)
    assert leaked["unprocessed_mixture_si_sdr_db"] == pytest.approx(0, abs=0.3)
    assert result["vocals"]["si_sdr_db"] == score.CEILING_DB


def test_residual_estimate_tracks_injected_bleed(tmp_path):
    rng = np.random.default_rng(2)
    vocals, backing = (rng.normal(0, 0.1, (44100 * 6, 2)) for _ in range(2))
    values = {}
    for gain in (0, 0.1, 0.3):
        sf.write(tmp_path / "v.wav", vocals, 44100, subtype="FLOAT")
        sf.write(tmp_path / "i.wav", backing + gain * vocals, 44100, subtype="FLOAT")
        report = score.residual_vocals(tmp_path / "i.wav", tmp_path / "v.wav")
        values[gain] = report["relative_to_vocals_db"]
    assert values[0.1] == pytest.approx(-20, abs=1.5)
    assert values[0.3] == pytest.approx(-10.5, abs=1)
    assert values[0] < -25


def test_residual_estimate_ignores_level_of_instrument_traces(tmp_path):
    """A faint instrument trace in the vocal stem is not a loud vocal leak."""
    t = np.arange(44100 * 6) / 44100
    tone = 0.2 * np.sin(2 * np.pi * 220 * t)[:, None]
    vocals = np.random.default_rng(4).normal(0, 0.1, tone.shape)
    sf.write(tmp_path / "v.wav", vocals + 0.01 * tone, 44100, subtype="FLOAT")
    sf.write(tmp_path / "i.wav", tone, 44100, subtype="FLOAT")
    report = score.residual_vocals(tmp_path / "i.wav", tmp_path / "v.wav")
    assert report["relative_to_vocals_db"] < -25


def test_tempo_fit_handles_skipped_and_unstable_beats():
    beats = np.arange(40) * 60 / 154
    assert refine_tempo(152, beats) == pytest.approx(154)
    assert refine_tempo(152, np.delete(beats, [7, 20])) == pytest.approx(154)
    assert refine_tempo(120, beats) == 120
    drifting = np.cumsum(np.linspace(0.45, 0.33, 40))
    assert refine_tempo(152, drifting) == 152


def test_residual_estimate_is_null_without_vocals(tmp_path):
    sf.write(tmp_path / "v.wav", np.zeros((44100 * 3, 1)), 44100, subtype="FLOAT")
    sf.write(tmp_path / "i.wav", np.ones((44100 * 3, 1)) * 0.1, 44100, subtype="FLOAT")
    report = score.residual_vocals(tmp_path / "i.wav", tmp_path / "v.wav")
    assert report["relative_to_vocals_db"] is None and report["reason"]


def structured(parts, rate=22050):
    """Labelled synthetic sections: each letter has its own harmony and timbre."""
    t = np.arange(rate * 12) / rate
    rng = np.random.default_rng(3)
    sounds = {
        "A": sum(np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0)) * 0.1,
        "B": sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (369.99, 440.0, 554.37)) * 0.1,
    }
    audio = np.concatenate([sounds[p] for p in parts])
    return (audio + rng.normal(0, 0.002, len(audio))).astype(np.float32)


def sections(y):
    import librosa

    chroma = librosa.feature.chroma_stft(y=y, sr=22050, hop_length=256)
    return estimate_sections(y, 22050, chroma, 256)


def test_sections_find_constructed_repeat():
    found = sections(structured("ABA"))
    assert [s.label for s in found] == ["A", "B", "A"]
    assert [s.start for s in found] == pytest.approx([0, 12, 24], abs=1)
    assert found[-1].end == 36
    assert all(0 <= s.confidence <= 1 for s in found)


@pytest.mark.parametrize("parts", ["A", "AAA"])
def test_no_section_is_invented(parts):
    assert sections(structured(parts)) == []


@pytest.mark.parametrize(
    "bpm,tonic,mode,key", [(90, 9, "minor", "A minor"), (140, 3, "major", "D# major")]
)
def test_other_constructed_tempos_and_keys(tmp_path, bpm, tonic, mode, key):
    paths = make_fixture(tmp_path, duration=16, bpm=bpm, tonic=tonic, mode=mode)
    result = analyze_music(paths["instrumental"], paths["vocals"], 44100)
    assert score.tempo_metrics(result.bpm.value, bpm)["within_2_bpm"]
    assert result.key.value == key
    assert "sections" in result.unavailable and "downbeats" in result.unavailable


def test_flat_chroma_has_no_key():
    assert key_estimate(np.ones((12, 10))).value is None
