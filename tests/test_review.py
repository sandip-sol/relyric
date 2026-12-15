import json

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError
from relyric import review as reviews
from relyric.cli import main
from relyric.contracts import MusicAnalysis
from relyric.errors import ReLyricError
from relyric.pipeline import analyze, read_project
from relyric.review import benchmark, import_review, make_review_template
from relyric.storage import sha256

LISTENING = {
    "reviewed_on": "2026-12-15",
    "singer_in_instrumental": "none",
    "instrumental_quality": "clean",
    "vocal_clarity": "clear",
}


@pytest.fixture
def project(fixture_audio, settings):
    def run(**kwargs):
        return analyze(
            fixture_audio["original"],
            "test",
            fixture_audio["rights"],
            settings,
            instrumental=fixture_audio["instrumental"],
            vocals=fixture_audio["vocals"],
            **kwargs,
        )

    run()
    run.root = settings.workspace / "projects/test"
    return run


def edit(root, **values):
    path = root / "analysis/review-draft.json"
    data = {**json.loads(path.read_text()), **values}
    path.write_text(json.dumps(data))
    return data


def synthetic(**values):
    return {
        "basis": "synthetic_fixture",
        "material_kind": "synthetic_dsp",
        "reviewer": "Fixture generator",
        "evidence": "Constructed signal",
        **values,
    }


def test_template_never_contains_estimates_as_answers(project, settings):
    make_review_template(settings, "test")
    draft = json.loads((project.root / "analysis/review-draft.json").read_text())
    assert draft["basis"] == "draft"
    assert all(draft[name] is None for name in reviews.ANNOTATION_FIELDS)
    assert "UNVERIFIED" in (project.root / "analysis/review-checklist.md").read_text()
    with pytest.raises(ReLyricError) as err:
        make_review_template(settings, "test")
    assert err.value.code == "REVIEW_EXISTS"
    with pytest.raises(ReLyricError) as err:
        import_review(settings, "test", "analysis/review-draft.json")
    assert err.value.code == "REVIEW_REQUIRED"


def test_review_and_benchmark_round_trip(project, settings):
    raw = sha256(project.root / "analysis/analysis.json")
    make_review_template(settings, "test")
    beats = [round(0.5 * i, 3) for i in range(1, 16)]
    edit(
        project.root,
        **synthetic(bpm=120, key="C major", beats=beats, downbeats=beats[::4], sections=[]),
    )
    result = import_review(settings, "test", "analysis/review-draft.json")
    assert result["reviewed_fields"] == ["bpm", "key", "beats", "downbeats", "sections"]
    curated = MusicAnalysis.model_validate_json(
        (project.root / result["reviewed_analysis"]).read_text()
    )
    assert curated.downbeats == beats[::4] and "downbeats" not in curated.unavailable
    assert curated.bpm.value == 120 and curated.bpm.method == "review:synthetic_fixture"
    assert sha256(project.root / "analysis/analysis.json") == raw

    report = benchmark(settings, "test")
    assert report["basis"] == "synthetic_fixture" and report["material_kind"] == "synthetic_dsp"
    assert report["metrics"]["bpm"]["within_2_bpm"]
    assert report["metrics"]["key"]["exact"]
    assert report["metrics"]["beats"]["f1"] > 0.9
    assert report["metrics"]["downbeats"]["f1"] is None
    assert set(report["not_measured"]) >= {"chords", "transcription", "separation", "listening"}
    assert benchmark(settings, "test")["benchmark"] == report["benchmark"]
    # Review artifacts participate in integrity checks and do not break resume.
    assert all(j.attempt == 1 for j in project().stages.values())
    (project.root / result["review"]).write_text("{}")
    with pytest.raises(ReLyricError) as err:
        project()
    assert err.value.code == "INTEGRITY_ERROR"


def test_later_draft_keeps_earlier_review(project, settings):
    make_review_template(settings, "test")
    edit(
        project.root,
        basis="human",
        material_kind="unknown",
        reviewer="Listener",
        evidence="Heard both stems",
        listening=LISTENING,
    )
    assert import_review(settings, "test", "analysis/review-draft.json")["listening_recorded"]
    for name in ("review-draft.json", "review-checklist.md"):
        (project.root / "analysis" / name).unlink()
    make_review_template(settings, "test")
    draft = json.loads((project.root / "analysis/review-draft.json").read_text())
    assert draft["listening"]["instrumental_quality"] == "clean"
    assert benchmark(settings, "test")["listening"]["vocal_clarity"] == "clear"


@pytest.mark.parametrize(
    "values",
    [
        {"basis": "human", "bpm": 120},
        {**synthetic(bpm=120), "material_kind": "real_singing"},
        synthetic(listening=LISTENING),
        synthetic(),
        synthetic(transcription=[{"id": "a", "start": 0, "end": 1, "text": "words"}]),
        synthetic(beats=[2, 1]),
        synthetic(beats=[99]),
        synthetic(sections=[{"id": "a", "start": 0, "end": 1}]),
        synthetic(
            chords=[
                {"id": "a", "start": 0, "end": 2, "label": "C"},
                {"id": "b", "start": 1, "end": 3, "label": "G"},
            ]
        ),
    ],
)
def test_invalid_reviews_rejected(project, settings, values):
    make_review_template(settings, "test")
    edit(project.root, **values)
    with pytest.raises((ValidationError, ValueError)):
        import_review(settings, "test", "analysis/review-draft.json")
    assert "review" not in read_project(settings, "test").artifacts


def test_stale_and_escaping_reviews_rejected(project, settings):
    make_review_template(settings, "test")
    edit(project.root, **synthetic(bpm=120), analysis_sha256="0" * 64)
    with pytest.raises(ReLyricError) as err:
        import_review(settings, "test", "analysis/review-draft.json")
    assert err.value.code == "STALE_REVIEW"
    with pytest.raises(ReLyricError) as err:
        import_review(settings, "test", "../outside.json")
    assert err.value.code == "UNSAFE_PATH"


def test_supplied_lyrics_preserved_but_not_claimed_as_transcript(fixture_audio, settings, tmp_path):
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("मेरे शब्द\nMy own words", encoding="utf-8")
    result = analyze(
        fixture_audio["original"],
        "lyrics",
        fixture_audio["rights"],
        settings,
        instrumental=fixture_audio["instrumental"],
        vocals=fixture_audio["vocals"],
        lyrics=lyrics,
    )
    root = settings.workspace / "projects/lyrics"
    assert (root / "lyrics/supplied.txt").read_bytes() == lyrics.read_bytes()
    assert "supplied_lyrics" in result.artifacts
    assert json.loads((root / "analysis/analysis.json").read_text())["transcription"] is None


@pytest.mark.parametrize("payload", [b" \n", b"\xff\xfe", b"x" * (256 * 1024 + 1)])
def test_invalid_lyrics_rejected(fixture_audio, settings, tmp_path, payload):
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_bytes(payload)
    with pytest.raises(ReLyricError):
        analyze(
            fixture_audio["original"],
            "lyrics",
            fixture_audio["rights"],
            settings,
            instrumental=fixture_audio["instrumental"],
            vocals=fixture_audio["vocals"],
            lyrics=lyrics,
        )
    assert not (settings.workspace / "projects/lyrics").exists()


def references(fixture_audio):
    return (fixture_audio["vocals"], fixture_audio["instrumental"], fixture_audio["rights"])


def test_supplied_stems_cannot_be_scored_as_separation(project, settings, fixture_audio):
    with pytest.raises(ReLyricError) as err:
        benchmark(settings, "test", *references(fixture_audio))
    assert err.value.code == "SEPARATION_NOT_ESTIMATED"
    with pytest.raises(ReLyricError) as err:
        benchmark(settings, "test", reference_vocals=fixture_audio["vocals"])
    assert err.value.code == "REFERENCES_REQUIRED"


class TestSeparator:
    """Test-only imperfect separator: 10% of the vocals stay in the instrumental."""

    __test__ = False

    def __init__(self, paths):
        self.paths = paths

    def separate(self, working, output, info, settings):
        from relyric.ingest import decode

        audio = {}
        for name in ("instrumental", "vocals"):
            decode(self.paths[name], output / f"{name}.wav", settings)
            audio[name] = sf.read(output / f"{name}.wav", always_2d=True)[0]
        mixed = audio["instrumental"] + 0.1 * audio["vocals"]
        sf.write(output / "instrumental.wav", mixed, info["sample_rate"], subtype="FLOAT")
        sf.write(output / "vocals.wav", 0.9 * audio["vocals"], info["sample_rate"], subtype="FLOAT")
        return {"provider": "test-only", "estimated": True}


def test_reference_scores_and_mismatch(fixture_audio, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "relyric.pipeline.DemucsResearch", lambda *args: TestSeparator(fixture_audio)
    )
    analyze(fixture_audio["original"], "est", fixture_audio["rights"], settings)
    report = benchmark(settings, "est", *references(fixture_audio))
    leaked = report["separation"]["instrumental"]
    assert leaked["leakage_relative_to_true_source_db"] == pytest.approx(-20, abs=0.5)
    assert leaked["si_sdr_improvement_db"] > 15
    assert report["separation"]["references_sum_to_mixture_db"] > 60
    assert not list((settings.workspace / "projects/est").glob(".reference-*"))

    shifted = tmp_path / "shifted.wav"
    audio, rate = sf.read(fixture_audio["instrumental"], always_2d=True)
    sf.write(shifted, np.roll(audio, 40, axis=0), rate, subtype="FLOAT")
    rights = json.loads(fixture_audio["rights"].read_text())
    rights["asset_sha256"].append(sha256(shifted))
    rights_path = tmp_path / "rights.json"
    with pytest.raises(ReLyricError) as err:
        benchmark(settings, "est", fixture_audio["vocals"], shifted, fixture_audio["rights"])
    assert err.value.code == "RIGHTS_ASSET_MISMATCH"
    rights_path.write_text(json.dumps(rights))
    with pytest.raises(ReLyricError) as err:
        benchmark(settings, "est", fixture_audio["vocals"], shifted, rights_path)
    assert err.value.code == "REFERENCE_MISMATCH"


def test_review_cli(project, settings, capsys):
    prefix = ["--workspace", str(settings.workspace)]
    assert main([*prefix, "benchmark", "test"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "REVIEW_REQUIRED"
    assert main([*prefix, "review-template", "test"]) == 0
    edit(project.root, **synthetic(bpm=120))
    assert main([*prefix, "review-import", "test"]) == 0
    capsys.readouterr()
    assert main([*prefix, "benchmark", "test"]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["bpm"]["within_2_bpm"]
