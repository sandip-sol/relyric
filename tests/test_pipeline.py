import json
import os
import time
from pathlib import Path

import pytest
import soundfile as sf
from relyric.cli import main
from relyric.contracts import MusicAnalysis
from relyric.errors import ReLyricError
from relyric.pipeline import analyze, delete_project, read_project
from relyric.providers import DemucsResearch, SuppliedStems
from relyric.storage import sha256, write_audio


def invoke(fixture_audio, settings, project_id="test", **kwargs):
    return analyze(
        fixture_audio["original"],
        project_id,
        fixture_audio["rights"],
        settings,
        instrumental=fixture_audio["instrumental"],
        vocals=fixture_audio["vocals"],
        **kwargs,
    )


def test_real_dsp_pipeline_cache_and_source_preservation(fixture_audio, settings):
    result = invoke(fixture_audio, settings)
    root = settings.workspace / "projects/test"
    assert result.sample_rate == 44100 and result.channels == 2
    assert result.duration == 8
    assert sha256(root / "source/original.asset") == sha256(fixture_audio["original"])
    assert sha256(root / "source/instrumental.asset") == sha256(fixture_audio["instrumental"])
    data = MusicAnalysis.model_validate_json((root / "analysis/analysis.json").read_text())
    bpm = float(data.bpm.value)
    assert min(abs(bpm / factor - 120) for factor in (0.5, 1, 2)) <= 2
    assert data.key.value == "C major"
    assert data.transcription is None
    assert data.pitch_contour and data.vocal_phrases
    again = invoke(fixture_audio, settings)
    assert {s: j.job_id for s, j in result.stages.items()} == {
        s: j.job_id for s, j in again.stages.items()
    }
    assert all(j.attempt == 1 for j in again.stages.values())
    (root / "stems/instrumental.wav").write_bytes(b"tamper")
    with pytest.raises(ReLyricError) as err:
        invoke(fixture_audio, settings)
    assert err.value.code == "INTEGRITY_ERROR"


def test_retry_failed_stage(fixture_audio, settings, monkeypatch):
    original = SuppliedStems.separate

    def fail(*args, **kwargs):
        raise ReLyricError("TEST_TRANSIENT", "Test-only injected provider failure")

    monkeypatch.setattr(SuppliedStems, "separate", fail)
    with pytest.raises(ReLyricError):
        invoke(fixture_audio, settings)
    failed = read_project(settings, "test")
    assert failed.stages["separation"].state == "failed"
    assert failed.stages["separation"].error["code"] == "TEST_TRANSIENT"
    monkeypatch.setattr(SuppliedStems, "separate", original)
    succeeded = invoke(fixture_audio, settings)
    assert succeeded.stages["ingest"].attempt == 1
    assert succeeded.stages["separation"].attempt == 2


def test_generated_audio_is_reproducible(tmp_path):
    # libsndfile headers embed wall-clock seconds, so move the clock between runs.
    from relyric.fixtures import make_fixture

    first = make_fixture(tmp_path / "a", duration=2)
    time.sleep(1.1)
    second = make_fixture(tmp_path / "b", duration=2)
    for name in ("original", "instrumental", "vocals"):
        assert sha256(Path(first[name])) == sha256(Path(second[name]))


def test_half_published_separation_resumes(fixture_audio, settings, monkeypatch):
    class Separator:
        """Test-only provider that writes stems the way the model worker does."""

        def separate(self, working, output, info, settings):
            for name in ("instrumental", "vocals"):
                audio, rate = sf.read(working, always_2d=True)
                write_audio(output / f"{name}.wav", audio * 0.5, rate)
            return {"provider": "test-only", "estimated": True}

    def run():
        return analyze(fixture_audio["original"], "half", fixture_audio["rights"], settings)

    monkeypatch.setattr("relyric.pipeline.DemucsResearch", lambda *args: Separator())
    real = os.replace

    def interrupt(source, destination):
        if Path(destination).name == "vocals.wav":
            raise KeyboardInterrupt()
        real(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr("relyric.pipeline.os.replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run()
    assert (settings.workspace / "projects/half/stems/instrumental.wav").is_file()
    time.sleep(1.1)
    assert run().stages["separation"].attempt == 2


def test_cancelled_stage(fixture_audio, settings, monkeypatch):
    def cancel(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(SuppliedStems, "separate", cancel)
    with pytest.raises(KeyboardInterrupt):
        invoke(fixture_audio, settings)
    assert read_project(settings, "test").stages["separation"].state == "cancelled"


def test_changed_configuration_conflicts(fixture_audio, settings):
    invoke(fixture_audio, settings)
    settings.sample_rate = 48000
    with pytest.raises(ReLyricError) as err:
        invoke(fixture_audio, settings)
    assert err.value.code == "PROJECT_CONFLICT"


def test_corrected_transcript(fixture_audio, settings, tmp_path):
    transcript = tmp_path / "transcript.json"
    transcript.write_text(
        json.dumps(
            [
                {
                    "id": "one",
                    "start": 1,
                    "end": 2,
                    "text": "Original human words",
                    "human_corrected": True,
                }
            ]
        )
    )
    invoke(fixture_audio, settings, transcript=transcript)
    data = json.loads((settings.workspace / "projects/test/analysis/analysis.json").read_text())
    assert data["transcription"][0]["human_corrected"] is True
    assert "transcription" not in data["unavailable"]


def test_asr_timestamps_past_the_end_are_trimmed(fixture_audio, settings, tmp_path, monkeypatch):
    def transcribe(*args):
        times = [(0, 6.5), (6.5, 9.0), (9.0, 12.0)]  # The recording lasts eight seconds.
        segments = [
            {"id": f"s{i}", "start": a, "end": b, "text": "x"} for i, (a, b) in enumerate(times)
        ]
        return {"provider": "test-only", "segments": segments, "warnings": []}

    monkeypatch.setattr("relyric.pipeline.LocalWhisper.transcribe", transcribe)
    result = invoke(fixture_audio, settings, whisper_checkpoint=tmp_path / "unused.pt")
    data = json.loads((settings.workspace / "projects/test/analysis/analysis.json").read_text())
    assert [(s["start"], s["end"]) for s in data["transcription"]] == [(0, 6.5), (6.5, 8)]
    assert "2 ASR segment(s)" in result.provenance["transcription"]["warnings"][0]
    # User-supplied timing is a claim about the recording and is still rejected.
    transcript = tmp_path / "late.json"
    transcript.write_text(
        json.dumps([{"id": "a", "start": 7, "end": 9, "text": "x", "human_corrected": True}])
    )
    with pytest.raises(ValueError):
        invoke(fixture_audio, settings, project_id="late", transcript=transcript)


def test_model_license_and_availability(fixture_audio, settings, tmp_path):
    with pytest.raises(ReLyricError) as err:
        DemucsResearch(None, False).separate(Path("unused"), tmp_path, {}, settings)
    assert err.value.code == "MODEL_LICENSE_BLOCKED"
    with pytest.raises(ReLyricError) as err:
        DemucsResearch(None, True).separate(Path("unused"), tmp_path, {}, settings)
    assert err.value.code == "MODEL_UNAVAILABLE"


def test_project_lock(fixture_audio, settings):
    from filelock import FileLock

    root = settings.workspace / "projects/test"
    root.mkdir(parents=True)
    with FileLock(root / ".lock"):
        with pytest.raises(ReLyricError) as err:
            invoke(fixture_audio, settings)
    assert err.value.code == "PROJECT_BUSY"


def test_delete_and_cli_errors(fixture_audio, settings, capsys):
    invoke(fixture_audio, settings)
    assert (
        main(["--workspace", str(settings.workspace), "delete", "test", "--confirm", "wrong"]) == 1
    )
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "CONFIRMATION_REQUIRED"
    delete_project(settings, "test")
    assert not (settings.workspace / "projects/test").exists()
    assert fixture_audio["original"].is_file()


@pytest.mark.integration
def test_real_demucs_opt_in(tmp_path):
    import os

    from relyric.config import Settings

    if os.environ.get("RELYRIC_RUN_MODELS") != "1":
        pytest.skip("Set RELYRIC_RUN_MODELS=1 after explicit fixture/model setup")
    root = Path(__file__).resolve().parents[1] / "workspace"
    result = analyze(
        root / "fixtures/fishin/clip.wav",
        "integration",
        root / "fixtures/fishin/rights.json",
        Settings(workspace=tmp_path),
        checkpoint=root / "models/955717e8-8726e21a.th",
        scientific_use=True,
        whisper_checkpoint=root / "models/tiny.en.pt",
        language="en",
    )
    assert result.provenance["separation"]["provider"] == "demucs"
    assert result.duration == 25
    assert result.provenance["separation"]["instrumental"]["frames"] == 25 * 44100
    assert result.provenance["transcription"]["provider"] == "whisper"
