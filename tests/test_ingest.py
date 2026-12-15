import subprocess

import numpy as np
import pytest
import soundfile as sf
from relyric.errors import ReLyricError
from relyric.ingest import align_stem, decode, inspect_audio, probe, run


@pytest.mark.parametrize(
    "extension,codec", [("wav", "pcm_s16le"), ("mp3", "libmp3lame"), ("flac", "flac")]
)
def test_decode_formats_and_resample(fixture_audio, tmp_path, settings, extension, codec):
    source = tmp_path / f"input.{extension}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(fixture_audio["original"]), "-c:a", codec, str(source)],
        check=True,
    )
    metadata, info = decode(source, tmp_path / "working.wav", settings)
    assert metadata["sample_rate"] == 22050
    assert info["sample_rate"] == 44100
    assert info["channels"] == 2
    assert abs(info["duration"] - 8) < 0.01


def test_extension_not_trusted(fixture_audio, tmp_path, settings):
    source = tmp_path / "not-audio.txt"
    source.write_bytes(fixture_audio["original"].read_bytes())
    assert probe(source, settings)["format"] == "wav"


@pytest.mark.parametrize("payload", [b"bad wav", b"#EXTM3U\nhttp://127.0.0.1/private.wav"])
def test_corrupt_and_playlist_rejected(payload, tmp_path, settings):
    source = tmp_path / "bad.wav"
    source.write_bytes(payload)
    with pytest.raises(ReLyricError):
        decode(source, tmp_path / "out.wav", settings)
    assert not (tmp_path / "out.wav").exists()


def test_silence_rejected(tmp_path, settings):
    source = tmp_path / "silent.wav"
    sf.write(source, np.zeros(44100), 44100)
    with pytest.raises(ReLyricError, match="usable signal"):
        decode(source, tmp_path / "out.wav", settings)


def test_nonfinite_rejected(tmp_path):
    source = tmp_path / "nan.wav"
    sf.write(source, [0.2, float("nan")], 44100, subtype="FLOAT")
    with pytest.raises(ReLyricError, match="non-finite"):
        inspect_audio(source)


def test_mono_and_clipping_report(tmp_path, settings):
    source = tmp_path / "mono.wav"
    sf.write(source, np.full(44100, 1.1), 44100, subtype="FLOAT")
    _, info = decode(source, tmp_path / "out.wav", settings)
    assert info["channels"] == 1
    assert info["samples_at_or_above_full_scale"] == 44100


def test_limits(fixture_audio, tmp_path, settings):
    settings.max_bytes = 1
    with pytest.raises(ReLyricError) as err:
        decode(fixture_audio["original"], tmp_path / "out.wav", settings)
    assert err.value.code == "SIZE_LIMIT"
    settings.max_bytes = 100 * 1024**2
    settings.max_duration = 1
    with pytest.raises(ReLyricError) as err:
        decode(fixture_audio["original"], tmp_path / "out.wav", settings)
    assert err.value.code == "DURATION_LIMIT"


@pytest.mark.parametrize("difference", [-1, 0, 1])
def test_one_sample_alignment(tmp_path, difference):
    source = tmp_path / "stem.wav"
    sf.write(source, np.ones((100 + difference, 2)) * 0.1, 44100, subtype="FLOAT")
    report = align_stem(source, 100, 2, 44100)
    assert report["frames"] == 100
    assert report["trimmed_samples"] == max(0, difference)
    assert report["padded_samples"] == max(0, -difference)


def test_mismatched_stem_rejected(tmp_path):
    source = tmp_path / "stem.wav"
    sf.write(source, np.ones((120, 2)) * 0.1, 44100)
    with pytest.raises(ReLyricError) as err:
        align_stem(source, 100, 2, 44100)
    assert err.value.code == "STEM_ALIGNMENT"


def test_timeout_and_missing_binary(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("test", 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ReLyricError) as err:
        run(["test"], 1)
    assert err.value.code == "TIMEOUT"

    def missing(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(ReLyricError) as err:
        run(["ffmpeg"], 1)
    assert err.value.code == "DEPENDENCY_MISSING"
