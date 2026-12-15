import subprocess
from pathlib import Path

import pytest
from relyric.errors import ReLyricError
from relyric.providers import DemucsResearch, model_worker


def test_model_timeout(monkeypatch, settings, tmp_path):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("worker", 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ReLyricError) as err:
        model_worker("demucs", Path("unused"), tmp_path, Path("unused"), settings)
    assert err.value.code == "MODEL_TIMEOUT"


@pytest.mark.parametrize("stdout", ["", "traceback with private information"])
def test_provider_errors_do_not_echo_private_data(monkeypatch, settings, tmp_path, stdout):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=[], returncode=1, stdout=stdout, stderr="private data"
        ),
    )
    with pytest.raises(ReLyricError) as err:
        model_worker("demucs", Path("unused"), tmp_path, Path("unused"), settings)
    assert err.value.code == "MODEL_FAILED"
    assert "private" not in str(err.value)


def test_untrusted_weights_rejected(settings, tmp_path):
    fake = tmp_path / "untrusted.th"
    fake.write_bytes(b"not a trusted checkpoint")
    with pytest.raises(ReLyricError) as err:
        DemucsResearch(fake, True).separate(Path("unused"), tmp_path, {}, settings)
    assert err.value.code == "MODEL_CHECKSUM"
