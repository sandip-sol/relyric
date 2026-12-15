from pathlib import Path

import pytest
from relyric.config import Settings
from relyric.fixtures import make_fixture


@pytest.fixture(scope="session")
def fixture_audio(tmp_path_factory):
    root = tmp_path_factory.mktemp("audio")
    return {k: Path(v) for k, v in make_fixture(root, duration=8, sample_rate=22050).items()}


@pytest.fixture
def settings(tmp_path):
    return Settings(workspace=tmp_path / "workspace")
