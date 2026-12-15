import json
from datetime import date

import pytest
from pydantic import ValidationError
from relyric.contracts import Estimate, MusicAnalysis, RightsManifest, TimeRange
from relyric.errors import ReLyricError
from relyric.rights import require_processing
from relyric.storage import atomic_json, preserve, project_dir, safe_path, sha256


@pytest.mark.parametrize("identifier", ["../escape", "/tmp/escape", "a/b", ".", "", "a" * 65])
def test_project_path_traversal(tmp_path, identifier):
    with pytest.raises(ReLyricError):
        project_dir(tmp_path, identifier)


def test_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ReLyricError):
        safe_path(root, "outside/private.json")


def test_atomic_json_and_immutable_copy(tmp_path, fixture_audio):
    destination = tmp_path / "source.asset"
    digest = sha256(fixture_audio["original"])
    preserve(fixture_audio["original"], destination, digest)
    assert sha256(destination) == digest
    destination.write_bytes(b"tampered")
    with pytest.raises(ReLyricError):
        preserve(fixture_audio["original"], destination, digest)
    path = tmp_path / "record.json"
    atomic_json(path, {"a": 1})
    with pytest.raises(ValueError):
        atomic_json(path, {"a": float("nan")})
    assert json.loads(path.read_text()) == {"a": 1}


@pytest.mark.parametrize(
    "field,value",
    [
        ("private_processing", False),
        ("recording_permission", False),
        ("composition_permission", False),
        ("recording_reuse", False),
        ("approval_state", "unknown"),
        ("expires", date(2000, 1, 1)),
    ],
)
def test_rights_fail_closed(fixture_audio, field, value):
    rights = RightsManifest.model_validate_json(fixture_audio["rights"].read_text())
    setattr(rights, field, value)
    with pytest.raises(ReLyricError):
        require_processing(rights, [sha256(fixture_audio["original"])])


def test_rights_bound_to_audio(fixture_audio):
    rights = RightsManifest.model_validate_json(fixture_audio["rights"].read_text())
    with pytest.raises(ReLyricError) as err:
        require_processing(rights, ["a" * 64])
    assert err.value.code == "RIGHTS_ASSET_MISMATCH"


def test_timestamps_and_unknowns():
    with pytest.raises(ValidationError):
        TimeRange(id="bad", start=2, end=1)
    with pytest.raises(ValidationError):
        Estimate(method="unknown")
    unknown = Estimate(method="none", reason="not measured")
    with pytest.raises(ValidationError):
        MusicAnalysis(duration=1, sample_rate=44100, bpm=unknown, key=unknown, beats=[2])
    with pytest.raises(ValidationError):
        MusicAnalysis(
            duration=1,
            sample_rate=44100,
            bpm=unknown,
            key=unknown,
            vocal_phrases=[TimeRange(id="bad", start=0, end=2)],
        )
    with pytest.raises(ValidationError):
        Estimate(method="x", value=float("nan"))
