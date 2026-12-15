import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .contracts import Artifact
from .errors import ReLyricError


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def safe_path(root: Path, key: str) -> Path:
    path = root / key
    if Path(key).is_absolute() or ".." in Path(key).parts:
        raise ReLyricError("UNSAFE_PATH", "Path must be project-relative")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ReLyricError("UNSAFE_PATH", "Path escapes the project")
    # Refuse symlinks even when their targets happen to be inside the project.
    for part in [path, *path.parents]:
        if part == root.parent:
            break
        if part.is_symlink():
            raise ReLyricError("UNSAFE_PATH", "Project paths cannot be symbolic links")
    return path


def project_dir(workspace: Path, project_id: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", project_id):
        raise ReLyricError("INVALID_PROJECT_ID", "Use 1–64 letters, digits, underscores or hyphens")
    return safe_path(workspace, f"projects/{project_id}")


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def preserve(source: Path, destination: Path, expected_hash: str):
    if destination.exists():
        if sha256(destination) != expected_hash:
            raise ReLyricError("INTEGRITY_ERROR", "Existing immutable source was modified")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".copy-", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temp)
        if sha256(Path(temp)) != expected_hash:
            raise ReLyricError("INPUT_CHANGED", "Source changed while being copied")
        os.replace(temp, destination)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_audio(path: Path, audio: np.ndarray, sample_rate: int):
    """Byte-reproducible float32 WAV. libsndfile stamps the current time into its header,
    which would make identical audio hash differently on every run."""
    wavfile.write(path, sample_rate, np.ascontiguousarray(audio, dtype=np.float32))


def artifact(root: Path, path: Path, stage: str) -> Artifact:
    digest = sha256(path)
    return Artifact(
        artifact_id=f"sha256:{digest}",
        stage=stage,
        storage_key=path.relative_to(root).as_posix(),
        sha256=digest,
        bytes=path.stat().st_size,
    )
