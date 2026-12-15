import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    workspace: Path = Path("workspace")
    sample_rate: Literal[44100, 48000] = 44100
    max_bytes: int = Field(default=100 * 1024**2, gt=0, le=2 * 1024**3)
    max_duration: float = Field(default=600, gt=0, le=3600)
    decode_timeout: int = Field(default=120, ge=1)
    model_timeout: int = Field(default=1800, ge=1)
    device: str = Field(default="cpu", pattern=r"^(cpu|cuda(:[0-9]+)?)$")
    threads: int = Field(default=2, ge=1, le=32)

    @classmethod
    def load(cls, path: Path | None = None, workspace: Path | None = None):
        path = path or (Path(os.environ["RELYRIC_CONFIG"]) if os.getenv("RELYRIC_CONFIG") else None)
        data = json.loads(path.read_text()) if path else {}
        if os.getenv("RELYRIC_WORKSPACE"):
            data["workspace"] = os.environ["RELYRIC_WORKSPACE"]
        if workspace is not None:
            data["workspace"] = workspace
        return cls.model_validate(data)
