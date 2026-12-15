from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal["1.0"] = "1.0"


class RightsManifest(Contract):
    owner: str = Field(min_length=1)
    track: str = Field(min_length=1)
    source: str = Field(min_length=1)
    recording_permission: bool
    composition_permission: bool
    lyrics_adaptation_permission: bool
    private_processing: bool
    recording_reuse: bool
    allowed_modifications: list[str]
    distribution_territories: list[str] = Field(default_factory=list)
    commercial_use: bool = False
    public_distribution: bool = False
    external_processing: bool = False
    training: bool = False
    voice_consent: Literal["not_requested", "approved", "unknown"] = "not_requested"
    expires: date | None = None
    evidence: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    approval_state: Literal["approved", "unknown", "rejected"]
    # Bind permissions to bytes, including supplied stems, not just a filename.
    asset_sha256: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def hashes(self):
        import re

        if any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in self.asset_sha256):
            raise ValueError("asset_sha256 must contain lowercase SHA-256 digests")
        return self


class Estimate(Contract):
    value: float | str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    method: str
    reason: str | None = None

    @model_validator(mode="after")
    def unknown_reason(self):
        if self.value is None and not self.reason:
            raise ValueError("Unknown estimates require a reason")
        return self


class TimeRange(Contract):
    id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class PitchPoint(Contract):
    sample_index: int = Field(ge=0)
    time: float = Field(ge=0)
    hz: float = Field(gt=0)


class TranscriptionSegment(TimeRange):
    text: str
    human_corrected: bool = False


class MusicAnalysis(Contract):
    duration: float = Field(gt=0)
    sample_rate: int = Field(gt=0)
    bpm: Estimate
    key: Estimate
    beats: list[float] = Field(default_factory=list)
    downbeats: list[float] | None = None
    chords: list[TimeRange] = Field(default_factory=list)
    sections: list[TimeRange] = Field(default_factory=list)
    vocal_phrases: list[TimeRange] = Field(default_factory=list)
    pitch_contour: list[PitchPoint] = Field(default_factory=list)
    transcription: list[TranscriptionSegment] | None = None
    unavailable: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    versions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def bounds(self):
        if any(t < 0 or t > self.duration for t in self.beats):
            raise ValueError("Beat outside recording")
        if self.beats != sorted(set(self.beats)):
            raise ValueError("Beats must be strictly increasing")
        if self.downbeats and any(t < 0 or t > self.duration for t in self.downbeats):
            raise ValueError("Downbeat outside recording")
        for group in (self.chords, self.sections, self.vocal_phrases, self.transcription or []):
            if any(r.end > self.duration + 1 / self.sample_rate for r in group):
                raise ValueError("Time range outside recording")
        if any(
            p.time > self.duration
            or abs(p.sample_index / self.sample_rate - p.time) > 1 / self.sample_rate
            for p in self.pitch_contour
        ):
            raise ValueError("Invalid pitch timestamp/sample index")
        return self


class Artifact(Contract):
    artifact_id: str
    stage: str
    storage_key: str
    sha256: str
    bytes: int = Field(ge=0)
    created_at: str = Field(default_factory=now)


class Job(Contract):
    job_id: str
    stage: str
    state: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    progress: float = Field(ge=0, le=1)
    attempt: int = Field(ge=1)
    input_config_hash: str
    dependency_ids: list[str] = Field(default_factory=list)
    error: dict | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)


class ProjectManifest(Contract):
    project_id: str
    input_sha256: str
    original_source: str
    owner: str
    rights_status: str
    rights: RightsManifest
    language: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    duration: float | None = None
    original_metadata: dict = Field(default_factory=dict)
    settings: dict
    artifacts: dict[str, Artifact] = Field(default_factory=dict)
    stages: dict[str, Job] = Field(default_factory=dict)
    provenance: dict = Field(default_factory=dict)
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
