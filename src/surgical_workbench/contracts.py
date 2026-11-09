"""Versioned data shared by importers, search, evaluation, and playback."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Millis = Annotated[int, Field(strict=True, ge=0)]
PositiveMillis = Annotated[int, Field(strict=True, gt=0)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Action(Contract):
    instrument: Text
    verb: Text
    target: Text


class Procedure(Contract):
    id: Identifier
    dataset: Identifier
    partition: Literal["demo", "train", "validation", "test"]
    duration_ms: PositiveMillis
    playback: Literal["sampled_frames", "native_video"]
    annotation_period_ms: PositiveMillis


class Frame(Contract):
    id: Identifier
    procedure_id: Identifier
    source_index: Annotated[int, Field(strict=True, ge=0)]
    timestamp_ms: Millis
    actions: tuple[Action, ...] = ()


class Clip(Contract):
    id: Identifier
    procedure_id: Identifier
    start_ms: Millis
    end_ms: PositiveMillis
    frame_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_interval(self) -> Self:
        if self.end_ms <= self.start_ms:
            raise ValueError("clip end must follow start")
        return self


class Manifest(Contract):
    schema_version: Literal["1.0"]
    procedure: Procedure
    frames: Annotated[tuple[Frame, ...], Field(min_length=1)]
    clips: tuple[Clip, ...] = ()

    @model_validator(mode="after")
    def validate_timeline(self) -> Self:
        frames = {frame.id: frame for frame in self.frames}
        if len(frames) != len(self.frames):
            raise ValueError("duplicate frame ID")
        if len({clip.id for clip in self.clips}) != len(self.clips):
            raise ValueError("duplicate clip ID")

        previous_index = previous_time = -1
        for frame in self.frames:
            if frame.procedure_id != self.procedure.id:
                raise ValueError("frame belongs to another procedure")
            if frame.source_index <= previous_index or frame.timestamp_ms <= previous_time:
                raise ValueError("frames must be ordered by unique index and timestamp")
            if frame.timestamp_ms >= self.procedure.duration_ms:
                raise ValueError("frame outside procedure")
            previous_index, previous_time = frame.source_index, frame.timestamp_ms

        for clip in self.clips:
            if clip.procedure_id != self.procedure.id:
                raise ValueError("clip belongs to another procedure")
            if clip.end_ms > self.procedure.duration_ms:
                raise ValueError("clip outside procedure")
            previous_time = -1
            for frame_id in clip.frame_ids:
                frame = frames.get(frame_id)
                if frame is None:
                    raise ValueError("unknown clip frame")
                if frame.timestamp_ms <= previous_time:
                    raise ValueError("clip frames must be ordered and unique")
                if not clip.start_ms <= frame.timestamp_ms < clip.end_ms:
                    raise ValueError("clip frame outside half-open interval")
                previous_time = frame.timestamp_ms
        return self


class Query(Contract):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)] | None = None
    image_frame_id: Identifier | None = None
    procedure_id: Identifier | None = None

    @model_validator(mode="after")
    def require_modality(self) -> Self:
        if self.text is None and self.image_frame_id is None:
            raise ValueError("a text or image query is required")
        return self


class Evidence(Contract):
    id: Identifier
    clip: Clip
    action: Action
    source: Literal["synthetic_fixture", "model_prediction"]
    supporting_frame_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    preview_frame_id: Identifier
    description: Text
    confidence: Annotated[float, Field(ge=0, le=1)] | None = None

    @model_validator(mode="after")
    def validate_support(self) -> Self:
        support = set(self.supporting_frame_ids)
        if len(support) != len(self.supporting_frame_ids) or not support.issubset(self.clip.frame_ids):
            raise ValueError("supporting frames must be unique members of the clip")
        if self.preview_frame_id not in support:
            raise ValueError("preview must be a supporting frame")
        return self


class SearchResponse(Contract):
    status: Literal["matched", "abstained"]
    reason: Literal["unsupported_query", "unsupported_modality", "no_matching_interval"] | None = None
    model_version: Identifier
    index_version: Identifier
    evidence: tuple[Evidence, ...] = ()

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.status == "matched" and (self.reason is not None or not self.evidence):
            raise ValueError("matched responses require evidence")
        if self.status == "abstained" and (self.reason is None or self.evidence):
            raise ValueError("abstention requires a reason and no evidence")
        return self
