"""Contracts for uncalibrated frozen-encoder retrieval."""

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from .contracts import Clip, Contract, Identifier, Manifest, Text

Cosine = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]


class EncoderConfig(Contract):
    schema_version: Literal["1.0"] = "1.0"
    model_id: Literal["google/siglip2-base-patch16-224"] = "google/siglip2-base-patch16-224"
    revision: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
    window_frames: Annotated[int, Field(strict=True, ge=1, le=64)] = 4
    stride_frames: Annotated[int, Field(strict=True, ge=1, le=64)] = 2
    batch_size: Annotated[int, Field(strict=True, ge=1, le=64)] = 4
    text_template: Literal["this is a photo of {text}."] = "this is a photo of {text}."
    max_text_tokens: Literal[64] = 64


class SourceSpec(Contract):
    manifest: Text
    media_root: Text
    video_id: Annotated[str, StringConstraints(pattern=r"^VID[0-9]{2,3}$")]


class ResearchQuery(Contract):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)] | None = None
    image_frame_id: Identifier | None = None
    image_base64: Annotated[str, StringConstraints(min_length=1, max_length=8_000_000)] | None = None
    image_procedure_id: Identifier | None = None
    fusion_text_weight: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    procedure_id: Identifier | None = None
    pooling: Literal["center", "mean"] = "mean"
    top_k: Annotated[int, Field(strict=True, ge=1, le=50)] = 5
    abstain_low_score: bool = False

    @model_validator(mode="after")
    def validate_modalities(self) -> Self:
        images = sum(value is not None for value in (self.image_frame_id, self.image_base64))
        if self.fusion_text_weight is not None:
            if self.text is None or images != 1:
                raise ValueError("Fusion requires text and exactly one image source")
        elif images + (self.text is not None) != 1:
            raise ValueError("Supply one input, or set fusion_text_weight to compare text and an image")
        if self.image_base64 and not self.image_procedure_id:
            raise ValueError("Uploaded images require their source procedure ID")
        if self.image_procedure_id and not self.image_base64:
            raise ValueError("Source procedure ID applies to an uploaded image")
        if self.abstain_low_score and (images or self.procedure_id):
            raise ValueError("Text abstention requires a text-only query across the entire index")
        return self


class TextAbstentionPolicy(Contract):
    index_version: Identifier
    threshold: Cosine


class TextAbstentionDecision(Contract):
    threshold: Cosine
    top_score: Cosine


class ModalityScores(Contract):
    text: Cosine
    image: Cosine


class RetrievalHit(Contract):
    id: Identifier
    clip: Clip
    preview_frame_id: Identifier
    score: Cosine
    score_type: Literal["cosine_similarity", "weighted_cosine_similarity"] = "cosine_similarity"
    modality_scores: ModalityScores | None = None
    description: Text

    @model_validator(mode="after")
    def validate_preview(self) -> Self:
        if self.preview_frame_id not in self.clip.frame_ids:
            raise ValueError("Preview frame must be a member of the returned clip")
        return self


class RetrievalResponse(Contract):
    status: Literal["ranked", "empty", "abstained"]
    reason: Literal["no_eligible_candidates", "below_text_threshold"] | None = None
    model_version: Text
    index_version: Identifier
    pooling: Literal["center", "mean"]
    fusion_text_weight: float | None = None
    calibration: Literal["uncalibrated"] = "uncalibrated"
    text_abstention: TextAbstentionDecision | None = None
    query_ms: Annotated[float, Field(ge=0)]
    results: tuple[RetrievalHit, ...]

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.status == "ranked" and (not self.results or self.reason is not None):
            raise ValueError("A ranked response requires results and no empty-result reason")
        if self.status == "empty" and (self.results or self.reason != "no_eligible_candidates"):
            raise ValueError("An empty response requires a reason and no results")
        if self.status == "abstained" and (
            self.results or self.reason != "below_text_threshold" or self.text_abstention is None
            or self.text_abstention.top_score >= self.text_abstention.threshold
        ):
            raise ValueError("An abstention requires a score below the threshold and no results")
        return self


class ResearchSession(Contract):
    index_version: Identifier
    model_version: Text
    config: EncoderConfig
    manifests: tuple[Manifest, ...]
    text_abstention_policy: TextAbstentionPolicy | None = None
