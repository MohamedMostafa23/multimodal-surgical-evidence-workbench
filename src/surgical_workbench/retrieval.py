"""Exact cosine retrieval over fixed candidates and immutable frame embeddings."""

import base64
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .contracts import Clip, Manifest
from .research_contracts import (
    EncoderConfig, ResearchQuery, RetrievalHit, RetrievalResponse,
    TextAbstentionDecision, TextAbstentionPolicy,
)


def unit_vectors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim not in {1, 2} or not np.isfinite(values).all():
        raise ValueError("Expected finite embedding vectors")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Embedding vectors must have nonzero norm")
    return values / norms


def fuse_scores(text: np.ndarray, image: np.ndarray, text_weight: float) -> np.ndarray:
    return text_weight * text + (1 - text_weight) * image


def candidates(manifest: Manifest, config: EncoderConfig) -> list[Clip]:
    """Make complete windows inside contiguous observed runs, without using labels."""
    period = manifest.procedure.annotation_period_ms
    frames = manifest.frames
    clips = []
    run_start = 0
    for stop in range(1, len(frames) + 1):
        if stop < len(frames) and frames[stop].timestamp_ms - frames[stop - 1].timestamp_ms == period:
            continue
        for start in range(run_start, stop - config.window_frames + 1, config.stride_frames):
            window = frames[start:start + config.window_frames]
            start_ms = window[0].timestamp_ms
            end_ms = min(window[-1].timestamp_ms + period, manifest.procedure.duration_ms)
            clips.append(Clip(
                id=f"{manifest.procedure.id}.window-{start_ms}-{end_ms}",
                procedure_id=manifest.procedure.id,
                start_ms=start_ms, end_ms=end_ms,
                frame_ids=tuple(frame.id for frame in window),
            ))
        run_start = stop
    return clips


class RetrievalIndex:
    def __init__(
        self, manifests: list[Manifest], embeddings: np.ndarray,
        config: EncoderConfig, index_version: str,
    ):
        self.manifests = manifests
        self.config = config
        self.index_version = index_version
        self.frames = [frame for manifest in manifests for frame in manifest.frames]
        self.frame_rows = {frame.id: row for row, frame in enumerate(self.frames)}
        if len(self.frame_rows) != len(self.frames):
            raise ValueError("Duplicate frame IDs across procedures")
        if len({manifest.procedure.id for manifest in manifests}) != len(manifests):
            raise ValueError("Duplicate procedure IDs")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.frames) or embeddings.shape[1] < 1:
            raise ValueError("Embedding shape must match the indexed frames")
        self.embeddings = unit_vectors(embeddings)
        self.clips = [clip for manifest in manifests for clip in candidates(manifest, config)]
        if not self.clips:
            raise ValueError("No complete candidate windows; inspect gaps and window_frames")
        self.vectors = {}
        self.preview_ids = []
        center_vectors, mean_vectors = [], []
        for clip in self.clips:
            rows = [self.frame_rows[frame_id] for frame_id in clip.frame_ids]
            center = (len(rows) - 1) // 2
            center_vectors.append(self.embeddings[rows[center]])
            mean_vectors.append(self.embeddings[rows].mean(axis=0))
            self.preview_ids.append(clip.frame_ids[center])
        self.vectors["center"] = unit_vectors(np.stack(center_vectors))
        self.vectors["mean"] = unit_vectors(np.stack(mean_vectors))

    @classmethod
    def load(cls, directory: Path) -> "RetrievalIndex":
        metadata = json.loads((directory / "index.json").read_bytes())
        if metadata["schema_version"] != "1.0":
            raise ValueError("Unsupported index schema")
        expected = metadata.pop("index_version")
        actual = "siglip2-" + hashlib.sha256(
            json.dumps(metadata, sort_keys=True).encode()
        ).hexdigest()[:20]
        if expected != actual:
            raise ValueError("Index metadata checksum mismatch")
        vector_path = directory / "frames.npy"
        if hashlib.sha256(vector_path.read_bytes()).hexdigest() != metadata["embeddings_sha256"]:
            raise ValueError("Embedding cache checksum mismatch")
        manifests = [Manifest.model_validate(item) for item in metadata["manifests"]]
        index = cls(
            manifests, np.load(vector_path, allow_pickle=False),
            EncoderConfig.model_validate(metadata["config"]), expected,
        )
        index.metadata = metadata
        index.media = {entry["frame_id"]: entry for entry in metadata["media"]}
        if set(index.media) != set(index.frame_rows):
            raise ValueError("Media catalog does not match the embedding rows")
        return index

    def frame_path(self, frame_id: str) -> Path:
        entry = self.media.get(frame_id)
        if entry is None:
            raise ValueError("Unknown indexed frame")
        path = Path(entry["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Media changed since the index was built; rebuild the index")
        return path

    def search(
        self, query: ResearchQuery, encoder=None, *, text_policy: TextAbstentionPolicy | None = None,
    ) -> RetrievalResponse:
        started = time.perf_counter()
        if query.abstain_low_score and (
            text_policy is None or text_policy.index_version != self.index_version
            or self.config.window_frames != 1
        ):
            raise ValueError("Text abstention requires a matching policy for this frame index")
        excluded_procedure = query.image_procedure_id
        excluded_hash = None
        image_vector = None
        if query.image_frame_id:
            row = self.frame_rows.get(query.image_frame_id)
            if row is None:
                raise ValueError("Unknown reference frame")
            image_vector = self.embeddings[row]
            excluded_procedure = self.frames[row].procedure_id
            if hasattr(self, "media"):
                excluded_hash = self.media[query.image_frame_id]["sha256"]
        elif query.image_base64:
            raw = base64.b64decode(query.image_base64, validate=True)
            excluded_hash = hashlib.sha256(raw).hexdigest()
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    if image.format not in {"PNG", "JPEG"} or image.width * image.height > 16_000_000:
                        raise ValueError("Use a PNG or JPEG with at most 16 million pixels")
                    image_vector = encoder.images([image.convert("RGB")])[0]
            except (UnidentifiedImageError, Image.DecompressionBombError) as error:
                raise ValueError("Invalid or oversized query image") from error
        text_scores = self.cosine_scores(query.pooling, encoder.text(query.text)) if query.text else None
        image_scores = self.cosine_scores(query.pooling, image_vector) if image_vector is not None else None
        weight = query.fusion_text_weight
        scores = (
            fuse_scores(text_scores, image_scores, weight) if weight is not None
            else text_scores if text_scores is not None else image_scores
        )
        eligible = []
        for row, clip in enumerate(self.clips):
            if query.procedure_id and clip.procedure_id != query.procedure_id:
                continue
            if excluded_procedure and clip.procedure_id == excluded_procedure:
                continue
            if excluded_hash and hasattr(self, "media") and any(
                self.media[frame_id]["sha256"] == excluded_hash for frame_id in clip.frame_ids
            ):
                continue
            eligible.append(row)
        ranked = sorted(eligible, key=lambda row: (-float(scores[row]), self.clips[row].id))[:query.top_k]
        decision = None
        withheld = False
        if query.abstain_low_score and ranked:
            top_score = float(np.clip(scores[ranked[0]], -1, 1))
            decision = TextAbstentionDecision(top_score=top_score, threshold=text_policy.threshold)
            withheld = top_score < text_policy.threshold
            if withheld:
                ranked = []
        hits = tuple(RetrievalHit(
            id=f"{self.index_version}.{self.clips[row].id}.{query.pooling}",
            clip=self.clips[row],
            preview_frame_id=self.preview_ids[row],
            score=float(np.clip(scores[row], -1, 1)),
            score_type="weighted_cosine_similarity" if weight is not None else "cosine_similarity",
            modality_scores={
                "text": float(np.clip(text_scores[row], -1, 1)),
                "image": float(np.clip(image_scores[row], -1, 1)),
            } if weight is not None else None,
            description="Retrieved by visual-language similarity. Review the sampled frames to judge the action.",
        ) for row in ranked)
        return RetrievalResponse(
            status="abstained" if withheld else ("ranked" if hits else "empty"),
            reason="below_text_threshold" if withheld else (None if hits else "no_eligible_candidates"),
            model_version=f"{self.config.model_id}@{self.config.revision}",
            index_version=self.index_version, pooling=query.pooling,
            fusion_text_weight=weight,
            text_abstention=decision,
            query_ms=(time.perf_counter() - started) * 1000, results=hits,
        )

    def cosine_scores(self, pooling: str, vector: np.ndarray) -> np.ndarray:
        vector = unit_vectors(vector)
        if vector.shape != (self.embeddings.shape[1],):
            raise ValueError("Query and index embedding dimensions differ")
        return self.vectors[pooling] @ vector
