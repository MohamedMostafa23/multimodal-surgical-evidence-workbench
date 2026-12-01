"""Build a versioned local cache and publish it only after successful validation."""

import hashlib
import importlib.metadata
import io
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .cholect50 import BOUNDED_PARTITIONS, BOUNDED_PROTOCOL, FOLD
from .contracts import Manifest
from .research_contracts import EncoderConfig, SourceSpec
from .retrieval import RetrievalIndex, candidates


def build_index(config_path: Path, sources_path: Path, output: Path, device: str) -> dict:
    from .encoder import SiglipEncoder

    config = EncoderConfig.model_validate_json(config_path.read_bytes())
    specs = [SourceSpec.model_validate(item) for item in json.loads(sources_path.read_bytes())]
    if not specs:
        raise ValueError("At least one procedure source is required")
    if output.exists():
        raise FileExistsError(f"Index destination already exists: {output}")
    manifests, media = [], []
    for spec in specs:
        manifest_path = (sources_path.parent / spec.manifest).resolve()
        manifest = Manifest.model_validate_json(manifest_path.read_bytes())
        expected_partition = next(
            (name for name, ids in FOLD["partitions"].items() if spec.video_id in ids), None,
        )
        if manifest.procedure.dataset == BOUNDED_PROTOCOL:
            if BOUNDED_PARTITIONS.get(spec.video_id) != manifest.procedure.partition:
                raise ValueError("Procedure does not match the frozen bounded study split")
        elif expected_partition not in {"train", "validation"} or manifest.procedure.partition != expected_partition:
            raise ValueError("Indexing is restricted to the configured fold 1 train/validation procedures")
        if not manifest.procedure.id.endswith("." + spec.video_id):
            raise ValueError("Procedure and media video IDs differ")
        if manifest.procedure.dataset not in {FOLD["protocol"], "cholect50-challenge-val-pilot", BOUNDED_PROTOCOL}:
            raise ValueError("Expected an ingested CholecT50 manifest")
        if manifest.procedure.playback != "sampled_frames" or manifest.procedure.annotation_period_ms != 1000:
            raise ValueError("This baseline requires sampled-frame playback at 1 fps")
        if any(frame.timestamp_ms != frame.source_index * 1000 for frame in manifest.frames):
            raise ValueError("Frame indices and the sampled clock are misaligned")
        if not candidates(manifest, config):
            raise ValueError(f"No complete windows in {manifest.procedure.id}")
        manifests.append(manifest)
        root = (sources_path.parent / spec.media_root).resolve()
        for frame in manifest.frames:
            path = root / "videos" / spec.video_id / f"{frame.source_index:06d}.png"
            media.append({
                "frame_id": frame.id, "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    if len({manifest.procedure.id for manifest in manifests}) != len(manifests):
        raise ValueError("Duplicate procedure source")
    if len({manifest.procedure.dataset for manifest in manifests}) != 1:
        raise ValueError("Build a separate index for each dataset protocol")

    import torch

    started = time.perf_counter()
    encoder = SiglipEncoder(config, device)
    load_seconds = time.perf_counter() - started
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    encode_started = time.perf_counter()
    batches = []
    for start in range(0, len(media), config.batch_size):
        images = []
        for entry in media[start:start + config.batch_size]:
            path = Path(entry["path"])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("Source media changed while building the index")
            with Image.open(io.BytesIO(raw)) as image:
                images.append(image.convert("RGB"))
        batches.append(encoder.images(images))
    encode_seconds = time.perf_counter() - encode_started
    embeddings = np.concatenate(batches).astype(np.float32)
    # Validate pooling and dimensions before publishing any cache files.
    RetrievalIndex(manifests, embeddings, config, "pending")
    code = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
    ).stdout.strip() or "unavailable"
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False,
    ).stdout.strip()
    metadata = {
        "schema_version": "1.0", "config": config.model_dump(mode="json"),
        "manifests": [manifest.model_dump(mode="json") for manifest in manifests],
        "media": media, "code_revision": code, "working_tree_dirty": bool(dirty),
        "packages": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "numpy", "pillow", "huggingface-hub", "tokenizers",
        )},
        "preprocessing": {
            "image_processor": encoder.processor.image_processor.to_dict(),
            "tokenizer_class": type(encoder.processor.tokenizer).__name__,
            "text_template": config.text_template, "max_text_tokens": config.max_text_tokens,
            "padding": "max_length", "truncation": True, "lowercase": True,
            "embedding_normalization": "l2_float32",
        },
        "build": {
            "device": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
            "platform": platform.platform(), "precision": "float32",
            "model_load_seconds": load_seconds, "encode_seconds": encode_seconds,
            "frames_per_second": len(media) / encode_seconds, "frames": len(media),
            "embedding_bytes": embeddings.nbytes,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = output.parent.resolve()
    staging = Path(tempfile.mkdtemp(prefix=".index-", dir=staging_parent)).resolve()
    try:
        np.save(staging / "frames.npy", embeddings, allow_pickle=False)
        metadata["embeddings_sha256"] = hashlib.sha256((staging / "frames.npy").read_bytes()).hexdigest()
        metadata["index_version"] = "siglip2-" + hashlib.sha256(
            json.dumps(metadata, sort_keys=True).encode()
        ).hexdigest()[:20]
        (staging / "index.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        RetrievalIndex.load(staging)
        staging.rename(output)
    finally:
        if staging.parent != staging_parent:
            raise ValueError("Unexpected index staging directory")
        if staging.exists():
            shutil.rmtree(staging)
    return {"index_version": metadata["index_version"], **metadata["build"]}
