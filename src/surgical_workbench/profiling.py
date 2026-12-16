"""Reproduce a small local runtime profile without treating it as an accuracy study."""

import base64
import platform
import time
from pathlib import Path

import numpy as np

from .research_contracts import ResearchQuery
from .retrieval import RetrievalIndex


def profile_index(directory: Path, device: str, repetitions: int, modality: str | None = None) -> dict:
    import torch

    from .encoder import SiglipEncoder

    started = time.perf_counter()
    index = RetrievalIndex.load(directory)
    index_seconds = time.perf_counter() - started
    started = time.perf_counter()
    encoder = SiglipEncoder(index.config, device)
    if device == "cuda":
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    prompt = "a grasper retracting the gallbladder"
    first = index.frames[0]
    upload = {
        "image_base64": base64.b64encode(index.frame_path(first.id).read_bytes()).decode(),
        "image_procedure_id": first.procedure_id,
    }
    queries = {
        "text": ResearchQuery(text=prompt),
        "image": ResearchQuery(**upload),
        "cached_reference": ResearchQuery(image_frame_id=first.id),
        "fusion_upload": ResearchQuery(text=prompt, fusion_text_weight=0.5, **upload),
        "fusion_cached": ResearchQuery(text=prompt, fusion_text_weight=0.5, image_frame_id=first.id),
    }
    if modality is not None:
        queries = {modality: queries[modality]}
    reports = {}
    for modality, query in queries.items():
        first_ms = index.search(query, encoder).query_ms
        measurements = [index.search(query, encoder).query_ms for _ in range(repetitions)]
        reports[modality] = {
            "first_query_ms": first_ms, "first_in_process": not reports,
            "repetitions": repetitions, "warmup_queries": 1,
            "p50_ms": float(np.percentile(measurements, 50)),
            "p95_ms": float(np.percentile(measurements, 95)),
            "samples_ms": measurements,
            "input": {
                "text": "text encoded live", "image": "PNG decoded and encoded live",
                "cached_reference": "cached indexed reference embedding",
                "fusion_upload": "text and PNG encoded live",
                "fusion_cached": "text encoded live and cached reference embedding",
            }[modality],
        }
    return {
        "schema_version": "1.1", "index_version": index.index_version,
        "model_version": f"{index.config.model_id}@{index.config.revision}",
        "note": "Small functional pilot. Timings exclude HTTP, browser rendering, and model download.",
        "platform": platform.platform(),
        "device": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
        "index_load_seconds": index_seconds,
        "model_load_seconds": load_seconds,
        "index_bytes": sum(path.stat().st_size for path in directory.iterdir() if path.is_file()),
        "frame_count": len(index.frames), "procedure_count": len(index.manifests),
        "candidate_count": len(index.clips), "queries": reports,
        "build": index.metadata["build"],
    }
