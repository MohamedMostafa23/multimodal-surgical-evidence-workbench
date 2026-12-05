"""Fit on validation and evaluate frozen settings on separate procedure indices."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from surgical_workbench.cholect50 import BOUNDED_PARTITIONS, BOUNDED_PROTOCOL
from surgical_workbench.encoder import SiglipEncoder
from surgical_workbench.retrieval import RetrievalIndex, fuse_scores

WEIGHTS = (0.25, 0.5, 0.75)
KS = (1, 5, 10)


def action_set(frame):
    return {f"{a.instrument}/{a.verb}/{a.target}" for a in frame.actions}


def load_split(directory, expected):
    index = RetrievalIndex.load(directory)
    if index.config.window_frames != 1 or any(
        m.procedure.dataset != BOUNDED_PROTOCOL for m in index.manifests
    ):
        raise ValueError("Expected bounded protocol with one frame per candidate")
    procedures = {m.procedure.id.rsplit(".", 1)[-1] for m in index.manifests}
    if procedures != expected:
        raise ValueError(f"Expected procedures {sorted(expected)}")
    return index


def difference_hash(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes()


def hashes(index, frames):
    return [int.from_bytes(difference_hash(index.frame_path(frame.id)), "big") for frame in frames]


def rank(scores, relevant, frames, mask):
    rows = np.flatnonzero(mask)
    order = rows[np.argsort(-scores[rows], kind="stable")]
    matches = relevant[order]
    positives = int(matches.sum())
    first = [
        {"frame_id": frames[row].id, "second": frames[row].source_index,
         "score": float(scores[row]), "relevant": bool(relevant[row])}
        for row in order[:10]
    ]
    metrics = {}
    if positives:
        metrics = {f"recall@{k}": float(matches[:k].sum() / positives) for k in KS}
        metrics["ap"] = float((np.cumsum(matches) / np.arange(1, len(matches) + 1))[matches].mean())
        metrics["hit@1"] = float(matches[0])
    return {"positives": positives, "metrics": metrics, "top": first}


def summarize(results):
    eligible = [r["metrics"] for r in results if r["positives"]]
    if not eligible:
        return {"queries": 0}
    return {
        "queries": len(eligible),
        **{key: float(np.mean([m[key] for m in eligible])) for key in eligible[0]},
    }


def abstention(records, threshold):
    supported = [score for score, yes in records if yes]
    unsupported = [score for score, yes in records if not yes]
    return {
        "supported": len(supported), "unsupported": len(unsupported),
        "supported_acceptance": sum(score >= threshold for score in supported) / len(supported),
        "unsupported_acceptance": sum(score >= threshold for score in unsupported) / len(unsupported),
    }


def evaluate(reference, gallery, selects, probes, device, frozen):
    encoder = SiglipEncoder(gallery.config, device)
    if reference.config != gallery.config:
        raise ValueError("Reference and gallery must use identical encoder configuration")
    frames = [f for f in gallery.frames if f.procedure_id.rsplit(".", 1)[-1] in selects]
    vectors = gallery.embeddings[[gallery.frame_rows[f.id] for f in frames]]
    gallery_labels = [action_set(f) for f in frames]
    gallery_hashes = hashes(gallery, frames)
    gallery_sha = [gallery.media[f.id]["sha256"] for f in frames]
    references = [f for f in reference.frames if f.procedure_id.rsplit(".", 1)[-1] in {"VID68", "VID70"}]
    reference_labels = [action_set(f) for f in references]
    all_rows = np.ones(len(frames), dtype=bool)
    weights = WEIGHTS if frozen is None else (frozen["text_weight"],)
    rows, controls, text_times = [], [], []
    encoder.text("warm up the text tower")
    for action, prompts in probes["answerable_probes"].items():
        relevant = np.array([action in labels for labels in gallery_labels])
        ref_frame = next((f for f, labels in zip(references, reference_labels) if action in labels), None)
        if ref_frame is None:
            raise ValueError(f"No development reference frame for {action}")
        ref_hash = int.from_bytes(difference_hash(reference.frame_path(ref_frame.id)), "big")
        ref_sha = reference.media[ref_frame.id]["sha256"]
        allowed = np.array([
            (ref_hash ^ image_hash).bit_count() > 4 and image_sha != ref_sha
            for image_hash, image_sha in zip(gallery_hashes, gallery_sha)
        ])
        image_scores = vectors @ reference.embeddings[reference.frame_rows[ref_frame.id]]
        for prompt in prompts:
            start = time.perf_counter()
            text_scores = vectors @ encoder.text(prompt)
            text_times.append((time.perf_counter() - start) * 1000)
            paired = {"text": rank(text_scores, relevant, frames, allowed),
                      "image": rank(image_scores, relevant, frames, allowed)}
            for weight in weights:
                paired[f"fusion-{weight}"] = rank(
                    fuse_scores(text_scores, image_scores, weight), relevant, frames, allowed,
                )
            rows.append({
                "action": action, "prompt": prompt, "reference": ref_frame.id,
                "duplicate_exclusions": int((~allowed).sum()),
                "text": rank(text_scores, relevant, frames, all_rows), "paired": paired,
                "per_procedure": {
                    video: rank(text_scores, relevant, frames, np.array([
                        f.procedure_id.endswith("." + video) for f in frames
                    ]))
                    for video in selects
                },
            })
            controls.append((float(text_scores.max()), bool(relevant.any())))
    for prompt in probes["out_of_vocabulary_probes"]:
        peak = float((vectors @ encoder.text(prompt)).max())
        controls.append((peak, False))
    if frozen is None:
        weight = max(weights, key=lambda x: summarize(
            [row["paired"][f"fusion-{x}"] for row in rows]
        )["ap"])
        scores = sorted({score for score, _ in controls})
        thresholds = [scores[0], 1.0, *((a + b) / 2 for a, b in zip(scores, scores[1:]))]

        def threshold_objective(value):
            rates = abstention(controls, value)
            return (rates["supported_acceptance"] - rates["unsupported_acceptance"], value)

        frozen = {"text_weight": weight, "text_threshold": max(thresholds, key=threshold_objective)}
    fusion = f"fusion-{frozen['text_weight']}"
    return {
        "index_version": gallery.index_version,
        "reference_index_version": reference.index_version,
        "checkpoint": gallery.config.model_id, "revision": gallery.config.revision,
        "code_revision": gallery.metadata["code_revision"],
        "index_build": gallery.metadata["build"],
        "gallery_frames": len(frames), "settings": frozen,
        "text": summarize([row["text"] for row in rows]),
        "paired": {key: summarize([row["paired"][key] for row in rows])
                   for key in ("text", "image", fusion)},
        "text_per_procedure": {
            video: summarize([row["per_procedure"][video] for row in rows]) for video in selects
        },
        "text_per_action": {
            action: summarize([row["text"] for row in rows if row["action"] == action])
            for action in probes["answerable_probes"]
        },
        "abstention": abstention(controls, frozen["text_threshold"]),
        "text_query_ms": {"p50": float(np.percentile(text_times, 50)), "p95": float(np.percentile(text_times, 95))},
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--queries", type=Path, default=Path("configs/bounded-queries.json"))
    parser.add_argument("--settings", type=Path, help="Frozen validation result required for test")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    query_bytes = args.queries.read_bytes()
    query_hash = hashlib.sha256(query_bytes).hexdigest()
    probes = json.loads(query_bytes)
    validation_ids = {v for v, role in BOUNDED_PARTITIONS.items() if role == "validation"}
    dev_ids = {v for v, role in BOUNDED_PARTITIONS.items() if role != "test"}
    reference = load_split(args.reference, dev_ids)
    if args.settings:
        validation = json.loads(args.settings.read_bytes())
        if (validation["gallery_procedures"] != sorted(validation_ids)
                or validation["query_sha256"] != query_hash
                or validation["reference_index_version"] != reference.index_version):
            parser.error("Settings must come from this reference index and query set on validation")
        ids = {v for v, role in BOUNDED_PARTITIONS.items() if role == "test"}
        gallery = load_split(args.gallery, ids)
        frozen = validation["settings"]
    else:
        if args.gallery.resolve() != args.reference.resolve():
            parser.error("Validation uses the development index as both arguments")
        ids, gallery, frozen = validation_ids, reference, None
    report = evaluate(reference, gallery, sorted(ids), probes, args.device, frozen)
    report.update(gallery_procedures=sorted(ids), query_sha256=query_hash)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))
