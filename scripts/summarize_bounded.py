"""Publish aggregate metrics and build a local timestamped inspection gallery."""

import argparse
import html
import json
from pathlib import Path

from surgical_workbench.retrieval import RetrievalIndex


def examples(report, index):
    examples = {}
    for row in report["rows"]:
        ranked = row["text"]["top"]
        if not ranked or not row["text"]["positives"]:
            continue
        top = ranked[0]
        frame = index.frames[index.frame_rows[top["frame_id"]]]
        labels = [f"{a.instrument}/{a.verb}/{a.target}" for a in frame.actions]
        same_instrument = any(label.split("/")[0] == row["action"].split("/")[0] for label in labels)
        if top["relevant"]:
            category = "Top-ranked match"
        elif same_instrument:
            category = "Same-instrument miss"
        else:
            continue
        if category not in examples:
            examples[category] = {
                "query": row["prompt"], "expected": row["action"], "observed": labels,
                "procedure": frame.procedure_id.rsplit(".", 1)[-1],
                "second": top["second"], "score": top["score"],
                "first_relevant_rank": next(
                    (rank for rank, hit in enumerate(ranked, 1) if hit["relevant"]), None,
                ),
                "frame_id": frame.id,
            }
    return examples


def gallery(items, index):
    cards = []
    for title, row in items.items():
        src = html.escape(index.frame_path(row["frame_id"]).as_uri(), quote=True)
        timestamp = f"{row['second'] // 60:02d}:{row['second'] % 60:02d}"
        description = html.escape(" · ".join(row["observed"]))
        cards.append(
            f"<article><h2>{title}</h2><p>{html.escape(row['query'])}</p>"
            f'<img src="{src}" alt="Sample at {timestamp}" loading="lazy">'
            f"<p>{row['procedure']} · {timestamp} · cosine {row['score']:.3f}</p>"
            f"<p>Dataset annotations: {description}</p></article>"
        )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Bounded study gallery</title>'
        "<style>body{font:16px system-ui;max-width:70rem;margin:2rem auto;padding:0 1rem}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:2rem}"
        "img{width:100%;height:auto}</style><h1>Held-out retrieval gallery</h1>"
        "<p>CholecT50 Challenge Validation archive. Local research media from CAMMA, CC BY-NC-SA 4.0.</p>"
        f"<main>{''.join(cards)}</main></html>"
    )


def summarize(test, validation, development, evaluation, profile, selected):
    summary = {key: value for key, value in test.items() if key != "rows"}
    summary["paired"] = test["paired"].copy()
    summary["paired"]["fusion"] = summary["paired"].pop(f"fusion-{test['settings']['text_weight']}")
    summary["protocol"] = development["protocol"]
    summary["archive_sha256"] = development["archive_sha256"]
    summary["audit"] = {k: v.copy() for k, v in (development["procedures"] | evaluation["procedures"]).items()}
    for row in summary["audit"].values():
        row["distinct_actions"] = len(row.pop("action_frame_counts"))
    summary["duplicate_exclusions_by_action"] = {
        row["action"]: row["duplicate_exclusions"] for row in test["rows"]
    }
    summary["validation"] = {key: validation[key] for key in ("paired", "abstention", "index_build")}
    summary["gallery"] = selected
    summary["latency_ms"] = {
        label: {name: profile["queries"][key][f"{name}_ms"] for name in ("p50", "p95")}
        for label, key in (("Text", "text"), ("Uploaded PNG", "image"), ("Cached reference", "cached_reference"))
    }
    summary["profile_index_bytes"] = profile["index_bytes"]
    summary["profile_model_load_seconds"] = profile["model_load_seconds"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bounded-v1"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    development = json.loads((args.root / "development/audit.json").read_bytes())
    evaluation = json.loads((args.root / "test/audit.json").read_bytes())
    if development["archive_sha256"] != evaluation["archive_sha256"]:
        parser.error("Audit source archives differ")
    test = json.loads((args.runs / "bounded-test.json").read_bytes())
    validation = json.loads((args.runs / "bounded-validation.json").read_bytes())
    profile = json.loads((args.runs / "bounded-profile.json").read_bytes())
    index = RetrievalIndex.load(args.runs / "bounded-test")
    if index.index_version != test["index_version"] or profile["index_version"] != index.index_version:
        parser.error("Profile, results, and gallery must use the same test index")
    selected = examples(test, index)
    (args.runs / "bounded-gallery.html").write_text(gallery(selected, index), encoding="utf-8")
    summary = summarize(test, validation, development, evaluation, profile, selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
