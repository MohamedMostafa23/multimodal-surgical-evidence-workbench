"""Render README figures from the public aggregate results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(summary, output):
    styles = {"text": "#2554a4", "image": "#087969", "fusion": "#a34224"}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#223348", "text.color": "#17273a", "axes.edgecolor": "#9bacbd",
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    fig.suptitle("Frozen SigLIP2 on the five-procedure subset", fontsize=16, fontweight="bold")
    metrics = ["ap", "recall@1", "recall@5", "recall@10"]
    x = np.arange(len(metrics))
    for offset, (name, color) in enumerate(styles.items(), start=-1):
        axes[0].bar(x + offset * .25, [
            100 * summary["paired"][name][metric] for metric in metrics
        ], .23, color=color, label={"text": "Text", "image": "Image", "fusion": "Image + text"}[name])
    axes[0].set_xticks(x, ["mAP", "R@1", "R@5", "R@10"])
    axes[0].set(ylabel="Score (%)", title=f"Held-out matched retrieval · {summary['paired']['text']['queries']} prompts")
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(-.01, -.12), ncol=3, fontsize=8)
    audit = summary["audit"]
    names = list(audit)
    eligible = [audit[video]["eligible_frames"] for video in names]
    excluded = [audit[video]["available_pngs"] - count for video, count in zip(names, eligible)]
    axes[1].bar(names, eligible, color="#087969", label="Labeled and decoded")
    axes[1].bar(names, excluded, bottom=eligible, color="#b4c3ce", label="Excluded")
    axes[1].set(ylabel="PNG files", title="Archive coverage by procedure")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(-.01, -.12), ncol=2, fontsize=8)
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
    fig.savefig(output / "bounded-retrieval.png", dpi=155, facecolor="white")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.1, 2.45), layout="constrained")
    timings = summary["latency_ms"]
    names = list(timings)
    y = np.arange(len(names))
    axis.barh(y + .17, [timings[name]["p50"] for name in names], .3, color="#2554a4", label="p50")
    axis.barh(y - .17, [timings[name]["p95"] for name in names], .3, color="#087969", label="p95")
    axis.set_yticks(y, names)
    axis.invert_yaxis()
    axis.set_xlabel("Warm query latency (ms)")
    axis.set_title("Local encoding and ranking · RTX 4060 Laptop GPU", loc="left")
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=.2)
    axis.legend(frameon=False)
    fig.savefig(output / "bounded-latency.png", dpi=155, facecolor="white")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
    actions = summary["text_per_action"]
    names = sorted(actions, key=lambda name: actions[name].get("ap", -1), reverse=True)
    y = np.arange(len(names))
    values = [100 * actions[name].get("ap", 0) for name in names]
    axis.barh(y, values, height=.64, color=styles["text"])
    for row, name in enumerate(names):
        if not actions[name]["queries"]:
            axis.text(1, row, "No labeled positive", color="#4b6074", va="center", fontsize=8)
    axis.set_yticks(y, [name.replace("/", " · ").replace("_", " ") for name in names], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Mean average precision (%)")
    axis.set_title("Held-out text retrieval by action", loc="left")
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=.2)
    fig.savefig(output / "bounded-actions.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot(json.loads(args.summary.read_bytes()), args.output)
