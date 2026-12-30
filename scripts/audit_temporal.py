"""Audit four consecutive annotated seconds without opening held-out procedures."""

import json
from pathlib import Path

from surgical_workbench.cholect50 import BOUNDED_PARTITIONS, BOUNDED_PROTOCOL
from surgical_workbench.contracts import Manifest


def audit(manifest: Manifest) -> dict:
    procedure = manifest.procedure
    if procedure.annotation_period_ms != 1000 or procedure.playback != "sampled_frames":
        raise ValueError("Expected 1 fps sampled frames")
    if procedure.partition not in {"train", "validation"}:
        raise ValueError("Development audit excludes held-out procedures")
    labels = {}
    for frame in manifest.frames:
        if frame.timestamp_ms != frame.source_index * 1000:
            raise ValueError("Source index and timestamp disagree")
        labels[frame.source_index] = {
            (a.instrument, a.verb, a.target) for a in frame.actions
            if a.verb != "null_verb" and a.target != "null_target"
        }

    starts = [i for i in sorted(labels) if all(i + j in labels for j in range(4))]
    # Earliest finish maximizes the number of disjoint equal-length intervals.
    available = disjoint = persistent = changed = 0
    actions = set()
    for start in starts:
        if start >= available:
            disjoint += 1
            available = start + 4
        sequence = [labels[start + j] for j in range(4)]
        common = set.intersection(*sequence)
        actions.update(common)
        persistent += bool(common)
        changed += any(row != sequence[0] for row in sequence[1:])
    return dict(frames=len(labels), windows=len(starts), disjoint=disjoint,
                persistent_windows=persistent, distinct_persistent_actions=len(actions),
                changed_windows=changed)


def development_audit(root: Path) -> dict:
    results = {}
    for video, role in BOUNDED_PARTITIONS.items():
        if role == "test":
            continue
        manifest = Manifest.model_validate_json((root / f"manifest-{video}.json").read_bytes())
        p = manifest.procedure
        if (p.dataset, p.id, p.partition) != (BOUNDED_PROTOCOL, f"{BOUNDED_PROTOCOL}.{video}", role):
            raise ValueError(f"Unexpected protocol, procedure or partition for {video}")
        results[video] = audit(manifest)
    return results


if __name__ == "__main__":
    print(json.dumps(development_audit(Path("data/bounded-v1/development")), indent=2))
