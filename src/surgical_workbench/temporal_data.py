"""V2 four-second candidates over the bounded study's immutable frame cache."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cholect50 import BOUNDED_PARTITIONS, BOUNDED_PROTOCOL
from .contracts import Clip, Frame
from .retrieval import RetrievalIndex, candidates

REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
WINDOW = 4
CENTER = 1  # Earlier middle sample, matching the v1 center convention.


@dataclass(frozen=True)
class Window:
    clip: Clip
    persistent: frozenset[str]
    observed: frozenset[str]

    def hard_negative(self, action: str) -> bool:
        instrument = action.split("/")[0]
        return action not in self.observed and any(
            label.split("/")[0] == instrument for label in self.observed
        )


@dataclass(frozen=True)
class TemporalSplit:
    partition: str
    index_version: str
    windows: tuple[Window, ...]
    features: np.ndarray  # [candidate, second, embedding dimension]


def complete_actions(frame: Frame) -> frozenset[str]:
    return frozenset(
        f"{a.instrument}/{a.verb}/{a.target}" for a in frame.actions
        if a.verb != "null_verb" and a.target != "null_target"
    )


def build_splits(index: RetrievalIndex, *, test: bool = False) -> dict[str, TemporalSplit]:
    """Require the full development cache or, explicitly, the separate test cache."""
    roles = ("test",) if test else ("train", "validation")
    expected = {f"{BOUNDED_PROTOCOL}.{video}": role
                for video, role in BOUNDED_PARTITIONS.items() if role in roles}
    actual = {m.procedure.id: m.procedure.partition for m in index.manifests}
    if actual != expected:
        raise ValueError("Unexpected procedure split")
    if index.config.revision != REVISION or index.config.window_frames != 1:
        raise ValueError("Expected the pinned SigLIP2 single-frame cache")
    config = index.config.model_copy(update={"window_frames": WINDOW, "stride_frames": 1})
    splits = {}
    for role in roles:
        windows = []
        rows = []
        for manifest in sorted(index.manifests, key=lambda m: m.procedure.id):
            p = manifest.procedure
            if p.partition != role:
                continue
            if (p.dataset != BOUNDED_PROTOCOL or p.playback != "sampled_frames"
                    or p.annotation_period_ms != 1000 or any(
                        f.timestamp_ms != 1000 * f.source_index for f in manifest.frames)):
                raise ValueError("Expected aligned bounded 1 fps observations")
            for clip in candidates(manifest, config):
                if clip.end_ms - clip.start_ms != WINDOW * 1000:
                    raise ValueError("Truncated four-second interval")
                order = [index.frame_rows[key] for key in clip.frame_ids]
                labels = [complete_actions(index.frames[i]) for i in order]
                windows.append(Window(clip, frozenset.intersection(*labels), frozenset.union(*labels)))
                rows.append(order)
        if not rows:
            raise ValueError(f"No consecutive four-frame windows for {role}")
        splits[role] = TemporalSplit(role, index.index_version, tuple(windows), index.embeddings[rows])
    return splits


if __name__ == "__main__":
    cache = RetrievalIndex.load(Path("artifacts/bounded-development"))
    for split in build_splits(cache).values():
        positives = sum(bool(w.persistent) for w in split.windows)
        actions = {a for w in split.windows for a in w.persistent}
        print(split.partition, split.index_version, split.features.shape,
              positives, "windows with persistent labels,", len(actions), "distinct actions")
