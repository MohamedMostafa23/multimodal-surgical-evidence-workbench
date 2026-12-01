"""Validate one authorized CholecT50 export without opening the held-out split."""

import json
import re
from pathlib import Path

from .contracts import Action, Frame, Manifest, Procedure

FOLD = json.loads(Path(__file__).with_name("fold1.json").read_bytes())
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHALLENGE_PILOT_IDS = {"VID68", "VID70", "VID73", "VID74", "VID75"}
BOUNDED_PROTOCOL = "cholect50-challenge-val-bounded-v1"
BOUNDED_PARTITIONS = {
    "VID68": "train", "VID70": "train", "VID73": "validation", "VID74": "test", "VID75": "test",
}


def load_procedure(
    root: Path, video_id: str, *, challenge_pilot: bool = False, bounded: bool = False,
) -> Manifest:
    partition = next(
        (name for name, videos in FOLD["partitions"].items() if video_id in videos),
        None,
    )
    if partition not in {"train", "validation"}:
        raise ValueError("F0 accepts only train or validation procedures from official fold 1")
    if (challenge_pilot or bounded) and video_id not in CHALLENGE_PILOT_IDS:
        raise ValueError("Expected a procedure in the official Challenge Validation archive")

    payload = json.loads((root / "labels" / f"{video_id}.json").read_bytes())
    if payload["video"] != int(video_id[3:]) or payload["fps"] != 1:
        raise ValueError("Expected matching video ID and annotation rate of 1 fps")

    image_dir = root / "videos" / video_id
    paths = sorted(image_dir.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG frames under {image_dir}")
    if any(re.fullmatch(r"[0-9]{6}\.png", path.name) is None for path in paths):
        raise ValueError("Expected six-digit CholecT50 PNG filenames")
    indices = [int(path.stem) for path in paths]
    annotations = payload["annotations"]
    if not (challenge_pilot or bounded):
        expected = list(range(payload["num_frames"]))
        if indices != expected or set(annotations) != {str(index) for index in expected}:
            raise ValueError("Expected complete, zero-based frame/annotation pairs at 1 fps")

    dataset = "cholect50-challenge-val-pilot" if challenge_pilot else FOLD["protocol"]
    if bounded:
        dataset, partition = BOUNDED_PROTOCOL, BOUNDED_PARTITIONS[video_id]
    procedure_id = f"{dataset}.{video_id}"
    categories = payload["categories"]["triplet"]
    frames = []
    for path, index in zip(paths, indices, strict=True):
        with path.open("rb") as image:
            if image.read(8) != PNG_SIGNATURE:
                raise ValueError(f"Invalid PNG signature: {path.name}")
        rows = annotations.get(str(index))
        if rows is None:
            raise ValueError(f"Missing annotation key for {path.name}")
        actions = []
        for row in rows:
            triplet = int(row[0])
            if triplet == -1:
                continue
            instrument, verb, target = categories[str(triplet)].split(",")
            action = Action(instrument=instrument, verb=verb, target=target)
            if action not in actions:
                actions.append(action)
        frames.append(Frame(
            id=f"{procedure_id}.f{index:06d}",
            procedure_id=procedure_id,
            source_index=index,
            timestamp_ms=index * 1000,
            actions=actions,
        ))
    return Manifest(
        schema_version="1.0",
        procedure=Procedure(
            id=procedure_id,
            dataset=dataset,
            partition=partition,
            duration_ms=frames[-1].timestamp_ms + 1000,
            playback="sampled_frames",
            annotation_period_ms=1000,
        ),
        frames=frames,
    )
