"""Audit and extract labeled, decodable frames from the public challenge ZIP."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

from surgical_workbench.cholect50 import BOUNDED_PARTITIONS, BOUNDED_PROTOCOL, load_procedure

from download_pilot import BASE


def prepare(archive_path, root, phase):
    root.mkdir(parents=True, exist_ok=True)
    audit = {}
    sources = []
    with zipfile.ZipFile(archive_path) as archive:
        for name in ("LICENSE", "README.md"):
            (root / name).write_bytes(archive.read(BASE + name))
        for video, partition in BOUNDED_PARTITIONS.items():
            if (partition == "test") != (phase == "test"):
                continue
            labels_path = f"labels/{video}.json"
            label_bytes = archive.read(BASE + labels_path)
            annotations = json.loads(label_bytes)["annotations"]
            names = sorted(
                name for name in archive.namelist()
                if name.startswith(BASE + f"videos/{video}/") and name.endswith(".png")
            )
            frame_dir = root / "videos" / video
            frame_dir.mkdir(parents=True, exist_ok=True)
            available_keys, accepted = set(), set()
            counts = dict.fromkeys(("noncanonical_filenames", "unpaired_images", "invalid_images"), 0)
            for name in names:
                filename = name.rsplit("/", 1)[-1]
                if not re.fullmatch(r"[0-9]{6}\.png", filename):
                    counts["noncanonical_filenames"] += 1
                    continue
                key = str(int(filename[:-4]))
                if key in available_keys:
                    raise ValueError(f"Duplicate image for {video} / {key}")
                available_keys.add(key)
                if key not in annotations:
                    counts["unpaired_images"] += 1
                    continue
                raw = archive.read(name)
                try:
                    with Image.open(io.BytesIO(raw)) as decoded:
                        decoded.load()
                        if decoded.format != "PNG":
                            raise ValueError("Expected PNG")
                except (OSError, ValueError):
                    counts["invalid_images"] += 1
                    continue
                (frame_dir / filename).write_bytes(raw)
                accepted.add(filename)
            if {path.name for path in frame_dir.glob("*.png")} != accepted:
                raise ValueError(f"Unexpected existing files in {frame_dir}")
            (root / "labels").mkdir(exist_ok=True)
            (root / labels_path).write_bytes(label_bytes)
            manifest = load_procedure(root, video, bounded=True)
            manifest_path = f"manifest-{video}.json"
            (root / manifest_path).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            sources.append({"manifest": manifest_path, "media_root": ".", "video_id": video})
            observed = [frame.source_index for frame in manifest.frames]
            actions = Counter(
                f"{action.instrument}/{action.verb}/{action.target}"
                for frame in manifest.frames for action in frame.actions
                if action.verb != "null_verb" and action.target != "null_target"
            )
            audit[video] = {
                "partition": partition, "available_pngs": len(names), "eligible_frames": len(observed),
                "annotations_without_png": len(set(annotations) - available_keys),
                "gaps_between_samples": sum(b - a > 1 for a, b in zip(observed, observed[1:])),
                "first_second": observed[0], "last_second": observed[-1], **counts,
                "action_frame_counts": dict(sorted(actions.items())),
            }
    with archive_path.open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    (root / "audit.json").write_text(json.dumps({
        "protocol": BOUNDED_PROTOCOL, "archive_sha256": archive_sha, "procedures": audit,
    }, indent=2), encoding="utf-8")
    (root / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print({video: row["eligible_frames"] for video, row in audit.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=["development", "test"], required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.phase)
