"""Fetch six observed frames each from two fold 1 training procedures.

The official public Challenge Validation archive uses CC BY-NC-SA 4.0.
Downloaded media and metadata stay in the ignored data/ directory.
"""

import argparse
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

URL = "https://s3.unistra.fr/camma_public/datasets/cholect50/CholecT50-Challenge-Validation.zip"
BASE = "cholect50-challenge-val/"


class RemoteZip(io.RawIOBase):
    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = min(size, self.size - self.position) if size >= 0 else self.size - self.position
        if size <= 0:
            return b""
        end = self.position + size - 1
        request = urllib.request.Request(URL, headers={"Range": f"bytes={self.position}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("The archive server did not honor the requested byte range")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Incomplete archive byte range")
        self.position += len(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/challenge-pilot"))
    args = parser.parse_args()
    members = ["LICENSE", "README.md"]
    with zipfile.ZipFile(RemoteZip()) as archive:
        for video in ("VID68", "VID70"):
            members.append(f"labels/{video}.json")
            frames = sorted(
                name.removeprefix(BASE) for name in archive.namelist()
                if re.fullmatch(re.escape(BASE) + f"videos/{video}/[0-9]{{6}}\\.png", name)
            )
            if len(frames) < 6:
                raise ValueError(f"Too few observed samples for {video}")
            members.extend(frames[:6])
        hashes = {}
        for member in members:
            content = archive.read(BASE + member)
            destination = args.output / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if destination.read_bytes() != content:
                    raise ValueError(f"Existing local file differs: {destination}")
            else:
                with destination.open("xb") as stream:
                    stream.write(content)
            hashes[member] = hashlib.sha256(content).hexdigest()
        provenance = {"source": URL, "license": "CC-BY-NC-SA-4.0", "sha256": hashes}
        (args.output / "download-provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8",
        )
    print(f"Downloaded or verified {len(members)} files in {args.output}")


if __name__ == "__main__":
    main()
