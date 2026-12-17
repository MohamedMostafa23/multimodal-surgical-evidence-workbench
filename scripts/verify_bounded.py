"""Compare a fresh bounded replay with the local runs and published figures."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plot_bounded import plot
from summarize_bounded import examples, summarize
from surgical_workbench.retrieval import RetrievalIndex


def read(path):
    return json.loads(path.read_bytes())


def compare(label, actual, expected):
    differences = sorted(k for k in actual.keys() | expected.keys()
                         if k not in actual or k not in expected or actual[k] != expected[k])
    if differences:
        raise ValueError(f"{label} differs in {differences}")


def verify(validation_path, test_path):
    runs = Path("artifacts")
    original_paths = [runs / f"bounded-{part}.json" for part in ("validation", "test")]
    reports = []
    for path, original in zip((validation_path, test_path), original_paths):
        if any(path.samefile(saved) for saved in original_paths):
            raise ValueError("Supply fresh replay outputs, separate from the recorded reports")
        replay, recorded = read(path), read(original)
        for report in (replay, recorded):
            del report["text_query_ms"]
        compare(original.name, replay, recorded)
        print(f"{original.stem}: {len(replay['rows'])} prompt rows matched")
        reports.append(replay)

    validation, test = reports
    compare("frozen settings", test["settings"], validation["settings"])
    profile = read(runs / "bounded-profile.json")
    index = RetrievalIndex.load(runs / "bounded-test")
    if not profile["index_version"] == index.index_version == test["index_version"]:
        raise ValueError("Index mismatch")
    root = Path("data/bounded-v1")
    development, evaluation = [read(root / part / "audit.json") for part in ("development", "test")]
    if development["archive_sha256"] != evaluation["archive_sha256"]:
        raise ValueError("Archive mismatch")
    rebuilt = summarize(test, validation, development, evaluation, profile, examples(test, index))
    published = read(Path("docs/bounded-results.json"))
    del published["text_query_ms"]
    compare("public summary", rebuilt, published)

    with TemporaryDirectory() as directory:
        output = Path(directory)
        plot(rebuilt, output)
        for name in ("bounded-actions.png", "bounded-latency.png", "bounded-retrieval.png"):
            data = (output / name).read_bytes()
            if data != (Path("docs/figures") / name).read_bytes():
                raise ValueError(f"PNG bytes differ for {name}. Check the plotting environment.")
            print(hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    verify(args.validation, args.test)
