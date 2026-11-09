"""Write a local sample selector that pairs each source-clock time with its PNG."""

import json
from pathlib import Path

from .contracts import Manifest


def write_review(root: Path, video_id: str, manifest: Manifest, output: Path) -> None:
    samples = [{
        "time": frame.timestamp_ms,
        "url": (root / "videos" / video_id / f"{frame.source_index:06d}.png").resolve().as_uri(),
        "actions": [" / ".join((action.instrument, action.verb, action.target)) for action in frame.actions],
    } for frame in manifest.frames]
    data = json.dumps(samples).replace("<", "\\u003c")
    document = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>CholecT50 · local sample review</title>
<h1>CholecT50 · local sample review</h1>
<p>Authorized research media. Times use the 1 fps sample clock. Gaps are unobserved.</p>
<label for="sample">Seek to observed sample</label>
<select id="sample"></select>
<p id="actions"></p>
<img id="frame" style="max-width:100%" alt="Selected CholecT50 frame">
<script id="samples" type="application/json">__SAMPLES__</script>
<script>
const samples = JSON.parse(document.getElementById("samples").textContent);
const selector = document.getElementById("sample");
samples.forEach((sample, index) => {
  selector.add(new Option((sample.time / 1000).toFixed(0) + " s", index));
});
function seek() {
  const sample = samples[Number(selector.value)];
  document.getElementById("frame").src = sample.url;
  document.getElementById("actions").textContent = sample.actions.join(" | ") || "No triplets annotated.";
}
selector.addEventListener("change", seek);
seek();
</script>
</html>
"""
    with output.open("x", encoding="utf-8") as stream:
        stream.write(document.replace("__SAMPLES__", data))
