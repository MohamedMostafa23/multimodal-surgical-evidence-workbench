const byId = id => document.getElementById(id);
const player = byId("frame");
const slider = byId("seek");
const play = byId("play");
const status = byId("status");
const results = byId("results");
const form = byId("search");
const query = byId("query");
const submit = byId("submit");
let manifest;
let position = 0;
let timer;

const clock = milliseconds => {
  const seconds = Math.floor(milliseconds / 1000);
  return [Math.floor(seconds / 60), seconds % 60].map(part => String(part).padStart(2, "0")).join(":");
};
const frameUrl = id => "/api/v1/demo/frames/" + encodeURIComponent(id);

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

function seek(milliseconds) {
  position = milliseconds;
  const frame = manifest.frames.findLast(item => item.timestamp_ms <= position);
  player.src = frameUrl(frame.id);
  player.alt = "Synthetic procedure frame " + frame.source_index + " at " + clock(position);
  slider.value = String(position);
  slider.setAttribute("aria-valuetext", clock(position));
  byId("position").textContent = clock(position) + " / " + clock(manifest.procedure.duration_ms);
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  play.textContent = "Play";
}

play.addEventListener("click", () => {
  if (timer !== undefined) {
    pause();
    return;
  }
  if (position >= Number(slider.max)) seek(0);
  play.textContent = "Pause";
  timer = setInterval(() => {
    const next = position + manifest.procedure.annotation_period_ms;
    seek(next);
    if (next === Number(slider.max)) pause();
  }, manifest.procedure.annotation_period_ms);
});

slider.addEventListener("input", () => {
  pause();
  seek(Number(slider.value));
});

function showResult(evidence) {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "result";
  button.dataset.evidenceId = evidence.id;
  button.setAttribute("aria-pressed", "false");

  const preview = new Image(108, 61);
  preview.src = frameUrl(evidence.preview_frame_id);
  preview.alt = "";
  const details = document.createElement("span");
  const label = document.createElement("strong");
  label.textContent = evidence.action.verb + " · " + evidence.action.target;
  const interval = document.createElement("span");
  interval.className = "timecode";
  interval.textContent = clock(evidence.clip.start_ms) + "–" + clock(evidence.clip.end_ms);
  details.append(label, interval);
  button.append(preview, details);

  const description = document.createElement("p");
  description.textContent = evidence.description;
  const provenance = document.createElement("p");
  provenance.className = "meta";
  provenance.textContent = evidence.id + " · " + evidence.supporting_frame_ids.length + " supporting frames";

  const marker = document.createElement("span");
  const duration = manifest.procedure.duration_ms;
  marker.style.left = (evidence.clip.start_ms / duration * 100) + "%";
  marker.style.width = ((evidence.clip.end_ms - evidence.clip.start_ms) / duration * 100) + "%";
  byId("intervals").append(marker);

  button.addEventListener("click", () => {
    pause();
    for (const result of results.querySelectorAll(".result")) {
      result.setAttribute("aria-pressed", String(result === button));
    }
    seek(evidence.clip.start_ms);
  });
  item.append(button, description, provenance);
  results.append(item);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submit.disabled || !query.value.trim()) return;
  submit.disabled = true;
  results.replaceChildren();
  byId("intervals").replaceChildren();
  byId("versions").textContent = "";
  status.textContent = "Searching fixture labels…";
  try {
    const result = await json("/api/v1/search", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: query.value, procedure_id: manifest.procedure.id})
    });
    status.textContent = result.status === "matched"
      ? result.evidence.length + (result.evidence.length === 1 ? " interval found." : " intervals found.")
      : "Insufficient evidence for this query. Try a supported example.";
    result.evidence.forEach(showResult);
    byId("versions").textContent = result.model_version + " / " + result.index_version;
  } catch {
    status.textContent = "Search failed. Check the local service and try again.";
  } finally {
    submit.disabled = false;
  }
});

try {
  const [fixture, examples] = await Promise.all([
    json("/api/v1/demo/manifest"), json("/api/v1/demo/examples")
  ]);
  manifest = fixture;
  slider.max = String(manifest.procedure.duration_ms);
  slider.step = String(manifest.procedure.annotation_period_ms);
  slider.disabled = play.disabled = submit.disabled = false;
  seek(0);
  status.textContent = "Choose an example or enter a supported action.";
  examples.forEach((text, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = ["Clip · duct", "Clip · artery", "Retract · gallbladder", "Try an unsupported query"][index];
    button.addEventListener("click", () => {
      query.value = text;
      form.requestSubmit();
    });
    byId("examples").append(button);
  });
} catch {
  status.textContent = "Could not load the synthetic fixture. Check the local service.";
}
