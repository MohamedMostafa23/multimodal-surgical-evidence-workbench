const byId = id => document.getElementById(id);
const clock = milliseconds => {
  const seconds = Math.floor(milliseconds / 1000);
  return [Math.floor(seconds / 60), seconds % 60].map(part => String(part).padStart(2, "0")).join(":");
};
const frameUrl = id => "/api/v1/research/frames/" + encodeURIComponent(id);
let manifests = [];
let current;
let position = 0;
let timer;
let hits = [];
let textAbstentionPolicy;

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error("Request failed (" + response.status + "). Check the query and local service.");
  return response.json();
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  byId("play").textContent = "Play";
}

function showAnnotations(frame) {
  const list = byId("annotation-actions");
  const actions = frame?.actions ?? [];
  byId("annotation-source").textContent = "CholecT50 · " + current.procedure.dataset
    + (frame ? " · source frame " + frame.source_index : "");
  const state = byId("annotation-state");
  state.hidden = actions.length > 0;
  state.textContent = frame
    ? "This sampled frame has no recorded action triplets."
    : "Annotations are unavailable because this timestamp has no sampled frame.";
  list.replaceChildren();
  list.hidden = actions.length === 0;
  for (const {instrument, verb, target} of actions) {
    const item = document.createElement("li");
    const action = verb === "null_verb" ? "verb unlabeled" : verb;
    const anatomy = target === "null_target" ? "target unlabeled" : target;
    item.textContent = [instrument, action, anatomy].map(label => label.replaceAll("_", " ")).join(" / ");
    list.append(item);
  }
}

function seek(time) {
  position = time;
  const frame = current.frames.find(item => item.timestamp_ms === time);
  byId("frame").hidden = !frame;
  byId("missing").hidden = Boolean(frame);
  if (frame) {
    byId("frame").src = frameUrl(frame.id);
    byId("frame").alt = "Observed sample at " + clock(time) + " in " + current.procedure.id;
  }
  showAnnotations(frame);
  byId("seek").value = String(time);
  byId("seek").setAttribute("aria-valuetext", clock(time));
  byId("position").textContent = clock(time) + " / " + clock(current.procedure.duration_ms);
}

function selectProcedure(id) {
  pause();
  current = manifests.find(item => item.procedure.id === id);
  byId("procedure").textContent = current.procedure.id;
  byId("seek").max = String(current.procedure.duration_ms);
  byId("intervals").replaceChildren();
  hits.filter(hit => hit.clip.procedure_id === id).forEach(hit => {
    const marker = document.createElement("span");
    marker.style.left = (hit.clip.start_ms / current.procedure.duration_ms * 100) + "%";
    marker.style.width = ((hit.clip.end_ms - hit.clip.start_ms) / current.procedure.duration_ms * 100) + "%";
    byId("intervals").append(marker);
  });
  seek(current.frames[0].timestamp_ms);
}

byId("seek").addEventListener("input", () => {
  pause();
  seek(Number(byId("seek").value));
});
byId("play").addEventListener("click", () => {
  if (timer !== undefined) {
    pause();
    return;
  }
  if (position >= current.procedure.duration_ms) seek(current.frames[0].timestamp_ms);
  byId("play").textContent = "Pause";
  timer = setInterval(() => {
    seek(Math.min(position + 1000, current.procedure.duration_ms));
    if (position >= current.procedure.duration_ms) pause();
  }, 1000);
});

function updateAbstentionControl() {
  const available = Boolean(textAbstentionPolicy)
    && byId("modality").value === "text" && !byId("scope").value;
  byId("abstention-fields").hidden = !available;
  byId("abstain").disabled = !available;
}

byId("scope").addEventListener("change", updateAbstentionControl);
byId("modality").addEventListener("change", () => {
  const mode = byId("modality").value;
  const fusion = mode.startsWith("fusion-");
  const text = mode === "text" || fusion;
  const upload = mode.endsWith("image");
  byId("text-fields").hidden = !text;
  byId("image-fields").hidden = !upload;
  byId("reference-fields").hidden = !mode.endsWith("reference");
  byId("fusion-fields").hidden = !fusion;
  byId("image-help").hidden = mode === "text";
  byId("query").required = text;
  byId("image").required = byId("source-procedure").required = upload;
  updateAbstentionControl();
});

function showHit(hit, rank) {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "result";
  button.setAttribute("aria-pressed", "false");
  const image = new Image(108, 61);
  image.src = frameUrl(hit.preview_frame_id);
  image.alt = "";
  const details = document.createElement("span");
  const label = document.createElement("strong");
  const scoreLabel = hit.modality_scores ? "ranking score" : "cosine";
  label.textContent = "#" + (rank + 1) + " · " + scoreLabel + " " + hit.score.toFixed(3);
  const interval = document.createElement("span");
  interval.className = "timecode";
  interval.textContent = clock(hit.clip.start_ms) + "–" + clock(hit.clip.end_ms);
  details.append(label, interval);
  button.append(image, details);
  const provenance = document.createElement("p");
  provenance.className = "meta";
  provenance.textContent = hit.clip.procedure_id + " · " + hit.clip.frame_ids.length + " sampled frames";
  if (hit.modality_scores) {
    provenance.textContent += " · text " + hit.modality_scores.text.toFixed(3)
      + " · image " + hit.modality_scores.image.toFixed(3);
  }
  const description = document.createElement("p");
  description.textContent = hit.description;
  const evidence = document.createElement("p");
  evidence.className = "meta";
  evidence.textContent = hit.id;
  button.addEventListener("click", () => {
    selectProcedure(hit.clip.procedure_id);
    seek(hit.clip.start_ms);
    for (const result of byId("results").querySelectorAll(".result")) {
      result.setAttribute("aria-pressed", String(result === button));
    }
  });
  item.append(button, provenance, description, evidence);
  byId("results").append(item);
}

byId("search").addEventListener("submit", async event => {
  event.preventDefault();
  if (byId("submit").disabled) return;
  byId("submit").disabled = true;
  byId("results").replaceChildren();
  hits = [];
  byId("intervals").replaceChildren();
  byId("status").textContent = "Encoding query and ranking candidates…";
  try {
    const body = {pooling: byId("pooling").value, top_k: 5};
    if (!byId("abstain").disabled && byId("abstain").checked) body.abstain_low_score = true;
    if (byId("scope").value) body.procedure_id = byId("scope").value;
    const mode = byId("modality").value;
    const fusion = mode.startsWith("fusion-");
    if (fusion) body.fusion_text_weight = Number(byId("fusion-weight").value);
    if (mode === "text" || fusion) body.text = byId("query").value;
    if (mode.endsWith("reference")) body.image_frame_id = byId("reference").value;
    if (mode.endsWith("image")) {
      const file = byId("image").files[0];
      if (!file || file.size > 6_000_000) throw new Error("Choose a PNG or JPEG of up to 6 MB.");
      const data = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      body.image_base64 = data.split(",")[1];
      body.image_procedure_id = byId("source-procedure").value.trim();
    }
    const result = await json("/api/v1/research/search", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    });
    hits = result.results;
    hits.forEach(showHit);
    if (result.status === "abstained") {
      const {top_score, threshold} = result.text_abstention;
      byId("status").textContent = "Results withheld. The top cosine score (" + top_score.toFixed(4)
        + ") fell below the study threshold (" + threshold.toFixed(4) + ").";
    } else {
      byId("status").textContent = hits.length
        ? hits.length + " intervals ranked in " + result.query_ms.toFixed(0) + " ms. Scores are uncalibrated."
        : "No eligible intervals. Image searches exclude their source procedure and exact duplicates.";
    }
    selectProcedure(hits.length ? hits[0].clip.procedure_id : current.procedure.id);
  } catch (error) {
    byId("status").textContent = error.message || "Search failed. Check the local service.";
  } finally {
    byId("submit").disabled = false;
  }
});

try {
  const session = await json("/api/v1/research/session");
  manifests = session.manifests;
  textAbstentionPolicy = session.text_abstention_policy;
  updateAbstentionControl();
  manifests.forEach(manifest => {
    byId("scope").add(new Option(manifest.procedure.id, manifest.procedure.id));
    manifest.frames.forEach(frame => {
      byId("reference").add(new Option(manifest.procedure.id + " · " + clock(frame.timestamp_ms), frame.id));
    });
  });
  selectProcedure(manifests[0].procedure.id);
  byId("seek").disabled = byId("play").disabled = byId("submit").disabled = false;
  byId("versions").textContent = session.model_version + " / " + session.index_version;
  byId("status").textContent = "Enter an action or choose an image query.";
} catch {
  byId("status").textContent = "Could not load the local research index.";
}
