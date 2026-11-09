"""Original schematic fixture and closed-vocabulary search for the F0 demo."""

import hashlib
import re
from pathlib import Path

from .contracts import Evidence, Manifest, Query, SearchResponse

MANIFEST = Manifest.model_validate_json(Path(__file__).with_name("demo.json").read_bytes())
FRAMES = {frame.id: frame for frame in MANIFEST.frames}
MODEL_VERSION = "fixture-exact-v1"
INDEX_VERSION = "demo-" + hashlib.sha256(MANIFEST.model_dump_json().encode()).hexdigest()[:12]

EXAMPLES = (
    "Show me where the clip applier is used on the cystic duct",
    "Clip the cystic artery",
    "Retract the gallbladder",
    "Where was the liver sutured?",
)
ALIASES = {
    ("clip applier", "clip", "cystic duct"): ("clip the cystic duct", EXAMPLES[0]),
    ("clip applier", "clip", "cystic artery"): (EXAMPLES[1],),
    ("grasper", "retract", "gallbladder"): (EXAMPLES[2],),
}


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


QUERY_ACTIONS = {
    normalize(text): action
    for action, phrases in ALIASES.items()
    for text in phrases
}


def search(query: Query) -> SearchResponse:
    reason = None
    evidence = []
    action_key = QUERY_ACTIONS.get(normalize(query.text or ""))
    if query.image_frame_id:
        reason = "unsupported_modality"
    elif action_key is None:
        reason = "unsupported_query"
    elif query.procedure_id is None or query.procedure_id == MANIFEST.procedure.id:
        for clip in sorted(MANIFEST.clips, key=lambda item: (item.start_ms, item.id)):
            supporting_frames = []
            for frame_id in clip.frame_ids:
                for action in FRAMES[frame_id].actions:
                    if (action.instrument, action.verb, action.target) == action_key:
                        supporting_frames.append(frame_id)
                        break

            if supporting_frames:
                instrument, verb, target = action_key
                evidence.append(Evidence(
                    id=f"{clip.id}.evidence",
                    clip=clip,
                    action={"instrument": instrument, "verb": verb, "target": target},
                    source="synthetic_fixture",
                    supporting_frame_ids=supporting_frames,
                    preview_frame_id=supporting_frames[0],
                    description=f"Synthetic labels show {instrument} / {verb} / {target}.",
                ))

    if not evidence and reason is None:
        reason = "no_matching_interval"
    return SearchResponse(
        status="abstained" if reason else "matched",
        reason=reason,
        model_version=MODEL_VERSION,
        index_version=INDEX_VERSION,
        evidence=evidence,
    )


def render_frame(frame_id: str) -> str:
    frame = FRAMES[frame_id]
    action = frame.actions[0] if frame.actions else None
    tool = ""
    if action:
        point_x, point_y = {
            "cystic duct": (455, 239),
            "cystic artery": (491, 211),
            "gallbladder": (322, 152),
        }[action.target]
        shift = (frame.source_index % 3) * 7
        tool = f"""
        <path d="M770 390 L{point_x + 39 + shift} {point_y + 12}" stroke="#263a42" stroke-width="28"/>
        <path d="M770 384 L{point_x + 39 + shift} {point_y + 8}" stroke="#9aafb5" stroke-width="10"/>
        <path d="M{point_x - 9} {point_y - 12} L{point_x + 46 + shift} {point_y + 11}
                 L{point_x - 15} {point_y + 11}" fill="none" stroke="#d5e5e7" stroke-width="6"/>
        <circle cx="{point_x}" cy="{point_y}" r="20" stroke="#ffe3a5" stroke-dasharray="4 5" fill="none"/>
        """
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 768 432">
      <defs>
        <radialGradient id="field"><stop stop-color="#6a3f48"/><stop offset="1" stop-color="#241920"/></radialGradient>
        <radialGradient id="organ"><stop stop-color="#8b9d56"/><stop offset="1" stop-color="#46553b"/></radialGradient>
      </defs>
      <rect width="768" height="432" fill="url(#field)"/>
      <path d="M0 40 Q290 -40 680 50 Q730 130 650 206 Q450 315 0 190Z" fill="#9b5b61" opacity=".58"/>
      <path d="M288 107 Q337 75 371 132 Q414 173 417 212 Q417 240 390 225
               Q373 203 339 199 Q278 202 274 159 Q268 126 288 107Z" fill="url(#organ)" stroke="#adb77c"/>
      <path d="M398 213 Q435 255 469 234 Q500 212 524 249" stroke="#a9b577" stroke-width="15" fill="none"/>
      <path d="M416 211 Q457 222 488 209 Q517 200 557 222" stroke="#c77a77" stroke-width="7" fill="none"/>
      {tool}
      <g font-family="monospace" font-size="13" fill="#f4eee4" letter-spacing="2">
        <text x="24" y="33">SYNTHETIC SCHEMATIC</text>
        <text x="24" y="407">DEMO-01 / FRAME {frame.source_index:02d}</text>
      </g>
    </svg>"""
