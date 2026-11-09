"""Same-origin local demo service. Only bundled synthetic media is served."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import demo
from .contracts import Manifest, Query, SearchResponse

WEB = Path(__file__).with_name("web")
app = FastAPI(title="Surgical Evidence Workbench", version="0.1.0")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


@app.get("/api/v1/demo/manifest", response_model=Manifest)
def manifest() -> Manifest:
    return demo.MANIFEST


@app.get("/api/v1/demo/examples")
def examples() -> tuple[str, ...]:
    return demo.EXAMPLES


@app.get("/api/v1/demo/frames/{frame_id}")
def frame(frame_id: str) -> Response:
    if frame_id not in demo.FRAMES:
        raise HTTPException(status_code=404, detail="Unknown synthetic frame")
    return Response(demo.render_frame(frame_id), media_type="image/svg+xml")


@app.post("/api/v1/search", response_model=SearchResponse)
def search(query: Query) -> SearchResponse:
    return demo.search(query)
