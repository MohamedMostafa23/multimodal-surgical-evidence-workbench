"""Loopback research service over an explicit local index."""

import binascii
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .research_contracts import ResearchQuery, ResearchSession, RetrievalResponse, TextAbstentionPolicy
from .retrieval import RetrievalIndex

WEB = Path(__file__).with_name("web")


def create_app(index: RetrievalIndex, encoder, *, text_policy: TextAbstentionPolicy | None = None) -> FastAPI:
    app = FastAPI(title="Surgical Evidence Workbench · Research", version="0.2.0")
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "research.html")

    @app.get("/api/v1/research/session", response_model=ResearchSession)
    def session():
        return ResearchSession(
            index_version=index.index_version,
            model_version=f"{index.config.model_id}@{index.config.revision}",
            config=index.config, manifests=index.manifests,
            text_abstention_policy=text_policy,
        )

    @app.get("/api/v1/research/frames/{frame_id}")
    def frame(frame_id: str):
        if frame_id not in index.frame_rows:
            raise HTTPException(404, "Unknown indexed frame")
        try:
            path = index.frame_path(frame_id)
        except (ValueError, OSError) as error:
            raise HTTPException(409, "Indexed media is unavailable or changed; rebuild the index") from error
        return FileResponse(path, media_type="image/png")

    @app.post("/api/v1/research/search", response_model=RetrievalResponse)
    def search(query: ResearchQuery):
        try:
            return index.search(query, encoder, text_policy=text_policy)
        except (ValueError, OSError, binascii.Error) as error:
            raise HTTPException(422, str(error)) from error

    return app
