"""FastAPI application for local YouTube to Shorts AI runs and UI."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.thumbnails import ensure_thumbnail, resolve_output_path

from .config import (
    DB_PATH,
    DEFAULT_ALPHA_MODEL,
    OUTPUT_DIR,
    PROJECT_ROOT,
    UI_DIR,
    WHISPER_MODELS,
)
from .db import LEGACY_VIEWER_ID, RunStore
from .run_artifacts import clear_regenerable_outputs
from .worker import RunWorker

VIEWER_COOKIE_NAME = "ytsai_viewer"
VIEWER_COOKIE_MAX_AGE = 60 * 60 * 24 * 365
VIEWER_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


class CreateRunRequest(BaseModel):
    url: str = Field(..., min_length=8)
    whisper_model: str = Field(default="base")
    llm_model: str = Field(default=DEFAULT_ALPHA_MODEL)
    max_clips: int = Field(default=5, ge=1, le=10)
    vertical: bool = True
    add_captions: bool = True
    clip_workers: Optional[int] = Field(default=None, ge=1, le=8)

    @field_validator("whisper_model")
    @classmethod
    def validate_whisper_model(cls, value: str) -> str:
        if value not in WHISPER_MODELS:
            allowed = ", ".join(WHISPER_MODELS)
            raise ValueError(f"whisper_model must be one of: {allowed}")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = RunStore(DB_PATH)
    store.requeue_running_runs()
    worker = RunWorker(store)
    worker.start()

    app.state.store = store
    app.state.worker = worker
    yield

    worker.stop()
    worker.join(timeout=5)


app = FastAPI(title="YouTube to Shorts AI Local API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")


def _store() -> RunStore:
    return app.state.store


def _viewer_id_for_request(request: Request, response: Response | None = None) -> str:
    viewer_id = _current_viewer_id(request, response)
    _store().maybe_claim_legacy_runs(viewer_id)
    return viewer_id


def _issue_viewer_cookie(response: Response, viewer_id: str) -> None:
    response.set_cookie(
        VIEWER_COOKIE_NAME,
        viewer_id,
        max_age=VIEWER_COOKIE_MAX_AGE,
        expires=VIEWER_COOKIE_MAX_AGE,
        httponly=True,
        samesite="lax",
        path="/",
    )


def _current_viewer_id(request: Request, response: Response | None = None) -> str:
    viewer_id = request.cookies.get(VIEWER_COOKIE_NAME, "")
    if viewer_id != LEGACY_VIEWER_ID and VIEWER_ID_PATTERN.fullmatch(viewer_id):
        return viewer_id

    viewer_id = uuid4().hex
    if response is not None:
        _issue_viewer_cookie(response, viewer_id)
    return viewer_id


def _project_relative(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    path_obj = Path(path)
    if path_obj.is_absolute():
        try:
            return str(path_obj.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(path_obj)
    return str(path_obj)


def _media_url(run_id: str, clip_number: int) -> str:
    return f"/api/v1/runs/{run_id}/media/{clip_number}"


def _thumbnail_url(run_id: str, clip_number: int) -> str:
    return f"/api/v1/runs/{run_id}/thumbnail/{clip_number}"


def _decorate_clip(run_id: str, clip: dict) -> dict:
    clip_copy = dict(clip)
    clip_number = clip_copy.get("clip_number")
    if clip_copy.get("output_path") and clip_number is not None:
        clip_copy["media_url"] = _media_url(run_id, int(clip_number))
        clip_copy["thumbnail_url"] = _thumbnail_url(run_id, int(clip_number))
    else:
        clip_copy["media_url"] = None
        clip_copy["thumbnail_url"] = None
    return clip_copy


def _decorate_result(run_id: str, result: dict) -> dict:
    decorated = dict(result)
    clips = []
    for clip in decorated.get("clips", []):
        clips.append(_decorate_clip(run_id, clip))

    decorated["clips"] = clips

    artifacts = dict(decorated.get("artifacts", {}))
    artifacts["output_dir"] = _project_relative(artifacts.get("output_dir"))
    artifacts["manifest_path"] = _project_relative(artifacts.get("manifest_path"))
    artifacts["summary_path"] = _project_relative(artifacts.get("summary_path"))
    artifacts["transcript_path"] = _project_relative(artifacts.get("transcript_path"))
    artifacts["source_video_path"] = _project_relative(artifacts.get("source_video_path"))
    decorated["artifacts"] = artifacts

    return decorated


def _clip_previews(run_id: str, result: Optional[dict], limit: int = 8) -> list[dict]:
    previews = []
    for clip in (result or {}).get("clips", []):
        decorated = _decorate_clip(run_id, clip)
        thumbnail_url = decorated.get("thumbnail_url")
        if not thumbnail_url:
            continue
        previews.append(
            {
                "clip_number": decorated.get("clip_number"),
                "thumbnail_url": thumbnail_url,
            }
        )
        if len(previews) >= limit:
            break
    return previews


def _run_response(run: dict) -> dict:
    result = run.get("result") or {}
    clips = result.get("clips", []) if isinstance(result, dict) else []
    successful_clips = result.get("successful_clips")
    if successful_clips is None:
        successful_clips = len([clip for clip in clips if "error" not in clip])

    return {
        "id": run["id"],
        "url": run["url"],
        "status": run["status"],
        "current_step": run["current_step"],
        "progress": run["progress"],
        "message": run["message"],
        "error": run["error"],
        "options": run["options"],
        "created_at": run["created_at"],
        "updated_at": run["updated_at"],
        "started_at": run["started_at"],
        "finished_at": run["finished_at"],
        "output_dir": _project_relative(run.get("output_dir")),
        "result_available": run.get("result") is not None,
        "can_regenerate": run["status"] in {"completed", "failed", "canceled"},
        "clip_count": result.get("clip_count", len(clips)) if isinstance(result, dict) else 0,
        "successful_clips": successful_clips,
        "clip_previews": _clip_previews(run["id"], result),
    }


def _owned_run_or_404(run_id: str, viewer_id: str) -> dict:
    run = _store().get_run(run_id, viewer_id=viewer_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


def _clip_output_path_or_404(run: dict, clip_number: int) -> Path:
    result = run.get("result") or {}
    for clip in result.get("clips", []):
        try:
            current_clip_number = int(clip.get("clip_number", -1))
        except (TypeError, ValueError):
            continue
        if current_clip_number != clip_number:
            continue
        media_path = resolve_output_path(clip.get("output_path"), OUTPUT_DIR)
        if media_path is None or not media_path.exists() or not media_path.is_file():
            break
        return media_path

    raise HTTPException(status_code=404, detail="Media file not found")


@app.get("/")
def index(request: Request) -> FileResponse:
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    response = FileResponse(index_path)
    _current_viewer_id(request, response)
    return response


@app.get("/styles.css")
def styles() -> FileResponse:
    styles_path = UI_DIR / "styles.css"
    if not styles_path.exists():
        raise HTTPException(status_code=404, detail="styles.css not found")
    return FileResponse(styles_path)


@app.get("/app.js")
def app_js() -> FileResponse:
    script_path = UI_DIR / "app.js"
    if not script_path.exists():
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(script_path)


@app.get("/api/v1/health")
def health(request: Request, response: Response) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    return {
        "ok": True,
        "queue": _store().status_counts(viewer_id=viewer_id),
    }


@app.get("/api/v1/healthz")
def healthz() -> dict:
    return {
        "ok": True,
        "queue": _store().status_counts(),
    }


@app.get("/api/v1/runs/{run_id}/media/{clip_number}")
def run_media(run_id: str, clip_number: int, request: Request) -> FileResponse:
    viewer_id = _viewer_id_for_request(request)
    run = _owned_run_or_404(run_id, viewer_id)
    media_path = _clip_output_path_or_404(run, clip_number)
    return FileResponse(media_path, headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.get("/api/v1/runs/{run_id}/thumbnail/{clip_number}")
def run_thumbnail(run_id: str, clip_number: int, request: Request) -> FileResponse:
    viewer_id = _viewer_id_for_request(request)
    run = _owned_run_or_404(run_id, viewer_id)
    media_path = _clip_output_path_or_404(run, clip_number)
    thumbnail_path = ensure_thumbnail(media_path)
    if thumbnail_path is None or not thumbnail_path.exists():
        raise HTTPException(status_code=500, detail="Thumbnail unavailable")

    return FileResponse(
        thumbnail_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


@app.get("/api/v1/runs")
def list_runs(
    request: Request,
    response: Response,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    runs = _store().list_runs(viewer_id=viewer_id, limit=limit, offset=offset)
    return {
        "items": [_run_response(run) for run in runs],
        "count": len(runs),
    }


@app.post("/api/v1/runs", status_code=201)
def create_run(payload: CreateRunRequest, request: Request, response: Response) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    payload_dict = payload.model_dump()
    url = payload_dict.pop("url")
    run = _store().create_run(viewer_id=viewer_id, url=url, options=payload_dict)
    return _run_response(run)


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str, request: Request, response: Response) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    return _run_response(_owned_run_or_404(run_id, viewer_id))


@app.get("/api/v1/runs/{run_id}/result")
def get_run_result(run_id: str, request: Request, response: Response) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    run = _owned_run_or_404(run_id, viewer_id)

    if run["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Run is {run['status']}, result not ready")

    if not run.get("result"):
        raise HTTPException(status_code=500, detail="Result missing")

    return _decorate_result(run_id, run["result"])


@app.post("/api/v1/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request, response: Response) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    run = _owned_run_or_404(run_id, viewer_id)

    if run["status"] == "queued":
        canceled = _store().cancel_run(run_id, viewer_id=viewer_id)
        if canceled:
            updated = _store().get_run(run_id, viewer_id=viewer_id)
            if updated:
                return _run_response(updated)

    raise HTTPException(status_code=409, detail="Only queued runs can be canceled")


@app.post("/api/v1/runs/{run_id}/regenerate")
def regenerate_run(run_id: str, request: Request, response: Response) -> dict:
    viewer_id = _viewer_id_for_request(request, response)
    run = _owned_run_or_404(run_id, viewer_id)

    if run["status"] in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="Only terminal runs can be regenerated")

    try:
        clear_regenerable_outputs(run.get("output_dir"))
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    next_options = dict(run.get("options") or {})
    next_options["llm_model"] = DEFAULT_ALPHA_MODEL

    result = run.get("result") or {}
    video_info = dict(result.get("video_info") or {})
    source_video_path = video_info.get("path")
    if source_video_path and Path(source_video_path).expanduser().exists():
        next_options["source_video_path"] = source_video_path
        next_options["source_video_info"] = {
            key: value
            for key, value in video_info.items()
            if key in {"path", "title", "duration", "channel", "description", "upload_date"}
        }
    else:
        next_options.pop("source_video_path", None)
        next_options.pop("source_video_info", None)

    requeued = _store().requeue_run(run_id, options=next_options, viewer_id=viewer_id)
    if not requeued:
        raise HTTPException(status_code=409, detail="Run could not be regenerated")

    return _run_response(requeued)
