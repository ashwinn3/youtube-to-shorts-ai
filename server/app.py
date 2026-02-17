"""FastAPI application for local BoK runs and UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .config import DB_PATH, OUTPUT_DIR, PROJECT_ROOT, UI_DIR, WHISPER_MODELS
from .db import RunStore
from .worker import RunWorker


class CreateRunRequest(BaseModel):
    url: str = Field(..., min_length=8)
    whisper_model: str = Field(default="base")
    llm_model: str = Field(default="gpt-5.2")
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
    worker = RunWorker(store)
    worker.start()

    app.state.store = store
    app.state.worker = worker
    yield

    worker.stop()
    worker.join(timeout=5)


app = FastAPI(title="BoK Local API", version="0.1.0", lifespan=lifespan)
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

if OUTPUT_DIR.exists():
    app.mount("/media", StaticFiles(directory=str(OUTPUT_DIR)), name="media")
if UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")


def _store() -> RunStore:
    return app.state.store


def _to_media_url(file_path: Optional[str]) -> Optional[str]:
    if not file_path:
        return None

    path = Path(file_path)
    if path.is_absolute():
        try:
            rel_path = path.relative_to(OUTPUT_DIR)
        except ValueError:
            return None
    else:
        parts = path.parts
        if parts and parts[0] == "output":
            rel_path = Path(*parts[1:])
        else:
            rel_path = path

    return f"/media/{quote(rel_path.as_posix())}"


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


def _decorate_result(result: dict) -> dict:
    decorated = dict(result)
    clips = []
    for clip in decorated.get("clips", []):
        clip_copy = dict(clip)
        clip_copy["media_url"] = _to_media_url(clip_copy.get("output_path"))
        clips.append(clip_copy)

    decorated["clips"] = clips

    artifacts = dict(decorated.get("artifacts", {}))
    artifacts["output_dir"] = _project_relative(artifacts.get("output_dir"))
    artifacts["manifest_path"] = _project_relative(artifacts.get("manifest_path"))
    artifacts["summary_path"] = _project_relative(artifacts.get("summary_path"))
    artifacts["transcript_path"] = _project_relative(artifacts.get("transcript_path"))
    decorated["artifacts"] = artifacts

    return decorated


def _run_response(run: dict) -> dict:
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
    }


@app.get("/")
def index() -> FileResponse:
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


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
def health() -> dict:
    return {
        "ok": True,
        "queue": _store().status_counts(),
    }


@app.get("/api/v1/runs")
def list_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    runs = _store().list_runs(limit=limit, offset=offset)
    return {
        "items": [_run_response(run) for run in runs],
        "count": len(runs),
    }


@app.post("/api/v1/runs", status_code=201)
def create_run(payload: CreateRunRequest) -> dict:
    payload_dict = payload.model_dump()
    url = payload_dict.pop("url")
    run = _store().create_run(url=url, options=payload_dict)
    return _run_response(run)


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str) -> dict:
    run = _store().get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return _run_response(run)


@app.get("/api/v1/runs/{run_id}/result")
def get_run_result(run_id: str) -> dict:
    run = _store().get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    if run["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Run is {run['status']}, result not ready")

    if not run.get("result"):
        raise HTTPException(status_code=500, detail="Result missing")

    return _decorate_result(run["result"])


@app.post("/api/v1/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> dict:
    run = _store().get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    if run["status"] == "queued":
        canceled = _store().cancel_run(run_id)
        if canceled:
            return _run_response(_store().get_run(run_id))

    raise HTTPException(status_code=409, detail="Only queued runs can be canceled")
