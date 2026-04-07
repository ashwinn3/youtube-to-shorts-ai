# Architecture

YouTube to Shorts AI is a local-first video clipping system with two entry points that share the same core pipeline:

- `main.py` runs the pipeline directly from the command line.
- `server/app.py` exposes a local web API backed by the same processing code and a SQLite queue.

## Runtime Overview

| Component | Responsibility |
| --- | --- |
| `main.py` | CLI entry point for single-video and batch processing |
| `server/app.py` | FastAPI routes for health, runs, results, media, thumbnails, cancel, and regenerate |
| `server/db.py` | SQLite-backed run store and queue state |
| `server/worker.py` | Background worker that claims queued runs and executes the pipeline |
| `src/downloader.py` | Pulls source media with `yt-dlp` |
| `src/transcriber.py` | Generates transcripts with Whisper |
| `src/alpha_finder.py` | Uses an LLM to identify strong clip candidates |
| `src/clipper.py` | Handles reframing, crop selection, captioning, and FFmpeg rendering |
| `src/thumbnails.py` | Generates cached thumbnails for rendered clips |
| `ui/` | Local frontend for submitting and inspecting runs |

## Run Lifecycle

```mermaid
flowchart TD
    A["Create run from UI or CLI"] --> B["Persist queued run in SQLite"]
    B --> C["Worker claims next queued run"]
    C --> D["Download or reuse source video"]
    D --> E["Transcribe and save transcript.json"]
    E --> F["Analyze transcript for clip candidates"]
    F --> G["Render clips, captions, and thumbnails"]
    G --> H["Write manifest.json and summary.md"]
    H --> I["Mark run completed and expose results via API"]
```

## SQLite

The local database lives at `data/youtube_to_shorts_ai.sqlite3` by default, with automatic fallback to an existing local database from earlier versions.

The app uses a single `runs` table. The schema is intentionally compact and centered around operational state rather than analytics:

- Identity: `id`, `viewer_id`, `url`
- Queue state: `status`, `current_step`, `progress`, `message`, `error`
- Run payloads: `options_json`, `result_json`, `output_dir`
- Timing: `created_at`, `updated_at`, `started_at`, `finished_at`

This model is enough to power:

- run history in the UI
- browser-level isolation via `viewer_id`
- regeneration from existing artifacts
- retention and cleanup through `scripts/runs_db.py`

## Artifact Layout

Each run gets its own workspace to avoid collisions:

- `downloads/<run_id>/` stores the downloaded source video when the web app is used
- `output/<run_id>/` stores rendered clips, transcript, summary, manifest, and thumbnails

Typical output files:

- `transcript.json`
- `manifest.json`
- `summary.md`
- `clip_001_*.mp4`
- `clip_001.thumb.jpg`

## Local-Only Configuration

Runtime directories default to folders inside the repo, but you can move them elsewhere with:

- `YTSAI_RUNTIME_ROOT`
- `YTSAI_DATA_DIR`
- `YTSAI_OUTPUT_DIR`
- `YTSAI_DOWNLOADS_DIR`
- `YTSAI_MODEL_DIR`

Legacy environment variable names from earlier versions are still accepted so older local setups keep working.
