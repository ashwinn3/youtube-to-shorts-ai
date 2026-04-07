# YouTube to Shorts AI

> AI-first local app for turning long-form YouTube videos into short-form clips with GPT-5.4 selection, Whisper transcription, smart reframing, and burned-in captions.

YouTube to Shorts AI is an end-to-end clip generation project for podcasts, interviews, and other long-form video. It uses Whisper for transcription, `gpt-5.4` by default for clip selection and metadata generation, and a local rendering pipeline for vertical crops, thumbnails, and captioned exports.

The repo is intentionally local-first: local UI, local API, local SQLite state, and per-run artifact folders you can inspect directly.

## Project Highlights

- AI-first clip selection: timestamped transcripts are scored with `gpt-5.4` to identify the strongest short-form moments, then turned into structured clip candidates with hooks, summaries, tags, and virality scores.
- Prompting is a first-class part of the system: [`alpha_finder.md`](alpha_finder.md) explains the core prompt design, and the live prompt lives in [`prompts/alpha_finder.txt`](prompts/alpha_finder.txt).
- Captions are a headline feature, not an afterthought: clips can be exported with burned-in, word-level captions for Shorts, TikTok, and Reels.
- AI-assisted reframing: the rendering pipeline includes face-aware, speaker-aware vertical cropping instead of a fixed center crop.
- Local product surface: FastAPI, SQLite, a background job worker, and a Vite UI make the project easy to run, inspect, and extend without deployment overhead.

## Pipeline At A Glance

| Step | Stage | What happens |
| --- | --- | --- |
| 1 | Input | Paste a YouTube URL into the UI or run the CLI |
| 2 | Download | Fetch the source video with `yt-dlp` |
| 3 | Transcribe | Generate a timestamped transcript with Whisper |
| 4 | Select | Use `gpt-5.4` to choose high-signal moments and generate clip metadata |
| 5 | Render | Produce vertical crops, thumbnails, and burned-in captions |
| 6 | Save | Write clips, transcript, manifest, summary, and run history |

## Core AI Logic

The heart of the project is [`alpha_finder.md`](alpha_finder.md). That document walks through how transcript segments are formatted for the model, how the prompt constrains output shape and clip quality, and how the JSON response becomes a reliable contract for the rendering pipeline.

Relevant files:

- [`alpha_finder.md`](alpha_finder.md)
- [`src/alpha_finder.py`](src/alpha_finder.py)
- [`prompts/alpha_finder.txt`](prompts/alpha_finder.txt)

## Demo

Screenshots and a short walkthrough video/GIF are planned next. The placeholder location for public-facing assets is [`docs/media/`](docs/media/README.md).

Recommended follow-up assets:

- Main app screen with a queued or running job
- Completed run with thumbnails and clip previews
- Expanded run detail showing generated clips and metadata
- 30 to 60 second walkthrough GIF or MP4 link

## Requirements

Validated locally with:

- Python `3.12+` recommended, validated locally with `3.13.3`
- Node.js `20+` recommended, validated locally with `22.14.0`
- npm `10+`, validated locally with `10.9.2`
- FFmpeg available in `PATH`
- An `OPENAI_API_KEY`

A virtual environment is recommended for isolation, but it is not strictly required if you already manage Python dependencies another way.

## Quick Start

### 1. Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
npm --prefix ui install
```

Install FFmpeg if it is not already on your machine:

```bash
brew install ffmpeg
```

### 2. Configure environment

```bash
cp .env.example .env
```

Add your `OPENAI_API_KEY` to `.env`.

### 3. Start the backend

```bash
source venv/bin/activate
uvicorn server.app:app --reload --port 8000
```

### 4. Start the UI

```bash
npm --prefix ui run dev
```

### 5. Open the app

- UI: `http://127.0.0.1:5173`
- API: `http://127.0.0.1:8000`

## Local Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| UI | Vite + vanilla JS | Submit runs, poll status, inspect results |
| API | FastAPI | Local HTTP surface for runs, results, media, and thumbnails |
| Queue | Single background worker thread | Processes runs sequentially and updates progress |
| Persistence | SQLite | Stores run metadata, status, options, errors, and result summaries |
| AI pipeline | Whisper + OpenAI `gpt-5.4` | Transcribe, score moments, and generate clip metadata |
| Media pipeline | `yt-dlp`, FFmpeg, MediaPipe/OpenCV | Download, crop, caption, and render clips |

More implementation detail lives in [`docs/architecture.md`](docs/architecture.md).

## CLI Usage

Run the core pipeline directly:

```bash
python main.py "https://youtube.com/watch?v=VIDEO_ID"
```

Batch mode:

```bash
python main.py --batch urls.txt
```

Example with options:

```bash
python main.py "https://youtube.com/watch?v=VIDEO_ID" \
  --max-clips 3 \
  --whisper-model medium \
  --llm-model gpt-5.4 \
  --output ./my_output
```

## SQLite and Local Artifacts

The local app stores queue and run history in `data/youtube_to_shorts_ai.sqlite3` by default. Existing local databases from earlier versions are still picked up automatically for backward compatibility.

There is a single `runs` table that tracks:

- source URL and browser-scoped owner
- queue state, progress, and timestamps
- run options and compact result metadata
- artifact locations, error details, and completion state

Generated assets are kept alongside that metadata:

- `downloads/<run_id>/` for source media
- `output/<run_id>/` for clips, transcript, summary, manifest, and thumbnails

Helpful maintenance commands:

```bash
python scripts/runs_db.py stats
python scripts/runs_db.py list --limit 20
python scripts/runs_db.py delete-failed --yes
python scripts/runs_db.py prune --yes
```

## Project Layout

```text
.
├── README.md
├── alpha_finder.md
├── Makefile
├── main.py
├── app_config.py
├── docs/
│   ├── architecture.md
│   ├── media/
│   └── archive/planning/
├── prompts/
│   └── alpha_finder.txt
├── scripts/
│   ├── runs_db.py
│   └── debug/
├── server/
│   ├── app.py
│   ├── db.py
│   ├── run_artifacts.py
│   └── worker.py
├── src/
│   ├── downloader.py
│   ├── transcriber.py
│   ├── alpha_finder.py
│   ├── clipper.py
│   ├── captioner.py
│   └── thumbnails.py
├── tests/
├── ui/
└── assets/mediapipe/
```

## Development

Common local commands:

```bash
make install
make install-ui
make backend
make ui
make test
make lint
```

Direct commands still work if you prefer not to use `make`.

## Notes

- `YTSAI_RUNTIME_ROOT` can move local runtime folders (`data/`, `downloads/`, `output/`, `models/`) outside the repo if you want a cleaner working tree.
- Legacy environment variable names from earlier versions are still supported so older local setups do not break.
- The app keeps run history scoped per browser using an anonymous cookie, so different browsers get separate local run lists.
- License selection is still open; add one before publishing if you want the repo to be truly open source.
