"""Background worker for processing queued YouTube to Shorts AI runs."""

from __future__ import annotations

import traceback
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread

from main import process_video

from .config import DEFAULT_ALPHA_MODEL, DOWNLOADS_DIR, OUTPUT_DIR
from .db import RunStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunWorker(Thread):
    """Single worker thread that executes queued runs sequentially."""

    def __init__(self, store: RunStore, poll_interval: float = 1.0):
        super().__init__(daemon=True, name="youtube-to-shorts-ai-worker")
        self.store = store
        self.poll_interval = poll_interval
        self._stop_event = Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            next_run = self.store.claim_next_run()
            if not next_run:
                self._stop_event.wait(self.poll_interval)
                continue

            self._process_run(next_run)

    def _process_run(self, run: dict) -> None:
        run_id = run["id"]
        options = run.get("options", {})
        run_output_dir = Path(OUTPUT_DIR) / run_id
        run_downloads_dir = Path(DOWNLOADS_DIR) / run_id

        def progress_callback(step: str, progress: int, message: str) -> None:
            self.store.update_progress(run_id, step, progress, message)

        try:
            result = process_video(
                url=run["url"],
                output_dir=str(OUTPUT_DIR),
                downloads_dir=str(run_downloads_dir),
                whisper_model=options.get("whisper_model", "base"),
                llm_model=options.get("llm_model", DEFAULT_ALPHA_MODEL),
                vertical=options.get("vertical", True),
                max_clips=int(options.get("max_clips", 5)),
                add_captions=options.get("add_captions", True),
                clip_workers=options.get("clip_workers"),
                workspace_name=run_id,
                source_video_path=options.get("source_video_path"),
                source_video_info=options.get("source_video_info"),
                progress_callback=progress_callback,
            )

            compact_result = self._compact_result(result)
            self.store.complete_run(run_id, compact_result, str(run_output_dir))
        except Exception as exc:
            error_trace = traceback.format_exc()
            error_message = f"{exc}\n\n{error_trace}"[-4000:]
            self.store.fail_run(run_id, error_message)

    def _compact_result(self, result: dict) -> dict:
        output_dir = Path(result.get("output_dir", ""))
        clips = result.get("extracted_clips", [])
        successful_clips = len([clip for clip in clips if "error" not in clip])

        return {
            "video_info": result.get("video_info", {}),
            "clips": clips,
            "analysis_notes": result.get("clips_result", {}).get("analysis_notes", ""),
            "model_used": result.get("clips_result", {}).get("model_used", ""),
            "clip_count": len(clips),
            "successful_clips": successful_clips,
            "artifacts": {
                "output_dir": str(output_dir),
                "manifest_path": str(output_dir / "manifest.json") if output_dir else None,
                "summary_path": str(output_dir / "summary.md") if output_dir else None,
                "transcript_path": str(output_dir / "transcript.json") if output_dir else None,
                "source_video_path": result.get("video_info", {}).get("path"),
            },
            "completed_at": _utc_now_iso(),
        }
