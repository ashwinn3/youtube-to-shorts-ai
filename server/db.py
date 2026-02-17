"""SQLite-backed run store and lightweight queue state."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4


def utc_now_iso() -> str:
    """Return timezone-aware UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    """Persist run metadata and queue state in SQLite."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_step TEXT NOT NULL,
                    progress INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    result_json TEXT,
                    output_dir TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_runs_status_created
                ON runs(status, created_at);

                CREATE INDEX IF NOT EXISTS idx_runs_created
                ON runs(created_at);
                """
            )

    def _row_to_run(self, row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
        if row is None:
            return None

        options = json.loads(row["options_json"]) if row["options_json"] else {}
        result = json.loads(row["result_json"]) if row["result_json"] else None

        return {
            "id": row["id"],
            "url": row["url"],
            "status": row["status"],
            "current_step": row["current_step"],
            "progress": row["progress"],
            "message": row["message"],
            "options": options,
            "result": result,
            "output_dir": row["output_dir"],
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }

    def create_run(self, url: str, options: dict[str, Any]) -> dict[str, Any]:
        run_id = uuid4().hex
        now = utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, url, status, current_step, progress, message,
                    options_json, created_at, updated_at
                ) VALUES (?, ?, 'queued', 'queued', 0, 'Waiting in queue', ?, ?, ?)
                """,
                (run_id, url, json.dumps(options), now, now),
            )

        return self.get_run(run_id)

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row)

    def list_runs(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM runs
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def claim_next_run(self) -> Optional[dict[str, Any]]:
        """Atomically move oldest queued run into running state."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT id FROM runs
                WHERE status = 'queued'
                ORDER BY created_at ASC
                LIMIT 1
                """
            ).fetchone()

            if row is None:
                conn.commit()
                return None

            now = utc_now_iso()
            updated = conn.execute(
                """
                UPDATE runs
                SET
                    status = 'running',
                    current_step = 'starting',
                    progress = 1,
                    message = 'Starting run',
                    started_at = COALESCE(started_at, ?),
                    updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (now, now, row["id"]),
            ).rowcount
            conn.commit()

            if updated != 1:
                return None

        return self.get_run(row["id"])

    def update_progress(self, run_id: str, step: str, progress: int, message: str) -> None:
        now = utc_now_iso()
        bounded_progress = max(0, min(100, int(progress)))
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET
                    current_step = ?,
                    progress = ?,
                    message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (step, bounded_progress, message, now, run_id),
            )

    def complete_run(self, run_id: str, result: dict[str, Any], output_dir: str) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET
                    status = 'completed',
                    current_step = 'complete',
                    progress = 100,
                    message = 'Run completed',
                    result_json = ?,
                    output_dir = ?,
                    error = NULL,
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(result), output_dir, now, now, run_id),
            )

    def fail_run(self, run_id: str, error: str) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET
                    status = 'failed',
                    current_step = 'failed',
                    message = 'Run failed',
                    error = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (error, now, now, run_id),
            )

    def cancel_run(self, run_id: str) -> bool:
        now = utc_now_iso()
        with self._connect() as conn:
            updated = conn.execute(
                """
                UPDATE runs
                SET
                    status = 'canceled',
                    current_step = 'canceled',
                    progress = 0,
                    message = 'Run canceled',
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (now, now, run_id),
            ).rowcount
        return updated == 1

    def status_counts(self) -> dict[str, int]:
        counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "canceled": 0}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS count FROM runs GROUP BY status"
            ).fetchall()

        for row in rows:
            status = row["status"]
            counts[status] = row["count"]

        return counts
