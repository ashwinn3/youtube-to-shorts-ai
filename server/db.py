"""SQLite-backed run store and lightweight queue state."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

LEGACY_VIEWER_ID = "legacy_shared"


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

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    viewer_id TEXT NOT NULL,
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
                )
                """
            )
            self._ensure_viewer_column(conn)
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_runs_status_created
                ON runs(status, created_at);

                CREATE INDEX IF NOT EXISTS idx_runs_created
                ON runs(created_at);

                CREATE INDEX IF NOT EXISTS idx_runs_viewer_created
                ON runs(viewer_id, created_at DESC);
                """
            )

    def _ensure_viewer_column(self, conn: sqlite3.Connection) -> None:
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(runs)").fetchall()
        }
        if "viewer_id" in columns:
            return

        conn.execute(
            f"""
            ALTER TABLE runs
            ADD COLUMN viewer_id TEXT NOT NULL DEFAULT '{LEGACY_VIEWER_ID}'
            """
        )
        conn.execute(
            "UPDATE runs SET viewer_id = ? WHERE viewer_id IS NULL OR viewer_id = ''",
            (LEGACY_VIEWER_ID,),
        )

    def _row_to_run(self, row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
        if row is None:
            return None

        options = json.loads(row["options_json"]) if row["options_json"] else {}
        result = json.loads(row["result_json"]) if row["result_json"] else None

        return {
            "id": row["id"],
            "viewer_id": row["viewer_id"],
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

    def create_run(self, viewer_id: str, url: str, options: dict[str, Any]) -> dict[str, Any]:
        run_id = uuid4().hex
        now = utc_now_iso()

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, viewer_id, url, status, current_step, progress, message,
                    options_json, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', 'queued', 0, 'Waiting in queue', ?, ?, ?)
                """,
                (run_id, viewer_id, url, json.dumps(options), now, now),
            )

        return self.get_run(run_id)

    def requeue_run(
        self,
        run_id: str,
        options: dict[str, Any] | None = None,
        *,
        viewer_id: str | None = None,
    ) -> Optional[dict[str, Any]]:
        """Reset a terminal run back into the queue with updated options."""
        run = self.get_run(run_id, viewer_id=viewer_id)
        if run is None:
            return None
        if run["status"] in {"queued", "running"}:
            return None

        next_options = dict(run.get("options") or {})
        if options is not None:
            next_options = dict(options)

        now = utc_now_iso()
        with self._connection() as conn:
            updated = conn.execute(*self._scoped_update_sql(
                """
                UPDATE runs
                SET
                    status = 'queued',
                    current_step = 'queued',
                    progress = 0,
                    message = 'Queued for regeneration',
                    options_json = ?,
                    result_json = NULL,
                    error = NULL,
                    started_at = NULL,
                    finished_at = NULL,
                    updated_at = ?
                WHERE id = ? AND status NOT IN ('queued', 'running')
                """,
                [json.dumps(next_options), now, run_id],
                viewer_id=viewer_id,
            )).rowcount

        if updated != 1:
            return None

        return self.get_run(run_id, viewer_id=viewer_id)

    def get_run(self, run_id: str, *, viewer_id: str | None = None) -> Optional[dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                *self._scoped_select_sql(
                    "SELECT * FROM runs WHERE id = ?",
                    [run_id],
                    viewer_id=viewer_id,
                )
            ).fetchone()
        return self._row_to_run(row)

    def list_runs(
        self,
        *,
        viewer_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                *self._scoped_select_sql(
                    """
                SELECT * FROM runs
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                    [limit, offset],
                    viewer_id=viewer_id,
                )
            ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def claim_next_run(self) -> Optional[dict[str, Any]]:
        """Atomically move oldest queued run into running state."""
        with self._connection() as conn:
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
        with self._connection() as conn:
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
        with self._connection() as conn:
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
        with self._connection() as conn:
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

    def cancel_run(self, run_id: str, *, viewer_id: str | None = None) -> bool:
        now = utc_now_iso()
        with self._connection() as conn:
            updated = conn.execute(*self._scoped_update_sql(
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
                [now, now, run_id],
                viewer_id=viewer_id,
            )).rowcount
        return updated == 1

    def status_counts(self, *, viewer_id: str | None = None) -> dict[str, int]:
        counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "canceled": 0}
        with self._connection() as conn:
            rows = conn.execute(
                *self._scoped_select_sql(
                    "SELECT status, COUNT(*) AS count FROM runs GROUP BY status",
                    [],
                    viewer_id=viewer_id,
                )
            ).fetchall()

        for row in rows:
            status = row["status"]
            counts[status] = row["count"]

        return counts

    def requeue_running_runs(self) -> int:
        """Recover runs stranded in running state after a restart."""
        now = utc_now_iso()
        with self._connection() as conn:
            updated = conn.execute(
                """
                UPDATE runs
                SET
                    status = 'queued',
                    current_step = 'queued',
                    progress = 0,
                    message = 'Recovered after restart',
                    started_at = NULL,
                    finished_at = NULL,
                    updated_at = ?
                WHERE status = 'running'
                """,
                (now,),
            ).rowcount
        return updated

    def maybe_claim_legacy_runs(self, viewer_id: str) -> int:
        """Assign legacy shared rows to the current viewer on one-time upgrades.

        This only runs when the database still contains only legacy rows and the
        current viewer does not yet own any runs, so existing isolated users are
        not disturbed.
        """
        if not viewer_id or viewer_id == LEGACY_VIEWER_ID:
            return 0

        with self._connection() as conn:
            owned_count = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE viewer_id = ?",
                (viewer_id,),
            ).fetchone()[0]
            if owned_count:
                return 0

            scoped_count = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE viewer_id != ?",
                (LEGACY_VIEWER_ID,),
            ).fetchone()[0]
            if scoped_count:
                return 0

            legacy_count = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE viewer_id = ?",
                (LEGACY_VIEWER_ID,),
            ).fetchone()[0]
            if not legacy_count:
                return 0

            updated = conn.execute(
                "UPDATE runs SET viewer_id = ? WHERE viewer_id = ?",
                (viewer_id, LEGACY_VIEWER_ID),
            ).rowcount
        return updated

    def _scoped_select_sql(
        self,
        sql: str,
        params: list[Any],
        *,
        viewer_id: str | None,
    ) -> tuple[str, tuple[Any, ...]]:
        if viewer_id is None:
            return (sql, tuple(params))
        return self._append_viewer_filter(sql, params, viewer_id)

    def _scoped_update_sql(
        self,
        sql: str,
        params: list[Any],
        *,
        viewer_id: str | None,
    ) -> tuple[str, tuple[Any, ...]]:
        if viewer_id is None:
            return (sql, tuple(params))
        return self._append_viewer_filter(sql, params, viewer_id)

    def _append_viewer_filter(
        self,
        sql: str,
        params: list[Any],
        viewer_id: str,
    ) -> tuple[str, tuple[Any, ...]]:
        sql_lower = sql.lower()
        insert_at = len(sql)
        for marker in (" group by", " order by", " limit "):
            index = sql_lower.find(marker)
            if index != -1 and index < insert_at:
                insert_at = index

        prefix = sql[:insert_at].rstrip()
        suffix = sql[insert_at:]
        has_where = "where" in prefix.lower()
        conjunction = " AND " if has_where else " WHERE "
        scoped_sql = f"{prefix}{conjunction}viewer_id = ?{suffix}"
        insert_param_at = prefix.count("?")
        scoped_params = [
            *params[:insert_param_at],
            viewer_id,
            *params[insert_param_at:],
        ]
        return (scoped_sql, tuple(scoped_params))
