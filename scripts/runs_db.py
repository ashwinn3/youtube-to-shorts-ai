#!/usr/bin/env python3
"""Manage local YouTube to Shorts AI run history stored in SQLite."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app_config import (  # noqa: E402
    DB_PATH as DEFAULT_DB_PATH,
    DOWNLOADS_DIR,
    DOWNLOAD_RETENTION_HOURS,
    FAILED_RETENTION_DAYS,
    OUTPUT_DIR,
    OUTPUT_RETENTION_DAYS,
    RUN_METADATA_RETENTION_DAYS,
)

ALL_STATUSES = ("queued", "running", "completed", "failed", "canceled")
TERMINAL_STATUSES = ("completed", "failed", "canceled")


def connect_db(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def print_rows(rows: Iterable[sqlite3.Row]) -> None:
    rows = list(rows)
    if not rows:
        print("No runs found.")
        return

    print(f"{'id':<12} {'status':<10} {'step':<12} {'prog':<5} {'created_at':<25} {'url'}")
    print("-" * 120)
    for row in rows:
        run_id = row["id"][:12]
        status = row["status"]
        step = row["current_step"]
        progress = row["progress"]
        created_at = row["created_at"]
        url = row["url"]
        if len(url) > 72:
            url = url[:69] + "..."
        print(f"{run_id:<12} {status:<10} {step:<12} {progress:<5} {created_at:<25} {url}")


def cmd_stats(conn: sqlite3.Connection) -> int:
    total = conn.execute("SELECT COUNT(*) AS count FROM runs").fetchone()["count"]
    print(f"Database: {total} runs")

    counts = {status: 0 for status in ALL_STATUSES}
    for row in conn.execute("SELECT status, COUNT(*) AS count FROM runs GROUP BY status"):
        counts[row["status"]] = row["count"]

    for status in ALL_STATUSES:
        print(f"- {status:<9}: {counts[status]}")

    return 0


def cmd_list(conn: sqlite3.Connection, status: str | None, limit: int) -> int:
    params: list[object] = []
    where_clause = ""
    if status:
        where_clause = "WHERE status = ?"
        params.append(status)

    params.append(limit)
    rows = conn.execute(
        f"""
        SELECT id, url, status, current_step, progress, created_at
        FROM runs
        {where_clause}
        ORDER BY created_at DESC
        LIMIT ?
        """,
        params,
    ).fetchall()

    print_rows(rows)
    return 0


def _ensure_yes(yes: bool, action: str) -> None:
    if yes:
        return
    raise ValueError(f"Refusing to {action} without --yes")


def _parse_result_json(raw_value: str | None) -> dict:
    if not raw_value:
        return {}
    try:
        return json.loads(raw_value)
    except json.JSONDecodeError:
        return {}


def _resolve_artifact_path(raw_path: str | None, *, root: Path) -> Path | None:
    if not raw_path:
        return None

    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path.resolve()

    if path.parts and path.parts[0] == root.name:
        path = Path(*path.parts[1:])

    return (root / path).resolve()


def _path_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _run_output_dir(row: sqlite3.Row) -> Path | None:
    output_dir = row["output_dir"]
    if not output_dir:
        result = _parse_result_json(row["result_json"])
        output_dir = result.get("artifacts", {}).get("output_dir")
    return _resolve_artifact_path(output_dir, root=OUTPUT_DIR)


def _run_download_path(row: sqlite3.Row) -> Path | None:
    result = _parse_result_json(row["result_json"])
    video_path = result.get("video_info", {}).get("path") or result.get("artifacts", {}).get(
        "source_video_path"
    )
    return _resolve_artifact_path(video_path, root=DOWNLOADS_DIR)


def _remove_dir(path: Path | None, *, root: Path) -> bool:
    if path is None or not path.exists():
        return True
    if path.resolve() == root.resolve():
        print(f"Refusing to remove runtime root directory: {path}", file=sys.stderr)
        return False
    if not _path_within(path, root):
        print(f"Skipping unsafe directory outside {root}: {path}", file=sys.stderr)
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def _remove_file(path: Path | None, *, root: Path) -> bool:
    if path is None or not path.exists():
        return True
    if path.resolve() == root.resolve():
        print(f"Refusing to remove runtime root path: {path}", file=sys.stderr)
        return False
    if not _path_within(path, root):
        print(f"Skipping unsafe file outside {root}: {path}", file=sys.stderr)
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def _delete_run_rows(
    conn: sqlite3.Connection,
    rows: Iterable[sqlite3.Row],
    *,
    delete_output: bool,
    delete_download: bool,
) -> int:
    deleted = 0
    for row in rows:
        output_ok = True
        download_ok = True
        if delete_output:
            output_ok = _remove_dir(_run_output_dir(row), root=OUTPUT_DIR)
        if delete_download:
            download_ok = _remove_file(_run_download_path(row), root=DOWNLOADS_DIR)

        if not output_ok or not download_ok:
            continue

        deleted += conn.execute("DELETE FROM runs WHERE id = ?", (row["id"],)).rowcount

    conn.commit()
    return deleted


def _select_runs_by_age(
    conn: sqlite3.Connection,
    *,
    statuses: tuple[str, ...],
    cutoff_iso: str,
) -> list[sqlite3.Row]:
    placeholders = ", ".join("?" for _ in statuses)
    params = [*statuses, cutoff_iso]
    return conn.execute(
        f"""
        SELECT id, status, output_dir, result_json, finished_at, updated_at, created_at
        FROM runs
        WHERE status IN ({placeholders})
          AND COALESCE(finished_at, updated_at, created_at) < ?
        ORDER BY COALESCE(finished_at, updated_at, created_at) ASC
        """,
        params,
    ).fetchall()


def cmd_delete_failed(conn: sqlite3.Connection, yes: bool, older_than_days: int | None) -> int:
    _ensure_yes(yes, "delete failed runs")

    if older_than_days is None:
        rows = conn.execute(
            """
            SELECT id, status, output_dir, result_json, finished_at, updated_at, created_at
            FROM runs
            WHERE status = 'failed'
            ORDER BY COALESCE(finished_at, updated_at, created_at) ASC
            """
        ).fetchall()
    else:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        rows = _select_runs_by_age(conn, statuses=("failed",), cutoff_iso=cutoff.isoformat())

    deleted = _delete_run_rows(conn, rows, delete_output=True, delete_download=True)
    print(f"Deleted {deleted} failed run(s) and their artifacts.")
    return 0


def cmd_delete_run(conn: sqlite3.Connection, run_id: str, yes: bool) -> int:
    _ensure_yes(yes, f"delete run {run_id}")
    rows = conn.execute(
        """
        SELECT id, status, output_dir, result_json, finished_at, updated_at, created_at
        FROM runs
        WHERE id = ?
        """,
        (run_id,),
    ).fetchall()
    if not rows:
        print("No run found for given id.")
        return 1

    deleted = _delete_run_rows(conn, rows, delete_output=True, delete_download=True)
    print(f"Deleted run {run_id} and {deleted} matching database row(s).")
    return 0


def cmd_prune(
    conn: sqlite3.Connection,
    yes: bool,
    downloads_older_than_hours: int,
    completed_older_than_days: int,
    failed_older_than_days: int,
    metadata_older_than_days: int,
) -> int:
    _ensure_yes(yes, "prune old runs and artifacts")

    now = datetime.now(timezone.utc)
    download_cutoff = now - timedelta(hours=downloads_older_than_hours)
    completed_cutoff = now - timedelta(days=completed_older_than_days)
    failed_cutoff = now - timedelta(days=failed_older_than_days)
    metadata_cutoff = now - timedelta(days=metadata_older_than_days)

    terminal_rows = _select_runs_by_age(
        conn,
        statuses=TERMINAL_STATUSES,
        cutoff_iso=download_cutoff.isoformat(),
    )
    removed_downloads = 0
    for row in terminal_rows:
        download_path = _run_download_path(row)
        if download_path is None or not download_path.exists():
            continue
        if _remove_file(download_path, root=DOWNLOADS_DIR):
            removed_downloads += 1

    protected_downloads = {
        download_path
        for row in conn.execute(
            """
            SELECT id, status, output_dir, result_json, finished_at, updated_at, created_at
            FROM runs
            WHERE status IN ('queued', 'running')
            """
        ).fetchall()
        for download_path in [_run_download_path(row)]
        if download_path is not None
    }

    orphan_downloads_removed = 0
    for candidate in DOWNLOADS_DIR.rglob("*"):
        if not candidate.is_file():
            continue
        if candidate in protected_downloads:
            continue
        modified_at = datetime.fromtimestamp(candidate.stat().st_mtime, tz=timezone.utc)
        if modified_at >= download_cutoff:
            continue
        if _remove_file(candidate, root=DOWNLOADS_DIR):
            orphan_downloads_removed += 1

    completed_rows = _select_runs_by_age(
        conn,
        statuses=("completed",),
        cutoff_iso=completed_cutoff.isoformat(),
    )
    completed_deleted = _delete_run_rows(
        conn,
        completed_rows,
        delete_output=True,
        delete_download=True,
    )

    failed_rows = _select_runs_by_age(
        conn,
        statuses=("failed",),
        cutoff_iso=failed_cutoff.isoformat(),
    )
    failed_deleted = _delete_run_rows(
        conn,
        failed_rows,
        delete_output=True,
        delete_download=True,
    )

    metadata_rows = _select_runs_by_age(
        conn,
        statuses=TERMINAL_STATUSES,
        cutoff_iso=metadata_cutoff.isoformat(),
    )
    metadata_rows = [row for row in metadata_rows if row["status"] == "canceled"]
    metadata_deleted = 0
    if metadata_rows:
        placeholders = ", ".join("?" for _ in metadata_rows)
        metadata_deleted = conn.execute(
            f"DELETE FROM runs WHERE id IN ({placeholders})",
            tuple(row["id"] for row in metadata_rows),
        ).rowcount
        conn.commit()

    print(f"Removed download references for {removed_downloads} terminal run(s).")
    print(f"Removed {orphan_downloads_removed} orphan download file(s).")
    print(f"Deleted {completed_deleted} completed run(s) and their output directories.")
    print(f"Deleted {failed_deleted} failed run(s) and their partial artifacts.")
    print(f"Deleted {metadata_deleted} old canceled metadata row(s).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage YouTube to Shorts AI local run DB")
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"Path to SQLite DB (default: {DEFAULT_DB_PATH})",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("stats", help="Show run counts by status")

    list_parser = subparsers.add_parser("list", help="List recent runs")
    list_parser.add_argument("--status", choices=ALL_STATUSES)
    list_parser.add_argument("--limit", type=int, default=20)

    delete_failed_parser = subparsers.add_parser("delete-failed", help="Delete failed runs")
    delete_failed_parser.add_argument("--older-than-days", type=int, default=None)
    delete_failed_parser.add_argument("--yes", action="store_true", help="Confirm deletion")

    delete_run_parser = subparsers.add_parser("delete-run", help="Delete one run by id")
    delete_run_parser.add_argument("--id", required=True)
    delete_run_parser.add_argument("--yes", action="store_true", help="Confirm deletion")

    prune_parser = subparsers.add_parser(
        "prune",
        help="Prune old downloads, outputs, and terminal run metadata",
    )
    prune_parser.add_argument(
        "--downloads-older-than-hours",
        type=int,
        default=DOWNLOAD_RETENTION_HOURS,
        help=f"Delete downloads older than this many hours (default: {DOWNLOAD_RETENTION_HOURS})",
    )
    prune_parser.add_argument(
        "--completed-older-than-days",
        type=int,
        default=OUTPUT_RETENTION_DAYS,
        help=f"Delete completed runs and outputs older than this many days (default: {OUTPUT_RETENTION_DAYS})",
    )
    prune_parser.add_argument(
        "--failed-older-than-days",
        type=int,
        default=FAILED_RETENTION_DAYS,
        help=f"Delete failed runs older than this many days (default: {FAILED_RETENTION_DAYS})",
    )
    prune_parser.add_argument(
        "--metadata-older-than-days",
        type=int,
        default=RUN_METADATA_RETENTION_DAYS,
        help=f"Delete terminal metadata older than this many days (default: {RUN_METADATA_RETENTION_DAYS})",
    )
    prune_parser.add_argument("--yes", action="store_true", help="Confirm pruning")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    db_path = Path(args.db).expanduser().resolve()

    try:
        conn = connect_db(db_path)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        if args.command == "stats":
            return cmd_stats(conn)

        if args.command == "list":
            return cmd_list(conn, args.status, args.limit)

        if args.command == "delete-failed":
            return cmd_delete_failed(conn, args.yes, args.older_than_days)

        if args.command == "delete-run":
            return cmd_delete_run(conn, args.id, args.yes)

        if args.command == "prune":
            return cmd_prune(
                conn,
                args.yes,
                args.downloads_older_than_hours,
                args.completed_older_than_days,
                args.failed_older_than_days,
                args.metadata_older_than_days,
            )

        parser.print_help()
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
