#!/usr/bin/env python3
"""Manage local BoK run history stored in SQLite."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "bok.sqlite3"
ALL_STATUSES = ("queued", "running", "completed", "failed", "canceled")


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


def cmd_delete_failed(conn: sqlite3.Connection, yes: bool, older_than_days: int | None) -> int:
    _ensure_yes(yes, "delete failed runs")

    params: list[object] = []
    where = ["status = 'failed'"]
    if older_than_days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        where.append("finished_at IS NOT NULL")
        where.append("finished_at < ?")
        params.append(cutoff.isoformat())

    where_sql = " AND ".join(where)
    cur = conn.execute(f"DELETE FROM runs WHERE {where_sql}", params)
    conn.commit()
    print(f"Deleted {cur.rowcount} failed run(s).")
    return 0


def cmd_delete_run(conn: sqlite3.Connection, run_id: str, yes: bool) -> int:
    _ensure_yes(yes, f"delete run {run_id}")
    cur = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
    conn.commit()
    if cur.rowcount == 0:
        print("No run found for given id.")
        return 1
    print(f"Deleted run {run_id}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage BoK local run DB")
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

        parser.print_help()
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
