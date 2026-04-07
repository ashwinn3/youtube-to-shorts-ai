import sqlite3
import tempfile
import unittest
from pathlib import Path

from server.db import LEGACY_VIEWER_ID, RunStore


class RunStoreTest(unittest.TestCase):
    def test_requeue_running_runs_resets_claimed_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "bok.sqlite3"
            store = RunStore(db_path)

            created = store.create_run("viewer-a", "https://example.com/video", options={})
            claimed = store.claim_next_run()

            self.assertIsNotNone(claimed)
            self.assertEqual(claimed["status"], "running")

            recovered = store.requeue_running_runs()
            run = store.get_run(created["id"])

            self.assertEqual(recovered, 1)
            self.assertIsNotNone(run)
            self.assertEqual(run["status"], "queued")
            self.assertEqual(run["current_step"], "queued")
            self.assertEqual(run["progress"], 0)
            self.assertIsNone(run["started_at"])
            self.assertIsNone(run["finished_at"])

    def test_requeue_run_resets_terminal_run_and_replaces_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "bok.sqlite3"
            store = RunStore(db_path)

            created = store.create_run(
                "viewer-a",
                "https://example.com/video",
                options={"llm_model": "gpt-5.2", "max_clips": 3},
            )
            store.claim_next_run()
            store.complete_run(
                created["id"],
                result={"clips": [{"clip_number": 1}], "video_info": {"title": "Example"}},
                output_dir="/tmp/output/example",
            )

            requeued = store.requeue_run(
                created["id"],
                options={"llm_model": "gpt-5.4", "max_clips": 3},
                viewer_id="viewer-a",
            )

            self.assertIsNotNone(requeued)
            self.assertEqual(requeued["status"], "queued")
            self.assertEqual(requeued["current_step"], "queued")
            self.assertEqual(requeued["progress"], 0)
            self.assertEqual(requeued["message"], "Queued for regeneration")
            self.assertEqual(requeued["options"]["llm_model"], "gpt-5.4")
            self.assertIsNone(requeued["result"])
            self.assertIsNone(requeued["error"])
            self.assertIsNone(requeued["started_at"])
            self.assertIsNone(requeued["finished_at"])

    def test_viewer_scoping_limits_queries_to_one_browser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "bok.sqlite3"
            store = RunStore(db_path)

            run_a = store.create_run("viewer-a", "https://example.com/a", options={})
            run_b = store.create_run("viewer-b", "https://example.com/b", options={})

            self.assertEqual([run["id"] for run in store.list_runs(viewer_id="viewer-a")], [run_a["id"]])
            self.assertEqual([run["id"] for run in store.list_runs(viewer_id="viewer-b")], [run_b["id"]])
            self.assertIsNotNone(store.get_run(run_a["id"], viewer_id="viewer-a"))
            self.assertIsNone(store.get_run(run_b["id"], viewer_id="viewer-a"))
            self.assertTrue(store.cancel_run(run_a["id"], viewer_id="viewer-a"))
            self.assertFalse(store.cancel_run(run_b["id"], viewer_id="viewer-a"))

            counts = store.status_counts(viewer_id="viewer-a")
            self.assertEqual(counts["canceled"], 1)
            self.assertEqual(counts["queued"], 0)

    def test_existing_rows_migrate_to_legacy_shared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "bok.sqlite3"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE runs (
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

                INSERT INTO runs (
                    id, url, status, current_step, progress, message,
                    options_json, created_at, updated_at
                ) VALUES (
                    'legacy-run',
                    'https://example.com/video',
                    'queued',
                    'queued',
                    0,
                    'Waiting in queue',
                    '{}',
                    '2026-03-01T00:00:00+00:00',
                    '2026-03-01T00:00:00+00:00'
                );
                """
            )
            conn.commit()
            conn.close()

            store = RunStore(db_path)

            migrated = store.get_run("legacy-run")
            self.assertIsNotNone(migrated)
            self.assertEqual(migrated["viewer_id"], LEGACY_VIEWER_ID)
            self.assertEqual(store.list_runs(viewer_id="viewer-a"), [])

            verify_conn = sqlite3.connect(db_path)
            try:
                viewer_id = verify_conn.execute(
                    "SELECT viewer_id FROM runs WHERE id = 'legacy-run'"
                ).fetchone()[0]
            finally:
                verify_conn.close()

            self.assertEqual(viewer_id, LEGACY_VIEWER_ID)

    def test_maybe_claim_legacy_runs_assigns_upgrade_data_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "bok.sqlite3"
            store = RunStore(db_path)

            legacy = store.create_run(LEGACY_VIEWER_ID, "https://example.com/video", options={})
            claimed = store.maybe_claim_legacy_runs("viewer-a")

            self.assertEqual(claimed, 1)
            self.assertEqual(store.get_run(legacy["id"])["viewer_id"], "viewer-a")
            self.assertEqual(store.maybe_claim_legacy_runs("viewer-b"), 0)


if __name__ == "__main__":
    unittest.main()
