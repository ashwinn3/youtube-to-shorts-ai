import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts import runs_db
from server.db import RunStore


class RunsDbPruneTest(unittest.TestCase):
    def test_prune_deletes_completed_run_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            output_root = tmp_path / "output"
            downloads_root = tmp_path / "downloads"
            output_root.mkdir()
            downloads_root.mkdir()

            db_path = tmp_path / "bok.sqlite3"
            store = RunStore(db_path)

            download_file = downloads_root / "source.mp4"
            download_file.write_bytes(b"download")

            output_dir = output_root / "example-video"
            output_dir.mkdir()
            (output_dir / "clip_001.mp4").write_bytes(b"clip")

            created = store.create_run("viewer-a", "https://example.com/video", options={})
            store.claim_next_run()
            store.complete_run(
                created["id"],
                result={
                    "video_info": {
                        "path": str(download_file),
                        "title": "Example Video",
                    },
                    "artifacts": {
                        "output_dir": str(output_dir),
                    },
                },
                output_dir=str(output_dir),
            )

            old_timestamp = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                UPDATE runs
                SET finished_at = ?, updated_at = ?, created_at = ?
                WHERE id = ?
                """,
                (old_timestamp, old_timestamp, old_timestamp, created["id"]),
            )
            conn.commit()
            conn.close()

            conn = runs_db.connect_db(db_path)
            original_output_dir = runs_db.OUTPUT_DIR
            original_downloads_dir = runs_db.DOWNLOADS_DIR
            runs_db.OUTPUT_DIR = output_root
            runs_db.DOWNLOADS_DIR = downloads_root
            try:
                rc = runs_db.cmd_prune(
                    conn,
                    yes=True,
                    downloads_older_than_hours=1,
                    completed_older_than_days=1,
                    failed_older_than_days=1,
                    metadata_older_than_days=30,
                )
            finally:
                conn.close()
                runs_db.OUTPUT_DIR = original_output_dir
                runs_db.DOWNLOADS_DIR = original_downloads_dir

            self.assertEqual(rc, 0)
            self.assertFalse(output_dir.exists())
            self.assertFalse(download_file.exists())

            verify_conn = sqlite3.connect(db_path)
            try:
                remaining = verify_conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            finally:
                verify_conn.close()

            self.assertEqual(remaining, 0)


if __name__ == "__main__":
    unittest.main()
