import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from server.db import RunStore
from server.worker import RunWorker


class RunWorkerWorkspaceTest(unittest.TestCase):
    def test_worker_uses_run_scoped_workspaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "bok.sqlite3"
            output_root = tmp_path / "output"
            downloads_root = tmp_path / "downloads"
            store = RunStore(db_path)
            worker = RunWorker(store)

            run_a = store.create_run("viewer-a", "https://example.com/video", options={})
            run_b = store.create_run("viewer-b", "https://example.com/video", options={})
            process_calls: list[dict] = []

            def fake_process_video(**kwargs):
                process_calls.append(kwargs)
                workspace_path = Path(kwargs["output_dir"]) / kwargs["workspace_name"]
                return {
                    "output_dir": str(workspace_path),
                    "extracted_clips": [],
                    "clips_result": {},
                    "video_info": {
                        "path": str(Path(kwargs["downloads_dir"]) / "source.mp4"),
                        "title": "Same Title",
                    },
                }

            with patch("server.worker.OUTPUT_DIR", output_root), patch(
                "server.worker.DOWNLOADS_DIR", downloads_root
            ), patch("server.worker.process_video", side_effect=fake_process_video):
                worker._process_run(store.claim_next_run())
                worker._process_run(store.claim_next_run())

            self.assertEqual(process_calls[0]["workspace_name"], run_a["id"])
            self.assertEqual(process_calls[1]["workspace_name"], run_b["id"])
            self.assertEqual(process_calls[0]["downloads_dir"], str(downloads_root / run_a["id"]))
            self.assertEqual(process_calls[1]["downloads_dir"], str(downloads_root / run_b["id"]))
            self.assertEqual(store.get_run(run_a["id"])["output_dir"], str(output_root / run_a["id"]))
            self.assertEqual(store.get_run(run_b["id"])["output_dir"], str(output_root / run_b["id"]))


if __name__ == "__main__":
    unittest.main()
