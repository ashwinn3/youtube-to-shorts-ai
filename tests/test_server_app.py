import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server.app as server_app


class _StubWorker:
    def __init__(self, store):
        self.store = store

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def join(self, timeout: float | None = None) -> None:
        return None


class ServerAppTest(unittest.TestCase):
    def test_decorate_result_adds_owned_media_and_thumbnail_urls(self) -> None:
        decorated = server_app._decorate_result(
            "run-123",
            {
                "clips": [
                    {
                        "clip_number": 1,
                        "output_path": "/tmp/output/run-123/clip_001.mp4",
                    }
                ]
            },
        )

        self.assertEqual(
            decorated["clips"][0]["media_url"],
            "/api/v1/runs/run-123/media/1",
        )
        self.assertEqual(
            decorated["clips"][0]["thumbnail_url"],
            "/api/v1/runs/run-123/thumbnail/1",
        )

    def test_run_response_exposes_owned_clip_previews(self) -> None:
        response = server_app._run_response(
            {
                "id": "run-123",
                "viewer_id": "viewer-a",
                "url": "https://example.com/video",
                "status": "completed",
                "current_step": "complete",
                "progress": 100,
                "message": "done",
                "error": None,
                "options": {},
                "created_at": "2026-03-08T00:00:00+00:00",
                "updated_at": "2026-03-08T00:00:00+00:00",
                "started_at": "2026-03-08T00:00:00+00:00",
                "finished_at": "2026-03-08T00:01:00+00:00",
                "output_dir": "/tmp/output/run-123",
                "result": {
                    "clip_count": 2,
                    "successful_clips": 1,
                    "clips": [
                        {
                            "clip_number": 1,
                            "output_path": "/tmp/output/run-123/clip_001.mp4",
                        },
                        {
                            "clip_number": 2,
                            "error": "render failed",
                        },
                    ],
                },
            }
        )

        self.assertEqual(response["clip_count"], 2)
        self.assertEqual(response["successful_clips"], 1)
        self.assertEqual(
            response["clip_previews"],
            [
                {
                    "clip_number": 1,
                    "thumbnail_url": "/api/v1/runs/run-123/thumbnail/1",
                }
            ],
        )

    def test_api_scopes_runs_to_each_browser_cookie(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "bok.sqlite3"
            output_root = tmp_path / "output"
            output_root.mkdir()

            with patch.object(server_app, "DB_PATH", db_path), patch.object(
                server_app, "OUTPUT_DIR", output_root
            ), patch.object(server_app, "RunWorker", _StubWorker):
                with TestClient(server_app.app) as client_a:
                    health = client_a.get("/api/v1/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertIn(server_app.VIEWER_COOKIE_NAME, client_a.cookies)

                    create = client_a.post(
                        "/api/v1/runs",
                        json={"url": "https://example.com/video"},
                    )
                    self.assertEqual(create.status_code, 201)
                    run_id = create.json()["id"]

                with TestClient(server_app.app) as client_b:
                    runs = client_b.get("/api/v1/runs")
                    self.assertEqual(runs.status_code, 200)
                    self.assertEqual(runs.json()["count"], 0)

                    hidden = client_b.get(f"/api/v1/runs/{run_id}")
                    self.assertEqual(hidden.status_code, 404)

                    hidden_result = client_b.get(f"/api/v1/runs/{run_id}/result")
                    self.assertEqual(hidden_result.status_code, 404)

    def test_media_and_thumbnail_routes_require_owned_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "bok.sqlite3"
            output_root = tmp_path / "output"
            output_root.mkdir()

            with patch.object(server_app, "DB_PATH", db_path), patch.object(
                server_app, "OUTPUT_DIR", output_root
            ), patch.object(server_app, "RunWorker", _StubWorker):
                with TestClient(server_app.app) as client_a:
                    create = client_a.post(
                        "/api/v1/runs",
                        json={"url": "https://example.com/video"},
                    )
                    run_id = create.json()["id"]

                    run_dir = output_root / run_id
                    run_dir.mkdir(parents=True)
                    clip_path = run_dir / "clip_001.mp4"
                    thumb_path = run_dir / "clip_001.thumb.jpg"
                    clip_path.write_bytes(b"video")
                    thumb_path.write_bytes(b"thumb")

                    store = server_app.app.state.store
                    store.claim_next_run()
                    store.complete_run(
                        run_id,
                        result={
                            "clips": [
                                {
                                    "clip_number": 1,
                                    "output_path": str(clip_path),
                                }
                            ],
                            "video_info": {"title": "Example"},
                        },
                        output_dir=str(run_dir),
                    )

                    media = client_a.get(f"/api/v1/runs/{run_id}/media/1")
                    self.assertEqual(media.status_code, 200)

                    with patch.object(server_app, "ensure_thumbnail", return_value=thumb_path):
                        thumb = client_a.get(f"/api/v1/runs/{run_id}/thumbnail/1")
                    self.assertEqual(thumb.status_code, 200)

                with TestClient(server_app.app) as client_b, patch.object(
                    server_app, "ensure_thumbnail", return_value=thumb_path
                ):
                    hidden_media = client_b.get(f"/api/v1/runs/{run_id}/media/1")
                    hidden_thumb = client_b.get(f"/api/v1/runs/{run_id}/thumbnail/1")

                    self.assertEqual(hidden_media.status_code, 404)
                    self.assertEqual(hidden_thumb.status_code, 404)

    def test_first_browser_claims_legacy_runs_on_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "bok.sqlite3"
            output_root = tmp_path / "output"
            output_root.mkdir()

            with patch.object(server_app, "DB_PATH", db_path), patch.object(
                server_app, "OUTPUT_DIR", output_root
            ), patch.object(server_app, "RunWorker", _StubWorker):
                with TestClient(server_app.app) as seeded_client:
                    create = seeded_client.post(
                        "/api/v1/runs",
                        json={"url": "https://example.com/video"},
                    )
                    run_id = create.json()["id"]
                    store = server_app.app.state.store
                    store.claim_next_run()
                    store.complete_run(
                        run_id,
                        result={"clips": [], "video_info": {"title": "Example"}},
                        output_dir=str(output_root / run_id),
                    )
                    with store._connection() as conn:
                        conn.execute(
                            "UPDATE runs SET viewer_id = ? WHERE id = ?",
                            (server_app.LEGACY_VIEWER_ID, run_id),
                        )

                with TestClient(server_app.app) as upgraded_client:
                    runs = upgraded_client.get("/api/v1/runs")
                    self.assertEqual(runs.status_code, 200)
                    self.assertEqual(runs.json()["count"], 1)
                    self.assertEqual(runs.json()["items"][0]["id"], run_id)


if __name__ == "__main__":
    unittest.main()
