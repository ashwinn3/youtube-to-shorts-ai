import tempfile
import unittest
from pathlib import Path

from server import run_artifacts


class RunArtifactsTest(unittest.TestCase):
    def test_clear_regenerable_outputs_preserves_transcript_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            output_root = tmp_path / "output"
            run_dir = output_root / "example-video"
            nested_dir = run_dir / "scratch"

            nested_dir.mkdir(parents=True)
            (run_dir / "transcript.json").write_text("{}")
            (run_dir / "summary.md").write_text("summary")
            (run_dir / "clip_001.mp4").write_bytes(b"clip")
            (nested_dir / "frame.jpg").write_bytes(b"frame")

            cleaned = run_artifacts.clear_regenerable_outputs(
                run_dir,
                preserved_names={"transcript.json"},
                root=output_root,
            )

            self.assertEqual(cleaned, run_dir.resolve())
            self.assertTrue((run_dir / "transcript.json").exists())
            self.assertFalse((run_dir / "summary.md").exists())
            self.assertFalse((run_dir / "clip_001.mp4").exists())
            self.assertFalse(nested_dir.exists())


if __name__ == "__main__":
    unittest.main()
