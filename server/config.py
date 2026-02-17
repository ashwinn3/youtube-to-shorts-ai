"""Runtime configuration for the local BoK web server."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "bok.sqlite3"
OUTPUT_DIR = PROJECT_ROOT / "output"
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
UI_DIR = PROJECT_ROOT / "ui"

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large")

for required_dir in (DATA_DIR, OUTPUT_DIR, DOWNLOADS_DIR):
    required_dir.mkdir(parents=True, exist_ok=True)
