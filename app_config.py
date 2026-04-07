"""Shared runtime configuration for YouTube to Shorts AI."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_NAME = "YouTube to Shorts AI"
ENV_PREFIX = "YTSAI_"
LEGACY_ENV_PREFIX = "BOK_"

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large")
DEFAULT_ALPHA_MODEL = "gpt-5.4"

_ENV_LOADED = False
ENV_FILE: Path | None = None


def _resolve_path(raw_path: str | os.PathLike[str], *, base: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _legacy_env_name(name: str) -> str | None:
    if name.startswith(ENV_PREFIX):
        return f"{LEGACY_ENV_PREFIX}{name[len(ENV_PREFIX):]}"
    return None


def get_env(name: str) -> str | None:
    candidates = [name]
    legacy_name = _legacy_env_name(name)
    if legacy_name:
        candidates.append(legacy_name)

    for candidate in candidates:
        value = os.getenv(candidate)
        if value not in (None, ""):
            return value
    return None


def load_runtime_env() -> Path | None:
    """Load environment variables from a local env file once."""
    global _ENV_LOADED, ENV_FILE

    if _ENV_LOADED:
        return ENV_FILE

    candidates: list[Path] = []
    env_override = get_env("YTSAI_ENV_FILE")

    if env_override:
        candidates.append(_resolve_path(env_override, base=PROJECT_ROOT))
    candidates.append(PROJECT_ROOT / ".env")

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            load_dotenv(candidate, override=False)
            ENV_FILE = candidate
            break

    _ENV_LOADED = True
    return ENV_FILE


def _env_path(name: str, default: Path, *, relative_to: Path) -> Path:
    raw_value = get_env(name)
    if not raw_value:
        return default
    return _resolve_path(raw_value, base=relative_to)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw_value = get_env(name)
    if raw_value is None:
        return default
    try:
        return max(minimum, int(raw_value))
    except ValueError:
        return default


load_runtime_env()

runtime_root_override = get_env("YTSAI_RUNTIME_ROOT") or get_env("YTSAI_SHARED_ROOT")
RUNTIME_ROOT = (
    _resolve_path(runtime_root_override, base=PROJECT_ROOT)
    if runtime_root_override
    else PROJECT_ROOT
)

# Backward-compatible alias for older local setups and code paths.
SHARED_ROOT = RUNTIME_ROOT

DATA_DIR = _env_path("YTSAI_DATA_DIR", RUNTIME_ROOT / "data", relative_to=RUNTIME_ROOT)
legacy_default_db_path = DATA_DIR / "bok.sqlite3"
default_db_path = DATA_DIR / "youtube_to_shorts_ai.sqlite3"
if not default_db_path.exists() and legacy_default_db_path.exists():
    default_db_path = legacy_default_db_path
DB_PATH = _env_path("YTSAI_DB_PATH", default_db_path, relative_to=RUNTIME_ROOT)
OUTPUT_DIR = _env_path("YTSAI_OUTPUT_DIR", RUNTIME_ROOT / "output", relative_to=RUNTIME_ROOT)
DOWNLOADS_DIR = _env_path(
    "YTSAI_DOWNLOADS_DIR",
    RUNTIME_ROOT / "downloads",
    relative_to=RUNTIME_ROOT,
)
MODEL_DIR = _env_path("YTSAI_MODEL_DIR", RUNTIME_ROOT / "models", relative_to=RUNTIME_ROOT)
UI_DIR = _env_path("YTSAI_UI_DIR", PROJECT_ROOT / "ui", relative_to=PROJECT_ROOT)

DOWNLOAD_RETENTION_HOURS = _env_int("YTSAI_DOWNLOAD_RETENTION_HOURS", 48)
OUTPUT_RETENTION_DAYS = _env_int("YTSAI_OUTPUT_RETENTION_DAYS", 14)
FAILED_RETENTION_DAYS = _env_int("YTSAI_FAILED_RETENTION_DAYS", 7)
RUN_METADATA_RETENTION_DAYS = _env_int("YTSAI_RUN_METADATA_RETENTION_DAYS", 30)

for required_dir in (DATA_DIR, OUTPUT_DIR, DOWNLOADS_DIR, MODEL_DIR):
    required_dir.mkdir(parents=True, exist_ok=True)
