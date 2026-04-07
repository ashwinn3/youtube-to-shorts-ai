"""Compatibility layer around runtime configuration."""

from app_config import (
    DB_PATH,
    DEFAULT_ALPHA_MODEL,
    DATA_DIR,
    DOWNLOADS_DIR,
    OUTPUT_DIR,
    PROJECT_NAME,
    PROJECT_ROOT,
    RUNTIME_ROOT,
    SHARED_ROOT,
    UI_DIR,
    WHISPER_MODELS,
)

__all__ = [
    "DB_PATH",
    "DEFAULT_ALPHA_MODEL",
    "DATA_DIR",
    "DOWNLOADS_DIR",
    "OUTPUT_DIR",
    "PROJECT_NAME",
    "PROJECT_ROOT",
    "RUNTIME_ROOT",
    "SHARED_ROOT",
    "UI_DIR",
    "WHISPER_MODELS",
]
