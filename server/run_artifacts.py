"""Helpers for resolving and pruning per-run artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

from .config import OUTPUT_DIR

PRESERVED_OUTPUT_FILES = frozenset({"transcript.json"})


def _path_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def resolve_output_dir(raw_path: str | Path | None, *, root: Path | None = None) -> Path | None:
    """Resolve a stored output path into an absolute directory under the output root."""
    if raw_path is None or raw_path == "":
        return None

    root = root or OUTPUT_DIR
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        if path.parts and path.parts[0] == root.name:
            path = Path(*path.parts[1:])
        path = root / path

    resolved = path.resolve()
    if not _path_within(resolved, root):
        raise ValueError(f"Unsafe output path outside {root}: {resolved}")
    if resolved == root.resolve():
        raise ValueError(f"Refusing to operate on output root directory: {resolved}")

    return resolved


def clear_regenerable_outputs(
    raw_output_dir: str | Path | None,
    *,
    preserved_names: Iterable[str] = PRESERVED_OUTPUT_FILES,
    root: Path | None = None,
) -> Path | None:
    """Delete generated run artifacts while preserving static files like transcripts."""
    output_dir = resolve_output_dir(raw_output_dir, root=root)
    if output_dir is None or not output_dir.exists():
        return output_dir

    preserved = set(preserved_names)
    for child in output_dir.iterdir():
        if child.name in preserved:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    return output_dir
