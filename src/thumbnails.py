"""Helpers for generating cached still-image thumbnails for rendered clips."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from .utils import ensure_dir

try:
    import cv2
except ImportError:  # pragma: no cover - exercised via ffmpeg fallback
    cv2 = None


DEFAULT_THUMBNAIL_WIDTH = 208
DEFAULT_THUMBNAIL_QUALITY = 82


def output_relative_path(file_path: str | Path | None, output_root: str | Path) -> Optional[Path]:
    """Normalize a stored clip path into a path relative to the output root."""
    if not file_path:
        return None

    output_root_path = Path(output_root).expanduser().resolve(strict=False)
    path = Path(file_path).expanduser()

    if path.is_absolute():
        try:
            return path.resolve(strict=False).relative_to(output_root_path)
        except ValueError:
            return None

    parts = path.parts
    if parts and parts[0] in {"output", output_root_path.name}:
        relative = Path(*parts[1:])
    else:
        relative = path

    resolved = (output_root_path / relative).resolve(strict=False)
    try:
        resolved.relative_to(output_root_path)
    except ValueError:
        return None
    return relative


def resolve_output_path(file_path: str | Path | None, output_root: str | Path) -> Optional[Path]:
    """Resolve a stored clip path to an absolute path within the output root."""
    relative = output_relative_path(file_path, output_root)
    if relative is None:
        return None
    output_root_path = Path(output_root).expanduser().resolve(strict=False)
    return (output_root_path / relative).resolve(strict=False)


def thumbnail_path_for_video(video_path: str | Path) -> Path:
    """Return the cached thumbnail path for a rendered clip."""
    return Path(video_path).with_suffix(".thumb.jpg")


def ensure_thumbnail(
    video_path: str | Path,
    *,
    width: int = DEFAULT_THUMBNAIL_WIDTH,
    quality: int = DEFAULT_THUMBNAIL_QUALITY,
) -> Optional[Path]:
    """Return a cached thumbnail path, generating it if required."""
    video_file = Path(video_path)
    if not video_file.exists() or not video_file.is_file():
        return None

    thumbnail_path = thumbnail_path_for_video(video_file)
    if _thumbnail_is_fresh(video_file, thumbnail_path):
        return thumbnail_path

    ensure_dir(thumbnail_path.parent)
    temp_path = thumbnail_path.with_suffix(".tmp.jpg")
    if temp_path.exists():
        temp_path.unlink()

    generated = _generate_thumbnail_with_opencv(
        video_file,
        temp_path,
        width=width,
        quality=quality,
    ) or _generate_thumbnail_with_ffmpeg(
        video_file,
        temp_path,
        width=width,
        quality=quality,
    )

    if not generated:
        if temp_path.exists():
            temp_path.unlink()
        return None

    temp_path.replace(thumbnail_path)
    return thumbnail_path


def _thumbnail_is_fresh(video_path: Path, thumbnail_path: Path) -> bool:
    return thumbnail_path.exists() and thumbnail_path.stat().st_mtime >= video_path.stat().st_mtime


def _target_timestamp_seconds(video_path: Path) -> float:
    if cv2 is None:
        return 0.5

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return 0.5

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps <= 0 or frame_count <= 0:
            return 0.5

        duration = frame_count / fps
        if duration <= 0:
            return 0.5
        return max(0.1, min(0.75, duration * 0.15))
    finally:
        capture.release()


def _generate_thumbnail_with_opencv(
    video_path: Path,
    thumbnail_path: Path,
    *,
    width: int,
    quality: int,
) -> bool:
    if cv2 is None:
        return False

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return False

        capture.set(cv2.CAP_PROP_POS_MSEC, _target_timestamp_seconds(video_path) * 1000)
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        if not ok or frame is None:
            return False

        height, original_width = frame.shape[:2]
        if original_width <= 0 or height <= 0:
            return False

        target_width = min(width, original_width)
        target_height = max(1, int(round(height * (target_width / original_width))))
        resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
        return bool(
            cv2.imwrite(
                str(thumbnail_path),
                resized,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
            )
        )
    finally:
        capture.release()


def _generate_thumbnail_with_ffmpeg(
    video_path: Path,
    thumbnail_path: Path,
    *,
    width: int,
    quality: int,
) -> bool:
    quality_scale = "4" if quality >= 80 else "6"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{_target_timestamp_seconds(video_path):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-2:force_original_aspect_ratio=decrease",
        "-q:v",
        quality_scale,
        str(thumbnail_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=False)
    except (FileNotFoundError, OSError):
        return False
    return result.returncode == 0 and thumbnail_path.exists()
