"""Video clipper module using FFmpeg."""

import os
import subprocess
from pathlib import Path
from typing import Optional

from .utils import ensure_dir, sanitize_filename, format_timestamp


class Clipper:
    """Extracts and formats video clips using FFmpeg."""

    def __init__(self, output_dir: str = "./output"):
        self.output_dir = ensure_dir(output_dir)

    def extract_clip(
        self,
        video_path: str,
        start_seconds: float,
        end_seconds: float,
        output_name: str,
        vertical: bool = True,
        add_padding: float = 0.5,
    ) -> str:
        """
        Extract a clip from a video.

        Args:
            video_path: Path to source video
            start_seconds: Start time in seconds
            end_seconds: End time in seconds
            output_name: Name for output file (without extension)
            vertical: If True, crop to 9:16 vertical format
            add_padding: Seconds to add before/after clip

        Returns:
            Path to output clip
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Apply padding
        start = max(0, start_seconds - add_padding)
        duration = (end_seconds - start_seconds) + (add_padding * 2)

        safe_name = sanitize_filename(output_name)
        output_path = self.output_dir / f"{safe_name}.mp4"

        # Build FFmpeg command
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output
            '-ss', str(start),  # Start time (before -i for fast seek)
            '-i', str(video_path),
            '-t', str(duration),  # Duration
        ]

        if vertical:
            # Crop to 9:16 vertical format (center crop)
            # This takes the center portion of the video
            cmd.extend([
                '-vf', 'crop=ih*9/16:ih,scale=1080:1920',
            ])

        # Output settings
        cmd.extend([
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-c:a', 'aac',
            '-b:a', '128k',
            '-movflags', '+faststart',  # Web optimization
            str(output_path),
        ])

        print(f"Extracting clip: {output_name}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {result.stderr}")

        return str(output_path)

    def extract_clips_from_analysis(
        self,
        video_path: str,
        clips_data: dict | list,
        video_name: str = "video",
        vertical: bool = True,
    ) -> list[dict]:
        """
        Extract all clips from alpha finder analysis.

        Args:
            video_path: Path to source video
            clips_data: Dict with 'clips' key or list of clip dicts
            video_name: Base name for output files
            vertical: If True, crop to 9:16 format

        Returns:
            List of dicts with clip info and output paths
        """
        clips = clips_data if isinstance(clips_data, list) else clips_data.get('clips', [])

        # Create subdirectory for this video
        video_output_dir = self.output_dir / sanitize_filename(video_name)
        ensure_dir(video_output_dir)
        self.output_dir = video_output_dir

        results = []
        for i, clip in enumerate(clips, 1):
            try:
                output_name = f"clip_{i:03d}_{clip.get('tags', ['clip'])[0]}"
                output_path = self.extract_clip(
                    video_path=video_path,
                    start_seconds=clip['start_seconds'],
                    end_seconds=clip['end_seconds'],
                    output_name=output_name,
                    vertical=vertical,
                )

                results.append({
                    **clip,
                    'output_path': output_path,
                    'clip_number': i,
                })
                print(f"  ✓ Clip {i}: {output_path}")

            except Exception as e:
                print(f"  ✗ Clip {i} failed: {e}")
                results.append({
                    **clip,
                    'error': str(e),
                    'clip_number': i,
                })

        return results


def extract_clips(
    video_path: str,
    clips_data: dict,
    output_dir: str = "./output",
    video_name: str = "video",
) -> list[dict]:
    """Convenience function to extract clips."""
    clipper = Clipper(output_dir)
    return clipper.extract_clips_from_analysis(video_path, clips_data, video_name)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 3:
        # Usage: python clipper.py video.mp4 10.5 70.5
        video = sys.argv[1]
        start = float(sys.argv[2])
        end = float(sys.argv[3])
        clipper = Clipper()
        result = clipper.extract_clip(video, start, end, "test_clip")
        print(f"Created: {result}")
