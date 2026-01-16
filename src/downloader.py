"""Video downloader module using yt-dlp."""

import os
from pathlib import Path
from typing import Optional
import yt_dlp

from .utils import sanitize_filename, ensure_dir


class Downloader:
    """Downloads videos from YouTube using yt-dlp."""

    def __init__(self, output_dir: str = "./downloads"):
        self.output_dir = ensure_dir(output_dir)

    def download(self, url: str, filename: Optional[str] = None) -> dict:
        """
        Download a video from URL.

        Args:
            url: YouTube video URL
            filename: Optional custom filename (without extension)

        Returns:
            dict with keys: 'path', 'title', 'duration', 'description'
        """
        # First, get video info without downloading
        with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
            info = ydl.extract_info(url, download=False)

        title = info.get('title', 'video')
        safe_title = filename or sanitize_filename(title)
        output_path = self.output_dir / f"{safe_title}.mp4"

        # Download options - use format that doesn't require merging if ffmpeg unavailable
        ydl_opts = {
            # Try best combined format first, fall back to best single format
            'format': 'best[ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best',
            'outtmpl': str(self.output_dir / f"{safe_title}.%(ext)s"),
            'merge_output_format': 'mp4',
            'quiet': False,
            'no_warnings': False,
            'ignoreerrors': True,  # Don't abort on non-critical errors
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        # Find the actual output file
        actual_path = output_path
        if not actual_path.exists():
            # Try common variations
            for ext in ['.mp4', '.mkv', '.webm', '']:
                test_path = output_path.with_suffix(ext)
                if test_path.exists():
                    actual_path = test_path
                    break
        
        # If we found a file without extension, try to identify it or just use it
        if not actual_path.suffix and actual_path.exists():
            # Rename to .mp4 if it's likely a video file (simple heuristic)
            new_path = actual_path.with_suffix('.mp4')
            if not new_path.exists():
                actual_path.rename(new_path)
                actual_path = new_path

        return {
            'path': str(actual_path),
            'title': title,
            'duration': info.get('duration', 0),
            'description': info.get('description', ''),
            'channel': info.get('channel', ''),
            'upload_date': info.get('upload_date', ''),
        }


def download_video(url: str, output_dir: str = "./downloads") -> dict:
    """Convenience function to download a video."""
    downloader = Downloader(output_dir)
    return downloader.download(url)


if __name__ == "__main__":
    # Quick test
    import sys
    if len(sys.argv) > 1:
        result = download_video(sys.argv[1])
        print(f"Downloaded: {result['path']}")
        print(f"Title: {result['title']}")
        print(f"Duration: {result['duration']}s")
