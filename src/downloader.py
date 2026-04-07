"""Video downloader module using yt-dlp."""

from pathlib import Path
from typing import Optional
import yt_dlp
from yt_dlp.utils import DownloadError

from app_config import DOWNLOADS_DIR, get_env
from .utils import sanitize_filename, ensure_dir


class Downloader:
    """Downloads videos from YouTube using yt-dlp."""

    def __init__(self, output_dir: str = str(DOWNLOADS_DIR)):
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

        # Download options - prefer H.264 (avc1) for maximum compatibility
        ydl_opts = {
            'format': 'bestvideo[vcodec^=avc1]+bestaudio[acodec^=mp4a]/best[vcodec^=avc1]/best',
            'outtmpl': str(self.output_dir / f"{safe_title}.%(ext)s"),
            'merge_output_format': 'mp4',
            'quiet': False,
            'no_warnings': False,
            'noplaylist': True,
            'retries': 3,
            'fragment_retries': 3,
            'extractor_retries': 3,
        }

        cookiefile = get_env("YTSAI_YTDLP_COOKIEFILE")
        if cookiefile:
            ydl_opts['cookiefile'] = cookiefile

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                exit_code = ydl.download([url])
        except DownloadError as exc:
            message = str(exc)
            if "403" in message or "Forbidden" in message:
                raise RuntimeError(
                    "YouTube returned HTTP 403 during download. "
                    "This video may need browser cookies or may block this format. "
                    "Set YTSAI_YTDLP_COOKIEFILE=/absolute/path/to/cookies.txt and retry."
                ) from exc
            raise RuntimeError(f"Failed to download video: {message}") from exc

        if exit_code not in (0, None):
            raise RuntimeError(f"yt-dlp exited with code {exit_code}")

        # Find the actual output file
        actual_path = output_path
        if not actual_path.exists():
            # Try common sibling files with the same title prefix.
            candidates = []
            for candidate in self.output_dir.glob(f"{safe_title}*"):
                if not candidate.is_file():
                    continue
                if candidate.suffix.lower() in {'.mp4', '.mkv', '.webm', '.mov', '.m4v', '.avi'}:
                    candidates.append(candidate)

            if candidates:
                candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
                actual_path = candidates[0]
        
        # If we found a file without extension, try to identify it or just use it
        if not actual_path.suffix and actual_path.exists():
            # Rename to .mp4 if it's likely a video file (simple heuristic)
            new_path = actual_path.with_suffix('.mp4')
            if not new_path.exists():
                actual_path.rename(new_path)
                actual_path = new_path

        if not actual_path.exists():
            raise FileNotFoundError(
                "Download finished but no local video file was found. "
                "If you saw a 403/Forbidden error, retry with YTSAI_YTDLP_COOKIEFILE set."
            )
        if actual_path.stat().st_size == 0:
            raise RuntimeError(
                f"Downloaded file is empty: {actual_path}. "
                "This usually indicates a blocked or interrupted download."
            )

        return {
            'path': str(actual_path),
            'title': title,
            'duration': info.get('duration', 0),
            'description': info.get('description', ''),
            'channel': info.get('channel', ''),
            'upload_date': info.get('upload_date', ''),
        }


def download_video(url: str, output_dir: str = str(DOWNLOADS_DIR)) -> dict:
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
