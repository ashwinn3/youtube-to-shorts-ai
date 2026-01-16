"""Transcription module using OpenAI Whisper."""

import os
import json
from pathlib import Path
from typing import Optional
import whisper
import ssl

# Workaround for SSL certificate verify failed errors on macOS
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

from .utils import save_json, format_timestamp


class Transcriber:
    """Transcribes audio/video using OpenAI Whisper."""

    def __init__(self, model_name: str = "base"):
        """
        Initialize transcriber.

        Args:
            model_name: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
                       Larger = more accurate but slower
        """
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy load the Whisper model."""
        if self._model is None:
            print(f"Loading Whisper model '{self.model_name}'...")
            
            # Use a local 'models' directory for caching to prevent re-downloads
            model_root = Path(os.getcwd()) / "models"
            model_root.mkdir(exist_ok=True)
            
            self._model = whisper.load_model(self.model_name, download_root=str(model_root))
        return self._model

    def transcribe(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """
        Transcribe a video/audio file.

        Args:
            video_path: Path to video/audio file
            output_path: Optional path to save transcript JSON
            language: Optional language code (e.g., 'en', 'es')

        Returns:
            dict with keys: 'text', 'segments', 'language'
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        print(f"Transcribing: {video_path.name}")

        # Transcribe with word-level timestamps
        options = {
            'word_timestamps': True,
            'verbose': False,
        }
        if language:
            options['language'] = language

        result = self.model.transcribe(str(video_path), **options)

        # Process segments for easier use
        processed_segments = []
        for segment in result.get('segments', []):
            processed_segment = {
                'id': segment['id'],
                'start': segment['start'],
                'end': segment['end'],
                'start_formatted': format_timestamp(segment['start']),
                'end_formatted': format_timestamp(segment['end']),
                'text': segment['text'].strip(),
            }

            # Include word-level timestamps if available
            if 'words' in segment:
                processed_segment['words'] = [
                    {
                        'word': w.get('word', w.get('text', '')).strip(),
                        'start': w['start'],
                        'end': w['end'],
                    }
                    for w in segment['words']
                ]

            processed_segments.append(processed_segment)

        transcript = {
            'text': result['text'].strip(),
            'language': result.get('language', 'en'),
            'segments': processed_segments,
            'source_file': str(video_path),
        }

        # Save if output path provided
        if output_path:
            save_json(transcript, output_path)
            print(f"Transcript saved to: {output_path}")

        return transcript


def transcribe_video(
    video_path: str,
    model_name: str = "base",
    output_path: Optional[str] = None,
) -> dict:
    """Convenience function to transcribe a video."""
    transcriber = Transcriber(model_name)
    return transcriber.transcribe(video_path, output_path)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = transcribe_video(sys.argv[1])
        print(f"Language: {result['language']}")
        print(f"Segments: {len(result['segments'])}")
        print(f"\nFirst 500 chars:\n{result['text'][:500]}")
