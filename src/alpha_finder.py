"""Alpha Finder module for AI-driven clip selection."""

import json
from pathlib import Path
from typing import Optional
from openai import OpenAI

from app_config import DEFAULT_ALPHA_MODEL, load_runtime_env
from .utils import load_json, save_json, parse_timestamp, format_timestamp

# Load environment variables
load_runtime_env()


class AlphaFinder:
    """Uses LLM to find viral-worthy clips in transcripts."""

    def __init__(self, model: str = DEFAULT_ALPHA_MODEL):
        """
        Initialize AlphaFinder.

        Args:
            model: OpenAI model to use for alpha selection
        """
        self.model = model
        self.client = OpenAI()
        self.system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        """Load the system prompt from file."""
        prompt_path = Path(__file__).parent.parent / "prompts" / "alpha_finder.txt"
        if prompt_path.exists():
            return prompt_path.read_text()
        # Fallback inline prompt
        return """You are an expert at identifying viral-worthy moments in long-form content.
Find 3-5 clips (45-90 seconds each) that would perform best as short-form content.
Output as JSON with clips array containing: start_time, end_time, hook, summary, virality_score, tags."""

    def find_clips(
        self,
        transcript: dict | str,
        max_clips: int = 5,
        min_duration: int = 45,
        max_duration: int = 90,
    ) -> dict:
        """
        Analyze transcript and find viral-worthy clips.

        Args:
            transcript: Transcript dict or path to JSON file
            max_clips: Maximum number of clips to find
            min_duration: Minimum clip duration in seconds
            max_duration: Maximum clip duration in seconds

        Returns:
            dict with 'clips' array and 'analysis_notes'
        """
        # Load transcript if path provided
        if isinstance(transcript, str):
            transcript = load_json(transcript)

        # Build the transcript text with timestamps for context
        transcript_text = self._format_transcript_for_llm(transcript)

        # Build user prompt
        user_prompt = f"""Analyze this transcript and find the {max_clips} most viral-worthy clips.
Each clip should be {min_duration}-{max_duration} seconds long.

TRANSCRIPT:
{transcript_text}

Remember to output valid JSON only, no other text."""

        print(f"Analyzing transcript with {self.model}...")

        # o-series models (reasoning models) restrict temperature to 1
        temperature = 1.0 if self.model.startswith("o") else 0.7

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=temperature,
        )

        # Parse response
        result_text = response.choices[0].message.content
        try:
            result = json.loads(result_text)
        except json.JSONDecodeError:
            raise ValueError(f"Failed to parse LLM response as JSON: {result_text[:500]}")

        # Validate and enrich clips
        clips = result.get('clips', [])
        validated_clips = []

        for clip in clips:
            # Parse timestamps to seconds for validation
            try:
                start_seconds = parse_timestamp(clip['start_time'])
                end_seconds = parse_timestamp(clip['end_time'])
                duration = end_seconds - start_seconds

                validated_clip = {
                    'start_time': clip['start_time'],
                    'end_time': clip['end_time'],
                    'start_seconds': start_seconds,
                    'end_seconds': end_seconds,
                    'duration': duration,
                    'hook': clip.get('hook', ''),
                    'summary': clip.get('summary', ''),
                    'virality_score': clip.get('virality_score', 5.0),
                    'tags': clip.get('tags', []),
                }
                validated_clips.append(validated_clip)
            except (KeyError, ValueError) as e:
                print(f"Warning: Skipping invalid clip: {e}")
                continue

        # Sort by virality score
        validated_clips.sort(key=lambda x: x['virality_score'], reverse=True)

        return {
            'clips': validated_clips,
            'analysis_notes': result.get('analysis_notes', ''),
            'model_used': self.model,
        }

    def _format_transcript_for_llm(self, transcript: dict) -> str:
        """Format transcript with timestamps for LLM analysis."""
        lines = []
        for segment in transcript.get('segments', []):
            start = segment.get('start_formatted', format_timestamp(segment['start']))
            text = segment['text']
            lines.append(f"[{start}] {text}")
        return "\n".join(lines)


def find_alpha_clips(
    transcript_path: str,
    output_path: Optional[str] = None,
    model: str = DEFAULT_ALPHA_MODEL,
) -> dict:
    """Convenience function to find viral clips in a transcript."""
    finder = AlphaFinder(model=model)
    result = finder.find_clips(transcript_path)

    if output_path:
        save_json(result, output_path)
        print(f"Clips saved to: {output_path}")

    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = find_alpha_clips(sys.argv[1])
        print(f"Found {len(result['clips'])} clips:")
        for i, clip in enumerate(result['clips'], 1):
            print(f"\n{i}. [{clip['start_time']} - {clip['end_time']}]")
            print(f"   Score: {clip['virality_score']}")
            print(f"   Hook: {clip['hook'][:60]}...")
