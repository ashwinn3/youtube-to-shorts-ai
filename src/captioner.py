"""Module for generating and burning TikTok-style captions using FFmpeg ASS subtitles."""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

try:
    from moviepy import VideoFileClip, TextClip, CompositeVideoClip
except ImportError:
    VideoFileClip = None
    TextClip = None
    CompositeVideoClip = None


class Captioner:
    """Generates and overlays TikTok-style captions using FFmpeg."""

    def __init__(
        self,
        font_name: str = "Arial Bold",
        font_size: int = 45,
        ffmpeg_threads: int = 0,
        video_preset: str = "veryfast",
    ):
        self.font_name = font_name
        self.font_size = font_size
        self.ffmpeg_threads = max(0, ffmpeg_threads)
        self.video_preset = video_preset
        self._ass_supported: Optional[bool] = None
        self._moviepy_fallback_warned = False

    def _remap_time_to_jumpcut_timeline(
        self,
        original_time: float,
        jump_cut_segments: List[tuple],
    ) -> float:
        """
        Remap a timestamp from the original video timeline to the jump-cut video timeline.
        
        Args:
            original_time: Timestamp in the original video
            jump_cut_segments: List of (start, end) tuples representing kept segments
            
        Returns:
            Timestamp in the jump-cut video, or -1 if the time falls outside kept segments
        """
        accumulated_time = 0.0
        for seg_start, seg_end in jump_cut_segments:
            if original_time < seg_start:
                # Time is before this segment (in a removed section)
                return -1
            elif original_time <= seg_end:
                # Time is within this segment
                return accumulated_time + (original_time - seg_start)
            else:
                # Time is after this segment, accumulate and continue
                accumulated_time += (seg_end - seg_start)
        
        # Time is after all segments
        return -1

    def _format_ass_timestamp(self, seconds: float) -> str:
        """Convert float seconds to ASS timestamp H:MM:SS.cs."""
        seconds = max(0.0, seconds)
        total_centiseconds = int(round(seconds * 100))
        hours = total_centiseconds // 360000
        remainder = total_centiseconds % 360000
        minutes = remainder // 6000
        remainder %= 6000
        secs = remainder // 100
        centiseconds = remainder % 100
        return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"

    def _escape_ass_text(self, text: str) -> str:
        """Escape text for ASS dialogue lines."""
        return (
            text.replace("\\", r"\\")
            .replace("{", r"\{")
            .replace("}", r"\}")
            .replace("\n", r"\N")
        )

    def _group_words_into_phrases(self, words: List[Dict]) -> List[List[Dict]]:
        """Group words into short readable phrases."""
        phrases = []
        current_phrase = []

        for i, word in enumerate(words):
            current_phrase.append(word)
            is_last = i == len(words) - 1
            big_gap = False

            if not is_last:
                gap = words[i + 1]["start"] - word["end"]
                if gap > 0.4:
                    big_gap = True

            if len(current_phrase) >= 3 or big_gap or is_last:
                phrases.append(current_phrase)
                current_phrase = []

        return phrases

    def _build_ass_document(self, phrases: List[List[Dict]]) -> str:
        """Create ASS subtitle text from phrase timings."""
        lines = [
            "[Script Info]",
            "ScriptType: v4.00+",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "PlayResX: 1080",
            "PlayResY: 1920",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: BOK,{self.font_name},{self.font_size},&H0000FFFF,&H0000FFFF,&H00000000,&H64000000,"
            "-1,0,0,0,100,100,0,0,1,4,0,2,60,60,260,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]

        for phrase in phrases:
            phrase_start = phrase[0]["start"]
            phrase_end = phrase[-1]["end"]
            if phrase_end <= phrase_start:
                phrase_end = phrase_start + 0.05

            text = " ".join(word["text"] for word in phrase).upper()
            safe_text = self._escape_ass_text(text)
            lines.append(
                "Dialogue: 0,"
                f"{self._format_ass_timestamp(phrase_start)},"
                f"{self._format_ass_timestamp(phrase_end)},"
                "BOK,,0,0,0,,"
                f"{safe_text}"
            )

        return "\n".join(lines) + "\n"

    def _run_ffmpeg(self, cmd: List[str]) -> None:
        """Run ffmpeg quietly with optional thread control."""
        if self.ffmpeg_threads > 0 and "-threads" not in cmd:
            cmd[1:1] = ["-threads", str(self.ffmpeg_threads)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _has_ass_filter(self) -> bool:
        """Check once whether ffmpeg has ASS subtitle filter support."""
        if self._ass_supported is not None:
            return self._ass_supported

        try:
            result = subprocess.run(
                ["ffmpeg", "-hide_banner", "-filters"],
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception:
            self._ass_supported = False
            return False

        self._ass_supported = False
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "ass":
                self._ass_supported = True
                break

        return self._ass_supported

    def _copy_video(self, src_path: str, dst_path: str) -> None:
        """Fast path: copy streams if there are no captions to burn."""
        copy_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            src_path,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            dst_path,
        ]
        try:
            self._run_ffmpeg(copy_cmd)
        except Exception:
            fallback_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                src_path,
                "-c:v",
                "libx264",
                "-preset",
                self.video_preset,
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                dst_path,
            ]
            self._run_ffmpeg(fallback_cmd)

    def _render_with_ass(self, video_path: str, output_path: str, phrases: List[List[Dict]]) -> None:
        """Render captions using ASS subtitles in ffmpeg (fast path)."""
        ass_text = self._build_ass_document(phrases)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".ass", delete=False, encoding="utf-8") as temp_ass:
            temp_ass.write(ass_text)
            ass_path = Path(temp_ass.name)

        escaped_ass_path = (
            str(ass_path)
            .replace("\\", "\\\\")
            .replace(":", "\\:")
            .replace(",", "\\,")
            .replace("'", "\\'")
        )
        ass_filter = f"ass=filename={escaped_ass_path}"

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vf",
            ass_filter,
            "-c:v",
            "libx264",
            "-preset",
            self.video_preset,
            "-crf",
            "23",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            output_path,
        ]

        fallback_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vf",
            ass_filter,
            "-c:v",
            "libx264",
            "-preset",
            self.video_preset,
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            output_path,
        ]

        try:
            self._run_ffmpeg(ffmpeg_cmd)
        except Exception:
            self._run_ffmpeg(fallback_cmd)
        finally:
            try:
                ass_path.unlink(missing_ok=True)
            except Exception:
                pass

    def _render_with_moviepy(self, video_path: str, output_path: str, phrases: List[List[Dict]]) -> None:
        """Fallback renderer for systems without ffmpeg subtitle filters."""
        if VideoFileClip is None or TextClip is None or CompositeVideoClip is None:
            raise RuntimeError("moviepy is not installed, and ffmpeg subtitle rendering is unavailable")

        video = VideoFileClip(video_path)
        overlays = []
        result = None
        try:
            video_w, video_h = video.size
            for phrase in phrases:
                phrase_start = phrase[0]["start"]
                phrase_end = phrase[-1]["end"]
                if phrase_end <= phrase_start:
                    phrase_end = phrase_start + 0.05

                text = " ".join(word["text"] for word in phrase).upper()
                safe_text = f"\n {text} \n"
                subtitle = TextClip(
                    text=safe_text,
                    font=self.font_name,
                    font_size=self.font_size,
                    color="yellow",
                    stroke_color="black",
                    stroke_width=3,
                    method="caption",
                    text_align="center",
                    size=(int(video_w * 0.8), None),
                )

                text_width, text_height = subtitle.size
                x_pos = (video_w - text_width) // 2
                y_pos = int(video_h * 0.70)
                if y_pos + text_height > int(video_h * 0.85):
                    y_pos = int(video_h * 0.85) - text_height

                subtitle = (
                    subtitle
                    .with_start(phrase_start)
                    .with_duration(phrase_end - phrase_start)
                    .with_position((x_pos, y_pos))
                )
                overlays.append(subtitle)

            result = CompositeVideoClip([video] + overlays, size=video.size)
            moviepy_threads = self.ffmpeg_threads if self.ffmpeg_threads > 0 else 4
            result.write_videofile(
                output_path,
                codec="libx264",
                audio_codec="aac",
                remove_temp=True,
                threads=moviepy_threads,
                preset="ultrafast",
                logger=None,
            )
        finally:
            if result is not None:
                result.close()
            for overlay in overlays:
                try:
                    overlay.close()
                except Exception:
                    pass
            video.close()

    def apply_captions(
        self,
        video_path: str,
        transcript_segments: List[Dict],
        start_time: float,
        end_time: float,
        output_path: str,
        jump_cut_segments: Optional[List[tuple]] = None,
    ) -> str:
        """
        Apply TikTok-style captions to a video clip using FFmpeg ASS subtitles.
        
        Args:
            video_path: Path to the video file
            transcript_segments: Transcript segments with word-level timing
            start_time: Original clip start time (in source video)
            end_time: Original clip end time (in source video)
            output_path: Path to save the captioned video
            jump_cut_segments: If provided, list of (start, end) tuples from the original
                               video that were kept. Used to remap word timestamps.
        """
        # Flatten words across segments that fall within the clip range
        words = []
        for seg in transcript_segments:
            for w in seg.get('words', []):
                w_start = w['start']
                w_end = w['end']
                if w_end > start_time and w_start < end_time:
                    if jump_cut_segments:
                        # Remap timestamps to the new jump-cut timeline
                        new_start = self._remap_time_to_jumpcut_timeline(w_start, jump_cut_segments)
                        new_end = self._remap_time_to_jumpcut_timeline(w_end, jump_cut_segments)
                        
                        # Skip words that fall in removed segments
                        if new_start < 0 or new_end < 0:
                            continue
                        
                        words.append({
                            'text': w['word'].strip(),
                            'start': new_start,
                            'end': new_end
                        })
                    else:
                        # No jump cuts - adjust timing relative to clip start
                        words.append({
                            'text': w['word'].strip(),
                            'start': max(0, w_start - start_time),
                            'end': min(end_time, w_end) - start_time
                        })

        if not words:
            self._copy_video(video_path, output_path)
            return output_path

        phrases = self._group_words_into_phrases(words)

        if self._has_ass_filter():
            try:
                self._render_with_ass(video_path, output_path, phrases)
                return output_path
            except Exception:
                self._ass_supported = False

        if not self._moviepy_fallback_warned:
            print("FFmpeg ASS subtitles unavailable, falling back to MoviePy captions...")
            self._moviepy_fallback_warned = True
        self._render_with_moviepy(video_path, output_path, phrases)

        return output_path
