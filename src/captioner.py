"""Module for generating and burning TikTok-style captions using MoviePy."""

import os
from pathlib import Path
from typing import List, Dict, Optional
from moviepy import VideoFileClip, TextClip, CompositeVideoClip, ColorClip

class Captioner:
    """Generates and overlays TikTok-style captions using MoviePy."""

    def __init__(self, font_name: str = "Arial Bold", font_size: int = 45):
        self.font_name = font_name
        self.font_size = font_size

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
        Apply TikTok-style captions to a video clip using MoviePy.
        
        Args:
            video_path: Path to the video file
            transcript_segments: Transcript segments with word-level timing
            start_time: Original clip start time (in source video)
            end_time: Original clip end time (in source video)
            output_path: Path to save the captioned video
            jump_cut_segments: If provided, list of (start, end) tuples from the original
                               video that were kept. Used to remap word timestamps.
        """
        video = VideoFileClip(video_path)
        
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
            video.write_videofile(output_path, codec="libx264", audio_codec="aac")
            return output_path

        # Group words into short phrases (1-3 words)
        phrases = []
        current_phrase = []
        for i, w in enumerate(words):
            current_phrase.append(w)
            
            is_last = (i == len(words) - 1)
            big_gap = False
            if not is_last:
                gap = words[i+1]['start'] - w['end']
                if gap > 0.4: # Slightly tighter gap for TikTok feel
                    big_gap = True
            
            if len(current_phrase) >= 3 or big_gap or is_last:
                phrases.append(current_phrase)
                current_phrase = []

        clips_to_overlay = []
        
        # Get video dimensions for positioning
        video_w, video_h = video.size
        
        # Create clips for each phrase
        for phrase in phrases:
            p_start = phrase[0]['start']
            p_end = phrase[-1]['end']
            
            full_text = " ".join([w['text'] for w in phrase]).upper() # TikTok style is often uppercase
            
            # Use yellow text with black stroke for TikTok style
            # Use method='caption' with a fixed width (80% of video width) 
            # to allow for automatic wrapping if needed.
            # Add extra newlines AND spaces for maximum safety padding against clipping
            safe_text = f"\n {full_text} \n"
            
            active_txt = TextClip(
                text=safe_text,
                font=self.font_name,
                font_size=self.font_size,
                color='yellow',
                stroke_color='black',
                stroke_width=3,
                method='caption',
                text_align='center',
                size=(int(video_w * 0.8), None) # Height None allows auto-expansion
            )
            
            # Use absolute positioning: 70% from top (Safe Lower Third)
            txt_w, txt_h = active_txt.size
            x_pos = (video_w - txt_w) // 2
            y_pos = int(video_h * 0.70)
            
            # Additional safety: ensure it doesn't go off bottom edge (max 85%)
            if y_pos + txt_h > int(video_h * 0.85):
                y_pos = int(video_h * 0.85) - txt_h
            
            active_txt = active_txt.with_start(p_start).with_duration(p_end - p_start).with_position((x_pos, y_pos))
            
            clips_to_overlay.append(active_txt)

        # Set size of composite to match base video explicitly
        result = CompositeVideoClip([video] + clips_to_overlay, size=video.size)
        result.write_videofile(
            output_path, 
            codec="libx264", 
            audio_codec="aac",
            temp_audiofile='temp-audio.m4a', 
            remove_temp=True,
            threads=4,
            preset="ultrafast" # Speed up verification
        )
        
        return output_path
