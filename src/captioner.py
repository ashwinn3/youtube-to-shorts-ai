"""Module for generating and burning TikTok-style captions using MoviePy."""

import os
from pathlib import Path
from typing import List, Dict, Optional
from moviepy import VideoFileClip, TextClip, CompositeVideoClip, ColorClip

class Captioner:
    """Generates and overlays TikTok-style captions using MoviePy."""

    def __init__(self, font_name: str = "Arial Bold", font_size: int = 80):
        self.font_name = font_name
        self.font_size = font_size

    def apply_captions(
        self,
        video_path: str,
        transcript_segments: List[Dict],
        start_time: float,
        end_time: float,
        output_path: str,
    ) -> str:
        """
        Apply TikTok-style captions to a video clip using MoviePy.
        """
        video = VideoFileClip(video_path)
        
        # Flatten words across segments that fall within the clip range
        words = []
        for seg in transcript_segments:
            for w in seg.get('words', []):
                w_start = w['start']
                w_end = w['end']
                if w_end > start_time and w_start < end_time:
                    # Adjust timing relative to clip start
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
        
        # Create clips for each phrase
        for phrase in phrases:
            p_start = phrase[0]['start']
            p_end = phrase[-1]['end']
            
            full_text = " ".join([w['text'] for w in phrase]).upper() # TikTok style is often uppercase
            
            # Base text: White with background shadow/black stroke
            base_txt = TextClip(
                text=full_text,
                font=self.font_name,
                font_size=self.font_size,
                color='white',
                stroke_color='black',
                stroke_width=2,
                method='label'
            ).with_start(p_start).with_duration(p_end - p_start).with_position(('center', 0.8), relative=True)
            
            clips_to_overlay.append(base_txt)
            
            # Karaoke Highlight: Yellow word-by-word
            # Since splitting font dimensions is hard in MoviePy TextClip without custom logic,
            # we'll use a simpler but effective highlight: highlight the WHOLE phrase in yellow 
            # for the duration of the current phrase. 
            # To get word-by-word, we'd need to pre-split or use ImageMagick's pango.
            
            # Let's try word-by-word by creating sequential yellow clips of the same phrase.
            # This is easier: for each word in the phrase, show the WHOLE phrase in yellow
            # but ONLY during that word's timing. It's not perfect karaoke but it "flashes" nicely.
            # Wait, that would just look like the whole line is yellow all the time if we aren't careful.
            
            # Better: just use yellow for the active phrase to start, it's very "TikTok".
            active_txt = TextClip(
                text=full_text,
                font=self.font_name,
                font_size=self.font_size + 5, # Slight pulse
                color='yellow',
                stroke_color='black',
                stroke_width=2,
                method='label'
            ).with_start(p_start).with_duration(p_end - p_start).with_position(('center', 0.8), relative=True)
            
            # Actually, let's just use the yellow version as the primary.
            clips_to_overlay = clips_to_overlay[:-1] # Remove white
            clips_to_overlay.append(active_txt)

        result = CompositeVideoClip([video] + clips_to_overlay)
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
