"""Video clipper module using FFmpeg."""

import os
import subprocess
from pathlib import Path
from typing import Optional, List, Dict
import logging

try:
    import ffmpeg
except ImportError:
    ffmpeg = None

from .utils import ensure_dir, sanitize_filename, format_timestamp
from .captioner import Captioner

# Filler words to remove by default
DEFAULT_FILLER_WORDS = ["um", "uh", "ah", "hmm", "like"]



class Clipper:
    """Extracts and formats video clips using FFmpeg."""

    def __init__(self, output_dir: str = "./output"):
        self.output_dir = ensure_dir(output_dir)
        self.captioner = Captioner()

    def _get_crop_center(self, video_path: Path, start: float, end: float) -> int:
        """
        Determine the best X-coordinate for cropping by detecting faces.
        Returns the X-coordinate of the center of the crop.
        """
        try:
            import cv2
            import mediapipe as mp
            import numpy as np
        except ImportError:
            print("Warning: mediapipe/opencv/numpy not installed. Falling back to center crop.")
            return -1

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return -1

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Validate video properties
        if width <= 0 or fps <= 0:
            cap.release()
            return -1

        # Calculate crop width (9:16 aspect ratio based on height)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        crop_width = int(height * 9 / 16)
        
        # Sampling settings
        sample_rate = 0.5  # Sample every 0.5 seconds
        frame_interval = int(fps * sample_rate)
        if frame_interval < 1: frame_interval = 1
        
        start_frame = int(start * fps)
        end_frame = int(end * fps)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Ensure we don't go out of bounds
        end_frame = min(end_frame, total_frames)

        centers = []
        
        centers = []
        
        # Use OpenCV Haar Cascades
        # Using 'alt2' which is generally more accurate than 'default' for front faces.
        try:
            cascade_path_alt2 = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
            cascade_path_default = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            cascade_path_profile = cv2.data.haarcascades + 'haarcascade_profileface.xml'
            
            face_cascade = cv2.CascadeClassifier(cascade_path_alt2)
            profile_cascade = cv2.CascadeClassifier(cascade_path_profile)
            
            if face_cascade.empty():
                print("Warning: Could not load alt2 haarcascade, trying default")
                face_cascade = cv2.CascadeClassifier(cascade_path_default)
            
            if face_cascade.empty():
                print("Error: Could not load any face haarcascade")
                return width // 2
                
        except AttributeError:
             print("Error: cv2.data not found")
             return width // 2

        current_frame = start_frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to Gray for Haar
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 1. Try frontal face (alt2)
            # minNeighbors=5 (higher = less false positives)
            # minSize=(min_h, min_h) to ignore small noise
            min_dim = int(min(height, width) * 0.1)  # Face must be at least 10% of screen
            
            faces = face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(min_dim, min_dim)
            )

            # 2. If no frontal face, try profile (side view)
            if len(faces) == 0:
                 faces = profile_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5, 
                    minSize=(min_dim, min_dim)
                )

            if len(faces) > 0:
                # Find largest face
                max_area = 0
                best_center = width // 2
                
                for (x, y, w, h) in faces:
                    area = w * h
                    if area > max_area:
                        max_area = area
                        best_center = x + w // 2
                
                centers.append(best_center)

            # Skip frames
            current_frame += frame_interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)

        cap.release()

        if not centers:
            return width // 2

        # Return median center to avoid outliers/jitters
        return int(np.median(centers))

    def process_transcript_for_cuts(
        self,
        transcript: Dict,
        start_time: float,
        end_time: float,
        filler_words: List[str] = None,
        max_silence: float = 0.3,
        padding: float = 0.1
    ) -> List[tuple[float, float]]:
        """
        Identify time segments to keep, removing fillers and shortening silence.
        
        Args:
            transcript: Full transcript object
            start_time: Clip start time
            end_time: Clip end time
            filler_words: List of words to remove
            max_silence: Max allowed silence between words before cutting (seconds)
            padding: Padding to add around kept words (seconds)
            
        Returns:
            List of (start, end) tuples to keep.
        """
        if filler_words is None:
            filler_words = DEFAULT_FILLER_WORDS
            
        # 1. Flatten and filter words
        segments = transcript.get('segments', [])
        words = []
        for seg in segments:
            for w in seg.get('words', []):
                # Check if word is in the clip range
                if w['end'] < start_time or w['start'] > end_time:
                    continue
                    
                # Check if it's a filler
                text = w.get('word', w.get('text', '')).strip().lower()
                # Remove punctuation for check
                clean_text = ''.join(c for c in text if c.isalnum())
                
                if clean_text in filler_words:
                    continue
                    
                words.append(w)
        
        if not words:
            # Fallback: keep whole range if no words found
            return [(start_time, end_time)]

        # 2. Group words into segments
        keep_segments = []
        
        # Start with the first word
        # Handle start boundary
        current_start = max(start_time, words[0]['start'] - padding)
        current_end = words[0]['end'] + padding
        
        for w in words[1:]:
            w_start = w['start'] - padding
            w_end = w['end'] + padding
            
            # Distance between end of previous and start of current
            gap = w_start - current_end
            
            if gap <= max_silence:
                # Merge: close enough (or overlapping due to padding)
                current_end = max(current_end, w_end)
            else:
                # Gap is large, finalize current segment
                keep_segments.append((current_start, current_end))
                current_start = w_start
                current_end = w_end

        # Append last
        keep_segments.append((current_start, current_end))
        
        # 3. Clamp and Validate
        final_segments = []
        for s, e in keep_segments:
            s = max(start_time, s)
            e = min(end_time, e)
            if e > s:
                final_segments.append((s, e))
                
        return final_segments

    def _render_jump_cuts(
        self,
        video_path: Path,
        segments: List[tuple[float, float]],
        output_path: Path,
        vertical: bool = True,
        target_x: int = -1,
    ):
        """Render the video using ffmpeg-python to concat segments."""
        if not ffmpeg:
            raise ImportError("ffmpeg-python is required for jump cuts")

        # Create input stream
        input_stream = ffmpeg.input(str(video_path))
        
        # Create Split streams (Audio + Video)
        # We need N copies of video and N copies of audio?
        # Standard way is to reuse input_stream strictly for trimming?
        # ffmpeg-python allows reusing the input object.
        
        vid_streams = []
        aud_streams = []
        
        for s, e in segments:
            duration = e - s
            # Trim Video
            v = input_stream.video.trim(start=s, end=e).setpts('PTS-STARTPTS')
            vid_streams.append(v)
            
            # Trim Audio
            a = input_stream.audio.filter_('atrim', start=s, end=e).filter_('asetpts', 'PTS-STARTPTS')
            aud_streams.append(a)
            
        # Concat
        # v=1, a=1 means 1 video stream output, 1 audio stream output
        joined = ffmpeg.concat(*[s for pair in zip(vid_streams, aud_streams) for s in pair], v=1, a=1)
        out_v = joined.node[0]
        out_a = joined.node[1]
        
        # Apply Vertical Crop if needed
        if vertical:
            if target_x == -1:
                crop_x_expr = "(iw-ow)/2"
            else:
                crop_x_expr = f"{target_x} - ow/2"
                
            out_v = out_v.filter('crop', w='ih*(9/16)', h='ih', x=crop_x_expr)
            out_v = out_v.filter('scale', 1080, 1920)

        # Output
        output = ffmpeg.output(
            out_v, 
            out_a, 
            str(output_path), 
            vcodec='libx264', 
            preset='fast', 
            crf=23, 
            acodec='aac', 
            audio_bitrate='128k', 
            movflags='+faststart'
        )
        
        print(f"Rendering jump cuts to {output_path.name}...")
        output.run(overwrite_output=True, quiet=True)


    def extract_clip(
        self,
        video_path: str,
        start_seconds: float,
        end_seconds: float,
        output_name: str,
        vertical: bool = True,
        add_padding: float = 0.5,
        transcript: Optional[Dict] = None,
        add_captions: bool = True,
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

        if transcript:
            # outer bounds
            start = max(0, start_seconds - add_padding)
            end = end_seconds + add_padding
            
            # Calculate segments for jump cuts
            segments = self.process_transcript_for_cuts(transcript, start, end)
            
            if segments:
                 target_x = self._get_crop_center(video_path, start, end)
                 
                 try:
                     # For jump cuts, we'll render to a temporary file first if captioning is requested
                     # Actually, let's just render the jump cut and then caption it.
                     temp_jumpcut = self.output_dir / f"temp_jc_{safe_name}.mp4"
                     self._render_jump_cuts(video_path, segments, temp_jumpcut, vertical, target_x)
                     
                     if add_captions:
                        final_output = self.captioner.apply_captions(
                            str(temp_jumpcut),
                            transcript['segments'],
                            start,
                            end,
                            str(output_path)
                        )
                        if temp_jumpcut.exists(): os.remove(temp_jumpcut)
                        return final_output
                     else:
                        if temp_jumpcut.exists():
                            temp_jumpcut.rename(output_path)
                        return str(output_path)
                 except Exception as e:
                     print(f"Jump cut rendering failed: {e}. Falling back to standard clip.")
                     # Fall through to standard logic

        # Build FFmpeg command
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output
            '-i', str(video_path),
            '-ss', str(start),  # Move after -i for slower but safer seeking on some formats (AV1)
            '-t', str(duration),  # Duration
        ]

        if vertical:
            # Smart Crop Logic
            # 1. Determine crop X position
            target_x = self._get_crop_center(video_path, start, start + duration)
            
            # If failed (-1), default to center
            if target_x == -1:
                # We can't know width here easily without probing. 
                # But we can use FFmpeg exp logic: (iw-ow)/2
                crop_x_expr = "(iw-ow)/2"
            else:
                # Calculate safe crop X
                # We need input width (iw) to clamp, but we don't have it unless we probe.
                # However, we parsed it in _get_crop_center.
                # If we returned a valid int, likely valid.
                # But to be safe in FFmpeg expression, we can use exact value.
                # Crop width is ih*(9/16).
                # x = target_x - (ow/2)
                # We can pass raw integer but we must be careful.
                # Let's simply output the expression: `x`
                # But we need to ensure x is valid.
                
                # Let's rely on ffmpeg clamping or use min/max in python if we knew width.
                # Since we opened the video in _get_crop_center, we technically know width.
                # But we didn't save it. 
                # Let's simply output the center X and let ffmpeg do the `x - w/2` logic.
                
                # Actually, simpler: write the expression using the fixed integer target_x
                # x = target_x - (h * 9/16) / 2
                # We can write: crop=w=ih*(9/16):h=ih:x=<TARGET_X> - ow/2
                crop_x_expr = f"{target_x} - ow/2"

            # Crop to 9:16 vertical format
            vf_filters = [f'crop=w=ih*(9/16):h=ih:x={crop_x_expr}', 'scale=1080:1920']
            cmd.extend(['-vf', ','.join(vf_filters)])

        # Output settings
        cmd.extend([
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-c:a', 'aac',
            '-b:a', '128k',
            '-movflags', '+faststart',
        ])
            
        print(f"Extracting base clip: {output_name}")
        
        # If captioning is requested, extract to a temp file first
        base_output_path = output_path
        if add_captions and transcript:
            base_output_path = self.output_dir / f"temp_base_{safe_name}.mp4"
        
        # Build command with base output
        cmd.append(str(base_output_path))
        
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {result.stderr}")

        if add_captions and transcript:
            print(f"Applying captions to {output_name}...")
            final_output = self.captioner.apply_captions(
                str(base_output_path),
                transcript['segments'],
                start,
                start + duration,
                str(output_path)
            )
            if base_output_path.exists():
                os.remove(base_output_path)
            return final_output

        return str(output_path)

    def extract_clips_from_analysis(
        self,
        video_path: str,
        clips_data: dict | list,
        video_name: str = "video",
        vertical: bool = True,
        transcript: Optional[Dict] = None,
        add_captions: bool = True,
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
                    transcript=transcript,
                    add_captions=add_captions,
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
