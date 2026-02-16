"""Video clipper module using FFmpeg."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, List, Dict

# Third-party imports
try:
    import ffmpeg
except ImportError:
    ffmpeg = None

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError:
    python = None
    vision = None

from .utils import ensure_dir, sanitize_filename
from .captioner import Captioner


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
        if value <= 0:
            return default
        return value
    except ValueError:
        return default


# Filler words to remove by default
DEFAULT_FILLER_WORDS = ["um", "uh", "ah", "hmm", "like"]
FACE_SAMPLE_FPS = _env_float("BOK_FACE_SAMPLE_FPS", 4.0)
TRACK_MATCH_DISTANCE_RATIO = 0.12
TRACK_STALE_FRAME_TOLERANCE = 6
MOUTH_REGION_START_RATIO = 0.55


class Clipper:
    """Extracts and formats video clips using FFmpeg with smart cropping."""

    def __init__(
        self,
        output_dir: str = "./output",
        ffmpeg_threads: Optional[int] = None,
        video_preset: Optional[str] = None,
        smart_crop_mode: Optional[str] = None,
    ):
        if ffmpeg_threads is None:
            raw_threads = os.getenv("BOK_FFMPEG_THREADS", "0")
            try:
                ffmpeg_threads = int(raw_threads)
            except ValueError:
                ffmpeg_threads = 0

        self.ffmpeg_threads = max(0, ffmpeg_threads)
        self.video_preset = (video_preset or os.getenv("BOK_VIDEO_PRESET", "veryfast")).strip() or "veryfast"

        crop_mode = (smart_crop_mode or os.getenv("BOK_SMART_CROP_MODE", "hybrid")).strip().lower()
        if crop_mode not in {"segment", "clip", "hybrid"}:
            crop_mode = "hybrid"
        self.smart_crop_mode = crop_mode

        self.output_dir = ensure_dir(output_dir)
        self.captioner = Captioner(
            ffmpeg_threads=self.ffmpeg_threads,
            video_preset=self.video_preset,
        )
        self._face_detector = None
        self._task_detector_disabled = False
        self._haar_face_detector = None
        self._face_model_missing_warned = False
        self._face_detector_init_warned = False

    def _resolve_face_model_path(self) -> Optional[Path]:
        """Find the face detector model regardless of current working directory."""
        candidates = [
            Path("face_detection_short_range.tflite"),
            Path(__file__).resolve().parent.parent / "face_detection_short_range.tflite",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def _get_face_detector(self):
        """Lazy-load and cache MediaPipe detector."""
        if self._task_detector_disabled:
            return None
        if python is None or vision is None:
            return None
        if self._face_detector is not None:
            return self._face_detector

        model_path = self._resolve_face_model_path()
        if model_path is None:
            if not self._face_model_missing_warned:
                print("Warning: MediaPipe face model not found. Falling back to OpenCV detector.")
                self._face_model_missing_warned = True
            self._task_detector_disabled = True
            return None

        try:
            base_options = python.BaseOptions(
                model_asset_path=str(model_path),
                delegate=python.BaseOptions.Delegate.CPU,
            )
        except Exception:
            base_options = python.BaseOptions(model_asset_path=str(model_path))

        options = vision.FaceDetectorOptions(base_options=base_options)
        try:
            self._face_detector = vision.FaceDetector.create_from_options(options)
        except Exception as e:
            if not self._face_detector_init_warned:
                print(f"Warning: failed to initialize MediaPipe face detector ({e}). Falling back to OpenCV detector.")
                self._face_detector_init_warned = True
            self._task_detector_disabled = True
            return None
        return self._face_detector

    def _get_haar_face_detector(self):
        """Fallback detector using OpenCV Haar cascade."""
        if cv2 is None:
            return None
        if self._haar_face_detector is not None:
            return self._haar_face_detector

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            return None

        self._haar_face_detector = cascade
        return self._haar_face_detector

    def _calculate_mouth_motion(self, previous_roi, current_roi) -> float:
        """Estimate speaking activity by measuring pixel change in mouth region."""
        if previous_roi is None or current_roi is None:
            return 0.0
        if previous_roi.size == 0 or current_roi.size == 0:
            return 0.0

        if previous_roi.shape != current_roi.shape:
            current_roi = cv2.resize(current_roi, (previous_roi.shape[1], previous_roi.shape[0]))

        diff = cv2.absdiff(previous_roi, current_roi)
        return float(np.mean(diff))

    def _get_crop_center(
        self,
        video_path: Path,
        start: float,
        end: float,
        hint_center: int = -1,
    ) -> tuple:
        """
        Determine crop X-center by selecting a single face track per segment.
        The selected track is scored by speaking activity (mouth motion), visibility,
        and continuity with the previous segment center.

        Returns a tuple of (center_x, input_width, input_height).
        Returns (-1, -1, -1) if detection fails or dependencies missing.
        """
        if cv2 is None or np is None:
            print("Warning: opencv/numpy not installed. Falling back to center crop.")
            return (-1, -1, -1)

        detector = self._get_face_detector() if mp is not None else None
        haar_detector = None
        if detector is None:
            haar_detector = self._get_haar_face_detector()
            if haar_detector is None:
                return (-1, -1, -1)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return (-1, -1, -1)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if width <= 0 or fps <= 0:
            cap.release()
            return (-1, -1, -1)

        frame_interval = max(1, int(round(fps / FACE_SAMPLE_FPS)))
        start_frame = int(start * fps)
        end_frame = min(int(end * fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if end_frame <= start_frame:
            cap.release()
            return (-1, width, height)

        tracks: Dict[int, Dict] = {}
        next_track_id = 0
        frame_index = 0
        match_distance = max(80, int(width * TRACK_MATCH_DISTANCE_RATIO))

        def _build_candidate(x0, y0, x1, y1, confidence, gray_frame):
            if x1 <= x0 or y1 <= y0:
                return None

            mouth_start = y0 + int((y1 - y0) * MOUTH_REGION_START_RATIO)
            mouth_start = min(mouth_start, y1 - 1)
            mouth_roi = gray_frame[mouth_start:y1, x0:x1]
            return {
                "center_x": int((x0 + x1) / 2),
                "area": int((x1 - x0) * (y1 - y0)),
                "mouth_roi": mouth_roi.copy(),
                "confidence": confidence,
            }

        def _extract_candidates_task(detection_result, gray_frame):
            candidates = []
            detections = []
            if detection_result is not None and detection_result.detections:
                detections = detection_result.detections
            for detection in detections:
                bbox = detection.bounding_box
                x0 = max(0, int(bbox.origin_x))
                y0 = max(0, int(bbox.origin_y))
                x1 = min(width, x0 + int(bbox.width))
                y1 = min(height, y0 + int(bbox.height))
                confidence = 0.0
                if detection.categories:
                    confidence = float(detection.categories[0].score)

                candidate = _build_candidate(x0, y0, x1, y1, confidence, gray_frame)
                if candidate is not None:
                    candidates.append(candidate)
            candidates.sort(key=lambda item: item["area"], reverse=True)
            return candidates

        def _extract_candidates_haar(faces, gray_frame):
            candidates = []
            for x0, y0, face_width, face_height in faces:
                x1 = min(width, x0 + face_width)
                y1 = min(height, y0 + face_height)
                candidate = _build_candidate(x0, y0, x1, y1, 0.0, gray_frame)
                if candidate is not None:
                    candidates.append(candidate)
            candidates.sort(key=lambda item: item["area"], reverse=True)
            return candidates

        def _create_track(current_frame_index):
            nonlocal next_track_id
            track_id = next_track_id
            next_track_id += 1
            tracks[track_id] = {
                "centers": [],
                "areas": [],
                "motions": [],
                "confidences": [],
                "last_center": -1,
                "last_mouth_roi": None,
                "last_seen_frame": current_frame_index,
                "hits": 0,
            }
            return track_id

        def _assign_track(candidate, current_frame_index, used_track_ids):
            best_track_id = None
            best_distance = float("inf")
            for track_id, track in tracks.items():
                if track_id in used_track_ids:
                    continue
                if current_frame_index - track["last_seen_frame"] > TRACK_STALE_FRAME_TOLERANCE:
                    continue

                distance = abs(candidate["center_x"] - track["last_center"])
                if distance <= match_distance and distance < best_distance:
                    best_distance = distance
                    best_track_id = track_id

            if best_track_id is None:
                return _create_track(current_frame_index)
            return best_track_id

        def _score_track(track):
            center = int(np.median(track["centers"]))
            mean_motion = float(np.mean(track["motions"])) if track["motions"] else 0.0
            mean_area = float(np.mean(track["areas"])) if track["areas"] else 0.0
            mean_confidence = float(np.mean(track["confidences"])) if track["confidences"] else 0.0
            return {
                "center": center,
                "motion": mean_motion,
                "area": mean_area,
                "confidence": mean_confidence,
                "hits": track["hits"],
            }

        current_frame = start_frame
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            exhausted = False

            while current_frame < end_frame and not exhausted:
                ret, frame = cap.read()
                if not ret:
                    break

                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if detector is not None:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    detection_result = detector.detect(mp_image)
                    candidates = _extract_candidates_task(detection_result, gray_frame)
                else:
                    faces = haar_detector.detectMultiScale(
                        gray_frame,
                        scaleFactor=1.1,
                        minNeighbors=4,
                        minSize=(40, 40),
                    )
                    candidates = _extract_candidates_haar(faces, gray_frame)

                used_track_ids = set()
                for candidate in candidates:
                    track_id = _assign_track(candidate, frame_index, used_track_ids)
                    used_track_ids.add(track_id)

                    track = tracks[track_id]
                    previous_roi = None
                    if track["last_seen_frame"] == frame_index - 1:
                        previous_roi = track["last_mouth_roi"]

                    motion = self._calculate_mouth_motion(previous_roi, candidate["mouth_roi"])
                    if previous_roi is not None:
                        track["motions"].append(motion)

                    track["centers"].append(candidate["center_x"])
                    track["areas"].append(candidate["area"])
                    track["confidences"].append(candidate["confidence"])
                    track["last_center"] = candidate["center_x"]
                    track["last_mouth_roi"] = candidate["mouth_roi"]
                    track["last_seen_frame"] = frame_index
                    track["hits"] += 1

                frame_index += 1

                frames_to_skip = frame_interval - 1
                while frames_to_skip > 0 and current_frame + 1 < end_frame:
                    if not cap.grab():
                        exhausted = True
                        break
                    current_frame += 1
                    frames_to_skip -= 1

                current_frame += 1

        except Exception as e:
            print(f"MediaPipe error: {e}")
        finally:
            cap.release()

        if not tracks:
            return (-1, width, height)

        track_summaries = [_score_track(track) for track in tracks.values() if track["hits"] > 0]
        if not track_summaries:
            return (-1, width, height)

        max_motion = max(summary["motion"] for summary in track_summaries)
        max_area = max(summary["area"] for summary in track_summaries)
        max_confidence = max(summary["confidence"] for summary in track_summaries)
        max_hits = max(summary["hits"] for summary in track_summaries)

        best_summary = None
        best_score = float("-inf")
        for summary in track_summaries:
            motion_score = summary["motion"] / max_motion if max_motion > 0 else 0.0
            visibility_score = summary["hits"] / max_hits if max_hits > 0 else 0.0
            size_score = summary["area"] / max_area if max_area > 0 else 0.0
            confidence_score = summary["confidence"] / max_confidence if max_confidence > 0 else 0.0

            score = (
                (0.55 * motion_score)
                + (0.2 * visibility_score)
                + (0.15 * size_score)
                + (0.1 * confidence_score)
            )

            if hint_center >= 0:
                continuity = max(0.0, 1.0 - abs(summary["center"] - hint_center) / (width * 0.5))
                score += 0.15 * continuity

            if score > best_score:
                best_score = score
                best_summary = summary

        if best_summary is None:
            return (-1, width, height)

        return (best_summary["center"], width, height)

    def process_transcript_for_cuts(
        self,
        transcript: Dict,
        start_time: float,
        end_time: float,
        filler_words: List[str] = None,
        max_silence: float = 0.5,
        padding: float = 0.2
    ) -> List[tuple[float, float]]:
        """Identify time segments to keep."""
        if filler_words is None:
            filler_words = DEFAULT_FILLER_WORDS
            
        segments = transcript.get('segments', [])
        words = []
        for seg in segments:
            for w in seg.get('words', []):
                if w['end'] < start_time or w['start'] > end_time:
                    continue
                text = w.get('word', w.get('text', '')).strip().lower()
                clean_text = ''.join(c for c in text if c.isalnum())
                if clean_text in filler_words:
                    continue
                words.append(w)
        
        if not words:
            return [(start_time, end_time)]

        keep_segments = []
        current_start = max(start_time, words[0]['start'] - padding)
        current_end = words[0]['end'] + padding
        
        for w in words[1:]:
            w_start = w['start'] - padding
            w_end = w['end'] + padding
            gap = w_start - current_end
            
            if gap <= max_silence:
                current_end = max(current_end, w_end)
            else:
                keep_segments.append((current_start, current_end))
                current_start = w_start
                current_end = w_end

        keep_segments.append((current_start, current_end))
        
        final_segments = []
        for s, e in keep_segments:
            s_clamp = max(start_time, s)
            e_clamp = min(end_time, e)
            if e_clamp > s_clamp:
                final_segments.append((s_clamp, e_clamp))
                
        return final_segments

    def _render_jump_cuts(
        self,
        video_path: Path,
        segments: List[tuple[float, float]],
        output_path: Path,
        vertical: bool,
        segment_centers: List[int],
        input_width: int,
        input_height: int,
    ):
        """Render the video using ffmpeg-python."""
        if not ffmpeg:
            raise ImportError("ffmpeg-python is required")

        input_stream = ffmpeg.input(str(video_path))
        vid_streams = []
        aud_streams = []
        
        if vertical:
            crop_width = int(input_height * 9 / 16)
        
        for (s, e), target_x in zip(segments, segment_centers):
            v = input_stream.video.trim(start=s, end=e).setpts('PTS-STARTPTS')
            
            if vertical:
                if target_x == -1:
                    # Default center crop
                    crop_x = (input_width - crop_width) // 2
                else:
                    # Smart crop
                    raw_x = target_x - crop_width // 2
                    crop_x = max(0, min(raw_x, input_width - crop_width))
                    
                v = v.filter('crop', w=crop_width, h=input_height, x=crop_x)
                v = v.filter('scale', 1080, 1920)
                
            vid_streams.append(v)
            a = input_stream.audio.filter_('atrim', start=s, end=e).filter_('asetpts', 'PTS-STARTPTS')
            aud_streams.append(a)
            
        joined = ffmpeg.concat(*[s for pair in zip(vid_streams, aud_streams) for s in pair], v=1, a=1)
        
        output_kwargs = {
            "vcodec": "libx264",
            "preset": self.video_preset,
            "crf": 23,
            "acodec": "aac",
            "audio_bitrate": "128k",
            "movflags": "+faststart",
        }
        if self.ffmpeg_threads > 0:
            output_kwargs["threads"] = self.ffmpeg_threads

        output = ffmpeg.output(
            joined.node[0],
            joined.node[1],
            str(output_path),
            **output_kwargs,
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
        """Extract a clip from a video w/ smart crop & jump cuts."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        start = max(0, start_seconds - add_padding)
        duration = (end_seconds - start_seconds) + (add_padding * 2)
        end = end_seconds + add_padding
        
        safe_name = sanitize_filename(output_name)
        output_path = self.output_dir / f"{safe_name}.mp4"

        # OPTION A: Jump Cuts (Transcript based)
        if transcript:
            segments = self.process_transcript_for_cuts(transcript, start, end)
            if segments:
                segment_centers = [-1] * len(segments)
                input_width = -1
                input_height = -1

                if vertical:
                    use_clip_level_crop = self.smart_crop_mode == "clip" or (
                        self.smart_crop_mode == "hybrid" and len(segments) > 3
                    )

                    if use_clip_level_crop:
                        center, input_width, input_height = self._get_crop_center(
                            video_path,
                            start,
                            end,
                        )
                        segment_centers = [center] * len(segments)
                    else:
                        # Segment-level crop tracking keeps better framing but is slower.
                        last_valid_center = -1
                        for idx, (segment_start, segment_end) in enumerate(segments):
                            center, w, h = self._get_crop_center(
                                video_path,
                                segment_start,
                                segment_end,
                                hint_center=last_valid_center,
                            )
                            if input_width == -1:
                                input_width, input_height = w, h

                            if center != -1:
                                last_valid_center = center
                                segment_centers[idx] = center
                            elif last_valid_center != -1:
                                segment_centers[idx] = last_valid_center

                try:
                    temp_jumpcut = self.output_dir / f"temp_jc_{safe_name}.mp4"
                    self._render_jump_cuts(
                        video_path, segments, temp_jumpcut, 
                        vertical, segment_centers, input_width, input_height
                    )
                    
                    if add_captions:
                        final_output = self.captioner.apply_captions(
                            str(temp_jumpcut), transcript['segments'], 
                            start, end, str(output_path), 
                            jump_cut_segments=segments
                        )
                        if temp_jumpcut.exists(): os.remove(temp_jumpcut)
                        return final_output
                    else:
                        if temp_jumpcut.exists(): temp_jumpcut.rename(output_path)
                        return str(output_path)
                except Exception as e:
                    print(f"Jump cut failed: {e}. Falling back to standard clip.")

        # OPTION B: Standard Clip (No jump cuts or fallback)
        cmd = [
            'ffmpeg', '-y', '-i', str(video_path),
            '-ss', str(start), '-t', str(duration),
        ]

        if vertical:
            target_x, input_width, input_height = self._get_crop_center(video_path, start, start + duration)
            if input_height > 0:
                crop_width = int(input_height * 9 / 16)
                
                if target_x == -1:
                    crop_x_expr = "(iw-ow)/2"
                    vf_filters = [f'crop=w=ih*(9/16):h=ih:x={crop_x_expr}', 'scale=1080:1920']
                else:
                    raw_x = target_x - crop_width // 2
                    crop_x = max(0, min(raw_x, input_width - crop_width))
                    vf_filters = [f'crop=w={crop_width}:h={input_height}:x={crop_x}', 'scale=1080:1920']
                    
                cmd.extend(['-vf', ','.join(vf_filters)])

        cmd.extend([
            '-c:v', 'libx264', '-preset', self.video_preset, '-crf', '23',
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart'
        ])
        if self.ffmpeg_threads > 0:
            cmd.extend(['-threads', str(self.ffmpeg_threads)])
        
        base_output_path = output_path
        if add_captions and transcript:
            base_output_path = self.output_dir / f"temp_base_{safe_name}.mp4"
            
        cmd.append(str(base_output_path))
        
        print(f"Extracting base clip: {output_name}")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        if add_captions and transcript:
            print(f"Applying captions to {output_name}...")
            final_output = self.captioner.apply_captions(
                str(base_output_path), transcript['segments'],
                start, start + duration, str(output_path)
            )
            if base_output_path.exists(): os.remove(base_output_path)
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
        max_workers: Optional[int] = None,
    ) -> list[dict]:
        """Extract all clips from alpha finder analysis."""
        clips = clips_data if isinstance(clips_data, list) else clips_data.get('clips', [])
        video_output_dir = self.output_dir / sanitize_filename(video_name)
        ensure_dir(video_output_dir)
        self.output_dir = video_output_dir

        if not clips:
            return []

        if max_workers is None:
            raw_workers = os.getenv("BOK_CLIP_WORKERS")
            if raw_workers:
                try:
                    max_workers = int(raw_workers)
                except ValueError:
                    max_workers = None

        if max_workers is None:
            cpu_count = os.cpu_count() or 4
            auto_workers = max(1, min(3, cpu_count // 2))
            worker_count = min(len(clips), auto_workers)
        else:
            worker_count = max(1, min(len(clips), max_workers))

        worker_ffmpeg_threads = self.ffmpeg_threads
        if worker_count > 1 and worker_ffmpeg_threads == 0:
            cpu_count = os.cpu_count() or worker_count
            worker_ffmpeg_threads = max(1, cpu_count // worker_count)

        def _extract_one(index: int, clip_data: dict) -> dict:
            worker = Clipper(
                output_dir=str(video_output_dir),
                ffmpeg_threads=worker_ffmpeg_threads,
                video_preset=self.video_preset,
                smart_crop_mode=self.smart_crop_mode,
            )
            output_name = f"clip_{index:03d}_{clip_data.get('tags', ['clip'])[0]}"
            output_path = worker.extract_clip(
                video_path=video_path,
                start_seconds=clip_data['start_seconds'],
                end_seconds=clip_data['end_seconds'],
                output_name=output_name,
                vertical=vertical,
                transcript=transcript,
                add_captions=add_captions,
            )
            return {**clip_data, 'output_path': output_path, 'clip_number': index}

        results = []
        if worker_count == 1:
            for i, clip in enumerate(clips, 1):
                try:
                    result = _extract_one(i, clip)
                    results.append(result)
                    print(f"  ✓ Clip {i}: {result['output_path']}")
                except Exception as e:
                    print(f"  ✗ Clip {i} failed: {e}")
                    results.append({**clip, 'error': str(e), 'clip_number': i})
            return results

        print(f"  Running clip extraction with {worker_count} workers...")
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(_extract_one, i, clip): (i, clip)
                for i, clip in enumerate(clips, 1)
            }

            for future in as_completed(future_map):
                i, clip = future_map[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(f"  ✓ Clip {i}: {result['output_path']}")
                except Exception as e:
                    print(f"  ✗ Clip {i} failed: {e}")
                    results.append({**clip, 'error': str(e), 'clip_number': i})

        results.sort(key=lambda item: item['clip_number'])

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
        video = sys.argv[1]
        start = float(sys.argv[2])
        end = float(sys.argv[3])
        clipper = Clipper()
        result = clipper.extract_clip(video, start, end, "test_clip")
        print(f"Created: {result}")
