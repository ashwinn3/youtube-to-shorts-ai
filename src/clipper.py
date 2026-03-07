"""Video clipper module using FFmpeg."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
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
FACE_DETECTION_MIN_CONFIDENCE = _env_float("BOK_FACE_DETECTION_MIN_CONFIDENCE", 0.5)
TRACK_MATCH_DISTANCE_RATIO = 0.12
TRACK_STALE_FRAME_TOLERANCE = 6
TRACK_SIZE_TOLERANCE_RATIO = 0.65
TRACK_MIN_VISIBILITY_RATIO = 0.25
TRACK_DOMINANCE_SCORE_GAP = 0.18
MOUTH_REGION_START_RATIO = 0.55
FACE_CROP_PADDING_RATIO = _env_float("BOK_FACE_CROP_PADDING_RATIO", 0.35)
FACE_KEYPOINT_INDEX = {
    "right_eye": 0,
    "left_eye": 1,
    "nose_tip": 2,
    "mouth_center": 3,
}


@dataclass
class FaceCandidate:
    """Face detection sample mapped into pixel coordinates."""

    left: int
    top: int
    right: int
    bottom: int
    anchor_x: int
    anchor_y: int
    width: int
    height: int
    area: int
    confidence: float
    mouth_roi: Optional[object]


@dataclass
class FaceTrackSummary:
    """Aggregate score inputs for a face track over one clip segment."""

    center_x: int
    face_left: int
    face_right: int
    motion: float
    area: float
    confidence: float
    hits: int
    visibility: float
    stability: float
    score: float = 0.0


@dataclass
class CropDecision:
    """Chosen horizontal crop target for a time range."""

    center_x: int
    input_width: int
    input_height: int
    confidence: float = 0.0
    dominant: bool = False
    viable_track_count: int = 0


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

        options = vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=FACE_DETECTION_MIN_CONFIDENCE,
        )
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
        """Fallback detector using OpenCV frontal and profile Haar cascades."""
        if cv2 is None:
            return None
        if self._haar_face_detector is not None:
            return self._haar_face_detector

        cascades = {}
        cascade_names = {
            "frontal": "haarcascade_frontalface_default.xml",
            "profile": "haarcascade_profileface.xml",
        }
        for cascade_key, filename in cascade_names.items():
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + filename)
            if not cascade.empty():
                cascades[cascade_key] = cascade

        if not cascades:
            return None

        self._haar_face_detector = cascades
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

    @staticmethod
    def _extract_speech_words(transcript, start: float, end: float):
        """Extract word timestamps from a transcript that overlap [start, end]."""
        if not transcript:
            return None
        words = []
        for seg in transcript.get('segments', []):
            for w in seg.get('words', []):
                if w['end'] >= start and w['start'] <= end:
                    words.append(w)
        return words if words else None

    @staticmethod
    def _is_speech_time(frame_time: float, speech_words) -> bool:
        """Return True when a sampled frame overlaps active transcript speech."""
        if not speech_words:
            return True
        return any(word["start"] <= frame_time <= word["end"] for word in speech_words)

    @staticmethod
    def _build_mouth_roi(gray_frame, x0: int, y0: int, x1: int, y1: int, mouth_point=None):
        """Extract a compact mouth ROI for speech-motion scoring."""
        if mouth_point is not None:
            mouth_x, mouth_y = mouth_point
            face_width = max(1, x1 - x0)
            face_height = max(1, y1 - y0)
            roi_half_width = max(8, int(face_width * 0.22))
            roi_top = max(y0, mouth_y - int(face_height * 0.12))
            roi_bottom = min(y1, mouth_y + int(face_height * 0.22))
            roi_left = max(x0, mouth_x - roi_half_width)
            roi_right = min(x1, mouth_x + roi_half_width)
        else:
            roi_top = y0 + int((y1 - y0) * MOUTH_REGION_START_RATIO)
            roi_bottom = y1
            roi_left = x0
            roi_right = x1

        if roi_bottom <= roi_top or roi_right <= roi_left:
            return None

        mouth_roi = gray_frame[roi_top:roi_bottom, roi_left:roi_right]
        if mouth_roi.size == 0:
            return None
        return mouth_roi.copy()

    def _build_face_candidate(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        confidence: float,
        gray_frame,
        keypoints=None,
    ) -> Optional[FaceCandidate]:
        """Normalize one detector output into a face candidate."""
        if x1 <= x0 or y1 <= y0:
            return None

        frame_height, frame_width = gray_frame.shape[:2]
        pixel_keypoints = {}
        for index, keypoint in enumerate(keypoints or []):
            if keypoint.x is None or keypoint.y is None:
                continue
            px = int(round(keypoint.x * frame_width))
            py = int(round(keypoint.y * frame_height))
            pixel_keypoints[index] = (
                max(0, min(frame_width - 1, px)),
                max(0, min(frame_height - 1, py)),
            )

        anchor_candidates = [
            pixel_keypoints[index][0]
            for index in (
                FACE_KEYPOINT_INDEX["right_eye"],
                FACE_KEYPOINT_INDEX["left_eye"],
                FACE_KEYPOINT_INDEX["nose_tip"],
                FACE_KEYPOINT_INDEX["mouth_center"],
            )
            if index in pixel_keypoints
        ]
        anchor_y_candidates = [
            pixel_keypoints[index][1]
            for index in (
                FACE_KEYPOINT_INDEX["right_eye"],
                FACE_KEYPOINT_INDEX["left_eye"],
                FACE_KEYPOINT_INDEX["nose_tip"],
                FACE_KEYPOINT_INDEX["mouth_center"],
            )
            if index in pixel_keypoints
        ]

        anchor_x = int(round(float(np.median(anchor_candidates)))) if anchor_candidates else int((x0 + x1) / 2)
        anchor_y = int(round(float(np.median(anchor_y_candidates)))) if anchor_y_candidates else int((y0 + y1) / 2)
        mouth_point = pixel_keypoints.get(FACE_KEYPOINT_INDEX["mouth_center"])
        mouth_roi = self._build_mouth_roi(gray_frame, x0, y0, x1, y1, mouth_point=mouth_point)

        face_width = x1 - x0
        face_height = y1 - y0
        return FaceCandidate(
            left=x0,
            top=y0,
            right=x1,
            bottom=y1,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            width=face_width,
            height=face_height,
            area=face_width * face_height,
            confidence=confidence,
            mouth_roi=mouth_roi,
        )

    @staticmethod
    def _summarize_track(track: Dict, sample_count: int, crop_width: int) -> FaceTrackSummary:
        """Collapse per-frame samples into a stable face track summary."""
        centers = track["anchors"]
        lefts = track["lefts"]
        rights = track["rights"]

        center_x = int(round(float(np.median(centers))))
        if len(lefts) > 1:
            face_left = int(round(float(np.percentile(lefts, 35))))
            face_right = int(round(float(np.percentile(rights, 65))))
        else:
            face_left = lefts[0]
            face_right = rights[0]

        stability = 1.0
        if len(centers) > 1:
            spread = float(np.std(centers))
            stability = max(0.0, 1.0 - (spread / max(crop_width * 0.25, 1.0)))

        return FaceTrackSummary(
            center_x=center_x,
            face_left=face_left,
            face_right=face_right,
            motion=float(np.mean(track["motions"])) if track["motions"] else 0.0,
            area=float(np.mean(track["areas"])) if track["areas"] else 0.0,
            confidence=float(np.mean(track["confidences"])) if track["confidences"] else 0.0,
            hits=track["hits"],
            visibility=track["hits"] / max(1, sample_count),
            stability=stability,
        )

    @staticmethod
    def _compute_face_crop_center(
        face_left: int,
        face_right: int,
        frame_width: int,
        frame_height: int,
        anchor_x: Optional[int] = None,
    ) -> int:
        """Translate one face box into a portrait crop center with safety padding."""
        if frame_width <= 0 or frame_height <= 0:
            return -1

        crop_width = int(frame_height * 9 / 16)
        if crop_width <= 0 or frame_width <= crop_width:
            return frame_width // 2

        face_left = max(0, min(face_left, frame_width - 1))
        face_right = max(face_left + 1, min(face_right, frame_width))
        face_width = max(1, face_right - face_left)
        margin = max(24, int(face_width * FACE_CROP_PADDING_RATIO))
        target_anchor = anchor_x if anchor_x is not None and anchor_x >= 0 else int(round((face_left + face_right) / 2))

        crop_x = int(round(target_anchor - (crop_width / 2)))
        crop_x = max(0, min(crop_x, frame_width - crop_width))

        safe_left = max(0, face_left - margin)
        safe_right = min(frame_width, face_right + margin)
        if safe_left < crop_x:
            crop_x = safe_left
        if safe_right > crop_x + crop_width:
            crop_x = safe_right - crop_width

        crop_x = max(0, min(crop_x, frame_width - crop_width))
        return crop_x + (crop_width // 2)

    @staticmethod
    def _fill_missing_centers(segment_centers: List[int]) -> List[int]:
        """Fill undetected segment centers from nearby successful detections."""
        if not segment_centers:
            return segment_centers

        filled = list(segment_centers)
        last_valid = -1
        for index, center in enumerate(filled):
            if center != -1:
                last_valid = center
            elif last_valid != -1:
                filled[index] = last_valid

        next_valid = -1
        for index in range(len(filled) - 1, -1, -1):
            if filled[index] != -1:
                next_valid = filled[index]
            elif next_valid != -1:
                filled[index] = next_valid

        return filled

    @staticmethod
    def _candidate_iou(candidate_a: FaceCandidate, candidate_b: FaceCandidate) -> float:
        """Calculate box overlap to drop duplicate face detections."""
        x0 = max(candidate_a.left, candidate_b.left)
        y0 = max(candidate_a.top, candidate_b.top)
        x1 = min(candidate_a.right, candidate_b.right)
        y1 = min(candidate_a.bottom, candidate_b.bottom)
        if x1 <= x0 or y1 <= y0:
            return 0.0

        intersection = float((x1 - x0) * (y1 - y0))
        area_a = float(candidate_a.area)
        area_b = float(candidate_b.area)
        denominator = area_a + area_b - intersection
        if denominator <= 0:
            return 0.0
        return intersection / denominator

    @classmethod
    def _deduplicate_candidates(cls, candidates: List[FaceCandidate]) -> List[FaceCandidate]:
        """Keep the best non-overlapping face candidates for one frame."""
        deduped = []
        for candidate in sorted(candidates, key=lambda item: (item.confidence, item.area), reverse=True):
            if any(cls._candidate_iou(candidate, kept) >= 0.35 for kept in deduped):
                continue
            deduped.append(candidate)
        return deduped

    def _should_use_clip_level_crop(self, clip_decision: CropDecision, segment_count: int) -> bool:
        """Use one crop for the full clip only when a single face clearly dominates."""
        if self.smart_crop_mode == "clip":
            return True
        if self.smart_crop_mode == "segment":
            return False
        if clip_decision.center_x == -1:
            return False
        if segment_count <= 1:
            return True
        return clip_decision.dominant

    def _get_crop_decision(
        self,
        video_path: Path,
        start: float,
        end: float,
        hint_center: int = -1,
        speech_words=None,
    ) -> CropDecision:
        """
        Track faces over the range and return a face-safe crop target.

        The framing target is a face anchor, not just a raw X median. A track only
        wins if it stays visible, looks face-like, and shows mouth motion while the
        transcript indicates speech.
        """
        if cv2 is None or np is None:
            print("Warning: opencv/numpy not installed. Falling back to center crop.")
            return CropDecision(center_x=-1, input_width=-1, input_height=-1)

        detector = self._get_face_detector() if mp is not None else None
        haar_detector = None
        if detector is None:
            haar_detector = self._get_haar_face_detector()
            if haar_detector is None:
                return CropDecision(center_x=-1, input_width=-1, input_height=-1)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return CropDecision(center_x=-1, input_width=-1, input_height=-1)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if width <= 0 or height <= 0 or fps <= 0:
            cap.release()
            return CropDecision(center_x=-1, input_width=-1, input_height=-1)

        frame_interval = max(1, int(round(fps / FACE_SAMPLE_FPS)))
        start_frame = int(start * fps)
        end_frame = min(int(end * fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if end_frame <= start_frame:
            cap.release()
            return CropDecision(center_x=-1, input_width=width, input_height=height)

        crop_width = int(height * 9 / 16)
        tracks: Dict[int, Dict] = {}
        next_track_id = 0
        sample_index = 0
        match_distance = max(80, int(width * TRACK_MATCH_DISTANCE_RATIO))

        def create_track(current_sample_index: int) -> int:
            nonlocal next_track_id
            track_id = next_track_id
            next_track_id += 1
            tracks[track_id] = {
                "anchors": [],
                "lefts": [],
                "rights": [],
                "areas": [],
                "motions": [],
                "confidences": [],
                "last_anchor_x": -1,
                "last_anchor_y": -1,
                "last_width": 0,
                "last_mouth_roi": None,
                "last_seen_sample": current_sample_index,
                "hits": 0,
            }
            return track_id

        def assign_track(candidate: FaceCandidate, current_sample_index: int, used_track_ids: set[int]) -> int:
            best_track_id = None
            best_cost = float("inf")

            for track_id, track in tracks.items():
                if track_id in used_track_ids:
                    continue
                if current_sample_index - track["last_seen_sample"] > TRACK_STALE_FRAME_TOLERANCE:
                    continue

                previous_width = max(track["last_width"], 1)
                distance_limit = max(match_distance, int(previous_width * 1.35))
                distance = abs(candidate.anchor_x - track["last_anchor_x"])
                y_distance = abs(candidate.anchor_y - track["last_anchor_y"])
                size_delta = abs(candidate.width - track["last_width"]) / max(previous_width, candidate.width, 1)
                cost = (distance / max(distance_limit, 1)) + (0.35 * size_delta) + (0.15 * (y_distance / max(height, 1)))

                if distance <= distance_limit and size_delta <= TRACK_SIZE_TOLERANCE_RATIO and cost < best_cost:
                    best_cost = cost
                    best_track_id = track_id

            if best_track_id is None:
                return create_track(current_sample_index)
            return best_track_id

        current_frame = start_frame
        sampled_frames = 0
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
                    timestamp_ms = int(round((current_frame / fps) * 1000))
                    detection_result = detector.detect_for_video(mp_image, timestamp_ms)
                    detections = detection_result.detections if detection_result is not None and detection_result.detections else []
                    candidates = []
                    for detection in detections:
                        bbox = detection.bounding_box
                        x0 = max(0, int(bbox.origin_x))
                        y0 = max(0, int(bbox.origin_y))
                        x1 = min(width, x0 + int(bbox.width))
                        y1 = min(height, y0 + int(bbox.height))
                        confidence = 0.0
                        if detection.categories:
                            confidence = float(detection.categories[0].score)
                        if confidence < FACE_DETECTION_MIN_CONFIDENCE:
                            continue
                        candidate = self._build_face_candidate(
                            x0,
                            y0,
                            x1,
                            y1,
                            confidence,
                            gray_frame,
                            keypoints=detection.keypoints,
                        )
                        if candidate is not None:
                            candidates.append(candidate)
                else:
                    candidates = []
                    frontal_detector = haar_detector.get("frontal")
                    if frontal_detector is not None:
                        frontal_faces = frontal_detector.detectMultiScale(
                            gray_frame,
                            scaleFactor=1.1,
                            minNeighbors=4,
                            minSize=(40, 40),
                        )
                        for x0, y0, face_width, face_height in frontal_faces:
                            x1 = min(width, x0 + face_width)
                            y1 = min(height, y0 + face_height)
                            candidate = self._build_face_candidate(
                                x0,
                                y0,
                                x1,
                                y1,
                                0.0,
                                gray_frame,
                            )
                            if candidate is not None:
                                candidates.append(candidate)

                    profile_detector = haar_detector.get("profile")
                    if profile_detector is not None:
                        profile_faces = profile_detector.detectMultiScale(
                            gray_frame,
                            scaleFactor=1.1,
                            minNeighbors=4,
                            minSize=(40, 40),
                        )
                        for x0, y0, face_width, face_height in profile_faces:
                            x1 = min(width, x0 + face_width)
                            y1 = min(height, y0 + face_height)
                            candidate = self._build_face_candidate(
                                x0,
                                y0,
                                x1,
                                y1,
                                0.0,
                                gray_frame,
                            )
                            if candidate is not None:
                                candidates.append(candidate)

                        flipped_frame = cv2.flip(gray_frame, 1)
                        flipped_profile_faces = profile_detector.detectMultiScale(
                            flipped_frame,
                            scaleFactor=1.1,
                            minNeighbors=4,
                            minSize=(40, 40),
                        )
                        for x0, y0, face_width, face_height in flipped_profile_faces:
                            original_x0 = max(0, width - x0 - face_width)
                            x1 = min(width, original_x0 + face_width)
                            y1 = min(height, y0 + face_height)
                            candidate = self._build_face_candidate(
                                original_x0,
                                y0,
                                x1,
                                y1,
                                0.0,
                                gray_frame,
                            )
                            if candidate is not None:
                                candidates.append(candidate)

                candidates = self._deduplicate_candidates(candidates)
                used_track_ids = set()
                frame_time = current_frame / fps
                for candidate in candidates:
                    track_id = assign_track(candidate, sample_index, used_track_ids)
                    used_track_ids.add(track_id)

                    track = tracks[track_id]
                    previous_roi = None
                    if track["last_seen_sample"] == sample_index - 1:
                        previous_roi = track["last_mouth_roi"]

                    if previous_roi is not None and self._is_speech_time(frame_time, speech_words):
                        motion = self._calculate_mouth_motion(previous_roi, candidate.mouth_roi)
                        track["motions"].append(motion)

                    track["anchors"].append(candidate.anchor_x)
                    track["lefts"].append(candidate.left)
                    track["rights"].append(candidate.right)
                    track["areas"].append(candidate.area)
                    track["confidences"].append(candidate.confidence)
                    track["last_anchor_x"] = candidate.anchor_x
                    track["last_anchor_y"] = candidate.anchor_y
                    track["last_width"] = candidate.width
                    track["last_mouth_roi"] = candidate.mouth_roi
                    track["last_seen_sample"] = sample_index
                    track["hits"] += 1

                sample_index += 1
                sampled_frames += 1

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
            return CropDecision(center_x=-1, input_width=width, input_height=height)

        track_summaries = []
        for track in tracks.values():
            if track["hits"] <= 0:
                continue
            visibility = track["hits"] / max(sampled_frames, 1)
            if sampled_frames > 3 and track["hits"] < 2 and visibility < TRACK_MIN_VISIBILITY_RATIO:
                continue
            track_summaries.append(self._summarize_track(track, sampled_frames, crop_width))

        if not track_summaries:
            return CropDecision(center_x=-1, input_width=width, input_height=height)

        max_motion = max(summary.motion for summary in track_summaries)
        max_area = max(summary.area for summary in track_summaries)
        max_confidence = max(summary.confidence for summary in track_summaries)
        motion_enabled = max_motion > 0

        for summary in track_summaries:
            motion_score = summary.motion / max_motion if max_motion > 0 else 0.0
            size_score = summary.area / max_area if max_area > 0 else 0.0
            confidence_score = summary.confidence / max_confidence if max_confidence > 0 else 0.0
            score = (
                ((0.30 if motion_enabled else 0.10) * motion_score)
                + (0.30 * summary.visibility)
                + (0.20 * size_score)
                + (0.10 * confidence_score)
                + (0.10 * summary.stability)
            )

            if hint_center >= 0:
                continuity = max(0.0, 1.0 - abs(summary.center_x - hint_center) / max(width * 0.5, 1))
                score += 0.15 * continuity

            summary.score = score

        ranked_tracks = sorted(track_summaries, key=lambda item: item.score, reverse=True)
        best_summary = ranked_tracks[0]
        second_score = ranked_tracks[1].score if len(ranked_tracks) > 1 else None
        dominant = len(ranked_tracks) == 1 or (
            second_score is not None
            and best_summary.visibility >= 0.45
            and (best_summary.score - second_score) >= TRACK_DOMINANCE_SCORE_GAP
        )
        center_x = self._compute_face_crop_center(
            face_left=best_summary.face_left,
            face_right=best_summary.face_right,
            frame_width=width,
            frame_height=height,
            anchor_x=best_summary.center_x,
        )
        confidence = max(0.0, min(1.0, best_summary.score))
        return CropDecision(
            center_x=center_x,
            input_width=width,
            input_height=height,
            confidence=confidence,
            dominant=dominant,
            viable_track_count=len(ranked_tracks),
        )

    def _get_crop_center(
        self,
        video_path: Path,
        start: float,
        end: float,
        hint_center: int = -1,
        speech_words=None,
    ) -> tuple:
        """
        Determine crop X-center by selecting a single face track per segment.
        The selected track is scored by speaking activity (mouth motion), visibility,
        and continuity with the previous segment center.

        If speech_words is provided (list of dicts with 'start'/'end' keys),
        mouth motion is only counted during active speech, making speaker
        detection much more reliable in multi-person videos.

        Returns a tuple of (center_x, input_width, input_height).
        Returns (-1, -1, -1) if detection fails or dependencies missing.
        """
        decision = self._get_crop_decision(
            video_path=video_path,
            start=start,
            end=end,
            hint_center=hint_center,
            speech_words=speech_words,
        )
        return (decision.center_x, decision.input_width, decision.input_height)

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
                    clip_speech_words = self._extract_speech_words(transcript, start, end)
                    clip_decision = self._get_crop_decision(
                        video_path,
                        start,
                        end,
                        speech_words=clip_speech_words,
                    )
                    use_clip_level_crop = self._should_use_clip_level_crop(clip_decision, len(segments))

                    if use_clip_level_crop:
                        center = clip_decision.center_x
                        input_width = clip_decision.input_width
                        input_height = clip_decision.input_height
                        segment_centers = [center] * len(segments)
                    else:
                        # Segment-level crop tracking keeps the active speaker framed
                        # when clips bounce between multiple faces.
                        last_valid_center = -1
                        for idx, (segment_start, segment_end) in enumerate(segments):
                            seg_words = self._extract_speech_words(transcript, segment_start, segment_end)
                            center, w, h = self._get_crop_center(
                                video_path,
                                segment_start,
                                segment_end,
                                hint_center=last_valid_center,
                                speech_words=seg_words,
                            )
                            if input_width == -1:
                                input_width, input_height = w, h

                            if center != -1:
                                last_valid_center = center
                                segment_centers[idx] = center

                        segment_centers = self._fill_missing_centers(segment_centers)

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
            speech_words = self._extract_speech_words(transcript, start, start + duration) if transcript else None
            target_x, input_width, input_height = self._get_crop_center(video_path, start, start + duration, speech_words=speech_words)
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
