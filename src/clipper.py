"""Video clipper module using FFmpeg."""

import os
import subprocess
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict

from app_config import OUTPUT_DIR, get_env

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
    raw_value = get_env(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
        if value <= 0:
            return default
        return value
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw_value = get_env(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


# Filler words to remove by default
DEFAULT_FILLER_WORDS = ["um", "uh", "ah", "hmm", "like"]
FACE_SAMPLE_FPS = _env_float("YTSAI_FACE_SAMPLE_FPS", 6.0)
FACE_DETECTION_MIN_CONFIDENCE = _env_float("YTSAI_FACE_DETECTION_MIN_CONFIDENCE", 0.5)
TRACK_MATCH_DISTANCE_RATIO = 0.12
TRACK_STALE_FRAME_TOLERANCE = 6
TRACK_SIZE_TOLERANCE_RATIO = 0.65
TRACK_MIN_VISIBILITY_RATIO = 0.25
TRACK_DOMINANCE_SCORE_GAP = 0.18
MOUTH_REGION_START_RATIO = 0.55
FACE_CROP_PADDING_RATIO = _env_float("YTSAI_FACE_CROP_PADDING_RATIO", 0.35)
SHOT_WINDOW_SECONDS = _env_float("YTSAI_SHOT_WINDOW_SECONDS", 0.9)
SHOT_MIN_HOLD_SECONDS = _env_float("YTSAI_SHOT_MIN_HOLD_SECONDS", 1.2)
SHOT_SWITCH_SCORE_GAP = _env_float("YTSAI_SHOT_SWITCH_SCORE_GAP", 0.08)
SHOT_LOW_CONFIDENCE_THRESHOLD = _env_float("YTSAI_SHOT_LOW_CONFIDENCE_THRESHOLD", 0.28)
SHOT_LOCAL_WINDOW_SECONDS = _env_float("YTSAI_SHOT_LOCAL_WINDOW_SECONDS", 0.45)
SHOT_SWITCH_PENALTY = _env_float("YTSAI_SHOT_SWITCH_PENALTY", 0.22)
SHOT_UNSEEN_SAMPLE_PENALTY = _env_float("YTSAI_SHOT_UNSEEN_SAMPLE_PENALTY", 0.90)
SHOT_UNSAFE_CROP_PENALTY = _env_float("YTSAI_SHOT_UNSAFE_CROP_PENALTY", 0.55)
SHOT_SAFETY_THRESHOLD = _env_float("YTSAI_SHOT_SAFETY_THRESHOLD", 0.44)
SHOT_TIMELINE_REPAIR_MARGIN = _env_float("YTSAI_SHOT_TIMELINE_REPAIR_MARGIN", 0.18)
SHOT_MIN_RUN_SECONDS = _env_float("YTSAI_SHOT_MIN_RUN_SECONDS", 0.45)
LAYOUT_SLOT_MERGE_RATIO = _env_float("YTSAI_LAYOUT_SLOT_MERGE_RATIO", 0.22)
PAIR_PRESET_MAX_SPAN_RATIO = _env_float("YTSAI_PAIR_PRESET_MAX_SPAN_RATIO", 0.92)
MIN_RENDER_SEGMENT_SECONDS = _env_float("YTSAI_MIN_RENDER_SEGMENT_SECONDS", 0.18)
HEAD_MOTION_PENALTY = _env_float("YTSAI_HEAD_MOTION_PENALTY", 0.75)
AUDIO_LEVEL_WINDOW_SECONDS = _env_float("YTSAI_AUDIO_LEVEL_WINDOW_SECONDS", 0.08)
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
    upper_face_roi: Optional[object]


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
    sync: float = 0.0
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


@dataclass
class SpeakerSlot:
    """Stable speaker position derived from one or more nearby face tracks."""

    slot_id: int
    center_x: int
    face_left: int
    face_right: int
    crop_center_x: int
    track_ids: List[int]
    visibility: float
    area: float
    confidence: float
    score: float = 0.0


@dataclass
class ShotPreset:
    """One allowed crop composition for the final render."""

    shot_id: str
    kind: str
    crop_center_x: int
    face_left: int
    face_right: int
    slot_ids: List[int]


@dataclass
class ShotPlanSegment:
    """Time range assigned to one shot preset."""

    start: float
    end: float
    preset: ShotPreset
    confidence: float


@dataclass
class ClipAnalysis:
    """Single-pass face analysis for an entire candidate clip."""

    start: float
    end: float
    input_width: int
    input_height: int
    crop_width: int
    sample_times: List[float]
    audio_levels: List[float]
    speech_words: Optional[List[Dict]]
    tracks: Dict[int, Dict]
    slots: List[SpeakerSlot]
    presets: Dict[str, ShotPreset]
    dominant_preset_id: str


class Clipper:
    """Extracts and formats video clips using FFmpeg with smart cropping."""

    def __init__(
        self,
        output_dir: str = str(OUTPUT_DIR),
        ffmpeg_threads: Optional[int] = None,
        video_preset: Optional[str] = None,
        smart_crop_mode: Optional[str] = None,
    ):
        if ffmpeg_threads is None:
            raw_threads = get_env("YTSAI_FFMPEG_THREADS") or "0"
            try:
                ffmpeg_threads = int(raw_threads)
            except ValueError:
                ffmpeg_threads = 0

        self.ffmpeg_threads = max(0, ffmpeg_threads)
        self.video_preset = (video_preset or get_env("YTSAI_VIDEO_PRESET") or "veryfast").strip() or "veryfast"

        crop_mode = (smart_crop_mode or get_env("YTSAI_SMART_CROP_MODE") or "hybrid").strip().lower()
        if crop_mode not in {"segment", "clip", "hybrid"}:
            crop_mode = "hybrid"
        self.smart_crop_mode = crop_mode
        self.allow_multi_speaker_shots = _env_bool("YTSAI_ALLOW_MULTI_SPEAKER_SHOTS", False)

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
            Path("assets/mediapipe/face_detection_short_range.tflite"),
            Path(__file__).resolve().parent.parent / "assets/mediapipe/face_detection_short_range.tflite",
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

    def _calculate_region_motion(self, previous_roi, current_roi) -> float:
        """Estimate local motion magnitude between two grayscale ROIs."""
        if previous_roi is None or current_roi is None:
            return 0.0
        if previous_roi.size == 0 or current_roi.size == 0:
            return 0.0

        if previous_roi.shape != current_roi.shape:
            current_roi = cv2.resize(current_roi, (previous_roi.shape[1], previous_roi.shape[0]))

        if previous_roi.size == 0 or current_roi.size == 0:
            return 0.0

        flow = cv2.calcOpticalFlowFarneback(
            previous_roi,
            current_roi,
            None,
            0.5,
            1,
            15,
            3,
            5,
            1.2,
            0,
        )
        magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
        return float(np.mean(magnitude))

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

    @staticmethod
    def _build_upper_face_roi(gray_frame, x0: int, y0: int, x1: int, y1: int):
        """Extract an upper-face ROI to discount general head motion."""
        face_width = max(1, x1 - x0)
        face_height = max(1, y1 - y0)
        roi_top = y0 + int(face_height * 0.08)
        roi_bottom = y0 + int(face_height * 0.42)
        roi_left = x0 + int(face_width * 0.12)
        roi_right = x1 - int(face_width * 0.12)

        if roi_bottom <= roi_top or roi_right <= roi_left:
            return None

        upper_face_roi = gray_frame[roi_top:roi_bottom, roi_left:roi_right]
        if upper_face_roi.size == 0:
            return None
        return upper_face_roi.copy()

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
        upper_face_roi = self._build_upper_face_roi(gray_frame, x0, y0, x1, y1)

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
            upper_face_roi=upper_face_roi,
        )

    @staticmethod
    def _slice_track_range(track: Dict, start: Optional[float] = None, end: Optional[float] = None) -> tuple[int, int]:
        """Return the slice of samples overlapping the requested time range."""
        times = track.get("times", [])
        if not times:
            return (0, len(track.get("anchors", [])))

        left = bisect_left(times, start) if start is not None else 0
        right = bisect_right(times, end) if end is not None else len(times)
        return (left, right)

    @staticmethod
    def _window_sample_count(sample_times: List[float], start: float, end: float) -> int:
        """Estimate how many analysis samples exist inside the requested window."""
        if not sample_times:
            return 0
        left = bisect_left(sample_times, start)
        right = bisect_right(sample_times, end)
        return max(0, right - left)

    @classmethod
    def _summarize_track(
        cls,
        track: Dict,
        sample_count: int,
        crop_width: int,
        start: Optional[float] = None,
        end: Optional[float] = None,
    ) -> Optional[FaceTrackSummary]:
        """Collapse per-frame samples into a stable face track summary."""
        left_index, right_index = cls._slice_track_range(track, start=start, end=end)
        centers = track["anchors"][left_index:right_index]
        if not centers:
            return None

        lefts = track["lefts"][left_index:right_index]
        rights = track["rights"][left_index:right_index]
        areas = track["areas"][left_index:right_index]
        confidences = track["confidences"][left_index:right_index]
        motions = track["motions"][left_index:right_index]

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

        positive_motions = [motion for motion in motions if motion > 0]
        return FaceTrackSummary(
            center_x=center_x,
            face_left=face_left,
            face_right=face_right,
            motion=float(np.mean(positive_motions)) if positive_motions else 0.0,
            area=float(np.mean(areas)) if areas else 0.0,
            confidence=float(np.mean(confidences)) if confidences else 0.0,
            hits=len(centers),
            visibility=len(centers) / max(1, sample_count),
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

    @staticmethod
    def _score_summaries(summaries: List[FaceTrackSummary], frame_width: int, hint_center: int = -1) -> None:
        """Apply a consistent ranking model across competing face or slot summaries."""
        if not summaries:
            return

        max_motion = max(summary.motion for summary in summaries)
        max_area = max(summary.area for summary in summaries)
        max_confidence = max(summary.confidence for summary in summaries)
        max_sync = max(summary.sync for summary in summaries)
        motion_enabled = max_motion > 0
        sync_enabled = max_sync > 0

        for summary in summaries:
            motion_score = summary.motion / max_motion if max_motion > 0 else 0.0
            size_score = summary.area / max_area if max_area > 0 else 0.0
            confidence_score = summary.confidence / max_confidence if max_confidence > 0 else 0.0
            sync_score = summary.sync / max_sync if max_sync > 0 else 0.0
            motion_weight = 0.24 if motion_enabled else 0.10
            sync_weight = 0.28 if sync_enabled else 0.0
            visibility_weight = 0.22 if sync_enabled else 0.28
            score = (
                (sync_weight * sync_score)
                + (motion_weight * motion_score)
                + (visibility_weight * summary.visibility)
                + (0.13 * size_score)
                + (0.07 * confidence_score)
                + (0.06 * summary.stability)
            )

            if hint_center >= 0 and frame_width > 0:
                continuity = max(0.0, 1.0 - abs(summary.center_x - hint_center) / max(frame_width * 0.45, 1))
                score += 0.12 * continuity

            summary.score = score

    @staticmethod
    def _normalize_signal(signal: np.ndarray) -> np.ndarray:
        """Normalize a positive 1-D signal for similarity comparisons."""
        signal = np.asarray(signal, dtype=np.float32)
        if signal.size == 0:
            return signal
        normalized = signal.astype(np.float32, copy=True)
        min_value = float(np.min(normalized))
        if min_value < 0:
            normalized -= min_value
        scale = float(np.percentile(normalized, 95)) if normalized.size > 1 else float(np.max(normalized))
        if scale > 1e-6:
            normalized /= scale
        return np.clip(normalized, 0.0, 1.5)

    @classmethod
    def _compute_av_sync(cls, mouth_signal: np.ndarray, audio_signal: np.ndarray) -> float:
        """Measure how well local mouth motion aligns with the audio envelope."""
        mouth_signal = np.asarray(mouth_signal, dtype=np.float32)
        audio_signal = np.asarray(audio_signal, dtype=np.float32)
        if mouth_signal.size < 3 or audio_signal.size < 3:
            return 0.0

        mouth = cls._normalize_signal(mouth_signal)
        audio = cls._normalize_signal(audio_signal)
        if mouth.size != audio.size or float(np.max(mouth)) <= 1e-4 or float(np.max(audio)) <= 1e-4:
            return 0.0

        best_score = 0.0
        for lag in (-1, 0, 1):
            if lag < 0:
                shifted_mouth = mouth[-lag:]
                shifted_audio = audio[:lag]
            elif lag > 0:
                shifted_mouth = mouth[:-lag]
                shifted_audio = audio[lag:]
            else:
                shifted_mouth = mouth
                shifted_audio = audio

            if shifted_mouth.size < 3 or shifted_audio.size < 3:
                continue

            denom = float(np.linalg.norm(shifted_mouth) * np.linalg.norm(shifted_audio))
            cosine = float(np.dot(shifted_mouth, shifted_audio) / denom) if denom > 1e-6 else 0.0
            if float(np.std(shifted_mouth)) > 1e-6 and float(np.std(shifted_audio)) > 1e-6:
                corr = float(np.corrcoef(shifted_mouth, shifted_audio)[0, 1])
            else:
                corr = 0.0
            score = max(0.0, (0.6 * cosine) + (0.4 * corr))
            best_score = max(best_score, score)

        return best_score

    @staticmethod
    def _extract_audio_levels(
        video_path: Path,
        start: float,
        end: float,
        sample_times: List[float],
    ) -> List[float]:
        """Extract a smoothed mono audio envelope aligned to analysis sample times."""
        if not sample_times:
            return []

        sample_rate = 16000
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(start),
            "-to",
            str(end),
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ]

        try:
            result = subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            return [0.0] * len(sample_times)

        pcm = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32)
        if pcm.size == 0:
            return [0.0] * len(sample_times)

        waveform = np.abs(pcm) / 32768.0
        smoothing_window = max(1, int(sample_rate * 0.02))
        if smoothing_window > 1:
            kernel = np.ones(smoothing_window, dtype=np.float32) / smoothing_window
            waveform = np.convolve(waveform, kernel, mode="same")

        level_window = max(1, int(sample_rate * AUDIO_LEVEL_WINDOW_SECONDS))
        levels = []
        for frame_time in sample_times:
            center_index = int(round((frame_time - start) * sample_rate))
            left = max(0, center_index - level_window)
            right = min(waveform.size, center_index + level_window)
            if right <= left:
                levels.append(0.0)
                continue
            levels.append(float(np.mean(waveform[left:right])))

        if not levels:
            return []

        normalized = np.asarray(levels, dtype=np.float32)
        scale = float(np.percentile(normalized, 95)) if normalized.size > 1 else float(np.max(normalized))
        if scale > 1e-6:
            normalized /= scale
        return [float(min(value, 1.5)) for value in normalized]

    def _collect_track_summaries(
        self,
        tracks: Dict[int, Dict],
        sample_times: List[float],
        crop_width: int,
        start: Optional[float] = None,
        end: Optional[float] = None,
    ) -> List[tuple[int, FaceTrackSummary]]:
        """Summarize all viable tracks for the requested time range."""
        sample_count = len(sample_times) if start is None or end is None else self._window_sample_count(sample_times, start, end)
        if sample_count <= 0:
            return []

        summaries = []
        for track_id, track in tracks.items():
            summary = self._summarize_track(
                track,
                sample_count=sample_count,
                crop_width=crop_width,
                start=start,
                end=end,
            )
            if summary is None:
                continue
            if sample_count > 3 and summary.hits < 2 and summary.visibility < TRACK_MIN_VISIBILITY_RATIO:
                continue
            summaries.append((track_id, summary))
        return summaries

    def _summarize_slot(
        self,
        analysis: ClipAnalysis,
        slot: SpeakerSlot,
        start: float,
        end: float,
    ) -> Optional[FaceTrackSummary]:
        """Aggregate all track samples inside one speaker slot for a time window."""
        sample_count = self._window_sample_count(analysis.sample_times, start, end)
        if sample_count <= 0:
            return None
        sample_start_index = bisect_left(analysis.sample_times, start)
        sample_end_index = bisect_right(analysis.sample_times, end)

        centers = []
        lefts = []
        rights = []
        areas = []
        confidences = []
        motions = []
        mouth_signal = np.zeros(sample_count, dtype=np.float32)

        for track_id in slot.track_ids:
            track = analysis.tracks.get(track_id)
            if not track:
                continue
            left_index, right_index = self._slice_track_range(track, start=start, end=end)
            if left_index >= right_index:
                continue
            centers.extend(track["anchors"][left_index:right_index])
            lefts.extend(track["lefts"][left_index:right_index])
            rights.extend(track["rights"][left_index:right_index])
            areas.extend(track["areas"][left_index:right_index])
            confidences.extend(track["confidences"][left_index:right_index])
            motions.extend(track["motions"][left_index:right_index])
            sample_indexes = track.get("sample_indexes")
            if sample_indexes:
                sample_indexes = sample_indexes[left_index:right_index]
            else:
                sample_indexes = [
                    bisect_left(analysis.sample_times, sample_time)
                    for sample_time in track["times"][left_index:right_index]
                ]
            for sample_index, motion in zip(sample_indexes, track["motions"][left_index:right_index]):
                local_index = sample_index - sample_start_index
                if 0 <= local_index < sample_count:
                    mouth_signal[local_index] = max(mouth_signal[local_index], float(motion))

        if not centers:
            return None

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
            stability = max(0.0, 1.0 - (spread / max(analysis.crop_width * 0.25, 1.0)))

        positive_motions = [motion for motion in motions if motion > 0]
        audio_signal = np.asarray(analysis.audio_levels[sample_start_index:sample_end_index], dtype=np.float32)
        sync = self._compute_av_sync(mouth_signal, audio_signal) if audio_signal.size == mouth_signal.size else 0.0
        return FaceTrackSummary(
            center_x=center_x,
            face_left=face_left,
            face_right=face_right,
            motion=float(np.mean(positive_motions)) if positive_motions else 0.0,
            area=float(np.mean(areas)) if areas else 0.0,
            confidence=float(np.mean(confidences)) if confidences else 0.0,
            hits=len(centers),
            visibility=len(centers) / max(1, sample_count),
            stability=stability,
            sync=sync,
        )

    def _build_layout_slots(
        self,
        track_summaries: List[tuple[int, FaceTrackSummary]],
        frame_width: int,
        frame_height: int,
        crop_width: int,
    ) -> List[SpeakerSlot]:
        """Cluster nearby face tracks into stable speaker positions."""
        if not track_summaries:
            return []

        merge_distance = max(96, int(crop_width * LAYOUT_SLOT_MERGE_RATIO))
        sorted_tracks = sorted(track_summaries, key=lambda item: item[1].center_x)
        grouped_tracks: List[List[tuple[int, FaceTrackSummary]]] = []

        for track_id, summary in sorted_tracks:
            if not grouped_tracks:
                grouped_tracks.append([(track_id, summary)])
                continue

            last_group = grouped_tracks[-1]
            if self._should_merge_slot_group(last_group, summary, merge_distance, crop_width):
                last_group.append((track_id, summary))
            else:
                grouped_tracks.append([(track_id, summary)])

        slots = []
        for slot_index, group in enumerate(grouped_tracks):
            total_hits = max(1, sum(summary.hits for _, summary in group))
            center_x = int(
                round(
                    sum(summary.center_x * summary.hits for _, summary in group) / total_hits
                )
            )
            face_left = min(summary.face_left for _, summary in group)
            face_right = max(summary.face_right for _, summary in group)
            crop_center_x = self._compute_face_crop_center(
                face_left=face_left,
                face_right=face_right,
                frame_width=frame_width,
                frame_height=frame_height,
                anchor_x=center_x,
            )
            visibility = sum(summary.visibility * summary.hits for _, summary in group) / total_hits
            area = sum(summary.area * summary.hits for _, summary in group) / total_hits
            confidence = sum(summary.confidence * summary.hits for _, summary in group) / total_hits
            score = max(summary.score for _, summary in group)
            slots.append(
                SpeakerSlot(
                    slot_id=slot_index,
                    center_x=center_x,
                    face_left=face_left,
                    face_right=face_right,
                    crop_center_x=crop_center_x,
                    track_ids=[track_id for track_id, _ in group],
                    visibility=visibility,
                    area=area,
                    confidence=confidence,
                    score=score,
                )
            )

        return slots

    @staticmethod
    def _should_merge_slot_group(
        grouped_tracks: List[tuple[int, FaceTrackSummary]],
        candidate: FaceTrackSummary,
        merge_distance: int,
        crop_width: int,
    ) -> bool:
        """Merge only track fragments that still look like the same seat in the layout."""
        group_summaries = [summary for _, summary in grouped_tracks]
        group_centers = [summary.center_x for summary in group_summaries]
        group_center = int(round(float(np.mean(group_centers))))
        center_distance = abs(candidate.center_x - group_center)
        if center_distance > merge_distance:
            return False

        group_left = min(summary.face_left for summary in group_summaries)
        group_right = max(summary.face_right for summary in group_summaries)
        group_width = max(1, group_right - group_left)
        candidate_width = max(1, candidate.face_right - candidate.face_left)

        overlap = max(0, min(group_right, candidate.face_right) - max(group_left, candidate.face_left))
        min_width = max(1, min(group_width, candidate_width))
        overlap_ratio = overlap / min_width
        very_close = center_distance <= max(48, int(crop_width * 0.08))

        return overlap_ratio >= 0.45 or very_close

    def _build_presets(
        self,
        slots: List[SpeakerSlot],
        frame_width: int,
        frame_height: int,
        crop_width: int,
    ) -> Dict[str, ShotPreset]:
        """Create the allowed crop presets from discovered speaker slots."""
        presets: Dict[str, ShotPreset] = {}
        for slot in slots:
            presets[f"slot:{slot.slot_id}"] = ShotPreset(
                shot_id=f"slot:{slot.slot_id}",
                kind="single",
                crop_center_x=slot.crop_center_x,
                face_left=slot.face_left,
                face_right=slot.face_right,
                slot_ids=[slot.slot_id],
            )

        max_pair_span = int(crop_width * PAIR_PRESET_MAX_SPAN_RATIO)
        sorted_slots = sorted(slots, key=lambda item: item.center_x)
        for left_slot, right_slot in zip(sorted_slots, sorted_slots[1:]):
            face_left = min(left_slot.face_left, right_slot.face_left)
            face_right = max(left_slot.face_right, right_slot.face_right)
            if face_right - face_left > max_pair_span:
                continue
            crop_center_x = self._compute_face_crop_center(
                face_left=face_left,
                face_right=face_right,
                frame_width=frame_width,
                frame_height=frame_height,
                anchor_x=int(round((left_slot.center_x + right_slot.center_x) / 2)),
            )
            preset = ShotPreset(
                shot_id=f"pair:{left_slot.slot_id}:{right_slot.slot_id}",
                kind="pair",
                crop_center_x=crop_center_x,
                face_left=face_left,
                face_right=face_right,
                slot_ids=[left_slot.slot_id, right_slot.slot_id],
            )
            presets[preset.shot_id] = preset

        if len(sorted_slots) > 1:
            face_left = min(slot.face_left for slot in sorted_slots)
            face_right = max(slot.face_right for slot in sorted_slots)
            if face_right - face_left <= max_pair_span:
                presets["wide"] = ShotPreset(
                    shot_id="wide",
                    kind="wide",
                    crop_center_x=self._compute_face_crop_center(
                        face_left=face_left,
                        face_right=face_right,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        anchor_x=int(round((face_left + face_right) / 2)),
                    ),
                    face_left=face_left,
                    face_right=face_right,
                    slot_ids=[slot.slot_id for slot in sorted_slots],
                )

        return presets

    @staticmethod
    def _window_has_speech(speech_words, start: float, end: float) -> bool:
        """Return True when the requested window overlaps transcript speech."""
        if not speech_words:
            return True
        return any(word["end"] >= start and word["start"] <= end for word in speech_words)

    def _analyze_clip(
        self,
        video_path: Path,
        start: float,
        end: float,
        speech_words=None,
    ) -> Optional[ClipAnalysis]:
        """Run face tracking once for the full clip and derive stable shot presets."""
        if cv2 is None or np is None:
            print("Warning: opencv/numpy not installed. Falling back to center crop.")
            return None

        detector = self._get_face_detector() if mp is not None else None
        haar_detector = None
        if detector is None:
            haar_detector = self._get_haar_face_detector()
            if haar_detector is None:
                return None

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if width <= 0 or height <= 0 or fps <= 0:
            cap.release()
            return None

        frame_interval = max(1, int(round(fps / FACE_SAMPLE_FPS)))
        start_frame = int(start * fps)
        end_frame = min(int(end * fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if end_frame <= start_frame:
            cap.release()
            return ClipAnalysis(
                start=start,
                end=end,
                input_width=width,
                input_height=height,
                crop_width=int(height * 9 / 16),
                sample_times=[],
                audio_levels=[],
                speech_words=speech_words,
                tracks={},
                slots=[],
                presets={},
                dominant_preset_id="",
            )

        crop_width = int(height * 9 / 16)
        tracks: Dict[int, Dict] = {}
        next_track_id = 0
        sample_index = 0
        sample_times: List[float] = []
        match_distance = max(80, int(width * TRACK_MATCH_DISTANCE_RATIO))

        def create_track(current_sample_index: int) -> int:
            nonlocal next_track_id
            track_id = next_track_id
            next_track_id += 1
            tracks[track_id] = {
                "times": [],
                "sample_indexes": [],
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
                "last_upper_face_roi": None,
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
                sample_times.append(frame_time)

                for candidate in candidates:
                    track_id = assign_track(candidate, sample_index, used_track_ids)
                    used_track_ids.add(track_id)

                    track = tracks[track_id]
                    previous_roi = None
                    previous_upper_face_roi = None
                    if track["last_seen_sample"] == sample_index - 1:
                        previous_roi = track["last_mouth_roi"]
                        previous_upper_face_roi = track["last_upper_face_roi"]

                    motion = 0.0
                    if previous_roi is not None and self._is_speech_time(frame_time, speech_words):
                        mouth_motion = self._calculate_region_motion(previous_roi, candidate.mouth_roi)
                        upper_face_motion = self._calculate_region_motion(previous_upper_face_roi, candidate.upper_face_roi)
                        motion = max(0.0, mouth_motion - (upper_face_motion * HEAD_MOTION_PENALTY))

                    track["times"].append(frame_time)
                    track["sample_indexes"].append(sample_index)
                    track["anchors"].append(candidate.anchor_x)
                    track["lefts"].append(candidate.left)
                    track["rights"].append(candidate.right)
                    track["areas"].append(candidate.area)
                    track["motions"].append(motion)
                    track["confidences"].append(candidate.confidence)
                    track["last_anchor_x"] = candidate.anchor_x
                    track["last_anchor_y"] = candidate.anchor_y
                    track["last_width"] = candidate.width
                    track["last_mouth_roi"] = candidate.mouth_roi
                    track["last_upper_face_roi"] = candidate.upper_face_roi
                    track["last_seen_sample"] = sample_index
                    track["hits"] += 1

                sample_index += 1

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

        track_summaries = self._collect_track_summaries(
            tracks=tracks,
            sample_times=sample_times,
            crop_width=crop_width,
        )
        if not track_summaries:
            return ClipAnalysis(
                start=start,
                end=end,
                input_width=width,
                input_height=height,
                crop_width=crop_width,
                sample_times=sample_times,
                audio_levels=[0.0] * len(sample_times),
                speech_words=speech_words,
                tracks=tracks,
                slots=[],
                presets={},
                dominant_preset_id="",
            )

        audio_levels = self._extract_audio_levels(
            video_path=video_path,
            start=start,
            end=end,
            sample_times=sample_times,
        )

        scored_summaries = [summary for _, summary in track_summaries]
        self._score_summaries(scored_summaries, frame_width=width)
        slots = self._build_layout_slots(
            track_summaries=track_summaries,
            frame_width=width,
            frame_height=height,
            crop_width=crop_width,
        )

        slot_summaries = []
        for slot in slots:
            summary = self._summarize_slot(
                ClipAnalysis(
                    start=start,
                    end=end,
                    input_width=width,
                    input_height=height,
                    crop_width=crop_width,
                    sample_times=sample_times,
                    audio_levels=audio_levels,
                    speech_words=speech_words,
                    tracks=tracks,
                    slots=[],
                    presets={},
                    dominant_preset_id="",
                ),
                slot,
                start,
                end,
            )
            if summary is not None:
                slot_summaries.append((slot, summary))

        self._score_summaries([summary for _, summary in slot_summaries], frame_width=width)
        for slot, summary in slot_summaries:
            slot.score = summary.score
            slot.visibility = summary.visibility
            slot.area = summary.area
            slot.confidence = summary.confidence

        presets = self._build_presets(
            slots=slots,
            frame_width=width,
            frame_height=height,
            crop_width=crop_width,
        )
        dominant_preset_id = ""
        if slots:
            dominant_slot = max(slots, key=lambda item: item.score)
            dominant_preset_id = f"slot:{dominant_slot.slot_id}"

        return ClipAnalysis(
            start=start,
            end=end,
            input_width=width,
            input_height=height,
            crop_width=crop_width,
            sample_times=sample_times,
            audio_levels=audio_levels,
            speech_words=speech_words,
            tracks=tracks,
            slots=slots,
            presets=presets,
            dominant_preset_id=dominant_preset_id,
        )

    def _get_crop_decision(
        self,
        video_path: Path,
        start: float,
        end: float,
        hint_center: int = -1,
        speech_words=None,
    ) -> CropDecision:
        """Return the strongest stable speaker slot for the requested range."""
        analysis = self._analyze_clip(
            video_path=video_path,
            start=start,
            end=end,
            speech_words=speech_words,
        )
        if analysis is None:
            return CropDecision(center_x=-1, input_width=-1, input_height=-1)
        if not analysis.slots:
            return CropDecision(
                center_x=-1,
                input_width=analysis.input_width,
                input_height=analysis.input_height,
            )

        ranked_slots = sorted(
            analysis.slots,
            key=lambda slot: slot.score + (
                0.12 * max(0.0, 1.0 - abs(slot.center_x - hint_center) / max(analysis.input_width * 0.45, 1))
                if hint_center >= 0 else 0.0
            ),
            reverse=True,
        )
        best_slot = ranked_slots[0]
        second_score = ranked_slots[1].score if len(ranked_slots) > 1 else None
        dominant = len(ranked_slots) == 1 or (
            second_score is not None
            and best_slot.visibility >= 0.45
            and (best_slot.score - second_score) >= TRACK_DOMINANCE_SCORE_GAP
        )
        confidence = max(0.0, min(1.0, best_slot.score))
        return CropDecision(
            center_x=best_slot.crop_center_x,
            input_width=analysis.input_width,
            input_height=analysis.input_height,
            confidence=confidence,
            dominant=dominant,
            viable_track_count=len(ranked_slots),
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

    @staticmethod
    def _fallback_preset(center_x: int = -1) -> ShotPreset:
        """Create a synthetic preset when face analysis has no confident answer."""
        return ShotPreset(
            shot_id="fallback",
            kind="fallback",
            crop_center_x=center_x,
            face_left=0,
            face_right=0,
            slot_ids=[],
        )

    @staticmethod
    def _estimate_sample_step(sample_times: List[float]) -> float:
        """Estimate the median spacing between analysis samples."""
        if len(sample_times) < 2:
            return SHOT_LOCAL_WINDOW_SECONDS
        diffs = [
            current - previous
            for previous, current in zip(sample_times, sample_times[1:])
            if current > previous
        ]
        if not diffs:
            return SHOT_LOCAL_WINDOW_SECONDS
        return float(np.median(diffs))

    @staticmethod
    def _score_crop_safety(
        crop_center_x: int,
        face_left: int,
        face_right: int,
        crop_width: int,
    ) -> float:
        """Score how safely a face sits inside the intended crop."""
        if crop_center_x < 0 or face_right <= face_left or crop_width <= 0:
            return 0.0

        crop_half = crop_width / 2.0
        crop_left = crop_center_x - crop_half
        crop_right = crop_center_x + crop_half
        margin_left = face_left - crop_left
        margin_right = crop_right - face_right

        overflow = min(margin_left, margin_right)
        containment = 1.0 if overflow >= 0 else max(0.0, 1.0 + (overflow / max(crop_width * 0.22, 1.0)))
        centeredness = max(0.0, 1.0 - abs(((face_left + face_right) / 2.0) - crop_center_x) / max(crop_width * 0.30, 1.0))
        face_width = max(1.0, float(face_right - face_left))
        edge_buffer = max(0.0, min(margin_left, margin_right) / max(face_width * 0.60, 1.0))
        edge_buffer = min(edge_buffer, 1.0)

        return (0.48 * containment) + (0.36 * centeredness) + (0.16 * edge_buffer)

    def _build_sample_slot_scores(
        self,
        analysis: ClipAnalysis,
    ) -> List[Dict[int, Dict[str, float | bool]]]:
        """Score each speaker slot at each analysis sample using a short local window."""
        if not analysis.sample_times or not analysis.slots:
            return []

        half_window = max(
            self._estimate_sample_step(analysis.sample_times) * 0.75,
            SHOT_LOCAL_WINDOW_SECONDS / 2.0,
        )
        sample_scores: List[Dict[int, Dict[str, float | bool]]] = []

        for sample_index, sample_time in enumerate(analysis.sample_times):
            window_start = max(analysis.start, sample_time - half_window)
            window_end = min(analysis.end, sample_time + half_window)
            slot_candidates = []

            for slot in analysis.slots:
                summary = self._summarize_slot(analysis, slot, window_start, window_end)
                if summary is None:
                    continue
                slot_candidates.append((slot, summary))

            if not slot_candidates:
                sample_scores.append({})
                continue

            self._score_summaries([summary for _, summary in slot_candidates], analysis.input_width)
            sample_has_speech = self._window_has_speech(analysis.speech_words, window_start, window_end)
            local_max_motion = max(summary.motion for _, summary in slot_candidates)
            local_max_sync = max(summary.sync for _, summary in slot_candidates)
            audio_level = analysis.audio_levels[sample_index] if sample_index < len(analysis.audio_levels) else 0.0

            scored_slots: Dict[int, Dict[str, float | bool]] = {}
            for slot, summary in slot_candidates:
                safety = self._score_crop_safety(
                    crop_center_x=slot.crop_center_x,
                    face_left=summary.face_left,
                    face_right=summary.face_right,
                    crop_width=analysis.crop_width,
                )
                motion_score = summary.motion / local_max_motion if local_max_motion > 0 else 0.0
                sync_score = summary.sync / local_max_sync if local_max_sync > 0 else 0.0
                av_score = (0.55 * sync_score) + (0.45 * motion_score)
                emission = summary.score + (0.42 * safety) + (0.18 * audio_level * av_score)

                if safety < SHOT_SAFETY_THRESHOLD:
                    emission -= SHOT_UNSAFE_CROP_PENALTY
                if sample_has_speech and summary.visibility < 0.45:
                    emission -= 0.18

                scored_slots[slot.slot_id] = {
                    "score": float(emission),
                    "safety": float(safety),
                    "visible": bool(summary.visibility >= 0.22),
                    "safe": bool(safety >= SHOT_SAFETY_THRESHOLD),
                }

            sample_scores.append(scored_slots)

        return sample_scores

    def _choose_slot_timeline(
        self,
        analysis: ClipAnalysis,
        sample_scores: List[Dict[int, Dict[str, float | bool]]],
    ) -> List[int]:
        """Select the best slot at each sample using dynamic programming."""
        if not analysis.slots or not sample_scores:
            return []

        slot_ids = [slot.slot_id for slot in analysis.slots]
        sample_count = len(sample_scores)
        dp = [{slot_id: float("-inf") for slot_id in slot_ids} for _ in range(sample_count)]
        backpointer = [{slot_id: slot_id for slot_id in slot_ids} for _ in range(sample_count)]

        def emission_for(sample_index: int, slot_id: int) -> float:
            entry = sample_scores[sample_index].get(slot_id)
            if entry is not None:
                return float(entry["score"])

            neighbor_visible = (
                (sample_index > 0 and slot_id in sample_scores[sample_index - 1])
                or (sample_index + 1 < sample_count and slot_id in sample_scores[sample_index + 1])
            )
            return -0.20 if neighbor_visible else -SHOT_UNSEEN_SAMPLE_PENALTY

        for slot_id in slot_ids:
            dp[0][slot_id] = emission_for(0, slot_id)

        for sample_index in range(1, sample_count):
            for slot_id in slot_ids:
                emission = emission_for(sample_index, slot_id)
                best_previous_score = float("-inf")
                best_previous_slot = slot_id

                for previous_slot_id in slot_ids:
                    transition_score = 0.10 if previous_slot_id == slot_id else -SHOT_SWITCH_PENALTY
                    if previous_slot_id != slot_id:
                        current_entry = sample_scores[sample_index].get(slot_id)
                        previous_entry = sample_scores[sample_index].get(previous_slot_id)
                        current_safe = bool(current_entry["safe"]) if current_entry is not None else False
                        previous_safe = bool(previous_entry["safe"]) if previous_entry is not None else False
                        if current_safe and not previous_safe:
                            transition_score += 0.08

                    candidate_score = dp[sample_index - 1][previous_slot_id] + transition_score
                    if candidate_score > best_previous_score:
                        best_previous_score = candidate_score
                        best_previous_slot = previous_slot_id

                dp[sample_index][slot_id] = emission + best_previous_score
                backpointer[sample_index][slot_id] = best_previous_slot

        final_slot_id = max(slot_ids, key=lambda slot_id: dp[-1][slot_id])
        chosen_slots = [final_slot_id]
        for sample_index in range(sample_count - 1, 0, -1):
            final_slot_id = backpointer[sample_index][final_slot_id]
            chosen_slots.append(final_slot_id)
        chosen_slots.reverse()
        return chosen_slots

    @staticmethod
    def _average_slot_score(
        sample_scores: List[Dict[int, Dict[str, float | bool]]],
        slot_id: int,
        start_index: int,
        end_index: int,
    ) -> float:
        """Average one slot's score over a sample range."""
        values = []
        for sample_index in range(start_index, end_index):
            entry = sample_scores[sample_index].get(slot_id)
            values.append(float(entry["score"]) if entry is not None else -SHOT_UNSEEN_SAMPLE_PENALTY)
        return float(np.mean(values)) if values else float("-inf")

    def _repair_slot_timeline(
        self,
        analysis: ClipAnalysis,
        sample_scores: List[Dict[int, Dict[str, float | bool]]],
        chosen_slots: List[int],
    ) -> List[int]:
        """Repair obviously bad timeline choices and remove flickery short runs."""
        if not chosen_slots:
            return chosen_slots

        repaired = list(chosen_slots)
        slot_ids = [slot.slot_id for slot in analysis.slots]

        for sample_index, chosen_slot_id in enumerate(repaired):
            scored_slots = sample_scores[sample_index]
            if not scored_slots:
                continue

            chosen_entry = scored_slots.get(chosen_slot_id)
            chosen_score = float(chosen_entry["score"]) if chosen_entry is not None else -SHOT_UNSEEN_SAMPLE_PENALTY
            chosen_safe = bool(chosen_entry["safe"]) if chosen_entry is not None else False
            best_slot_id, best_entry = max(
                scored_slots.items(),
                key=lambda item: float(item[1]["score"]),
            )

            if best_slot_id == chosen_slot_id:
                continue

            best_score = float(best_entry["score"])
            best_safe = bool(best_entry["safe"])
            if best_safe and (
                (not chosen_safe and best_score >= chosen_score + 0.08)
                or best_score >= chosen_score + SHOT_TIMELINE_REPAIR_MARGIN
            ):
                repaired[sample_index] = best_slot_id

        sample_step = max(0.001, self._estimate_sample_step(analysis.sample_times))
        minimum_run_samples = max(2, int(round(SHOT_MIN_RUN_SECONDS / sample_step)))

        changed = True
        while changed and len(repaired) > 1:
            changed = False
            run_start = 0
            while run_start < len(repaired):
                run_end = run_start + 1
                while run_end < len(repaired) and repaired[run_end] == repaired[run_start]:
                    run_end += 1

                if (run_end - run_start) < minimum_run_samples:
                    previous_slot_id = repaired[run_start - 1] if run_start > 0 else None
                    next_slot_id = repaired[run_end] if run_end < len(repaired) else None
                    replacement_slot_id = None

                    if previous_slot_id is not None and previous_slot_id == next_slot_id:
                        replacement_slot_id = previous_slot_id
                    else:
                        candidate_slot_ids = [slot_id for slot_id in (previous_slot_id, next_slot_id) if slot_id is not None]
                        if candidate_slot_ids:
                            replacement_slot_id = max(
                                candidate_slot_ids,
                                key=lambda slot_id: self._average_slot_score(sample_scores, slot_id, run_start, run_end),
                            )

                    if replacement_slot_id is not None:
                        for sample_index in range(run_start, run_end):
                            repaired[sample_index] = replacement_slot_id
                        changed = True
                        break

                run_start = run_end

        return repaired

    def _build_timeline_shot_plan(
        self,
        analysis: ClipAnalysis,
        sample_scores: List[Dict[int, Dict[str, float | bool]]],
        chosen_slots: List[int],
    ) -> List[ShotPlanSegment]:
        """Convert a per-sample slot timeline into renderable shot segments."""
        if not analysis.sample_times or not chosen_slots:
            return []

        boundaries = []
        for sample_index, sample_time in enumerate(analysis.sample_times):
            segment_start = analysis.start if sample_index == 0 else (analysis.sample_times[sample_index - 1] + sample_time) / 2.0
            segment_end = analysis.end if sample_index == len(analysis.sample_times) - 1 else (sample_time + analysis.sample_times[sample_index + 1]) / 2.0
            boundaries.append((segment_start, segment_end))

        shot_plan: List[ShotPlanSegment] = []
        run_start = 0
        while run_start < len(chosen_slots):
            run_end = run_start + 1
            while run_end < len(chosen_slots) and chosen_slots[run_end] == chosen_slots[run_start]:
                run_end += 1

            slot_id = chosen_slots[run_start]
            preset = analysis.presets.get(f"slot:{slot_id}")
            if preset is None:
                slot = next((candidate for candidate in analysis.slots if candidate.slot_id == slot_id), None)
                preset = self._fallback_preset(slot.crop_center_x if slot is not None else -1)

            confidence_values = []
            for sample_index in range(run_start, run_end):
                entry = sample_scores[sample_index].get(slot_id)
                if entry is not None:
                    confidence_values.append(float(entry["score"]))

            confidence = float(np.mean(confidence_values)) if confidence_values else 0.0
            shot_plan.append(
                ShotPlanSegment(
                    start=boundaries[run_start][0],
                    end=boundaries[run_end - 1][1],
                    preset=preset,
                    confidence=confidence,
                )
            )
            run_start = run_end

        return shot_plan

    def _build_window_shot_plan(self, analysis: ClipAnalysis) -> List[ShotPlanSegment]:
        """Fallback planner using coarse windows when sample-level analysis is unavailable."""
        shot_plan: List[ShotPlanSegment] = []
        window_start = analysis.start
        while window_start < analysis.end:
            window_end = min(analysis.end, window_start + SHOT_WINDOW_SECONDS)
            previous_segment = shot_plan[-1] if shot_plan else None
            segment = self._choose_window_preset(
                analysis=analysis,
                window_start=window_start,
                window_end=window_end,
                previous_segment=previous_segment,
            )
            if shot_plan and shot_plan[-1].preset.shot_id == segment.preset.shot_id:
                shot_plan[-1].end = segment.end
                shot_plan[-1].confidence = max(shot_plan[-1].confidence, segment.confidence)
            else:
                shot_plan.append(segment)
            window_start = window_end

        return shot_plan

    def _choose_window_preset(
        self,
        analysis: ClipAnalysis,
        window_start: float,
        window_end: float,
        previous_segment: Optional[ShotPlanSegment] = None,
    ) -> ShotPlanSegment:
        """Select one allowed shot preset for a short window."""
        hint_center = previous_segment.preset.crop_center_x if previous_segment is not None else -1
        slot_candidates = []
        for slot in analysis.slots:
            summary = self._summarize_slot(analysis, slot, window_start, window_end)
            if summary is None:
                continue
            slot_candidates.append((slot, summary))

        if not slot_candidates:
            if previous_segment is not None:
                return ShotPlanSegment(window_start, window_end, previous_segment.preset, previous_segment.confidence)
            dominant = analysis.presets.get(analysis.dominant_preset_id)
            if dominant is None:
                return ShotPlanSegment(window_start, window_end, self._fallback_preset(), 0.0)
            return ShotPlanSegment(window_start, window_end, dominant, 0.0)

        self._score_summaries([summary for _, summary in slot_candidates], analysis.input_width, hint_center=hint_center)
        ranked = sorted(slot_candidates, key=lambda item: item[1].score, reverse=True)
        best_slot, best_summary = ranked[0]
        second_slot = None
        second_summary = None
        if len(ranked) > 1:
            second_slot, second_summary = ranked[1]

        previous_slot_summary = None
        if previous_segment is not None and previous_segment.preset.slot_ids:
            previous_slot_ids = set(previous_segment.preset.slot_ids)
            for slot, summary in ranked:
                if slot.slot_id in previous_slot_ids:
                    previous_slot_summary = summary
                    break
        else:
            previous_slot_ids = set()

        window_has_speech = self._window_has_speech(analysis.speech_words, window_start, window_end)
        if not window_has_speech:
            if previous_segment is not None:
                return ShotPlanSegment(window_start, window_end, previous_segment.preset, previous_segment.confidence)

        if previous_segment is not None and (window_start - previous_segment.start) < SHOT_MIN_HOLD_SECONDS:
            previous_score = previous_slot_summary.score if previous_slot_summary is not None else 0.0
            if previous_score + SHOT_SWITCH_SCORE_GAP >= best_summary.score:
                return ShotPlanSegment(window_start, window_end, previous_segment.preset, max(previous_segment.confidence, previous_score))

        if previous_segment is not None and previous_slot_summary is not None:
            if previous_slot_summary.score >= best_summary.score - SHOT_SWITCH_SCORE_GAP:
                return ShotPlanSegment(window_start, window_end, previous_segment.preset, previous_slot_summary.score)

        if best_summary.score < SHOT_LOW_CONFIDENCE_THRESHOLD:
            if previous_segment is not None:
                return ShotPlanSegment(window_start, window_end, previous_segment.preset, previous_segment.confidence)
            dominant = analysis.presets.get(analysis.dominant_preset_id)
            if dominant is not None:
                return ShotPlanSegment(window_start, window_end, dominant, best_summary.score)
            return ShotPlanSegment(window_start, window_end, self._fallback_preset(), best_summary.score)

        if second_slot is not None and second_summary is not None:
            ambiguous = (best_summary.score - second_summary.score) < SHOT_SWITCH_SCORE_GAP
            if ambiguous:
                if previous_segment is not None and previous_slot_ids.intersection({best_slot.slot_id, second_slot.slot_id}):
                    return ShotPlanSegment(window_start, window_end, previous_segment.preset, max(best_summary.score, previous_segment.confidence))

                if self.allow_multi_speaker_shots and not window_has_speech:
                    pair_key = tuple(sorted((best_slot.slot_id, second_slot.slot_id)))
                    pair_preset = analysis.presets.get(f"pair:{pair_key[0]}:{pair_key[1]}")
                    if pair_preset is not None and second_summary.score >= (SHOT_LOW_CONFIDENCE_THRESHOLD * 0.7):
                        return ShotPlanSegment(
                            window_start,
                            window_end,
                            pair_preset,
                            (best_summary.score + second_summary.score) / 2,
                        )

                    wide_preset = analysis.presets.get("wide")
                    if wide_preset is not None and second_summary.score >= (SHOT_LOW_CONFIDENCE_THRESHOLD * 0.85):
                        return ShotPlanSegment(
                            window_start,
                            window_end,
                            wide_preset,
                            (best_summary.score + second_summary.score) / 2,
                        )

        best_preset = analysis.presets.get(f"slot:{best_slot.slot_id}")
        if best_preset is None:
            best_preset = self._fallback_preset(best_slot.crop_center_x)
        return ShotPlanSegment(window_start, window_end, best_preset, best_summary.score)

    def _build_shot_plan(self, analysis: Optional[ClipAnalysis]) -> List[ShotPlanSegment]:
        """Create a turn-based shot sequence for the full clip."""
        if analysis is None:
            return []

        if not analysis.slots:
            return [
                ShotPlanSegment(
                    start=analysis.start,
                    end=analysis.end,
                    preset=self._fallback_preset(),
                    confidence=0.0,
                )
            ]

        sample_scores = self._build_sample_slot_scores(analysis)
        chosen_slots = self._choose_slot_timeline(analysis, sample_scores)
        repaired_slots = self._repair_slot_timeline(analysis, sample_scores, chosen_slots)
        shot_plan = self._build_timeline_shot_plan(analysis, sample_scores, repaired_slots)
        if shot_plan:
            return shot_plan

        return self._build_window_shot_plan(analysis)

    @staticmethod
    def _merge_render_segments(segments: List[tuple[float, float, int]]) -> List[tuple[float, float, int]]:
        """Merge adjacent render segments that use the same crop center."""
        merged: List[tuple[float, float, int]] = []
        for start, end, center in segments:
            if end <= start:
                continue
            if merged and merged[-1][2] == center and abs(merged[-1][1] - start) < 1e-3:
                previous_start, _, previous_center = merged[-1]
                merged[-1] = (previous_start, end, previous_center)
            else:
                merged.append((start, end, center))

        if len(merged) >= 2 and (merged[-1][1] - merged[-1][0]) < MIN_RENDER_SEGMENT_SECONDS:
            previous_start, previous_end, previous_center = merged[-2]
            _, last_end, _ = merged[-1]
            merged[-2] = (previous_start, last_end, previous_center)
            merged.pop()

        return merged

    def _build_render_segments(
        self,
        base_segments: List[tuple[float, float]],
        shot_plan: List[ShotPlanSegment],
    ) -> List[tuple[float, float, int]]:
        """Intersect jump-cut keeps with the shot plan used for framing."""
        if not base_segments:
            return []

        if not shot_plan:
            return [(start, end, -1) for start, end in base_segments if end > start]

        render_segments = []
        default_center = shot_plan[-1].preset.crop_center_x if shot_plan else -1
        for base_start, base_end in base_segments:
            matched = False
            for shot in shot_plan:
                overlap_start = max(base_start, shot.start)
                overlap_end = min(base_end, shot.end)
                if overlap_end <= overlap_start:
                    continue
                matched = True
                render_segments.append((overlap_start, overlap_end, shot.preset.crop_center_x))
            if not matched:
                render_segments.append((base_start, base_end, default_center))

        return self._merge_render_segments(render_segments)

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

    def _render_segment_plan(
        self,
        video_path: Path,
        segments: List[tuple[float, float, int]],
        output_path: Path,
        vertical: bool,
        input_width: int,
        input_height: int,
    ):
        """Render an ordered sequence of trimmed segments and crop presets."""
        if not ffmpeg:
            raise ImportError("ffmpeg-python is required")

        input_stream = ffmpeg.input(str(video_path))
        vid_streams = []
        aud_streams = []
        
        if vertical:
            crop_width = int(input_height * 9 / 16)
        
        for s, e, target_x in segments:
            v = input_stream.video.trim(start=s, end=e).setpts('PTS-STARTPTS')
            
            if vertical:
                if target_x == -1 or input_width <= 0 or input_height <= 0 or crop_width <= 0:
                    # Default center crop when analysis is unavailable.
                    v = v.filter('crop', w='ih*(9/16)', h='ih', x='(iw-ow)/2')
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
        
        print(f"Rendering segmented clip to {output_path.name}...")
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

        clip_speech_words = self._extract_speech_words(transcript, start, end) if transcript else None
        analysis = self._analyze_clip(video_path, start, end, speech_words=clip_speech_words) if vertical else None
        shot_plan = self._build_shot_plan(analysis) if vertical else []
        input_width = analysis.input_width if analysis is not None else -1
        input_height = analysis.input_height if analysis is not None else -1

        base_segments = (
            self.process_transcript_for_cuts(transcript, start, end)
            if transcript else [(start, end)]
        )
        render_segments = (
            self._build_render_segments(base_segments, shot_plan)
            if vertical else [(segment_start, segment_end, -1) for segment_start, segment_end in base_segments]
        )

        try:
            base_output_path = output_path
            if add_captions and transcript:
                base_output_path = self.output_dir / f"temp_base_{safe_name}.mp4"

            self._render_segment_plan(
                video_path=video_path,
                segments=render_segments,
                output_path=base_output_path,
                vertical=vertical,
                input_width=input_width,
                input_height=input_height,
            )

            if add_captions and transcript:
                print(f"Applying captions to {output_name}...")
                final_output = self.captioner.apply_captions(
                    str(base_output_path), transcript['segments'],
                    start, end, str(output_path),
                    jump_cut_segments=base_segments,
                )
                if base_output_path.exists():
                    os.remove(base_output_path)
                return final_output

            return str(output_path)
        except Exception as e:
            print(f"Segmented render failed: {e}. Falling back to standard clip.")

        # OPTION B: Standard Clip (No jump cuts or fallback)
        cmd = [
            'ffmpeg', '-y', '-i', str(video_path),
            '-ss', str(start), '-t', str(duration),
        ]

        if vertical:
            target_x = -1
            if analysis is not None:
                dominant_preset = analysis.presets.get(analysis.dominant_preset_id)
                if dominant_preset is not None:
                    target_x = dominant_preset.crop_center_x
                    input_width = analysis.input_width
                    input_height = analysis.input_height
            if input_height <= 0:
                target_x, input_width, input_height = self._get_crop_center(
                    video_path,
                    start,
                    start + duration,
                    speech_words=clip_speech_words,
                )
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
            raw_workers = get_env("YTSAI_CLIP_WORKERS")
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
    output_dir: str = str(OUTPUT_DIR),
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
