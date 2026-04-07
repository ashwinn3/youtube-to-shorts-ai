# Tech Spec: Smart Cropping & Clean Cuts

**Goal**: Ensure the clipper produces vertical videos where the speaker is always in frame and clips do not start/end abruptly.

## 1. Smart Cropping (Face Tracking)
- **Objective**: Dynamically crop 16:9 video to 9:16, keeping the active speaker centered.
- **Tool**: `mediapipe` (Face Detection) or `opencv`.
- **Logic**:
  - Sample frames at 5-10fps.
  - Detect face bounding box.
  - Calculate "center of interest" (COI).
  - Apply smoothing (moving average) to COI to prevent jittery camera movements.
  - Generate an FFmpeg `crop` filter command that pans based on the smoothed COI.

## 2. Sentence Boundary Detection
- **Objective**: Avoid cutting clips in the middle of a sentence.
- **Tool**: `spaCy` or `nltk` (NLP), plus Whisper timestamps.
- **Logic**:
  - Analyze transcript text to find sentence endings (`.`, `?`, `!`).
  - Align these endings with Whisper's word-level timestamps.
  - Adjust clip `start_time` and `end_time` to the nearest sentence boundary.
  - **Fallback**: If a sentence is too long, look for natural pauses (silence > 0.5s) using `pydub` or `ffmpeg` silence detection.

## 3. Implementation Details
- **Input**:
  - `video_path`
  - `transcript_json` (with word timestamps)
- **Process**:
  1. **Refine Timestamps**:
     - `clip_start` -> `nearest_sentence_start`
     - `clip_end` -> `nearest_sentence_end`
  2. **Generate Crop Map**:
     - Run face detection on raw video.
     - Create a list of `(timestamp, x, y)` coordinates for the crop center.
  3. **Render**:
     - Use FFmpeg `sendcmd` or complex filter expressions to animate the crop window.
     - `crop=w=ih*(9/16):h=ih:x='if(eq(t,0), x0, ...)'` (simplified).

## Dependencies
- `mediapipe`
- `numpy`
- `spacy` (optional, for better sentence splitting)
