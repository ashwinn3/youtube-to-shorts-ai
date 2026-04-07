# Tech Spec: Engagement Optimization (Jump Cuts & Filler Removal)

**Goal**: Make clips snappy and engaging by removing filler words ("um", "ah") and dead air (silences), effectively creating "jump cuts" to increase information density.

## 1. Filler Word Removal
- **Objective**: Identify and remove non-content words to speed up pacing.
- **Tool**: Whisper Transcript (Word-level timestamps).
- **Logic**:
  - Define a list of filler words: `["um", "uh", "ah", "hmm", "like"]` (careful with "like").
  - Iterate through the transcript's word list for the target clip.
  - Identify timestamps of filler words.
  - Create a "keep list" of time ranges that specifically *exclude* these filler word durations.

## 2. Silence Removal (Dead Air)
- **Objective**: Shorten pauses between spoken words to maintain high energy.
- **Logic**:
  - Analyze gaps between adjacent words (`word[i].end` to `word[i+1].start`).
  - If `gap > max_silence_duration` (e.g., 0.3s), truncate the gap to a target minimal length (e.g., 0.1s).
  - Modify the "keep list" to reflect these tightened gaps.

## 3. Implementation Details
- **Input**:
  - `video_path` (source clip)
  - `transcript_json` (containing word-level timestamps)
- **Process**:
  1.  **Calculate Segments**:
      - Initialize strictly with the clip's valid logical text ranges.
      - Exclude filler timestamps.
      - Shrink silence gaps.
      - Result: A list of time segments `[(t1, t2), (t3, t4), ...]` to preserve.
  2.  **FFmpeg Assembly**:
      - Use FFmpeg `trim` (video) and `atrim` (audio) for each segment.
      - Reset timestamps (`setpts`, `asetpts`).
      - Concatenate all segments using the `concat` filter.
      - Example flow: `Source -> Split into N parts -> Trim parts -> Concat -> Output`.

## Dependencies
- `ffmpeg-python` (or direct subprocess calls)
- `ffmpeg` (system binary)
