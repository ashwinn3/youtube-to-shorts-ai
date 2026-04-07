# Tech Spec: TikTok-Style Captions

**Goal**: Overlay high-energy, word-by-word "karaoke" style captions to maximize engagement.

## 1. Design Requirements
- **Font**: Bold, sans-serif (e.g., 'The Bold Font', 'Montserrat').
- **Position**: Center or center-bottom (avoid TikTok UI elements).
- **Style**:
  - **Highlight**: Current word is bright (e.g., Yellow/Green).
  - **Shadow/Stroke**: Thick black outline for readability on any background.
  - **Animation**: Subtle pop/scale effect on the active word (optional for MVP).

## 2. Technical Approach
- **Tools**: `ffmpeg` (ass, drawtext), `moviepy`.
- **Data Source**: Whisper word-level timestamps (`start`, `end`, `word`).

### Option A: FFmpeg `drawtext` (Simpler)
- Construct a complex filter chain.
- For each word, define a `drawtext` filter with `enable='between(t,start,end)'`.
- **Pros**: Pure FFmpeg, fast.
- **Cons**: Complex command string limits, harder to do fancy animations.

### Option B: ASS Subtitles (Recommended)
- Generate an `.ass` (Advanced Substation Alpha) file.
- **Structure**:
  - Define styles (Font, Size, Colors).
  - Create events for each "phrase" or word group.
  - Use `\k` tags for karaoke timing or split into separate events for precise coloring.
- **rendering**:
  - `ffmpeg -i input.mp4 -vf "ass=subtitles.ass" output.mp4`

## 3. Implementation Steps
1. **Grouping**: Group words into short phrases (1-3 words) to prevent rapid flashing.
2. **ASS Generation**:
   - Write a Python helper to convert Whisper JSON -> `.ass` format.
   - Define styles: `PrimaryColor=&H00FFFF00` (Yellow), `Outline=3`.
3. **Burn-in**:
   - Run FFmpeg to burn the `.ass` file into the video.

## Dependencies
- `ffmpeg` (must be installed with `--enable-libass` if compiling, usually default in brew).
- Python standard lib (for text processing).
