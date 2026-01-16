# Bump of Knowledge (BoK) - Viral Clip Generator

> **Goal**: Automatically find and extract the most viral-worthy 1-minute clips from podcasts and interviews, ready for TikTok/Reels.

---

## Overview

A Python-based pipeline that:
1. **Discovers** interesting video content from YouTube
2. **Transcribes** with accurate timestamps
3. **Analyzes** to find "alpha" moments (high-value, viral-worthy segments)
4. **Clips** into vertical short-form video format
5. **Outputs** ready-to-post videos with context summaries

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────────┐
│  Discovery  │───▶│  Transcript  │───▶│ Alpha Finder│───▶│   Clipper   │───▶│    Output    │
│   Module    │    │    Module    │    │    (LLM)    │    │   (FFmpeg)  │    │   + Summary  │
└─────────────┘    └──────────────┘    └─────────────┘    └─────────────┘    └──────────────┘
```

---

## Phase 1: MVP (Core Pipeline)

#### 1.1 Video Input (Manual Start)
- Accept YouTube URL as input (skip auto-discovery for MVP)
- Use `yt-dlp` to download video
- Store in `./downloads/`

```bash
pip install yt-dlp
```

#### 1.2 Transcription
- Use OpenAI Whisper (local or API) for transcription
- Output: JSON with text + word-level timestamps

```bash
pip install openai-whisper  # Local model
# OR use OpenAI API for faster processing
```

#### 1.3 Alpha Finder (The Secret Sauce)
- Send transcript to LLM (GPT-4 or Claude)
- Prompt engineering to identify:
  - **Contrarian takes** - opinions that go against mainstream
  - **"Aha" moments** - insights that make you stop and think
  - **Emotional peaks** - passion, humor, controversy
  - **Quotable lines** - concise, memorable statements
  - **Prediction/alpha** - unique market/tech/life insights

**Output**: JSON with ranked clips, each containing:
```json
{
  "start_time": "00:14:32",
  "end_time": "00:15:45",
  "hook": "Opening line that grabs attention",
  "summary": "Why this is viral-worthy",
  "virality_score": 8.5,
  "tags": ["finance", "contrarian", "prediction"]
}
```

#### 1.4 Video Clipper
- Use `ffmpeg` to extract segments
- Crop to 9:16 aspect ratio (vertical)
- Basic processing: normalize audio, add slight padding

```bash
brew install ffmpeg  # macOS
```

#### 1.5 Output
- Save clips to `./output/[video_name]/`
- Generate `manifest.json` with all metadata
- Create `summary.md` explaining each clip

---

## Phase 2: Polish & Enhance

#### 2.1 Smart Cropping
- Face detection to keep speaker centered
- Handle multi-speaker scenarios

#### 2.2 Captions
- Burn in stylized captions (proven to boost engagement)
- Word-by-word highlighting like trending TikToks

#### 2.3 Batch Processing
- Process multiple videos from a text file of URLs
- Parallel processing for speed

---

## Phase 3: Auto-Discovery

### YouTube Monitoring
- Track specific channels (podcasts, interviews)
- RSS feeds or YouTube Data API
- Filter by keywords, duration, recency

### Social Signals
- Reddit mentions (r/podcasts, topic-specific subs)
- Twitter/X viral clips as discovery signals
- Hacker News discussions

---

## Tech Stack

| Component | Tool | Why |
|-----------|------|-----|
| Download | `yt-dlp` | Best YouTube downloader, actively maintained |
| Transcription | Whisper (OpenAI) | Best accuracy, word-level timestamps |
| Alpha Finder | GPT-4 / Claude | Best reasoning for content analysis |
| Video Processing | `ffmpeg` + `moviepy` | Industry standard, Python bindings |
| Face Detection | `mediapipe` | Fast, accurate, free |
| Captions | Custom + `ffmpeg` | Full styling control |

---

## File Structure

```
bok_project/
├── plan.md              # This file
├── main.py              # Entry point
├── src/
│   ├── __init__.py
│   ├── downloader.py    # yt-dlp wrapper
│   ├── transcriber.py   # Whisper integration
│   ├── alpha_finder.py  # LLM-based clip selection
│   ├── clipper.py       # FFmpeg video processing
│   └── utils.py         # Helpers
├── prompts/
│   └── alpha_finder.txt # LLM prompt templates
├── downloads/           # Raw videos
├── output/              # Final clips
├── requirements.txt
└── .env                 # API keys
```

---

## MVP Implementation Order

1. **`downloader.py`** - Get video from YouTube URL
2. **`transcriber.py`** - Generate timestamped transcript
3. **`alpha_finder.py`** - LLM picks best clips
4. **`clipper.py`** - Extract and format clips
5. **`main.py`** - Wire it all together

---

## Example Usage (Target)

```bash
# Single video
python main.py "https://youtube.com/watch?v=..."

# Batch mode
python main.py --batch urls.txt

# Output
# ./output/terrence_tao_interview/
#   ├── clip_001.mp4
#   ├── clip_002.mp4
#   ├── manifest.json
#   └── summary.md
```

---

## Key Prompts (Alpha Finder)

### System Prompt
```
You are an expert at identifying viral-worthy moments in long-form content.
You understand what makes content spread on TikTok and Instagram Reels:
- Strong hooks in the first 2 seconds
- Contrarian or surprising insights
- Emotional authenticity
- Quotable, shareable moments
- "I need to save this" value

Analyze the transcript and find 3-5 clips (45-90 seconds each) that would 
perform best as short-form content.
```

---

## Success Metrics

- [ ] Can process a 2-hour podcast in < 10 minutes
- [ ] Generates 3-5 clips per video
- [ ] Clips are correctly formatted for vertical (9:16)
- [ ] Captions are readable and well-timed
- [ ] Summary explains why each clip was selected

---

## Next Steps

1. Set up project structure
2. Implement downloader module
3. Implement transcription module
4. Build alpha finder with initial prompts
5. Create clipper with basic vertical crop
6. Test end-to-end with a Terrence Tao interview
7. Iterate on prompts based on output quality

---

## Dependencies

```txt
# requirements.txt
yt-dlp>=2025.1.6
openai>=1.59.0
openai-whisper>=20250625
moviepy>=2.2.1
ffmpeg-python>=0.2.0
python-dotenv>=1.0.1
mediapipe>=0.10.20
```

---

## Notes

- **Phase 1 scope**: Manual URL input → clips output. No auto-discovery yet.
- **API costs**: Whisper API is ~$0.006/min, GPT-4 ~$0.01-0.03 per analysis
- **Local option**: Whisper can run locally (slower but free)
- **Legal**: Only process content you have rights to or for personal use
