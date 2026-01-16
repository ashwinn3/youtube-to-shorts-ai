# BoK - Bump of Knowledge

> Automatically extract viral-worthy clips from podcasts and interviews, ready for TikTok/Reels.

## Quick Start

```bash
# 1. Clone and install
cd bok_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Set up API keys
cp .env.example .env
# Edit .env and add your OpenAI API key

# 3. Install FFmpeg (if not already installed)
brew install ffmpeg  # macOS

# 4. Run on a video
python main.py "https://youtube.com/watch?v=..."
```

## Features

- **Download** videos from YouTube via yt-dlp
- **Transcribe** with word-level timestamps using Whisper
- **Analyze** transcript with GPT-4 to find viral-worthy moments
- **Extract** clips in vertical 9:16 format for TikTok/Reels
- **Generate** summary explaining why each clip was selected

## Usage

### Single Video
```bash
python main.py "https://youtube.com/watch?v=VIDEO_ID"
```

### Batch Processing
```bash
# Create urls.txt with one URL per line
python main.py --batch urls.txt
```

### Options
```bash
python main.py "URL" \
  --max-clips 3 \            # Number of clips to extract (default: 5)
  --whisper-model medium \   # tiny/base/small/medium/large (default: base)
  --llm-model gpt-4o \       # OpenAI model (default: gpt-4o)
  --output ./my_output \     # Output directory
  --no-vertical              # Keep original aspect ratio
```

## Output Structure

```
output/
└── video_title/
    ├── clip_001_finance.mp4    # Vertical clips ready for posting
    ├── clip_002_tech.mp4
    ├── manifest.json           # Full metadata
    ├── summary.md              # Human-readable summary
    └── transcript.json         # Full transcript with timestamps
```

## Project Structure

```
bok_project/
├── main.py              # CLI entry point
├── src/
│   ├── downloader.py    # yt-dlp wrapper
│   ├── transcriber.py   # Whisper integration
│   ├── alpha_finder.py  # LLM-based clip selection
│   ├── clipper.py       # FFmpeg video processing
│   └── utils.py         # Helper functions
├── prompts/
│   └── alpha_finder.txt # LLM prompt template
├── downloads/           # Downloaded videos (git-ignored)
├── output/              # Generated clips (git-ignored)
├── requirements.txt
└── .env                 # API keys (git-ignored)
```

## Requirements

- Python 3.10+
- FFmpeg installed and in PATH
- OpenAI API key

## API Costs

- **Whisper API**: ~$0.006/minute of audio
- **GPT-4o**: ~$0.01-0.03 per video analysis
- **Local Whisper**: Free but slower (use `--whisper-model` option)

## Development

### Install dev dependencies
```bash
pip install -r requirements.txt
pip install ruff pytest
```

### Lint
```bash
ruff check .
ruff format .
```

### Test individual modules
```bash
# Test downloader
python -m src.downloader "https://youtube.com/watch?v=..."

# Test transcriber
python -m src.transcriber path/to/video.mp4

# Test alpha finder
python -m src.alpha_finder path/to/transcript.json

# Test clipper
python -m src.clipper path/to/video.mp4 10.5 70.5
```

## License

MIT
