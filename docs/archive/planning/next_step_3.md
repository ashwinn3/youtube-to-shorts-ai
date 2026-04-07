# Tech Spec: Whisper Model Caching

**Goal**: Eliminate redundant model downloads to speed up startup time and enable offline usage.

## 1. Problem
- Standard `whisper.load_model("base")` checks `~/.cache/whisper`.
- If the environment changes (e.g., helper containers, CI/CD) or if the cache is cleared, it redownloads.
- User wants explicit, reliable local caching.

## 2. Solution
- **Custom Download Root**: Explicitly set the download directory to a project-local folder (e.g., `./models/`).
- **Load Logic**:
  1. Check `./models/` for the specific model file (e.g., `medium.pt`).
  2. If found -> Load directly.
  3. If missing -> Download to `./models/` then load.

## 3. Implementation Steps

### 3.1 Update `transcriber.py`
- Modify `load_model` call:
  ```python
  import whisper
  import os
  
  MODEL_DIR = os.path.join(os.getcwd(), "models")
  os.makedirs(MODEL_DIR, exist_ok=True)
  
  model = whisper.load_model("medium", download_root=MODEL_DIR)
  ```

### 3.2 Git Ignore
- Add `models/` to `.gitignore` to avoid committing large binary files.

### 3.3 Optional: Pre-download Script
- Create a `setup.py` or `scripts/download_models.py` to fetch models during setup, preventing runtime delays.

## Dependencies
- `openai-whisper` (built-in support for `download_root`).
