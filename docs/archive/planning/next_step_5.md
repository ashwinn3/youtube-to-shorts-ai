# Tech Spec: Performance Optimization

**Goal**: Drastically reduce end-to-end processing time (target: <5 mins for 1 hour of content).

## 1. Transcription Acceleration
- **Bottleneck**: Original `openai-whisper` is slow on CPU.
- **Solution**: Switch to `faster-whisper` (CTranslate2 implementation).
  - **Benefits**: 4x-10x speedup with similar accuracy.
  - **Support**: Works well on CPU (INT8 quantization) and GPU (CUDA/CTranslate2).
- **Mac specifics**: Ensure MPS (Metal Performance Shaders) is utilized if using PyTorch-based models, or optimized CPU execution for CTranslate2.

## 2. Parallel Pipeline
- **Bottleneck**: Sequential `Download -> Transcribe -> Analyze`.
- **Solution**: Async/Threaded architecture.
  - While **Video A** is transcribing, **Video B** should be downloading.
  - Implement a `PipelineManager` with queues: `DownloadQueue`, `TranscribeQueue`, `AnalysisQueue`.

## 3. Algorithm Optimizations
- **Silence Skipping**: Pre-process audio to remove silence > 1s before sending to Whisper (reduces compute load).
- **Lower Resolution Analysis**:
  - Run `face_recognition` on small frames (e.g., 360p) instead of full 1080p/4k, then map coordinates back to high-res for final crop.
  - Downsample audio to 16kHz immediately (Whisper native rate).

## 4. Implementation Priorities
1. **Immediate**: Swap `transcriber.py` to use `faster-whisper` with `int8` quantization.
2. **secondary**: Implement `concurrent.futures.ThreadPoolExecutor` in `main.py` for batch operations.

## Dependencies
- `faster-whisper`
- `ctranslate2`
