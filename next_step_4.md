# Tech Spec: Alpha Finder Model & Prompt Engineering

**Goal**: Identify the most effective Large Language Model (LLM) and prompt strategy for detecting "viral" moments.

## 1. Model Candidates
- **GPT-4o (OpenAI)**:
  - Pros: High reasoning capability, good at nuance.
  - Cons: Expensive ($5-10/M tokens), slower availability.
- **Claude 3.5 Sonnet (Anthropic)**:
  - Pros: Excellent at "feeling" tone/vibes, larger context window, cheaper than GPT-4.
  - **Verdict**: Strong contender for "creative" tasks like virality detection.
- **Gemini 1.5 Pro (Google)**:
  - Pros: Massive context window (can process entire hour-long podcasts in one go).

## 2. Evaluation Framework
- **Metric**: "Virality Alignment Score" (1-10)
  - Manually rate LLM selections against known viral clips from the same source video.
- **Test Set**: 3 diverse videos (Tech interview, Comedy podcast, Educational monologue).

## 3. Implementation Plan

### 3.1 Abstract LLM Client
- Create a standardized `LLMClient` class in `src/alpha_finder.py`.
- Support hot-swapping providers via `.env` (e.g., `LLM_PROVIDER=claude`).

### 3.2 Context Management
- **Chunking**: For long videos, split transcript into 10-minute overlapping chunks to fit context windows (if not using Gemini).
- **Context injection**: always include metadata (speakers, topic, view count).

### 3.3 Prompt Iteration
- **Role**: "Social Media Manager for a viral marketing agency."
- **Task**: "Find 3 clips that will get >1M views."
- **Output Validation**: Enforce strictly valid JSON returns to avoid pipeline breaks.

## Recommended Action
- Default to **Claude 3.5 Sonnet** for the best balance of "creative reasoning" and cost.
- Implement checking for `ANTHROPIC_API_KEY` in `.env`.
