# Implementation Plan: Quran Audio Forced Aligner & Interactive Timestamp Studio

## Project Overview
A production-ready local web application (FastAPI backend + interactive WaveSurfer.js player frontend) to process Quran recitation audio files (up to 3+ hours long), allow interactive/waveform playback splitting into manageable parts, and automatically extract Ayah-level and Word-by-Word start/end timestamps into a canonical JSON file.

Runs cross-platform on:
- Apple Mac mini M4 (16 GB Unified Memory, macOS ARM64, MPS)
- Arch Linux / CachyOS Laptop (24 GB RAM, x86_64, CPU / CUDA)

---

## Architecture & Components

```
recitation_proccessor/
├── pyproject.toml              # Python 3.11 environment with FastAPI, uvicorn, torch, silero-vad, stable-ts, rapidfuzz
├── setup.sh                    # Cross-platform environment setup (uv / venv, ffmpeg check)
├── run.sh                      # One-command server launcher
├── plan.MD                     # Implementation plan and status tracking
├── README.md                   # Comprehensive documentation & walkthrough
├── data/
│   └── quran_uthmani_cache.json # Pre-cached / on-demand canonical Uthmani Quran text for all 114 Surahs
├── backend/
│   ├── __init__.py
│   ├── main.py                 # FastAPI server (upload, split points, SSE progress, alignment jobs, export)
│   ├── device.py               # Hardware auto-detection (CUDA / Apple Silicon MPS / CPU)
│   ├── quran_data.py           # Canonical text fetching, caching, and Arabic text normalization (stripping Tashkeel)
│   ├── audio_utils.py          # FFmpeg 16kHz mono PCM conversion, duration extraction, part slicing, silence suggestion
│   └── pipeline.py             # 4-stage pipeline: Silero VAD, Tarteel Whisper HF model, Stable-ts alignment, Word reconciliation
└── frontend/
    ├── package.json            # Vite + TypeScript + WaveSurfer.js 7.x build system
    ├── tsconfig.json           # Strict TypeScript configuration
    ├── vite.config.ts          # Vite build configuration (outputs to dist/)
    ├── index.html              # Responsive Tailwind UI + WaveSurfer.js waveform + parts table + verification player
    ├── style.css               # Arabic typography (Amiri / Scheherazade New) & karaoke highlight animations
    └── src/
        ├── types/              # Strong typing for Ayahs, Words, Preamble (Isti'adha/Basmala), and SSE events
        ├── services/           # Typed API client and WaveSurfer timeline controller
        ├── components/         # Synchronized karaoke player & preamble banner
        └── main.ts             # Application controller & state orchestration
```

---

## Implementation Status & Verification Checklist

### Phase 1: Environment Setup & Project Foundation
- [x] Initialize Python 3.11 virtual environment via `uv venv --python 3.11 .venv`.
- [x] Configure `pyproject.toml` with pinned dependencies (`fastapi`, `uvicorn`, `torch`, `torchaudio`, `transformers`, `accelerate`, `stable-ts`, `silero-vad`, `rapidfuzz`, `requests`, `python-multipart`, `scipy`, `soundfile`).
- [x] Create `setup.sh` and `run.sh` with platform detection (macOS brew vs Arch/Debian pacman/apt) and ffmpeg checks.

### Phase 2: Data Layer (Quran Uthmani Canonical Text)
- [x] Implement `backend/quran_data.py`:
  - Fetch Surah data from Al-Quran Cloud (`https://api.alquran.cloud/v1/surah/{number}/quran-uthmani`).
  - Cache to `data/quran_uthmani_cache.json` for offline, zero-network repeated runs.
  - Provide Arabic text normalization: strip diacritics/tashkeel (harakat, tatweel, dagger alif, waslah, maddah) and BOM marks for Levenshtein comparison.
  - Retain full canonical Uthmani text with Tashkeel for output.
  - Provide list of all 114 Surahs metadata (number, name Arabic, name English, total Ayahs).

### Phase 3: Hardware & Audio Utilities
- [x] Implement `backend/device.py`:
  - Detect CUDA (`cuda`, float16), Apple Silicon MPS (`mps`, float32), CPU (`cpu`, float32).
- [x] Implement `backend/audio_utils.py`:
  - Check FFmpeg existence on PATH.
  - Audio normalization: `ffmpeg -y -i <input> -ac 1 -ar 16000 -acodec pcm_s16le <output.wav>`.
  - Get precise audio duration using `ffprobe` / soundfile.
  - Auto-suggest split points at natural silences (via ffmpeg silencedetect or VAD silence energy).
  - Slice audio into parts at specified split points, tracking `part_offset_sec` and `part_global_offset_ms`.

### Phase 4: Core 4-Stage AI Pipeline
- [x] Implement `backend/pipeline.py`:
  - **Stage 1**: Audio normalization & part slicing.
  - **Stage 2**: Silero VAD speech chunking (sampling_rate=16000, threshold=0.5, min_silence=450ms, speech_pad=100ms) producing 2s–25s speech chunks.
  - **Stage 3**: Ayah Identification via `tarteel-ai/whisper-base-ar-quran` wrapped in `stable-ts`:
    - Transcribe chunks, filter Isti'adha & Basmala.
    - Match chunks to expected canonical Ayah text with fuzzy matching (Rapidfuzz / SequenceMatcher).
    - Handle mid-ayah waqf (accumulate breath chunks until similarity >= 0.65 or end-word match).
    - Repetition / Tikrar recovery with sliding window `[current - 1 : current + 3]`.
    - Compute global `ayah_start_ms` and `ayah_end_ms`.
  - **Stage 4**: Word-by-Word Forced Alignment & Reconciliation:
    - Run `model.align(ayah_audio, canonical_uthmani_text, language="ar")`.
    - Reconcile word segments: guarantee 1:1 match with `canonical_uthmani_text.split()`.
      - If detected > expected: merge adjacent segments with smallest gap.
      - If detected < expected: split longest segment into halves.
    - Reverb/Room decay end-trim for trailing silence.

### Phase 5: FastAPI Backend & Real-Time SSE
- [x] Implement `backend/main.py`:
  - `/api/surahs`: List 114 Surahs with names and Ayah counts.
  - `/api/upload`: Audio upload, convert to normalized 16kHz WAV, return duration & metadata.
  - `/api/suggest-splits`: Return proposed split timestamps at long silences.
  - `/api/audio/{job_id}`: Stream audio for WaveSurfer playback.
  - `/api/align`: Start background alignment job (parts or full audio).
  - `/api/progress/{job_id}`: Server-Sent Events (SSE) streaming real-time stage, part, and Ayah progress.
  - `/api/result/{job_id}`: Retrieve final JSON structure matching the required schema.
  - `/api/export/{job_id}`: Direct download of `surah_{number}_timestamps.json`.

### Phase 6: Interactive WaveSurfer Frontend (TypeScript + Vite)
- [x] Build `frontend/src/` (TypeScript) with Vite build system:
  - Step 1: Upload audio + Surah selector with Arabic typography.
  - Step 2: Split confirmation modal ("Audio is [HH:MM:SS] long. Would you like to split it...").
  - Step 3: Interactive WaveSurfer player:
    - Waveform visualizer, seekbar, play/pause, speed controls (0.75x–2x), skip +/- 5s, zoom.
    - "✂️ Add Split Point" (hotkey 'S' or Space+M), draggable markers.
    - Parts table with start, end, duration, preview first/last 3s, optional Ayah range hints.
    - "Auto-Suggest Split Points at Long Silences" button.
  - Step 4: Real-time progress bar + Live Karaoke Verification Player:
    - Word-by-word active highlighting synchronized with playback.
    - Click-to-seek on any word or Ayah.
    - Download JSON output button.

### Phase 7: Verification & Testing
- [x] Verified Python 3.11 virtual environment & dependencies.
- [x] Verified canonical Uthmani dataset fetching and local cache.
- [x] Verified audio normalization and part slicing with sample audio.
- [x] Verified word count reconciliation algorithm across 4 test cases.
- [x] Verified all FastAPI endpoints via test client (`/api/health`, `/api/surahs`, `/api/upload`, `/api/audio/{id}`, `/api/suggest-splits`, `/`).
- [x] Validated JSON output schema compliance.
- [x] Configured Cloudflare Tunnel (`cloudflared`) to expose the application to the internet.
