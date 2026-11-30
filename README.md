# Quran Audio Forced Aligner & Interactive Timestamp Studio

A production-ready local web application that takes any custom Quran recitation audio file (up to 3+ hours long) and a Surah Number (1–114), lets the user optionally slice long audio into parts using an interactive waveform audio player timeline, and automatically extracts Ayah-level and Word-by-Word start and end timestamps into a canonical, downloadable JSON file.

---

## Key Highlights & Capabilities

- **Zero-Text Input Required**: Upload audio and pick the Surah (1–114). The backend automatically fetches and caches canonical Uthmani text and word breakdowns from the Alquran Cloud / Tanzil dataset (`data/quran_uthmani_cache.json`).
- **Interactive Playback Splitter**:
  - Automatically checks audio duration and prompts whether to split into parts.
  - Interactive **WaveSurfer.js** waveform timeline: scrub, listen, adjust playback speed (0.75x–2x), skip ±5s, zoom.
  - Slices audio with **"✂️ Add Split Point at Current Playback Time"** (Shortcut: `'S'` or `Space+M`).
  - Draggable split markers with live Parts Schedule table (start, end, duration, preview first/last 3s).
  - **"Auto-Suggest Split Points at Long Silences"** automatically detects reciter waqf pauses at natural intervals.
- **Automated 4-Stage AI Pipeline**:
  - **Stage 1 (FFmpeg Normalization)**: Converts input audio to 16 kHz Mono 16-bit PCM WAV to eliminate MP3 codec delays and variable-bitrate seeking drift.
  - **Stage 2 (Silero VAD)**: Detects natural reciter breath pauses, chunking each part into 2s to 25s segments.
  - **Stage 3 (Tarteel Whisper Quran Model)**: Identifies spoken Ayahs using `tarteel-ai/whisper-base-ar-quran` wrapped in `stable-ts`. Strips diacritics for robust Levenshtein similarity matching while preserving full Uthmani script with Tashkeel. Handles mid-ayah waqf and repetition.
  - **Stage 4 (Stable-TS Forced Alignment & Sacred Word Reconciliation)**: Aligns words with `model.align()`. Mandatory word-count reconciliation guarantees 100% 1-to-1 match with the sacred Uthmani text. Trailing reverb/room decay trimmed via RMS energy threshold.
- **Live Karaoke Verification & JSON Export**:
  - Real-time progress bar streamed via Server-Sent Events (SSE).
  - Synchronized Karaoke player highlights active Ayah and active Word in real time.
  - Click any word or Ayah to seek audio playback.
  - Download final `surah_{number}_timestamps.json` matching the exact specified schema.

---

## Cross-Platform Hardware Auto-Detection

The studio natively detects and adapts to your hardware:

| Machine | Accelerator | Torch Precision |
| :--- | :--- | :--- |
| **Apple Mac mini M4** (16 GB Unified Memory) | Apple Silicon `mps` | `torch.float32` |
| **Arch / CachyOS Linux** (24 GB RAM) | NVIDIA `cuda` (if present) or `cpu` | `torch.float16` (CUDA) / `torch.float32` (CPU) |

---

## Quick Start

### 1. Prerequisites
Ensure `ffmpeg` is installed:
- **Arch / CachyOS Linux**: `sudo pacman -S ffmpeg`
- **macOS**: `brew install ffmpeg`

### 2. Setup (One-time)
Run the automated cross-platform setup script:
```bash
./setup.sh
```
This script will:
1. Verify `ffmpeg` on PATH.
2. Ensure `uv` and Python 3.11 are installed.
3. Create `.venv` with Python 3.11 and install dependencies.
4. Pre-cache canonical Uthmani Quran data for instant offline use.

### 3. Launch Application

#### Option A: Native Desktop App (Tauri)
```bash
./run-desktop.sh
# or
npm run desktop:dev
```
Launches the native standalone desktop application window with automated background backend lifecycle management.

#### Option B: Local Web Server
```bash
./run.sh
```
Open your browser to:
```
http://localhost:8000
```

---

## Desktop Packaging (Linux)

Pre-built Linux packages are available in [Releases](https://github.com/IsmailHosenIsmailJames/recitation-processor/releases):
- **Universal AppImage**: `Quran-Timestamp-Studio-0.1.0-x86_64.AppImage` (runs on Arch, Fedora, Debian, Ubuntu)
- **Fedora / RHEL**: `Quran-Timestamp-Studio-0.1.0-1.x86_64.rpm`
- **Arch Linux / CachyOS**: `quran-timestamp-studio-bin-0.1.0-1-x86_64.pkg.tar.zst`
- **Debian / Ubuntu**: `Quran-Timestamp-Studio-0.1.0-amd64.deb`

To build the installers yourself from source:
```bash
# Build all Linux installers (.rpm, .deb, .AppImage)
npm run build:linux

# Or individual formats:
npm run build:rpm
npm run build:deb
npm run build:appimage
```

### macOS
Run on macOS (requires Xcode Command Line Tools and Rust):
```bash
# Build .app and .dmg for the current Mac architecture
npm run build:mac

# Build Universal Binary (Apple Silicon + Intel)
npm run build:mac:universal

# Or individual formats:
npm run build:dmg
npm run build:app
```

### Windows
Run on Windows (requires Visual Studio C++ Build Tools, WebView2, and Rust):
```bash
# Build both NSIS (.exe) and MSI (.msi) installers
npm run build:win

# Or individual formats:
npm run build:nsis
npm run build:msi
```

---

## Output JSON Schema

The downloaded `surah_{number}_timestamps.json` follows this structure:

```json
{
  "surah_number": 1,
  "surah_name_ar": "سُورَةُ ٱلْفَاتِحَةِ",
  "surah_name_en": "Al-Faatiha",
  "total_duration_ms": 45210,
  "parts_processed": 1,
  "model_used": "tarteel-ai/whisper-base-ar-quran + stable-ts",
  "ayahs": [
    {
      "ayah_number": 1,
      "text_uthmani": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
      "start_ms": 1200,
      "end_ms": 6450,
      "duration_ms": 5250,
      "word_count": 4,
      "words": [
        {
          "word_index": 1,
          "text_uthmani": "بِسْمِ",
          "start_ms": 1200,
          "end_ms": 2150
        },
        {
          "word_index": 2,
          "text_uthmani": "ٱللَّهِ",
          "start_ms": 2150,
          "end_ms": 3400
        },
        {
          "word_index": 3,
          "text_uthmani": "ٱلرَّحْمَٰنِ",
          "start_ms": 3400,
          "end_ms": 4890
        },
        {
          "word_index": 4,
          "text_uthmani": "ٱلرَّحِيمِ",
          "start_ms": 4890,
          "end_ms": 6450
        }
      ]
    }
  ]
}
```
