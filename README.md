<p align="center">
  <img src="src-tauri/icons/128x128.png" width="96" height="96" alt="Quran Timestamp Studio logo" />
</p>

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
- **Universal AppImage**: `Quran-Timestamp-Studio-0.1.0-x86_64.AppImage` (runs on Arch, Fedora, Debian, Ubuntu, openSUSE)
- **Fedora / RHEL / openSUSE**: `Quran-Timestamp-Studio-0.1.0-1.x86_64.rpm`
- **Arch Linux / CachyOS**: `quran-timestamp-studio-bin-0.1.0-1-x86_64.pkg.tar.zst`
- **Debian / Ubuntu**: `Quran-Timestamp-Studio-0.1.0-amd64.deb`

### 1. Common Build Prerequisites
All Linux builds require:
- **Node.js & npm** (install root and frontend dependencies before building)
- **Rust toolchain** (`cargo` and `rustc` ≥ 1.90, per `src-tauri/Cargo.toml`) via [rustup](https://rustup.rs/)
- **`ffmpeg`** on `PATH`
- **Python backend environment** (`.venv`) created via `./setup.sh`

Prepare the repository once before building any format:
```bash
# Ensure packaging and Tauri config directories are present
git status   # if src-tauri/ or packaging/ are missing: git restore src-tauri packaging

# Install root Tauri CLI dependencies and verify the frontend builds
npm ci
npm --prefix frontend ci
npm run frontend:build

# Set up Python .venv and Uthmani Quran cache (if not already done)
./setup.sh
```

### 2. Install Distro Build Dependencies

#### Arch Linux / CachyOS / Manjaro / EndeavourOS
```bash
sudo pacman -Syu
sudo pacman -S --needed \
  webkit2gtk-4.1 \
  gtk3 \
  base-devel \
  curl \
  wget \
  file \
  openssl \
  appmenu-gtk-module \
  libappindicator-gtk3 \
  librsvg \
  xdotool \
  ffmpeg
```
*(Optional: install `rpm-tools` if you also want to build `.rpm` packages on Arch/CachyOS. Note that `dpkg-deb` is not usually installed by default on Arch.)*

#### Debian / Ubuntu / Linux Mint / Pop!_OS
*(Debian 12+ / Ubuntu 22.04+ recommended for native `webkit2gtk-4.1` packages.)*
```bash
sudo apt update
sudo apt install -y \
  libwebkit2gtk-4.1-dev \
  libgtk-3-dev \
  build-essential \
  curl \
  wget \
  file \
  libxdo-dev \
  libssl-dev \
  libayatana-appindicator3-dev \
  librsvg2-dev \
  dpkg-dev \
  ffmpeg
```

#### Fedora / RHEL / AlmaLinux / Rocky Linux
```bash
sudo dnf check-update
sudo dnf install -y \
  webkit2gtk4.1-devel \
  gtk3-devel \
  openssl-devel \
  curl \
  wget \
  file \
  libappindicator-gtk3-devel \
  librsvg2-devel \
  libxdo-devel \
  rpm-build \
  ffmpeg
sudo dnf group install "c-development"
```

#### openSUSE (Tumbleweed / Leap)
```bash
sudo zypper refresh
sudo zypper install \
  webkit2gtk3-devel \
  libopenssl-devel \
  curl \
  wget \
  file \
  libappindicator3-1 \
  librsvg-devel \
  rpm-build \
  ffmpeg
sudo zypper install -t pattern devel_basis
```

### 3. Build Packages by Format

> **Note:** `npm run build:linux` runs `tauri build -b deb,rpm,appimage`. It does **not** build the Arch `.pkg.tar.zst` package, and it requires both `dpkg-deb` and `rpmbuild` on the build host. On most systems, build your distro's native package (and optionally AppImage) directly.

#### Arch Linux / CachyOS (`.pkg.tar.zst`)
```bash
# 1. Compile the Tauri release binary (also rebuilds frontend/dist)
npx tauri build --no-bundle

# 2. Package using packaging/arch/PKGBUILD
cd packaging/arch
makepkg -f --clean
```
Output: `packaging/arch/quran-timestamp-studio-bin-0.1.0-1-x86_64.pkg.tar.zst`

#### Debian / Ubuntu (`.deb`)
```bash
npm run build:deb
```
Output: `src-tauri/target/release/bundle/deb/*.deb`

#### Fedora / RHEL / openSUSE (`.rpm`)
```bash
npm run build:rpm
```
Output: `src-tauri/target/release/bundle/rpm/*.rpm`

#### Universal AppImage (`.AppImage`)
```bash
npm run build:appimage
```
Output: `src-tauri/target/release/bundle/appimage/*.AppImage`

*(On rolling distros such as Arch / CachyOS, if `linuxdeploy` fails while stripping binaries, rerun with `NO_STRIP=true npm run build:appimage`.)*

#### All Tauri Linux Formats at Once (`.deb`, `.rpm`, `.AppImage`)
Only works when both `dpkg-deb` and `rpmbuild` are installed (plus AppImage dependencies):
```bash
npm run build:linux
```

### 4. Install & Uninstall

| Format / Distro | Install Command | Uninstall Command |
| :--- | :--- | :--- |
| **Arch / CachyOS (`.pkg.tar.zst`)** | `sudo pacman -U packaging/arch/quran-timestamp-studio-bin-0.1.0-1-x86_64.pkg.tar.zst` | `sudo pacman -R quran-timestamp-studio-bin` |
| **Debian / Ubuntu (`.deb`)** | `sudo apt install ./src-tauri/target/release/bundle/deb/*.deb` | `sudo apt remove quran-timestamp-studio` |
| **Fedora / RHEL (`.rpm`)** | `sudo dnf install ./src-tauri/target/release/bundle/rpm/*.rpm` | `sudo dnf remove quran-timestamp-studio` |
| **openSUSE (`.rpm`)** | `sudo zypper install ./src-tauri/target/release/bundle/rpm/*.rpm` | `sudo zypper remove quran-timestamp-studio` |
| **AppImage (`.AppImage`)** | `chmod +x ./src-tauri/target/release/bundle/appimage/*.AppImage && ./src-tauri/target/release/bundle/appimage/*.AppImage` | Delete the `.AppImage` file |

After installing a `.pkg.tar.zst`, `.deb`, or `.rpm`, launch **Quran Timestamp Studio** from your application menu or run `quran-timestamp-studio` in a terminal.

### 5. Runtime Paths & Environment Variables
- **Arch `.pkg.tar.zst` (`packaging/arch/PKGBUILD`)**: Installs `/usr/bin/quran-timestamp-studio`, the `.desktop` entry, and hicolor icons (`32x32` through `512x512`). It does **not** bundle `backend/`, `.venv/`, `models/`, or `data/`—on the build machine it falls back to the compile-time repository path, so keep the repo directory in place after installing.
- **`.deb`, `.rpm`, and `.AppImage` (`src-tauri/tauri.conf.json`)**: Bundle `backend/*.py` and `data/quran_uthmani_cache.json` as Tauri resources. When running as a bundled app, user data (`uploads/`, `outputs/`) is stored in the app data directory (`RECITATION_DATA_DIR`), while models and the Python `.venv` are resolved from the repo root if present or via environment overrides.
- **Optional runtime overrides** (read by `src-tauri/src/lib.rs`):
  - `RECITATION_PROCESSOR_ROOT` — explicit path to the directory containing `backend/main.py`
  - `RECITATION_PYTHON` — explicit path to the Python interpreter (e.g. a `.venv/bin/python`)
  - `RECITATION_DATA_DIR` — directory for `uploads/`, `outputs/`, and writable Quran data cache
  - `RECITATION_MODELS_DIR` — directory containing `models/` (`cohere_gguf/`, `tarteel_whisper_ct2_int8/`)

### 6. Troubleshooting
- **`tauri: command not found`:** Run `npm ci` at the repository root to install `@tauri-apps/cli`.
- **`dpkg-deb` or `rpmbuild` not found:** Build only the format supported by your host (`makepkg`, `build:deb`, `build:rpm`, or `build:appimage`) instead of `npm run build:linux`.
- **AppImage fails during bundling on Arch / CachyOS:** Retry with `NO_STRIP=true npm run build:appimage`.
- **AppImage fails to launch (missing FUSE):** Install `fuse2` / `libfuse2`, or run with `--appimage-extract-and-run`.
- **WebKit version errors:** Tauri v2 requires **WebKit2GTK 4.1** (`webkit2gtk-4.1` / `libwebkit2gtk-4.1-dev` / `webkit2gtk4.1-devel`), not 4.0.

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
