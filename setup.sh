#!/usr/bin/env bash
set -e

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"

echo "=========================================================="
echo " Quran Audio Forced Aligner & Timestamp Studio - Setup"
echo "=========================================================="

# 1. System dependency check: ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "❌ Error: ffmpeg is not installed or not in PATH."
    echo "Please install ffmpeg:"
    echo "  - Arch Linux: sudo pacman -S ffmpeg"
    echo "  - macOS: brew install ffmpeg"
    echo "  - Ubuntu/Debian: sudo apt update && sudo apt install -y ffmpeg"
    exit 1
fi
echo "✅ ffmpeg detected at: $(which ffmpeg)"

# 2. Check or install uv
if ! command -v uv &> /dev/null; then
    if [ -f "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "📦 Installing standalone uv tool..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi
echo "✅ uv detected at: $(which uv)"

# 3. Create Python 3.11 Virtual Environment
echo "🐍 Ensuring Python 3.11 environment..."
uv python install 3.11
if [ ! -d ".venv" ]; then
    echo "Creating .venv with Python 3.11..."
    uv venv --python 3.11 .venv
else
    echo "Existing .venv detected."
fi

# 4. Install PyTorch with Hardware Auto-Detection
echo "⚡ Installing optimized PyTorch & Torchaudio for hardware..."
OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Darwin" ]; then
    echo "🍏 macOS Apple Silicon detected: installing native ARM64 PyTorch with MPS..."
    uv pip install --python .venv/bin/python torch torchaudio
elif command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    echo "🚀 NVIDIA GPU detected: installing CUDA-enabled PyTorch..."
    uv pip install --python .venv/bin/python torch torchaudio
else
    echo "💻 CPU / Non-NVIDIA system detected: installing lightweight PyTorch CPU build..."
    uv pip install --python .venv/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# 5. Install Backend Studio Dependencies
echo "📦 Installing backend Studio dependencies..."
uv pip install --python .venv/bin/python \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    requests \
    rapidfuzz \
    soundfile \
    scipy \
    "stable-ts>=2.17.0" \
    faster-whisper \
    ctranslate2 \
    silero-vad \
    transformers \
    accelerate \
    "numpy<2.0.0"

# 6. Pre-cache canonical Uthmani Quran dataset
echo "📖 Pre-caching canonical Uthmani Quran dataset..."
.venv/bin/python -c "
import os, sys
sys.path.insert(0, '.')
from backend.quran_data import ensure_quran_cache
ensure_quran_cache()
print('✅ Canonical Uthmani Quran data cached successfully.')
"

# 7. Build TypeScript Frontend
if command -v npm &> /dev/null; then
    echo "⚡ Installing frontend dependencies & building TypeScript frontend..."
    (cd frontend && npm install && npm run build)
    echo "✅ TypeScript frontend built successfully."
fi

echo ""
echo "=========================================================="
echo "🎉 Setup complete! Run './run.sh' to start the studio."
echo "=========================================================="
