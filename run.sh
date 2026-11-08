#!/usr/bin/env bash
set -e

# Add ~/.local/bin to PATH for uv if needed
export PATH="$HOME/.local/bin:$PATH"

# Multi-core CPU vector optimization flags
export CT2_FORCE_CPU_ISA="AVX2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "⚠️ Virtual environment not found. Running setup.sh first..."
    ./setup.sh
fi

if [ ! -d "frontend/dist" ] && command -v npm &> /dev/null; then
    echo "⚡ Building TypeScript frontend..."
    (cd frontend && npm install && npm run build)
fi

echo "=========================================================="
echo " Starting Quran Audio Forced Aligner & Timestamp Studio"
echo " Host: http://127.0.0.1:8000"
echo " Press Ctrl+C to stop."
echo "=========================================================="

exec .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
