#!/usr/bin/env bash
set -e

# Multi-core CPU vector optimization flags (x86_64 only)
if [ "$(uname -m)" = "x86_64" ]; then
    export CT2_FORCE_CPU_ISA="AVX2"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "⚠️ Virtual environment not found. Running setup.sh first..."
    ./setup.sh
fi

echo "=========================================================="
echo " Launching Quran Audio Timestamp Studio (Tauri Desktop App)..."
echo " Press Ctrl+C to close."
echo "=========================================================="

npm run desktop:dev
