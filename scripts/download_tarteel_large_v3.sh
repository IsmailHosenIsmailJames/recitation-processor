#!/usr/bin/env bash
set -e

MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models/whisper_large_v3_tarteel"
mkdir -p "$MODEL_DIR"

ARIA2_BIN="$(command -v aria2c || echo "/opt/homebrew/bin/aria2c")"
if [ ! -x "$ARIA2_BIN" ]; then
    echo "Installing aria2 via Homebrew..."
    brew install aria2
    ARIA2_BIN="/opt/homebrew/bin/aria2c"
fi

echo "=========================================================="
echo "⚡ High-Speed Downloader: ijyad/whisper-large-v3-Tarteel"
echo " Target Directory: $MODEL_DIR"
echo " Tool: aria2c (16 parallel connections per file)"
echo "=========================================================="

BASE_URL="https://huggingface.co/ijyad/whisper-large-v3-Tarteel/resolve/main"

# Small metadata files (download fast with curl/aria2)
FILES=(
    "config.json"
    "generation_config.json"
    "preprocessor_config.json"
    "tokenizer_config.json"
    "vocab.json"
    "merges.txt"
    "special_tokens_map.json"
    "added_tokens.json"
    "normalizer.json"
    "model.safetensors.index.json"
)

echo "1. Downloading configuration & tokenizer metadata..."
for f in "${FILES[@]}"; do
    if [ ! -f "$MODEL_DIR/$f" ]; then
        echo " -> Fetching $f..."
        "$ARIA2_BIN" -q -d "$MODEL_DIR" -o "$f" "$BASE_URL/$f"
    else
        echo " ✓ $f already present"
    fi
done

# Large safetensors weights (multi-connection 16x streams with resume)
echo ""
echo "2. Downloading weights with 16 parallel streams..."
WEIGHTS=(
    "model-00002-of-00002.safetensors"
    "model-00001-of-00002.safetensors"
)

for w in "${WEIGHTS[@]}"; do
    echo " -> Downloading $w (resumable)..."
    "$ARIA2_BIN" -c -x 16 -s 16 -k 1M -d "$MODEL_DIR" -o "$w" "$BASE_URL/$w"
done

echo "=========================================================="
echo "✓ All files for ijyad/whisper-large-v3-Tarteel downloaded!"
echo " Location: $MODEL_DIR"
echo "=========================================================="
