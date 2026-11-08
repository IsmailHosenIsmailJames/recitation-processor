#!/usr/bin/env bash
set -e

# Add ~/.local/bin to PATH for cloudflared
export PATH="$HOME/.local/bin:$PATH"

if ! command -v cloudflared &> /dev/null; then
    echo "📦 Downloading cloudflared..."
    mkdir -p "$HOME/.local/bin"
    curl -L --fail -o "$HOME/.local/bin/cloudflared" https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
    chmod +x "$HOME/.local/bin/cloudflared"
fi

echo "=========================================================="
echo " 🌐 Starting Cloudflare Tunnel -> http://127.0.0.1:8000"
echo "=========================================================="

exec cloudflared tunnel --url http://127.0.0.1:8000
