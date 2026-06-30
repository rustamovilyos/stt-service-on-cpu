#!/usr/bin/env bash
# Usage: bash download_model.sh [model_name]
# model_name: tiny, base, small, medium (default), large-v3
set -e

MODEL=${1:-medium}
MODELS_DIR=${MODELS_DIR:-/app/models}
URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${MODEL}.bin"
DEST="${MODELS_DIR}/ggml-${MODEL}.bin"

mkdir -p "$MODELS_DIR"

if [ -f "$DEST" ]; then
  echo "✓ Model already exists: $DEST"
  exit 0
fi

echo "⬇  Downloading whisper.cpp model: $MODEL → $DEST"
curl -L --progress-bar -o "$DEST" "$URL"
echo "✓ Done: $DEST ($(du -sh "$DEST" | cut -f1))"
