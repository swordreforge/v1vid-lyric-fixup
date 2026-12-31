#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# One-time asset preparation for the Rust pipeline. This is setup tooling only;
# the Rust runtime itself does not invoke Python.
#
# 1. Downloads a whisper.cpp GGML model (default: large-v3-turbo q5_0 ~574 MB).
# 2. Exports the SCNet fixed-window ONNX core via the Python prototype if missing
#    (uses uv; the resulting ONNX is consumed by the Rust/OpenVINO runtime).
# 3. Exports wav2vec2 CTC alignment models (en/zh/ja, ~2.0 GB total) + vocab JSONs
#    for `--align auto|wav2vec2` if missing. Set RL_SKIP_ALIGN_MODELS=1 to skip
#    alignment assets (then use `--align off`, or let `--align auto` fall back
#    to Whisper DTW timestamps).
#
# Override locations with RL_MODEL_DIR, RL_WHISPER_MODEL / RL_WHISPER_URL,
# RL_SCNET_ONNX, RL_ALIGN_DIR, etc.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_DIR="${RL_MODEL_DIR:-$HOME/.cache/realtime-lyrics/models}"
WHISPER_PATH="${RL_WHISPER_MODEL:-$MODEL_DIR/whisper/ggml-large-v3-turbo-q5_0.bin}"
WHISPER_URL="${RL_WHISPER_URL:-https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin}"
SCNET_ONNX="${RL_SCNET_ONNX:-$MODEL_DIR/scnet_openvino/scnet_core_w220500.onnx}"
ALIGN_DIR="${RL_ALIGN_DIR:-$MODEL_DIR/align}"

if [ ! -f "$WHISPER_PATH" ]; then
  echo "[prepare] downloading whisper.cpp model (~574 MB) -> $WHISPER_PATH"
  mkdir -p "$(dirname "$WHISPER_PATH")"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 -o "$WHISPER_PATH.part" "$WHISPER_URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$WHISPER_PATH.part" "$WHISPER_URL"
  else
    echo "error: neither curl nor wget found; download $WHISPER_URL manually" >&2
    exit 2
  fi
  mv "$WHISPER_PATH.part" "$WHISPER_PATH"
else
  echo "[prepare] whisper model present: $WHISPER_PATH"
fi

if [ ! -f "$SCNET_ONNX" ]; then
  echo "[prepare] exporting SCNet core ONNX via the Python prototype (one-time asset build)"
  if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv not found; run the export in the Python environment manually or copy scnet_core_w220500.onnx" >&2
    exit 2
  fi
  (cd "$ROOT" && RL_MODEL_DIR="$MODEL_DIR" uv run python -m realtime_lyrics.openvino_separator export --window-s 5.0)
else
  echo "[prepare] SCNet ONNX present: $SCNET_ONNX"
fi

if [ "${RL_SKIP_ALIGN_MODELS:-0}" = "1" ]; then
  echo "[prepare] skipping wav2vec2 alignment models (RL_SKIP_ALIGN_MODELS=1)"
else
  missing_align=0
  for lang in en zh ja; do
    if [ ! -f "$ALIGN_DIR/wav2vec2_${lang}.onnx" ] || [ ! -f "$ALIGN_DIR/wav2vec2_${lang}.json" ]; then
      missing_align=1
    fi
  done
  if [ "$missing_align" = "1" ]; then
    echo "[prepare] exporting wav2vec2 CTC alignment models (en ~378 MB, zh ~1.27 GB, ja ~387 MB) -> $ALIGN_DIR"
    if ! command -v uv >/dev/null 2>&1; then
      echo "error: uv not found; run rust/scripts/export_align_models.py manually or copy prebuilt alignment ONNX/JSON assets" >&2
      exit 2
    fi
    (cd "$ROOT" && RL_ALIGN_DIR="$ALIGN_DIR" HF_HUB_DISABLE_PROGRESS_BARS=1 uv run python rust/scripts/export_align_models.py --out-dir "$ALIGN_DIR" --langs en zh ja)
  else
    echo "[prepare] wav2vec2 alignment models present: $ALIGN_DIR"
  fi

  # Optional (~15 s, needs network for nncf if not already installed): quantize
  # alignment weights to int8 OpenVINO IR. Runtime `--align-quantized auto`
  # prefers these .int8.xml models when present; failure leaves fp32 usable.
  if [ "${RL_SKIP_ALIGN_QUANTIZATION:-0}" = "1" ]; then
    echo "[prepare] skipping alignment quantization (RL_SKIP_ALIGN_QUANTIZATION=1)"
  elif ! command -v uv >/dev/null 2>&1; then
    echo "[prepare] warning: uv not found; skipping alignment quantization (fp32 ONNX remains usable)" >&2
  else
    echo "[prepare] quantizing wav2vec2 alignment weights to int8 OpenVINO IR -> $ALIGN_DIR"
    if ! (cd "$ROOT" && uv run --with "nncf>=3.5" python rust/scripts/quantize_align_models.py --align-dir "$ALIGN_DIR" --langs en zh ja); then
      echo "[prepare] warning: alignment quantization failed/skipped; fp32 ONNX remains usable (runtime auto-falls back)" >&2
    fi
  fi
fi

echo "[prepare] done"
