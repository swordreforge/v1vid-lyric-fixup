#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# One-time asset preparation for the Rust pipeline. This is setup tooling only;
# the Rust runtime itself does not invoke Python.
#
# 1. Downloads a whisper.cpp GGML model (default: large-v3-turbo q5_0 ~574 MB).
# 2. Checks the SCNet fixed-window ONNX core. In the full monorepo it can be
#    exported through the Python prototype; in the standalone Rust-only release
#    the Python prototype is not included, so provide a prebuilt ONNX core via
#    RL_SCNET_ONNX (or skip separation with --no-separate).
# 3. Exports wav2vec2 CTC alignment models (en/zh/ja, ~2.0 GB total) + vocab JSONs
#    and optionally quantizes them to int8 OpenVINO IR.
#
# Override locations with RL_MODEL_DIR, RL_WHISPER_MODEL / RL_WHISPER_URL,
# RL_SCNET_ONNX, RL_ALIGN_DIR, etc.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUST_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$RUST_DIR/.." && pwd)"
PY_PROJECT=""
if [ -f "$PROJECT_ROOT/pyproject.toml" ] && [ -d "$PROJECT_ROOT/src/realtime_lyrics" ]; then
  PY_PROJECT="$PROJECT_ROOT"
fi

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
  if [ -n "$PY_PROJECT" ] && command -v uv >/dev/null 2>&1; then
    echo "[prepare] exporting SCNet core ONNX via the monorepo Python prototype (one-time asset build)"
    (cd "$PY_PROJECT" && RL_MODEL_DIR="$MODEL_DIR" uv run python -m realtime_lyrics.openvino_separator export --window-s 5.0)
  else
    echo "error: SCNet ONNX core not found at $SCNET_ONNX" >&2
    echo "  The standalone Rust release does not include the Python SCNet exporter." >&2
    echo "  Provide a prebuilt scnet_core_w220500.onnx via RL_SCNET_ONNX=/path/to/file," >&2
    echo "  or use --no-separate when your input is already isolated vocals." >&2
    exit 2
  fi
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
      echo "error: uv not found; run scripts/export_align_models.py in a Python environment with torch/transformers/onnx/onnxscript, or copy prebuilt alignment ONNX/JSON assets" >&2
      exit 2
    fi
    if [ -n "$PY_PROJECT" ]; then
      (cd "$PY_PROJECT" && RL_ALIGN_DIR="$ALIGN_DIR" HF_HUB_DISABLE_PROGRESS_BARS=1 \
        uv run python "$SCRIPT_DIR/export_align_models.py" --out-dir "$ALIGN_DIR" --langs en zh ja)
    else
      (cd "$RUST_DIR" && RL_ALIGN_DIR="$ALIGN_DIR" HF_HUB_DISABLE_PROGRESS_BARS=1 \
        uv run --with "torch>=2.16" --with "transformers>=5.27" --with "onnx>=1.24" --with "onnxscript>=0.7" \
        python "$SCRIPT_DIR/export_align_models.py" --out-dir "$ALIGN_DIR" --langs en zh ja)
    fi
  else
    echo "[prepare] wav2vec2 alignment models present: $ALIGN_DIR"
  fi

  # Optional (~15 s): quantize alignment weights to int8 OpenVINO IR. Runtime
  # `--align-quantized auto` prefers these .int8.xml models when present;
  # failure leaves fp32 usable.
  if [ "${RL_SKIP_ALIGN_QUANTIZATION:-0}" = "1" ]; then
    echo "[prepare] skipping alignment quantization (RL_SKIP_ALIGN_QUANTIZATION=1)"
  elif ! command -v uv >/dev/null 2>&1; then
    echo "[prepare] warning: uv not found; skipping alignment quantization (fp32 ONNX remains usable)" >&2
  else
    echo "[prepare] quantizing wav2vec2 alignment weights to int8 OpenVINO IR -> $ALIGN_DIR"
    if ! (cd "$RUST_DIR" && uv run --with "nncf>=3.5" \
      python "$SCRIPT_DIR/quantize_align_models.py" --align-dir "$ALIGN_DIR" --langs en zh ja); then
      echo "[prepare] warning: alignment quantization failed/skipped; fp32 ONNX remains usable (runtime auto-falls back)" >&2
    fi
  fi
fi

echo "[prepare] done"
