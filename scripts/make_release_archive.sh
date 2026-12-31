#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Create the public Rust-only source archive from the committed Rust workspace.
# Internal benchmark fixtures/results (third-party lyric text) are excluded via
# .gitattributes (`export-ignore`) and explicitly verified below. Works both in
# the monorepo (rust/ subdirectory) and in the standalone Rust repository.
set -euo pipefail

RUST_DIR="$(cd "$(dirname "$0")/.." && pwd)"
GIT_ROOT="$(git -C "$RUST_DIR" rev-parse --show-toplevel)"
PREFIX="$(git -C "$RUST_DIR" rev-parse --show-prefix)" # "rust/" in monorepo, "" standalone
OUT="${1:-$RUST_DIR/target/realtime-lyrics-rust.tar.gz}"
mkdir -p "$(dirname "$OUT")"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if [ -n "$PREFIX" ]; then
  git -C "$GIT_ROOT" archive --worktree-attributes --format=tar HEAD -- "${PREFIX%/}" | tar -xf - -C "$TMP"
  SRC="$TMP/${PREFIX%/}"
else
  mkdir -p "$TMP/src"
  git -C "$GIT_ROOT" archive --worktree-attributes --format=tar HEAD | tar -xf - -C "$TMP/src"
  SRC="$TMP/src"
fi
if [ -e "$SRC/benchmarks" ]; then
  echo "error: benchmark assets leaked from git archive (check .gitattributes)" >&2
  exit 1
fi
mv "$SRC" "$TMP/realtime-lyrics-rust"
tar -czf "$OUT" -C "$TMP" realtime-lyrics-rust

LIST="$(tar -tzf "$OUT")"
if printf '%s\n' "$LIST" | grep -qE '^realtime-lyrics-rust/benchmarks/?'; then
  echo "error: benchmark assets leaked into release archive (check .gitattributes)" >&2
  exit 1
fi
for required in \
  LICENSE-MIT LICENSE-APACHE NOTICE \
  THIRD_PARTY_NOTICES.md licenses/THIRD_PARTY_LICENSES.md \
  crates/core/dictionaries/opencc/LICENSE.txt \
  crates/core/dictionaries/opencc/NOTICE.txt; do
  if ! printf '%s\n' "$LIST" | grep -qxF "realtime-lyrics-rust/$required"; then
    echo "error: required release file missing from archive: $required" >&2
    exit 1
  fi
done
if printf '%s\n' "$LIST" | grep -qE '\.(wav|mp3|flac|onnx|gguf|ckpt|safetensors)$'; then
  echo "error: model/audio asset leaked into release archive" >&2
  exit 1
fi

echo "wrote $OUT"
echo "  files: $(printf '%s\n' "$LIST" | wc -l)"
echo "  verified: no benchmarks/, model/audio assets, or Python tree"
