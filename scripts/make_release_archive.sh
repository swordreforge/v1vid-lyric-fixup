#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Create the public Rust-only source archive from the committed `rust/` tree.
# Internal benchmark fixtures/results (third-party lyric text) are excluded via
# rust/.gitattributes (`export-ignore`) and explicitly verified below.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
OUT="${1:-$ROOT/target/realtime-lyrics-rust.tar.gz}"
mkdir -p "$(dirname "$OUT")"

# Archive from committed HEAD so release content is reproducible and does not
# include uncommitted/local files. Commit changes before cutting a release.
# Use the full-tree path filter (`HEAD rust`) rather than `HEAD:rust` so the
# committed rust/.gitattributes export-ignore rules are honored.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git -C "$REPO" archive --worktree-attributes --format=tar HEAD rust | tar -xf - -C "$TMP"
if [ -e "$TMP/rust/benchmarks" ]; then
  echo "error: benchmark assets leaked from git archive (check rust/.gitattributes)" >&2
  exit 1
fi
mv "$TMP/rust" "$TMP/realtime-lyrics-rust"
tar -czf "$OUT" -C "$TMP" realtime-lyrics-rust

LIST="$(tar -tzf "$OUT")"
if printf '%s\n' "$LIST" | grep -qE '^realtime-lyrics-rust/benchmarks/?'; then
  echo "error: benchmark assets leaked into release archive (check rust/.gitattributes)" >&2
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
