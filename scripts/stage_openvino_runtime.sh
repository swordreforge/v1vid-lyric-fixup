#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Stage OpenVINO shared libraries into a self-contained directory for the Rust
# `openvino` crate (runtime-linking): real library files, unversioned `.so`
# symlinks, and a plugins.xml pointing at the staged CPU/GPU plugins.
#
# Usage (from the Rust workspace root or anywhere):
#   scripts/stage_openvino_runtime.sh [SOURCE_LIBS_DIR] [DEST_DIR]
#
# SOURCE_LIBS_DIR defaults to the libs directory of an installed `openvino`
# Python package (its location is only used as a file source; Python is not used
# at runtime). DEST_DIR defaults to ~/.cache/realtime-lyrics/openvino-runtime,
# which the CLI picks up automatically.
set -euo pipefail

RUST_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEST_DEFAULT="${HOME}/.cache/realtime-lyrics/openvino-runtime"
SRC="${1:-}"
DEST="${2:-$DEST_DEFAULT}"
LICENSE_SRC=""

if [ -z "$SRC" ]; then
  OV_PY=""
  if command -v python3 >/dev/null 2>&1 && python3 -c 'import openvino' >/dev/null 2>&1; then
    OV_PY="python3"
  elif [ -x "$RUST_DIR/.venv/bin/python" ] && "$RUST_DIR/.venv/bin/python" -c 'import openvino' >/dev/null 2>&1; then
    OV_PY="$RUST_DIR/.venv/bin/python"
  elif [ -x "$RUST_DIR/../.venv/bin/python" ] && "$RUST_DIR/../.venv/bin/python" -c 'import openvino' >/dev/null 2>&1; then
    OV_PY="$RUST_DIR/../.venv/bin/python"
  else
    echo "error: cannot locate OpenVINO libs; pass SOURCE_LIBS_DIR (contains libopenvino_c.so*)" >&2
    exit 2
  fi
  SRC="$("$OV_PY" -c 'import openvino, os; print(os.path.join(os.path.dirname(openvino.__file__), "libs"))')"
  LICENSE_SRC="$("$OV_PY" -c 'import openvino, glob, os; base=os.path.dirname(os.path.dirname(openvino.__file__)); ds=sorted(glob.glob(os.path.join(base, "openvino-*.dist-info", "licenses"))); print(ds[0] if ds else "")')"
fi

# When an explicit SOURCE_LIBS_DIR is given (or the Python lookup above did
# not find it), try the sibling OpenVINO wheel dist-info next to it.
if [ -z "$LICENSE_SRC" ]; then
  LICENSE_SRC="$(find "$SRC/../.." -maxdepth 2 -type d -path '*/openvino-*.dist-info/licenses' 2>/dev/null | sort | head -1 || true)"
fi

if ! ls "$SRC"/libopenvino_c.so* >/dev/null 2>&1; then
  echo "error: no libopenvino_c.so* found in $SRC" >&2
  exit 2
fi

mkdir -p "$DEST"
# Copy real files (dereference any symlinks in the source tree).
cp -fL "$SRC"/*.so* "$DEST"/
for f in "$DEST"/*.so.*; do
  [ -e "$f" ] || continue
  base="${f%%.so.*}"
  if [ ! -e "${base}.so" ]; then
    ln -s "$(basename "$f")" "${base}.so"
  fi
done

cat > "$DEST/plugins.xml" <<EOF
<ie>
  <plugins>
    <plugin name="CPU" location="$DEST/libopenvino_intel_cpu_plugin.so"/>
    <plugin name="GPU" location="$DEST/libopenvino_intel_gpu_plugin.so"/>
  </plugins>
</ie>
EOF

# OpenVINO is Apache-2.0 and its wheel ships LICENSE + third-party program
# notices under dist-info/licenses. Copy them alongside the shared libraries so
# redistributing the staged runtime can include the required notices.
rm -rf "$DEST/licenses/openvino"
if [ -n "$LICENSE_SRC" ] && [ -d "$LICENSE_SRC" ]; then
  mkdir -p "$DEST/licenses/openvino"
  cp -a "$LICENSE_SRC"/. "$DEST/licenses/openvino/"
  echo "  licenses:         $DEST/licenses/openvino"
else
  echo "warning: OpenVINO dist-info/licenses not found; copy OpenVINO LICENSE and third-party notices into $DEST/licenses/openvino manually (see rust/licenses/openvino/)" >&2
fi

echo "staged OpenVINO runtime -> $DEST"
echo "  libopenvino_c.so: $(readlink -f "$DEST/libopenvino_c.so" 2>/dev/null || echo missing)"
echo "  plugins.xml:      $DEST/plugins.xml"
