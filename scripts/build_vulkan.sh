#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Build the Rust CLI with whisper.cpp's Vulkan GPU backend, validating the
# system Vulkan toolchain first and working around the glslc RTE16 shader bug.
#
# Usage (from the Rust workspace root, i.e. repo root in the standalone release
# or the monorepo's rust/ directory):
#   scripts/build_vulkan.sh [--debug] [--check] [--clean] [-- <cargo args>]
#
# What it does:
#   1. Verifies Vulkan headers, libvulkan, glslc, cmake and a C++ compiler.
#   2. Stages a small Vulkan SDK prefix under rust/target/vulkan-sdk/ with:
#        include -> detected Vulkan headers
#        lib/libvulkan.so -> detected Vulkan loader
#        bin/glslc -> wrapper that removes -O for RTE16 shaders when needed
#      (glslc 2026.5 / shaderc fails spirv-opt on GL_EXT_spirv_intrinsics RTE16
#      shaders with "RoundingModeRTE execution mode must not be specified
#      multiple times", which leaves set_rows_*_rte_* symbols undefined at link).
#   3. Invalidates stale whisper-rs-sys CMake caches that remember a different
#      glslc path / no Vulkan, then runs:
#        cargo build --release -p realtime-lyrics-cli --features vulkan
#
# Environment overrides:
#   VULKAN_SDK=/path/to/sdk   optional: include/vulkan/vulkan.h + lib/libvulkan.so
#   GLSLC=/path/to/glslc      optional: use a specific glslc binary
#   CARGO_TARGET_DIR=...      optional: Cargo target directory (default rust/target)
#
# Runtime note: the resulting binary still needs a working Vulkan loader + ICD
# at runtime (e.g. vulkan-intel). For machines without Vulkan, use the normal
# CPU-only `cargo build --release`.
set -euo pipefail

RUST_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="release"
DO_BUILD=1
CLEAN_ONLY=0
CARGO_ARGS=()

usage() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --debug)
      PROFILE="debug"
      shift
      ;;
    --check)
      DO_BUILD=0
      shift
      ;;
    --clean)
      CLEAN_ONLY=1
      DO_BUILD=0
      shift
      ;;
    --)
      shift
      CARGO_ARGS=("$@")
      break
      ;;
    *)
      echo "error: unknown argument: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

missing=0
hint_missing() {
  echo "error: $1" >&2
  shift
  for line in "$@"; do
    echo "  $line" >&2
  done
  missing=1
}

# --- 1) Locate Vulkan headers ------------------------------------------------
HEADER_DIR=""
if [ -n "${VULKAN_SDK:-}" ] && [ -f "$VULKAN_SDK/include/vulkan/vulkan.h" ]; then
  HEADER_DIR="$VULKAN_SDK/include"
elif [ -f /usr/include/vulkan/vulkan.h ]; then
  HEADER_DIR="/usr/include"
else
  # Some systems keep headers under a multiarch include prefix.
  for d in /usr/local/include /usr/include/x86_64-linux-gnu; do
    if [ -f "$d/vulkan/vulkan.h" ]; then
      HEADER_DIR="$d"
      break
    fi
  done
fi
if [ -z "$HEADER_DIR" ]; then
  hint_missing "Vulkan headers (vulkan/vulkan.h) not found." \
    "CachyOS/Arch: sudo pacman -S --needed vulkan-headers" \
    "Debian/Ubuntu: sudo apt install libvulkan-dev" \
    "Or set VULKAN_SDK to a Vulkan SDK prefix containing include/vulkan/vulkan.h."
fi

# --- 2) Locate libvulkan -----------------------------------------------------
VULKAN_LIB=""
if [ -n "${VULKAN_SDK:-}" ] && [ -e "$VULKAN_SDK/lib/libvulkan.so" ]; then
  VULKAN_LIB="$VULKAN_SDK/lib/libvulkan.so"
else
  for p in /usr/lib/libvulkan.so /usr/lib/x86_64-linux-gnu/libvulkan.so /usr/lib64/libvulkan.so /usr/local/lib/libvulkan.so; do
    if [ -e "$p" ]; then
      VULKAN_LIB="$p"
      break
    fi
  done
fi
if [ -z "$VULKAN_LIB" ]; then
  hint_missing "libvulkan.so not found." \
    "CachyOS/Arch: sudo pacman -S --needed vulkan-icd-loader" \
    "Debian/Ubuntu: sudo apt install libvulkan1 libvulkan-dev" \
    "Or set VULKAN_SDK with lib/libvulkan.so."
fi

# --- 3) Locate glslc ---------------------------------------------------------
REAL_GLSLC=""
if [ -n "${GLSLC:-}" ] && [ -x "${GLSLC}" ]; then
  REAL_GLSLC="$GLSLC"
elif [ -n "${VULKAN_SDK:-}" ] && [ -x "$VULKAN_SDK/bin/glslc" ]; then
  REAL_GLSLC="$VULKAN_SDK/bin/glslc"
else
  REAL_GLSLC="$(command -v glslc 2>/dev/null || true)"
fi
if [ -z "$REAL_GLSLC" ]; then
  hint_missing "glslc not found (needed to compile whisper.cpp Vulkan shaders)." \
    "CachyOS/Arch: sudo pacman -S --needed shaderc" \
    "Debian/Ubuntu: sudo apt install shaderc (or install the Vulkan SDK)" \
    "Or set GLSLC=/path/to/glslc."
fi

# --- 4) Basic host tools -----------------------------------------------------
for tool in cargo cmake; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    hint_missing "'$tool' not found in PATH." \
      "Install the Rust toolchain and CMake (CachyOS/Arch: sudo pacman -S --needed cmake)."
  fi
done
if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  hint_missing "No C++ compiler found (g++/clang++)." \
    "CachyOS/Arch: sudo pacman -S --needed base-devel clang"
fi

if [ "$missing" -ne 0 ]; then
  exit 2
fi
REAL_GLSLC="$(cd "$(dirname "$REAL_GLSLC")" && pwd)/$(basename "$REAL_GLSLC")"

if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  mkdir -p "$CARGO_TARGET_DIR"
  TARGET_DIR="$(cd "$CARGO_TARGET_DIR" && pwd)"
else
  # target/ is Cargo's default target dir.
  TARGET_DIR="$RUST_DIR/target"
fi
STAGE="$TARGET_DIR/vulkan-sdk"
WRAPPER="$STAGE/bin/glslc"

# --- 5) Stage SDK prefix with a glslc wrapper --------------------------------
mkdir -p "$STAGE/bin" "$STAGE/lib"
ln -sfn "$HEADER_DIR" "$STAGE/include"
ln -sfn "$VULKAN_LIB" "$STAGE/lib/libvulkan.so"
cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
# Generated by scripts/build_vulkan.sh.
# glslc 2026.5 fails spirv-opt on GL_EXT_spirv_intrinsics RTE16 shaders with
# "RoundingModeRTE execution mode must not be specified multiple times".
# Strip -O only for those shader compilations; keep optimization elsewhere.
strip_opt=0
for arg in "\$@"; do
  if [[ "\$arg" == "-DRTE16=1" ]]; then strip_opt=1; fi
done
args=()
for arg in "\$@"; do
  if [[ \$strip_opt -eq 1 && "\$arg" == "-O" ]]; then continue; fi
  args+=("\$arg")
done
exec "$REAL_GLSLC" "\${args[@]}"
EOF
chmod +x "$WRAPPER"

# --- 6) Clean stale whisper-rs-sys CMake caches ------------------------------
# whisper-rs-sys keeps its CMake build tree under target/<profile>/build or
# target/<triple>/<profile>/build depending on --target and caches
# Vulkan_GLSLC_EXECUTABLE. Force a reconfigure if it remembers a different
# glslc or a CPU-only/previous failed configuration.
WHISPER_BUILD_DIRS=()
while IFS= read -r d; do
  [ -n "$d" ] && WHISPER_BUILD_DIRS+=("$d")
done < <(find "$TARGET_DIR" -maxdepth 4 -type d -path "*/$PROFILE/build/whisper-rs-sys" 2>/dev/null | sort)
if [ "$CLEAN_ONLY" -eq 1 ]; then
  if [ "${#WHISPER_BUILD_DIRS[@]}" -eq 0 ]; then
    echo "[build_vulkan] no whisper-rs-sys build dirs found under $TARGET_DIR"
  fi
  for d in "${WHISPER_BUILD_DIRS[@]}"; do
    rm -rf "$d"
    echo "[build_vulkan] removed $d"
  done
  # Legacy/default locations even if the directory layout has not been created yet.
  rm -rf "$TARGET_DIR/$PROFILE/build/whisper-rs-sys"
  exit 0
fi
for d in "${WHISPER_BUILD_DIRS[@]}"; do
  stale=0
  while IFS= read -r cache; do
    cached_glslc="$(grep -E '^Vulkan_GLSLC_EXECUTABLE:FILEPATH=' "$cache" | head -1 | cut -d= -f2- || true)"
    cached_vulkan="$(grep -E '^GGML_VULKAN:BOOL=' "$cache" | head -1 | cut -d= -f2- || true)"
    if [ "$cached_vulkan" != "ON" ] || [ "$cached_glslc" != "$WRAPPER" ]; then
      stale=1
      break
    fi
  done < <(find "$d" -path '*/out/build/CMakeCache.txt' 2>/dev/null)
  if [ "$stale" -eq 1 ]; then
    if [ "$DO_BUILD" -eq 1 ]; then
      echo "[build_vulkan] removing stale whisper-rs-sys build cache (CMake glslc/Vulkan path changed)"
      rm -rf "$d"
    else
      echo "[build_vulkan] stale whisper-rs-sys cache detected (would be rebuilt on build)"
    fi
  fi
done

echo "[build_vulkan] Vulkan headers : $HEADER_DIR"
echo "[build_vulkan] libvulkan      : $VULKAN_LIB"
echo "[build_vulkan] glslc          : $REAL_GLSLC (via wrapper $WRAPPER)"
echo "[build_vulkan] staged SDK     : $STAGE"

# Runtime hint (non-fatal for the build). A Vulkan-enabled binary needs a
# working loader + ICD at runtime; without one ggml may abort during startup.
icd_count=0
if [ -n "${VK_ICD_FILENAMES:-}" ]; then
  echo "[build_vulkan] runtime ICD env: VK_ICD_FILENAMES=$VK_ICD_FILENAMES"
else
  for dir in /usr/share/vulkan/icd.d /etc/vulkan/icd.d "$HOME/.local/share/vulkan/icd.d"; do
    if [ -d "$dir" ]; then
      n=$(find "$dir" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
      icd_count=$((icd_count + n))
    fi
  done
  if [ "$icd_count" -eq 0 ]; then
    echo "[build_vulkan] WARNING: no Vulkan ICD JSON found; the GPU binary will need one at runtime" >&2
    echo "[build_vulkan]          e.g. CachyOS/Arch: sudo pacman -S --needed vulkan-intel" >&2
  else
    echo "[build_vulkan] runtime ICDs  : $icd_count JSON file(s)"
  fi
fi

if [ "$DO_BUILD" -eq 0 ]; then
  echo "[build_vulkan] --check passed (not building)"
  exit 0
fi

# --- 7) Build ----------------------------------------------------------------
export VULKAN_SDK="$STAGE"
export PATH="$STAGE/bin:$PATH"
PROFILE_FLAG="--release"
if [ "$PROFILE" = "debug" ]; then
  PROFILE_FLAG=""
fi
echo "[build_vulkan] cargo build $PROFILE_FLAG -p realtime-lyrics-cli --features vulkan ${CARGO_ARGS[*]:-}"
cd "$RUST_DIR"
# shellcheck disable=SC2086
cargo build $PROFILE_FLAG -p realtime-lyrics-cli --features vulkan "${CARGO_ARGS[@]}"

BIN="$TARGET_DIR/$PROFILE/lyrics-lrc-rs"
echo "[build_vulkan] built: $BIN"
echo "[build_vulkan] verify: $BIN doctor"
