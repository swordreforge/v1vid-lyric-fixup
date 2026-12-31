#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""One-time asset build: quantize wav2vec2 CTC alignment ONNX models to int8.

The Rust production pipeline loads the fp32 ONNX models with OpenVINO. This
optional asset step applies NNCF post-training weight compression (per-channel
INT8 asymmetric weights, activations stay fp32) and writes OpenVINO IR next to
the ONNX files:

    wav2vec2_<lang>.int8.xml   OpenVINO IR model
    wav2vec2_<lang>.int8.bin   compressed weights
    wav2vec2_<lang>.int8.json  metadata copy (same vocab/blank/normalize fields)

At runtime `lyrics-lrc-rs` (default `--align-quantized auto`) prefers
`wav2vec2_<lang>.int8.xml` when present and otherwise falls back to the fp32
`wav2vec2_<lang>.onnx`. Use `--align-quantized fp32` to force fp32 or `int8`
to require the quantized model. Python/NNCF is only needed for this asset
build, never at Rust runtime.

Why weight-only int8 instead of full int8 activation quantization? On CPU,
NNCF full PTQ (int8 activations) gives ~2-3x faster inference but collapses
wav2vec2 CTC non-blank emissions (blank fraction 0.74 -> 1.00 in local tests),
which breaks alignment. INT8 weight compression is data-free, ~4x smaller, and
keeps CTC alignment output essentially unchanged (~1.3-1.9x faster on CPU).

Usage (from repo root):
    uv run --with nncf python rust/scripts/quantize_align_models.py
    uv run --with nncf python rust/scripts/quantize_align_models.py --langs en zh ja --force
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

FORMAT_VERSION = 1


def default_align_dir() -> Path:
    if d := os.environ.get("RL_ALIGN_DIR"):
        return Path(d).expanduser()
    if d := os.environ.get("RL_MODEL_DIR"):
        return Path(d).expanduser() / "align"
    return Path.home() / ".cache" / "realtime-lyrics" / "models" / "align"


def quantize_one(language: str, align_dir: Path, out_dir: Path, *, mode: str, force: bool) -> None:
    try:
        import nncf
        import openvino as ov
    except ImportError as exc:  # pragma: no cover - environment guidance
        raise SystemExit(
            "error: quantization needs Python packages 'openvino' and 'nncf'; "
            "run via `uv run --with nncf python rust/scripts/quantize_align_models.py` "
            f"({exc})"
        ) from exc

    src_onnx = align_dir / f"wav2vec2_{language}.onnx"
    src_json = align_dir / f"wav2vec2_{language}.json"
    if not src_onnx.is_file() or not src_json.is_file():
        raise SystemExit(
            f"error: missing fp32 alignment assets for {language}: {src_onnx} / {src_json}; "
            "export them first with rust/scripts/export_align_models.py"
        )
    out_xml = out_dir / f"wav2vec2_{language}.int8.xml"
    out_bin = out_dir / f"wav2vec2_{language}.int8.bin"
    out_json = out_dir / f"wav2vec2_{language}.int8.json"
    if out_xml.is_file() and out_bin.is_file() and out_json.is_file() and not force:
        meta = json.loads(out_json.read_text(encoding="utf-8"))
        if (
            meta.get("format_version") == FORMAT_VERSION
            and meta.get("source_onnx") == src_onnx.name
            and meta.get("quantization_mode") == mode
        ):
            print(
                f"[align-quantize] {language}: already quantized ({out_xml.name}, "
                f"{out_bin.stat().st_size / 1e6:.1f} MB); use --force to rebuild"
            )
            return
        print(f"[align-quantize] {language}: existing output does not match current source/mode; rebuilding")

    modes = {
        "int8_asym": nncf.CompressWeightsMode.INT8_ASYM,
        "int8_sym": nncf.CompressWeightsMode.INT8_SYM,
    }
    if mode not in modes:
        raise SystemExit(f"error: unsupported mode {mode!r}; choose {', '.join(modes)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[align-quantize] {language}: loading {src_onnx.name} "
        f"({src_onnx.stat().st_size / 1e6:.1f} MB) ...",
        flush=True,
    )
    t0 = time.time()
    core = ov.Core()
    model = core.read_model(str(src_onnx))
    quantized = nncf.compress_weights(model, mode=modes[mode])

    # Save to temporary names first so an interrupted build never leaves a
    # truncated .xml/.bin pair that the runtime would auto-prefer.
    tmp_xml = out_dir / f".wav2vec2_{language}.int8.tmp.xml"
    tmp_bin = out_dir / f".wav2vec2_{language}.int8.tmp.bin"
    tmp_json = out_dir / f".wav2vec2_{language}.int8.tmp.json"
    for path in (tmp_xml, tmp_bin, tmp_json):
        path.unlink(missing_ok=True)
    ov.save_model(quantized, str(tmp_xml), compress_to_fp16=False)
    meta = json.loads(src_json.read_text(encoding="utf-8"))
    meta["format_version"] = meta.get("format_version") or FORMAT_VERSION
    meta["onnx"] = out_xml.name
    meta["source_onnx"] = src_onnx.name
    meta["backend"] = "openvino-nncf"
    meta["quantization"] = "int8_weights"
    meta["quantization_mode"] = mode
    tmp_json.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp_bin.replace(out_bin)
    tmp_xml.replace(out_xml)
    tmp_json.replace(out_json)

    src_mb = src_onnx.stat().st_size / 1e6
    out_mb = out_bin.stat().st_size / 1e6
    print(
        f"[align-quantize] {language}: wrote {out_xml.name} + {out_bin.name} "
        f"({out_mb:.1f} MB, {src_mb / out_mb:.1f}x smaller) + {out_json.name} "
        f"in {time.time() - t0:.1f}s (mode={mode})",
        flush=True,
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--align-dir",
        type=Path,
        default=None,
        help="Directory containing wav2vec2_<lang>.onnx/.json "
        "(default: $RL_ALIGN_DIR or $RL_MODEL_DIR/align or ~/.cache/realtime-lyrics/models/align)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for .int8.xml/.bin/.json (default: same as --align-dir)",
    )
    p.add_argument("--langs", nargs="+", default=["en", "zh", "ja"])
    p.add_argument(
        "--mode",
        default="int8_asym",
        choices=["int8_asym", "int8_sym"],
        help="NNCF weight compression mode (default: int8_asym; highest accuracy in local alignment tests)",
    )
    p.add_argument("--force", action="store_true", help="Rebuild even if quantized files exist")
    args = p.parse_args()

    align_dir = (args.align_dir or default_align_dir()).expanduser()
    out_dir = (args.out_dir or align_dir).expanduser()
    for lang in args.langs:
        quantize_one(lang, align_dir, out_dir, mode=args.mode, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
