#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""One-time asset build: export wav2vec2 CTC alignment models to ONNX + vocab JSON.

The Rust production pipeline (`lyrics-lrc-rs lrc --align auto|wav2vec2`) loads
these files with OpenVINO at runtime; Python is only needed for this asset build
(same role as exporting the SCNet ONNX core).

For each language it writes to ``--out-dir``:

    wav2vec2_<lang>.onnx   dynamic input [1, N] float32 normalized waveform
                           -> logits [1, T, V] float32
    wav2vec2_<lang>.json   model name, blank id, normalization flag, vocab

Default languages/models (same as the Python prototype's CTC alignment):
    en  facebook/wav2vec2-base-960h                  (~378 MB, Apache-2.0)
    zh  jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn (~1.27 GB, Apache-2.0)
    ja  reazon-research/japanese-wav2vec2-base-rs35kh (~387 MB, Apache-2.0)

Usage (from repo root):
    uv run python rust/scripts/export_align_models.py --out-dir ~/.cache/realtime-lyrics/models/align
    uv run python rust/scripts/export_align_models.py --langs en zh ja --force
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_MODELS = {
    "en": "facebook/wav2vec2-base-960h",
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "ja": "reazon-research/japanese-wav2vec2-base-rs35kh",
}


class _LogitsWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values).logits


def export_one(language: str, repo: str, out_dir: Path, *, force: bool = False, dummy_seconds: float = 2.0) -> dict:
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    onnx_path = out_dir / f"wav2vec2_{language}.onnx"
    meta_path = out_dir / f"wav2vec2_{language}.json"
    if onnx_path.is_file() and meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") == 1 and meta.get("model") == repo and meta.get("onnx") == onnx_path.name:
            print(f"[align-export] {language}: already exported ({onnx_path})")
            return meta

    print(f"[align-export] {language}: loading {repo} ...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(repo)
    model = Wav2Vec2ForCTC.from_pretrained(repo).eval()
    tokenizer = processor.tokenizer
    vocab = {str(k): int(v) for k, v in tokenizer.get_vocab().items()}
    blank_id = getattr(model.config, "pad_token_id", None)
    if blank_id is None:
        blank_id = getattr(tokenizer, "pad_token_id", 0) or 0
    do_normalize = bool(getattr(processor.feature_extractor, "do_normalize", True))

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_onnx = onnx_path.with_suffix(".onnx.part")
    wrapper = _LogitsWrapper(model).eval()
    dummy = torch.randn(1, int(16000 * dummy_seconds), dtype=torch.float32)
    with torch.no_grad():
        ref = wrapper(dummy)
    print(f"[align-export] {language}: torch logits {tuple(ref.shape)}; exporting ONNX ...", flush=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(tmp_onnx),
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "length"},
            "logits": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    tmp_onnx.replace(onnx_path)
    meta = {
        "format_version": 1,
        "language": language,
        "model": repo,
        "backend": "huggingface",
        "onnx": onnx_path.name,
        "sample_rate": 16000,
        "do_normalize": do_normalize,
        "blank_id": int(blank_id),
        "vocab": vocab,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(
        f"[align-export] {language}: wrote {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB) "
        f"+ {meta_path.name} (vocab={len(vocab)}, blank={blank_id}, normalize={do_normalize}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output directory (default: $RL_ALIGN_DIR or $RL_MODEL_DIR/align or ~/.cache/realtime-lyrics/models/align)")
    p.add_argument("--langs", nargs="+", default=["en", "zh", "ja"], choices=sorted(DEFAULT_MODELS))
    p.add_argument("--model", action="append", default=[], metavar="LANG=HF_REPO",
                   help="Override model repo for a language (repeatable), e.g. --model zh=some/repo")
    p.add_argument("--force", action="store_true", help="Re-export even if files exist")
    args = p.parse_args()

    if args.out_dir is not None:
        out_dir = args.out_dir.expanduser()
    elif (d := os.environ.get("RL_ALIGN_DIR")):
        out_dir = Path(d).expanduser()
    elif (d := os.environ.get("RL_MODEL_DIR")):
        out_dir = Path(d).expanduser() / "align"
    else:
        out_dir = Path.home() / ".cache" / "realtime-lyrics" / "models" / "align"

    models = dict(DEFAULT_MODELS)
    for override in args.model:
        if "=" not in override:
            p.error(f"--model expects LANG=REPO, got {override!r}")
        lang, repo = override.split("=", 1)
        models[lang] = repo

    for lang in args.langs:
        export_one(lang, models[lang], out_dir, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
