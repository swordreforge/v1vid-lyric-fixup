# Third-Party Notices — realtime-lyrics Rust workspace

This file covers the Rust workspace (`realtime-lyrics-core`, `lyrics-lrc-rs`)
distributed from `rust/`. The Python prototype and the internal
`benchmarks/` fixtures/results are **not** part of the public Rust release
(see `RELEASING.md`).

The project itself is licensed under **MIT OR Apache-2.0**; see `LICENSE-MIT`
and `LICENSE-APACHE`.

## Third-party code / data included in this distribution

| Component | License | Notes |
|---|---|---|
| Rust crates (122 third-party crates resolved by `Cargo.lock`) | MIT / Apache-2.0 / BSD-3-Clause / ISC / MPL-2.0 / Unlicense / Zlib / Unicode-3.0 | Full crate table, copyright notices and license texts: [`licenses/THIRD_PARTY_LICENSES.md`](licenses/THIRD_PARTY_LICENSES.md). Regenerate with `python3 scripts/generate_rust_licenses.py`. |
| `symphonia` + 15 companion crates (0.6.1) | **MPL-2.0** | File-level weak copyleft. Unmodified upstream sources are available at https://github.com/pdeljanov/Symphonia and crates.io; binary distributors must include the MPL-2.0 text and make corresponding source available. See crate rows in the license bundle. |
| `whisper-rs` 0.16.0 / `whisper-rs-sys` 0.15.0 | Unlicense | Rust bindings; see license bundle. |
| `whisper.cpp` (source vendored inside `whisper-rs-sys`) | MIT, Copyright (c) 2023-2024 The ggml authors | Full text included in the license bundle (`whisper.cpp-LICENSE` section) and below. |
| OpenCC dictionary data (embedded in `realtime-lyrics-core`: `dictionaries/opencc/{TS,ST}Phrases.txt`, `{TS,ST}Characters.txt`) | Apache-2.0 | Copyright OpenCC / OpenCC-Python (see `crates/core/dictionaries/opencc/LICENSE.txt` and `NOTICE.txt`, included in the crate and release archive). |
| CTC forced-alignment approach/trellis adapted from WhisperX | BSD-2-Clause, Copyright (c) 2024 Max Bain | Applies to `crates/core/src/align/wav2vec2.rs` (Rust port of the Python prototype, which in turn adapted WhisperX's alignment approach). Full text below. |
| OpenVINO runtime (staged separately by `scripts/stage_openvino_runtime.sh`) | Apache-2.0 | Not bundled in the source repo. The staging script copies the OpenVINO `licenses/` tree (LICENSE + oneDNN/TBB/runtime third-party programs) to `<runtime>/licenses/openvino/`; a copy from the validated 2026.5.1 wheel is in `licenses/openvino/`. If you redistribute a binary + runtime, include that directory. |
| Vulkan loader / ICD (optional `--features vulkan` build) | System distribution licenses (loader Apache-2.0; Mesa Intel driver MIT) | Dynamic system dependency (`libvulkan.so.1`), not bundled. `glslc`/headers are build-time tools only. |

## Model weights and model assets (not distributed in the source repo)

Model weights, ONNX exports, GGML files and quantized OpenVINO IR models are
**not committed** to the Rust workspace. Scripts download/derive them at setup
time. If you distribute them in a binary bundle, container or model archive,
include the applicable upstream license/attribution and verify the model
terms for your use case:

| Model / asset | Upstream / license | Status / notes |
|---|---|---|
| `facebook/wav2vec2-base-960h` (en alignment) | Hugging Face model card: Apache-2.0 | Include Apache-2.0 license/attribution if redistributing the exported ONNX/INT8 IR. |
| `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` (zh alignment) | Hugging Face model card: Apache-2.0 | Same. |
| `reazon-research/japanese-wav2vec2-base-rs35kh` (ja alignment) | Hugging Face model card: Apache-2.0 | Same. |
| Whisper GGML `ggml-large-v3-turbo-q5_0.bin` | OpenAI Whisper weights: MIT; `ggerganov/whisper.cpp` conversion | Keep upstream attribution/license when redistributing. |
| faster-whisper weights (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, `Systran/faster-whisper-small`, ...) | Hugging Face model cards: MIT (converted from OpenAI Whisper) | Python-only prototype; not used by the Rust runtime. |
| SCNet fixed-window ONNX core / SCNet pretrained weights | SCNet code: MIT, Copyright (c) 2024 starrytong; MSST code: MIT, Copyright (c) 2024 Roman Solovyev (ZFTurbo). The SCNet authors confirmed released SCNet/SCNet-large weights are MIT (https://github.com/starrytong/SCNet/issues/35). | The checkpoint downloaded by the Python setup is `scnet_checkpoint_musdb18.ckpt` from ZFTurbo/MSST release v.1.0.6. It was trained on MUSDB18, whose dataset terms are educational/non-commercial and include CC BY-NC-SA tracks; whether dataset terms reach the weights is unsettled. Obtain written confirmation or legal review before commercial redistribution; preserve SCNet/MSST attribution and any license texts when redistributing the ONNX or checkpoint. |

## Full text: WhisperX BSD-2-Clause

```text
BSD 2-Clause License

Copyright (c) 2024, Max Bain

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Full text: whisper.cpp MIT

```text
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
