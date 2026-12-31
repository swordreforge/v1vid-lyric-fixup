# Releasing the Rust workspace

The public release scope is **`rust/` only**, licensed under **MIT OR
Apache-2.0** (`LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`). The Python prototype,
model weights, and internal benchmark assets/results are not part of the
public release.

## What is included

- `crates/core` (`realtime-lyrics-core`) and `crates/cli` (`lyrics-lrc-rs`)
- `scripts/` setup/build/asset helpers (build tools are not runtime dependencies)
- `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`
- `THIRD_PARTY_NOTICES.md` + `licenses/` (generated Rust crate license texts,
  overrides, OpenVINO license/third-party notices)
- `README.md`, `RELEASING.md`, `Cargo.toml`, `Cargo.lock`

## What is excluded from the public source archive

- `benchmarks/` — internal reference lyrics, audio-derived results and summary
  files contain third-party copyrighted lyric text. They are kept internal and
  excluded by `.gitattributes` (`export-ignore`) and the release script.
- Model weights / exported ONNX / GGML / quantized OpenVINO IR (not stored in
  this workspace; fetched by `scripts/prepare_models.sh`).
- Python prototype, `.venv/`, `target/`.

## Create a source archive

From the repository root (on a committed revision):

```bash
rust/scripts/make_release_archive.sh /path/to/realtime-lyrics-rust.tar.gz
```

The script uses `git archive`, verifies no `benchmarks/` entries are present,
and checks that the license/notice files are included. If publishing as a
separate git repository instead of an archive, copy only the contents of
`rust/` **without** `benchmarks/` (or use a fresh repo initialized from the
archive); do not push the internal Python/benchmark git history.

## Before distributing binaries

1. Run `python3 rust/scripts/generate_rust_licenses.py` after dependency changes
   and verify `licenses/THIRD_PARTY_LICENSES.md`.
2. Run `rust/scripts/stage_openvino_runtime.sh` and ship the staged runtime's
   `licenses/openvino/` along with the shared libraries (`THIRD_PARTY_NOTICES.md`
   also documents OpenVINO's Apache-2.0 and third-party notices).
3. Include `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`
   and `licenses/` in the binary/installer archive.
4. `symphonia*` is MPL-2.0: make corresponding source available (upstream
   crates are unmodified; include URLs/version or source) and include MPL-2.0
   text from the license bundle.
5. Model weights are not included. If you bundle wav2vec2/Whisper/SCNet assets,
   add their upstream license/attribution and resolve the SCNet/MUSDB18
   training-data terms documented in `THIRD_PARTY_NOTICES.md`.
