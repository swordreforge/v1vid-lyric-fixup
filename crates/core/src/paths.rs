// SPDX-License-Identifier: MIT OR Apache-2.0
//! Default model locations. No network downloads happen in v1; assets are
//! prepared once (see `rust/README.md`) and resolved from these paths/env vars.

use std::path::PathBuf;

/// User home directory (`HOME`, falling back to `USERPROFILE`).
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// Model directory: `$RL_MODEL_DIR` or `~/.cache/realtime-lyrics/models`.
pub fn model_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("RL_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("realtime-lyrics")
        .join("models")
}

/// Default SCNet fixed-window ONNX core (exported once from the Python prototype).
/// Override with `$RL_SCNET_ONNX` or pass an explicit path in [`crate::separator::ScnetConfig`].
pub fn default_scnet_onnx_path() -> PathBuf {
    if let Some(path) = std::env::var_os("RL_SCNET_ONNX") {
        return PathBuf::from(path);
    }
    model_dir()
        .join("scnet_openvino")
        .join("scnet_core_w220500.onnx")
}

/// Default whisper.cpp GGML model path.
/// Override with `$RL_WHISPER_MODEL` or pass an explicit path to the transcriber.
pub fn default_whisper_model_path() -> PathBuf {
    if let Some(path) = std::env::var_os("RL_WHISPER_MODEL") {
        return PathBuf::from(path);
    }
    model_dir()
        .join("whisper")
        .join("ggml-large-v3-turbo-q5_0.bin")
}

/// Directory holding exported wav2vec2 CTC alignment models:
/// `$RL_ALIGN_DIR`, else `$RL_MODEL_DIR/align`, else `~/.cache/realtime-lyrics/models/align`.
pub fn default_align_model_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("RL_ALIGN_DIR") {
        return PathBuf::from(dir);
    }
    model_dir().join("align")
}

/// Default OpenVINO runtime staging directory used by the CLI's automatic
/// re-exec helper (`LD_LIBRARY_PATH` / `OPENVINO_INSTALL_DIR`).
pub fn default_openvino_runtime_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("RL_OPENVINO_RUNTIME") {
        return PathBuf::from(dir);
    }
    home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("realtime-lyrics")
        .join("openvino-runtime")
}

/// Default root for OpenVINO compiled-model caches:
/// `$RL_OPENVINO_CACHE_DIR` (set to `off`/`none`/`0` to disable caching), else
/// `~/.cache/realtime-lyrics/openvino-cache`. Model-specific subdirectories
/// (`scnet/`, `align/`) are used to keep compiled artifacts separate.
pub fn default_openvino_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("RL_OPENVINO_CACHE_DIR") {
        if dir.is_empty() {
            return None;
        }
        if let Some(text) = dir.to_str() {
            if matches!(
                text.trim().to_ascii_lowercase().as_str(),
                "off" | "none" | "0"
            ) {
                return None;
            }
        }
        return Some(PathBuf::from(dir));
    }
    Some(
        home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".cache")
            .join("realtime-lyrics")
            .join("openvino-cache"),
    )
}

/// SCNet compiled-model cache directory (default: `<openvino cache>/scnet`).
pub fn default_scnet_cache_dir() -> Option<PathBuf> {
    default_openvino_cache_dir().map(|dir| dir.join("scnet"))
}

/// wav2vec2 alignment compiled-model cache directory (default: `<openvino cache>/align`).
pub fn default_align_cache_dir() -> Option<PathBuf> {
    default_openvino_cache_dir().map(|dir| dir.join("align"))
}
