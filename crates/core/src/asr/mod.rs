// SPDX-License-Identifier: MIT OR Apache-2.0
//! Speech-to-text abstraction and the whisper.cpp backend.

use crate::audio::AudioBuffer;
use crate::error::Result;
use crate::model::Transcription;

pub mod whisper;

pub use whisper::{
    DtwPreset, WhisperConfig, WhisperDevice, WhisperGpuDevice, WhisperRuntimeInfo,
    WhisperTranscriber, clear_whisper_model_cache, compiled_gpu_backend, whisper_gpu_devices,
    whisper_system_info,
};

/// Port for lyric transcription. Implementations receive the vocal audio (the
/// pipeline normally passes 16 kHz mono) and return timed units plus segments.
pub trait Transcriber: Send + Sync {
    fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription>;
    fn name(&self) -> &str;
    /// Optional backend/device label for diagnostics and JSON stats (e.g.
    /// `"vulkan:0 Intel(R) Arc(tm) Graphics (MTL)"` or `"cpu"`).
    fn backend_info(&self) -> Option<String> {
        None
    }
}
