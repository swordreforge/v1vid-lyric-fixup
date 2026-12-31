// SPDX-License-Identifier: MIT OR Apache-2.0
//! Vocal separation abstraction and the SCNet OpenVINO backend.

use crate::audio::AudioBuffer;
use crate::error::Result;

pub mod scnet;

pub use scnet::{ScnetConfig, ScnetDevice, ScnetOpenVinoSeparator, default_scnet_onnx_path};

/// Port for vocal separation. Implementations accept any decoded input and
/// return a vocal (or pass-through) buffer; the pipeline converts the result to
/// mono 16 kHz for transcription.
pub trait VocalSeparator: Send + Sync {
    fn separate(&self, input: &AudioBuffer) -> Result<AudioBuffer>;
    fn name(&self) -> &str;
}

/// Pass-through separator: the pipeline transcribes the input mix directly.
/// Useful for library tests and for already-isolated vocals.
#[derive(Debug, Clone, Default)]
pub struct NoopSeparator;

impl VocalSeparator for NoopSeparator {
    fn separate(&self, input: &AudioBuffer) -> Result<AudioBuffer> {
        Ok(input.clone())
    }

    fn name(&self) -> &str {
        "none"
    }
}
