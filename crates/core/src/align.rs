// SPDX-License-Identifier: MIT OR Apache-2.0
//! Forced alignment (CTC / wav2vec2).
//!
//! [`Wav2Vec2Aligner`] refines Whisper DTW word/character timestamps with a
//! wav2vec2 CTC model running on OpenVINO. [`FallbackAligner`] wraps any aligner
//! and keeps the original Whisper timestamps with a warning if alignment fails
//! (used by the CLI's `--align auto` mode). [`NoopAligner`] is the pass-through
//! default for library users.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::model::Transcription;

pub mod wav2vec2;

pub use wav2vec2::{
    AlignDevice, AlignQuantization, Wav2Vec2AlignConfig, Wav2Vec2Aligner,
    clear_wav2vec2_model_cache,
};

/// Refine word/character timestamps of a transcription using the vocal audio.
///
/// The input audio is mono 16 kHz; the returned transcription must contain
/// valid UTF-8 `TimedWord`s (the pipeline will rebuild lines from them).
pub trait LyricAligner: Send + Sync {
    fn align(&self, audio_16k_mono: &[f32], transcription: Transcription) -> Result<Transcription>;

    /// Align known reference lyric lines (one non-empty line per string, in
    /// singing order) directly to the audio, skipping speech recognition.
    ///
    /// Returns a [`Transcription`] with one [`crate::model::TranscriptSegment`]
    /// per non-empty reference line and timed words whose `segment_index` is
    /// the line index. The default implementation reports unsupported; only
    /// aligners with a reference-aware alignment strategy need to override it.
    fn align_lyrics(
        &self,
        _audio_16k_mono: &[f32],
        _lines: &[String],
        _language: Option<&str>,
    ) -> Result<Transcription> {
        Err(Error::Alignment(format!(
            "aligner {} does not support reference lyrics alignment",
            self.name()
        )))
    }

    fn name(&self) -> &str;
}

/// Pass-through aligner used by default (Whisper DTW timestamps only).
#[derive(Debug, Clone, Default)]
pub struct NoopAligner;

impl LyricAligner for NoopAligner {
    fn align(
        &self,
        _audio_16k_mono: &[f32],
        transcription: Transcription,
    ) -> Result<Transcription> {
        Ok(transcription)
    }

    fn name(&self) -> &str {
        "none"
    }
}

/// Best-effort wrapper: on alignment failure logs a warning and returns the
/// original transcription unchanged. Useful for `--align auto` so a missing or
/// broken alignment asset never blocks producing the LRC.
pub struct FallbackAligner {
    inner: Arc<dyn LyricAligner>,
}

impl std::fmt::Debug for FallbackAligner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FallbackAligner")
            .field("inner", &self.inner.name())
            .finish()
    }
}

impl FallbackAligner {
    pub fn new(inner: Arc<dyn LyricAligner>) -> Self {
        Self { inner }
    }
}

impl LyricAligner for FallbackAligner {
    fn align(&self, audio_16k_mono: &[f32], transcription: Transcription) -> Result<Transcription> {
        let original = transcription.clone();
        match self.inner.align(audio_16k_mono, transcription) {
            Ok(aligned) => Ok(aligned),
            Err(err) => {
                tracing::warn!(
                    aligner = self.inner.name(),
                    error = %err,
                    "forced alignment failed; keeping Whisper timestamps"
                );
                Ok(original)
            }
        }
    }

    fn name(&self) -> &str {
        "wav2vec2-auto"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::model::{TimedWord, Transcription};

    struct FailingAligner;
    impl LyricAligner for FailingAligner {
        fn align(&self, _audio: &[f32], _t: Transcription) -> Result<Transcription> {
            Err(Error::Alignment("synthetic failure".into()))
        }
        fn name(&self) -> &str {
            "failing"
        }
    }

    struct ShiftAligner;
    impl LyricAligner for ShiftAligner {
        fn align(&self, _audio: &[f32], mut t: Transcription) -> Result<Transcription> {
            for w in &mut t.words {
                w.start_s += 0.25;
            }
            Ok(t)
        }
        fn name(&self) -> &str {
            "shift"
        }
    }

    fn sample() -> Transcription {
        Transcription {
            words: vec![TimedWord::new("hi", 1.0, 1.5)],
            language: Some("en".into()),
            ..Default::default()
        }
    }

    #[test]
    fn fallback_keeps_whisper_timings_on_alignment_error() {
        let aligner = FallbackAligner::new(Arc::new(FailingAligner));
        assert_eq!(aligner.name(), "wav2vec2-auto");
        let out = aligner.align(&[0.0; 1600], sample()).unwrap();
        assert_eq!(out.words[0].start_s, 1.0);
        assert_eq!(out.words[0].end_s, 1.5);
    }

    #[test]
    fn fallback_returns_inner_result_when_it_succeeds() {
        let aligner = FallbackAligner::new(Arc::new(ShiftAligner));
        let out = aligner.align(&[0.0; 1600], sample()).unwrap();
        assert!((out.words[0].start_s - 1.25).abs() < 1e-9);
    }

    #[test]
    fn default_align_lyrics_reports_unsupported() {
        let err = NoopAligner
            .align_lyrics(&[], &["hello".to_string()], Some("en"))
            .unwrap_err();
        assert!(matches!(err, Error::Alignment(_)));
        assert!(
            err.to_string()
                .contains("does not support reference lyrics")
        );
    }

    #[test]
    fn noop_aligner_is_identity() {
        let out = NoopAligner.align(&[], sample()).unwrap();
        assert_eq!(out.words[0].start_s, 1.0);
        assert_eq!(NoopAligner.name(), "none");
    }
}
