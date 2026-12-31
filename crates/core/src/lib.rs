// SPDX-License-Identifier: MIT OR Apache-2.0
//! # realtime-lyrics-core
//!
//! Library-first, offline lyric pipeline in Rust: decode an audio file, separate
//! vocals with SCNet (OpenVINO), transcribe with whisper.cpp (whisper-rs), group
//! timed units into lines, and render / atomically write a complete LRC file.
//!
//! There is intentionally **no partial/streaming/fragment output**: a
//! [`GenerationResult`] is produced only when the whole file has been processed.
//! Whisper DTW timestamps can optionally be refined by [`Wav2Vec2Aligner`]
//! (wav2vec2 CTC forced alignment on OpenVINO).
//!
//! ## Quick start
//!
//! ```no_run
//! use std::sync::Arc;
//! use realtime_lyrics_core::{
//!     LyricsPipeline, MetadataOverrides, NoopSeparator,
//!     ScnetConfig, ScnetOpenVinoSeparator, WhisperConfig, WhisperTranscriber,
//! };
//!
//! # fn main() -> Result<(), realtime_lyrics_core::Error> {
//! let separator = Arc::new(ScnetOpenVinoSeparator::new(ScnetConfig::default())?);
//! let transcriber = Arc::new(WhisperTranscriber::new(WhisperConfig::default().language(Some("zh")))?);
//! let pipeline = LyricsPipeline::builder()
//!     .separator(separator)
//!     .transcriber(transcriber)
//!     .build()?;
//!
//! let result = pipeline.generate_file(
//!     std::path::Path::new("song.flac"),
//!     &MetadataOverrides::new().title("Song"),
//! )?;
//! result.write_lrc("song.lrc")?; // complete file, atomically replaced
//! # Ok(()) }
//! ```
//!
//! For a smaller dependency / fenced environment, pass [`NoopSeparator`] to
//! transcribe the mix (or already-isolated vocals) directly.

pub mod align;
pub mod asr;
pub mod audio;
pub mod error;
pub mod lang;
pub mod line_builder;
pub mod lrc;
pub mod model;
pub mod paths;
pub mod pipeline;
pub mod punctuation;
pub mod quality;
pub mod reference;
pub mod separator;
pub mod ttml;
pub mod zh;

pub use align::{
    AlignDevice, AlignQuantization, FallbackAligner, LyricAligner, NoopAligner,
    Wav2Vec2AlignConfig, Wav2Vec2Aligner, clear_wav2vec2_model_cache,
};
pub use asr::{
    DtwPreset, Transcriber, WhisperConfig, WhisperDevice, WhisperTranscriber,
    clear_whisper_model_cache, compiled_gpu_backend, whisper_gpu_devices, whisper_system_info,
};
pub use audio::{AudioBuffer, AudioDecoder, SymphoniaDecoder};
pub use error::{Error, Result};
pub use lang::{detect_language_from_text, is_cjk, normalize_language_code};
pub use line_builder::{
    DEFAULT_LINE_GAP_S_CJK, DEFAULT_LINE_GAP_S_EN, DEFAULT_MAX_LINE_CHARS_CJK,
    DEFAULT_MAX_LINE_CHARS_EN, DEFAULT_MAX_LINE_S, DEFAULT_PHRASE_GAP_S,
    DEFAULT_PHRASE_MAX_CHARS_CJK, DEFAULT_PHRASE_MAX_CHARS_EN, LineBuildOptions, PauseMap,
    build_lines, build_lines_from_segments, group_words_by_phrase, split_lines_by_phrase,
};
pub use lrc::{
    LrcRenderOptions, LrcStyle, WriteReport, format_lrc_timestamp, render_lrc,
    render_lrc_with_options, write_lrc_atomic, write_lrc_atomic_with_options,
};
pub use model::{
    LyricLine, LyricsDocument, LyricsMetadata, MetadataOverrides, TimedWord, TranscriptSegment,
    Transcription,
};
pub use paths::{
    default_align_model_dir, default_scnet_onnx_path, default_whisper_model_path, model_dir,
};
pub use pipeline::{
    GenerationResult, LyricsPipeline, LyricsPipelineBuilder, PipelineStats, decode_file,
    default_lrc_path, default_ttml_path, instrumental_marker_text,
};
pub use punctuation::restore_punctuation;
pub use quality::{
    LineMetrics, LineQuality, LowConfidenceAction, ReferenceQualityConfig, VocalActivity,
    evaluate_line, measure_line,
};
pub use reference::{decode_lyrics_bytes, parse_reference_lyrics, parse_reference_lyrics_file};
pub use separator::scnet::{
    ScnetConfig, ScnetDevice, ScnetOpenVinoSeparator, clear_scnet_model_cache,
};
pub use separator::{NoopSeparator, VocalSeparator};
pub use ttml::{
    TtmlRenderOptions, TtmlStyle, format_ttml_time, render_ttml, render_ttml_with_options,
    write_ttml_atomic, write_ttml_atomic_with_options,
};
pub use zh::{ChineseConversion, convert_chinese, to_simplified, to_traditional};

/// Clear process-wide cached SCNet / whisper.cpp / wav2vec2 models. Existing
/// pipeline/component instances keep their loaded `Arc`s; new constructions
/// will reload from disk. Useful for tests or long-lived services that need to
/// release cached models.
pub fn clear_model_caches() {
    clear_scnet_model_cache();
    clear_whisper_model_cache();
    clear_wav2vec2_model_cache();
}

/// Crate version, also written into generated documents' metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
