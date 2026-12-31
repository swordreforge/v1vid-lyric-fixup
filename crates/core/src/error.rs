// SPDX-License-Identifier: MIT OR Apache-2.0
//! Error types for the offline lyric pipeline.

use std::path::PathBuf;

/// All errors returned by `realtime-lyrics-core`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid audio for {path}: {message}")]
    Audio { path: PathBuf, message: String },

    #[error("model error: {0}")]
    Model(String),

    #[error("vocal separation failed: {0}")]
    Separation(String),

    #[error("transcription failed: {0}")]
    Transcription(String),

    #[error("forced alignment failed: {0}")]
    Alignment(String),

    #[error("invalid configuration: {0}")]
    Config(String),

    #[error("no lyrics were recognized in the audio")]
    NoLyrics,
}

pub type Result<T> = std::result::Result<T, Error>;
