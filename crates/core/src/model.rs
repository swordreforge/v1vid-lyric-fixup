// SPDX-License-Identifier: MIT OR Apache-2.0
//! Public data model shared by the pipeline, the LRC writer and library users.

use serde::{Deserialize, Serialize};

/// One timed transcription unit.
///
/// * For spaced languages (English etc.) `text` is a full word, including any
///   attached punctuation.
/// * For Chinese / Japanese `text` is one character (or a single punctuation
///   mark) so line-building has fine-grained char counts and timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimedWord {
    pub text: String,
    /// Start time in seconds from the beginning of the audio.
    pub start_s: f64,
    /// Estimated end time in seconds.
    pub end_s: f64,
    /// Optional model confidence in `[0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// For CJK output: whether the source inserted whitespace before this unit
    /// (used when joining line text, not counted as a timed unit).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub space_before: bool,
    /// Whether this unit begins a new tokenizable word (true for the first
    /// character of each CJK token and for every word in spaced languages).
    /// Line breaking uses this to avoid splitting inside a multi-character word.
    #[serde(default = "default_word_start", skip_serializing_if = "is_word_start")]
    pub word_start: bool,
    /// Index into `Transcription::segments` this unit came from (used by forced
    /// alignment to group words per Whisper segment). Not rendered in LRC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_index: Option<usize>,
}

fn default_word_start() -> bool {
    true
}

fn is_word_start(value: &bool) -> bool {
    *value
}

impl TimedWord {
    pub fn new(text: impl Into<String>, start_s: f64, end_s: f64) -> Self {
        Self {
            text: text.into(),
            start_s,
            end_s,
            confidence: None,
            space_before: false,
            word_start: true,
            segment_index: None,
        }
    }

    pub fn with_confidence(mut self, confidence: f32) -> Self {
        self.confidence = Some(confidence);
        self
    }

    pub fn with_space_before(mut self, space_before: bool) -> Self {
        self.space_before = space_before;
        self
    }

    pub fn with_word_start(mut self, word_start: bool) -> Self {
        self.word_start = word_start;
        self
    }

    pub fn with_segment_index(mut self, segment_index: usize) -> Self {
        self.segment_index = Some(segment_index);
        self
    }

    pub fn shifted(&self, offset_s: f64) -> Self {
        let start = (self.start_s + offset_s).max(0.0);
        let end = (self.end_s + offset_s).max(start);
        Self {
            text: self.text.clone(),
            start_s: start,
            end_s: end,
            confidence: self.confidence,
            space_before: self.space_before,
            word_start: self.word_start,
            segment_index: self.segment_index,
        }
    }
}

/// One complete LRC line: a timed group of words / characters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricLine {
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
    pub words: Vec<TimedWord>,
}

/// Optional LRC header metadata. All fields are optional; empty values are not written.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LyricsMetadata {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub by: Option<String>,
    pub language: Option<String>,
    /// Total audio duration in seconds; written as `[length:mm:ss]` when present.
    pub duration_s: Option<f64>,
    /// Source file path (informational; kept in JSON dumps, not rendered in LRC).
    pub source: Option<String>,
    /// Generator string (informational).
    pub generator: Option<String>,
}

/// The complete output of the pipeline: metadata + ordered lyric lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricsDocument {
    pub metadata: LyricsMetadata,
    pub lines: Vec<LyricLine>,
}

impl LyricsDocument {
    pub fn new(metadata: LyricsMetadata, lines: Vec<LyricLine>) -> Self {
        Self { metadata, lines }
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn word_count(&self) -> usize {
        self.lines.iter().map(|l| l.words.len()).sum()
    }
}

/// Transcription output produced by a [`crate::asr::Transcriber`].
#[derive(Debug, Clone, Default)]
pub struct Transcription {
    /// Full recognized text (segments joined with spaces, as produced by Whisper).
    pub text: String,
    /// Language code detected / requested (e.g. `zh`, `en`, `ja`).
    pub language: Option<String>,
    /// Whisper-style coarse segments.
    pub segments: Vec<TranscriptSegment>,
    /// Fine-grained timed units consumed by the line builder.
    pub words: Vec<TimedWord>,
    /// Duration of the audio that was transcribed, in seconds.
    pub duration_s: f64,
}

#[derive(Debug, Clone)]
pub struct TranscriptSegment {
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
}

impl Transcription {
    pub fn is_empty(&self) -> bool {
        self.words.is_empty() && self.segments.is_empty() && self.text.trim().is_empty()
    }
}

/// Metadata the caller can attach to a generation request.
#[derive(Debug, Clone, Default)]
pub struct MetadataOverrides {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub by: Option<String>,
}

impl MetadataOverrides {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn title(mut self, value: impl Into<String>) -> Self {
        self.title = Some(value.into());
        self
    }

    pub fn artist(mut self, value: impl Into<String>) -> Self {
        self.artist = Some(value.into());
        self
    }

    pub fn album(mut self, value: impl Into<String>) -> Self {
        self.album = Some(value.into());
        self
    }

    pub fn by(mut self, value: impl Into<String>) -> Self {
        self.by = Some(value.into());
        self
    }
}
