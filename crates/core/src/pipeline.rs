// SPDX-License-Identifier: MIT OR Apache-2.0
//! Library-first offline lyric pipeline.
//!
//! Flow (whole-file output only):
//! ```text
//! audio file -> decode (Symphonia) -> vocals (VocalSeparator)
//!            -> mono 16 kHz -> transcribe (Transcriber) -> optional align (LyricAligner)
//!            -> pause map -> line grouping -> LyricsDocument -> atomic LRC write
//! ```
//! Reference-lyrics mode (`generate_*_with_reference_lyrics`) skips the
//! transcriber and aligns the supplied lyric lines directly with
//! [`LyricAligner::align_lyrics`], keeping one LRC line per reference line.
//!
//! There is no partial/fragment output: the pipeline returns one complete
//! [`LyricsDocument`] only after all stages succeed.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::align::{LyricAligner, NoopAligner};
use crate::asr::Transcriber;
use crate::audio::{AudioBuffer, AudioDecoder, SymphoniaDecoder};
use crate::error::{Error, Result};
use crate::lang::{detect_language_from_text, is_cjk, normalize_language_code};
use crate::line_builder::{
    LineBuildOptions, PauseMap, build_lines, build_lines_from_segments, split_lines_by_phrase,
};
use crate::lrc::{
    LrcRenderOptions, WriteReport, render_lrc, render_lrc_with_options, write_lrc_atomic,
    write_lrc_atomic_with_options,
};
use crate::model::{
    LyricLine, LyricsDocument, LyricsMetadata, MetadataOverrides, TimedWord, Transcription,
};
use crate::punctuation::restore_punctuation;
use crate::quality::{
    LowConfidenceAction, ReferenceQualityConfig, VocalActivity, evaluate_line, measure_line,
};
use crate::separator::VocalSeparator;
use crate::ttml::{
    TtmlRenderOptions, render_ttml, render_ttml_with_options, write_ttml_atomic,
    write_ttml_atomic_with_options,
};
use crate::zh::{ChineseConversion, convert_line_words};

/// Per-stage timings and summary counters, returned alongside every document.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PipelineStats {
    pub audio_duration_s: f64,
    pub decode_s: f64,
    pub separate_s: f64,
    pub asr_prepare_s: f64,
    pub transcribe_s: f64,
    pub align_s: f64,
    pub group_s: f64,
    pub total_s: f64,
    pub separator: String,
    pub transcriber: String,
    /// Backend/device label reported by the transcriber (e.g. `cpu` or
    /// `vulkan:0 Intel(R) Arc(tm) Graphics (MTL)`); absent in reference-only mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcriber_backend: Option<String>,
    pub aligner: String,
    pub language: Option<String>,
    pub words: usize,
    pub lines: usize,
    /// Reference-lyrics mode: lines flagged by the CTC-confidence / vocal-energy
    /// quality check (kept when action is `warn`, removed when action is `drop`).
    #[serde(default)]
    pub low_confidence_lines: usize,
    /// Reference-lyrics mode: lines removed by the quality check (`--low-confidence-lines drop`).
    #[serde(default)]
    pub dropped_lines: usize,
    /// Reference + ASR hybrid mode: lines added from ASR because they were
    /// missing from the reference lyrics (`--lyrics-hybrid`).
    #[serde(default)]
    pub filled_lines: usize,
    /// Reference + ASR hybrid mode: ASR-filled lines rejected after combined
    /// alignment by the CTC-confidence / vocal-energy validation.
    #[serde(default)]
    pub rejected_fill_lines: usize,
    /// ASR mode: no usable lyric text was recognized; a complete instrumental
    /// marker line was emitted instead of failing with an empty result.
    #[serde(default)]
    pub instrumental: bool,
}

/// Result of a pipeline run: the complete document, the raw transcription
/// (useful for debugging/tooling) and timings.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub document: LyricsDocument,
    pub transcription: Transcription,
    pub stats: PipelineStats,
}

impl GenerationResult {
    /// Render the complete LRC text (same as what [`Self::write_lrc`] writes).
    pub fn render_lrc(&self) -> String {
        render_lrc(&self.document)
    }

    /// Render the complete LRC text in the requested style (standard/enhanced).
    pub fn render_lrc_with_options(&self, options: &LrcRenderOptions) -> String {
        render_lrc_with_options(&self.document, options)
    }

    /// Atomically write the complete LRC file to `path`.
    pub fn write_lrc(&self, path: impl AsRef<Path>) -> Result<WriteReport> {
        write_lrc_atomic(&self.document, path)
    }

    /// Atomically write the complete LRC file in the requested style.
    pub fn write_lrc_with_options(
        &self,
        path: impl AsRef<Path>,
        options: &LrcRenderOptions,
    ) -> Result<WriteReport> {
        write_lrc_atomic_with_options(&self.document, path, options)
    }

    /// Render the complete W3C TTML2 document (line-level paragraphs).
    pub fn render_ttml(&self) -> String {
        render_ttml(&self.document)
    }

    /// Render the complete W3C TTML2 document with the requested inline style.
    pub fn render_ttml_with_options(&self, options: &TtmlRenderOptions) -> String {
        render_ttml_with_options(&self.document, options)
    }

    /// Atomically write the complete W3C TTML2 file to `path`.
    pub fn write_ttml(&self, path: impl AsRef<Path>) -> Result<WriteReport> {
        write_ttml_atomic(&self.document, path)
    }

    /// Atomically write the complete W3C TTML2 file with inline timing spans.
    pub fn write_ttml_with_options(
        &self,
        path: impl AsRef<Path>,
        options: &TtmlRenderOptions,
    ) -> Result<WriteReport> {
        write_ttml_atomic_with_options(&self.document, path, options)
    }
}

/// Marker text used when ASR mode detects an instrumental/pure-music track
/// (no usable lyric words recognized). Language-aware defaults: Simplified
/// Chinese, Japanese, or English.
pub fn instrumental_marker_text(language: Option<&str>) -> &'static str {
    match normalize_language_code(language).as_deref() {
        Some("zh") => "♪ 纯音乐，请欣赏",
        Some("ja") => "♪ インストゥルメンタル",
        _ => "♪ Instrumental",
    }
}

fn instrumental_marker_line(language: Option<&str>, duration_s: f64) -> LyricLine {
    let end_s = if duration_s.is_finite() && duration_s > 0.0 {
        duration_s
    } else {
        0.0
    };
    LyricLine {
        start_s: 0.0,
        end_s,
        text: instrumental_marker_text(language).to_string(),
        words: Vec::new(),
    }
}

/// Composable offline lyric pipeline. Cheap to share behind an `Arc`; all
/// stages are behind `&self` and synchronize internally as needed.
pub struct LyricsPipeline {
    decoder: Arc<dyn AudioDecoder>,
    separator: Arc<dyn VocalSeparator>,
    /// Optional: required for speech-recognition mode, not for reference-lyrics mode.
    transcriber: Option<Arc<dyn Transcriber>>,
    aligner: Arc<dyn LyricAligner>,
    line_options: LineBuildOptions,
    reference_quality: ReferenceQualityConfig,
    /// Reference + ASR hybrid: insert lines ASR finds outside the reference.
    fill_missing_reference_lines: bool,
    /// Chinese script conversion applied to output lines.
    chinese_conversion: ChineseConversion,
}

impl std::fmt::Debug for LyricsPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LyricsPipeline")
            .field("decoder", &self.decoder.name())
            .field("separator", &self.separator.name())
            .field("transcriber", &self.transcriber.as_ref().map(|t| t.name()))
            .field("aligner", &self.aligner.name())
            .field("line_options", &self.line_options)
            .field("reference_quality", &self.reference_quality)
            .field(
                "fill_missing_reference_lines",
                &self.fill_missing_reference_lines,
            )
            .field("chinese_conversion", &self.chinese_conversion)
            .finish()
    }
}

/// Builder for [`LyricsPipeline`]. Required: `separator` (and a `transcriber`
/// unless only reference-lyrics mode will be used).
/// Defaults: Symphonia decoder, no-op aligner, and default line options.
pub struct LyricsPipelineBuilder {
    decoder: Option<Arc<dyn AudioDecoder>>,
    separator: Option<Arc<dyn VocalSeparator>>,
    transcriber: Option<Arc<dyn Transcriber>>,
    aligner: Option<Arc<dyn LyricAligner>>,
    line_options: LineBuildOptions,
    reference_quality: ReferenceQualityConfig,
    fill_missing_reference_lines: bool,
    chinese_conversion: ChineseConversion,
}

/// Apply optional phrase splitting and Chinese script conversion to final lines.
fn finalize_lines(
    mut lines: Vec<LyricLine>,
    options: &LineBuildOptions,
    conversion: ChineseConversion,
    reference_mode: bool,
    pauses: Option<&PauseMap>,
) -> Vec<LyricLine> {
    let language = options.language.as_deref();
    if options.restore_punctuation && !lines.is_empty() {
        let changed = restore_punctuation(&mut lines, pauses, language, options.punctuation_gap_s);
        tracing::info!(
            lines = changed,
            "restored heuristic punctuation at pauses/line ends"
        );
    }
    let resolved = conversion.resolve(language, reference_mode);
    if resolved != ChineseConversion::Off && !lines.is_empty() {
        let cjk = is_cjk(language);
        for line in &mut lines {
            line.text = convert_line_words(&line.text, &mut line.words, cjk, resolved);
        }
        tracing::info!(
            conversion = resolved.as_str(),
            lines = lines.len(),
            "applied Chinese script conversion"
        );
    }
    if options.split_lines {
        lines = split_lines_by_phrase(
            &lines,
            language,
            options.phrase_gap_s,
            options.phrase_max_chars,
        );
    }
    lines
}

impl LyricsPipeline {
    pub fn builder() -> LyricsPipelineBuilder {
        LyricsPipelineBuilder {
            decoder: None,
            separator: None,
            transcriber: None,
            aligner: None,
            line_options: LineBuildOptions::default(),
            reference_quality: ReferenceQualityConfig::default(),
            fill_missing_reference_lines: false,
            chinese_conversion: ChineseConversion::Auto,
        }
    }

    pub fn decoder(&self) -> &dyn AudioDecoder {
        self.decoder.as_ref()
    }

    pub fn separator(&self) -> &dyn VocalSeparator {
        self.separator.as_ref()
    }

    pub fn transcriber(&self) -> Option<&dyn Transcriber> {
        self.transcriber.as_deref()
    }

    pub fn aligner(&self) -> &dyn LyricAligner {
        self.aligner.as_ref()
    }

    /// Decode `input`, run separation + transcription (+ optional alignment),
    /// group lines and return the complete document. No file is written here;
    /// call [`GenerationResult::write_lrc`] (or [`GenerationResult::render_lrc`]).
    pub fn generate_file(
        &self,
        input: &Path,
        metadata: &MetadataOverrides,
    ) -> Result<GenerationResult> {
        let t_decode = Instant::now();
        let mix = self.decoder.decode(input)?;
        let decode_s = t_decode.elapsed().as_secs_f64();
        if mix.is_empty() {
            return Err(Error::Audio {
                path: input.to_path_buf(),
                message: "decoded zero audio frames".into(),
            });
        }
        tracing::info!(
            input = %input.display(),
            duration_s = format!("{:.2}", mix.duration_s()),
            sample_rate = mix.sample_rate(),
            channels = mix.channels(),
            codec = self.decoder.name(),
            decode_s = format!("{decode_s:.2}"),
            "decoded audio"
        );
        let mut result = self.generate_decoded(&mix, metadata)?;
        result.stats.decode_s = decode_s;
        result.stats.total_s += decode_s;
        result.document.metadata.source = Some(input.display().to_string());
        Ok(result)
    }

    /// Same pipeline for an already-decoded [`AudioBuffer`] (no file I/O).
    pub fn generate_audio(
        &self,
        mix: &AudioBuffer,
        metadata: &MetadataOverrides,
    ) -> Result<GenerationResult> {
        if mix.is_empty() {
            return Err(Error::Config(
                "cannot transcribe an empty audio buffer".into(),
            ));
        }
        self.generate_decoded(mix, metadata)
    }

    /// Reference-lyrics variant of [`Self::generate_file`]: decode + separate
    /// `input`, then force-align the supplied lyric lines to the vocals instead
    /// of running ASR. Output line breaks follow `reference_lines` exactly.
    /// Requires an aligner that implements [`LyricAligner::align_lyrics`].
    pub fn generate_file_with_reference_lyrics(
        &self,
        input: &Path,
        reference_lines: &[String],
        metadata: &MetadataOverrides,
    ) -> Result<GenerationResult> {
        let t_decode = Instant::now();
        let mix = self.decoder.decode(input)?;
        let decode_s = t_decode.elapsed().as_secs_f64();
        if mix.is_empty() {
            return Err(Error::Audio {
                path: input.to_path_buf(),
                message: "decoded zero audio frames".into(),
            });
        }
        tracing::info!(
            input = %input.display(),
            duration_s = format!("{:.2}", mix.duration_s()),
            sample_rate = mix.sample_rate(),
            channels = mix.channels(),
            codec = self.decoder.name(),
            decode_s = format!("{decode_s:.2}"),
            "decoded audio"
        );
        let mut result = self.generate_reference_decoded(&mix, reference_lines, metadata)?;
        result.stats.decode_s = decode_s;
        result.stats.total_s += decode_s;
        result.document.metadata.source = Some(input.display().to_string());
        Ok(result)
    }

    /// Reference-lyrics variant of [`Self::generate_audio`] (no file I/O).
    pub fn generate_audio_with_reference_lyrics(
        &self,
        mix: &AudioBuffer,
        reference_lines: &[String],
        metadata: &MetadataOverrides,
    ) -> Result<GenerationResult> {
        if mix.is_empty() {
            return Err(Error::Config(
                "cannot align reference lyrics to an empty audio buffer".into(),
            ));
        }
        self.generate_reference_decoded(mix, reference_lines, metadata)
    }

    /// Separate the mix and convert the vocals to mono 16 kHz.
    fn prepare_vocals(&self, mix: &AudioBuffer) -> Result<(AudioBuffer, f64, f64)> {
        let t_sep = Instant::now();
        let vocals = self.separator.separate(mix)?;
        let separate_s = t_sep.elapsed().as_secs_f64();
        if vocals.is_empty() {
            return Err(Error::Separation(format!(
                "separator {} returned empty audio",
                self.separator.name()
            )));
        }
        let t_prep = Instant::now();
        let asr_audio = vocals.to_mono_16k()?;
        let asr_prepare_s = t_prep.elapsed().as_secs_f64();
        Ok((asr_audio, separate_s, asr_prepare_s))
    }

    fn generate_reference_decoded(
        &self,
        mix: &AudioBuffer,
        reference_lines: &[String],
        metadata: &MetadataOverrides,
    ) -> Result<GenerationResult> {
        let t_total = Instant::now();
        let (asr_audio, separate_s, asr_prepare_s) = self.prepare_vocals(mix)?;
        let configured_language = self.line_options.language.clone();
        let language = configured_language.clone().or_else(|| {
            let joined = reference_lines.join("\n");
            detect_language_from_text(&joined)
        });
        let t_align = Instant::now();
        let mut original_reference =
            self.aligner
                .align_lyrics(asr_audio.plane(0), reference_lines, language.as_deref())?;
        let mut align_s = t_align.elapsed().as_secs_f64();
        original_reference.language =
            normalize_language_code(original_reference.language.as_deref()).or(language);

        let quality = self.reference_quality;
        let need_activity = (quality.action != LowConfidenceAction::Off
            && !original_reference.segments.is_empty())
            || self.fill_missing_reference_lines;
        let activity = need_activity
            .then(|| VocalActivity::from_samples(asr_audio.plane(0), asr_audio.sample_rate()));
        let mut calibrated_quality = quality;
        let mut low_confidence_lines = 0usize;
        let mut dropped_lines = 0usize;
        let mut keep_segments = vec![true; original_reference.segments.len()];
        if quality.action != LowConfidenceAction::Off && !original_reference.segments.is_empty() {
            let activity_ref = activity
                .as_ref()
                .ok_or_else(|| Error::Config("internal: missing vocal activity".into()))?;
            let mut measured: Vec<(usize, Vec<&TimedWord>)> = Vec::new();
            let mut metrics = Vec::new();
            for (si, _seg) in original_reference.segments.iter().enumerate() {
                let words: Vec<&TimedWord> = original_reference
                    .words
                    .iter()
                    .filter(|w| w.segment_index == Some(si))
                    .collect();
                if words.is_empty() {
                    continue;
                }
                metrics.push(measure_line(&words, Some(activity_ref)));
                measured.push((si, words));
            }
            let (effective_confidence, effective_energy) = quality.effective_thresholds(&metrics);
            calibrated_quality = ReferenceQualityConfig {
                min_confidence: effective_confidence,
                min_energy: effective_energy,
                ..quality
            };
            if (effective_confidence - quality.min_confidence).abs() > 1e-6
                || (effective_energy - quality.min_energy).abs() > 1e-6
            {
                tracing::info!(
                    configured_confidence = format!("{:.3}", quality.min_confidence),
                    effective_confidence = format!("{:.3}", effective_confidence),
                    configured_energy = format!("{:.2}", quality.min_energy),
                    effective_energy = format!("{:.2}", effective_energy),
                    lines = metrics.len(),
                    "calibrated reference line quality thresholds from track distribution"
                );
            }
            for (si, words) in &measured {
                let seg = &original_reference.segments[*si];
                let report = evaluate_line(words, Some(activity_ref), &calibrated_quality);
                if !report.flagged() {
                    continue;
                }
                low_confidence_lines += 1;
                let confidence = report
                    .confidence
                    .map(|c| format!("{c:.3}"))
                    .unwrap_or_else(|| "n/a".to_string());
                let energy = format!("{:.2}", report.energy);
                let reason = match (report.low_confidence, report.low_energy) {
                    (true, true) => "low-confidence+low-energy",
                    (true, false) => "low-confidence",
                    (false, true) => "low-energy",
                    (false, false) => "ok",
                };
                if quality.action == LowConfidenceAction::Drop {
                    keep_segments[*si] = false;
                    dropped_lines += 1;
                    tracing::warn!(
                        line = *si + 1,
                        start_s = format!("{:.2}", seg.start_s),
                        end_s = format!("{:.2}", seg.end_s),
                        confidence = %confidence,
                        energy = %energy,
                        reason,
                        text = %seg.text,
                        "dropping low-confidence reference lyric line (possibly unsung)"
                    );
                } else {
                    tracing::warn!(
                        line = *si + 1,
                        start_s = format!("{:.2}", seg.start_s),
                        end_s = format!("{:.2}", seg.end_s),
                        confidence = %confidence,
                        energy = %energy,
                        reason,
                        text = %seg.text,
                        "low-confidence reference lyric line (possibly unsung); keeping"
                    );
                }
            }
        }
        // Filter dropped lines before ASR-fill coverage detection so dropped
        // (unsung) reference lines do not mask a real ASR line in their gap.
        let filtered_reference = if dropped_lines > 0 {
            keep_transcription_segments(&original_reference, &keep_segments)
        } else {
            original_reference.clone()
        };
        let mut transcription = filtered_reference.clone();
        let mut transcribe_s = 0.0f64;
        let mut transcriber_name = "reference-lyrics".to_string();
        let mut transcriber_backend: Option<String> = None;
        let mut filled_lines = 0usize;
        let mut drop_realign_pending = dropped_lines > 0;

        let mut rejected_fill_lines = 0usize;
        if self.fill_missing_reference_lines {
            let asr_transcriber = self.transcriber.as_ref().ok_or_else(|| {
                Error::Config(
                    "fill_missing_reference_lines requires a transcriber for ASR fill".into(),
                )
            })?;
            let t_asr = Instant::now();
            let asr = asr_transcriber.transcribe(&asr_audio)?;
            transcribe_s = t_asr.elapsed().as_secs_f64();
            transcriber_name = asr_transcriber.name().to_string();
            transcriber_backend = asr_transcriber.backend_info();
            let mut fill_options = self.line_options.clone();
            fill_options.offset_ms = 0.0;
            if fill_options.language.is_none() {
                fill_options.language = transcription.language.clone();
            }
            let activity = activity
                .as_ref()
                .ok_or_else(|| Error::Config("internal: missing vocal activity".into()))?;
            let pauses = PauseMap::from_samples(asr_audio.plane(0), asr_audio.sample_rate());
            let missing = find_missing_asr_lines(
                &transcription,
                &asr,
                activity,
                &pauses,
                &fill_options,
                &calibrated_quality,
            );
            if !missing.is_empty() {
                for fill in &missing {
                    tracing::info!(
                        start_s = format!("{:.2}", fill.line.start_s),
                        end_s = format!("{:.2}", fill.line.end_s),
                        text = %fill.line.text,
                        "adding missing line from ASR"
                    );
                }
                let previous_language = transcription.language.clone();
                let validate_fills = quality.action != LowConfidenceAction::Off
                    && (calibrated_quality.min_confidence > 0.0
                        || calibrated_quality.min_energy > 0.0);
                let validation_config = ReferenceQualityConfig {
                    action: LowConfidenceAction::Warn,
                    ..calibrated_quality
                };
                let mut remaining: Vec<AsrFillLine> = missing;
                let mut attempt = 0usize;
                loop {
                    attempt += 1;
                    let merged = merged_lines(&transcription, &remaining);
                    let combined_texts: Vec<String> =
                        merged.iter().map(|(text, _)| text.clone()).collect();
                    tracing::info!(
                        lines = combined_texts.len(),
                        filled = remaining.len(),
                        attempt,
                        "re-aligning combined reference + ASR lines"
                    );
                    let t_combined = Instant::now();
                    let mut combined = self.aligner.align_lyrics(
                        asr_audio.plane(0),
                        &combined_texts,
                        previous_language.as_deref(),
                    )?;
                    align_s += t_combined.elapsed().as_secs_f64();
                    if combined.language.is_none() {
                        combined.language = previous_language.clone();
                    }
                    if !validate_fills || combined.segments.len() != merged.len() {
                        transcription = combined;
                        filled_lines = remaining.len();
                        drop_realign_pending = false;
                        break;
                    }
                    let mut rejected = vec![false; remaining.len()];
                    for (seg_idx, (_, fill_idx)) in merged.iter().enumerate() {
                        let Some(fill_idx) = fill_idx else {
                            continue;
                        };
                        let words: Vec<&TimedWord> = combined
                            .words
                            .iter()
                            .filter(|word| word.segment_index == Some(seg_idx))
                            .collect();
                        if words.is_empty() {
                            continue;
                        }
                        let report = evaluate_line(&words, Some(activity), &validation_config);
                        if !report.flagged() {
                            continue;
                        }
                        rejected[*fill_idx] = true;
                        rejected_fill_lines += 1;
                        let confidence = report
                            .confidence
                            .map(|c| format!("{c:.3}"))
                            .unwrap_or_else(|| "n/a".to_string());
                        let energy = format!("{:.2}", report.energy);
                        let reason = match (report.low_confidence, report.low_energy) {
                            (true, true) => "low-confidence+low-energy",
                            (true, false) => "low-confidence",
                            (false, true) => "low-energy",
                            (false, false) => "ok",
                        };
                        let segment = &combined.segments[seg_idx];
                        tracing::warn!(
                            line = seg_idx + 1,
                            start_s = format!("{:.2}", segment.start_s),
                            end_s = format!("{:.2}", segment.end_s),
                            confidence = %confidence,
                            energy = %energy,
                            reason,
                            text = %segment.text,
                            "rejecting low-confidence ASR fill line"
                        );
                    }
                    let rejected_count = rejected.iter().filter(|&&flag| flag).count();
                    if rejected_count == 0 {
                        transcription = combined;
                        filled_lines = remaining.len();
                        drop_realign_pending = false;
                        break;
                    }
                    let kept: Vec<AsrFillLine> = remaining
                        .into_iter()
                        .enumerate()
                        .filter(|(index, _)| !rejected[*index])
                        .map(|(_, fill)| fill)
                        .collect();
                    if kept.is_empty() || attempt >= 4 {
                        tracing::warn!(
                            rejected = rejected_count,
                            "ASR fill lines rejected by quality validation; falling back to reference lyrics"
                        );
                        transcription = filtered_reference.clone();
                        filled_lines = 0;
                        drop_realign_pending = dropped_lines > 0;
                        break;
                    }
                    remaining = kept;
                }
            }
        }
        if drop_realign_pending {
            let (realigned, extra_s) = realign_after_drop(
                self.aligner.as_ref(),
                asr_audio.plane(0),
                reference_lines,
                &original_reference,
                &keep_segments,
                dropped_lines,
            );
            align_s += extra_s;
            transcription = realigned;
        }

        let t_group = Instant::now();
        let mut line_options = self.line_options.clone();
        if line_options.language.is_none() {
            line_options.language = transcription.language.clone();
        }
        let lines = build_lines_from_segments(&transcription, &line_options);
        let punctuation_pauses = self
            .line_options
            .restore_punctuation
            .then(|| PauseMap::from_samples(asr_audio.plane(0), asr_audio.sample_rate()));
        let lines = finalize_lines(
            lines,
            &line_options,
            self.chinese_conversion,
            true,
            punctuation_pauses.as_ref(),
        );
        let group_s = t_group.elapsed().as_secs_f64();

        let duration_s = mix.duration_s();
        let doc_metadata = LyricsMetadata {
            title: metadata.title.clone(),
            artist: metadata.artist.clone(),
            album: metadata.album.clone(),
            by: metadata.by.clone(),
            language: transcription.language.clone(),
            duration_s: Some(duration_s),
            source: None,
            generator: Some(format!(
                "realtime-lyrics-core {}",
                env!("CARGO_PKG_VERSION")
            )),
        };
        let document = LyricsDocument::new(doc_metadata, lines);
        let stats = PipelineStats {
            audio_duration_s: duration_s,
            decode_s: 0.0,
            separate_s,
            asr_prepare_s,
            transcribe_s,
            align_s,
            group_s,
            total_s: t_total.elapsed().as_secs_f64(),
            separator: self.separator.name().to_string(),
            transcriber: transcriber_name,
            transcriber_backend,
            aligner: self.aligner.name().to_string(),
            language: transcription.language.clone(),
            words: document.word_count(),
            lines: document.lines.len(),
            low_confidence_lines,
            dropped_lines,
            filled_lines,
            rejected_fill_lines,
            instrumental: false,
        };
        tracing::info!(
            lines = stats.lines,
            words = stats.words,
            low_confidence_lines = stats.low_confidence_lines,
            dropped_lines = stats.dropped_lines,
            filled_lines = stats.filled_lines,
            rejected_fill_lines = stats.rejected_fill_lines,
            language = stats.language.as_deref().unwrap_or("?"),
            total_s = format!("{:.2}", stats.total_s),
            "reference lyrics document ready"
        );
        Ok(GenerationResult {
            document,
            transcription,
            stats,
        })
    }

    fn generate_decoded(
        &self,
        mix: &AudioBuffer,
        metadata: &MetadataOverrides,
    ) -> Result<GenerationResult> {
        let t_total = Instant::now();
        let transcriber = self.transcriber.as_ref().ok_or_else(|| {
            Error::Config(
                "speech-recognition mode requires a transcriber (use generate_*_with_reference_lyrics for reference lyrics)"
                    .into(),
            )
        })?;

        // 1) Vocal separation + 2) mono 16 kHz ASR input.
        let (asr_audio, separate_s, asr_prepare_s) = self.prepare_vocals(mix)?;

        // 3) Transcription.
        let t_asr = Instant::now();
        let mut transcription = transcriber.transcribe(&asr_audio)?;
        let transcribe_s = t_asr.elapsed().as_secs_f64();
        transcription.language = normalize_language_code(transcription.language.as_deref())
            .or_else(|| self.line_options.language.clone());
        let duration_s = mix.duration_s();

        let has_text = !transcription.text.trim().is_empty()
            || !transcription.words.is_empty()
            || transcription
                .segments
                .iter()
                .any(|segment| !segment.text.trim().is_empty());
        let (transcription, align_s, lines, group_s, instrumental) = if !has_text {
            // Instrumental / pure music: Whisper returned no lyric tokens.
            // Skip forced alignment and line grouping and emit a complete,
            // explicitly marked output document instead of an empty result.
            tracing::info!(
                language = transcription.language.as_deref().unwrap_or("?"),
                "no lyric text detected; skipping alignment and emitting instrumental marker"
            );
            let marker = instrumental_marker_line(transcription.language.as_deref(), duration_s);
            (transcription, 0.0, vec![marker], 0.0, true)
        } else {
            // 4) Optional forced alignment (no-op in v1).
            let t_align = Instant::now();
            let transcription = self.aligner.align(asr_audio.plane(0), transcription)?;
            let align_s = t_align.elapsed().as_secs_f64();

            // 5) Line grouping with energy-envelope pauses.
            let t_group = Instant::now();
            let pauses = PauseMap::from_samples(asr_audio.plane(0), asr_audio.sample_rate());
            let mut line_options = self.line_options.clone();
            if line_options.language.is_none() {
                line_options.language = transcription.language.clone();
            }
            let lines = build_lines(&transcription.words, Some(&pauses), &line_options);
            let lines = finalize_lines(
                lines,
                &line_options,
                self.chinese_conversion,
                false,
                Some(&pauses),
            );
            let group_s = t_group.elapsed().as_secs_f64();
            let instrumental = lines.is_empty();
            let lines = if instrumental {
                vec![instrumental_marker_line(
                    transcription.language.as_deref(),
                    duration_s,
                )]
            } else {
                lines
            };
            (transcription, align_s, lines, group_s, instrumental)
        };
        let doc_metadata = LyricsMetadata {
            title: metadata.title.clone(),
            artist: metadata.artist.clone(),
            album: metadata.album.clone(),
            by: metadata.by.clone(),
            language: transcription.language.clone(),
            duration_s: Some(duration_s),
            source: None,
            generator: Some(format!(
                "realtime-lyrics-core {}",
                env!("CARGO_PKG_VERSION")
            )),
        };
        let document = LyricsDocument::new(doc_metadata, lines);

        let transcriber_backend = transcriber.backend_info();
        let stats = PipelineStats {
            audio_duration_s: duration_s,
            decode_s: 0.0,
            separate_s,
            asr_prepare_s,
            transcribe_s,
            align_s,
            group_s,
            total_s: t_total.elapsed().as_secs_f64(),
            separator: self.separator.name().to_string(),
            transcriber: transcriber.name().to_string(),
            transcriber_backend,
            aligner: if instrumental {
                "none".to_string()
            } else {
                self.aligner.name().to_string()
            },
            language: transcription.language.clone(),
            words: transcription.words.len(),
            lines: document.lines.len(),
            low_confidence_lines: 0,
            dropped_lines: 0,
            filled_lines: 0,
            rejected_fill_lines: 0,
            instrumental,
        };
        tracing::info!(
            lines = stats.lines,
            words = stats.words,
            instrumental = stats.instrumental,
            language = stats.language.as_deref().unwrap_or("?"),
            total_s = format!("{:.2}", stats.total_s),
            "lyrics document ready"
        );
        Ok(GenerationResult {
            document,
            transcription,
            stats,
        })
    }
}

/// One normalized lexical token of a [`TimedWord`] for the ASR-vs-reference
/// sequence diff, pointing back to its source word index.
#[derive(Debug, Clone)]
struct FillToken {
    key: String,
    word_index: usize,
}

fn fill_tokens(words: &[TimedWord], cjk: bool) -> Vec<FillToken> {
    let mut tokens = Vec::new();
    for (word_index, word) in words.iter().enumerate() {
        if cjk {
            for ch in word.text.chars() {
                if ch.is_alphanumeric() {
                    tokens.push(FillToken {
                        key: ch.to_lowercase().collect(),
                        word_index,
                    });
                }
            }
        } else {
            let key: String = word
                .text
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(|c| c.to_lowercase())
                .collect();
            if !key.is_empty() {
                tokens.push(FillToken { key, word_index });
            }
        }
    }
    tokens
}

/// ASR words whose tokens align to a gap in the reference text (insertions in a
/// Needleman-Wunsch word diff), together with the number of reference tokens
/// consumed before the insertion (used to place the supplemental line in
/// lyric order). Substitutions (ASR typos on existing reference lines) are
/// preferred over delete+insert and are therefore not marked; genuine extra
/// phrases/lines are insertions.
fn inserted_asr_words(
    reference_words: &[TimedWord],
    asr_words: &[TimedWord],
    cjk: bool,
) -> Vec<(usize, usize)> {
    let ref_tokens = fill_tokens(reference_words, cjk);
    let asr_tokens = fill_tokens(asr_words, cjk);
    let r = ref_tokens.len();
    let a = asr_tokens.len();
    if a == 0 {
        return Vec::new();
    }
    if r == 0 {
        return (0..asr_words.len()).map(|index| (index, 0)).collect();
    }
    let width = a + 1;
    let mut dp = vec![0u32; (r + 1) * width];
    for i in 0..=r {
        dp[i * width] = i as u32;
    }
    for (j, cell) in dp.iter_mut().take(a + 1).enumerate() {
        *cell = j as u32;
    }
    for i in 1..=r {
        for j in 1..=a {
            let substitution = dp[(i - 1) * width + (j - 1)]
                + u32::from(ref_tokens[i - 1].key != asr_tokens[j - 1].key);
            let deletion = dp[(i - 1) * width + j] + 1;
            let insertion = dp[i * width + (j - 1)] + 1;
            dp[i * width + j] = substitution.min(deletion).min(insertion);
        }
    }
    let mut raw: Vec<(usize, usize)> = Vec::new();
    let mut i = r;
    let mut j = a;
    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            let cost = u32::from(ref_tokens[i - 1].key != asr_tokens[j - 1].key);
            if dp[i * width + j] == dp[(i - 1) * width + (j - 1)] + cost {
                i -= 1;
                j -= 1;
                continue;
            }
        }
        if j > 0 && dp[i * width + j] == dp[i * width + (j - 1)] + 1 {
            raw.push((j - 1, i));
            j -= 1;
            continue;
        }
        if i > 0 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    raw.reverse();
    // Collapse multiple inserted tokens of the same ASR word to one entry,
    // keeping the first insertion position in forward order.
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (token_index, ref_pos) in raw {
        let word_index = asr_tokens[token_index].word_index;
        if out
            .last()
            .is_none_or(|(last_word, _)| *last_word != word_index)
        {
            out.push((word_index, ref_pos));
        }
    }
    out
}

/// A supplemental ASR line plus its position in the reference token sequence.
struct AsrFillLine {
    line: LyricLine,
    ref_pos: usize,
}

/// Find sung ASR phrases that are missing from the aligned reference lyrics.
///
/// The ASR word sequence is diffed against the reference word sequence
/// (Needleman-Wunsch): ASR insertions are words with no counterpart in the
/// reference text; consecutive inserted ASR words form runs. A run becomes one
/// or more supplemental lines (split by [`build_lines`] using pauses /
/// punctuation / length) when it is long enough and has sufficient vocal energy.
fn find_missing_asr_lines(
    reference: &Transcription,
    asr: &Transcription,
    activity: &VocalActivity,
    pauses: &PauseMap,
    line_options: &LineBuildOptions,
    quality: &ReferenceQualityConfig,
) -> Vec<AsrFillLine> {
    let cjk = is_cjk(line_options.language.as_deref());
    let inserted = inserted_asr_words(&reference.words, &asr.words, cjk);
    let mut runs: Vec<(usize, Vec<&TimedWord>)> = Vec::new();
    let mut last_word_index: Option<usize> = None;
    for (word_index, ref_pos) in inserted {
        let word = &asr.words[word_index];
        if word.text.trim().is_empty() {
            continue;
        }
        let can_extend = last_word_index.is_some_and(|prev| word_index == prev + 1)
            && runs.last().is_some_and(|(pos, _)| *pos == ref_pos);
        if can_extend {
            if let Some((_, words)) = runs.last_mut() {
                words.push(word);
            }
        } else {
            runs.push((ref_pos, vec![word]));
        }
        last_word_index = Some(word_index);
    }

    let energy_config = ReferenceQualityConfig {
        action: LowConfidenceAction::Warn,
        min_confidence: 0.0,
        min_energy: quality.min_energy,
        ..*quality
    };
    let mut out: Vec<AsrFillLine> = Vec::new();
    for (ref_pos, run) in runs {
        let Some(first) = run.first() else {
            continue;
        };
        let end = run
            .iter()
            .map(|word| word.end_s)
            .fold(first.start_s, f64::max);
        if end - first.start_s < quality.fill_min_duration_s {
            continue;
        }
        let report = evaluate_line(&run, Some(activity), &energy_config);
        if quality.min_energy > 0.0 && report.energy < quality.min_energy {
            continue;
        }
        let owned: Vec<TimedWord> = run.into_iter().cloned().collect();
        let lines = build_lines(&owned, Some(pauses), line_options);
        for line in lines {
            if !line.text.trim().is_empty() {
                out.push(AsrFillLine { line, ref_pos });
            }
        }
    }
    out
}

/// Merge reference segment texts and supplemental ASR line texts into one
/// line-ordered list for the final combined alignment. Ordering uses the token
/// position where each ASR insertion occurred in the reference sequence, not
/// the (possibly misaligned) initial reference line times, so a missing line
/// whose audio sits inside a stretched reference line is still placed correctly.
/// Returns `(text, fill_index)` where `fill_index` is `Some(i)` for the i-th
/// supplemental line (used to validate filled lines after combined alignment).
fn merged_lines(
    reference: &Transcription,
    missing: &[AsrFillLine],
) -> Vec<(String, Option<usize>)> {
    let cjk = is_cjk(reference.language.as_deref());
    let ref_tokens = fill_tokens(&reference.words, cjk);
    let mut segment_start = vec![usize::MAX; reference.segments.len()];
    for (position, token) in ref_tokens.iter().enumerate() {
        if let Some(segment_index) = reference
            .words
            .get(token.word_index)
            .and_then(|word| word.segment_index)
        {
            if segment_index < segment_start.len() && segment_start[segment_index] == usize::MAX {
                segment_start[segment_index] = position;
            }
        }
    }
    let mut last = 0usize;
    for start in &mut segment_start {
        if *start == usize::MAX {
            *start = last;
        } else {
            last = *start;
        }
    }
    // (token position, tie: 0 = ASR supplement, 1 = reference line, sub-index, text, fill)
    let mut items: Vec<(usize, usize, usize, String, Option<usize>)> =
        Vec::with_capacity(reference.segments.len() + missing.len());
    for (index, segment) in reference.segments.iter().enumerate() {
        items.push((segment_start[index], 1, index, segment.text.clone(), None));
    }
    for (index, fill) in missing.iter().enumerate() {
        items.push((fill.ref_pos, 0, index, fill.line.text.clone(), Some(index)));
    }
    items.sort_by_key(|(position, tie, sub_index, _, _)| (*position, *tie, *sub_index));
    items
        .into_iter()
        .map(|(_, _, _, text, fill_index)| (text, fill_index))
        .collect()
}

/// Re-align the kept reference lines after quality drop. On failure, warns and
/// returns the filtered first-pass transcription with elapsed time.
fn realign_after_drop(
    aligner: &dyn LyricAligner,
    audio: &[f32],
    reference_lines: &[String],
    original: &Transcription,
    keep_segments: &[bool],
    dropped_lines: usize,
) -> (Transcription, f64) {
    let kept_lines = kept_reference_lines(reference_lines, original, keep_segments);
    let fallback = keep_transcription_segments(original, keep_segments);
    if kept_lines.is_empty() {
        return (fallback, 0.0);
    }
    let previous_language = original.language.clone();
    tracing::info!(
        lines = kept_lines.len(),
        dropped = dropped_lines,
        "re-aligning remaining reference lyric lines after dropping low-confidence lines"
    );
    let t_realign = Instant::now();
    match aligner.align_lyrics(audio, &kept_lines, previous_language.as_deref()) {
        Ok(mut realigned) => {
            if realigned.language.is_none() {
                realigned.language = previous_language;
            }
            (realigned, t_realign.elapsed().as_secs_f64())
        }
        Err(err) => {
            let elapsed = t_realign.elapsed().as_secs_f64();
            tracing::warn!(
                error = %err,
                "re-alignment after dropping low-confidence lines failed; keeping timings from initial alignment"
            );
            (fallback, elapsed)
        }
    }
}

/// Pick the original reference lines that survived the quality filter, in order.
/// Falls back to segment texts if a custom aligner did not preserve a 1:1 mapping
/// between non-empty reference lines and segments.
fn kept_reference_lines(
    reference_lines: &[String],
    transcription: &Transcription,
    keep_segments: &[bool],
) -> Vec<String> {
    let non_empty: Vec<&String> = reference_lines
        .iter()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if non_empty.len() == transcription.segments.len() {
        non_empty
            .iter()
            .zip(keep_segments.iter())
            .filter(|(_, keep)| **keep)
            .map(|(line, _)| (*line).clone())
            .collect()
    } else {
        transcription
            .segments
            .iter()
            .enumerate()
            .filter(|(i, _)| keep_segments.get(*i).copied().unwrap_or(true))
            .map(|(_, segment)| segment.text.clone())
            .collect()
    }
}

/// Remove segments whose `keep` flag is false and remap the remaining words'
/// `segment_index` values so [`build_lines_from_segments`] emits only kept lines.
fn keep_transcription_segments(transcription: &Transcription, keep: &[bool]) -> Transcription {
    let mut remap = vec![usize::MAX; transcription.segments.len()];
    let mut segments = Vec::new();
    for (old_index, segment) in transcription.segments.iter().enumerate() {
        if keep.get(old_index).copied().unwrap_or(true) {
            remap[old_index] = segments.len();
            segments.push(segment.clone());
        }
    }
    let mut words = Vec::with_capacity(transcription.words.len());
    for word in &transcription.words {
        match word.segment_index {
            Some(old_index) if old_index < remap.len() => {
                if remap[old_index] != usize::MAX {
                    let mut kept = word.clone();
                    kept.segment_index = Some(remap[old_index]);
                    words.push(kept);
                }
            }
            // Words without a segment index are not emitted by
            // build_lines_from_segments anyway; keep them for completeness.
            _ => words.push(word.clone()),
        }
    }
    Transcription {
        text: segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        language: transcription.language.clone(),
        segments,
        words,
        duration_s: transcription.duration_s,
    }
}

impl LyricsPipelineBuilder {
    pub fn decoder(mut self, decoder: Arc<dyn AudioDecoder>) -> Self {
        self.decoder = Some(decoder);
        self
    }

    /// Use a custom separator. Required: pass [`NoopSeparator`] explicitly to
    /// transcribe the mix / already-isolated vocals without separation.
    pub fn separator(mut self, separator: Arc<dyn VocalSeparator>) -> Self {
        self.separator = Some(separator);
        self
    }

    /// Set the ASR transcriber. Optional when only reference-lyrics mode is
    /// used (`generate_*_with_reference_lyrics`); required for ASR mode.
    pub fn transcriber(mut self, transcriber: Arc<dyn Transcriber>) -> Self {
        self.transcriber = Some(transcriber);
        self
    }

    pub fn aligner(mut self, aligner: Arc<dyn LyricAligner>) -> Self {
        self.aligner = Some(aligner);
        self
    }

    pub fn line_options(mut self, options: LineBuildOptions) -> Self {
        self.line_options = options;
        self
    }

    /// Configure reference-lyrics quality checks (CTC confidence + vocal energy).
    /// Applies to `generate_*_with_reference_lyrics`; default is warn-only with
    /// `min_confidence = 0.35`, `min_energy = 0.15`.
    pub fn reference_quality(mut self, config: ReferenceQualityConfig) -> Self {
        self.reference_quality = config;
        self
    }

    /// Reference + ASR hybrid mode (`--lyrics-hybrid`): also run the configured
    /// transcriber, find sung phrases whose ASR words lie outside every aligned
    /// reference line, and insert them as additional LRC lines. Requires a
    /// transcriber; default is `false` (pure reference mode, ASR skipped).
    pub fn fill_missing_reference_lines(mut self, enabled: bool) -> Self {
        self.fill_missing_reference_lines = enabled;
        self
    }

    /// Chinese script conversion for output lines. Default `Auto`: `t2s` for
    /// Chinese ASR output, unchanged for reference lyrics. Use `T2s`/`S2t` to
    /// force a direction (including reference lyrics) or `Off` to disable.
    pub fn chinese_conversion(mut self, conversion: ChineseConversion) -> Self {
        self.chinese_conversion = conversion;
        self
    }

    pub fn build(self) -> Result<LyricsPipeline> {
        self.reference_quality.validate()?;
        if !self.line_options.phrase_gap_s.is_finite() || self.line_options.phrase_gap_s < 0.0 {
            return Err(Error::Config("phrase_gap_s must be finite and >= 0".into()));
        }
        if self.line_options.phrase_max_chars == Some(0) {
            return Err(Error::Config("phrase_max_chars must be >= 1".into()));
        }
        if !self.line_options.punctuation_gap_s.is_finite()
            || self.line_options.punctuation_gap_s < 0.0
        {
            return Err(Error::Config(
                "punctuation_gap_s must be finite and >= 0".into(),
            ));
        }
        if self.fill_missing_reference_lines && self.transcriber.is_none() {
            return Err(Error::Config(
                "fill_missing_reference_lines requires a transcriber for ASR fill".into(),
            ));
        }
        let separator = self.separator.ok_or_else(|| {
            Error::Config(
                "LyricsPipeline requires a vocal separator (use NoopSeparator for pass-through)"
                    .into(),
            )
        })?;
        Ok(LyricsPipeline {
            decoder: self
                .decoder
                .unwrap_or_else(|| Arc::new(SymphoniaDecoder::new())),
            separator,
            transcriber: self.transcriber,
            aligner: self.aligner.unwrap_or_else(|| Arc::new(NoopAligner)),
            line_options: self.line_options,
            reference_quality: self.reference_quality,
            fill_missing_reference_lines: self.fill_missing_reference_lines,
            chinese_conversion: self.chinese_conversion,
        })
    }
}

/// Convenience helper for the common case: decode `input` to its native format.
pub fn decode_file(input: &Path) -> Result<AudioBuffer> {
    SymphoniaDecoder::new().decode(input)
}

/// Path helper used by CLI default output naming.
pub fn default_lrc_path(input: &Path) -> PathBuf {
    input.with_extension("lrc")
}

/// Default output path for TTML output: input path with `.ttml` extension.
pub fn default_ttml_path(input: &Path) -> PathBuf {
    input.with_extension("ttml")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::LyricAligner;
    use crate::asr::Transcriber;
    use crate::model::{TimedWord, TranscriptSegment};
    use crate::separator::NoopSeparator;

    struct FakeTranscriber;
    impl Transcriber for FakeTranscriber {
        fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription> {
            let dur = audio.duration_s();
            let words = vec![
                TimedWord::new("Hello", 0.2_f64.min(dur), 0.5_f64.min(dur)),
                TimedWord::new("world.", 0.5_f64.min(dur), 0.8_f64.min(dur)),
                TimedWord::new("Second", 1.2_f64.min(dur), 1.5_f64.min(dur)),
                TimedWord::new("line", 1.5_f64.min(dur), 1.8_f64.min(dur)),
            ];
            Ok(Transcription {
                text: "Hello world. Second line".into(),
                language: Some("en".into()),
                segments: vec![TranscriptSegment {
                    start_s: 0.0,
                    end_s: dur,
                    text: "Hello world. Second line".into(),
                }],
                words,
                duration_s: dur,
            })
        }
        fn name(&self) -> &str {
            "fake"
        }
    }

    struct ReverseAligner;
    impl LyricAligner for ReverseAligner {
        fn align(&self, _audio: &[f32], mut t: Transcription) -> Result<Transcription> {
            for w in &mut t.words {
                w.start_s += 0.1;
                w.end_s += 0.1;
            }
            Ok(t)
        }
        fn name(&self) -> &str {
            "reverse-fake"
        }
    }

    #[test]
    fn pipeline_with_injected_components() {
        let sr = 16_000u32;
        let samples = vec![0.1f32; sr as usize * 2];
        let audio = AudioBuffer::from_mono(sr, samples).unwrap();
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(Arc::new(FakeTranscriber))
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio(&audio, &MetadataOverrides::new().title("Demo"))
            .unwrap();
        assert_eq!(result.stats.separator, "none");
        assert_eq!(result.document.lines.len(), 2);
        assert_eq!(result.document.lines[0].text, "Hello world.");
        assert_eq!(result.document.lines[1].text, "Second line");
        assert_eq!(result.document.metadata.title.as_deref(), Some("Demo"));
        let lrc = result.render_lrc();
        assert!(
            lrc.starts_with("[ti:Demo]\n[length:00:02]\n\n[00:00.20]Hello world."),
            "{lrc}"
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("demo.lrc");
        let report = result.write_lrc(&path).unwrap();
        assert_eq!(report.lines, 2);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), lrc);

        // Custom aligner + separator are actually invoked.
        let pipeline2 = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(Arc::new(FakeTranscriber))
            .aligner(Arc::new(ReverseAligner))
            .build()
            .unwrap();
        let result2 = pipeline2
            .generate_audio(&audio, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(result2.stats.aligner, "reverse-fake");
        assert!((result2.document.lines[0].start_s - 0.3).abs() < 1e-9);
    }

    struct FakeReferenceAligner;
    impl LyricAligner for FakeReferenceAligner {
        fn align(&self, _audio: &[f32], transcription: Transcription) -> Result<Transcription> {
            Ok(transcription)
        }
        fn align_lyrics(
            &self,
            _audio: &[f32],
            lines: &[String],
            language: Option<&str>,
        ) -> Result<Transcription> {
            let mut words = Vec::new();
            let mut segments = Vec::new();
            for (li, line) in lines.iter().enumerate() {
                let start = 1.0 + li as f64 * 2.0;
                let mut line_words = Vec::new();
                for (wi, piece) in line.split_whitespace().enumerate() {
                    let ws = start + wi as f64 * 0.2;
                    line_words.push(
                        TimedWord::new(piece, ws, ws + 0.15)
                            .with_segment_index(li)
                            .with_confidence(0.9),
                    );
                }
                words.extend(line_words.iter().cloned());
                segments.push(TranscriptSegment {
                    start_s: line_words[0].start_s,
                    end_s: line_words.last().unwrap().end_s,
                    text: line.clone(),
                });
            }
            Ok(Transcription {
                text: lines.join(" "),
                language: language.map(|l| l.to_string()),
                segments,
                words,
                duration_s: 10.0,
            })
        }
        fn name(&self) -> &str {
            "fake-ref"
        }
    }

    #[test]
    fn reference_mode_keeps_reference_lines_and_skips_transcriber() {
        let sr = 16_000u32;
        let audio = AudioBuffer::from_mono(sr, vec![0.1f32; sr as usize * 3]).unwrap();
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .line_options(
                LineBuildOptions::new(Some("en"))
                    .max_line_chars(8)
                    .offset_ms(100.0),
            )
            .build()
            .unwrap();
        let reference = vec![
            "Hello world".to_string(),
            "Second line that is far too long for max chars".to_string(),
        ];
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::new())
            .unwrap();
        // Reference line breaks are preserved even though max_line_chars is 8.
        assert_eq!(result.document.lines.len(), 2);
        assert_eq!(result.document.lines[0].text, "Hello world");
        assert_eq!(
            result.document.lines[1].text,
            "Second line that is far too long for max chars"
        );
        // 100 ms offset applied to line starts and words.
        assert!((result.document.lines[0].start_s - 1.1).abs() < 1e-9);
        assert!((result.document.lines[1].start_s - 3.1).abs() < 1e-9);
        assert_eq!(result.stats.transcriber, "reference-lyrics");
        assert_eq!(result.stats.aligner, "fake-ref");
        assert_eq!(result.stats.transcribe_s, 0.0);
        assert_eq!(result.stats.words, 12);

        // The same pipeline refuses ASR mode without a transcriber.
        let err = pipeline
            .generate_audio(&audio, &MetadataOverrides::default())
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }

    #[test]
    fn reference_mode_detects_language_from_reference_text() {
        let sr = 16_000u32;
        let audio = AudioBuffer::from_mono(sr, vec![0.1f32; sr as usize]).unwrap();
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .build()
            .unwrap();
        // No language configured: pipeline detects zh from the reference text
        // and passes it to the aligner.
        let reference = vec!["春风吹过山".to_string()];
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(result.document.metadata.language.as_deref(), Some("zh"));
        assert_eq!(result.transcription.language.as_deref(), Some("zh"));
        assert_eq!(result.document.lines[0].text, "春风吹过山");
    }

    struct QualityReferenceAligner;
    impl LyricAligner for QualityReferenceAligner {
        fn align(&self, _audio: &[f32], transcription: Transcription) -> Result<Transcription> {
            Ok(transcription)
        }
        fn align_lyrics(
            &self,
            _audio: &[f32],
            lines: &[String],
            language: Option<&str>,
        ) -> Result<Transcription> {
            let mut words = Vec::new();
            let mut segments = Vec::new();
            for (li, line) in lines.iter().enumerate() {
                let mut line_words = Vec::new();
                for (wi, piece) in line.split_whitespace().enumerate() {
                    let start = 0.1 + li as f64 * 1.0 + wi as f64 * 0.2;
                    let confidence = if li == 0 { 0.9 } else { 0.1 };
                    line_words.push(
                        TimedWord::new(piece, start, start + 0.15)
                            .with_segment_index(li)
                            .with_confidence(confidence),
                    );
                }
                words.extend(line_words.iter().cloned());
                segments.push(TranscriptSegment {
                    start_s: line_words[0].start_s,
                    end_s: line_words.last().unwrap().end_s,
                    text: line.clone(),
                });
            }
            Ok(Transcription {
                text: lines.join("\n"),
                language: language.map(|l| l.to_string()),
                segments,
                words,
                duration_s: 2.0,
            })
        }
        fn name(&self) -> &str {
            "quality-fake"
        }
    }

    struct EnergyReferenceAligner;
    impl LyricAligner for EnergyReferenceAligner {
        fn align(&self, _audio: &[f32], transcription: Transcription) -> Result<Transcription> {
            Ok(transcription)
        }
        fn align_lyrics(
            &self,
            _audio: &[f32],
            lines: &[String],
            language: Option<&str>,
        ) -> Result<Transcription> {
            // Line 0 sits in the first second (silence), line 1 in the second.
            let spans = [(0.1, 0.8), (1.1, 1.8)];
            let mut words = Vec::new();
            let mut segments = Vec::new();
            for (li, (line, (start, end))) in lines.iter().zip(spans).enumerate() {
                words.push(
                    TimedWord::new(line.clone(), start, end)
                        .with_segment_index(li)
                        .with_confidence(0.9),
                );
                segments.push(TranscriptSegment {
                    start_s: start,
                    end_s: end,
                    text: line.clone(),
                });
            }
            Ok(Transcription {
                text: lines.join("\n"),
                language: language.map(|l| l.to_string()),
                segments,
                words,
                duration_s: 2.0,
            })
        }
        fn name(&self) -> &str {
            "energy-fake"
        }
    }

    fn two_second_tone_after_silence() -> AudioBuffer {
        let sr = 16_000u32;
        let mut samples = vec![0.0f32; sr as usize];
        let tone: Vec<f32> = (0..sr as usize)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.4)
            .collect();
        samples.extend(tone);
        AudioBuffer::from_mono(sr, samples).unwrap()
    }

    #[test]
    fn reference_mode_warns_and_drops_low_confidence_lines() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 32_000]).unwrap();
        let reference = vec!["Good line".to_string(), "Unsung line".to_string()];

        let warn_pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(QualityReferenceAligner))
            .reference_quality(ReferenceQualityConfig::default())
            .build()
            .unwrap();
        let warned = warn_pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(warned.document.lines.len(), 2);
        assert_eq!(warned.stats.low_confidence_lines, 1);
        assert_eq!(warned.stats.dropped_lines, 0);
        assert_eq!(warned.stats.words, 4);

        let drop_pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(QualityReferenceAligner))
            .reference_quality(ReferenceQualityConfig::new(LowConfidenceAction::Drop))
            .build()
            .unwrap();
        let dropped = drop_pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(dropped.document.lines.len(), 1);
        assert_eq!(dropped.document.lines[0].text, "Good line");
        assert_eq!(dropped.stats.low_confidence_lines, 1);
        assert_eq!(dropped.stats.dropped_lines, 1);
        assert_eq!(dropped.stats.words, 2);
        assert_eq!(dropped.transcription.segments.len(), 1);
        assert_eq!(dropped.transcription.words.len(), 2);
        assert_eq!(dropped.transcription.words[0].segment_index, Some(0));
        let lrc = dropped.render_lrc();
        assert!(lrc.contains("Good line"), "{lrc}");
        assert!(!lrc.contains("Unsung line"), "{lrc}");
    }

    #[test]
    fn reference_mode_uses_silence_energy_to_drop_unvoiced_lines() {
        let audio = two_second_tone_after_silence();
        let reference = vec!["Silent line".to_string(), "Sung line".to_string()];
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(EnergyReferenceAligner))
            .reference_quality(
                ReferenceQualityConfig::new(LowConfidenceAction::Drop)
                    .min_confidence(0.0)
                    .min_energy(0.15),
            )
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(result.document.lines.len(), 1);
        assert_eq!(result.document.lines[0].text, "Sung line");
        assert_eq!(result.stats.low_confidence_lines, 1);
        assert_eq!(result.stats.dropped_lines, 1);
    }

    struct RealigningReferenceAligner {
        calls: std::sync::atomic::AtomicUsize,
        fail_on_second: bool,
    }

    impl RealigningReferenceAligner {
        fn new(fail_on_second: bool) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                fail_on_second,
            }
        }
    }

    impl LyricAligner for RealigningReferenceAligner {
        fn align(&self, _audio: &[f32], transcription: Transcription) -> Result<Transcription> {
            Ok(transcription)
        }
        fn align_lyrics(
            &self,
            _audio: &[f32],
            lines: &[String],
            language: Option<&str>,
        ) -> Result<Transcription> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_on_second && call > 0 {
                return Err(Error::Alignment("synthetic re-align failure".into()));
            }
            let mut words = Vec::new();
            let mut segments = Vec::new();
            for (li, line) in lines.iter().enumerate() {
                // On the first pass the unsung line follows the good line at 0.5 s;
                // after the unsung line is dropped the good line alone re-aligns to 0.25 s.
                let (start, confidence) = if line.contains("Unsung") {
                    (0.5, 0.1)
                } else if lines.len() == 1 {
                    (0.25, 0.95)
                } else {
                    (0.1, 0.9)
                };
                words.push(
                    TimedWord::new(line.clone(), start, start + 0.2)
                        .with_segment_index(li)
                        .with_confidence(confidence),
                );
                segments.push(TranscriptSegment {
                    start_s: start,
                    end_s: start + 0.2,
                    text: line.clone(),
                });
            }
            Ok(Transcription {
                text: lines.join("\n"),
                language: language.map(|l| l.to_string()),
                segments,
                words,
                duration_s: 2.0,
            })
        }
        fn name(&self) -> &str {
            "realign-fake"
        }
    }

    #[test]
    fn reference_drop_realigns_remaining_lines() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 32_000]).unwrap();
        let reference = vec!["Good line".to_string(), "Unsung line".to_string()];
        let aligner = Arc::new(RealigningReferenceAligner::new(false));
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(aligner.clone())
            .reference_quality(ReferenceQualityConfig::new(LowConfidenceAction::Drop))
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(
            aligner.calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "drop should trigger a second alignment pass"
        );
        assert_eq!(result.document.lines.len(), 1);
        assert_eq!(result.document.lines[0].text, "Good line");
        // Timing comes from the re-aligned pass (0.25 s), not the initial pass (0.1 s).
        assert!((result.document.lines[0].start_s - 0.25).abs() < 1e-9);
        assert_eq!(result.transcription.segments.len(), 1);
        assert!((result.transcription.words[0].start_s - 0.25).abs() < 1e-9);
        assert_eq!(result.stats.low_confidence_lines, 1);
        assert_eq!(result.stats.dropped_lines, 1);

        // Warn mode keeps all lines and must not re-align.
        let warn_aligner = Arc::new(RealigningReferenceAligner::new(false));
        let warn_pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(warn_aligner.clone())
            .reference_quality(ReferenceQualityConfig::default())
            .build()
            .unwrap();
        let warned = warn_pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(
            warn_aligner.calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!(warned.document.lines.len(), 2);
    }

    #[test]
    fn reference_drop_falls_back_when_realign_fails() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 32_000]).unwrap();
        let reference = vec!["Good line".to_string(), "Unsung line".to_string()];
        let aligner = Arc::new(RealigningReferenceAligner::new(true));
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(aligner.clone())
            .reference_quality(ReferenceQualityConfig::new(LowConfidenceAction::Drop))
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(result.document.lines.len(), 1);
        assert_eq!(result.document.lines[0].text, "Good line");
        // Re-align failed, so the initial timing for the kept line is retained.
        assert!((result.document.lines[0].start_s - 0.1).abs() < 1e-9);
        assert_eq!(result.transcription.segments.len(), 1);
        assert_eq!(result.stats.low_confidence_lines, 1);
        assert_eq!(result.stats.dropped_lines, 1);
    }

    struct HybridAsrTranscriber {
        calls: std::sync::atomic::AtomicUsize,
        words: Vec<(&'static str, f64, f64)>,
    }

    impl HybridAsrTranscriber {
        fn new(words: &[(&'static str, f64, f64)]) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                words: words.to_vec(),
            }
        }
    }

    impl Transcriber for HybridAsrTranscriber {
        fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let words: Vec<TimedWord> = self
                .words
                .iter()
                .map(|(text, start, end)| TimedWord::new(*text, *start, *end).with_segment_index(0))
                .collect();
            let text = words
                .iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            Ok(Transcription {
                text: text.clone(),
                language: Some("en".into()),
                segments: vec![TranscriptSegment {
                    start_s: 0.0,
                    end_s: audio.duration_s(),
                    text,
                }],
                words,
                duration_s: audio.duration_s(),
            })
        }
        fn name(&self) -> &str {
            "fake-asr"
        }
    }

    struct HybridAligner {
        calls: std::sync::atomic::AtomicUsize,
        gamma_span: (f64, f64),
    }

    impl HybridAligner {
        fn new() -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                gamma_span: (2.5, 3.5),
            }
        }

        fn stretched_gamma() -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                // Starts before the missing line and spans it, like a misaligned
                // reference line when the reference is missing a line.
                gamma_span: (0.5, 3.5),
            }
        }
    }

    impl LyricAligner for HybridAligner {
        fn align(&self, _audio: &[f32], transcription: Transcription) -> Result<Transcription> {
            Ok(transcription)
        }
        fn align_lyrics(
            &self,
            _audio: &[f32],
            lines: &[String],
            language: Option<&str>,
        ) -> Result<Transcription> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut words = Vec::new();
            let mut segments = Vec::new();
            for (li, line) in lines.iter().enumerate() {
                let (start, end) = if line.contains("Alpha") {
                    (0.5, 1.3)
                } else if line.contains("Missing") || line.contains("Badfill") {
                    (1.7, 2.3)
                } else if line.contains("Gamma") {
                    self.gamma_span
                } else if line.contains("Goodfill") {
                    (3.6, 4.2)
                } else if line.contains("Omega") {
                    (4.5, 5.5)
                } else if line.contains("Oldline") {
                    (0.2, 0.8)
                } else {
                    (0.1, 0.4)
                };
                let confidence = if line.contains("Badfill") || line.contains("Oldline") {
                    0.05
                } else {
                    0.95
                };
                let parts: Vec<&str> = line.split_whitespace().collect();
                let count = parts.len().max(1);
                for (wi, part) in parts.iter().enumerate() {
                    let ws = start + (end - start) * wi as f64 / count as f64;
                    let we = start + (end - start) * (wi + 1) as f64 / count as f64;
                    words.push(
                        TimedWord::new(*part, ws, we)
                            .with_segment_index(li)
                            .with_confidence(confidence),
                    );
                }
                segments.push(TranscriptSegment {
                    start_s: start,
                    end_s: end,
                    text: line.clone(),
                });
            }
            Ok(Transcription {
                text: lines.join("\n"),
                language: language.map(|l| l.to_string()),
                segments,
                words,
                duration_s: 4.0,
            })
        }
        fn name(&self) -> &str {
            "hybrid-fake"
        }
    }

    fn hybrid_audio() -> AudioBuffer {
        AudioBuffer::from_mono(16_000, vec![0.1f32; 4 * 16_000]).unwrap()
    }

    #[test]
    fn hybrid_fill_adds_missing_reference_line_from_asr() {
        let audio = hybrid_audio();
        let reference = vec!["Alpha".to_string(), "Gamma".to_string()];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("Missing", 1.7, 2.0),
            ("phrase", 2.0, 2.3),
            ("Gamma", 2.5, 3.5),
        ]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber.clone())
            .aligner(aligner.clone())
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(
            transcriber.calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        // Initial reference alignment + combined reference+fill alignment.
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        let texts: Vec<&str> = result
            .document
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(texts, vec!["Alpha", "Missing phrase", "Gamma"]);
        assert_eq!(result.stats.lines, 3);
        assert_eq!(result.stats.filled_lines, 1);
        assert_eq!(result.stats.transcriber, "fake-asr");
        assert_eq!(result.stats.aligner, "hybrid-fake");
        assert_eq!(result.stats.low_confidence_lines, 0);
        assert_eq!(result.stats.dropped_lines, 0);
        assert!((result.document.lines[1].start_s - 1.7).abs() < 1e-9);
        let lrc = result.render_lrc();
        assert!(lrc.contains("[00:01.70]Missing phrase"), "{lrc}");
    }

    #[test]
    fn hybrid_fill_rejects_low_confidence_fill() {
        let audio = hybrid_audio();
        let reference = vec!["Alpha".to_string(), "Gamma".to_string()];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("Badfill", 1.7, 2.3),
            ("Gamma", 2.5, 3.5),
        ]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber)
            .aligner(aligner.clone())
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        let texts: Vec<&str> = result
            .document
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(texts, vec!["Alpha", "Gamma"]);
        assert_eq!(result.stats.filled_lines, 0);
        assert_eq!(result.stats.rejected_fill_lines, 1);
        // initial reference alignment + one combined alignment whose fill was rejected
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn hybrid_fill_rejects_bad_fill_and_keeps_good_fill() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 6 * 16_000]).unwrap();
        let reference = vec![
            "Alpha".to_string(),
            "Gamma".to_string(),
            "Omega".to_string(),
        ];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("Badfill", 1.7, 2.3),
            ("Gamma", 2.5, 3.5),
            ("Goodfill", 3.6, 4.2),
            ("Omega", 4.5, 5.5),
        ]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber)
            .aligner(aligner.clone())
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        let texts: Vec<&str> = result
            .document
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(texts, vec!["Alpha", "Gamma", "Goodfill", "Omega"]);
        assert_eq!(result.stats.filled_lines, 1);
        assert_eq!(result.stats.rejected_fill_lines, 1);
        // initial + combined(with bad) + combined(retained good only)
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[test]
    fn hybrid_fill_ignores_low_energy_candidate() {
        let sr = 16_000u32;
        let mut samples = vec![0.0f32; 4 * sr as usize];
        for (start_s, end_s) in [(0.5, 1.3), (2.5, 3.5)] {
            for (index, sample) in samples
                .iter_mut()
                .enumerate()
                .skip((start_s * sr as f64) as usize)
                .take(((end_s - start_s) * sr as f64) as usize)
            {
                *sample =
                    (2.0 * std::f32::consts::PI * 440.0 * index as f32 / sr as f32).sin() * 0.4;
            }
        }
        let audio = AudioBuffer::from_mono(sr, samples).unwrap();
        let reference = vec!["Alpha".to_string(), "Gamma".to_string()];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("Missing", 1.7, 2.0),
            ("phrase", 2.0, 2.3),
            ("Gamma", 2.5, 3.5),
        ]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber)
            .aligner(aligner.clone())
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(result.document.lines.len(), 2);
        assert_eq!(result.stats.filled_lines, 0);
        assert_eq!(result.stats.rejected_fill_lines, 0);
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn hybrid_fill_recovers_when_all_reference_lines_dropped() {
        let audio = hybrid_audio();
        let reference = vec!["Oldline".to_string()];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("Gamma", 2.5, 3.5),
        ]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber)
            .aligner(aligner.clone())
            .reference_quality(ReferenceQualityConfig::new(LowConfidenceAction::Drop))
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        let texts: Vec<&str> = result
            .document
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(texts, vec!["Alpha", "Gamma"]);
        assert_eq!(result.stats.low_confidence_lines, 1);
        assert_eq!(result.stats.dropped_lines, 1);
        assert_eq!(result.stats.filled_lines, 2);
        assert_eq!(result.stats.rejected_fill_lines, 0);
        // initial reference alignment (Oldline, dropped) + combined ASR-fill alignment
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn hybrid_fill_orders_by_reference_text_not_misaligned_times() {
        let audio = hybrid_audio();
        let reference = vec!["Alpha".to_string(), "Gamma".to_string()];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("Missing", 1.7, 2.0),
            ("phrase", 2.0, 2.3),
            ("Gamma", 2.5, 3.5),
        ]));
        // The reference line "Gamma" initially spans the missing line's audio;
        // ordering must come from the text diff position, not line starts.
        let aligner = Arc::new(HybridAligner::stretched_gamma());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber)
            .aligner(aligner)
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        let texts: Vec<&str> = result
            .document
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(texts, vec!["Alpha", "Missing phrase", "Gamma"]);
        assert_eq!(result.stats.filled_lines, 1);
    }

    #[test]
    fn inserted_asr_words_handles_cjk_chars_and_positions() {
        let reference: Vec<TimedWord> = "春风吹过山"
            .chars()
            .enumerate()
            .map(|(i, ch)| TimedWord::new(ch.to_string(), i as f64, i as f64 + 0.2))
            .collect();
        let asr: Vec<TimedWord> = "春风吹红花绿过山"
            .chars()
            .enumerate()
            .map(|(i, ch)| TimedWord::new(ch.to_string(), i as f64, i as f64 + 0.2))
            .collect();
        let inserted = inserted_asr_words(&reference, &asr, true);
        assert_eq!(inserted, vec![(3, 3), (4, 3), (5, 3)]);
    }

    #[test]
    fn hybrid_fill_ignores_covered_and_short_asr_fragments() {
        let audio = hybrid_audio();
        let reference = vec!["Alpha".to_string(), "Gamma".to_string()];
        // "oh" is uncovered but only 0.2 s long, so it must be ignored.
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[
            ("Alpha", 0.5, 1.3),
            ("oh", 1.75, 1.95),
            ("Gamma", 2.5, 3.5),
        ]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber.clone())
            .aligner(aligner.clone())
            .fill_missing_reference_lines(true)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(
            transcriber.calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(result.document.lines.len(), 2);
        assert_eq!(result.stats.filled_lines, 0);
        assert_eq!(result.stats.transcriber, "fake-asr");
    }

    #[test]
    fn pure_reference_mode_does_not_call_transcriber() {
        let audio = hybrid_audio();
        let reference = vec!["Alpha".to_string(), "Gamma".to_string()];
        let transcriber = Arc::new(HybridAsrTranscriber::new(&[]));
        let aligner = Arc::new(HybridAligner::new());
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(transcriber.clone())
            .aligner(aligner.clone())
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(
            transcriber.calls.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(aligner.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(result.document.lines.len(), 2);
        assert_eq!(result.stats.transcriber, "reference-lyrics");
        assert_eq!(result.stats.filled_lines, 0);
    }

    #[test]
    fn hybrid_fill_requires_transcriber() {
        let err = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .fill_missing_reference_lines(true)
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }

    struct LowScaleConfidenceAligner;

    impl LyricAligner for LowScaleConfidenceAligner {
        fn align(&self, _audio: &[f32], transcription: Transcription) -> Result<Transcription> {
            Ok(transcription)
        }
        fn align_lyrics(
            &self,
            _audio: &[f32],
            lines: &[String],
            language: Option<&str>,
        ) -> Result<Transcription> {
            let confidences = [0.24f32, 0.26, 0.25, 0.05];
            let mut words = Vec::new();
            let mut segments = Vec::new();
            for (li, line) in lines.iter().enumerate() {
                let start = 0.05 + li as f64 * 0.2;
                let end = start + 0.1;
                let confidence = confidences[li.min(confidences.len() - 1)];
                words.push(
                    TimedWord::new(line.clone(), start, end)
                        .with_segment_index(li)
                        .with_confidence(confidence),
                );
                segments.push(TranscriptSegment {
                    start_s: start,
                    end_s: end,
                    text: line.clone(),
                });
            }
            Ok(Transcription {
                text: lines.join("\n"),
                language: language.map(|l| l.to_string()),
                segments,
                words,
                duration_s: 1.0,
            })
        }
        fn name(&self) -> &str {
            "low-scale-fake"
        }
    }

    #[test]
    fn reference_quality_calibrates_to_low_scale_track() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 16_000]).unwrap();
        let reference = vec![
            "L0".to_string(),
            "L1".to_string(),
            "L2".to_string(),
            "L3".to_string(),
        ];
        // Absolute threshold 0.35 would flag all four low-scale lines; adaptive
        // calibration (p75 .2525 * 0.5 = .12625) flags only the 0.05 outlier.
        let warn_pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(LowScaleConfidenceAligner))
            .reference_quality(ReferenceQualityConfig::default())
            .build()
            .unwrap();
        let warned = warn_pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(warned.document.lines.len(), 4);
        assert_eq!(warned.stats.low_confidence_lines, 1);
        assert_eq!(warned.stats.dropped_lines, 0);

        let drop_pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(LowScaleConfidenceAligner))
            .reference_quality(ReferenceQualityConfig::new(LowConfidenceAction::Drop))
            .build()
            .unwrap();
        let dropped = drop_pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(dropped.document.lines.len(), 3);
        let texts: Vec<&str> = dropped
            .document
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(texts, vec!["L0", "L1", "L2"]);
        assert_eq!(dropped.stats.low_confidence_lines, 1);
        assert_eq!(dropped.stats.dropped_lines, 1);

        // Disabling relative calibration restores the absolute threshold and
        // flags every low-scale line.
        let absolute_only = ReferenceQualityConfig::default()
            .relative_confidence(0.0)
            .relative_energy(0.0);
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(LowScaleConfidenceAligner))
            .reference_quality(absolute_only)
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(result.stats.low_confidence_lines, 4);
    }

    #[test]
    fn builder_requires_components() {
        let err = LyricsPipeline::builder().build().unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }

    #[test]
    fn builder_rejects_invalid_quality_thresholds() {
        let err = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .reference_quality(ReferenceQualityConfig::default().min_confidence(-0.1))
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }

    #[test]
    fn builder_rejects_invalid_phrase_options() {
        let err = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .line_options(LineBuildOptions::default().phrase_gap_s(-1.0))
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
        let err = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .line_options(LineBuildOptions::default().phrase_max_chars(0))
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
        let err = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .line_options(LineBuildOptions::default().punctuation_gap_s(-0.5))
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }

    #[test]
    fn pipeline_restores_terminal_punctuation_when_enabled() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 32_000]).unwrap();
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .line_options(LineBuildOptions::new(Some("en")).restore_punctuation(true))
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(
                &audio,
                &["Hello world".to_string()],
                &MetadataOverrides::default(),
            )
            .unwrap();
        assert_eq!(result.document.lines[0].text, "Hello world.");
        assert_eq!(result.document.lines[0].words[1].text, "world.");
    }

    #[test]
    fn reference_mode_converts_chinese_only_when_requested() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 32_000]).unwrap();
        let reference = vec!["說好不哭".to_string()];

        let auto = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .build()
            .unwrap();
        let kept = auto
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(kept.document.lines[0].text, "說好不哭");
        assert_eq!(kept.document.lines[0].words[0].text, "說好不哭");

        let convert = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .chinese_conversion(ChineseConversion::T2s)
            .build()
            .unwrap();
        let converted = convert
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(converted.document.lines[0].text, "说好不哭");
        assert_eq!(converted.document.lines[0].words[0].text, "说好不哭");

        let traditional = convert
            .generate_audio_with_reference_lyrics(
                &audio,
                &["说好不哭".to_string()],
                &MetadataOverrides::default(),
            )
            .unwrap();
        // The same pipeline has T2S forced; a Traditional conversion pipeline
        // needs its own builder (checked below).
        assert_eq!(traditional.document.lines[0].text, "说好不哭");
        let back = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .chinese_conversion(ChineseConversion::S2t)
            .build()
            .unwrap()
            .generate_audio_with_reference_lyrics(
                &audio,
                &["说好不哭".to_string()],
                &MetadataOverrides::default(),
            )
            .unwrap();
        assert_eq!(back.document.lines[0].text, "說好不哭");
    }

    struct TraditionalAsrTranscriber;
    impl Transcriber for TraditionalAsrTranscriber {
        fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription> {
            let dur = audio.duration_s();
            let words = vec![
                TimedWord::new("說", 0.1_f64.min(dur), 0.2_f64.min(dur)),
                TimedWord::new("好", 0.2_f64.min(dur), 0.3_f64.min(dur)),
                TimedWord::new("不", 0.3_f64.min(dur), 0.4_f64.min(dur)),
                TimedWord::new("哭", 0.4_f64.min(dur), 0.5_f64.min(dur)),
            ];
            Ok(Transcription {
                text: "說好不哭".into(),
                language: Some("zh".into()),
                segments: vec![TranscriptSegment {
                    start_s: 0.1,
                    end_s: 0.5,
                    text: "說好不哭".into(),
                }],
                words,
                duration_s: dur,
            })
        }
        fn name(&self) -> &str {
            "fake-zh-asr"
        }
    }

    #[test]
    fn asr_mode_auto_simplifies_chinese_and_off_preserves_it() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 16_000]).unwrap();
        let auto = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(Arc::new(TraditionalAsrTranscriber))
            .build()
            .unwrap();
        let result = auto
            .generate_audio(&audio, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(result.document.lines.len(), 1);
        assert_eq!(result.document.lines[0].text, "说好不哭");
        let joined: String = result.document.lines[0]
            .words
            .iter()
            .map(|w| w.text.as_str())
            .collect();
        assert_eq!(joined, "说好不哭");

        let off = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(Arc::new(TraditionalAsrTranscriber))
            .chinese_conversion(ChineseConversion::Off)
            .build()
            .unwrap()
            .generate_audio(&audio, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(off.document.lines[0].text, "說好不哭");
    }

    #[test]
    fn split_lines_applies_to_asr_and_reference_modes() {
        let audio = AudioBuffer::from_mono(16_000, vec![0.1f32; 32_000]).unwrap();
        let reference = vec!["Hello world again".to_string()];
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .line_options(
                LineBuildOptions::new(Some("en"))
                    .split_lines(true)
                    .phrase_gap_s(0.30),
            )
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        // FakeReferenceAligner spaces words 0.2 s apart with 0.15 s duration
        // (0.05 s gaps) -> one phrase group unless max chars triggers; with
        // phrase_gap 0.04 the two groups split.
        assert_eq!(result.document.lines.len(), 1);
        assert_eq!(result.document.lines[0].text, "Hello world again");

        let split = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .aligner(Arc::new(FakeReferenceAligner))
            .line_options(
                LineBuildOptions::new(Some("en"))
                    .split_lines(true)
                    .phrase_gap_s(0.04),
            )
            .build()
            .unwrap()
            .generate_audio_with_reference_lyrics(&audio, &reference, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(split.document.lines.len(), 3);
        assert_eq!(split.document.lines[0].text, "Hello");
        assert_eq!(split.document.lines[2].text, "again");

        let asr = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(Arc::new(FakeTranscriber))
            .line_options(
                LineBuildOptions::new(Some("en"))
                    .split_lines(true)
                    .phrase_max_chars(5)
                    .phrase_gap_s(0.30),
            )
            .build()
            .unwrap()
            .generate_audio(&audio, &MetadataOverrides::default())
            .unwrap();
        assert_eq!(asr.document.lines.len(), 4, "{:?}", asr.document.lines);
        assert_eq!(asr.document.lines[0].text, "Hello");
        assert_eq!(asr.document.lines[1].text, "world.");
        assert_eq!(asr.document.lines[2].text, "Second");
        assert_eq!(asr.document.lines[3].text, "line");
    }
    struct InstrumentalTranscriber;
    impl Transcriber for InstrumentalTranscriber {
        fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription> {
            Ok(Transcription {
                text: String::new(),
                language: Some("zh".into()),
                segments: Vec::new(),
                words: Vec::new(),
                duration_s: audio.duration_s(),
            })
        }
        fn name(&self) -> &str {
            "instrumental-fake"
        }
    }

    #[test]
    fn instrumental_asr_emits_complete_marker_document() {
        let sr = 16_000u32;
        let audio = AudioBuffer::from_mono(sr, vec![0.0f32; sr as usize * 3]).unwrap();
        let pipeline = LyricsPipeline::builder()
            .separator(Arc::new(NoopSeparator))
            .transcriber(Arc::new(InstrumentalTranscriber))
            .build()
            .unwrap();
        let result = pipeline
            .generate_audio(&audio, &MetadataOverrides::new().title("No Vocals"))
            .unwrap();
        assert!(result.stats.instrumental);
        assert_eq!(result.stats.lines, 1);
        assert_eq!(result.stats.words, 0);
        assert_eq!(result.stats.aligner, "none");
        assert_eq!(result.document.lines.len(), 1);
        let line = &result.document.lines[0];
        assert_eq!(line.text, "♪ 纯音乐，请欣赏");
        assert_eq!(line.start_s, 0.0);
        assert!((line.end_s - 3.0).abs() < 1e-9);
        assert!(line.words.is_empty());
        let lrc = result.render_lrc();
        assert!(lrc.contains("[00:00.00]♪ 纯音乐，请欣赏"), "{lrc}");
        let ttml = result.render_ttml();
        assert!(
            ttml.contains(
                "<p begin=\"00:00:00.000\" end=\"00:00:03.000\" xml:space=\"preserve\">♪ 纯音乐，请欣赏</p>"
            ),
            "{ttml}"
        );
    }
}
