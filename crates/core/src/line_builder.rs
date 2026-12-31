// SPDX-License-Identifier: MIT OR Apache-2.0
//! Group timed transcription units into LRC lines.
//!
//! This is a Rust port of the heuristic used by the Python prototype: break on
//! strong punctuation, a detected pause, or when a line exceeds its maximum
//! duration / character count. The key difference is that pauses are detected
//! from the actual vocal energy envelope (Whisper.cpp DTW timestamps are
//! contiguous, so word-end gaps alone cannot reveal pauses).

use crate::lang::is_cjk;
use crate::model::{LyricLine, TimedWord, Transcription};

/// How many characters (ignoring spaces? no: rendered chars including spaces)
/// trigger a line break by default.
pub const DEFAULT_MAX_LINE_S: f64 = 8.0;
pub const DEFAULT_MAX_LINE_CHARS_EN: usize = 48;
pub const DEFAULT_MAX_LINE_CHARS_CJK: usize = 18;
pub const DEFAULT_LINE_GAP_S_EN: f64 = 0.8;
pub const DEFAULT_LINE_GAP_S_CJK: f64 = 0.5;
pub const DEFAULT_PHRASE_GAP_S: f64 = 0.30;
pub const DEFAULT_PHRASE_MAX_CHARS_EN: usize = 24;
pub const DEFAULT_PHRASE_MAX_CHARS_CJK: usize = 12;

/// Low-energy intervals in a vocal track, used to detect phrase pauses.
#[derive(Debug, Clone, Default)]
pub struct PauseMap {
    /// Sorted, non-overlapping `(start_s, end_s)` intervals.
    pauses: Vec<(f64, f64)>,
}

impl PauseMap {
    /// Detect low-energy runs in mono 16 kHz (or any-rate) samples.
    ///
    /// Frames are 20 ms with 10 ms hop; a frame is silent when its RMS is below
    /// 5% of the loudest frame (relative threshold, robust to level differences).
    /// Runs shorter than 80 ms are discarded and runs separated by <60 ms are
    /// merged.
    pub fn from_samples(samples: &[f32], sample_rate: u32) -> Self {
        if samples.is_empty() || sample_rate == 0 {
            return Self::default();
        }
        let sr = sample_rate as f64;
        let frame = ((sr * 0.020).round() as usize).max(1);
        let hop = (frame / 2).max(1);
        let mut rms = Vec::with_capacity(samples.len() / hop + 1);
        let mut start = 0usize;
        while start < samples.len() {
            let end = (start + frame).min(samples.len());
            let slice = &samples[start..end];
            let mean_sq = slice.iter().map(|s| s * s).sum::<f32>() / slice.len() as f32;
            rms.push(mean_sq.sqrt());
            start += hop;
        }
        let peak = rms.iter().copied().fold(0.0f32, f32::max);
        if peak < 1e-5 {
            // Effectively digital silence: one pause covering the whole clip.
            let dur = samples.len() as f64 / sr;
            return Self {
                pauses: vec![(0.0, dur)],
            };
        }
        let threshold = peak * 0.05;
        let frame_s = frame as f64 / sr;
        let hop_s = hop as f64 / sr;

        let mut runs: Vec<(f64, f64)> = Vec::new();
        let mut run_start: Option<usize> = None;
        for (i, &value) in rms.iter().enumerate() {
            if value < threshold {
                if run_start.is_none() {
                    run_start = Some(i);
                }
            } else if let Some(s) = run_start.take() {
                let start_s = s as f64 * hop_s;
                let end_s = ((i - 1) as f64 * hop_s + frame_s).min(samples.len() as f64 / sr);
                runs.push((start_s, end_s));
            }
        }
        if let Some(s) = run_start {
            let start_s = s as f64 * hop_s;
            let end_s = samples.len() as f64 / sr;
            runs.push((start_s, end_s));
        }

        // Merge runs separated by a tiny gap (a single consonant / breath frame).
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (s, e) in runs {
            if let Some(last) = merged.last_mut() {
                if s - last.1 <= 0.06 {
                    last.1 = e;
                    continue;
                }
            }
            merged.push((s, e));
        }
        merged.retain(|&(s, e)| e - s >= 0.08);
        Self { pauses: merged }
    }

    pub fn pauses(&self) -> &[(f64, f64)] {
        &self.pauses
    }

    pub fn is_empty(&self) -> bool {
        self.pauses.is_empty()
    }

    /// Map each sufficiently long silence interval to the word boundary it belongs to.
    ///
    /// A boundary at index `j` means "a pause occurs immediately before `words[j]`".
    /// For every pause of at least `min_duration_s`, the boundary whose word starts
    /// closest to the pause end (within `[pause_start - 0.10 s, pause_end + tolerance_s]`)
    /// is selected. This assigns each pause exactly once even when a word's estimated
    /// onset overlaps the detected silence by a few frames. Leading silence before
    /// the first word and trailing silence after the last word are ignored.
    pub fn boundary_indices(
        &self,
        words: &[TimedWord],
        min_duration_s: f64,
        tolerance_s: f64,
    ) -> std::collections::BTreeSet<usize> {
        let mut out = std::collections::BTreeSet::new();
        if words.len() < 2 {
            return out;
        }
        for &(s, e) in &self.pauses {
            if e - s < min_duration_s {
                continue;
            }
            // Leading silence before the first word is never a line break.
            if e <= words[0].start_s + 0.35 {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for (j, word) in words.iter().enumerate().skip(1) {
                if !word.word_start {
                    continue;
                }
                let t = word.start_s;
                if t >= s - 0.10 && t <= e + tolerance_s {
                    let score = (t - e).abs();
                    if best.is_none_or(|(_, best_score)| score < best_score) {
                        best = Some((j, score));
                    }
                }
            }
            if let Some((j, _)) = best {
                out.insert(j);
            }
        }
        out
    }
}

/// Options for [`build_lines`].
#[derive(Debug, Clone)]
pub struct LineBuildOptions {
    /// Normalized language code (e.g. `zh`, `en`, `ja`); `None` uses spaced defaults.
    pub language: Option<String>,
    pub max_line_s: f64,
    /// `None` selects 48 for spaced languages / 18 for Chinese & Japanese.
    pub max_line_chars: Option<usize>,
    /// `None` selects 0.8 s for spaced languages / 0.5 s for Chinese & Japanese.
    pub line_gap_s: Option<f64>,
    pub offset_ms: f64,
    /// Split each built line into multiple timestamped phrase sub-lines
    /// (`--split-lines`).
    pub split_lines: bool,
    /// Pause gap (seconds) that starts a new phrase group/sub-line.
    pub phrase_gap_s: f64,
    /// `None` selects 24 chars for spaced languages / 12 for Chinese & Japanese.
    pub phrase_max_chars: Option<usize>,
    /// Optionally add commas at vocal pauses and a terminal mark at line ends
    /// (`--restore-punctuation`; off by default).
    pub restore_punctuation: bool,
    /// Minimum pause duration (seconds) for an internal punctuation mark.
    pub punctuation_gap_s: f64,
}

impl Default for LineBuildOptions {
    fn default() -> Self {
        Self {
            language: None,
            max_line_s: DEFAULT_MAX_LINE_S,
            max_line_chars: None,
            line_gap_s: None,
            offset_ms: 0.0,
            split_lines: false,
            phrase_gap_s: DEFAULT_PHRASE_GAP_S,
            phrase_max_chars: None,
            restore_punctuation: false,
            punctuation_gap_s: 0.50,
        }
    }
}

impl LineBuildOptions {
    pub fn new(language: Option<&str>) -> Self {
        Self {
            language: language.and_then(|l| crate::lang::normalize_language_code(Some(l))),
            ..Default::default()
        }
    }

    pub fn max_line_chars(mut self, value: usize) -> Self {
        self.max_line_chars = Some(value);
        self
    }

    pub fn line_gap_s(mut self, value: f64) -> Self {
        self.line_gap_s = Some(value);
        self
    }

    pub fn max_line_s(mut self, value: f64) -> Self {
        self.max_line_s = value;
        self
    }

    pub fn offset_ms(mut self, value: f64) -> Self {
        self.offset_ms = value;
        self
    }

    /// Split each line into multiple timestamped phrase sub-lines.
    pub fn split_lines(mut self, enabled: bool) -> Self {
        self.split_lines = enabled;
        self
    }

    pub fn phrase_gap_s(mut self, value: f64) -> Self {
        self.phrase_gap_s = value;
        self
    }

    pub fn phrase_max_chars(mut self, value: usize) -> Self {
        self.phrase_max_chars = Some(value);
        self
    }

    pub fn restore_punctuation(mut self, enabled: bool) -> Self {
        self.restore_punctuation = enabled;
        self
    }

    pub fn punctuation_gap_s(mut self, value: f64) -> Self {
        self.punctuation_gap_s = value;
        self
    }
}

pub(crate) fn render_text(units: &[TimedWord], cjk: bool) -> String {
    if cjk {
        let mut out = String::new();
        for (i, unit) in units.iter().enumerate() {
            if i > 0 && unit.space_before && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&unit.text);
        }
        out.trim().to_string()
    } else {
        units
            .iter()
            .map(|u| u.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn is_single_char_particle(unit: &TimedWord) -> bool {
    const PARTICLES: &str = "的就了着是我你他她在有也不都又还很把被与和而但或及其之这那个们过";
    if !unit.word_start {
        return false;
    }
    let mut chars = unit.text.chars();
    matches!((chars.next(), chars.next()), (Some(c), None) if PARTICLES.contains(c))
}

fn is_hard_end(text: &str, spaced_period: bool) -> bool {
    let trimmed = text.trim_end();
    if trimmed.ends_with(['。', '！', '？', '!', '?', ';', '；']) {
        return true;
    }
    spaced_period && trimmed.ends_with('.')
}

/// Group timed units into complete lyric lines.
///
/// `pauses` is an optional energy-envelope pause map (normally built from the
/// mono 16 kHz vocal track). Without it, only punctuation and length limits
/// break lines (and word-end gaps if a custom transcriber provides real ends).
pub fn build_lines(
    words: &[TimedWord],
    pauses: Option<&PauseMap>,
    options: &LineBuildOptions,
) -> Vec<LyricLine> {
    let words: Vec<TimedWord> = words
        .iter()
        .filter(|w| !w.text.trim().is_empty())
        .cloned()
        .collect();
    if words.is_empty() {
        return Vec::new();
    }
    let cjk = is_cjk(options.language.as_deref());
    let english = options.language.as_deref() == Some("en");
    let max_chars = options.max_line_chars.unwrap_or(if cjk {
        DEFAULT_MAX_LINE_CHARS_CJK
    } else {
        DEFAULT_MAX_LINE_CHARS_EN
    });
    let gap_s = options.line_gap_s.unwrap_or(if cjk {
        DEFAULT_LINE_GAP_S_CJK
    } else {
        DEFAULT_LINE_GAP_S_EN
    });
    let offset_s = options.offset_ms / 1000.0;
    let pause_boundaries = pauses
        .map(|p| p.boundary_indices(&words, gap_s, 0.80))
        .unwrap_or_default();

    let mut lines: Vec<LyricLine> = Vec::new();
    let mut current: Vec<TimedWord> = Vec::new();

    let flush = |units: &mut Vec<TimedWord>, lines: &mut Vec<LyricLine>| {
        if units.is_empty() {
            return;
        }
        let text = render_text(units, cjk);
        if text.is_empty() {
            units.clear();
            return;
        }
        let start = (units[0].start_s + offset_s).max(0.0);
        let mut end = (units[units.len() - 1].end_s + offset_s).max(start);
        if end <= start {
            end = start + 0.05;
        }
        let shifted: Vec<TimedWord> = units.iter().map(|u| u.shifted(offset_s)).collect();
        lines.push(LyricLine {
            start_s: start,
            end_s: end,
            text,
            words: shifted,
        });
        units.clear();
    };

    for (i, word) in words.iter().enumerate() {
        current.push(word.clone());
        let Some(next) = words.get(i + 1) else {
            flush(&mut current, &mut lines);
            break;
        };
        let hard_end = is_hard_end(&word.text, english);
        // With an energy pause map, trust it exclusively: character-level end
        // estimates inside held notes are not real pauses. Without a map, fall
        // back to the gap between word end and the next onset.
        let gap_pause = next.start_s - word.end_s >= gap_s;
        let pause = if pauses.is_some() {
            // Energy pauses are authoritative for CJK. For spaced languages the
            // word-level gap is also reliable and catches pauses hidden by backing
            // vocals / thresholding.
            pause_boundaries.contains(&(i + 1)) || (!cjk && gap_pause)
        } else {
            gap_pause
        };
        let preview = render_text(&current, cjk);
        let dur = current
            .last()
            .map(|w| w.end_s - current[0].start_s)
            .unwrap_or(0.0);
        // Defer length checks until the end of the current token: per-character
        // CJK units of one Whisper token must stay together on one line, and the
        // whole token that crosses the limit is kept (like the Python prototype).
        let mid_token = !next.word_start;
        let too_long =
            !mid_token && (dur > options.max_line_s || preview.chars().count() > max_chars);

        if hard_end || pause || too_long {
            if too_long && !pause && current.len() > 1 {
                // Mirror the Python heuristic: do not leave a single-character
                // particle (的/了/就/...) at the end of an over-long line; move it
                // to the next line instead.
                if current.last().is_some_and(is_single_char_particle) {
                    let moved = current.pop().expect("len > 1");
                    flush(&mut current, &mut lines);
                    current.push(moved);
                    continue;
                }
            }
            flush(&mut current, &mut lines);
        }
    }
    flush(&mut current, &mut lines);

    // Keep starts monotonic.
    let mut last = -1.0f64;
    for line in &mut lines {
        if line.start_s <= last {
            line.start_s = last + 0.01;
            if let Some(first) = line.words.first_mut() {
                first.start_s = line.start_s;
            }
            if line.end_s < line.start_s {
                line.end_s = line.start_s;
            }
        }
        last = line.start_s;
    }
    lines
}

/// Split a line's words into short timed phrase groups (for enhanced-group
/// markers and `--split-lines`). Mirrors the Python prototype: break at strong
/// sentence punctuation, at a pause `>= phrase_gap_s`, or before a word would
/// exceed `phrase_max_chars` (moving a trailing single-character particle to
/// the next group instead of leaving it stranded).
pub fn group_words_by_phrase(
    words: &[TimedWord],
    language: Option<&str>,
    phrase_gap_s: f64,
    phrase_max_chars: Option<usize>,
) -> Vec<Vec<TimedWord>> {
    let cjk = is_cjk(language);
    let english = language.and_then(|l| crate::lang::normalize_language_code(Some(l)))
        == Some("en".to_string());
    let max_chars = phrase_max_chars.unwrap_or(if cjk {
        DEFAULT_PHRASE_MAX_CHARS_CJK
    } else {
        DEFAULT_PHRASE_MAX_CHARS_EN
    });
    let words: Vec<TimedWord> = words
        .iter()
        .filter(|w| !w.text.trim().is_empty())
        .cloned()
        .collect();
    let mut groups: Vec<Vec<TimedWord>> = Vec::new();
    let mut current: Vec<TimedWord> = Vec::new();
    for (i, word) in words.iter().enumerate() {
        if !current.is_empty() && render_text(&current, cjk).chars().count() >= max_chars {
            if current.len() > 1 && is_single_char_particle(current.last().expect("len > 1")) {
                let moved = current.pop().expect("len > 1");
                groups.push(std::mem::take(&mut current));
                current.push(moved);
            } else {
                groups.push(std::mem::take(&mut current));
            }
        }
        current.push(word.clone());
        let Some(next) = words.get(i + 1) else {
            break;
        };
        let hard = is_hard_end(&word.text, english);
        let gap = next.start_s - word.end_s;
        if hard || gap >= phrase_gap_s {
            groups.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

/// Split each LRC line into multiple timestamped phrase sub-lines. The first
/// word of each group starts the sub-line; starts are kept monotonic.
pub fn split_lines_by_phrase(
    lines: &[LyricLine],
    language: Option<&str>,
    phrase_gap_s: f64,
    phrase_max_chars: Option<usize>,
) -> Vec<LyricLine> {
    let cjk = is_cjk(language);
    let mut out: Vec<LyricLine> = Vec::new();
    for line in lines {
        if line.words.is_empty() {
            out.push(line.clone());
            continue;
        }
        for group in group_words_by_phrase(&line.words, language, phrase_gap_s, phrase_max_chars) {
            if group.is_empty() {
                continue;
            }
            let text = render_text(&group, cjk);
            if text.trim().is_empty() {
                continue;
            }
            let start = group[0].start_s;
            let end = group[group.len() - 1].end_s.max(start + 0.05);
            out.push(LyricLine {
                start_s: start,
                end_s: end,
                text,
                words: group,
            });
        }
    }
    let mut last = -1.0f64;
    for line in &mut out {
        if line.start_s <= last {
            line.start_s = last + 0.01;
            if let Some(first) = line.words.first_mut() {
                first.start_s = line.start_s;
            }
            if line.end_s < line.start_s {
                line.end_s = line.start_s;
            }
        }
        last = line.start_s;
    }
    out
}

/// Build one [`LyricLine`] per segment of a reference-lyrics transcription.
///
/// Reference-lyrics alignment already knows the intended line breaks, so this
/// keeps segment boundaries instead of running the pause/length heuristics of
/// [`build_lines`]. Words are grouped by `TimedWord::segment_index`; each line
/// text is rendered from its words (CJK preserves `space_before`, spaced
/// languages join words with single spaces). The `offset_ms` shift is applied.
pub fn build_lines_from_segments(
    transcription: &Transcription,
    options: &LineBuildOptions,
) -> Vec<LyricLine> {
    let cjk = is_cjk(options.language.as_deref());
    let offset_s = options.offset_ms / 1000.0;
    let mut lines: Vec<LyricLine> = Vec::new();
    for (si, _segment) in transcription.segments.iter().enumerate() {
        let units: Vec<TimedWord> = transcription
            .words
            .iter()
            .filter(|w| w.segment_index == Some(si) && !w.text.trim().is_empty())
            .cloned()
            .collect();
        if units.is_empty() {
            continue;
        }
        let text = render_text(&units, cjk);
        if text.is_empty() {
            continue;
        }
        let start = (units[0].start_s + offset_s).max(0.0);
        let mut end = (units[units.len() - 1].end_s + offset_s).max(start);
        if end <= start {
            end = start + 0.05;
        }
        let shifted: Vec<TimedWord> = units.iter().map(|u| u.shifted(offset_s)).collect();
        lines.push(LyricLine {
            start_s: start,
            end_s: end,
            text,
            words: shifted,
        });
    }
    // Keep starts monotonic even if a custom aligner returned overlapping lines.
    let mut last = -1.0f64;
    for line in &mut lines {
        if line.start_s <= last {
            line.start_s = last + 0.01;
            if let Some(first) = line.words.first_mut() {
                first.start_s = line.start_s;
            }
            if line.end_s < line.start_s {
                line.end_s = line.start_s;
            }
        }
        last = line.start_s;
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cjk_word(text: &str, start: f64, end: f64) -> TimedWord {
        TimedWord::new(text, start, end)
    }

    #[test]
    fn pause_map_detects_silence_gaps() {
        let sr = 16_000u32;
        let tone = |dur_s: f64| -> Vec<f32> {
            let n = (dur_s * sr as f64) as usize;
            (0..n)
                .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.4)
                .collect()
        };
        let silence = |dur_s: f64| -> Vec<f32> { vec![0.0; (dur_s * sr as f64) as usize] };
        let mut samples = Vec::new();
        samples.extend(silence(1.0)); // leading silence 0..1
        samples.extend(tone(1.0)); // 1..2
        samples.extend(silence(0.6)); // 2..2.6
        samples.extend(tone(1.0)); // 2.6..3.6
        let map = PauseMap::from_samples(&samples, sr);
        assert!(
            map.pauses().iter().any(|&(s, e)| s < 0.11 && e > 0.9),
            "{:?}",
            map.pauses()
        );
        assert!(
            map.pauses()
                .iter()
                .any(|&(s, e)| (s - 2.0).abs() < 0.11 && e > 2.5),
            "{:?}",
            map.pauses()
        );

        let words = vec![
            cjk_word("a", 0.0, 0.3),
            cjk_word("b", 1.2, 1.5),
            cjk_word("c", 2.6, 2.9),
            cjk_word("d", 3.5, 3.8),
        ];
        let boundaries = map.boundary_indices(&words, 0.5, 0.30);
        assert!(boundaries.contains(&1), "{boundaries:?}");
        assert!(boundaries.contains(&2), "{boundaries:?}");
        assert!(!boundaries.contains(&3), "{boundaries:?}");
    }

    #[test]
    fn breaks_cjk_lines_on_pause_and_punctuation() {
        // One character per timed unit: 9 chars up to 2.7 s, pause 2.7..3.3,
        // then 6 chars from 3.3 s. DTW-style token times with no explicit gaps.
        let first = "晨光照进窗台微风吹来";
        let second = "远方灯火明";
        let mut words: Vec<TimedWord> = first
            .chars()
            .enumerate()
            .map(|(i, c)| cjk_word(&c.to_string(), i as f64 * 0.3, (i + 1) as f64 * 0.3))
            .collect();
        words.extend(second.chars().enumerate().map(|(j, c)| {
            let start = 3.3 + j as f64 * 0.2;
            cjk_word(&c.to_string(), start, start + 0.2)
        }));

        let sr = 16_000u32;
        let mut audio = Vec::new();
        let tone_n = (2.7 * sr as f64) as usize;
        let sil_n = (0.6 * sr as f64) as usize;
        let tail_n = 3 * sr as usize;
        audio.extend((0..tone_n).map(|i| (i as f32 * 0.2).sin() * 0.4));
        audio.extend(vec![0.0; sil_n]);
        audio.extend((0..tail_n).map(|i| (i as f32 * 0.2).sin() * 0.4));
        let pauses = PauseMap::from_samples(&audio, sr);
        let lines = build_lines(
            &words,
            Some(&pauses),
            &LineBuildOptions::new(Some("zh")).line_gap_s(0.5),
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0].text, "晨光照进窗台微风吹来");
        assert_eq!(lines[1].text, "远方灯火明");
        assert!((lines[1].start_s - 3.3).abs() < 1e-9);
    }

    #[test]
    fn phrase_groups_break_on_gap_punctuation_and_length() {
        let word = |text: &str, start: f64, end: f64| TimedWord::new(text, start, end);
        let words = vec![
            word("你", 0.0, 0.2),
            word("好", 0.2, 0.4),
            word("。", 0.4, 0.5),
            word("我", 0.9, 1.1),
            word("爱", 1.1, 1.2),
            word("你", 1.2, 1.4),
        ];
        let groups = group_words_by_phrase(&words, Some("zh"), 0.30, None);
        assert_eq!(groups.len(), 2, "{groups:?}");
        assert_eq!(render_text(&groups[0], true), "你好。");
        assert_eq!(render_text(&groups[1], true), "我爱你");

        // Gap within a line starts a phrase group even without punctuation.
        let words = vec![
            word("你", 0.0, 0.2),
            word("好", 0.2, 0.4),
            word("我", 0.8, 1.0),
            word("爱", 1.0, 1.2),
        ];
        let groups = group_words_by_phrase(&words, Some("zh"), 0.30, None);
        assert_eq!(groups.len(), 2, "{groups:?}");
        assert_eq!(render_text(&groups[1], true), "我爱");

        // Max chars splits at word boundaries and moves a trailing particle.
        let texts = ["一", "二", "三", "的", "四", "五"];
        let words: Vec<TimedWord> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| word(t, i as f64 * 0.2, (i + 1) as f64 * 0.2))
            .collect();
        let groups = group_words_by_phrase(&words, Some("zh"), 10.0, Some(4));
        let rendered: Vec<String> = groups.iter().map(|g| render_text(g, true)).collect();
        assert_eq!(rendered, vec!["一二三", "的四五"], "{rendered:?}");
    }

    #[test]
    fn split_lines_by_phrase_emits_timed_sub_lines() {
        let words = vec![
            TimedWord::new("Hello", 0.0, 0.3),
            TimedWord::new("world", 0.3, 0.6),
            TimedWord::new("again", 1.0, 1.3),
        ];
        let lines = vec![LyricLine {
            start_s: 0.0,
            end_s: 1.3,
            text: "Hello world again".into(),
            words,
        }];
        let split = split_lines_by_phrase(&lines, Some("en"), 0.30, None);
        assert_eq!(split.len(), 2, "{split:?}");
        assert_eq!(split[0].text, "Hello world");
        assert_eq!(split[1].text, "again");
        assert!((split[0].start_s - 0.0).abs() < 1e-9);
        assert!((split[1].start_s - 1.0).abs() < 1e-9);
        assert_eq!(split[1].words[0].text, "again");
    }

    #[test]
    fn english_breaks_on_period_and_max_chars() {
        let words = vec![
            TimedWord::new("Hello", 0.0, 0.5),
            TimedWord::new("world.", 0.5, 1.0),
            TimedWord::new("This", 1.0, 1.2),
            TimedWord::new("is", 1.2, 1.3),
            TimedWord::new("a", 1.3, 1.4),
            TimedWord::new("test", 1.4, 1.8),
        ];
        let lines = build_lines(
            &words,
            None,
            &LineBuildOptions::new(Some("en")).offset_ms(100.0),
        );
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "Hello world.");
        assert_eq!(lines[1].text, "This is a test");
        assert!((lines[0].start_s - 0.1).abs() < 1e-9);
        assert!((lines[1].start_s - 1.1).abs() < 1e-9);
    }
}
