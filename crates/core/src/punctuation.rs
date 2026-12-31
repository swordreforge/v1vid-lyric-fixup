// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional heuristic punctuation restoration for unpunctuated lyrics.
//!
//! Off by default (`--restore-punctuation` enables it). It never rewrites
//! existing text: it only appends CJK/ASCII separators to timed words at
//! detected pauses and a terminal mark at the end of a line when the line does
//! not already end with punctuation. Pauses come from the vocal-energy
//! [`PauseMap`](crate::line_builder::PauseMap), so a held note inside a word
//! is not treated as a phrase break.

use crate::lang::is_cjk;
use crate::line_builder::{PauseMap, render_text};
use crate::model::LyricLine;

const CJK_INTERNAL: char = '，';
const CJK_TERMINAL: char = '。';
const ASCII_INTERNAL: char = ',';
const ASCII_TERMINAL: char = '.';

fn strip_closing_quotes(text: &str) -> &str {
    text.trim_end_matches(['"', '\'', '”', '’', '」', '』', '）', ')', ']', '】'])
}

fn ends_with_any(text: &str, chars: &str) -> bool {
    strip_closing_quotes(text)
        .trim_end()
        .chars()
        .last()
        .is_some_and(|c| chars.contains(c))
}

fn ends_with_any_punctuation(text: &str) -> bool {
    ends_with_any(text, "，,、；;：:。！？!?.…—")
}

/// Restore punctuation on already-built lines using vocal-energy pauses.
///
/// For each line:
/// * a pause of at least `gap_s` between words inserts `，`/`,` after the
///   preceding word unless it already ends in punctuation;
/// * the end of the line gets `。` for CJK languages or `.` for spaced
///   languages unless it already ends with terminal punctuation.
///
/// Returns the number of lines modified. If a line's words are empty it is
/// left untouched.
pub fn restore_punctuation(
    lines: &mut [LyricLine],
    pauses: Option<&PauseMap>,
    language: Option<&str>,
    gap_s: f64,
) -> usize {
    let cjk = is_cjk(language);
    let internal = if cjk { CJK_INTERNAL } else { ASCII_INTERNAL };
    let terminal = if cjk { CJK_TERMINAL } else { ASCII_TERMINAL };
    let mut changed = 0usize;
    for line in lines {
        if line.words.is_empty() {
            continue;
        }
        let mut modified = false;
        if let Some(pauses) = pauses {
            let boundaries = pauses.boundary_indices(&line.words, gap_s, 0.50);
            for boundary in boundaries {
                if boundary == 0 || boundary >= line.words.len() {
                    continue;
                }
                let previous = &mut line.words[boundary - 1];
                if !previous.text.trim().is_empty()
                    && !ends_with_any_punctuation(previous.text.trim_end())
                {
                    previous.text.push(internal);
                    modified = true;
                }
            }
        }
        if let Some(last) = line.words.last_mut() {
            if !last.text.trim().is_empty() && !ends_with_any_punctuation(last.text.trim_end()) {
                last.text.push(terminal);
                modified = true;
            }
        }
        if modified {
            line.text = render_text(&line.words, cjk);
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TimedWord;

    fn tone(sr: u32, dur_s: f64) -> Vec<f32> {
        (0..(dur_s * sr as f64) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin() * 0.4)
            .collect()
    }

    fn two_phrase_audio() -> PauseMap {
        let sr = 16_000u32;
        let mut samples = tone(sr, 2.0); // words 0..2
        samples.extend(vec![0.0f32; sr as usize]); // 1 s pause 2..3
        samples.extend(tone(sr, 2.0)); // word 2 at 3..4
        PauseMap::from_samples(&samples, sr)
    }

    #[test]
    fn restores_commas_at_pauses_and_terminal_marks() {
        let pauses = two_phrase_audio();
        let mut lines = vec![LyricLine {
            start_s: 0.0,
            end_s: 4.0,
            text: "Hello world again".into(),
            words: vec![
                TimedWord::new("Hello", 0.0, 1.0),
                TimedWord::new("world", 1.0, 2.0),
                TimedWord::new("again", 3.0, 4.0),
            ],
        }];
        let changed = restore_punctuation(&mut lines, Some(&pauses), Some("en"), 0.5);
        assert_eq!(changed, 1);
        assert_eq!(lines[0].text, "Hello world, again.");
        assert_eq!(lines[0].words[1].text, "world,");
    }

    #[test]
    fn restores_cjk_punctuation_without_touching_existing() {
        let pauses = two_phrase_audio();
        let mut lines = vec![LyricLine {
            start_s: 0.0,
            end_s: 4.0,
            text: "你好世界".into(),
            words: vec![
                TimedWord::new("你", 0.0, 1.0),
                TimedWord::new("好", 1.0, 2.0),
                TimedWord::new("世", 3.0, 3.5),
                TimedWord::new("界", 3.5, 4.0),
            ],
        }];
        let changed = restore_punctuation(&mut lines, Some(&pauses), Some("zh"), 0.5);
        assert_eq!(changed, 1);
        assert_eq!(lines[0].text, "你好，世界。");

        let mut already = vec![LyricLine {
            start_s: 0.0,
            end_s: 1.0,
            text: "好了，".into(),
            words: vec![
                TimedWord::new("好", 0.0, 0.5),
                TimedWord::new("了，", 0.5, 1.0),
            ],
        }];
        // Existing trailing punctuation is never duplicated or followed by a
        // second terminal mark.
        let changed = restore_punctuation(&mut already, None, Some("zh"), 0.5);
        assert_eq!(changed, 0);
        assert_eq!(already[0].text, "好了，");
        assert_eq!(already[0].words[1].text, "了，");

        let mut terminal = vec![LyricLine {
            start_s: 0.0,
            end_s: 1.0,
            text: "好了。".into(),
            words: vec![TimedWord::new("好了。", 0.0, 1.0)],
        }];
        let changed = restore_punctuation(&mut terminal, None, Some("zh"), 0.5);
        assert_eq!(changed, 0);
        assert_eq!(terminal[0].text, "好了。");
    }
}
