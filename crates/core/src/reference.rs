// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reference lyrics file parsing for `--lyrics` mode.
//!
//! Accepted inputs:
//! * plain text: one lyric line per non-empty line (UTF-8, UTF-8/UTF-16 BOM, or
//!   legacy GB18030 as a fallback);
//! * LRC: leading `[mm:ss.xx]` timestamps are removed and used only to order the
//!   lines (multi-timestamp lines and out-of-order LRC files work); metadata tags
//!   (`[ti:]`, `[ar:]`, `[length:]`, `[offset:]`, ...) are skipped; enhanced
//!   `<mm:ss.xx>` word tags are stripped. Timestamps are always recomputed by
//!   forced alignment, never copied from the input.

use std::path::Path;

use crate::error::{Error, Result};

/// Read and parse a reference lyrics file.
pub fn parse_reference_lyrics_file(path: &Path) -> Result<Vec<String>> {
    let bytes = std::fs::read(path)?;
    let text = decode_lyrics_bytes(&bytes);
    let lines = parse_reference_lyrics(&text);
    if lines.is_empty() {
        return Err(Error::Config(format!(
            "no reference lyric lines found in {}",
            path.display()
        )));
    }
    Ok(lines)
}

/// Decode reference lyrics bytes: UTF-8 (with optional BOM), UTF-16 BOM, else
/// GB18030 (common for legacy Chinese LRC files).
pub fn decode_lyrics_bytes(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        if let Ok(text) = std::str::from_utf8(rest) {
            return text.to_string();
        }
    }
    if let Some((encoding, bom_len)) = encoding_rs::Encoding::for_bom(bytes) {
        let (text, _, _) = encoding.decode(&bytes[bom_len..]);
        return text.into_owned();
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }
    // Legacy Chinese LRC files are often GBK/GB18030; Shift_JIS etc. should be
    // converted to UTF-8 by the user (or flagged via garbled output).
    let (text, _, _) = encoding_rs::GB18030.decode(bytes);
    text.into_owned()
}

/// Parse reference lyrics text into ordered, non-empty lyric lines.
pub fn parse_reference_lyrics(text: &str) -> Vec<String> {
    let mut timed: Vec<(f64, usize, String)> = Vec::new();
    let mut untimed: Vec<String> = Vec::new();
    let mut had_timed = false;

    for raw in text.lines() {
        let mut line = raw.trim().trim_start_matches('\u{feff}').trim().to_string();
        if line.is_empty() {
            continue;
        }
        let mut timestamps: Vec<f64> = Vec::new();
        loop {
            let trimmed = line.trim_start();
            if !trimmed.starts_with('[') {
                break;
            }
            let Some(end) = trimmed.find(']') else { break };
            let inner = &trimmed[1..end];
            if let Some(seconds) = parse_lrc_timestamp(inner) {
                timestamps.push(seconds);
                line = trimmed[end + 1..].trim_start().to_string();
                continue;
            }
            if is_lrc_metadata_tag(inner) {
                line.clear();
            }
            break;
        }
        let cleaned = strip_enhanced_tags(&line).trim().to_string();
        if cleaned.is_empty() {
            continue;
        }
        if timestamps.is_empty() {
            untimed.push(cleaned);
        } else {
            had_timed = true;
            for (i, ts) in timestamps.into_iter().enumerate() {
                let order = timed.len() * 16 + i;
                timed.push((ts, order, cleaned.clone()));
            }
        }
    }

    if had_timed {
        timed.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let mut out: Vec<String> = timed.into_iter().map(|(_, _, text)| text).collect();
        out.extend(untimed);
        out
    } else {
        untimed
    }
}

/// Parse `[mm:ss]`, `[mm:ss.xx]`, `[mm:ss.xxx]`, `[mm:ss:xx]` timestamp bodies.
fn parse_lrc_timestamp(inner: &str) -> Option<f64> {
    let inner = inner.trim();
    let (main, frac) = if let Some(dot) = inner.find('.') {
        (&inner[..dot], Some(&inner[dot + 1..]))
    } else {
        // `mm:ss:xx` colon-separated centiseconds (less common).
        let mut parts = inner.split(':');
        let mm = parts.next()?;
        let ss = parts.next()?;
        let cc = parts.next();
        if let Some(cc) = cc {
            if parts.next().is_some() {
                return None;
            }
            if !mm.chars().all(|c| c.is_ascii_digit())
                || !ss.chars().all(|c| c.is_ascii_digit())
                || !cc.chars().all(|c| c.is_ascii_digit())
                || mm.is_empty()
                || ss.is_empty()
                || cc.is_empty()
            {
                return None;
            }
            let minutes: f64 = mm.parse().ok()?;
            let seconds: f64 = ss.parse().ok()?;
            let fraction: f64 = cc.parse::<f64>().ok()? / 10f64.powi(cc.len() as i32);
            return Some(minutes * 60.0 + seconds + fraction);
        }
        (inner, None)
    };
    let mut parts = main.split(':');
    let mm = parts.next()?;
    let ss = parts.next()?;
    if parts.next().is_some()
        || mm.is_empty()
        || ss.is_empty()
        || !mm.chars().all(|c| c.is_ascii_digit())
        || !ss.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let mut value: f64 = mm.parse::<f64>().ok()? * 60.0 + ss.parse::<f64>().ok()?;
    if let Some(frac) = frac {
        if frac.is_empty() || !frac.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        value += frac.parse::<f64>().ok()? / 10f64.powi(frac.len() as i32);
    }
    Some(value)
}

fn is_lrc_metadata_tag(inner: &str) -> bool {
    let Some((key, _value)) = inner.split_once(':') else {
        return false;
    };
    let key = key.trim().to_ascii_lowercase();
    matches!(
        key.as_str(),
        "ti" | "ar"
            | "al"
            | "au"
            | "by"
            | "re"
            | "ve"
            | "length"
            | "offset"
            | "id"
            | "la"
            | "kana"
            | "kana2"
            | "words"
            | "lang"
            | "tool"
            | "encoding"
            | "lyricist"
            | "composer"
            | "arranger"
            | "qq"
            | "music"
            | "total"
    )
}

fn strip_enhanced_tags(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        if let Some(close) = after.find('>') {
            if parse_lrc_timestamp(&after[..close]).is_some() {
                rest = &after[close + 1..];
                continue;
            }
        }
        out.push('<');
        rest = after;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_text_lines() {
        let text = "\u{feff}\n  Hello world  \r\n\r\nSecond line\n   \nThird\n";
        assert_eq!(
            parse_reference_lyrics(text),
            vec!["Hello world", "Second line", "Third"]
        );
    }

    #[test]
    fn parses_lrc_metadata_and_sorts_timestamps() {
        let text = "[ti:Song]\n[ar:Artist]\n[length:03:20]\n[offset:0]\n\
                    [00:10.00]Second line\n\
                    [00:05.50][00:30.25]Chorus line\n\
                    [00:20.000]Third line\n";
        assert_eq!(
            parse_reference_lyrics(text),
            vec!["Chorus line", "Second line", "Third line", "Chorus line"]
        );
    }

    #[test]
    fn strips_enhanced_word_tags_and_multiple_leading_timestamps() {
        let text = "[00:01.00][00:02.50]<00:01.00>Hello <00:01.20>world\n[00:03.00]plain\n";
        assert_eq!(
            parse_reference_lyrics(text),
            vec!["Hello world", "Hello world", "plain"]
        );
    }

    #[test]
    fn decodes_gb18030_when_not_utf8() {
        // "你好" in GBK/GB18030.
        let bytes = [0xC4, 0xE3, 0xBA, 0xC3];
        assert_eq!(decode_lyrics_bytes(&bytes), "你好");
        let utf8_with_bom = [0xEF, 0xBB, 0xBF, b'h', b'i'];
        assert_eq!(decode_lyrics_bytes(&utf8_with_bom), "hi");
    }

    #[test]
    fn timestamp_forms() {
        assert_eq!(parse_lrc_timestamp("01:02"), Some(62.0));
        assert_eq!(parse_lrc_timestamp("01:02.50"), Some(62.5));
        assert_eq!(parse_lrc_timestamp("01:02.500"), Some(62.5));
        assert_eq!(parse_lrc_timestamp("01:02:50"), Some(62.5));
        assert_eq!(parse_lrc_timestamp("ti:Song"), None);
        assert_eq!(parse_lrc_timestamp("01:xx.50"), None);
    }
}
