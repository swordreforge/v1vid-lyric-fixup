// SPDX-License-Identifier: MIT OR Apache-2.0
//! Chinese script conversion (OpenCC-compatible Traditional↔Simplified).
//!
//! The conversion tables are the Apache-2.0 OpenCC `TSPhrases` /
//! `TSCharacters` (Traditional→Simplified) and `STPhrases` / `STCharacters`
//! (Simplified→Traditional) dictionaries vendored under `dictionaries/opencc/`.
//! Conversion is length-preserving for every dictionary entry (one input char
//! maps to one output char), which lets callers keep per-character/per-word
//! alignment timings intact while updating the display text.

use std::collections::HashMap;
use std::sync::OnceLock;

const TS_PHRASES: &str = include_str!("../dictionaries/opencc/TSPhrases.txt");
const TS_CHARACTERS: &str = include_str!("../dictionaries/opencc/TSCharacters.txt");
const ST_PHRASES: &str = include_str!("../dictionaries/opencc/STPhrases.txt");
const ST_CHARACTERS: &str = include_str!("../dictionaries/opencc/STCharacters.txt");

/// Chinese script conversion selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChineseConversion {
    /// `t2s` for Chinese ASR output, preserving reference-mode lyrics as written.
    #[default]
    Auto,
    /// Never convert.
    Off,
    /// Traditional → Simplified (OpenCC `t2s`).
    T2s,
    /// Simplified → Traditional (OpenCC `s2t`).
    S2t,
}

impl ChineseConversion {
    /// Parse CLI/library values: `auto`, `off`/`none`, `t2s`/`simp`/`simplified`,
    /// `s2t`/`trad`/`traditional`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "off" | "none" | "no" => Some(Self::Off),
            "t2s" | "simp" | "simplified" | "zh-hans" => Some(Self::T2s),
            "s2t" | "trad" | "traditional" | "zh-hant" => Some(Self::S2t),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::T2s => "t2s",
            Self::S2t => "s2t",
        }
    }

    /// Resolve `Auto`: simplify Chinese ASR output, leave reference lyrics as written.
    pub fn resolve(self, language: Option<&str>, reference_mode: bool) -> Self {
        match self {
            Self::Auto => {
                let is_zh = crate::lang::normalize_language_code(language).as_deref() == Some("zh");
                if is_zh && !reference_mode {
                    Self::T2s
                } else {
                    Self::Off
                }
            }
            other => other,
        }
    }
}

struct ConversionTable {
    /// Phrase candidates keyed by first character, longest first.
    phrases_by_first: HashMap<char, Vec<(&'static str, &'static str)>>,
    chars: HashMap<char, &'static str>,
}

impl ConversionTable {
    fn from_tsv(phrases: &'static str, characters: &'static str) -> Self {
        let mut phrase_map: HashMap<&'static str, &'static str> = HashMap::new();
        for line in phrases.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if let Some((key, value)) = line.split_once('\t') {
                let value = value.split_whitespace().next().unwrap_or(value);
                if !key.is_empty() && !value.is_empty() {
                    phrase_map.insert(key, value);
                }
            }
        }
        let mut phrases_by_first: HashMap<char, Vec<(&'static str, &'static str)>> = HashMap::new();
        for (key, value) in phrase_map {
            if let Some(first) = key.chars().next() {
                phrases_by_first
                    .entry(first)
                    .or_default()
                    .push((key, value));
            }
        }
        for entries in phrases_by_first.values_mut() {
            entries.sort_by_key(|(key, _)| std::cmp::Reverse(key.chars().count()));
        }
        let mut chars = HashMap::new();
        for line in characters.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if let Some((key, value)) = line.split_once('\t') {
                let value = value.split_whitespace().next().unwrap_or(value);
                if let (Some(ch), false) = (key.chars().next(), key.chars().nth(1).is_some()) {
                    chars.insert(ch, value);
                }
            }
        }
        Self {
            phrases_by_first,
            chars,
        }
    }

    fn convert(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let mut out = String::with_capacity(text.len());
        let mut index = 0usize;
        while index < text.len() {
            let rest = &text[index..];
            let first = rest.chars().next().expect("non-empty slice");
            let mut matched = false;
            if let Some(candidates) = self.phrases_by_first.get(&first) {
                for &(key, value) in candidates {
                    if rest.starts_with(key) {
                        out.push_str(value);
                        index += key.len();
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                if let Some(&value) = self.chars.get(&first) {
                    out.push_str(value);
                } else {
                    out.push(first);
                }
                index += first.len_utf8();
            }
        }
        out
    }
}

fn t2s_table() -> &'static ConversionTable {
    static TABLE: OnceLock<ConversionTable> = OnceLock::new();
    TABLE.get_or_init(|| ConversionTable::from_tsv(TS_PHRASES, TS_CHARACTERS))
}

fn s2t_table() -> &'static ConversionTable {
    static TABLE: OnceLock<ConversionTable> = OnceLock::new();
    TABLE.get_or_init(|| ConversionTable::from_tsv(ST_PHRASES, ST_CHARACTERS))
}

/// Traditional → Simplified Chinese (OpenCC `t2s` compatible).
pub fn to_simplified(text: &str) -> String {
    t2s_table().convert(text)
}

/// Simplified → Traditional Chinese (OpenCC `s2t` compatible, first variant).
pub fn to_traditional(text: &str) -> String {
    s2t_table().convert(text)
}

/// Apply an explicit conversion; `Auto`/`Off` leave the text unchanged.
pub fn convert_chinese(text: &str, conversion: ChineseConversion) -> String {
    match conversion {
        ChineseConversion::T2s => to_simplified(text),
        ChineseConversion::S2t => to_traditional(text),
        ChineseConversion::Auto | ChineseConversion::Off => text.to_string(),
    }
}

/// Convert one line's display text and per-word texts while preserving word
/// boundaries and timing. Both dictionaries are length-preserving, so each
/// word picks the converted characters at its original position in the line.
pub(crate) fn convert_line_words(
    line_text: &str,
    words: &mut [crate::model::TimedWord],
    cjk: bool,
    conversion: ChineseConversion,
) -> String {
    let converted = convert_chinese(line_text, conversion);
    if converted == line_text {
        return converted;
    }
    let src: Vec<char> = line_text.chars().collect();
    let dst: Vec<char> = converted.chars().collect();
    if src.len() != dst.len() {
        // Defensive fallback for unexpected tables: convert words individually.
        for word in words.iter_mut() {
            word.text = convert_chinese(&word.text, conversion);
        }
        return converted;
    }
    let mut cursor = 0usize;
    let mut ok = true;
    for word in words.iter_mut() {
        let word_len = word.text.chars().count();
        let starts_with_space = if cjk {
            word.space_before && cursor < src.len() && src[cursor].is_whitespace()
        } else {
            true
        };
        if starts_with_space {
            while cursor < src.len() && src[cursor].is_whitespace() {
                cursor += 1;
            }
        }
        if cursor + word_len > dst.len() {
            ok = false;
            break;
        }
        // Sanity check that the source slice matches the original word text
        // (ignoring surrounding whitespace); otherwise fall back below.
        let source_slice: String = src[cursor..cursor + word_len].iter().collect();
        let expected: String = word.text.chars().take(word_len).collect();
        if source_slice != expected {
            ok = false;
            break;
        }
        let new_text: String = dst[cursor..cursor + word_len].iter().collect();
        word.text = new_text;
        cursor += word_len;
    }
    if !ok {
        for word in words.iter_mut() {
            word.text = convert_chinese(&word.text, conversion);
        }
        return converted;
    }
    converted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_conversion_modes() {
        assert_eq!(
            ChineseConversion::parse("t2s"),
            Some(ChineseConversion::T2s)
        );
        assert_eq!(
            ChineseConversion::parse("SIMPLIFIED"),
            Some(ChineseConversion::T2s)
        );
        assert_eq!(
            ChineseConversion::parse("s2t"),
            Some(ChineseConversion::S2t)
        );
        assert_eq!(
            ChineseConversion::parse("off"),
            Some(ChineseConversion::Off)
        );
        assert_eq!(
            ChineseConversion::parse("auto"),
            Some(ChineseConversion::Auto)
        );
        assert_eq!(ChineseConversion::parse("bogus"), None);
        assert_eq!(
            ChineseConversion::Auto.resolve(Some("zh"), false),
            ChineseConversion::T2s
        );
        assert_eq!(
            ChineseConversion::Auto.resolve(Some("zh"), true),
            ChineseConversion::Off
        );
        assert_eq!(
            ChineseConversion::Auto.resolve(Some("en"), false),
            ChineseConversion::Off
        );
    }

    #[test]
    fn t2s_matches_opencc_examples() {
        for (input, expected) in [
            ("說好不哭", "说好不哭"),
            ("愛體國為", "爱体国为"),
            ("乾淨", "干净"),
            ("瞭解", "了解"),
            ("情有獨鍾", "情有独钟"),
            ("頭髮", "头发"),
            ("麵條", "面条"),
            ("後臺", "后台"),
            ("裏裡", "里里"),
            ("乾", "干"),
            ("龍鍾", "龙钟"),
            ("我們在月光下", "我们在月光下"),
            ("hello 世界", "hello 世界"),
        ] {
            assert_eq!(to_simplified(input), expected, "input={input}");
        }
    }

    #[test]
    fn s2t_matches_opencc_examples() {
        for (input, expected) in [
            ("说好不哭", "說好不哭"),
            ("爱体国为", "愛體國爲"),
            ("干净", "乾淨"),
            ("了解", "瞭解"),
            ("头发", "頭髮"),
            ("面条", "麪條"),
            ("后台", "後臺"),
            ("我们在月光下", "我們在月光下"),
            ("hello 世界", "hello 世界"),
        ] {
            assert_eq!(to_traditional(input), expected, "input={input}");
        }
    }

    #[test]
    fn converts_line_text_and_word_slices() {
        use crate::model::TimedWord;
        let mut words = vec![
            TimedWord::new("說", 0.0, 0.2),
            TimedWord::new("好", 0.2, 0.4),
            TimedWord::new("不", 0.4, 0.6),
            TimedWord::new("哭", 0.6, 0.8),
        ];
        let text = convert_line_words("說好不哭", &mut words, true, ChineseConversion::T2s);
        assert_eq!(text, "说好不哭");
        let joined: String = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(joined, "说好不哭");

        // Phrase conversion across word granularity and CJK spaces.
        let mut words = vec![
            TimedWord::new("情", 0.0, 0.1),
            TimedWord::new("有", 0.1, 0.2),
            TimedWord::new("獨", 0.2, 0.3),
            TimedWord::new("鍾", 0.3, 0.4).with_space_before(true),
        ];
        let text = convert_line_words("情有獨 鍾", &mut words, true, ChineseConversion::T2s);
        assert_eq!(text, "情有独 钟");
        assert_eq!(words[2].text, "独");
        assert_eq!(words[3].text, "钟");
    }
}
