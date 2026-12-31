// SPDX-License-Identifier: MIT OR Apache-2.0
//! Language-code normalization shared by ASR and line building.

/// Normalize common language names / BCP-47 tags to Whisper-style codes.
///
/// `auto` / empty / `None` means auto-detect. Examples:
/// `zh-CN`, `cmn`, `chinese` -> `zh`; `Japanese` / `jpn` -> `ja`;
/// `English` / `en-US` -> `en`.
pub fn normalize_language_code(language: Option<&str>) -> Option<String> {
    let raw = language?.trim().to_ascii_lowercase();
    if raw.is_empty() || raw == "auto" || raw == "detect" {
        return None;
    }
    let key = raw.replace('_', "-");
    let mapped = match key.as_str() {
        "zh" | "zh-cn" | "zh-tw" | "zh-hans" | "zh-hant" | "cmn" | "chinese" | "mandarin" => "zh",
        "ja" | "ja-jp" | "jpn" | "japanese" => "ja",
        "en" | "en-us" | "en-gb" | "eng" | "english" => "en",
        "ko" | "ko-kr" | "kor" | "korean" => "ko",
        "fr" | "fr-fr" | "fra" | "french" => "fr",
        "de" | "de-de" | "deu" | "german" => "de",
        "es" | "es-es" | "spa" | "spanish" => "es",
        "ru" | "ru-ru" | "rus" | "russian" => "ru",
        _ => {
            return Some(key.split('-').next().unwrap_or(&key).to_string());
        }
    };
    Some(mapped.to_string())
}

/// Guess the language of reference lyrics when the caller did not specify one.
///
/// Kana => Japanese; CJK ideographs without kana => Chinese; otherwise Latin
/// letters => English. Kanji-only Japanese text should pass `--language ja`
/// explicitly; this helper is only a convenience for `--lyrics` with auto language.
pub fn detect_language_from_text(text: &str) -> Option<String> {
    let has_kana = text
        .chars()
        .any(|c| ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{31f0}'..='\u{31ff}').contains(&c));
    if has_kana {
        return Some("ja".to_string());
    }
    if text
        .chars()
        .any(|c| ('\u{3400}'..='\u{4dbf}').contains(&c) || ('\u{4e00}'..='\u{9fff}').contains(&c))
    {
        return Some("zh".to_string());
    }
    if text.chars().any(|c| c.is_ascii_alphabetic()) {
        return Some("en".to_string());
    }
    None
}

/// Languages written without spaces between words (character-level timing).
pub fn is_cjk(language: Option<&str>) -> bool {
    matches!(
        normalize_language_code(language).as_deref(),
        Some("zh") | Some("ja")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_aliases() {
        assert_eq!(
            normalize_language_code(Some("zh-CN")).as_deref(),
            Some("zh")
        );
        assert_eq!(normalize_language_code(Some("cmn")).as_deref(), Some("zh"));
        assert_eq!(
            normalize_language_code(Some("Japanese")).as_deref(),
            Some("ja")
        );
        assert_eq!(
            normalize_language_code(Some("en_US")).as_deref(),
            Some("en")
        );
        assert_eq!(normalize_language_code(Some("auto")), None);
        assert_eq!(normalize_language_code(Some("")), None);
        assert_eq!(
            normalize_language_code(Some("pt-BR")).as_deref(),
            Some("pt")
        );
        assert!(is_cjk(Some("zh")));
        assert!(is_cjk(Some("ja")));
        assert!(!is_cjk(Some("en")));
    }

    #[test]
    fn detects_reference_lyrics_language_from_script() {
        assert_eq!(
            detect_language_from_text("Hello きらめく世界").as_deref(),
            Some("ja")
        );
        assert_eq!(
            detect_language_from_text("春风吹过山岗").as_deref(),
            Some("zh")
        );
        assert_eq!(
            detect_language_from_text("I love the morning sun").as_deref(),
            Some("en")
        );
        // Kanji-only Japanese cannot be distinguished from Chinese without a hint.
        assert_eq!(detect_language_from_text("夜色").as_deref(), Some("zh"));
        assert_eq!(detect_language_from_text("123 !!!"), None);
    }
}
