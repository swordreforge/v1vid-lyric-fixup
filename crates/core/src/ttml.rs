// SPDX-License-Identifier: MIT OR Apache-2.0
//! W3C TTML2 lyric output (minimal subset, no Apple Music/iTunes extensions).
//!
//! The renderer emits a complete standalone TTML2 XML document: the root
//! `tt` element uses the W3C TTML2 namespace, metadata uses the TTML metadata
//! namespace, timing uses `ttp:timeBase="media"` with clock-time values
//! (`hh:mm:ss.mmm`), and the document declares the standard W3C TTML2
//! Presentation content profile. Lines are `<p>` elements; optional
//! word/phrase timing is expressed with inline `<span begin="..." end="...">`
//! elements. No external resources, styling, or Apple `itunes:*` attributes
//! are emitted.

use std::path::Path;

use crate::error::Result;
use crate::lang::is_cjk;
use crate::line_builder::{DEFAULT_PHRASE_GAP_S, group_words_by_phrase, render_text};
use crate::lrc::{WriteReport, write_rendered_atomic};
use crate::model::{LyricLine, LyricsDocument};

const TTML2_NAMESPACE: &str = "http://www.w3.org/ns/ttml";
const TTML2_METADATA_NAMESPACE: &str = "http://www.w3.org/ns/ttml#metadata";
const TTML2_PARAMETER_NAMESPACE: &str = "http://www.w3.org/ns/ttml#parameter";
const TTML2_PRESENTATION_PROFILE: &str = "http://www.w3.org/ns/ttml/profile/ttml2-presentation";

/// Inline timing style for TTML paragraphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TtmlStyle {
    /// One `<p begin end>` per line with plain text (default).
    #[default]
    Line,
    /// `<p>` with one timed `<span begin end>` per word/character.
    Word,
    /// `<p>` with one timed `<span begin end>` per phrase group.
    Phrase,
}

/// Options for rendering a [`LyricsDocument`] as W3C TTML2.
#[derive(Debug, Clone, PartialEq)]
pub struct TtmlRenderOptions {
    pub style: TtmlStyle,
    /// Pause gap (seconds) that starts a new phrase group for
    /// [`TtmlStyle::Phrase`].
    pub phrase_gap_s: f64,
    /// Max characters per phrase group (`None`: en 24 / zh,ja 12).
    pub phrase_max_chars: Option<usize>,
}

impl Default for TtmlRenderOptions {
    fn default() -> Self {
        Self {
            style: TtmlStyle::Line,
            phrase_gap_s: DEFAULT_PHRASE_GAP_S,
            phrase_max_chars: None,
        }
    }
}

impl TtmlRenderOptions {
    pub fn style(mut self, style: TtmlStyle) -> Self {
        self.style = style;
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
}

/// Format seconds as a TTML clock-time expression: `hh:mm:ss.mmm`.
///
/// Negative / non-finite values clamp to zero. Milliseconds are rounded
/// half-up; hours are not wrapped at 24.
pub fn format_ttml_time(seconds: f64) -> String {
    let seconds = if seconds.is_finite() {
        seconds.max(0.0)
    } else {
        0.0
    };
    let millis = (seconds * 1000.0 + 0.5).floor() as u64;
    let hours = millis / 3_600_000;
    let minutes = (millis % 3_600_000) / 60_000;
    let secs = (millis % 60_000) / 1000;
    let ms = millis % 1000;
    format!("{hours:02}:{minutes:02}:{secs:02}.{ms:03}")
}

fn is_valid_xml_char(c: char) -> bool {
    matches!(
        c as u32,
        0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    )
}

fn clean_ttml_text(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            let c = if c == '\r' || c == '\n' || c == '\t' {
                ' '
            } else {
                c
            };
            if is_valid_xml_char(c) { c } else { ' ' }
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn xml_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

fn span(begin_s: f64, end_s: f64, text: &str) -> String {
    let text = clean_ttml_text(text);
    format!(
        "<span begin=\"{}\" end=\"{}\">{}</span>",
        format_ttml_time(begin_s),
        format_ttml_time(end_s),
        xml_escape(&text)
    )
}

fn word_spans(line: &LyricLine, cjk: bool) -> String {
    let mut content = String::new();
    let mut emitted = false;
    for word in &line.words {
        let text = clean_ttml_text(&word.text);
        if text.is_empty() {
            continue;
        }
        let need_space = if cjk {
            emitted && word.space_before && !content.ends_with(' ')
        } else {
            emitted
        };
        if need_space {
            content.push(' ');
        }
        content.push_str(&span(word.start_s, word.end_s.max(word.start_s), &text));
        emitted = true;
    }
    if !emitted {
        xml_escape(&clean_ttml_text(&line.text))
    } else {
        content
    }
}

fn phrase_spans(
    line: &LyricLine,
    language: Option<&str>,
    cjk: bool,
    options: &TtmlRenderOptions,
) -> String {
    let mut content = String::new();
    let mut emitted = false;
    for group in group_words_by_phrase(
        &line.words,
        language,
        options.phrase_gap_s,
        options.phrase_max_chars,
    ) {
        let Some(first) = group.first() else {
            continue;
        };
        let Some(last) = group.last() else {
            continue;
        };
        let text = clean_ttml_text(&render_text(&group, cjk));
        if text.is_empty() {
            continue;
        }
        let need_space = if cjk {
            emitted && first.space_before && !content.ends_with(' ')
        } else {
            emitted
        };
        if need_space {
            content.push(' ');
        }
        content.push_str(&span(first.start_s, last.end_s.max(first.start_s), &text));
        emitted = true;
    }
    if !emitted {
        xml_escape(&clean_ttml_text(&line.text))
    } else {
        content
    }
}

/// Render a [`LyricsDocument`] as a complete W3C TTML2 document using line-level
/// paragraphs.
pub fn render_ttml(doc: &LyricsDocument) -> String {
    render_ttml_with_options(doc, &TtmlRenderOptions::default())
}

/// Render a [`LyricsDocument`] as a complete W3C TTML2 document with the
/// requested inline timing style.
pub fn render_ttml_with_options(doc: &LyricsDocument, options: &TtmlRenderOptions) -> String {
    let language = doc.metadata.language.as_deref();
    let lang = clean_ttml_text(language.unwrap_or("und"));
    let lang = if lang.is_empty() {
        "und"
    } else {
        lang.as_str()
    };
    let cjk = is_cjk(language);

    let title = doc
        .metadata
        .title
        .as_deref()
        .map(clean_ttml_text)
        .filter(|s| !s.is_empty());
    let mut desc_parts: Vec<String> = Vec::new();
    for value in [&doc.metadata.artist, &doc.metadata.album]
        .into_iter()
        .flatten()
    {
        let cleaned = clean_ttml_text(value);
        if !cleaned.is_empty() {
            desc_parts.push(cleaned);
        }
    }
    let desc = if desc_parts.is_empty() {
        None
    } else {
        Some(desc_parts.join(" — "))
    };

    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(&format!(
        "<tt xmlns=\"{TTML2_NAMESPACE}\" xmlns:ttm=\"{TTML2_METADATA_NAMESPACE}\" xmlns:ttp=\"{TTML2_PARAMETER_NAMESPACE}\" ttp:timeBase=\"media\" ttp:contentProfiles=\"{TTML2_PRESENTATION_PROFILE}\" xml:lang=\"{}\">\n",
        xml_escape(lang)
    ));
    if title.is_some() || desc.is_some() {
        out.push_str("  <head>\n    <metadata>\n");
        if let Some(title) = title {
            out.push_str(&format!(
                "      <ttm:title>{}</ttm:title>\n",
                xml_escape(&title)
            ));
        }
        if let Some(desc) = desc {
            out.push_str(&format!(
                "      <ttm:desc>{}</ttm:desc>\n",
                xml_escape(&desc)
            ));
        }
        out.push_str("    </metadata>\n  </head>\n");
    }
    out.push_str("  <body>\n    <div>\n");
    for line in &doc.lines {
        let text = clean_ttml_text(&line.text);
        if text.is_empty() {
            continue;
        }
        let begin = format_ttml_time(line.start_s);
        let end = format_ttml_time(line.end_s);
        let content = match options.style {
            TtmlStyle::Line => xml_escape(&text),
            TtmlStyle::Word => word_spans(line, cjk),
            TtmlStyle::Phrase => phrase_spans(line, language, cjk, options),
        };
        out.push_str(&format!(
            "      <p begin=\"{begin}\" end=\"{end}\" xml:space=\"preserve\">{content}</p>\n"
        ));
    }
    out.push_str("    </div>\n  </body>\n</tt>\n");
    out
}

/// Atomically write a complete TTML2 file using line-level paragraphs.
pub fn write_ttml_atomic(doc: &LyricsDocument, path: impl AsRef<Path>) -> Result<WriteReport> {
    write_ttml_atomic_with_options(doc, path, &TtmlRenderOptions::default())
}

/// Atomically write a complete TTML2 file using the requested inline timing style.
pub fn write_ttml_atomic_with_options(
    doc: &LyricsDocument,
    path: impl AsRef<Path>,
    options: &TtmlRenderOptions,
) -> Result<WriteReport> {
    let text = render_ttml_with_options(doc, options);
    let lines = doc
        .lines
        .iter()
        .filter(|l| !clean_ttml_text(&l.text).is_empty())
        .count();
    write_rendered_atomic(path.as_ref(), &text, lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{LyricLine, LyricsMetadata, TimedWord};

    fn sample_doc() -> LyricsDocument {
        LyricsDocument::new(
            LyricsMetadata {
                title: Some("A <Song> & \"Test\"".into()),
                artist: Some("Singer".into()),
                album: Some("Album".into()),
                language: Some("en".into()),
                duration_s: Some(65.4),
                ..Default::default()
            },
            vec![LyricLine {
                start_s: 1.504,
                end_s: 3.2,
                text: "Hello <world> & friends".into(),
                words: vec![
                    TimedWord::new("Hello", 1.504, 2.2),
                    TimedWord::new("<world>", 2.2, 2.7),
                    TimedWord::new("&", 2.7, 2.8),
                    TimedWord::new("friends", 2.8, 3.2),
                ],
            }],
        )
    }

    #[test]
    fn ttml_timestamp_formatting() {
        assert_eq!(format_ttml_time(0.0), "00:00:00.000");
        assert_eq!(format_ttml_time(1.504), "00:00:01.504");
        assert_eq!(format_ttml_time(65.4), "00:01:05.400");
        assert_eq!(format_ttml_time(3600.0), "01:00:00.000");
        assert_eq!(format_ttml_time(-3.0), "00:00:00.000");
        assert_eq!(format_ttml_time(f64::NAN), "00:00:00.000");
    }

    #[test]
    fn renders_minimal_ttml2_line_document() {
        let doc = sample_doc();
        let xml = render_ttml(&doc);
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"));
        assert!(xml.contains("<tt xmlns=\"http://www.w3.org/ns/ttml\""));
        assert!(xml.contains("ttp:timeBase=\"media\""));
        assert!(xml.contains(
            "ttp:contentProfiles=\"http://www.w3.org/ns/ttml/profile/ttml2-presentation\""
        ));
        assert!(xml.contains("xml:lang=\"en\""));
        assert!(xml.contains("<ttm:title>A &lt;Song&gt; &amp; &quot;Test&quot;</ttm:title>"));
        assert!(xml.contains("<ttm:desc>Singer — Album</ttm:desc>"));
        assert!(xml.contains(
            "      <p begin=\"00:00:01.504\" end=\"00:00:03.200\" xml:space=\"preserve\">Hello &lt;world&gt; &amp; friends</p>\n"
        ));
        assert!(xml.ends_with("</tt>\n"));
        assert!(!xml.contains("itunes:"));
    }

    #[test]
    fn renders_word_and_phrase_spans() {
        let doc = sample_doc();
        let word = render_ttml_with_options(
            &doc,
            &TtmlRenderOptions {
                style: TtmlStyle::Word,
                ..Default::default()
            },
        );
        assert!(word.contains(
            "<p begin=\"00:00:01.504\" end=\"00:00:03.200\" xml:space=\"preserve\"><span begin=\"00:00:01.504\" end=\"00:00:02.200\">Hello</span> <span begin=\"00:00:02.200\" end=\"00:00:02.700\">&lt;world&gt;</span> <span begin=\"00:00:02.700\" end=\"00:00:02.800\">&amp;</span> <span begin=\"00:00:02.800\" end=\"00:00:03.200\">friends</span></p>"
        ));

        let cjk = LyricsDocument::new(
            LyricsMetadata {
                language: Some("zh".into()),
                ..Default::default()
            },
            vec![LyricLine {
                start_s: 1.0,
                end_s: 2.0,
                text: "你好 世界".into(),
                words: vec![
                    TimedWord::new("你", 1.0, 1.2),
                    TimedWord::new("好", 1.2, 1.4),
                    TimedWord::new("世", 1.8, 1.9).with_space_before(true),
                    TimedWord::new("界", 1.9, 2.0),
                ],
            }],
        );
        let cjk_word = render_ttml_with_options(
            &cjk,
            &TtmlRenderOptions {
                style: TtmlStyle::Word,
                ..Default::default()
            },
        );
        assert!(cjk_word.contains(
            ">你</span><span begin=\"00:00:01.200\" end=\"00:00:01.400\">好</span> <span begin=\"00:00:01.800\" end=\"00:00:01.900\">世</span><span begin=\"00:00:01.900\" end=\"00:00:02.000\">界</span>"
        ));
        let phrase = render_ttml_with_options(
            &cjk,
            &TtmlRenderOptions {
                style: TtmlStyle::Phrase,
                phrase_gap_s: 0.30,
                phrase_max_chars: None,
            },
        );
        assert!(phrase.contains("<span begin=\"00:00:01.000\" end=\"00:00:01.400\">你好</span>"));
        assert!(phrase.contains("<span begin=\"00:00:01.800\" end=\"00:00:02.000\">世界</span>"));
    }

    #[test]
    fn escapes_metadata_and_strips_invalid_xml_chars() {
        let doc = LyricsDocument::new(
            LyricsMetadata {
                title: Some("A\u{0001}B\nC".into()),
                language: None,
                ..Default::default()
            },
            vec![LyricLine {
                start_s: 0.0,
                end_s: 1.0,
                text: "x\u{0002}y".into(),
                words: vec![],
            }],
        );
        let xml = render_ttml(&doc);
        assert!(xml.contains("xml:lang=\"und\""));
        assert!(xml.contains("<ttm:title>A B C</ttm:title>"));
        assert!(xml.contains(">x y</p>"));
        assert!(!xml.contains('\u{0001}'));
        assert!(!xml.contains('\u{0002}'));
    }

    #[test]
    fn empty_document_is_valid_ttml() {
        let doc = LyricsDocument::new(LyricsMetadata::default(), vec![]);
        let xml = render_ttml(&doc);
        assert!(xml.contains("<body>\n    <div>\n    </div>\n  </body>"));
        assert!(xml.contains("xml:lang=\"und\""));
    }

    #[test]
    fn atomic_write_ttml() {
        let doc = sample_doc();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("song.ttml");
        let report = write_ttml_atomic(&doc, &path).unwrap();
        assert_eq!(report.lines, 1);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(report.bytes, text.len());
        let entries: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().collect();
        assert_eq!(entries.len(), 1);
    }
}
