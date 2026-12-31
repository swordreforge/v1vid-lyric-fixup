// SPDX-License-Identifier: MIT OR Apache-2.0
//! LRC rendering and crash-safe whole-file writes.
//!
//! Standard LRC lines (`[mm:ss.xx]text`) are the default; enhanced LRC
//! (`--enhanced`, per-word `<mm:ss.xx>` tags) and phrase-grouped enhanced LRC
//! (`--enhanced-group`) are opt-in render styles. No fragment/partial output:
//! the writer is atomic — the target file either keeps its previous content or
//! receives the complete rendered document.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::lang::is_cjk;
use crate::line_builder::{group_words_by_phrase, render_text};
use crate::model::LyricsDocument;

/// LRC output style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LrcStyle {
    /// `[mm:ss.xx]text` (default).
    #[default]
    Standard,
    /// `[mm:ss.xx]<mm:ss.xx>word <mm:ss.xx>word ...` per-word tags.
    Enhanced,
    /// Per-phrase group tags: `<mm:ss.xx>phrase text ...`.
    EnhancedGroup,
}

/// Options for rendering/writing an LRC document.
#[derive(Debug, Clone, PartialEq)]
pub struct LrcRenderOptions {
    pub style: LrcStyle,
    /// Pause gap (seconds) that starts a new phrase group for
    /// [`LrcStyle::EnhancedGroup`].
    pub phrase_gap_s: f64,
    /// Max characters per phrase group (`None`: en 24 / zh,ja 12).
    pub phrase_max_chars: Option<usize>,
}

impl Default for LrcRenderOptions {
    fn default() -> Self {
        Self {
            style: LrcStyle::Standard,
            phrase_gap_s: crate::line_builder::DEFAULT_PHRASE_GAP_S,
            phrase_max_chars: None,
        }
    }
}

impl LrcRenderOptions {
    pub fn style(mut self, style: LrcStyle) -> Self {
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

/// Result of a successful atomic LRC write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteReport {
    pub path: PathBuf,
    pub bytes: usize,
    pub lines: usize,
}

/// Format seconds as an LRC timestamp body: `mm:ss.xx` (centiseconds, half-up).
///
/// Minutes are not wrapped at 60; an hour-long track yields e.g. `62:03.50`.
pub fn format_lrc_timestamp(seconds: f64) -> String {
    let seconds = if seconds.is_finite() {
        seconds.max(0.0)
    } else {
        0.0
    };
    let centis = (seconds * 100.0 + 0.5).floor() as u64;
    let minutes = centis / 6000;
    let secs = (centis % 6000) / 100;
    let cs = centis % 100;
    format!("{minutes:02}:{secs:02}.{cs:02}")
}

fn clean_meta(value: &str) -> String {
    value.replace(['\r', '\n'], " ").trim().to_string()
}

/// Render a [`LyricsDocument`] as a complete standard LRC file.
///
/// Header order: `[ti:]`, `[ar:]`, `[al:]`, `[by:]`, `[length:mm:ss]`, then one
/// blank line before the timed lines. The output always ends with `\n` when it
/// is non-empty.
pub fn render_lrc(doc: &LyricsDocument) -> String {
    render_lrc_with_options(doc, &LrcRenderOptions::default())
}

/// Render a [`LyricsDocument`] using the requested LRC style (standard,
/// per-word enhanced, or phrase-group enhanced).
pub fn render_lrc_with_options(doc: &LyricsDocument, options: &LrcRenderOptions) -> String {
    let mut out = String::new();
    let m = &doc.metadata;
    let mut wrote_header = false;
    for (tag, value) in [
        ("ti", m.title.as_deref()),
        ("ar", m.artist.as_deref()),
        ("al", m.album.as_deref()),
        ("by", m.by.as_deref()),
    ] {
        if let Some(v) = value {
            let v = clean_meta(v);
            if !v.is_empty() {
                out.push_str(&format!("[{tag}:{v}]\n"));
                wrote_header = true;
            }
        }
    }
    if let Some(duration) = m.duration_s {
        if duration.is_finite() && duration > 0.0 {
            let total = (duration + 0.5).floor() as u64;
            out.push_str(&format!("[length:{:02}:{:02}]\n", total / 60, total % 60));
            wrote_header = true;
        }
    }
    if wrote_header {
        out.push('\n');
    }
    let language = doc.metadata.language.as_deref();
    let cjk = is_cjk(language);
    for line in &doc.lines {
        let text = clean_meta(&line.text);
        if text.is_empty() {
            continue;
        }
        out.push('[');
        out.push_str(&format_lrc_timestamp(line.start_s));
        out.push(']');
        match options.style {
            LrcStyle::Standard => out.push_str(&text),
            LrcStyle::Enhanced => {
                let mut parts: Vec<String> = Vec::new();
                for word in &line.words {
                    let word_text = clean_meta(&word.text);
                    if word_text.is_empty() {
                        continue;
                    }
                    parts.push(format!(
                        "<{}>{}",
                        format_lrc_timestamp(word.start_s),
                        word_text
                    ));
                }
                if parts.is_empty() {
                    out.push_str(&text);
                } else {
                    out.push_str(&parts.join(if cjk { "" } else { " " }));
                }
            }
            LrcStyle::EnhancedGroup => {
                let mut parts: Vec<String> = Vec::new();
                for group in group_words_by_phrase(
                    &line.words,
                    language,
                    options.phrase_gap_s,
                    options.phrase_max_chars,
                ) {
                    let Some(first) = group.first() else {
                        continue;
                    };
                    let group_text = clean_meta(&render_text(&group, cjk));
                    if group_text.is_empty() {
                        continue;
                    }
                    parts.push(format!(
                        "<{}>{}",
                        format_lrc_timestamp(first.start_s),
                        group_text
                    ));
                }
                if parts.is_empty() {
                    out.push_str(&text);
                } else {
                    out.push_str(&parts.join(if cjk { "" } else { " " }));
                }
            }
        }
        out.push('\n');
    }
    out
}

/// Atomically write a complete LRC file.
///
/// The document is rendered in full, written to a temporary file in the target
/// directory, flushed and `fsync`ed, and then renamed over `path`. Parent
/// directories are created if missing. On Unix the final file gets mode `0644`
/// (the temporary file from `tempfile` is created as `0600`).
pub fn write_lrc_atomic(doc: &LyricsDocument, path: impl AsRef<Path>) -> Result<WriteReport> {
    write_lrc_atomic_with_options(doc, path, &LrcRenderOptions::default())
}

/// Atomically write a complete LRC file using the requested render style.
pub fn write_lrc_atomic_with_options(
    doc: &LyricsDocument,
    path: impl AsRef<Path>,
    options: &LrcRenderOptions,
) -> Result<WriteReport> {
    let text = render_lrc_with_options(doc, options);
    let lines = doc
        .lines
        .iter()
        .filter(|l| !clean_meta(&l.text).is_empty())
        .count();
    write_rendered_atomic(path.as_ref(), &text, lines)
}

/// Crash-safe whole-file write shared by the LRC and TTML writers.
///
/// Creates parent directories, writes to a temporary file in the target
/// directory, flushes + `fsync`s it, renames it over `path`, and best-effort
/// syncs the directory. On Unix the final file gets mode `0644`.
pub(crate) fn write_rendered_atomic(path: &Path, text: &str, lines: usize) -> Result<WriteReport> {
    let bytes = text.len();
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(text.as_bytes())?;
    tmp.flush()?;
    tmp.as_file().sync_all()?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Best effort: readable output; failure here should not lose the data.
        let _ = tmp
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o644));
    }

    let persisted = tmp.persist(path).map_err(|err| Error::Io(err.error))?;
    // Persist succeeded; make the rename durable too (best effort on directory fsync).
    #[cfg(unix)]
    {
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    drop(persisted);

    Ok(WriteReport {
        path: path.to_path_buf(),
        bytes,
        lines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{LyricLine, LyricsMetadata, TimedWord};

    fn sample_doc() -> LyricsDocument {
        LyricsDocument::new(
            LyricsMetadata {
                title: Some("Test Song".into()),
                artist: Some("Singer".into()),
                duration_s: Some(65.4),
                ..Default::default()
            },
            vec![LyricLine {
                start_s: 1.504,
                end_s: 3.2,
                text: "Hello world".into(),
                words: vec![
                    TimedWord::new("Hello", 1.504, 2.2),
                    TimedWord::new("world", 2.2, 3.2),
                ],
            }],
        )
    }

    #[test]
    fn timestamp_rounding() {
        assert_eq!(format_lrc_timestamp(0.0), "00:00.00");
        assert_eq!(format_lrc_timestamp(1.504), "00:01.50");
        assert_eq!(format_lrc_timestamp(59.999), "01:00.00");
        assert_eq!(format_lrc_timestamp(61.235), "01:01.24");
        assert_eq!(format_lrc_timestamp(-2.0), "00:00.00");
        assert_eq!(format_lrc_timestamp(65.0), "01:05.00");
    }

    #[test]
    fn render_and_write_atomic() {
        let doc = sample_doc();
        let rendered = render_lrc(&doc);
        assert_eq!(
            rendered,
            "[ti:Test Song]\n[ar:Singer]\n[length:01:05]\n\n[00:01.50]Hello world\n"
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("out.lrc");
        let report = write_lrc_atomic(&doc, &path).unwrap();
        assert_eq!(report.lines, 1);
        assert_eq!(report.bytes, rendered.len());
        assert_eq!(fs::read_to_string(&path).unwrap(), rendered);

        // Overwrite with new content; temp files must not accumulate.
        let mut doc2 = doc.clone();
        doc2.lines[0].text = "Second take".into();
        write_lrc_atomic(&doc2, &path).unwrap();
        assert!(fs::read_to_string(&path).unwrap().contains("Second take"));
        let entries: Vec<_> = fs::read_dir(path.parent().unwrap()).unwrap().collect();
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn enhanced_and_group_rendering() {
        let doc = sample_doc();
        let enhanced = render_lrc_with_options(
            &doc,
            &LrcRenderOptions {
                style: LrcStyle::Enhanced,
                ..Default::default()
            },
        );
        assert_eq!(
            enhanced,
            "[ti:Test Song]\n[ar:Singer]\n[length:01:05]\n\n[00:01.50]<00:01.50>Hello <00:02.20>world\n"
        );

        let mut cjk = LyricsDocument::new(
            LyricsMetadata {
                language: Some("zh".into()),
                ..Default::default()
            },
            vec![LyricLine {
                start_s: 1.0,
                end_s: 2.0,
                text: "你好世界".into(),
                words: vec![
                    TimedWord::new("你", 1.0, 1.2),
                    TimedWord::new("好", 1.2, 1.4),
                    TimedWord::new("世", 1.8, 1.9),
                    TimedWord::new("界", 1.9, 2.0),
                ],
            }],
        );
        let enhanced_cjk = render_lrc_with_options(
            &cjk,
            &LrcRenderOptions {
                style: LrcStyle::Enhanced,
                ..Default::default()
            },
        );
        assert_eq!(
            enhanced_cjk,
            "[00:01.00]<00:01.00>你<00:01.20>好<00:01.80>世<00:01.90>界\n"
        );
        let grouped = render_lrc_with_options(
            &cjk,
            &LrcRenderOptions {
                style: LrcStyle::EnhancedGroup,
                phrase_gap_s: 0.30,
                phrase_max_chars: None,
            },
        );
        assert_eq!(grouped, "[00:01.00]<00:01.00>你好<00:01.80>世界\n");

        // Test enhanced-group is reflected in atomic write too.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("enhanced.lrc");
        let opts = LrcRenderOptions {
            style: LrcStyle::EnhancedGroup,
            phrase_gap_s: 0.30,
            phrase_max_chars: None,
        };
        let report = write_lrc_atomic_with_options(&cjk, &path, &opts).unwrap();
        assert_eq!(report.bytes, grouped.len());
        assert_eq!(fs::read_to_string(&path).unwrap(), grouped);

        // Make sure standard render is unchanged.
        cjk.metadata.language = None;
        assert_eq!(render_lrc(&cjk), "[00:01.00]你好世界\n");
    }

    #[cfg(unix)]
    #[test]
    fn output_mode_is_readable() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mode.lrc");
        write_lrc_atomic(&sample_doc(), &path).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644);
    }
}
