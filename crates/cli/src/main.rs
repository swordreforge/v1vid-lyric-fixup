// SPDX-License-Identifier: MIT OR Apache-2.0
//! `lyrics-lrc-rs` — CLI for the offline Rust lyric pipeline.
//!
//! V1 is intentionally small: one input file -> one complete `.lrc` file written
//! atomically. Library users should depend on `realtime-lyrics-core` directly.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use realtime_lyrics_core::{
    AlignDevice, AlignQuantization, ChineseConversion, DtwPreset, FallbackAligner,
    LineBuildOptions, LowConfidenceAction, LrcRenderOptions, LrcStyle, LyricAligner,
    LyricsPipeline, MetadataOverrides, NoopAligner, NoopSeparator, ReferenceQualityConfig,
    ScnetConfig, ScnetDevice, ScnetOpenVinoSeparator, TtmlRenderOptions, TtmlStyle,
    Wav2Vec2AlignConfig, Wav2Vec2Aligner, WhisperConfig, WhisperDevice, WhisperTranscriber,
    compiled_gpu_backend, default_align_model_dir, default_lrc_path, default_scnet_onnx_path,
    default_ttml_path, default_whisper_model_path, detect_language_from_text,
    normalize_language_code, parse_reference_lyrics_file, whisper_gpu_devices, whisper_system_info,
};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "lyrics-lrc-rs",
    version,
    about = "Offline Rust lyric pipeline: audio file(s) -> SCNet vocals -> whisper.cpp/wav2vec2 CTC -> complete LRC or TTML file(s)",
    long_about = "Pure-Rust orchestration with native inference engines (OpenVINO for SCNet + wav2vec2 alignment, whisper.cpp for ASR).\nAccepts one or more audio files or a directory; batch runs reuse the same loaded models sequentially in one process.\nWrites complete files atomically: standard LRC by default, or W3C TTML2 with --format ttml (optional enhanced / enhanced-group / split-lines styles).\nNo streaming/partial output. With --lyrics / --lyrics-dir, ASR is skipped and reference lyric lines are force-aligned directly with wav2vec2."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Transcribe audio file(s) or a directory into complete LRC file(s).
    Lrc(LrcArgs),
    /// Resident JSONL worker: load models once and handle requests on stdin/stdout.
    Serve(ServeArgs),
    /// Check model paths, OpenVINO runtime discovery and visible devices.
    Doctor(DoctorArgs),
}

#[derive(Args, Debug, Clone)]
struct SharedOpts {
    /// Language code: auto, en, zh, ja, ... (auto-detect when omitted/auto).
    #[arg(long, default_value = "auto")]
    language: String,

    /// Output format: lrc (default) or ttml (W3C TTML2 minimal document,
    /// TTML2 Presentation profile, no Apple Music/iTunes extensions).
    #[arg(long, default_value = "lrc")]
    format: String,

    /// LRC header metadata.
    #[arg(long)]
    title: Option<String>,

    #[arg(long)]
    artist: Option<String>,

    #[arg(long)]
    album: Option<String>,

    #[arg(long)]
    by: Option<String>,

    /// OpenVINO device for SCNet: auto, gpu, cpu (auto prefers GPU).
    #[arg(long, default_value = "auto")]
    device: String,

    /// SCNet fixed-window ONNX core (default: $RL_SCNET_ONNX or model cache).
    #[arg(long)]
    scnet_onnx: Option<PathBuf>,

    /// OpenVINO compiled-model cache directory for SCNet
    /// (default: $RL_OPENVINO_CACHE_DIR/scnet or ~/.cache/realtime-lyrics/openvino-cache/scnet).
    #[arg(long, value_name = "DIR")]
    scnet_cache_dir: Option<PathBuf>,
    /// OpenVINO compiled-model cache directory for wav2vec2 alignment
    /// (default: $RL_OPENVINO_CACHE_DIR/align or ~/.cache/realtime-lyrics/openvino-cache/align).
    #[arg(long, value_name = "DIR")]
    align_cache_dir: Option<PathBuf>,
    /// Disable OpenVINO compiled-model disk caching for SCNet and wav2vec2.
    #[arg(long, conflicts_with_all = ["scnet_cache_dir", "align_cache_dir"])]
    no_openvino_cache: bool,

    /// Skip vocal separation and transcribe the input directly (or use with isolated vocals).
    #[arg(long)]
    no_separate: bool,

    /// whisper.cpp GGML/GGUF model (default: $RL_WHISPER_MODEL or model cache).
    #[arg(long)]
    whisper_model: Option<PathBuf>,

    /// whisper.cpp threads (default: min(available parallelism, 8)).
    #[arg(long)]
    threads: Option<usize>,

    /// whisper.cpp compute device: auto (GPU when built with Vulkan/SYCL and a
    /// device is available, else CPU), cpu, or gpu (strict).
    #[arg(long, default_value = "auto")]
    whisper_device: String,

    /// whisper.cpp GPU index when --whisper-device auto/gpu resolves to GPU (default 0).
    #[arg(long, default_value_t = 0)]
    whisper_gpu_device: i32,

    /// Whisper beam size; 1 = greedy (default: 5).
    #[arg(long, default_value_t = 5)]
    beam_size: usize,

    /// DTW alignment-head preset: auto, large-v3-turbo, large-v3, small, ... (auto picks from model filename).
    #[arg(long, default_value = "auto")]
    dtw_preset: String,

    /// Disable DTW token timestamps (uses whisper.cpp t0/t1 contiguous timestamps; faster but less precise).
    #[arg(long)]
    no_dtw: bool,

    /// Optional initial prompt (offline only; may bias output).
    #[arg(long)]
    initial_prompt: Option<String>,

    /// Reference lyric file for a single input (plain text: one line per LRC
    /// line; or .lrc whose timestamps are ignored and recomputed). Skips ASR
    /// and force-aligns these lines with wav2vec2; output line breaks follow
    /// the file. Add --lyrics-hybrid to also run ASR and fill missing lines.
    /// Cannot be combined with --align off.
    #[arg(long, value_name = "PATH", conflicts_with = "lyrics_dir")]
    lyrics: Option<PathBuf>,

    /// Batch reference-lyrics directory: for each input use
    /// <audio-stem>.lrc (preferred) or <audio-stem>.txt if present.
    #[arg(long, value_name = "DIR")]
    lyrics_dir: Option<PathBuf>,

    /// With --lyrics / --lyrics-dir: reference + ASR hybrid mode. Also run ASR
    /// and insert lines that are sung but missing from the reference lyrics;
    /// the combined lines are re-aligned with wav2vec2.
    #[arg(long)]
    lyrics_hybrid: bool,

    /// Reference-lyrics mode: what to do with lines below the CTC confidence or
    /// vocal-energy thresholds (likely unsung): warn (keep), drop (remove and
    /// re-align remaining lines) or off.
    #[arg(long, default_value = "warn")]
    low_confidence_lines: String,

    /// Reference-lyrics mode: minimum average CTC confidence for a line, also
    /// used to validate ASR-filled lines (0 disables the criterion; default 0.35).
    #[arg(long, default_value_t = 0.35)]
    min_line_confidence: f32,

    /// Reference-lyrics mode: minimum vocal-activity ratio over a line's words
    /// (0 disables the energy criterion; default 0.15). Also gates/validates ASR fill runs.
    #[arg(long, default_value_t = 0.15)]
    min_line_energy: f32,

    /// Reference-lyrics hybrid mode: minimum duration in seconds of an ASR
    /// inserted run to be added as a missing line (0 allows any non-empty run; default 0.5).
    #[arg(long, default_value_t = 0.5)]
    min_fill_duration: f64,

    /// Reference-lyrics mode: adaptive confidence calibration factor relative to
    /// the track's median line confidence when >=3 lines are measured
    /// (effective threshold = min(--min-line-confidence, median * factor);
    /// 0 disables adaptive lowering; default 0.5).
    #[arg(long, default_value_t = 0.5)]
    relative_line_confidence: f32,

    /// Reference-lyrics mode: adaptive energy calibration factor relative to the
    /// track's median line energy (default 0.25; 0 disables adaptive lowering).
    #[arg(long, default_value_t = 0.25)]
    relative_line_energy: f32,

    /// CTC forced alignment: auto = wav2vec2 with fallback to DTW timestamps in ASR
    /// mode (strict wav2vec2 when --lyrics is used), wav2vec2 = require wav2vec2
    /// alignment, off = keep Whisper DTW timestamps (not allowed with --lyrics).
    #[arg(long, default_value = "auto")]
    align: String,

    /// Optional explicit wav2vec2 alignment model (.onnx or OpenVINO .xml + .bin;
    /// sidecar .json with the same stem).
    #[arg(long)]
    align_model: Option<PathBuf>,

    /// OpenVINO device for wav2vec2 alignment: auto, cpu (recommended), gpu.
    #[arg(long, default_value = "cpu")]
    align_device: String,

    /// Alignment model precision for models discovered in --align-dir: auto prefers
    /// pre-quantized int8 wav2vec2_<lang>.int8.xml (+ .bin) when present, else fp32 ONNX;
    /// int8 requires the quantized model; fp32 forces the ONNX model.
    #[arg(long, default_value = "auto")]
    align_quantized: String,

    /// Directory containing wav2vec2_<lang>.onnx/.json (or optional .int8.xml/.bin/.json)
    /// (default: $RL_ALIGN_DIR or model cache /align).
    #[arg(long)]
    align_dir: Option<PathBuf>,

    /// Maximum duration of one LRC line in seconds (default: 8).
    #[arg(long, default_value_t = 8.0)]
    max_line_s: f64,

    /// Maximum characters per line (default: en 48 / zh,ja 18).
    #[arg(long)]
    max_line_chars: Option<usize>,

    /// Silence gap (seconds) that ends a line (default: en 0.8 / zh,ja 0.5).
    #[arg(long)]
    line_gap_s: Option<f64>,

    /// Split each lyric line into multiple timestamped phrase sub-lines
    /// (`[mm:ss.xx]phrase`) using punctuation, pauses and char limits.
    #[arg(long)]
    split_lines: bool,

    /// Enhanced LRC: per-word `<mm:ss.xx>` timestamps.
    #[arg(long)]
    enhanced: bool,

    /// Enhanced LRC grouped by phrase: one `<mm:ss.xx>` per phrase group.
    #[arg(long)]
    enhanced_group: bool,

    /// Pause gap (seconds) that starts a new phrase group/sub-line (default 0.30).
    #[arg(long, default_value_t = 0.30)]
    phrase_gap_s: f64,

    /// Maximum characters per phrase group/sub-line (default: en 24 / zh,ja 12).
    #[arg(long)]
    phrase_max_chars: Option<usize>,

    /// Chinese script conversion: auto (t2s for zh ASR, preserve reference
    /// lyrics), off, t2s (Traditional -> Simplified), or s2t (Simplified -> Traditional).
    #[arg(long, default_value = "auto")]
    zh_convert: String,

    /// Heuristic punctuation restoration: add commas at detected vocal pauses
    /// and a terminal mark at line ends when missing (off by default).
    #[arg(long)]
    restore_punctuation: bool,

    /// Minimum vocal pause (seconds) for an internal punctuation mark (default 0.50).
    #[arg(long, default_value_t = 0.50)]
    punctuation_gap_s: f64,

    /// Shift all timestamps by this many milliseconds.
    #[arg(long, default_value_t = 0.0)]
    offset_ms: f64,

    /// Allow writing a header-only file when the pipeline produced no lines at
    /// all (pure music normally produces an instrumental marker line instead).
    #[arg(long)]
    allow_empty: bool,

    /// Suppress info logs (errors still printed).
    #[arg(long)]
    quiet: bool,
}

#[derive(Args, Debug)]
struct LrcArgs {
    /// Input audio file(s), or directories of supported audio files
    /// (WAV/FLAC/MP3/OGG/Vorbis/AAC/M4A/ALAC via Symphonia). Directories are
    /// scanned non-recursively in filename order.
    #[arg(value_name = "INPUT", required = true, num_args = 1..)]
    inputs: Vec<PathBuf>,

    /// Skip inputs under this directory, or with a path component matching this
    /// directory name (repeatable). Useful to exclude a directory already
    /// classified as pure music, e.g. `--skip-dir 纯音乐`.
    #[arg(long, value_name = "DIR")]
    skip_dir: Vec<PathBuf>,

    /// Output path for a single input (default: input path with .lrc or .ttml
    /// extension depending on --format).
    #[arg(short = 'o', long, conflicts_with = "output_dir")]
    output: Option<PathBuf>,

    /// Output directory for lyric files (named <input-stem>.lrc or .ttml
    /// depending on --format); optional for multiple inputs / directories
    /// (default: next to each input).
    #[arg(long, value_name = "DIR")]
    output_dir: Option<PathBuf>,

    #[command(flatten)]
    opts: SharedOpts,

    /// Also write a JSON dump (single input).
    #[arg(long, conflicts_with = "json_dir")]
    json_out: Option<PathBuf>,

    /// Write <input-stem>.json per input into this directory (batch/JSON mode).
    #[arg(long, value_name = "DIR")]
    json_dir: Option<PathBuf>,

    /// Print the rendered output (LRC or TTML) to stdout instead of writing a file
    /// (single input only).
    #[arg(long)]
    dry_run: bool,

    /// Maximum concurrent worker threads for batch jobs (default: 1 = sequential).
    /// Workers share the same pipeline/models; per-model inference is synchronized.
    #[arg(long, default_value_t = 1)]
    jobs: usize,
}

#[derive(Args, Debug)]
struct ServeArgs {
    #[command(flatten)]
    opts: SharedOpts,

    /// Default output directory for requests that omit `output` (default: next
    /// to each request input).
    #[arg(long, value_name = "DIR")]
    output_dir: Option<PathBuf>,

    /// Default JSON dump directory for requests that omit `json_out`.
    #[arg(long, value_name = "DIR")]
    json_dir: Option<PathBuf>,
}

impl std::ops::Deref for LrcArgs {
    type Target = SharedOpts;
    fn deref(&self) -> &Self::Target {
        &self.opts
    }
}

impl std::ops::Deref for ServeArgs {
    type Target = SharedOpts;
    fn deref(&self) -> &Self::Target {
        &self.opts
    }
}

#[derive(Args, Debug)]
struct DoctorArgs {
    #[arg(long)]
    scnet_onnx: Option<PathBuf>,
    #[arg(long)]
    whisper_model: Option<PathBuf>,
    /// Print machine-readable JSON.
    #[arg(long)]
    json: bool,
}

fn main() -> ExitCode {
    maybe_reexec_with_openvino_runtime();
    let cli = Cli::parse();
    match cli.command {
        Command::Lrc(args) => {
            init_logging(args.quiet);
            match run_lrc(args) {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::from(1)
                }
            }
        }
        Command::Serve(args) => {
            init_logging(args.quiet);
            match run_serve(args) {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::from(1)
                }
            }
        }
        Command::Doctor(args) => run_doctor(args),
    }
}

fn init_logging(quiet: bool) {
    let default_level = if quiet { "error" } else { "info" };
    // openvino-finder logs every dlopen probe at INFO; keep CLI output focused.
    let default_filter = format!("{default_level},openvino_finder=warn");
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .compact()
        .try_init();
}

/// If OpenVINO was staged into the default runtime dir and the user has not
/// configured OpenVINO themselves, re-exec with `LD_LIBRARY_PATH` and
/// `OPENVINO_INSTALL_DIR` pointing at it. This keeps the normal CLI invocation
/// working without wrapper scripts while still allowing a system OpenVINO via
/// the standard environment variables.
#[cfg(unix)]
fn maybe_reexec_with_openvino_runtime() {
    use std::os::unix::process::CommandExt;

    if std::env::var_os("RL_OPENVINO_REEXEC").is_some() {
        return;
    }
    if std::env::var_os("OPENVINO_INSTALL_DIR").is_some()
        || std::env::var_os("OPENVINO_BUILD_DIR").is_some()
    {
        return;
    }
    let dir = realtime_lyrics_core::paths::default_openvino_runtime_dir();
    if !dir.join("libopenvino_c.so").is_file() || !dir.join("plugins.xml").is_file() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut command = std::process::Command::new(exe);
    command.args(std::env::args_os().skip(1));
    let mut ld = OsString::from(&dir);
    if let Some(old) = std::env::var_os("LD_LIBRARY_PATH") {
        ld.push(":");
        ld.push(old);
    }
    command
        .env("LD_LIBRARY_PATH", ld)
        .env("OPENVINO_INSTALL_DIR", &dir)
        .env("RL_OPENVINO_REEXEC", "1");
    let err = command.exec();
    eprintln!(
        "error: failed to re-exec with OpenVINO runtime at {}: {err}",
        dir.display()
    );
}

#[cfg(not(unix))]
fn maybe_reexec_with_openvino_runtime() {}

#[derive(Debug, Clone)]
struct LrcJob {
    input: PathBuf,
    reference: Option<Vec<String>>,
    reference_path: Option<PathBuf>,
    output: Option<PathBuf>,
    json: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobOutcome {
    Written,
    EmptyRefused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Lrc,
    Ttml,
}

impl OutputFormat {
    fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "lrc" => Ok(Self::Lrc),
            "ttml" => Ok(Self::Ttml),
            other => Err(format!("unknown --format value {other:?}; use lrc or ttml")),
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Lrc => "lrc",
            Self::Ttml => "ttml",
        }
    }

    fn name(self) -> &'static str {
        self.extension()
    }

    fn label(self) -> &'static str {
        match self {
            Self::Lrc => "LRC",
            Self::Ttml => "TTML",
        }
    }

    fn default_path(self, input: &Path) -> PathBuf {
        match self {
            Self::Lrc => default_lrc_path(input),
            Self::Ttml => default_ttml_path(input),
        }
    }
}

fn has_audio_extension(path: &Path) -> bool {
    const EXTENSIONS: &[&str] = &[
        "wav", "flac", "mp3", "ogg", "oga", "opus", "m4a", "mp4", "aac", "aiff", "aif",
    ];
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Path/name filters from `--skip-dir`.
#[derive(Debug, Default)]
struct SkipDirs {
    canonical: Vec<PathBuf>,
    names: Vec<OsString>,
    suffixes: Vec<PathBuf>,
}

impl SkipDirs {
    fn from_paths(paths: &[PathBuf]) -> Self {
        let mut out = Self::default();
        for raw in paths {
            let canonical = raw.canonicalize().ok();
            if let Some(path) = &canonical {
                out.canonical.push(path.clone());
            }
            let components: Vec<_> = raw
                .components()
                .filter(|c| !matches!(c, std::path::Component::CurDir))
                .collect();
            if components.len() == 1 {
                if let std::path::Component::Normal(name) = components[0] {
                    out.names.push(name.to_os_string());
                }
            } else if canonical.is_none() && !raw.is_absolute() {
                out.suffixes.push(raw.clone());
            }
        }
        out
    }

    fn is_empty(&self) -> bool {
        self.canonical.is_empty() && self.names.is_empty() && self.suffixes.is_empty()
    }

    fn matches(&self, path: &Path) -> bool {
        if self
            .canonical
            .iter()
            .any(|dir| path == dir || path.starts_with(dir))
        {
            return true;
        }
        if !self.names.is_empty()
            && path.components().any(|c| match c {
                std::path::Component::Normal(name) => self.names.iter().any(|skip| skip == name),
                _ => false,
            })
        {
            return true;
        }
        self.suffixes.iter().any(|suffix| path.ends_with(suffix))
    }
}

/// Expand positional inputs (files and non-recursive directories) into a
/// canonical, de-duplicated, deterministic file list. Returns
/// `(files, directory_input_seen)`.
fn expand_inputs(inputs: &[PathBuf], skip_dirs: &SkipDirs) -> Result<(Vec<PathBuf>, bool), String> {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut had_dir = false;
    for raw in inputs {
        let canonical = raw
            .canonicalize()
            .map_err(|e| format!("input {}: {e}", raw.display()))?;
        if skip_dirs.matches(&canonical) {
            tracing::info!(path = %canonical.display(), "skipping input excluded by --skip-dir");
            continue;
        }
        if canonical.is_file() {
            if seen.insert(canonical.clone()) {
                files.push(canonical);
            }
        } else if canonical.is_dir() {
            had_dir = true;
            let mut entries: Vec<PathBuf> = Vec::new();
            let mut saw_audio = false;
            let mut skipped_entries = 0usize;
            let read = std::fs::read_dir(&canonical)
                .map_err(|e| format!("directory {}: {e}", canonical.display()))?;
            for entry in read {
                let entry = entry.map_err(|e| format!("directory {}: {e}", canonical.display()))?;
                let path = entry.path();
                if path.is_file() && has_audio_extension(&path) {
                    saw_audio = true;
                    let resolved = path.canonicalize().unwrap_or(path);
                    if skip_dirs.matches(&resolved) {
                        skipped_entries += 1;
                        continue;
                    }
                    if seen.insert(resolved.clone()) {
                        entries.push(resolved);
                    }
                }
            }
            entries.sort();
            if entries.is_empty() && !saw_audio {
                return Err(format!(
                    "directory {} contains no supported audio files (wav/flac/mp3/ogg/opus/m4a/mp4/aac/aiff)",
                    canonical.display()
                ));
            }
            if entries.is_empty() {
                tracing::info!(
                    path = %canonical.display(),
                    skipped = skipped_entries,
                    "all audio entries skipped by --skip-dir"
                );
                continue;
            }
            if skipped_entries > 0 {
                tracing::info!(
                    path = %canonical.display(),
                    skipped = skipped_entries,
                    "skipped audio entries by --skip-dir"
                );
            }
            files.extend(entries);
        } else {
            return Err(format!(
                "input is not a file or directory: {}",
                canonical.display()
            ));
        }
    }
    if files.is_empty() {
        if !skip_dirs.is_empty() {
            return Err(
                "no input audio files found (all inputs were skipped by --skip-dir)".into(),
            );
        }
        return Err("no input audio files found".into());
    }
    Ok((files, had_dir))
}

fn file_stem_for(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output")
        .to_string()
}

fn find_batch_reference(lyrics_dir: &Path, input: &Path) -> Option<PathBuf> {
    let stem = file_stem_for(input);
    for ext in ["lrc", "txt"] {
        let candidate = lyrics_dir.join(format!("{stem}.{ext}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Build and validate the per-input job list (inputs, reference lyrics, output
/// and JSON paths) before loading any heavy models.
fn plan_jobs(args: &LrcArgs) -> Result<(Vec<LrcJob>, bool), String> {
    let format = OutputFormat::parse(&args.format)?;
    if args.output.is_some() && args.output_dir.is_some() {
        return Err("--output conflicts with --output-dir".into());
    }
    if args.json_out.is_some() && args.json_dir.is_some() {
        return Err("--json-out conflicts with --json-dir".into());
    }
    if args.lyrics.is_some() && args.lyrics_dir.is_some() {
        return Err("--lyrics conflicts with --lyrics-dir".into());
    }
    if args.lyrics_hybrid && args.lyrics.is_none() && args.lyrics_dir.is_none() {
        return Err("--lyrics-hybrid requires --lyrics or --lyrics-dir".into());
    }
    let skip_dirs = SkipDirs::from_paths(&args.skip_dir);
    let (files, directory_input) = expand_inputs(&args.inputs, &skip_dirs)?;
    let batch_mode = directory_input || files.len() > 1;
    if batch_mode && args.dry_run {
        return Err("--dry-run supports a single input file; run per file for batches".into());
    }
    if batch_mode && args.output.is_some() {
        return Err("multiple/directory inputs require --output-dir (or default next-to-input), not -o/--output".into());
    }
    if batch_mode && args.json_out.is_some() {
        return Err("multiple/directory inputs require --json-dir, not --json-out".into());
    }
    if batch_mode && args.lyrics.is_some() {
        return Err("--lyrics is for a single input; use --lyrics-dir for batches".into());
    }
    if let Some(lyrics_dir) = &args.lyrics_dir {
        let canonical = lyrics_dir
            .canonicalize()
            .map_err(|e| format!("lyrics dir {}: {e}", lyrics_dir.display()))?;
        if !canonical.is_dir() {
            return Err(format!(
                "lyrics dir is not a directory: {}",
                canonical.display()
            ));
        }
    }
    let single_lyrics = match &args.lyrics {
        Some(path) => {
            let canonical = path
                .canonicalize()
                .map_err(|e| format!("lyrics {}: {e}", path.display()))?;
            if !canonical.is_file() {
                return Err(format!("lyrics is not a file: {}", canonical.display()));
            }
            Some((
                canonical.clone(),
                parse_reference_lyrics_file(&canonical).map_err(|e| e.to_string())?,
            ))
        }
        None => None,
    };
    let lyrics_dir = args
        .lyrics_dir
        .as_ref()
        .map(|p| p.canonicalize().expect("validated above"));
    let mut jobs = Vec::with_capacity(files.len());
    let mut outputs: HashSet<PathBuf> = HashSet::new();
    let mut jsons: HashSet<PathBuf> = HashSet::new();
    for input in files {
        let (reference_path, reference) = if let Some((path, lines)) = &single_lyrics {
            (Some(path.clone()), Some(lines.clone()))
        } else if let Some(dir) = &lyrics_dir {
            let path = find_batch_reference(dir, &input).ok_or_else(|| {
                format!(
                    "no reference lyrics found for {} in {} (expected {}.lrc or {}.txt)",
                    input.display(),
                    dir.display(),
                    file_stem_for(&input),
                    file_stem_for(&input)
                )
            })?;
            (
                Some(path.clone()),
                Some(parse_reference_lyrics_file(&path).map_err(|e| e.to_string())?),
            )
        } else {
            (None, None)
        };
        let output = if args.dry_run {
            None
        } else if let Some(out) = &args.output {
            Some(out.clone())
        } else if let Some(dir) = &args.output_dir {
            Some(dir.join(format!("{}.{}", file_stem_for(&input), format.extension())))
        } else {
            Some(format.default_path(&input))
        };
        let json = if let Some(path) = &args.json_out {
            Some(path.clone())
        } else {
            args.json_dir
                .as_ref()
                .map(|dir| dir.join(format!("{}.json", file_stem_for(&input))))
        };
        if let Some(out) = &output {
            if !outputs.insert(out.clone()) {
                return Err(format!(
                    "multiple inputs would overwrite the same output {}; use distinct stems or --output-dir",
                    out.display()
                ));
            }
        }
        if let Some(path) = &json {
            if !jsons.insert(path.clone()) {
                return Err(format!(
                    "multiple inputs would overwrite the same JSON output {}; use distinct stems or --json-dir",
                    path.display()
                ));
            }
        }
        jobs.push(LrcJob {
            input,
            reference,
            reference_path,
            output,
            json,
        });
    }
    Ok((jobs, batch_mode))
}

fn build_pipeline(
    args: &SharedOpts,
    language: Option<String>,
    reference_mode: bool,
    align_mode: &str,
    chinese_conversion: ChineseConversion,
) -> Result<LyricsPipeline, Box<dyn std::error::Error>> {
    let scnet_path = args
        .scnet_onnx
        .clone()
        .unwrap_or_else(default_scnet_onnx_path);
    let whisper_path = args
        .whisper_model
        .clone()
        .unwrap_or_else(default_whisper_model_path);
    let preset = DtwPreset::parse(&args.dtw_preset)?;
    let whisper_device = WhisperDevice::parse(&args.whisper_device)?;

    // Build pipeline components explicitly so the CLI is just a thin shell.
    let separator: Arc<dyn realtime_lyrics_core::VocalSeparator> = if args.no_separate {
        tracing::info!("vocal separation disabled (--no-separate)");
        Arc::new(NoopSeparator)
    } else {
        let device = ScnetDevice::parse(&args.device)?;
        let mut config = ScnetConfig::default().model_path(scnet_path).device(device);
        if args.no_openvino_cache {
            config.cache_dir = None;
        } else if let Some(cache) = &args.scnet_cache_dir {
            config = config.cache_dir(cache);
        }
        Arc::new(ScnetOpenVinoSeparator::new(config)?)
    };

    let transcriber: Option<Arc<dyn realtime_lyrics_core::Transcriber>> =
        if reference_mode && !args.lyrics_hybrid {
            tracing::info!("reference lyrics supplied (--lyrics/--lyrics-dir); skipping ASR");
            None
        } else {
            if reference_mode && args.lyrics_hybrid {
                tracing::info!("reference + ASR hybrid mode enabled (--lyrics-hybrid)");
            }
            let mut whisper_config = WhisperConfig::default()
                .model_path(whisper_path)
                .language(language.as_deref())
                .beam_size(args.beam_size)
                .use_dtw(!args.no_dtw)
                .dtw_preset(preset)
                .device(whisper_device)
                .gpu_device(args.whisper_gpu_device)
                .initial_prompt(args.initial_prompt.clone());
            if let Some(threads) = args.threads {
                whisper_config = whisper_config.threads(threads);
            }
            Some(Arc::new(WhisperTranscriber::new(whisper_config)?))
        };

    let mut line_options = LineBuildOptions::default()
        .max_line_s(args.max_line_s)
        .offset_ms(args.offset_ms)
        .split_lines(args.split_lines)
        .phrase_gap_s(args.phrase_gap_s)
        .restore_punctuation(args.restore_punctuation)
        .punctuation_gap_s(args.punctuation_gap_s);
    line_options.language = language.clone();
    if let Some(max) = args.max_line_chars {
        line_options = line_options.max_line_chars(max);
    }
    if let Some(gap) = args.line_gap_s {
        line_options = line_options.line_gap_s(gap);
    }
    if let Some(max) = args.phrase_max_chars {
        line_options = line_options.phrase_max_chars(max);
    }

    let aligner: Arc<dyn LyricAligner> = match align_mode {
        "off" | "none" => Arc::new(NoopAligner),
        "auto" | "wav2vec2" | "whisperx" => {
            let mut config = Wav2Vec2AlignConfig::default()
                .device(AlignDevice::parse(&args.align_device)?)
                .quantization(AlignQuantization::parse(&args.align_quantized)?)
                .language(language.as_deref());
            if args.no_openvino_cache {
                config.cache_dir = None;
            } else if let Some(cache) = &args.align_cache_dir {
                config = config.cache_dir(cache);
            }
            if let Some(dir) = &args.align_dir {
                config = config.model_dir(dir);
            } else if args.align_model.is_none() {
                config.model_dir = default_align_model_dir();
            }
            if let Some(model) = &args.align_model {
                config = config.model_path(model);
            }
            let inner: Arc<dyn LyricAligner> = Arc::new(Wav2Vec2Aligner::new(config)?);
            // Reference-lyrics mode has no Whisper DTW fallback timestamps, so
            // auto behaves like strict wav2vec2 there.
            if align_mode == "auto" && !reference_mode {
                Arc::new(FallbackAligner::new(inner))
            } else {
                inner
            }
        }
        other => {
            return Err(
                format!("unknown --align value {other:?}; use auto, wav2vec2 or off").into(),
            );
        }
    };

    let reference_quality =
        ReferenceQualityConfig::new(LowConfidenceAction::parse(&args.low_confidence_lines)?)
            .min_confidence(args.min_line_confidence)
            .min_energy(args.min_line_energy)
            .fill_min_duration(args.min_fill_duration)
            .relative_confidence(args.relative_line_confidence)
            .relative_energy(args.relative_line_energy);

    let mut builder = LyricsPipeline::builder()
        .separator(separator)
        .aligner(aligner)
        .line_options(line_options)
        .reference_quality(reference_quality)
        .fill_missing_reference_lines(args.lyrics_hybrid)
        .chinese_conversion(chinese_conversion);
    if let Some(transcriber) = transcriber {
        builder = builder.transcriber(transcriber);
    }
    Ok(builder.build()?)
}

fn lrc_render_options(args: &SharedOpts) -> LrcRenderOptions {
    LrcRenderOptions {
        style: if args.enhanced_group {
            LrcStyle::EnhancedGroup
        } else if args.enhanced {
            LrcStyle::Enhanced
        } else {
            LrcStyle::Standard
        },
        phrase_gap_s: args.phrase_gap_s,
        phrase_max_chars: args.phrase_max_chars,
    }
}

fn ttml_render_options(args: &SharedOpts) -> TtmlRenderOptions {
    TtmlRenderOptions {
        style: if args.enhanced_group {
            TtmlStyle::Phrase
        } else if args.enhanced {
            TtmlStyle::Word
        } else {
            TtmlStyle::Line
        },
        phrase_gap_s: args.phrase_gap_s,
        phrase_max_chars: args.phrase_max_chars,
    }
}

fn json_payload(
    result: &realtime_lyrics_core::GenerationResult,
    args: &SharedOpts,
    lrc_options: &LrcRenderOptions,
    format: OutputFormat,
) -> serde_json::Value {
    serde_json::json!({
        "document": &result.document,
        "stats": &result.stats,
        "render": {
            "format": format.name(),
            "style": match lrc_options.style {
                LrcStyle::Standard => "standard",
                LrcStyle::Enhanced => "enhanced",
                LrcStyle::EnhancedGroup => "enhanced-group",
            },
            "split_lines": args.split_lines,
            "phrase_gap_s": lrc_options.phrase_gap_s,
            "phrase_max_chars": lrc_options.phrase_max_chars,
            "restore_punctuation": args.restore_punctuation,
            "punctuation_gap_s": args.punctuation_gap_s,
        },
    })
}

fn write_json_dump(
    path: &Path,
    result: &realtime_lyrics_core::GenerationResult,
    args: &SharedOpts,
    lrc_options: &LrcRenderOptions,
    format: OutputFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = serde_json::to_vec_pretty(&json_payload(result, args, lrc_options, format))?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)?;
    tracing::info!(path = %path.display(), "wrote JSON dump");
    Ok(())
}

fn generate_for_job(
    pipeline: &LyricsPipeline,
    metadata: &MetadataOverrides,
    job: &LrcJob,
) -> Result<realtime_lyrics_core::GenerationResult, Box<dyn std::error::Error>> {
    tracing::info!(
        input = %job.input.display(),
        reference = job
            .reference_path
            .as_ref()
            .map(|p| p.display().to_string())
            .as_deref()
            .unwrap_or("-"),
        "processing lyric job"
    );
    let result = if let Some(lines) = &job.reference {
        tracing::info!(
            lines = lines.len(),
            "aligning reference lyric lines with wav2vec2"
        );
        pipeline.generate_file_with_reference_lyrics(&job.input, lines, metadata)?
    } else {
        pipeline.generate_file(&job.input, metadata)?
    };
    let stats = &result.stats;
    tracing::info!(
        audio_s = format!("{:.1}", stats.audio_duration_s),
        language = stats.language.as_deref().unwrap_or("?"),
        lines = stats.lines,
        words = stats.words,
        decode_s = format!("{:.2}", stats.decode_s),
        separate_s = format!("{:.2}", stats.separate_s),
        transcribe_s = format!("{:.2}", stats.transcribe_s),
        total_s = format!("{:.2}", stats.total_s),
        separator = %stats.separator,
        transcriber = %stats.transcriber,
        transcriber_backend = stats.transcriber_backend.as_deref().unwrap_or("-"),
        aligner = %stats.aligner,
        align_s = format!("{:.2}", stats.align_s),
        low_confidence_lines = stats.low_confidence_lines,
        dropped_lines = stats.dropped_lines,
        filled_lines = stats.filled_lines,
        rejected_fill_lines = stats.rejected_fill_lines,
        instrumental = stats.instrumental,
        "pipeline finished"
    );
    Ok(result)
}

fn process_job(
    pipeline: &LyricsPipeline,
    args: &LrcArgs,
    metadata: &MetadataOverrides,
    lrc_options: &LrcRenderOptions,
    ttml_options: &TtmlRenderOptions,
    format: OutputFormat,
    job: &LrcJob,
) -> Result<JobOutcome, Box<dyn std::error::Error>> {
    let result = generate_for_job(pipeline, metadata, job)?;

    if result.document.is_empty() && !args.allow_empty {
        return Ok(JobOutcome::EmptyRefused);
    }

    if let Some(json_path) = &job.json {
        write_json_dump(json_path, &result, &args.opts, lrc_options, format)?;
    }

    if args.dry_run {
        let rendered = match format {
            OutputFormat::Lrc => result.render_lrc_with_options(lrc_options),
            OutputFormat::Ttml => result.render_ttml_with_options(ttml_options),
        };
        print!("{rendered}");
        return Ok(JobOutcome::Written);
    }

    let out_path = job
        .output
        .as_ref()
        .ok_or_else(|| "internal: missing output path".to_string())?;
    let report = match format {
        OutputFormat::Lrc => result.write_lrc_with_options(out_path, lrc_options)?,
        OutputFormat::Ttml => result.write_ttml_with_options(out_path, ttml_options)?,
    };
    tracing::info!(
        path = %report.path.display(),
        bytes = report.bytes,
        lines = report.lines,
        format = format.name(),
        "wrote complete lyric file (atomic replace)"
    );
    Ok(JobOutcome::Written)
}

fn run_lrc(args: LrcArgs) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let format = OutputFormat::parse(&args.format)?;
    let (jobs, batch_mode) = plan_jobs(&args)?;
    if args.jobs == 0 {
        return Err("--jobs must be >= 1".into());
    }
    if !args.phrase_gap_s.is_finite() || args.phrase_gap_s < 0.0 {
        return Err("--phrase-gap-s must be finite and >= 0".into());
    }
    if args.phrase_max_chars == Some(0) {
        return Err("--phrase-max-chars must be >= 1".into());
    }
    if !args.punctuation_gap_s.is_finite() || args.punctuation_gap_s < 0.0 {
        return Err("--punctuation-gap-s must be finite and >= 0".into());
    }
    let chinese_conversion = ChineseConversion::parse(&args.zh_convert).ok_or_else(|| {
        format!(
            "unknown --zh-convert value {:?}; use auto, off, t2s or s2t",
            args.zh_convert
        )
    })?;
    let align_mode = args.align.trim().to_ascii_lowercase();
    let reference_mode = args.lyrics.is_some() || args.lyrics_dir.is_some();
    if reference_mode && matches!(align_mode.as_str(), "off" | "none") {
        return Err(
            "--lyrics/--lyrics-dir requires wav2vec2 forced alignment; use --align auto or --align wav2vec2"
                .into(),
        );
    }
    // Explicit language applies to every job. With auto language, a single
    // reference file can be detected here; batches let the pipeline detect the
    // language per file from each reference/ASR transcription.
    let language = normalize_language_code(Some(&args.language)).or_else(|| {
        if jobs.len() == 1 {
            jobs[0]
                .reference
                .as_ref()
                .and_then(|lines| detect_language_from_text(&lines.join("\n")))
        } else {
            None
        }
    });

    if let Some(dir) = &args.output_dir {
        std::fs::create_dir_all(dir)?;
    }
    if let Some(dir) = &args.json_dir {
        std::fs::create_dir_all(dir)?;
    }

    let pipeline = Arc::new(build_pipeline(
        &args.opts,
        language,
        reference_mode,
        &align_mode,
        chinese_conversion,
    )?);
    let lrc_options = lrc_render_options(&args.opts);
    let ttml_options = ttml_render_options(&args.opts);
    let metadata = MetadataOverrides {
        title: args.title.clone(),
        artist: args.artist.clone(),
        album: args.album.clone(),
        by: args.by.clone(),
    };

    let single = jobs.len() == 1;
    let worker_count = if single {
        1
    } else {
        args.jobs.min(jobs.len()).max(1)
    };
    let batch_start = Instant::now();
    let mut succeeded = 0usize;
    let mut errors = 0usize;
    let mut empty_refused = 0usize;
    if worker_count <= 1 {
        for job in &jobs {
            match process_job(
                &pipeline,
                &args,
                &metadata,
                &lrc_options,
                &ttml_options,
                format,
                job,
            ) {
                Ok(JobOutcome::Written) => succeeded += 1,
                Ok(JobOutcome::EmptyRefused) => {
                    if single {
                        eprintln!(
                            "error: no lyrics were recognized; refusing to write an empty {} (use --allow-empty to override)",
                            format.label()
                        );
                        return Ok(ExitCode::from(3));
                    }
                    eprintln!(
                        "error: {}: no lyrics were recognized; refusing to write an empty {} (use --allow-empty to override)",
                        job.input.display(),
                        format.label()
                    );
                    empty_refused += 1;
                }
                Err(err) => {
                    if single {
                        return Err(err);
                    }
                    eprintln!("error: {}: {err}", job.input.display());
                    errors += 1;
                }
            }
        }
    } else {
        if batch_mode {
            tracing::info!(
                files = jobs.len(),
                workers = worker_count,
                "starting concurrent batch"
            );
        }
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<Result<JobOutcome, String>>>> =
            (0..jobs.len()).map(|_| Mutex::new(None)).collect();
        {
            let args_ref = &args;
            let metadata_ref = &metadata;
            let lrc_options_ref = &lrc_options;
            let ttml_options_ref = &ttml_options;
            let jobs_ref = &jobs;
            let next_ref = &next;
            let slots_ref = &slots;
            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    let worker_pipeline = Arc::clone(&pipeline);
                    scope.spawn(move || {
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs_ref.len() {
                                break;
                            }
                            let outcome = process_job(
                                worker_pipeline.as_ref(),
                                args_ref,
                                metadata_ref,
                                lrc_options_ref,
                                ttml_options_ref,
                                format,
                                &jobs_ref[idx],
                            )
                            .map_err(|err| err.to_string());
                            *slots_ref[idx].lock().expect("result slot poisoned") = Some(outcome);
                        }
                    });
                }
            });
        }
        // Report outcomes in input order so logs/exits stay deterministic.
        for (job, slot) in jobs.iter().zip(slots) {
            let outcome = slot
                .into_inner()
                .expect("result slot poisoned")
                .expect("worker result missing");
            match outcome {
                Ok(JobOutcome::Written) => succeeded += 1,
                Ok(JobOutcome::EmptyRefused) => {
                    eprintln!(
                        "error: {}: no lyrics were recognized; refusing to write an empty LRC (use --allow-empty to override)",
                        job.input.display()
                    );
                    empty_refused += 1;
                }
                Err(err) => {
                    eprintln!("error: {}: {err}", job.input.display());
                    errors += 1;
                }
            }
        }
    }
    if batch_mode {
        tracing::info!(
            files = jobs.len(),
            workers = worker_count,
            succeeded,
            failed = errors + empty_refused,
            errors,
            empty = empty_refused,
            elapsed_s = format!("{:.2}", batch_start.elapsed().as_secs_f64()),
            "batch finished"
        );
    }
    if errors > 0 {
        Ok(ExitCode::from(1))
    } else if empty_refused > 0 {
        Ok(ExitCode::from(3))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

#[derive(Debug, serde::Deserialize)]
struct ServeRequest {
    #[serde(default)]
    id: Option<serde_json::Value>,
    /// Audio input path (required for normal requests; not needed for `shutdown`).
    #[serde(default)]
    input: Option<PathBuf>,
    /// Optional reference lyrics file for this request (switches to reference mode).
    #[serde(default)]
    lyrics: Option<PathBuf>,
    /// Output path; defaults to --output-dir/<stem>.<ext> or next to input
    /// (extension follows --format: .lrc or .ttml).
    #[serde(default)]
    output: Option<PathBuf>,
    /// JSON dump path; defaults to --json-dir/<stem>.json if configured.
    #[serde(default)]
    json_out: Option<PathBuf>,
    /// Set false to skip writing the LRC file (response still includes `lrc`).
    #[serde(default)]
    write: Option<bool>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    artist: Option<String>,
    #[serde(default)]
    album: Option<String>,
    #[serde(default)]
    by: Option<String>,
    /// Gracefully stop the resident worker after this request.
    #[serde(default)]
    shutdown: bool,
}

struct ServeState {
    opts: SharedOpts,
    output_dir: Option<PathBuf>,
    json_dir: Option<PathBuf>,
    language: Option<String>,
    align_mode: String,
    chinese_conversion: ChineseConversion,
    lrc_options: LrcRenderOptions,
    ttml_options: TtmlRenderOptions,
    format: OutputFormat,
    asr_pipeline: Option<Arc<LyricsPipeline>>,
    reference_pipeline: Option<Arc<LyricsPipeline>>,
}

impl ServeState {
    fn ensure_pipeline(
        &mut self,
        reference_mode: bool,
    ) -> Result<Arc<LyricsPipeline>, Box<dyn std::error::Error>> {
        if reference_mode && matches!(self.align_mode.as_str(), "off" | "none") {
            return Err("reference lyrics require wav2vec2 forced alignment; use --align auto or --align wav2vec2".into());
        }
        let slot = if reference_mode {
            &mut self.reference_pipeline
        } else {
            &mut self.asr_pipeline
        };
        if let Some(pipeline) = slot {
            return Ok(pipeline.clone());
        }
        let pipeline = Arc::new(build_pipeline(
            &self.opts,
            self.language.clone(),
            reference_mode,
            &self.align_mode,
            self.chinese_conversion,
        )?);
        *slot = Some(pipeline.clone());
        tracing::info!(
            mode = if reference_mode { "reference" } else { "asr" },
            "serve pipeline ready (models are resident for subsequent requests)"
        );
        Ok(pipeline)
    }

    fn handle_request(
        &mut self,
        req: &ServeRequest,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let input_raw = req
            .input
            .as_ref()
            .ok_or("request missing required field 'input'")?;
        let input = input_raw
            .canonicalize()
            .map_err(|e| format!("input {}: {e}", input_raw.display()))?;
        if !input.is_file() {
            return Err(format!("input is not a file: {}", input.display()).into());
        }
        let (reference_path, reference, reference_mode) = if let Some(path) = &req.lyrics {
            let canonical = path
                .canonicalize()
                .map_err(|e| format!("lyrics {}: {e}", path.display()))?;
            if !canonical.is_file() {
                return Err(format!("lyrics is not a file: {}", canonical.display()).into());
            }
            let lines = parse_reference_lyrics_file(&canonical)?;
            (Some(canonical), Some(lines), true)
        } else if let Some(path) = &self.opts.lyrics {
            let canonical = path
                .canonicalize()
                .map_err(|e| format!("lyrics {}: {e}", path.display()))?;
            let lines = parse_reference_lyrics_file(&canonical)?;
            (Some(canonical), Some(lines), true)
        } else if let Some(dir) = &self.opts.lyrics_dir {
            let dir = dir
                .canonicalize()
                .map_err(|e| format!("lyrics dir {}: {e}", dir.display()))?;
            let path = find_batch_reference(&dir, &input).ok_or_else(|| {
                format!(
                    "no reference lyrics found for {} in {} (expected {}.lrc or {}.txt)",
                    input.display(),
                    dir.display(),
                    file_stem_for(&input),
                    file_stem_for(&input)
                )
            })?;
            let lines = parse_reference_lyrics_file(&path)?;
            (Some(path), Some(lines), true)
        } else {
            (None, None, false)
        };
        let write_lrc = req.write.unwrap_or(true);
        let output = if !write_lrc {
            None
        } else if let Some(path) = &req.output {
            Some(path.clone())
        } else if let Some(dir) = &self.output_dir {
            Some(dir.join(format!(
                "{}.{}",
                file_stem_for(&input),
                self.format.extension()
            )))
        } else {
            Some(self.format.default_path(&input))
        };
        let json_path = if let Some(path) = &req.json_out {
            Some(path.clone())
        } else {
            self.json_dir
                .as_ref()
                .map(|dir| dir.join(format!("{}.json", file_stem_for(&input))))
        };
        let metadata = MetadataOverrides {
            title: req.title.clone().or_else(|| self.opts.title.clone()),
            artist: req.artist.clone().or_else(|| self.opts.artist.clone()),
            album: req.album.clone().or_else(|| self.opts.album.clone()),
            by: req.by.clone().or_else(|| self.opts.by.clone()),
        };
        let pipeline = self.ensure_pipeline(reference_mode)?;
        let job = LrcJob {
            input: input.clone(),
            reference,
            reference_path,
            output: output.clone(),
            json: None,
        };
        let result = generate_for_job(&pipeline, &metadata, &job)?;
        if result.document.is_empty() && !self.opts.allow_empty {
            return Err(format!(
                "no lyrics were recognized; refusing to write an empty {} (use --allow-empty to override)",
                self.format.label()
            )
            .into());
        }
        let rendered = match self.format {
            OutputFormat::Lrc => result.render_lrc_with_options(&self.lrc_options),
            OutputFormat::Ttml => result.render_ttml_with_options(&self.ttml_options),
        };
        if let Some(path) = &json_path {
            write_json_dump(path, &result, &self.opts, &self.lrc_options, self.format)?;
        }
        if let Some(path) = &output {
            let report = match self.format {
                OutputFormat::Lrc => result.write_lrc_with_options(path, &self.lrc_options)?,
                OutputFormat::Ttml => result.write_ttml_with_options(path, &self.ttml_options)?,
            };
            tracing::info!(
                path = %report.path.display(),
                bytes = report.bytes,
                lines = report.lines,
                format = self.format.name(),
                "wrote complete lyric file (atomic replace)"
            );
        }
        let render = json_payload(&result, &self.opts, &self.lrc_options, self.format)
            .get("render")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        Ok(serde_json::json!({
            "id": req.id,
            "ok": true,
            "input": input.display().to_string(),
            "output": output.map(|p| p.display().to_string()),
            "json_out": json_path.map(|p| p.display().to_string()),
            "format": self.format.name(),
            "lrc": rendered,
            "document": result.document,
            "stats": result.stats,
            "render": render,
        }))
    }
}

fn run_serve(args: ServeArgs) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let opts = args.opts;
    if !opts.phrase_gap_s.is_finite() || opts.phrase_gap_s < 0.0 {
        return Err("--phrase-gap-s must be finite and >= 0".into());
    }
    if opts.phrase_max_chars == Some(0) {
        return Err("--phrase-max-chars must be >= 1".into());
    }
    if !opts.punctuation_gap_s.is_finite() || opts.punctuation_gap_s < 0.0 {
        return Err("--punctuation-gap-s must be finite and >= 0".into());
    }
    let chinese_conversion = ChineseConversion::parse(&opts.zh_convert).ok_or_else(|| {
        format!(
            "unknown --zh-convert value {:?}; use auto, off, t2s or s2t",
            opts.zh_convert
        )
    })?;
    let align_mode = opts.align.trim().to_ascii_lowercase();
    if !matches!(
        align_mode.as_str(),
        "off" | "none" | "auto" | "wav2vec2" | "whisperx"
    ) {
        return Err(format!(
            "unknown --align value {:?}; use auto, wav2vec2 or off",
            opts.align
        )
        .into());
    }
    if let Some(dir) = &args.output_dir {
        std::fs::create_dir_all(dir)?;
    }
    if let Some(dir) = &args.json_dir {
        std::fs::create_dir_all(dir)?;
    }
    let format = OutputFormat::parse(&opts.format)?;
    let language = normalize_language_code(Some(&opts.language));
    let lrc_options = lrc_render_options(&opts);
    let ttml_options = ttml_render_options(&opts);
    let default_reference = opts.lyrics.is_some() || opts.lyrics_dir.is_some();
    let mut state = ServeState {
        opts,
        output_dir: args.output_dir,
        json_dir: args.json_dir,
        language,
        align_mode,
        chinese_conversion,
        lrc_options,
        ttml_options,
        format,
        asr_pipeline: None,
        reference_pipeline: None,
    };
    // Eagerly build the default pipeline so SCNet/whisper are resident before
    // the worker advertises readiness. wav2vec2 models remain lazy per language
    // and are then cached process-wide.
    state.ensure_pipeline(default_reference)?;
    tracing::info!(
        "serve ready: reading JSONL requests from stdin, writing JSONL responses to stdout"
    );

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<ServeRequest>(trimmed) {
            Err(err) => serde_json::json!({
                "id": serde_json::Value::Null,
                "ok": false,
                "error": format!("invalid JSON request: {err}"),
            }),
            Ok(req) => {
                if req.shutdown {
                    serde_json::json!({
                        "id": req.id,
                        "ok": true,
                        "shutdown": true,
                    })
                } else {
                    match state.handle_request(&req) {
                        Ok(resp) => resp,
                        Err(err) => serde_json::json!({
                            "id": req.id,
                            "ok": false,
                            "input": req.input.as_ref().map(|p| p.display().to_string()),
                            "error": err.to_string(),
                        }),
                    }
                }
            }
        };
        let shutdown = response
            .get("shutdown")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        writeln!(stdout, "{}", serde_json::to_string(&response)?)?;
        stdout.flush()?;
        if shutdown {
            break;
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn run_doctor(args: DoctorArgs) -> ExitCode {
    let runtime_dir = realtime_lyrics_core::paths::default_openvino_runtime_dir();
    let scnet_path = args.scnet_onnx.unwrap_or_else(default_scnet_onnx_path);
    let whisper_path = args
        .whisper_model
        .unwrap_or_else(default_whisper_model_path);
    let devices = realtime_lyrics_core::separator::scnet::openvino_devices();
    let align_dir = realtime_lyrics_core::paths::default_align_model_dir();
    let align_models: serde_json::Map<String, serde_json::Value> = ["en", "zh", "ja"]
        .into_iter()
        .map(|lang| {
            let onnx = align_dir.join(format!("wav2vec2_{lang}.onnx"));
            let meta = align_dir.join(format!("wav2vec2_{lang}.json"));
            let int8_xml = align_dir.join(format!("wav2vec2_{lang}.int8.xml"));
            let int8_bin = int8_xml.with_extension("bin");
            let int8_meta = align_dir.join(format!("wav2vec2_{lang}.int8.json"));
            let fp32_ready = onnx.is_file() && meta.is_file();
            let int8_ready =
                int8_xml.is_file() && int8_bin.is_file() && (int8_meta.is_file() || meta.is_file());
            (
                lang.to_string(),
                serde_json::json!({
                    "onnx": onnx.display().to_string(),
                    "exists": fp32_ready,
                    "int8": int8_xml.display().to_string(),
                    "int8_exists": int8_ready,
                    "ready": fp32_ready || int8_ready,
                }),
            )
        })
        .collect();
    let env_summary = serde_json::json!({
        "version": realtime_lyrics_core::VERSION,
        "openvino_runtime_dir": runtime_dir.display().to_string(),
        "openvino_runtime_staged": runtime_dir.join("libopenvino_c.so").is_file() && runtime_dir.join("plugins.xml").is_file(),
        "openvino_install_dir": std::env::var("OPENVINO_INSTALL_DIR").ok(),
        "openvino_devices": match &devices { Ok(d) => serde_json::json!(d), Err(e) => serde_json::json!({"error": e.to_string()}) },
        "openvino_cache": {
            "root": realtime_lyrics_core::paths::default_openvino_cache_dir().map(|p| p.display().to_string()),
            "scnet": realtime_lyrics_core::paths::default_scnet_cache_dir().map(|p| p.display().to_string()),
            "align": realtime_lyrics_core::paths::default_align_cache_dir().map(|p| p.display().to_string()),
        },
        "scnet_onnx": { "path": scnet_path.display().to_string(), "exists": scnet_path.is_file() },
        "whisper_model": { "path": whisper_path.display().to_string(), "exists": whisper_path.is_file() },
        "whisper": {
            "compiled_gpu_backend": compiled_gpu_backend(),
            "gpu_devices": whisper_gpu_devices().iter().map(|d| serde_json::json!({
                "id": d.id,
                "name": d.name,
                "free_bytes": d.free_bytes,
                "total_bytes": d.total_bytes,
            })).collect::<Vec<_>>(),
            "system_info": whisper_system_info(),
        },
        "align_model_dir": align_dir.display().to_string(),
        "align_models": align_models,
    });
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&env_summary).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!("realtime-lyrics-core {}", realtime_lyrics_core::VERSION);
        println!(
            "OpenVINO runtime dir : {} ({})",
            runtime_dir.display(),
            if env_summary["openvino_runtime_staged"].as_bool() == Some(true) {
                "staged"
            } else {
                "not staged"
            }
        );
        println!(
            "OPENVINO_INSTALL_DIR : {}",
            std::env::var("OPENVINO_INSTALL_DIR").unwrap_or_else(|_| "<unset>".into())
        );
        match &devices {
            Ok(d) => println!(
                "OpenVINO devices     : {}",
                if d.is_empty() {
                    "<none>".to_string()
                } else {
                    d.join(", ")
                }
            ),
            Err(e) => println!("OpenVINO devices     : ERROR - {e}"),
        }
        match realtime_lyrics_core::paths::default_openvino_cache_dir() {
            Some(root) => println!(
                "OpenVINO cache root  : {} ({})",
                root.display(),
                if root.is_dir() {
                    "present"
                } else {
                    "will be created on first run"
                }
            ),
            None => println!("OpenVINO cache root  : disabled (RL_OPENVINO_CACHE_DIR=off)"),
        }
        println!(
            "SCNet ONNX           : {} ({})",
            scnet_path.display(),
            if scnet_path.is_file() {
                "found"
            } else {
                "missing"
            }
        );
        println!(
            "whisper.cpp model    : {} ({})",
            whisper_path.display(),
            if whisper_path.is_file() {
                "found"
            } else {
                "missing"
            }
        );
        match compiled_gpu_backend() {
            Some(backend) => println!("whisper.cpp backend  : {backend} (GPU compiled in)"),
            None => {
                println!("whisper.cpp backend  : cpu only (build with --features vulkan for GPU)")
            }
        }
        let devices = whisper_gpu_devices();
        if !devices.is_empty() {
            for d in &devices {
                println!(
                    "whisper.cpp GPU {:<2}   : {} (free {:.1} GB / total {:.1} GB)",
                    d.id,
                    d.name,
                    d.free_bytes as f64 / 1e9,
                    d.total_bytes as f64 / 1e9
                );
            }
        } else if compiled_gpu_backend() == Some("vulkan") {
            println!("whisper.cpp GPU      : <no Vulkan device visible>");
        }
        let found: Vec<&str> = ["en", "zh", "ja"]
            .into_iter()
            .filter(|lang| {
                let base = align_dir.join(format!("wav2vec2_{lang}"));
                let fp32 =
                    base.with_extension("onnx").is_file() && base.with_extension("json").is_file();
                let int8 = base.with_extension("int8.xml").is_file()
                    && base.with_extension("int8.bin").is_file()
                    && (base.with_extension("int8.json").is_file()
                        || base.with_extension("json").is_file());
                fp32 || int8
            })
            .collect();
        let quantized: Vec<&str> = ["en", "zh", "ja"]
            .into_iter()
            .filter(|lang| {
                let base = align_dir.join(format!("wav2vec2_{lang}"));
                base.with_extension("int8.xml").is_file()
                    && base.with_extension("int8.bin").is_file()
                    && (base.with_extension("int8.json").is_file()
                        || base.with_extension("json").is_file())
            })
            .collect();
        println!(
            "alignment models     : {} ({}, ready: {}{})",
            align_dir.display(),
            if found.is_empty() { "none" } else { "found" },
            if found.is_empty() {
                "-".to_string()
            } else {
                found.join("/")
            },
            if quantized.is_empty() {
                String::new()
            } else {
                format!(", int8: {}", quantized.join("/"))
            }
        );
    }
    ExitCode::SUCCESS
}

/// Helper used by tests / library users to render the default output path for a file.
pub fn output_path_for(input: &Path) -> PathBuf {
    default_lrc_path(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse_lrc(args: &[&str]) -> LrcArgs {
        let mut argv = vec!["lyrics-lrc-rs", "lrc"];
        argv.extend_from_slice(args);
        let cli = Cli::try_parse_from(argv).expect("parse args");
        match cli.command {
            Command::Lrc(args) => args,
            _ => panic!("expected lrc command"),
        }
    }

    #[test]
    fn openvino_cache_flags_parse() {
        let args = parse_lrc(&["song.wav", "--no-openvino-cache"]);
        assert!(args.no_openvino_cache);
        let args = parse_lrc(&["song.wav", "--align-cache-dir", "/tmp/align-cache"]);
        assert_eq!(
            args.align_cache_dir.as_deref(),
            Some(Path::new("/tmp/align-cache"))
        );
        let args = parse_lrc(&["song.wav", "--scnet-cache-dir", "/tmp/scnet-cache"]);
        assert_eq!(
            args.scnet_cache_dir.as_deref(),
            Some(Path::new("/tmp/scnet-cache"))
        );
        let args = parse_lrc(&["song.wav", "--jobs", "4"]);
        assert_eq!(args.jobs, 4);
        let args = parse_lrc(&["song.wav", "--align-quantized", "int8"]);
        assert_eq!(args.align_quantized, "int8");
        let args = parse_lrc(&["song.wav", "--format", "ttml"]);
        assert_eq!(args.format, "ttml");
        let args = parse_lrc(&["song.wav"]);
        assert_eq!(args.align_quantized, "auto");
        let conflict = Cli::try_parse_from([
            "lyrics-lrc-rs",
            "lrc",
            "song.wav",
            "--no-openvino-cache",
            "--align-cache-dir",
            "/tmp/x",
        ]);
        assert!(conflict.is_err());
    }

    #[test]
    fn serve_args_and_request_parse() {
        let cli = Cli::try_parse_from([
            "lyrics-lrc-rs",
            "serve",
            "--language",
            "en",
            "--whisper-device",
            "gpu",
            "--output-dir",
            "out",
            "--no-separate",
        ])
        .unwrap();
        let args = match cli.command {
            Command::Serve(args) => args,
            _ => panic!("expected serve command"),
        };
        assert_eq!(args.language, "en");
        assert_eq!(args.whisper_device, "gpu");
        assert!(args.no_separate);
        assert_eq!(args.output_dir.as_deref(), Some(Path::new("out")));

        let req: ServeRequest = serde_json::from_str(
            r#"{"id":7,"input":"song.flac","lyrics":"ref.txt","write":false,"title":"T"}"#,
        )
        .unwrap();
        assert_eq!(req.id, Some(serde_json::json!(7)));
        assert_eq!(req.input.as_deref(), Some(Path::new("song.flac")));
        assert_eq!(req.lyrics.as_deref(), Some(Path::new("ref.txt")));
        assert_eq!(req.write, Some(false));
        assert_eq!(req.title.as_deref(), Some("T"));
        let minimal: ServeRequest = serde_json::from_str(r#"{"input":"a.wav"}"#).unwrap();
        assert_eq!(minimal.id, None);
        assert_eq!(minimal.write, None);
        assert!(!minimal.shutdown);
        let shutdown: ServeRequest = serde_json::from_str(r#"{"shutdown":true}"#).unwrap();
        assert!(shutdown.shutdown);
    }

    #[test]
    fn plan_jobs_expands_directory_with_refs_and_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let audio = dir.path().join("audio");
        let refs = dir.path().join("refs");
        std::fs::create_dir_all(&audio).unwrap();
        std::fs::create_dir_all(&refs).unwrap();
        for name in ["b.flac", "a.wav", "notes.txt"] {
            std::fs::write(audio.join(name), b"x").unwrap();
        }
        std::fs::create_dir_all(audio.join("nested")).unwrap();
        std::fs::write(audio.join("nested/c.wav"), b"x").unwrap();
        std::fs::write(refs.join("a.lrc"), "[00:01.00]Line A\n").unwrap();
        std::fs::write(refs.join("b.txt"), "Line B\n").unwrap();
        let out_dir = dir.path().join("out");
        let json_dir = dir.path().join("json");

        let args = parse_lrc(&[
            audio.to_str().unwrap(),
            "--lyrics-dir",
            refs.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--json-dir",
            json_dir.to_str().unwrap(),
        ]);
        let (jobs, batch) = plan_jobs(&args).unwrap();
        assert!(batch);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].input.file_name().unwrap(), "a.wav");
        assert_eq!(jobs[1].input.file_name().unwrap(), "b.flac");
        assert_eq!(
            jobs[0].reference.as_deref(),
            Some(&["Line A".to_string()][..])
        );
        assert_eq!(
            jobs[1].reference.as_deref(),
            Some(&["Line B".to_string()][..])
        );
        assert_eq!(
            jobs[0].output.as_deref(),
            Some(out_dir.join("a.lrc").as_path())
        );
        assert_eq!(
            jobs[1].output.as_deref(),
            Some(out_dir.join("b.lrc").as_path())
        );
        assert_eq!(
            jobs[0].json.as_deref(),
            Some(json_dir.join("a.json").as_path())
        );
    }

    #[test]
    fn plan_jobs_single_legacy_paths_and_batch_validation() {
        let dir = tempfile::tempdir().unwrap();
        let song = dir.path().join("song.wav");
        let other = dir.path().join("other.wav");
        let lyrics = dir.path().join("lyrics.txt");
        std::fs::write(&song, b"x").unwrap();
        std::fs::write(&other, b"x").unwrap();
        std::fs::write(&lyrics, "Hello world\n").unwrap();

        let args = parse_lrc(&[
            song.to_str().unwrap(),
            "-o",
            dir.path().join("custom.lrc").to_str().unwrap(),
            "--json-out",
            dir.path().join("custom.json").to_str().unwrap(),
            "--lyrics",
            lyrics.to_str().unwrap(),
        ]);
        let (jobs, batch) = plan_jobs(&args).unwrap();
        assert!(!batch);
        assert_eq!(jobs.len(), 1);
        assert_eq!(
            jobs[0].reference.as_deref(),
            Some(&["Hello world".to_string()][..])
        );
        assert_eq!(
            jobs[0].output.as_deref(),
            Some(dir.path().join("custom.lrc").as_path())
        );
        assert_eq!(
            jobs[0].json.as_deref(),
            Some(dir.path().join("custom.json").as_path())
        );

        // Multiple files cannot use legacy -o/--json-out or --dry-run.
        let multi = parse_lrc(&[
            song.to_str().unwrap(),
            other.to_str().unwrap(),
            "-o",
            dir.path().join("x.lrc").to_str().unwrap(),
        ]);
        let err = plan_jobs(&multi).unwrap_err();
        assert!(err.contains("--output-dir"), "{err}");

        let dry = parse_lrc(&[song.to_str().unwrap(), other.to_str().unwrap(), "--dry-run"]);
        let err = plan_jobs(&dry).unwrap_err();
        assert!(err.contains("--dry-run"), "{err}");

        let hybrid = parse_lrc(&[song.to_str().unwrap(), "--lyrics-hybrid"]);
        let err = plan_jobs(&hybrid).unwrap_err();
        assert!(err.contains("--lyrics or --lyrics-dir"), "{err}");

        // Same stem in two dirs would collide under --output-dir.
        let dir2 = dir.path().join("two");
        let dir3 = dir.path().join("three");
        std::fs::create_dir_all(&dir2).unwrap();
        std::fs::create_dir_all(&dir3).unwrap();
        std::fs::write(dir2.join("same.wav"), b"x").unwrap();
        std::fs::write(dir3.join("same.wav"), b"x").unwrap();
        let collide = parse_lrc(&[
            dir2.join("same.wav").to_str().unwrap(),
            dir3.join("same.wav").to_str().unwrap(),
            "--output-dir",
            dir.path().join("out").to_str().unwrap(),
        ]);
        let err = plan_jobs(&collide).unwrap_err();
        assert!(err.contains("overwrite"), "{err}");

        // Missing batch reference is rejected before pipeline construction.
        let refs = dir.path().join("refs");
        std::fs::create_dir_all(&refs).unwrap();
        let missing = parse_lrc(&[
            song.to_str().unwrap(),
            "--lyrics-dir",
            refs.to_str().unwrap(),
        ]);
        let err = plan_jobs(&missing).unwrap_err();
        assert!(err.contains("no reference lyrics found"), "{err}");
    }

    #[test]
    fn ttml_format_paths_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let song = dir.path().join("song.wav");
        std::fs::write(&song, b"x").unwrap();

        let args = parse_lrc(&[song.to_str().unwrap(), "--format", "ttml"]);
        assert_eq!(args.format, "ttml");
        let (jobs, batch) = plan_jobs(&args).unwrap();
        assert!(!batch);
        assert_eq!(
            jobs[0].output.as_deref(),
            Some(dir.path().join("song.ttml").as_path())
        );

        let out_dir = dir.path().join("out");
        let args = parse_lrc(&[
            song.to_str().unwrap(),
            "--format",
            "ttml",
            "--output-dir",
            out_dir.to_str().unwrap(),
        ]);
        let (jobs, _) = plan_jobs(&args).unwrap();
        assert_eq!(
            jobs[0].output.as_deref(),
            Some(out_dir.join("song.ttml").as_path())
        );

        let invalid = parse_lrc(&[song.to_str().unwrap(), "--format", "vtt"]);
        let err = plan_jobs(&invalid).unwrap_err();
        assert!(err.contains("--format"), "{err}");
    }

    #[test]
    fn skip_dir_excludes_pure_music_directory_by_name_and_path() {
        let dir = tempfile::tempdir().unwrap();
        let pure = dir.path().join("纯音乐");
        let rock = dir.path().join("rock");
        std::fs::create_dir_all(&pure).unwrap();
        std::fs::create_dir_all(&rock).unwrap();
        let a = pure.join("a.wav");
        let b = rock.join("b.wav");
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(&b, b"x").unwrap();

        // Matching a directory name anywhere in the input path.
        let args = parse_lrc(&[
            a.to_str().unwrap(),
            b.to_str().unwrap(),
            "--skip-dir",
            "纯音乐",
        ]);
        let (jobs, _) = plan_jobs(&args).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].input, b.canonicalize().unwrap());

        // Matching an explicit directory path skips an entire input directory.
        let args = parse_lrc(&[
            pure.to_str().unwrap(),
            rock.to_str().unwrap(),
            "--skip-dir",
            pure.to_str().unwrap(),
        ]);
        let (jobs, batch) = plan_jobs(&args).unwrap();
        assert!(batch);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].input, b.canonicalize().unwrap());

        // All inputs skipped -> clear error rather than an empty batch.
        let args = parse_lrc(&[pure.to_str().unwrap(), "--skip-dir", "纯音乐"]);
        let err = plan_jobs(&args).unwrap_err();
        assert!(err.contains("--skip-dir"), "{err}");
    }
}
