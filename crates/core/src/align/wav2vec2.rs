// SPDX-License-Identifier: MIT OR Apache-2.0
//! wav2vec2 CTC forced alignment on OpenVINO (Rust port of the Python prototype).
//!
//! Models are exported once to ONNX + vocab JSON by
//! `rust/scripts/export_align_models.py`; at runtime this module:
//!
//! 1. groups Whisper words by their source segment,
//! 2. builds the segment text (CJK: chars joined with source spaces; spaced languages: words with spaces),
//! 3. runs wav2vec2 on `[segment.start - pad_left, segment.end + pad_right]` (zero-mean/unit-variance normalized),
//! 4. runs CTC Viterbi forced alignment (trellis / emission-span backtracking, adapted from the
//!    Python prototype and WhisperX's alignment approach; BSD-2-Clause, Copyright (c) 2024 Max
//!    Bain — see `THIRD_PARTY_NOTICES.md`),
//! 5. maps character alignments back to words and assembles starts/ends (legato extension etc.).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use openvino::{
    CompiledModel, Core, DeviceType, ElementType, InferRequest, RwPropertyKey, Shape, Tensor,
};
use serde::Deserialize;

use crate::align::LyricAligner;
use crate::error::{Error, Result};
use crate::lang::{detect_language_from_text, is_cjk, normalize_language_code};
use crate::model::{TimedWord, TranscriptSegment, Transcription};
use crate::paths;

const SAMPLE_RATE: u32 = 16_000;
const LEGATO_GAP_S: f64 = 0.15;
/// wav2vec2 output frame step for 16 kHz audio (320 samples = 20 ms).
const REFERENCE_FRAME_S: f64 = 0.02;
const REFERENCE_FRAME_SAMPLES: usize = 320;
/// Reference-lyrics alignment runs wav2vec2 over the whole song in cores of
/// 20 s with 3 s of leading/trailing context that is discarded.
const REFERENCE_CHUNK_CORE_FRAMES: usize = 1000;
const REFERENCE_CHUNK_CONTEXT_FRAMES: usize = 150;

/// Device used for wav2vec2 inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignDevice {
    /// Prefer CPU: alignment runs after ASR, models are large, and CPU OpenVINO is fast
    /// and keeps the GPU free for nothing else at this stage.
    Auto,
    Cpu,
    Gpu,
}

impl AlignDevice {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            other => Err(Error::Config(format!(
                "unknown alignment device {other:?}; use auto, cpu or gpu"
            ))),
        }
    }
}

/// Which alignment model format to prefer for the built-in model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignQuantization {
    /// Prefer a pre-quantized `wav2vec2_<lang>.int8.xml` (+ `.bin`) when present,
    /// otherwise fall back to the fp32 `.onnx`.
    Auto,
    /// Require the pre-quantized int8 OpenVINO IR model.
    Int8,
    /// Force the fp32 ONNX model even if a quantized model is present.
    Fp32,
}

impl AlignQuantization {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "int8" | "quantized" | "int8_asym" => Ok(Self::Int8),
            "fp32" | "off" | "none" => Ok(Self::Fp32),
            other => Err(Error::Config(format!(
                "unknown alignment quantization {other:?}; use auto, int8 or fp32"
            ))),
        }
    }
}

/// Configuration for [`Wav2Vec2Aligner`].
#[derive(Debug, Clone)]
pub struct Wav2Vec2AlignConfig {
    /// Directory containing `wav2vec2_<lang>.onnx` + `wav2vec2_<lang>.json`.
    pub model_dir: PathBuf,
    /// Optional explicit ONNX path (sidecar JSON next to it with the same stem).
    /// When set, it is used for every language (language still selects CJK/no-space handling).
    pub model_path: Option<PathBuf>,
    pub device: AlignDevice,
    /// Model precision preference for models found in `model_dir`
    /// (`Auto` prefers `wav2vec2_<lang>.int8.xml` if it exists, else fp32 ONNX).
    /// Ignored when `model_path` is set explicitly.
    pub quantization: AlignQuantization,
    /// OpenVINO compiled-model disk cache directory. Defaults to
    /// `$RL_OPENVINO_CACHE_DIR/align` or `~/.cache/realtime-lyrics/openvino-cache/align`;
    /// set `None` to disable disk caching.
    pub cache_dir: Option<PathBuf>,
    /// Force the model language instead of using `transcription.language`.
    pub language: Option<String>,
    pub pad_left_s: f64,
    pub pad_right_s: f64,
}

impl Default for Wav2Vec2AlignConfig {
    fn default() -> Self {
        Self {
            model_dir: paths::default_align_model_dir(),
            model_path: None,
            device: AlignDevice::Cpu,
            quantization: AlignQuantization::Auto,
            cache_dir: paths::default_align_cache_dir(),
            language: None,
            // DTW word starts are typically 0.1-0.7 s later than the true onset;
            // 0.9 s of leading context avoids clipping the first sung syllable
            // (e.g. Japanese "月" onset 30.6 s with DTW 31.2 s) while still staying
            // after the previous phrase for duplicate-syllable cases.
            pad_left_s: 0.9,
            pad_right_s: 0.8,
        }
    }
}

impl Wav2Vec2AlignConfig {
    pub fn model_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.model_dir = dir.into();
        self
    }

    pub fn model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_path = Some(path.into());
        self
    }

    pub fn device(mut self, device: AlignDevice) -> Self {
        self.device = device;
        self
    }

    pub fn quantization(mut self, quantization: AlignQuantization) -> Self {
        self.quantization = quantization;
        self
    }

    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    pub fn language(mut self, language: Option<&str>) -> Self {
        self.language = normalize_language_code(language);
        self
    }
}

#[derive(Debug, Deserialize)]
struct AlignSidecar {
    #[serde(default)]
    format_version: Option<u32>,
    #[serde(default)]
    model: String,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    do_normalize: Option<bool>,
    #[serde(default)]
    quantization: Option<String>,
    blank_id: usize,
    vocab: HashMap<String, usize>,
}

struct InferRuntime {
    _compiled: CompiledModel,
    request: InferRequest,
}

struct LoadedModel {
    language: String,
    model_name: String,
    model_path: PathBuf,
    quantization: String,
    runtime: Mutex<InferRuntime>,
    vocab: HashMap<String, usize>,
    blank_id: usize,
    do_normalize: bool,
    device_name: String,
    load_s: f64,
}

impl std::fmt::Debug for LoadedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedModel")
            .field("language", &self.language)
            .field("model_name", &self.model_name)
            .field("model_path", &self.model_path)
            .field("quantization", &self.quantization)
            .field("device", &self.device_name)
            .field("vocab", &self.vocab.len())
            .field("load_s", &self.load_s)
            .finish()
    }
}

fn ov_err(context: &str, err: impl std::fmt::Display) -> Error {
    Error::Alignment(format!(
        "{context}: {err}. Is the OpenVINO runtime staged/discoverable (see rust/scripts/stage_openvino_runtime.sh / OPENVINO_INSTALL_DIR)?"
    ))
}

impl LoadedModel {
    fn load(
        language: &str,
        model_path: &std::path::Path,
        meta_path: &std::path::Path,
        device: AlignDevice,
        cache_dir: Option<&PathBuf>,
    ) -> Result<Self> {
        if !model_path.is_file() {
            return Err(Error::Alignment(format!(
                "wav2vec2 alignment model not found at {}; run rust/scripts/prepare_models.sh (or export_align_models.py --langs {language}) or pass --align-model",
                model_path.display()
            )));
        }
        let is_ir = model_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("xml"));
        let weights_path = if is_ir {
            let bin = model_path.with_extension("bin");
            if !bin.is_file() {
                return Err(Error::Alignment(format!(
                    "wav2vec2 alignment IR weights not found at {} (expected next to {})",
                    bin.display(),
                    model_path.display()
                )));
            }
            Some(bin)
        } else {
            None
        };
        if !meta_path.is_file() {
            return Err(Error::Alignment(format!(
                "wav2vec2 alignment metadata not found at {} (expected next to {})",
                meta_path.display(),
                model_path.display()
            )));
        }
        let sidecar: AlignSidecar =
            serde_json::from_slice(&std::fs::read(meta_path)?).map_err(|e| {
                Error::Alignment(format!(
                    "invalid alignment metadata {}: {e}",
                    meta_path.display()
                ))
            })?;
        if let Some(version) = sidecar.format_version {
            if version != 1 {
                return Err(Error::Alignment(format!(
                    "unsupported alignment metadata format_version {version} in {}",
                    meta_path.display()
                )));
            }
        }
        if let Some(sr) = sidecar.sample_rate {
            if sr != SAMPLE_RATE {
                return Err(Error::Alignment(format!(
                    "alignment model {} expects sample rate {sr}, expected {SAMPLE_RATE}",
                    sidecar.model
                )));
            }
        }
        let mut vocab: HashMap<String, usize> = HashMap::with_capacity(sidecar.vocab.len());
        for (key, id) in &sidecar.vocab {
            // Keep the last value for duplicate lowercase keys, matching Python's dict comprehension.
            vocab.insert(key.to_lowercase(), *id);
        }
        if vocab.is_empty() {
            return Err(Error::Alignment(format!(
                "alignment metadata {} has an empty vocab",
                meta_path.display()
            )));
        }
        let blank_id = sidecar.blank_id;

        let t0 = Instant::now();
        let mut core = Core::new().map_err(|e| ov_err("failed to initialize OpenVINO", e))?;
        let available = core
            .available_devices()
            .map_err(|e| ov_err("failed to list OpenVINO devices", e))?;
        let has_gpu = available.iter().any(|d| matches!(d, DeviceType::GPU));
        let has_cpu = available.iter().any(|d| matches!(d, DeviceType::CPU));
        let device_name = match device {
            AlignDevice::Auto | AlignDevice::Cpu => {
                if !has_cpu {
                    return Err(Error::Alignment("OpenVINO CPU device not available".into()));
                }
                "CPU"
            }
            AlignDevice::Gpu => {
                if !has_gpu {
                    return Err(Error::Alignment("OpenVINO GPU device not available".into()));
                }
                "GPU"
            }
        };
        if let Some(cache) = cache_dir {
            let _ = std::fs::create_dir_all(cache);
            if let Some(cache_str) = cache.to_str() {
                let _ = core.set_property(
                    &DeviceType::from(device_name),
                    &RwPropertyKey::CacheDir,
                    cache_str,
                );
            }
        }
        let model_str = model_path
            .to_str()
            .ok_or_else(|| Error::Config("alignment model path is not valid UTF-8".into()))?;
        let weights_str = match &weights_path {
            Some(bin) => Some(bin.to_str().ok_or_else(|| {
                Error::Config("alignment weights path is not valid UTF-8".into())
            })?),
            None => None,
        };
        let model = core
            .read_model_from_file(model_str, weights_str.unwrap_or(""))
            .map_err(|e| ov_err("failed to read wav2vec2 alignment model", e))?;
        let compiled = core
            .compile_model(&model, DeviceType::from(device_name))
            .map_err(|e| ov_err("failed to compile wav2vec2 alignment model", e))?;
        let request = compiled
            .create_infer_request()
            .map_err(|e| ov_err("failed to create wav2vec2 inference request", e))?;
        let quantization = sidecar.quantization.clone().unwrap_or_else(|| {
            if is_ir {
                "int8".to_string()
            } else {
                "fp32".to_string()
            }
        });
        let load_s = t0.elapsed().as_secs_f64();
        tracing::info!(
            language,
            model = sidecar.model.as_str(),
            model_path = %model_path.display(),
            quantization = %quantization,
            device = device_name,
            load_s = format!("{load_s:.2}"),
            cache_dir = cache_dir
                .map(|p| p.display().to_string())
                .as_deref()
                .unwrap_or("-"),
            vocab = vocab.len(),
            blank_id,
            "loaded wav2vec2 CTC alignment model"
        );
        Ok(Self {
            language: language.to_string(),
            model_name: sidecar.model,
            model_path: model_path.to_path_buf(),
            quantization,
            runtime: Mutex::new(InferRuntime {
                _compiled: compiled,
                request,
            }),
            vocab,
            blank_id,
            do_normalize: sidecar.do_normalize.unwrap_or(true),
            device_name: device_name.to_string(),
            load_s,
        })
    }

    fn is_no_space(&self) -> bool {
        is_cjk(Some(&self.language))
    }

    /// Run the model on one normalized waveform and hand the raw logits
    /// (`[frames, vocab_size]`, row-major) to `f` while the request lock is held.
    fn with_logits<F, R>(&self, input: &[f32], f: F) -> Result<R>
    where
        F: FnOnce(usize, usize, &[f32]) -> Result<R>,
    {
        if input.is_empty() {
            return Err(Error::Alignment("empty wav2vec2 input".into()));
        }
        let shape = Shape::new(&[1, input.len() as i64])
            .map_err(|e| Error::Alignment(format!("invalid wav2vec2 input shape: {e}")))?;
        let mut tensor = Tensor::new(ElementType::F32, &shape)
            .map_err(|e| ov_err("failed to allocate wav2vec2 input tensor", e))?;
        tensor
            .get_data_mut::<f32>()
            .map_err(|e| ov_err("failed to access wav2vec2 input tensor", e))?
            .copy_from_slice(input);

        let mut runtime = self
            .runtime
            .lock()
            .map_err(|_| Error::Alignment("wav2vec2 inference mutex poisoned".into()))?;
        runtime
            .request
            .set_input_tensor(&tensor)
            .map_err(|e| ov_err("failed to set wav2vec2 input tensor", e))?;
        runtime
            .request
            .infer()
            .map_err(|e| ov_err("wav2vec2 inference failed", e))?;
        let output = runtime
            .request
            .get_output_tensor()
            .map_err(|e| ov_err("failed to get wav2vec2 output tensor", e))?;
        let dims = output
            .get_shape()
            .map_err(|e| ov_err("failed to read wav2vec2 output shape", e))?
            .get_dimensions()
            .to_vec();
        if dims.len() != 3 || dims[0] != 1 {
            return Err(Error::Alignment(format!(
                "unexpected wav2vec2 output shape {dims:?} (expected [1, frames, vocab])"
            )));
        }
        let frames = dims[1] as usize;
        let vocab_size = dims[2] as usize;
        let logits = output
            .get_data::<f32>()
            .map_err(|e| ov_err("failed to read wav2vec2 output tensor", e))?;
        if logits.len() != frames * vocab_size {
            return Err(Error::Alignment(format!(
                "wav2vec2 output tensor size mismatch: {} vs {frames}x{vocab_size}",
                logits.len()
            )));
        }
        f(frames, vocab_size, logits)
    }

    /// Align `text` to a 16 kHz waveform window; returned times are absolute
    /// (window start offset already added).
    fn align_window(
        &self,
        waveform: &[f32],
        window_start_s: f64,
        text: &str,
    ) -> Result<Vec<Option<CharAlign>>> {
        if waveform.is_empty() || text.is_empty() {
            return Ok(Vec::new());
        }
        let duration_s = waveform.len() as f64 / SAMPLE_RATE as f64;
        let input = normalize_waveform(waveform, self.do_normalize);
        let no_space = self.is_no_space();
        self.with_logits(&input, |frames, vocab_size, logits| {
            ctc_align_logits(
                logits,
                frames,
                vocab_size,
                &self.vocab,
                self.blank_id,
                text,
                no_space,
                window_start_s,
                duration_s,
            )
            .map_err(Error::Alignment)
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct CharAlign {
    start_s: f64,
    end_s: f64,
    score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenSpec {
    Id(usize),
    Wildcard,
}

/// Token log-probabilities are stored once per *unique* vocabulary token rather
/// than once per text character; `columns` maps each clean text token to its
/// column in the compact per-frame table. This cuts memory ~10x for spaced
/// languages and several-fold for CJK text with repeated characters.
#[derive(Debug, Clone)]
struct CompactTokens {
    unique: Vec<TokenSpec>,
    columns: Vec<usize>,
}

impl CompactTokens {
    fn new(specs: &[TokenSpec]) -> Self {
        let mut unique = Vec::new();
        let mut columns = Vec::with_capacity(specs.len());
        for &spec in specs {
            let column =
                if let Some(position) = unique.iter().position(|&existing| existing == spec) {
                    position
                } else {
                    unique.push(spec);
                    unique.len() - 1
                };
            columns.push(column);
        }
        Self { unique, columns }
    }

    fn n_tokens(&self) -> usize {
        self.columns.len()
    }

    fn unique_count(&self) -> usize {
        self.unique.len()
    }

    fn wildcard_needed(&self) -> bool {
        self.unique.contains(&TokenSpec::Wildcard)
    }
}

#[derive(Debug, Clone, Copy)]
struct Point {
    token_index: usize,
    time_index: usize,
    score: f64,
    emitted: bool,
}

/// Zero-mean, unit-variance normalization matching transformers'
/// `Wav2Vec2FeatureExtractor(do_normalize=True)`: `(x - mean) / sqrt(var + 1e-7)`.
fn normalize_waveform(waveform: &[f32], do_normalize: bool) -> Vec<f32> {
    if !do_normalize {
        return waveform.to_vec();
    }
    let n = waveform.len() as f64;
    let mean = waveform.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = waveform
        .iter()
        .map(|&x| {
            let d = x as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var + 1e-7).sqrt();
    waveform
        .iter()
        .map(|&x| ((x as f64 - mean) * inv_std) as f32)
        .collect()
}

/// Collect the alignable characters of `text` (lowercased) and their token specs.
/// Returns `(specs, char_indices, wildcard_needed)`.
fn build_clean_tokens(
    chars: &[char],
    vocab: &HashMap<String, usize>,
    blank_id: usize,
    no_space: bool,
) -> (Vec<TokenSpec>, Vec<usize>, bool) {
    let mut specs: Vec<TokenSpec> = Vec::new();
    let mut clean_cdx: Vec<usize> = Vec::new();
    let mut wildcard_needed = false;
    for (cdx, &ch) in chars.iter().enumerate() {
        let lower: String = ch.to_lowercase().collect();
        if lower.chars().all(char::is_whitespace) {
            if no_space {
                continue;
            }
            if let Some(&id) = vocab.get("|") {
                if id != blank_id {
                    specs.push(TokenSpec::Id(id));
                    clean_cdx.push(cdx);
                }
            }
            continue;
        }
        if let Some(&id) = vocab.get(&lower) {
            if id != blank_id {
                specs.push(TokenSpec::Id(id));
                clean_cdx.push(cdx);
                continue;
            }
        }
        specs.push(TokenSpec::Wildcard);
        clean_cdx.push(cdx);
        wildcard_needed = true;
    }
    (specs, clean_cdx, wildcard_needed)
}

/// Append one frame's blank log-probability and compact unique-token
/// log-probabilities (from raw logits).
fn append_frame_compact_logps(
    row: &[f32],
    unique: &[TokenSpec],
    blank_id: usize,
    wildcard_needed: bool,
    blank_out: &mut Vec<f64>,
    unique_out: &mut Vec<f64>,
) {
    let mut max_logit = f32::NEG_INFINITY;
    for &v in row {
        if v > max_logit {
            max_logit = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in row {
        sum += ((v - max_logit) as f64).exp();
    }
    let lse = max_logit as f64 + sum.ln();
    blank_out.push(row[blank_id] as f64 - lse);
    let wildcard_logp = if wildcard_needed {
        let mut best = f32::NEG_INFINITY;
        for (v, &x) in row.iter().enumerate() {
            if v != blank_id && x > best {
                best = x;
            }
        }
        best as f64 - lse
    } else {
        0.0
    };
    for spec in unique {
        unique_out.push(match *spec {
            TokenSpec::Id(id) => row[id] as f64 - lse,
            TokenSpec::Wildcard => wildcard_logp,
        });
    }
}

#[derive(Debug, Clone, Copy)]
struct TokenSpan {
    start_frame: usize,
    end_frame: usize,
    score: f32,
}

#[inline]
fn set_backbit(bits: &mut [u8], row: usize, col: usize, n_tokens: usize) {
    let index = row * n_tokens + col;
    bits[index >> 3] |= 1 << (index & 7);
}

#[inline]
fn get_backbit(bits: &[u8], row: usize, col: usize, n_tokens: usize) -> bool {
    let index = row * n_tokens + col;
    ((bits[index >> 3] >> (index & 7)) & 1) != 0
}

/// CTC Viterbi over compact per-frame log-probabilities.
///
/// `token_logp` is compact row-major `[frames, unique_count]`; `token_cols[j]`
/// maps text token `j` to its unique-token column. Memory is bounded by a
/// rolling two-row DP (`O(n_tokens)` f64) plus a packed backtrack bitset
/// (`ceil(frames * n_tokens / 8)` bytes), instead of a full `f64` trellis.
/// `points` collected during backtracking are identical to the previous full
/// trellis implementation (same tie-breaking: blank wins exact ties);
/// WhisperX-style merged repeats provide confidence scores.
fn viterbi_token_spans(
    blank_logp: &[f64],
    token_logp: &[f64],
    token_cols: &[usize],
    unique_count: usize,
) -> std::result::Result<Vec<TokenSpan>, String> {
    let frames = blank_logp.len();
    let n_tokens = token_cols.len();
    if n_tokens == 0 || frames == 0 || n_tokens > frames {
        return Err(format!("cannot align {n_tokens} tokens to {frames} frames"));
    }
    if unique_count == 0
        || token_cols.iter().any(|&column| column >= unique_count)
        || token_logp.len() != frames * unique_count
    {
        return Err("invalid compact CTC log-probability tables".into());
    }

    let cells = frames
        .checked_mul(n_tokens)
        .ok_or_else(|| "CTC trellis is too large".to_string())?;
    let mut backbits = vec![0u8; cells.div_ceil(8)];
    let mut prev = vec![f64::NEG_INFINITY; n_tokens + 1];
    let mut curr = vec![f64::NEG_INFINITY; n_tokens + 1];
    prev[0] = 0.0;
    // Mirror the old full-trellis column-0 initialization: rows >= frames+1-n_tokens
    // are forced to +inf so every text token gets at least one frame.
    let force_inf_from = frames + 1 - n_tokens;
    let mut cumulative_blank = 0.0f64;
    let mut best_end_score = f64::NEG_INFINITY;
    let mut best_end_time = 0usize;
    for t in 0..frames {
        let row = t + 1;
        cumulative_blank += blank_logp[t];
        curr[0] = if row >= force_inf_from {
            f64::INFINITY
        } else {
            cumulative_blank
        };
        let blank = blank_logp[t];
        let token_row = &token_logp[t * unique_count..(t + 1) * unique_count];
        for j in 1..=n_tokens {
            let stayed = prev[j] + blank;
            let changed = prev[j - 1] + token_row[token_cols[j - 1]];
            let (value, emitted) = if stayed > changed {
                (stayed, false)
            } else if changed > stayed {
                (changed, true)
            } else {
                // Exact tie: forward value is equal; old backtracking treats the
                // step as staying on the token/blank (emitted = changed > stayed).
                (changed, false)
            };
            curr[j] = value;
            if emitted {
                set_backbit(&mut backbits, t, j - 1, n_tokens);
            }
        }
        if curr[n_tokens] > best_end_score {
            best_end_score = curr[n_tokens];
            best_end_time = row;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    // Backtrack from the best time at the last token column.
    let mut j = n_tokens;
    let mut t = best_end_time;
    let mut points: Vec<Point> = Vec::with_capacity(t);
    let mut reached_start = false;
    while t > 0 {
        let emitted = get_backbit(&backbits, t - 1, j - 1, n_tokens);
        let logp = if emitted {
            token_logp[(t - 1) * unique_count + token_cols[j - 1]]
        } else {
            blank_logp[t - 1]
        };
        points.push(Point {
            token_index: j - 1,
            time_index: t - 1,
            score: logp.exp(),
            emitted,
        });
        if emitted {
            j -= 1;
            if j == 0 {
                reached_start = true;
                break;
            }
        }
        t -= 1;
    }
    if !reached_start {
        return Err("CTC backtracking failed to reach the start of the text".into());
    }
    points.reverse();

    // Emission runs per token (first/last frame actually emitting the token).
    let mut token_runs: Vec<Option<(usize, usize)>> = vec![None; n_tokens];
    let mut current: Option<(usize, usize, usize)> = None;
    for p in &points {
        if !p.emitted {
            continue;
        }
        if let Some((tok, start, end)) = current {
            if tok == p.token_index && p.time_index == end {
                current = Some((tok, start, end + 1));
                continue;
            }
            token_runs[tok] = Some((start, end));
        }
        current = Some((p.token_index, p.time_index, p.time_index + 1));
    }
    if let Some((tok, start, end)) = current {
        token_runs[tok] = Some((start, end));
    }
    for run in &token_runs {
        if run.is_none() {
            return Err("CTC path did not emit every text token".into());
        }
    }

    // WhisperX-style merged repeats for confidence scores (groups of consecutive
    // points with the same token index, including blank frames between emissions).
    let mut merged_scores: Vec<f32> = Vec::with_capacity(n_tokens);
    let mut i = 0usize;
    while i < points.len() {
        let tok = points[i].token_index;
        let mut sum = 0.0f64;
        let mut count = 0usize;
        while i < points.len() && points[i].token_index == tok {
            sum += points[i].score;
            count += 1;
            i += 1;
        }
        merged_scores.push((sum / count as f64) as f32);
    }
    if merged_scores.len() != n_tokens {
        return Err(format!(
            "CTC merge produced {} groups for {n_tokens} tokens",
            merged_scores.len()
        ));
    }

    let spans = token_runs
        .into_iter()
        .enumerate()
        .map(|(k, run)| {
            let (start_frame, end_frame) = run.expect("checked above");
            TokenSpan {
                start_frame,
                end_frame: end_frame.max(start_frame + 1),
                score: merged_scores[k],
            }
        })
        .collect();
    Ok(spans)
}

/// CTC forced alignment on logits `[frames, vocab_size]` (row-major) for one window.
///
/// This follows the Python `alignment.py` port of WhisperX: Viterbi trellis over
/// (time × text characters), backtracking records which frames actually emitted a
/// token (vs. staying on a token with a blank), word/char starts come from the
/// first emission frame and confidence from WhisperX-style merged repeats.
#[allow(clippy::too_many_arguments)]
fn ctc_align_logits(
    logits: &[f32],
    frames: usize,
    vocab_size: usize,
    vocab: &HashMap<String, usize>,
    blank_id: usize,
    text: &str,
    no_space: bool,
    window_start_s: f64,
    window_duration_s: f64,
) -> std::result::Result<Vec<Option<CharAlign>>, String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() || frames == 0 || vocab_size == 0 || blank_id >= vocab_size {
        return Ok(Vec::new());
    }
    let (specs, clean_cdx, _wildcard_needed) =
        build_clean_tokens(&chars, vocab, blank_id, no_space);
    let compact = CompactTokens::new(&specs);
    let n_tokens = compact.n_tokens();
    if n_tokens == 0 || n_tokens > frames {
        return Err(format!(
            "text has {n_tokens} alignable characters, model produced {frames} frames"
        ));
    }
    let unique_count = compact.unique_count();
    let wildcard_needed = compact.wildcard_needed();
    let mut blank_logp = Vec::with_capacity(frames);
    let mut token_logp = Vec::with_capacity(frames * unique_count);
    for t in 0..frames {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        append_frame_compact_logps(
            row,
            &compact.unique,
            blank_id,
            wildcard_needed,
            &mut blank_logp,
            &mut token_logp,
        );
    }
    let spans = viterbi_token_spans(&blank_logp, &token_logp, &compact.columns, unique_count)?;

    let ratio = window_duration_s / frames as f64;
    let mut out: Vec<Option<CharAlign>> = vec![None; chars.len()];
    for (k, &cdx) in clean_cdx.iter().enumerate() {
        let span = spans[k];
        let start_s = window_start_s + span.start_frame as f64 * ratio;
        let end_s = window_start_s + span.end_frame as f64 * ratio;
        out[cdx] = Some(CharAlign {
            start_s,
            end_s,
            score: span.score,
        });
    }
    Ok(out)
}

/// One reference-lyrics unit: a word for spaced languages, a non-whitespace
/// character for CJK. `char_start..char_end` indexes `full_text` chars.
#[derive(Debug, Clone)]
struct RefUnit {
    line_index: usize,
    text: String,
    space_before: bool,
    char_start: usize,
    char_end: usize,
}

/// Turn reference lyric lines into one alignment string plus timed units and
/// normalized line texts. Whitespace-only lines are skipped.
fn build_reference_units(lines: &[String], no_space: bool) -> (String, Vec<RefUnit>, Vec<String>) {
    let mut text = String::new();
    let mut char_count = 0usize;
    let mut units: Vec<RefUnit> = Vec::new();
    let mut line_texts: Vec<String> = Vec::new();
    for raw in lines {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let line_index = line_texts.len();
        let first_unit = units.len();
        let mut rendered = String::new();
        if no_space {
            let mut pending_space = false;
            for ch in line.chars() {
                if ch.is_whitespace() {
                    if !rendered.is_empty() {
                        pending_space = true;
                    }
                    continue;
                }
                let space_before = pending_space;
                pending_space = false;
                if space_before {
                    rendered.push(' ');
                }
                rendered.push(ch);
                let start = char_count;
                text.push(ch);
                char_count += 1;
                units.push(RefUnit {
                    line_index,
                    text: ch.to_string(),
                    space_before,
                    char_start: start,
                    char_end: char_count,
                });
            }
        } else {
            let mut first_word = true;
            for word in line.split_whitespace() {
                if !text.is_empty() {
                    text.push(' ');
                    char_count += 1;
                }
                if !first_word {
                    rendered.push(' ');
                }
                first_word = false;
                rendered.push_str(word);
                let start = char_count;
                text.push_str(word);
                char_count += word.chars().count();
                units.push(RefUnit {
                    line_index,
                    text: word.to_string(),
                    space_before: start > 0,
                    char_start: start,
                    char_end: char_count,
                });
            }
        }
        if units.len() > first_unit {
            line_texts.push(rendered);
        }
    }
    (text, units, line_texts)
}

#[derive(Debug, Clone, Copy)]
struct WordAlign {
    start_s: f64,
    end_s: f64,
    score: f32,
}

/// Process-wide loaded wav2vec2 alignment models. Keyed by language + ONNX path
/// + requested device/cache, shared across all [`Wav2Vec2Aligner`] instances.
fn global_model_cache() -> &'static Mutex<HashMap<String, Arc<LoadedModel>>> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<String, Arc<LoadedModel>>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn global_model_load_lock() -> &'static Mutex<()> {
    static LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Drop all process-wide cached wav2vec2 alignment models (existing aligners keep
/// their loaded model Arcs; new lookups will reload from disk).
pub fn clear_wav2vec2_model_cache() {
    if let Ok(mut guard) = global_model_cache().lock() {
        guard.clear();
    }
}

/// wav2vec2 CTC forced aligner. Models are loaded lazily per language on first use
/// and cached process-wide (shared by all aligner instances in the process).
pub struct Wav2Vec2Aligner {
    config: Wav2Vec2AlignConfig,
}

impl std::fmt::Debug for Wav2Vec2Aligner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wav2Vec2Aligner")
            .field("config", &self.config)
            .finish()
    }
}

impl Wav2Vec2Aligner {
    pub fn new(config: Wav2Vec2AlignConfig) -> Result<Self> {
        if config.pad_left_s < 0.0 || config.pad_right_s < 0.0 {
            return Err(Error::Config("alignment padding must be >= 0".into()));
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &Wav2Vec2AlignConfig {
        &self.config
    }

    fn model_for(&self, language: &str) -> Result<Arc<LoadedModel>> {
        let lang = normalize_language_code(Some(language))
            .ok_or_else(|| Error::Alignment("cannot align without a language code".into()))?;
        let (model_path, meta_path) = if let Some(path) = &self.config.model_path {
            let direct_meta = path.with_extension("json");
            let meta = if direct_meta.is_file() {
                direct_meta
            } else if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                // Allow `--align-model wav2vec2_en.int8.xml` next to the base
                // `wav2vec2_en.json` metadata without duplicating the sidecar.
                match stem.strip_suffix(".int8") {
                    Some(base) => {
                        let alt = path.with_file_name(format!("{base}.json"));
                        if alt.is_file() { alt } else { direct_meta }
                    }
                    None => direct_meta,
                }
            } else {
                direct_meta
            };
            (path.clone(), meta)
        } else {
            let base_json = self.config.model_dir.join(format!("wav2vec2_{lang}.json"));
            let int8_xml = self
                .config
                .model_dir
                .join(format!("wav2vec2_{lang}.int8.xml"));
            let int8_bin = int8_xml.with_extension("bin");
            let int8_json = self
                .config
                .model_dir
                .join(format!("wav2vec2_{lang}.int8.json"));
            let int8_meta = if int8_json.is_file() {
                int8_json
            } else {
                base_json.clone()
            };
            let int8_ready = int8_xml.is_file() && int8_bin.is_file() && int8_meta.is_file();
            match self.config.quantization {
                AlignQuantization::Int8 if !int8_ready => {
                    return Err(Error::Alignment(format!(
                        "int8 wav2vec2 alignment model not found at {}; run rust/scripts/quantize_align_models.py --langs {lang} --align-dir {} (or use --align-quantized fp32/auto)",
                        int8_xml.display(),
                        self.config.model_dir.display()
                    )));
                }
                AlignQuantization::Auto | AlignQuantization::Int8 if int8_ready => {
                    (int8_xml, int8_meta)
                }
                _ => (
                    self.config.model_dir.join(format!("wav2vec2_{lang}.onnx")),
                    base_json,
                ),
            }
        };
        let canonical_onnx = model_path
            .canonicalize()
            .unwrap_or_else(|_| model_path.clone());
        let cache_dir_key = self
            .config
            .cache_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_string());
        let key = format!(
            "{lang}|{}|device={:?}|cache={cache_dir_key}",
            canonical_onnx.display(),
            self.config.device
        );
        {
            let guard = global_model_cache()
                .lock()
                .map_err(|_| Error::Alignment("alignment model cache mutex poisoned".into()))?;
            if let Some(model) = guard.get(&key) {
                tracing::info!(
                    language = %lang,
                    model = %model.model_name,
                    model_path = %model.model_path.display(),
                    quantization = %model.quantization,
                    device = %model.device_name,
                    "reused cached wav2vec2 CTC alignment model"
                );
                return Ok(model.clone());
            }
        }
        // Single-flight model loading: serialize slow OpenVINO compiles across
        // threads so concurrent batch workers cannot compile the same 1.3 GB zh
        // model twice, then re-check the process cache.
        let _load_guard = global_model_load_lock()
            .lock()
            .map_err(|_| Error::Alignment("alignment model load lock poisoned".into()))?;
        {
            let guard = global_model_cache()
                .lock()
                .map_err(|_| Error::Alignment("alignment model cache mutex poisoned".into()))?;
            if let Some(model) = guard.get(&key) {
                tracing::info!(
                    language = %lang,
                    model = %model.model_name,
                    model_path = %model.model_path.display(),
                    quantization = %model.quantization,
                    device = %model.device_name,
                    "reused cached wav2vec2 CTC alignment model"
                );
                return Ok(model.clone());
            }
        }
        let model = Arc::new(LoadedModel::load(
            &lang,
            &model_path,
            &meta_path,
            self.config.device,
            self.config.cache_dir.as_ref(),
        )?);
        let mut guard = global_model_cache()
            .lock()
            .map_err(|_| Error::Alignment("alignment model cache mutex poisoned".into()))?;
        let entry = guard.entry(key).or_insert_with(|| model.clone());
        Ok(entry.clone())
    }

    /// Align pre-split reference lines with one global CTC Viterbi pass over
    /// chunked wav2vec2 logits. Unlike ASR-mode alignment this needs no Whisper
    /// timestamps or per-segment windows: chunked logits cover the whole song on
    /// a uniform 20 ms frame grid, so repeated lines are disambiguated by their
    /// order in the reference text.
    fn align_reference_lines(
        &self,
        model: &LoadedModel,
        audio: &[f32],
        lines: &[String],
    ) -> Result<Transcription> {
        let no_space = model.is_no_space();
        let (full_text, units, line_texts) = build_reference_units(lines, no_space);
        if units.is_empty() {
            return Err(Error::Alignment(
                "no non-empty reference lyric lines".into(),
            ));
        }
        let chars: Vec<char> = full_text.chars().collect();
        let (specs, clean_cdx, _wildcard_needed) =
            build_clean_tokens(&chars, &model.vocab, model.blank_id, no_space);
        let compact = CompactTokens::new(&specs);
        let n_tokens = compact.n_tokens();
        let unique_count = compact.unique_count();
        let wildcard_needed = compact.wildcard_needed();
        if n_tokens == 0 {
            return Err(Error::Alignment(
                "reference lyrics contain no alignable characters".into(),
            ));
        }
        let audio_duration = audio.len() as f64 / SAMPLE_RATE as f64;
        if audio.is_empty() || audio_duration <= 0.0 {
            return Err(Error::Alignment(
                "cannot align reference lyrics to empty audio".into(),
            ));
        }
        let t0 = Instant::now();

        // Normalize the whole vocal track once so chunk boundaries do not change
        // the feature statistics (matches transformers' feature extractor).
        let (mean, inv_std) = if model.do_normalize {
            let n = audio.len() as f64;
            let mean = audio.iter().map(|&x| x as f64).sum::<f64>() / n;
            let var = audio
                .iter()
                .map(|&x| {
                    let d = x as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            (mean, 1.0 / (var + 1e-7).sqrt())
        } else {
            (0.0, 1.0)
        };

        let total_frames = audio.len().div_ceil(REFERENCE_FRAME_SAMPLES);
        let mut blank_logp: Vec<f64> = Vec::new();
        let mut token_logp: Vec<f64> = Vec::new();
        let mut core_start = 0usize;
        while core_start < total_frames {
            let core_end = (core_start + REFERENCE_CHUNK_CORE_FRAMES).min(total_frames);
            let slice_start_frame = core_start.saturating_sub(REFERENCE_CHUNK_CONTEXT_FRAMES);
            let slice_end_frame = (core_end + REFERENCE_CHUNK_CONTEXT_FRAMES).min(total_frames);
            let a0 = slice_start_frame * REFERENCE_FRAME_SAMPLES;
            let b0 = (slice_end_frame * REFERENCE_FRAME_SAMPLES).min(audio.len());
            if b0 <= a0 {
                break;
            }
            let slice = &audio[a0..b0];
            let input: Vec<f32> = if model.do_normalize {
                slice
                    .iter()
                    .map(|&x| ((x as f64 - mean) * inv_std) as f32)
                    .collect()
            } else {
                slice.to_vec()
            };
            let prev_frames = blank_logp.len();
            model.with_logits(&input, |frames, vocab_size, logits| {
                for local in 0..frames {
                    let global = slice_start_frame + local;
                    if global < core_start || global >= core_end {
                        continue;
                    }
                    let row = &logits[local * vocab_size..(local + 1) * vocab_size];
                    append_frame_compact_logps(
                        row,
                        &compact.unique,
                        model.blank_id,
                        wildcard_needed,
                        &mut blank_logp,
                        &mut token_logp,
                    );
                }
                Ok(())
            })?;
            if blank_logp.len() == prev_frames {
                tracing::warn!(
                    core_start,
                    core_end,
                    "reference alignment chunk produced no frames"
                );
                break;
            }
            core_start = core_end;
        }
        let frames = blank_logp.len();
        if frames == 0 {
            return Err(Error::Alignment(
                "wav2vec2 produced no frames for reference alignment".into(),
            ));
        }
        let spans = viterbi_token_spans(&blank_logp, &token_logp, &compact.columns, unique_count)
            .map_err(Error::Alignment)?;
        let mut char_aligns: Vec<Option<CharAlign>> = vec![None; chars.len()];
        for (k, &cdx) in clean_cdx.iter().enumerate() {
            let span = spans[k];
            char_aligns[cdx] = Some(CharAlign {
                start_s: span.start_frame as f64 * REFERENCE_FRAME_S,
                end_s: span.end_frame as f64 * REFERENCE_FRAME_S,
                score: span.score,
            });
        }

        let mut words: Vec<TimedWord> = Vec::with_capacity(units.len());
        for unit in &units {
            let mut start = f64::INFINITY;
            let mut end = f64::NEG_INFINITY;
            let mut score_sum = 0.0f32;
            let mut count = 0usize;
            let range_end = unit.char_end.min(char_aligns.len());
            let range_start = unit.char_start.min(range_end);
            for c in char_aligns[range_start..range_end].iter().flatten() {
                start = start.min(c.start_s);
                end = end.max(c.end_s);
                score_sum += c.score;
                count += 1;
            }
            let (s, e, confidence) = if count > 0 && start.is_finite() && end.is_finite() {
                (
                    start,
                    end.max(start + 0.01),
                    Some((score_sum / count as f32).clamp(0.0, 1.0)),
                )
            } else {
                let fallback = words.last().map(|w: &TimedWord| w.end_s).unwrap_or(0.0);
                (fallback, fallback + 0.05, None)
            };
            words.push(TimedWord {
                text: unit.text.clone(),
                start_s: s,
                end_s: e,
                confidence,
                space_before: unit.space_before,
                word_start: true,
                segment_index: Some(unit.line_index),
            });
        }
        let mut prev = -1.0f64;
        for w in &mut words {
            let mut s = w.start_s.clamp(0.0, audio_duration);
            if s <= prev {
                s = prev + 0.01;
            }
            w.start_s = s;
            prev = s;
            w.end_s = w.end_s.max(s + 0.01).min(audio_duration.max(s + 0.01));
        }

        let mut segments: Vec<TranscriptSegment> = Vec::with_capacity(line_texts.len());
        for (li, text) in line_texts.iter().enumerate() {
            let mut first = f64::INFINITY;
            let mut last = f64::NEG_INFINITY;
            for w in words.iter().filter(|w| w.segment_index == Some(li)) {
                first = first.min(w.start_s);
                last = last.max(w.end_s);
            }
            if first.is_finite() {
                let end = last.max(first + 0.05).min(audio_duration.max(first + 0.05));
                segments.push(TranscriptSegment {
                    start_s: first,
                    end_s: end,
                    text: text.clone(),
                });
            }
        }
        let aligned_chars = char_aligns.iter().filter(|c| c.is_some()).count();
        let elapsed = t0.elapsed().as_secs_f64();
        tracing::info!(
            language = model.language.as_str(),
            model = model.model_name.as_str(),
            device = model.device_name.as_str(),
            lines = line_texts.len(),
            tokens = n_tokens,
            unique_tokens = compact.unique_count(),
            frames,
            chars_aligned = aligned_chars,
            chars_total = chars.len(),
            elapsed_s = format!("{elapsed:.2}"),
            "wav2vec2 reference lyrics alignment finished"
        );
        Ok(Transcription {
            text: line_texts.join("\n"),
            language: Some(model.language.clone()),
            segments,
            words,
            duration_s: audio_duration,
        })
    }
}

impl LyricAligner for Wav2Vec2Aligner {
    fn align(
        &self,
        audio_16k_mono: &[f32],
        mut transcription: Transcription,
    ) -> Result<Transcription> {
        if transcription.words.is_empty() {
            return Ok(transcription);
        }
        let requested_lang = self
            .config
            .language
            .clone()
            .or_else(|| transcription.language.clone())
            .ok_or_else(|| {
                Error::Alignment(
                    "forced alignment needs a language (set --language or let Whisper detect it)"
                        .into(),
                )
            })?;
        let model = self.model_for(&requested_lang)?;
        let t0 = Instant::now();
        let audio_duration = audio_16k_mono.len() as f64 / SAMPLE_RATE as f64;
        if audio_duration <= 0.0 {
            return Ok(transcription);
        }

        let n_words = transcription.words.len();
        let orig: Vec<(f64, f64)> = transcription
            .words
            .iter()
            .map(|w| (w.start_s, w.end_s))
            .collect();

        // Group word indices by their source segment. Custom transcriptions without
        // segment indices fall back to assigning each word to the segment whose time
        // span contains the word midpoint.
        #[derive(Clone, Copy)]
        struct Group {
            start_s: f64,
            end_s: f64,
        }
        let mut groups: Vec<(Group, Vec<usize>)> = Vec::new();
        if !transcription.segments.is_empty() {
            for (si, seg) in transcription.segments.iter().enumerate() {
                groups.push((
                    Group {
                        start_s: seg.start_s,
                        end_s: seg.end_s,
                    },
                    Vec::new(),
                ));
                let _ = si;
            }
            for (wi, w) in transcription.words.iter().enumerate() {
                let mut target: Option<usize> = None;
                if let Some(si) = w.segment_index {
                    if si < groups.len() {
                        target = Some(si);
                    }
                }
                if target.is_none() {
                    let mid = 0.5 * (w.start_s + w.end_s);
                    target = transcription
                        .segments
                        .iter()
                        .position(|s| mid >= s.start_s - 0.05 && mid <= s.end_s + 0.05);
                }
                if let Some(si) = target {
                    groups[si].1.push(wi);
                }
            }
            // If no word had usable segment info (custom transcriber with segments
            // but no indices and non-overlapping timestamps), align all words as one group.
            if groups.iter().all(|(_, ws)| ws.is_empty()) {
                let first = orig.iter().map(|(s, _)| *s).fold(f64::INFINITY, f64::min);
                let last = orig
                    .iter()
                    .map(|(_, e)| *e)
                    .fold(f64::NEG_INFINITY, f64::max);
                groups.clear();
                groups.push((
                    Group {
                        start_s: first,
                        end_s: last,
                    },
                    (0..n_words).collect(),
                ));
            }
        } else {
            let first = orig.iter().map(|(s, _)| *s).fold(f64::INFINITY, f64::min);
            let last = orig
                .iter()
                .map(|(_, e)| *e)
                .fold(f64::NEG_INFINITY, f64::max);
            groups.push((
                Group {
                    start_s: first,
                    end_s: last,
                },
                (0..n_words).collect(),
            ));
        }

        let no_space = model.is_no_space();
        let mut alignments: Vec<Option<WordAlign>> = vec![None; n_words];
        let mut segments_aligned = 0usize;
        let mut failed_groups = 0usize;
        let mut chars_total = 0usize;
        let mut chars_aligned = 0usize;

        for (group_idx, (group, word_indices)) in groups.iter().enumerate() {
            if word_indices.is_empty() {
                continue;
            }
            let seg_start = group.start_s.max(0.0);
            let seg_end = group.end_s.max(seg_start).min(audio_duration);
            // Start the window from the first word's DTW onset rather than the
            // Whisper segment start: whisper.cpp segment starts can precede the
            // actual phrase by a second or more (e.g. a segment labelled with a
            // repeated "说" whose real onset is after a pause). Including that
            // earlier audio would let the aligner match the first text token to
            // the previous phrase's identical word.
            let first_idx = word_indices[0];
            let first_word_start = orig[first_idx].0;
            let mut win_start = (first_word_start - self.config.pad_left_s).max(0.0);
            if first_idx > 0 {
                // Never let the leading context swallow most of the previous word:
                // for spaced languages the previous word can end right before this
                // segment's first word, and including its audio lets the aligner
                // match the first text token to the previous word's sound (e.g.
                // "here" before "You're"). The previous DTW end is only a rough
                // estimate, so keep a 0.35 s overlap margin.
                let prev_end = orig[first_idx - 1].1;
                win_start = win_start.max(prev_end - 0.35).min(first_word_start);
            }
            let win_end = (seg_end + self.config.pad_right_s).min(audio_duration);
            if win_end - win_start < 0.1 {
                continue;
            }

            // Build the segment text and character ranges per word.
            let mut text = String::new();
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(word_indices.len());
            let mut char_count = 0usize;
            for (k, &wi) in word_indices.iter().enumerate() {
                let w = &transcription.words[wi];
                if !no_space {
                    if k > 0 {
                        text.push(' ');
                        char_count += 1;
                    }
                } else if w.space_before && !text.is_empty() && !text.ends_with(' ') {
                    text.push(' ');
                    char_count += 1;
                }
                let start_char = char_count;
                text.push_str(&w.text);
                char_count += w.text.chars().count();
                ranges.push((start_char, char_count));
            }
            if text.trim().is_empty() {
                continue;
            }

            let a0 = (win_start * SAMPLE_RATE as f64).round() as usize;
            let b0 = ((win_end * SAMPLE_RATE as f64).round() as usize).min(audio_16k_mono.len());
            if b0 <= a0 {
                continue;
            }
            let waveform = &audio_16k_mono[a0..b0];
            // Keep window bounds consistent with the exact samples fed to the model.
            let actual_start = a0 as f64 / SAMPLE_RATE as f64;
            tracing::debug!(
                group = group_idx,
                window_start_s = format!("{actual_start:.2}"),
                window_end_s = format!("{:.2}", actual_start + waveform.len() as f64 / SAMPLE_RATE as f64),
                words = word_indices.len(),
                text = %text,
                "aligning transcription group"
            );
            let chars = match model.align_window(waveform, actual_start, &text) {
                Ok(chars) => chars,
                Err(err) => {
                    failed_groups += 1;
                    tracing::warn!(
                        group = group_idx,
                        error = %err,
                        "skipping this segment for forced alignment; keeping its Whisper timestamps"
                    );
                    continue;
                }
            };
            if chars.is_empty() {
                continue;
            }
            segments_aligned += 1;
            chars_total += chars.len();
            chars_aligned += chars.iter().filter(|c| c.is_some()).count();

            for (k, &wi) in word_indices.iter().enumerate() {
                let (a, b) = ranges[k];
                let mut start = f64::INFINITY;
                let mut end = f64::NEG_INFINITY;
                let mut score_sum = 0.0f32;
                let mut count = 0usize;
                for c in chars.iter().take(b.min(chars.len())).skip(a).flatten() {
                    start = start.min(c.start_s);
                    end = end.max(c.end_s);
                    score_sum += c.score;
                    count += 1;
                }
                if count > 0 && start.is_finite() && end.is_finite() {
                    alignments[wi] = Some(WordAlign {
                        start_s: start.max(0.0),
                        end_s: end.max(start + 0.01),
                        score: score_sum / count as f32,
                    });
                }
            }
        }

        // Assemble final timings: CTC starts, legato-aware ends.
        let mut new_starts = vec![0.0f64; n_words];
        let mut prev = -1.0f64;
        for i in 0..n_words {
            let mut s = alignments[i].map(|a| a.start_s).unwrap_or(orig[i].0);
            s = s.clamp(0.0, audio_duration);
            if s <= prev {
                s = prev + 0.01;
            }
            new_starts[i] = s;
            prev = s;
        }
        let mut new_ends = vec![0.0f64; n_words];
        for i in 0..n_words {
            let s = new_starts[i];
            let delta = s - orig[i].0;
            let ctc_end = alignments[i]
                .map(|a| a.end_s)
                .unwrap_or(orig[i].1 + delta)
                .max(s + 0.02);
            let next_start = new_starts.get(i + 1).copied();
            let orig_gap = if i + 1 < n_words {
                orig[i + 1].0 - orig[i].1
            } else {
                f64::INFINITY
            };
            let e = if let Some(ns) = next_start {
                if orig_gap <= LEGATO_GAP_S && ns > s {
                    ns
                } else {
                    (ctc_end.max(orig[i].1 + delta).max(s + 0.02)).min(ns)
                }
            } else {
                ctc_end.max(orig[i].1 + delta).max(s + 0.02)
            };
            new_ends[i] = e.max(s + 0.01).min(audio_duration);
        }

        let mut words_aligned = 0usize;
        let mut score_sum = 0.0f64;
        for i in 0..n_words {
            let w = &mut transcription.words[i];
            w.start_s = new_starts[i];
            w.end_s = new_ends[i];
            if let Some(a) = alignments[i] {
                words_aligned += 1;
                score_sum += a.score.clamp(0.0, 1.0) as f64;
                if w.confidence.is_none() {
                    w.confidence = Some(a.score.clamp(0.0, 1.0));
                }
            }
        }
        // Keep segment boundaries roughly consistent with the aligned words that belong to them.
        for (si, seg) in transcription.segments.iter_mut().enumerate() {
            let mut first = f64::INFINITY;
            let mut last = f64::NEG_INFINITY;
            for w in &transcription.words {
                if w.segment_index == Some(si) {
                    first = first.min(w.start_s);
                    last = last.max(w.end_s);
                }
            }
            if first.is_finite() && last.is_finite() {
                seg.start_s = first;
                seg.end_s = last;
            }
        }
        let avg_score = if words_aligned > 0 {
            score_sum / words_aligned as f64
        } else {
            0.0
        };
        // tokens_total is tracked separately for logging clarity.
        let elapsed = t0.elapsed().as_secs_f64();
        tracing::info!(
            language = model.language.as_str(),
            model = model.model_name.as_str(),
            device = model.device_name.as_str(),
            segments_aligned,
            failed_groups,
            words_aligned,
            words = n_words,
            chars_aligned,
            chars_total,
            avg_score = format!("{avg_score:.3}"),
            elapsed_s = format!("{elapsed:.2}"),
            "wav2vec2 CTC alignment finished"
        );
        if words_aligned == 0 {
            return Err(Error::Alignment(
                "no words could be aligned (check alignment model/text/language)".into(),
            ));
        }
        Ok(transcription)
    }

    fn align_lyrics(
        &self,
        audio_16k_mono: &[f32],
        lines: &[String],
        language: Option<&str>,
    ) -> Result<Transcription> {
        if lines.iter().all(|l| l.trim().is_empty()) {
            return Err(Error::Alignment("no reference lyric lines to align".into()));
        }
        let lang = self
            .config
            .language
            .clone()
            .or_else(|| normalize_language_code(language))
            .or_else(|| detect_language_from_text(&lines.join("\n")))
            .ok_or_else(|| {
                Error::Alignment(
                    "reference lyrics alignment needs a language (pass --language)".into(),
                )
            })?;
        let model = self.model_for(&lang)?;
        self.align_reference_lines(&model, audio_16k_mono, lines)
    }

    fn name(&self) -> &str {
        "wav2vec2"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_vocab() -> HashMap<String, usize> {
        // 0 = blank, 1 = a, 2 = b, 3 = c, 4 = '|'
        HashMap::from([
            ("<pad>".to_string(), 0),
            ("a".to_string(), 1),
            ("b".to_string(), 2),
            ("c".to_string(), 3),
            ("|".to_string(), 4),
        ])
    }

    /// Build (frames, vocab) logits that strongly emit `pattern` tokens with blanks
    /// between them: e.g. "[a, b]" -> frames where token emission is near-certain.
    fn toy_logits(vocab_size: usize, pattern: &[Option<usize>], blank: usize) -> Vec<f32> {
        let mut logits = vec![0.0f32; pattern.len() * vocab_size];
        for (t, slot) in pattern.iter().enumerate() {
            let hot = slot.unwrap_or(blank);
            logits[t * vocab_size + hot] = 20.0;
        }
        logits
    }

    #[test]
    fn ctc_aligns_simple_tokens_and_spaces() {
        let vocab = toy_vocab();
        // Frames: blank, a, blank, b, blank, |, blank, c, blank
        let pattern = [
            Some(0),
            Some(1),
            Some(0),
            Some(2),
            Some(0),
            Some(4),
            Some(0),
            Some(3),
            Some(0),
        ];
        let logits = toy_logits(5, &pattern, 0);
        let chars = ctc_align_logits(
            &logits,
            pattern.len(),
            5,
            &vocab,
            0,
            "ab c",
            false,
            10.0,
            0.9,
        )
        .unwrap();
        assert_eq!(chars.len(), 4);
        let a = chars[0].unwrap();
        let b = chars[1].unwrap();
        let c = chars[3].unwrap();
        // ratio = 0.9 / 9 = 0.1 s/frame; window starts at 10.0 s.
        assert!((a.start_s - 10.1).abs() < 1e-6, "{a:?}");
        assert!((b.start_s - 10.3).abs() < 1e-6, "{b:?}");
        assert!((c.start_s - 10.7).abs() < 1e-6, "{c:?}");
        assert!(a.score > 0.99);
    }

    #[test]
    fn ctc_handles_unknown_characters_with_wildcard() {
        let vocab = toy_vocab();
        // Emit 'a', 'b', 'c' for text "a?c" where '?' is a wildcard (best non-blank).
        let pattern = [Some(1), Some(0), Some(2), Some(0), Some(3)];
        let logits = toy_logits(5, &pattern, 0);
        let chars =
            ctc_align_logits(&logits, pattern.len(), 5, &vocab, 0, "a?c", false, 0.0, 0.5).unwrap();
        assert_eq!(chars.len(), 3);
        assert!(chars.iter().all(|c| c.is_some()));
        assert!(chars[2].unwrap().score > 0.99);
    }

    #[test]
    fn ctc_no_space_language_skips_spaces_in_text() {
        let vocab = HashMap::from([
            ("<pad>".to_string(), 0),
            ("a".to_string(), 1),
            ("b".to_string(), 2),
            ("|".to_string(), 3),
        ]);
        let pattern = [Some(0), Some(1), Some(0), Some(2), Some(0)];
        let logits = toy_logits(4, &pattern, 0);
        // "a b" with no_space=true: space ignored, 2 chars aligned.
        let chars =
            ctc_align_logits(&logits, pattern.len(), 4, &vocab, 0, "a b", true, 0.0, 0.5).unwrap();
        assert_eq!(chars.len(), 3);
        assert!(chars[0].is_some() && chars[1].is_none() && chars[2].is_some());
    }

    #[test]
    fn reference_units_keep_line_boundaries_for_spaced_and_cjk_text() {
        let en_lines = vec!["Hello world".to_string(), "  Second   line. ".to_string()];
        let (text, units, line_texts) = build_reference_units(&en_lines, false);
        assert_eq!(text, "Hello world Second line.");
        assert_eq!(line_texts, vec!["Hello world", "Second line."]);
        assert_eq!(units.len(), 4);
        assert_eq!(
            (units[0].char_start, units[0].char_end),
            (0, "Hello".chars().count())
        );
        let second_word_start = "Hello ".chars().count();
        assert_eq!(
            (units[1].char_start, units[1].char_end),
            (
                second_word_start,
                second_word_start + "world".chars().count()
            )
        );
        assert_eq!(units[2].line_index, 1);
        assert_eq!(units[2].text, "Second");

        let zh_lines = vec![
            "春风吹过山 晨光照窗台".to_string(),
            "远方灯火明".to_string(),
        ];
        let (text, units, line_texts) = build_reference_units(&zh_lines, true);
        assert_eq!(text, "春风吹过山晨光照窗台远方灯火明");
        assert!(!text.contains(' '));
        assert_eq!(line_texts, zh_lines);
        assert_eq!(units.len(), 10 + 5);
        let hou = units.iter().find(|u| u.text == "晨").unwrap();
        assert!(hou.space_before);
        assert_eq!(hou.line_index, 0);
        assert_eq!(hou.char_start, 5);
        let last_line_first = units.iter().find(|u| u.text == "远").unwrap();
        assert_eq!(last_line_first.line_index, 1);
        assert!(!last_line_first.space_before);
    }

    #[test]
    fn compact_tokens_deduplicate_unique_columns() {
        let specs = [
            TokenSpec::Id(1),
            TokenSpec::Id(2),
            TokenSpec::Id(1),
            TokenSpec::Wildcard,
            TokenSpec::Wildcard,
        ];
        let compact = CompactTokens::new(&specs);
        assert_eq!(compact.n_tokens(), 5);
        assert_eq!(compact.unique_count(), 3);
        assert_eq!(compact.columns, vec![0, 1, 0, 2, 2]);
        assert!(compact.wildcard_needed());
        let ids_only = CompactTokens::new(&[TokenSpec::Id(3), TokenSpec::Id(3)]);
        assert_eq!(ids_only.unique_count(), 1);
        assert!(!ids_only.wildcard_needed());
    }

    #[test]
    fn ctc_compact_storage_handles_repeated_tokens() {
        let vocab = toy_vocab();
        let text = "ab".repeat(20);
        let mut pattern = Vec::new();
        for i in 0..40 {
            pattern.push(Some(if i % 2 == 0 { 1 } else { 2 }));
            pattern.push(Some(0));
        }
        let logits = toy_logits(5, &pattern, 0);
        let chars =
            ctc_align_logits(&logits, pattern.len(), 5, &vocab, 0, &text, false, 0.0, 1.0).unwrap();
        assert_eq!(chars.len(), 40);
        assert!(chars.iter().all(|c| c.is_some()));
        let first = chars[0].unwrap();
        let second = chars[1].unwrap();
        assert!(second.start_s > first.start_s);
        assert!(first.score > 0.99);
    }

    #[test]
    fn ctc_rejects_too_many_tokens() {
        let vocab = toy_vocab();
        let pattern = [Some(1)];
        let logits = toy_logits(5, &pattern, 0);
        let err = ctc_align_logits(&logits, 1, 5, &vocab, 0, "abc", false, 0.0, 0.1).unwrap_err();
        assert!(err.contains("alignable characters"), "{err}");
    }

    #[test]
    fn align_quantization_parse_and_default() {
        assert_eq!(
            Wav2Vec2AlignConfig::default().quantization,
            AlignQuantization::Auto
        );
        assert_eq!(
            AlignQuantization::parse("auto").unwrap(),
            AlignQuantization::Auto
        );
        assert_eq!(
            AlignQuantization::parse("int8").unwrap(),
            AlignQuantization::Int8
        );
        assert_eq!(
            AlignQuantization::parse("quantized").unwrap(),
            AlignQuantization::Int8
        );
        assert_eq!(
            AlignQuantization::parse("fp32").unwrap(),
            AlignQuantization::Fp32
        );
        assert_eq!(
            AlignQuantization::parse("off").unwrap(),
            AlignQuantization::Fp32
        );
        assert!(AlignQuantization::parse("int4").is_err());
    }
}
