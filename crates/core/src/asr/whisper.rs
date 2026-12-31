// SPDX-License-Identifier: MIT OR Apache-2.0
//! whisper.cpp backend through `whisper-rs`.
//!
//! * DTW cross-attention token timestamps (`DtwParameters` + `t_dtw`) are used by
//!   default for the `large-v3-turbo` model, giving word/character onset times
//!   close to faster-whisper's word timestamps (and far better than contiguous
//!   `t0/t1` token timestamps).
//! * Byte-level tokens are reassembled into valid UTF-8 before grouping into
//!   English words or Chinese/Japanese characters.
//! * Timestamps from whisper.cpp are centiseconds (10 ms units).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperState,
};

use crate::asr::Transcriber;
use crate::audio::AudioBuffer;
use crate::error::{Error, Result};
use crate::lang::{is_cjk, normalize_language_code};
use crate::model::{TimedWord, TranscriptSegment, Transcription};
use crate::paths::default_whisper_model_path;

/// DTW alignment-head preset matching the loaded GGML model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtwPreset {
    Auto,
    Tiny,
    TinyEn,
    Base,
    BaseEn,
    Small,
    SmallEn,
    Medium,
    MediumEn,
    LargeV1,
    LargeV2,
    LargeV3,
    LargeV3Turbo,
}

impl DtwPreset {
    pub fn parse(value: &str) -> Result<Self> {
        match value
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', '.'], " ")
            .as_str()
        {
            "auto" => Ok(Self::Auto),
            "tiny" => Ok(Self::Tiny),
            "tiny en" | "tinyen" => Ok(Self::TinyEn),
            "base" => Ok(Self::Base),
            "base en" | "baseen" => Ok(Self::BaseEn),
            "small" => Ok(Self::Small),
            "small en" | "smallen" => Ok(Self::SmallEn),
            "medium" => Ok(Self::Medium),
            "medium en" | "mediumen" => Ok(Self::MediumEn),
            "large v1" | "largev1" => Ok(Self::LargeV1),
            "large v2" | "largev2" => Ok(Self::LargeV2),
            "large v3" | "largev3" => Ok(Self::LargeV3),
            "large v3 turbo" | "largev3turbo" | "turbo" => Ok(Self::LargeV3Turbo),
            other => Err(Error::Config(format!(
                "unknown DTW preset {other:?}; use auto, large-v3-turbo, large-v3, small, base, tiny, ..."
            ))),
        }
    }

    fn resolve(self, model_path: &std::path::Path) -> DtwModelPreset {
        match self {
            Self::Auto => {
                let name = model_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if name.contains("turbo") {
                    DtwModelPreset::LargeV3Turbo
                } else if name.contains("large-v3") || name.contains("large_v3") {
                    DtwModelPreset::LargeV3
                } else if name.contains("large-v2") {
                    DtwModelPreset::LargeV2
                } else if name.contains("large-v1") || name.contains("large") {
                    DtwModelPreset::LargeV1
                } else if name.contains("medium.en") {
                    DtwModelPreset::MediumEn
                } else if name.contains("medium") {
                    DtwModelPreset::Medium
                } else if name.contains("small.en") {
                    DtwModelPreset::SmallEn
                } else if name.contains("small") {
                    DtwModelPreset::Small
                } else if name.contains("base.en") {
                    DtwModelPreset::BaseEn
                } else if name.contains("base") {
                    DtwModelPreset::Base
                } else if name.contains("tiny.en") {
                    DtwModelPreset::TinyEn
                } else {
                    DtwModelPreset::Tiny
                }
            }
            Self::Tiny => DtwModelPreset::Tiny,
            Self::TinyEn => DtwModelPreset::TinyEn,
            Self::Base => DtwModelPreset::Base,
            Self::BaseEn => DtwModelPreset::BaseEn,
            Self::Small => DtwModelPreset::Small,
            Self::SmallEn => DtwModelPreset::SmallEn,
            Self::Medium => DtwModelPreset::Medium,
            Self::MediumEn => DtwModelPreset::MediumEn,
            Self::LargeV1 => DtwModelPreset::LargeV1,
            Self::LargeV2 => DtwModelPreset::LargeV2,
            Self::LargeV3 => DtwModelPreset::LargeV3,
            Self::LargeV3Turbo => DtwModelPreset::LargeV3Turbo,
        }
    }
}

/// whisper.cpp compute device selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WhisperDevice {
    /// Prefer GPU when the binary was built with a GPU backend (Vulkan / Intel
    /// SYCL) and a device is usable; silently fall back to CPU otherwise.
    #[default]
    Auto,
    /// Force CPU inference (`use_gpu = false`).
    Cpu,
    /// Require GPU inference. Errors if the binary has no GPU backend or no
    /// matching GPU device is visible.
    Gpu,
}

impl WhisperDevice {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" | "vulkan" | "sycl" => Ok(Self::Gpu),
            other => Err(Error::Config(format!(
                "unknown whisper device {other:?}; use auto, cpu or gpu"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

/// A GPU visible to the compiled whisper.cpp backend (currently enumerated for
/// Vulkan; Intel SYCL has no enumeration helper in `whisper-rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperGpuDevice {
    pub id: i32,
    pub name: String,
    pub free_bytes: usize,
    pub total_bytes: usize,
}

/// Runtime backend/device information resolved when the model is loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperRuntimeInfo {
    pub requested_device: WhisperDevice,
    /// `"vulkan"`, `"intel-sycl"` or `"cpu"`.
    pub backend: &'static str,
    pub compiled_gpu_backend: Option<&'static str>,
    pub using_gpu: bool,
    pub gpu_device: Option<i32>,
    pub device_name: Option<String>,
    /// Set when `Auto` requested GPU but loading failed / no device was visible
    /// and CPU was used instead.
    pub fallback_reason: Option<String>,
}

impl WhisperRuntimeInfo {
    /// Compact label used in logs and `PipelineStats.transcriber_backend`.
    pub fn device_label(&self) -> String {
        if !self.using_gpu {
            return "cpu".to_string();
        }
        let mut label = self.backend.to_string();
        if let Some(id) = self.gpu_device {
            label.push_str(&format!(":{id}"));
        }
        if let Some(name) = &self.device_name {
            label.push(' ');
            label.push_str(name);
        }
        label
    }
}

/// GPU backend compiled into this binary, if any.
///
/// Lower-level backends (CUDA/HIP/Metal) are not exposed by this crate; the
/// workspace features are `vulkan` and `intel-sycl`.
pub fn compiled_gpu_backend() -> Option<&'static str> {
    if cfg!(feature = "vulkan") {
        Some("vulkan")
    } else if cfg!(feature = "intel-sycl") {
        Some("intel-sycl")
    } else {
        None
    }
}

/// Enumerate GPUs visible to the compiled whisper.cpp backend.
///
/// With the `vulkan` feature this calls ggml's Vulkan device enumeration;
/// without it (or with `intel-sycl`, which has no enumeration API in
/// `whisper-rs`) it returns an empty list.
pub fn whisper_gpu_devices() -> Vec<WhisperGpuDevice> {
    #[cfg(feature = "vulkan")]
    {
        whisper_rs::install_logging_hooks();
        whisper_rs::vulkan::list_devices()
            .into_iter()
            .map(|dev| WhisperGpuDevice {
                id: dev.id,
                name: dev.name,
                free_bytes: dev.vram.free,
                total_bytes: dev.vram.total,
            })
            .collect()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Vec::new()
    }
}

/// Value of whisper.cpp's `whisper_print_system_info()` (compiled backends/features).
pub fn whisper_system_info() -> &'static str {
    whisper_rs::install_logging_hooks();
    whisper_rs::print_system_info()
}

/// Configuration for [`WhisperTranscriber`].
#[derive(Debug, Clone)]
pub struct WhisperConfig {
    /// Path to a whisper.cpp GGML/GGUF model.
    pub model_path: PathBuf,
    /// Normalized language code (`en`, `zh`, `ja`, ...) or `None` for auto-detect.
    pub language: Option<String>,
    /// whisper.cpp worker threads.
    pub threads: usize,
    /// Beam size; `1` uses greedy decoding (matches the Python LRC prototype's beam=5? set 5 for parity).
    pub beam_size: usize,
    /// Enable DTW cross-attention token timestamps (recommended; requires matching preset).
    pub use_dtw: bool,
    pub dtw_preset: DtwPreset,
    /// Optional initial prompt (offline only; disabled by default).
    pub initial_prompt: Option<String>,
    pub translate: bool,
    /// Compute device: `Auto` (GPU when compiled and available), `Cpu`, `Gpu`.
    pub device: WhisperDevice,
    /// GPU index when `device` resolves to GPU (0-based, Vulkan/ggml order).
    pub gpu_device: i32,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model_path: default_whisper_model_path(),
            language: None,
            threads: std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(8),
            beam_size: 5,
            use_dtw: true,
            dtw_preset: DtwPreset::Auto,
            initial_prompt: None,
            translate: false,
            device: WhisperDevice::Auto,
            gpu_device: 0,
        }
    }
}

impl WhisperConfig {
    pub fn model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_path = path.into();
        self
    }

    pub fn language(mut self, language: Option<&str>) -> Self {
        self.language = normalize_language_code(language);
        self
    }

    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn beam_size(mut self, beam_size: usize) -> Self {
        self.beam_size = beam_size.max(1);
        self
    }

    pub fn use_dtw(mut self, use_dtw: bool) -> Self {
        self.use_dtw = use_dtw;
        self
    }

    pub fn dtw_preset(mut self, preset: DtwPreset) -> Self {
        self.dtw_preset = preset;
        self
    }

    pub fn initial_prompt(mut self, prompt: Option<String>) -> Self {
        self.initial_prompt = prompt;
        self
    }

    pub fn device(mut self, device: WhisperDevice) -> Self {
        self.device = device;
        self
    }

    pub fn gpu_device(mut self, index: i32) -> Self {
        self.gpu_device = index;
        self
    }
}

#[derive(Debug, Clone)]
struct RawToken {
    bytes: Vec<u8>,
    start_s: f64,
    legacy_duration_s: f64,
    segment_end_s: f64,
    segment_index: usize,
}

#[derive(Debug, Clone)]
struct TimedChar {
    ch: char,
    start_s: f64,
    end_s: f64,
    token_start: bool,
    segment_index: usize,
}

/// Loaded whisper.cpp context plus resolved runtime info, shared process-wide.
struct CachedWhisper {
    context: Arc<WhisperContext>,
    runtime: WhisperRuntimeInfo,
    dtw_active: bool,
}

fn whisper_context_cache() -> &'static Mutex<HashMap<String, Arc<CachedWhisper>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<CachedWhisper>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn whisper_load_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Drop all process-wide cached whisper.cpp contexts (existing transcribers keep
/// their loaded context Arcs; new constructions will reload from disk).
pub fn clear_whisper_model_cache() {
    if let Ok(mut guard) = whisper_context_cache().lock() {
        guard.clear();
    }
}

/// Offline whisper.cpp transcriber.
pub struct WhisperTranscriber {
    context: Arc<WhisperContext>,
    config: WhisperConfig,
    load_s: f64,
    dtw_active: bool,
    runtime: WhisperRuntimeInfo,
    /// whisper.cpp states share one context; serialize decode calls so concurrent
    /// batch workers cannot run states on the same context simultaneously.
    run_lock: Mutex<()>,
}

impl std::fmt::Debug for WhisperTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperTranscriber")
            .field("model_path", &self.config.model_path)
            .field("language", &self.config.language)
            .field("beam_size", &self.config.beam_size)
            .field("threads", &self.config.threads)
            .field("use_dtw", &self.dtw_active)
            .field("runtime", &self.runtime)
            .finish()
    }
}

impl WhisperTranscriber {
    pub fn new(config: WhisperConfig) -> Result<Self> {
        if !config.model_path.is_file() {
            return Err(Error::Model(format!(
                "whisper.cpp model not found at {}; download e.g. \
                 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin \
                 or pass --whisper-model",
                config.model_path.display()
            )));
        }
        if config.gpu_device < 0 {
            return Err(Error::Config("whisper gpu_device must be >= 0".into()));
        }
        // Route whisper.cpp / ggml stderr chatter through the logging framework (silenced by default).
        whisper_rs::install_logging_hooks();
        let path = config
            .model_path
            .to_str()
            .ok_or_else(|| Error::Config("whisper model path is not valid UTF-8".into()))?;
        let dtw_active = config.use_dtw;
        let compiled_gpu = compiled_gpu_backend();
        let canonical_model = config
            .model_path
            .canonicalize()
            .unwrap_or_else(|_| config.model_path.clone());
        let cache_key = format!(
            "{}|dtw={dtw_active}|preset={:?}|device={:?}|gpu={}|backend={:?}",
            canonical_model.display(),
            config.dtw_preset,
            config.device,
            config.gpu_device,
            compiled_gpu
        );
        {
            let guard = whisper_context_cache()
                .lock()
                .map_err(|_| Error::Model("whisper model cache mutex poisoned".into()))?;
            if let Some(cached) = guard.get(&cache_key) {
                tracing::info!(
                    model = %config.model_path.display(),
                    load_s = "0.00",
                    dtw = cached.dtw_active,
                    requested_device = config.device.as_str(),
                    backend = cached.runtime.backend,
                    gpu_device = cached.runtime.gpu_device,
                    device = cached.runtime.device_name.as_deref().unwrap_or("-"),
                    fallback = cached.runtime.fallback_reason.as_deref().unwrap_or("-"),
                    "reused cached whisper.cpp model"
                );
                return Ok(Self {
                    context: cached.context.clone(),
                    config,
                    load_s: 0.0,
                    dtw_active: cached.dtw_active,
                    runtime: cached.runtime.clone(),
                    run_lock: Mutex::new(()),
                });
            }
        }
        // Single-flight load: serialize slow model loads / GPU init across
        // concurrent batch workers and re-check the cache after acquiring the lock.
        let _load_guard = whisper_load_lock()
            .lock()
            .map_err(|_| Error::Model("whisper model load lock poisoned".into()))?;
        {
            let guard = whisper_context_cache()
                .lock()
                .map_err(|_| Error::Model("whisper model cache mutex poisoned".into()))?;
            if let Some(cached) = guard.get(&cache_key) {
                tracing::info!(
                    model = %config.model_path.display(),
                    load_s = "0.00",
                    dtw = cached.dtw_active,
                    requested_device = config.device.as_str(),
                    backend = cached.runtime.backend,
                    gpu_device = cached.runtime.gpu_device,
                    device = cached.runtime.device_name.as_deref().unwrap_or("-"),
                    fallback = cached.runtime.fallback_reason.as_deref().unwrap_or("-"),
                    "reused cached whisper.cpp model"
                );
                return Ok(Self {
                    context: cached.context.clone(),
                    config,
                    load_s: 0.0,
                    dtw_active: cached.dtw_active,
                    runtime: cached.runtime.clone(),
                    run_lock: Mutex::new(()),
                });
            }
        }
        let visible_devices = if compiled_gpu == Some("vulkan") {
            whisper_gpu_devices()
        } else {
            Vec::new()
        };
        let mut fallback_reason: Option<String> = None;
        let mut use_gpu = match config.device {
            WhisperDevice::Cpu => false,
            WhisperDevice::Gpu => {
                let backend = compiled_gpu.ok_or_else(|| {
                    Error::Config(
                        "whisper GPU requested but this binary was built without a whisper.cpp GPU backend; rebuild with `--features vulkan` (or `--features intel-sycl`) or use --whisper-device cpu/auto".into(),
                    )
                })?;
                if backend == "vulkan" && visible_devices.is_empty() {
                    return Err(Error::Config(
                        "whisper GPU requested but no Vulkan device is visible".into(),
                    ));
                }
                if backend == "vulkan" && !visible_devices.iter().any(|d| d.id == config.gpu_device)
                {
                    return Err(Error::Config(format!(
                        "whisper GPU device {} not found (visible: {})",
                        config.gpu_device,
                        visible_devices
                            .iter()
                            .map(|d| format!("{}:{}", d.id, d.name))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )));
                }
                true
            }
            WhisperDevice::Auto => match compiled_gpu {
                None => false,
                Some("vulkan") if visible_devices.is_empty() => {
                    let reason = "no Vulkan device visible to whisper.cpp".to_string();
                    tracing::warn!(
                        reason = %reason,
                        "whisper.cpp GPU backend compiled but unavailable; falling back to CPU"
                    );
                    fallback_reason = Some(reason);
                    false
                }
                Some("vulkan") if !visible_devices.iter().any(|d| d.id == config.gpu_device) => {
                    return Err(Error::Config(format!(
                        "whisper GPU device {} not found (visible: {})",
                        config.gpu_device,
                        visible_devices
                            .iter()
                            .map(|d| format!("{}:{}", d.id, d.name))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )));
                }
                Some(_) => true,
            },
        };
        let mut selected_device_name: Option<String> = if use_gpu {
            visible_devices
                .iter()
                .find(|d| d.id == config.gpu_device)
                .map(|d| d.name.clone())
        } else {
            None
        };
        let dtw_preset = config.dtw_preset.resolve(&config.model_path);
        let make_context =
            |use_gpu: bool| -> std::result::Result<WhisperContext, whisper_rs::WhisperError> {
                let mut cparams = WhisperContextParameters::default();
                cparams.use_gpu(use_gpu);
                if use_gpu {
                    cparams.gpu_device(config.gpu_device);
                }
                if dtw_active {
                    cparams.dtw_parameters(DtwParameters {
                        mode: DtwMode::ModelPreset {
                            model_preset: dtw_preset.clone(),
                        },
                        ..DtwParameters::default()
                    });
                }
                WhisperContext::new_with_params(path, cparams)
            };
        let t0 = Instant::now();
        let context = match make_context(use_gpu) {
            Ok(context) => context,
            Err(err) if use_gpu && config.device == WhisperDevice::Auto => {
                let reason = format!("GPU model load failed: {err}");
                tracing::warn!(
                    reason = %reason,
                    "whisper.cpp GPU initialization failed; retrying on CPU"
                );
                fallback_reason = Some(reason);
                use_gpu = false;
                selected_device_name = None;
                make_context(false).map_err(|cpu_err| {
                    Error::Model(format!(
                        "failed to load whisper.cpp model {} on CPU after GPU failure ({err}): {cpu_err}",
                        config.model_path.display()
                    ))
                })?
            }
            Err(err) => {
                return Err(Error::Model(format!(
                    "failed to load whisper.cpp model {} (device={}): {err}",
                    config.model_path.display(),
                    config.device.as_str()
                )));
            }
        };
        let load_s = t0.elapsed().as_secs_f64();
        let active_backend = if use_gpu {
            compiled_gpu.expect("use_gpu implies a compiled GPU backend")
        } else {
            "cpu"
        };
        let runtime = WhisperRuntimeInfo {
            requested_device: config.device,
            backend: active_backend,
            compiled_gpu_backend: compiled_gpu,
            using_gpu: use_gpu,
            gpu_device: use_gpu.then_some(config.gpu_device),
            device_name: selected_device_name,
            fallback_reason,
        };
        tracing::info!(
            model = %config.model_path.display(),
            load_s = format!("{load_s:.2}"),
            dtw = dtw_active,
            requested_device = config.device.as_str(),
            backend = runtime.backend,
            gpu_device = runtime.gpu_device,
            device = runtime.device_name.as_deref().unwrap_or("-"),
            fallback = runtime.fallback_reason.as_deref().unwrap_or("-"),
            "loaded whisper.cpp model"
        );
        let cached = Arc::new(CachedWhisper {
            context: Arc::new(context),
            runtime,
            dtw_active,
        });
        let entry = {
            let mut guard = whisper_context_cache()
                .lock()
                .map_err(|_| Error::Model("whisper model cache mutex poisoned".into()))?;
            guard
                .entry(cache_key)
                .or_insert_with(|| cached.clone())
                .clone()
        };
        Ok(Self {
            context: entry.context.clone(),
            config,
            load_s: if Arc::ptr_eq(&entry, &cached) {
                load_s
            } else {
                0.0
            },
            dtw_active: entry.dtw_active,
            runtime: entry.runtime.clone(),
            run_lock: Mutex::new(()),
        })
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    pub fn config(&self) -> &WhisperConfig {
        &self.config
    }

    pub fn runtime_info(&self) -> &WhisperRuntimeInfo {
        &self.runtime
    }

    pub fn using_gpu(&self) -> bool {
        self.runtime.using_gpu
    }

    fn run(&self, samples_16k: &[f32]) -> Result<Transcription> {
        let _run_guard = self
            .run_lock
            .lock()
            .map_err(|_| Error::Transcription("whisper run lock poisoned".into()))?;
        let t0 = Instant::now();
        let mut state = self
            .context
            .create_state()
            .map_err(|e| Error::Transcription(format!("failed to create whisper state: {e}")))?;

        let mut params = if self.config.beam_size > 1 {
            FullParams::new(SamplingStrategy::BeamSearch {
                beam_size: self.config.beam_size as i32,
                patience: -1.0,
            })
        } else {
            FullParams::new(SamplingStrategy::Greedy { best_of: 1 })
        };
        // With language = None whisper.cpp auto-detects and then continues
        // decoding. Do NOT set `detect_language = true`: in whisper.cpp that
        // flag makes whisper_full return immediately after detection with zero
        // segments (detection-only mode).
        params.set_language(self.config.language.as_deref());
        params.set_detect_language(false);
        params.set_translate(self.config.translate);
        params.set_n_threads(self.config.threads as i32);
        params.set_no_context(true);
        params.set_token_timestamps(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        if let Some(prompt) = &self.config.initial_prompt {
            if !prompt.trim().is_empty() {
                params.set_initial_prompt(prompt);
            }
        }

        state
            .full(params, samples_16k)
            .map_err(|e| Error::Transcription(format!("whisper.cpp decode failed: {e}")))?;

        let language = self.resolve_language(&state);
        let raw = collect_raw_tokens(&state, self.dtw_active);
        let segments = collect_segments(&state);
        let words = build_timed_words(&raw, language.as_deref());
        let text = segments
            .iter()
            .map(|s| s.text.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let duration_s = samples_16k.len() as f64 / 16_000.0;
        let elapsed = t0.elapsed().as_secs_f64();
        tracing::info!(
            seconds = format!("{elapsed:.2}"),
            rtf = format!("{:.3}", elapsed / duration_s.max(1e-9)),
            language = language.as_deref().unwrap_or("?"),
            segments = segments.len(),
            words = words.len(),
            backend = self.runtime.backend,
            "transcribed vocals"
        );
        Ok(Transcription {
            text,
            language,
            segments,
            words,
            duration_s,
        })
    }

    fn resolve_language(&self, state: &WhisperState) -> Option<String> {
        if let Some(lang) = &self.config.language {
            return Some(lang.clone());
        }
        let id = state.full_lang_id_from_state();
        let token = self.context.token_lang(id);
        let raw = self.context.token_to_str(token).ok()?;
        parse_language_token(raw)
    }
}

impl Transcriber for WhisperTranscriber {
    fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription> {
        let prepared = if audio.sample_rate() == 16_000 && audio.channels() == 1 {
            audio.clone()
        } else {
            audio.to_mono_16k()?
        };
        self.run(prepared.plane(0))
    }

    fn name(&self) -> &str {
        "whisper.cpp"
    }

    fn backend_info(&self) -> Option<String> {
        Some(self.runtime.device_label())
    }
}

/// Parse whisper.cpp's language token spelling (`[_LANG_zh]` in current
/// whisper.cpp, `<|zh|>` in older builds) into a normalized language code.
fn parse_language_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix("[_LANG_")
        .and_then(|s| s.strip_suffix(']'))
        .or_else(|| {
            trimmed
                .strip_prefix("<|")
                .and_then(|s| s.strip_suffix("|>"))
        })
        .unwrap_or(trimmed)
        .trim_matches(|c| c == '<' || c == '|' || c == '>' || c == '[' || c == ']' || c == ' ');
    if inner.is_empty() {
        None
    } else {
        normalize_language_code(Some(inner))
    }
}

fn is_special_token(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes.starts_with(b"[_") && bytes.ends_with(b"]")
}

fn collect_segments(state: &WhisperState) -> Vec<TranscriptSegment> {
    let mut segments = Vec::new();
    for seg in state.as_iter() {
        segments.push(TranscriptSegment {
            start_s: seg.start_timestamp() as f64 / 100.0,
            end_s: seg.end_timestamp() as f64 / 100.0,
            text: seg
                .to_str_lossy()
                .map(|s| s.into_owned())
                .unwrap_or_default(),
        });
    }
    segments
}

fn collect_raw_tokens(state: &WhisperState, dtw_active: bool) -> Vec<RawToken> {
    let mut out = Vec::new();
    for (seg_idx, seg) in state.as_iter().enumerate() {
        let seg_end_s = seg.end_timestamp() as f64 / 100.0;
        for ti in 0..seg.n_tokens() {
            let Some(tok) = seg.get_token(ti) else {
                continue;
            };
            let bytes = match tok.to_bytes() {
                Ok(b) => b,
                Err(_) => continue,
            };
            if bytes.is_empty() || is_special_token(bytes) {
                continue;
            }
            let data = tok.token_data();
            let (start_units, end_units) = if dtw_active && data.t_dtw >= 0 {
                (data.t_dtw, data.t_dtw + (data.t1 - data.t0).max(0))
            } else {
                (data.t0, data.t1)
            };
            let start_s = start_units.max(0) as f64 / 100.0;
            let duration = ((end_units - start_units).max(0)) as f64 / 100.0;
            out.push(RawToken {
                bytes: bytes.to_vec(),
                start_s,
                legacy_duration_s: duration,
                segment_end_s: seg_end_s,
                segment_index: seg_idx,
            });
        }
    }
    out
}

/// Reassemble byte-level tokens into timed characters, then into TimedWords.
///
/// Token bytes may split UTF-8 code points (common for Chinese/Japanese in
/// whisper.cpp's GPT-2 byte-level BPE); invalid partial trailing bytes are held
/// over until the next token completes the character.
fn build_timed_words(raw: &[RawToken], language: Option<&str>) -> Vec<TimedWord> {
    let cjk = is_cjk(language);

    // Compute a conservative end time for every token before decoding.
    let end_times: Vec<f64> = (0..raw.len())
        .map(|i| {
            let start = raw[i].start_s;
            let next_start = raw
                .get(i + 1)
                .map(|t| t.start_s)
                .unwrap_or(raw[i].segment_end_s);
            let estimate = start + raw[i].legacy_duration_s.max(0.06);
            let mut end = estimate.min(next_start.max(start + 0.02));
            if end <= start {
                end = start + 0.02;
            }
            end
        })
        .collect();

    let mut chars: Vec<TimedChar> = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut pending_start: Option<f64> = None;

    for (i, tok) in raw.iter().enumerate() {
        let tok_start = tok.start_s;
        let tok_end = end_times[i].max(tok_start + 0.01);
        if pending.is_empty() {
            pending_start = Some(tok_start);
        }
        pending.extend_from_slice(&tok.bytes);
        let mut first_for_token = true;
        loop {
            match std::str::from_utf8(&pending) {
                Ok(text) => {
                    let s = pending_start.unwrap_or(tok_start);
                    push_decoded_chars(
                        text,
                        s,
                        tok_end,
                        first_for_token,
                        tok.segment_index,
                        &mut chars,
                    );
                    pending.clear();
                    pending_start = None;
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let s = pending_start.unwrap_or(tok_start);
                        let prefix = std::str::from_utf8(&pending[..valid]).expect("valid prefix");
                        // Leave part of the interval for the incomplete trailing bytes so
                        // the first character to finish later starts near this token's end.
                        let n_chars = prefix.chars().count().max(1) as f64;
                        let piece_dur = (tok_end - s) / (n_chars + 1.0);
                        let mut cursor = s;
                        let mut first_nonspace = first_for_token;
                        for ch in prefix.chars() {
                            let cs = cursor;
                            let ce = (cursor + piece_dur).min(tok_end);
                            cursor = ce;
                            let token_start = first_nonspace && !ch.is_whitespace();
                            if token_start {
                                first_nonspace = false;
                            }
                            chars.push(TimedChar {
                                ch,
                                start_s: cs,
                                end_s: ce,
                                token_start,
                                segment_index: tok.segment_index,
                            });
                        }
                        first_for_token = first_nonspace;
                        pending.drain(..valid);
                        pending_start = Some(cursor.min(tok_end));
                        if pending.is_empty() {
                            pending_start = None;
                            break;
                        }
                    }
                    if let Some(invalid) = err.error_len() {
                        // Truly invalid bytes: replace with U+FFFD and continue.
                        let s = pending_start.unwrap_or(tok_start);
                        pending.drain(..invalid);
                        chars.push(TimedChar {
                            ch: '\u{FFFD}',
                            start_s: s,
                            end_s: tok_end,
                            token_start: first_for_token,
                            segment_index: tok.segment_index,
                        });
                        first_for_token = false;
                        pending_start = if pending.is_empty() { None } else { Some(s) };
                        if pending.is_empty() {
                            break;
                        }
                    } else {
                        // Incomplete code point at the end: wait for following tokens.
                        break;
                    }
                }
            }
        }
    }
    if !pending.is_empty() {
        let text = String::from_utf8_lossy(&pending);
        let s = pending_start.unwrap_or_else(|| raw.last().map(|t| t.start_s).unwrap_or(0.0));
        let e = raw.last().map(|t| t.start_s + 0.06).unwrap_or(s + 0.06);
        let seg_idx = raw.last().map(|t| t.segment_index).unwrap_or(0);
        push_decoded_chars(&text, s, e, true, seg_idx, &mut chars);
    }

    if cjk {
        let mut words = Vec::new();
        let mut space_pending = false;
        for c in chars {
            if c.ch.is_whitespace() {
                space_pending = true;
            } else {
                words.push(
                    TimedWord::new(c.ch.to_string(), c.start_s, c.end_s)
                        .with_space_before(space_pending)
                        .with_word_start(c.token_start)
                        .with_segment_index(c.segment_index),
                );
                space_pending = false;
            }
        }
        words
    } else {
        let mut words = Vec::new();
        let mut text = String::new();
        let mut word_start = 0.0f64;
        let mut word_end = 0.0f64;
        let mut word_segment = 0usize;
        for c in chars {
            if c.ch.is_whitespace() {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    words.push(
                        TimedWord::new(trimmed, word_start, word_end)
                            .with_segment_index(word_segment),
                    );
                }
                text.clear();
            } else {
                if text.is_empty() {
                    word_start = c.start_s;
                    word_segment = c.segment_index;
                } else if word_segment != c.segment_index {
                    // A segment boundary inside a run of non-space chars: finish
                    // the previous word and start a new one with the new segment.
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        words.push(
                            TimedWord::new(trimmed, word_start, word_end)
                                .with_segment_index(word_segment),
                        );
                    }
                    text.clear();
                    word_start = c.start_s;
                    word_segment = c.segment_index;
                }
                text.push(c.ch);
                word_end = c.end_s;
            }
        }
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            words.push(
                TimedWord::new(trimmed, word_start, word_end).with_segment_index(word_segment),
            );
        }
        words
    }
}

fn push_decoded_chars(
    text: &str,
    start_s: f64,
    end_s: f64,
    first_is_token_start: bool,
    segment_index: usize,
    out: &mut Vec<TimedChar>,
) {
    let n = text.chars().count();
    if n == 0 {
        return;
    }
    let span = (end_s - start_s).max(0.01);
    let step = span / n as f64;
    let mut first_nonspace = first_is_token_start;
    for (j, ch) in text.chars().enumerate() {
        let cs = start_s + step * j as f64;
        let ce = start_s + step * (j + 1) as f64;
        let token_start = first_nonspace && !ch.is_whitespace();
        if token_start {
            first_nonspace = false;
        }
        out.push(TimedChar {
            ch,
            start_s: cs,
            end_s: ce,
            token_start,
            segment_index,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, start: f64, dur: f64) -> RawToken {
        // For tests with non-ASCII text, split into bytes to exercise reassembly.
        RawToken {
            bytes: text.as_bytes().to_vec(),
            start_s: start,
            legacy_duration_s: dur,
            segment_end_s: start + dur,
            segment_index: 0,
        }
    }

    #[test]
    fn parses_whisper_language_tokens() {
        assert_eq!(parse_language_token("[_LANG_zh]").as_deref(), Some("zh"));
        assert_eq!(parse_language_token("<|en|>").as_deref(), Some("en"));
        assert_eq!(parse_language_token(" ja ").as_deref(), Some("ja"));
        assert_eq!(parse_language_token(""), None);
    }

    #[test]
    fn reassembles_cjk_utf8_split_across_tokens() {
        // "你好" = E4 BD A0 E5 A5 BD; split in the middle of both characters.
        let raw = vec![
            RawToken {
                bytes: vec![0xE4, 0xBD],
                start_s: 0.0,
                legacy_duration_s: 0.2,
                segment_end_s: 0.4,
                segment_index: 0,
            },
            RawToken {
                bytes: vec![0xA0, 0xE5, 0xA5],
                start_s: 0.2,
                legacy_duration_s: 0.2,
                segment_end_s: 0.4,
                segment_index: 0,
            },
            RawToken {
                bytes: vec![0xBD],
                start_s: 0.4,
                legacy_duration_s: 0.2,
                segment_end_s: 0.6,
                segment_index: 0,
            },
        ];
        let words = build_timed_words(&raw, Some("zh"));
        let text: String = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(text, "你好");
        assert_eq!(words.len(), 2);
        assert!((words[0].start_s - 0.0).abs() < 1e-9);
        assert!(words[1].start_s >= 0.19);
    }

    #[test]
    fn groups_english_words_and_preserves_spaces_before_cjk() {
        let raw = vec![
            tok(" I", 0.0, 0.2),
            tok(" got", 0.2, 0.3),
            tok(" the", 0.5, 0.2),
            tok(" sun.", 0.7, 0.3),
        ];
        let words = build_timed_words(&raw, Some("en"));
        assert_eq!(
            words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
            vec!["I", "got", "the", "sun."]
        );
        assert!((words[0].end_s - 0.2).abs() < 0.03);

        let raw_cjk = vec![
            tok("你", 0.0, 0.2),
            tok(" ", 0.2, 0.0),
            tok("好", 0.25, 0.2),
        ];
        let words = build_timed_words(&raw_cjk, Some("zh"));
        assert_eq!(words.len(), 2);
        assert!(!words[0].space_before);
        assert!(words[1].space_before);
    }

    #[test]
    fn dtw_preset_auto_resolves_from_filename() {
        let path = std::path::Path::new("ggml-large-v3-turbo-q5_0.bin");
        assert!(matches!(
            DtwPreset::Auto.resolve(path),
            DtwModelPreset::LargeV3Turbo
        ));
        let small = std::path::Path::new("ggml-small.en.bin");
        assert!(matches!(
            DtwPreset::Auto.resolve(small),
            DtwModelPreset::SmallEn
        ));
    }
    #[test]
    fn whisper_device_parsing_and_backend_metadata() {
        assert_eq!(WhisperDevice::parse("auto").unwrap(), WhisperDevice::Auto);
        assert_eq!(WhisperDevice::parse("CPU").unwrap(), WhisperDevice::Cpu);
        assert_eq!(WhisperDevice::parse("gpu").unwrap(), WhisperDevice::Gpu);
        assert_eq!(WhisperDevice::parse("vulkan").unwrap(), WhisperDevice::Gpu);
        assert!(WhisperDevice::parse("bogus").is_err());
        if cfg!(feature = "vulkan") {
            assert_eq!(compiled_gpu_backend(), Some("vulkan"));
        } else if cfg!(feature = "intel-sycl") {
            assert_eq!(compiled_gpu_backend(), Some("intel-sycl"));
        } else {
            assert_eq!(compiled_gpu_backend(), None);
        }
        assert!(!whisper_system_info().is_empty());
        let cpu = WhisperRuntimeInfo {
            requested_device: WhisperDevice::Auto,
            backend: "cpu",
            compiled_gpu_backend: None,
            using_gpu: false,
            gpu_device: None,
            device_name: None,
            fallback_reason: None,
        };
        assert_eq!(cpu.device_label(), "cpu");
        let gpu = WhisperRuntimeInfo {
            requested_device: WhisperDevice::Gpu,
            backend: "vulkan",
            compiled_gpu_backend: Some("vulkan"),
            using_gpu: true,
            gpu_device: Some(0),
            device_name: Some("Intel(R) Arc(tm) Graphics (MTL)".into()),
            fallback_reason: None,
        };
        assert_eq!(
            gpu.device_label(),
            "vulkan:0 Intel(R) Arc(tm) Graphics (MTL)"
        );
        let cfg = WhisperConfig::default()
            .device(WhisperDevice::Gpu)
            .gpu_device(1);
        assert_eq!(cfg.device, WhisperDevice::Gpu);
        assert_eq!(cfg.gpu_device, 1);
    }
}
