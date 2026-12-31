// SPDX-License-Identifier: MIT OR Apache-2.0
//! SCNet-small vocal separation on OpenVINO (GPU preferred, CPU fallback).
//!
//! The ONNX core is the fixed 5 s window exported by the Python prototype
//! (`scnet_core_w220500.onnx`, input `[1,4,2049,218]` STFT, output `[1,16,2049,218]`).
//! STFT/ISTFT, normalization and sliding-window overlap-add are implemented in
//! Rust here (realfft + OpenVINO's C API through the `openvino` crate), so at
//! runtime there is no Python/PyTorch dependency. The SCNet architecture/model
//! originates from starrytong/SCNet and ZFTurbo/MSST (both MIT); model weights
//! and the exported ONNX core are not part of this crate (see THIRD_PARTY_NOTICES.md).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use openvino::{CompiledModel, Core, DeviceType, InferRequest, RwPropertyKey};
use realfft::RealFftPlanner;
use realfft::num_complex::Complex32;

use crate::audio::AudioBuffer;
use crate::error::{Error, Result};
use crate::separator::VocalSeparator;

pub const SCNET_SAMPLE_RATE: u32 = 44_100;
pub const WINDOW_SAMPLES: usize = 220_500; // 5.000 s at 44.1 kHz
const N_FFT: usize = 4096;
const HOP_LENGTH: usize = 1024;
const N_BINS: usize = N_FFT / 2 + 1; // 2049
const T_FRAMES: usize = 218;
const PADDING: usize = 1708;
const CENTER_PAD: usize = N_FFT / 2; // 2048
const PADDED_LEN: usize = WINDOW_SAMPLES + PADDING; // 222208
const ISTFT_LEN: usize = N_FFT + (T_FRAMES - 1) * HOP_LENGTH; // 226304
const VOCALS_SOURCE_INDEX: usize = 3; // core order: drums, bass, other, vocals
const SOURCES: usize = 4;
const SOURCE_CHANNELS: usize = 2;
const CORE_OUT_CHANNELS: usize = SOURCES * SOURCE_CHANNELS * 2; // real/imag per source/channel

use crate::paths::default_scnet_cache_dir;
pub use crate::paths::default_scnet_onnx_path;

/// List device names currently visible to OpenVINO (e.g. `["CPU", "GPU"]`).
///
/// Requires the OpenVINO runtime to be discoverable via `OPENVINO_INSTALL_DIR`
/// / `LD_LIBRARY_PATH` (the CLI stages it automatically; see rust/README.md).
pub fn openvino_devices() -> Result<Vec<String>> {
    let core = Core::new().map_err(|e| ov_err("failed to initialize OpenVINO", e))?;
    let devices = core
        .available_devices()
        .map_err(|e| ov_err("failed to list OpenVINO devices", e))?;
    Ok(devices.iter().map(|d| d.as_ref().to_string()).collect())
}

/// Requested OpenVINO device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScnetDevice {
    Auto,
    Gpu,
    Cpu,
}

impl ScnetDevice {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            other => Err(Error::Config(format!(
                "unknown device {other:?}; use auto, gpu or cpu"
            ))),
        }
    }
}

/// Options for the SCNet separator.
#[derive(Debug, Clone)]
pub struct ScnetConfig {
    /// Fixed-window ONNX core (`scnet_core_w220500.onnx`). Defaults to the shared model cache.
    pub model_path: PathBuf,
    pub device: ScnetDevice,
    /// OpenVINO compiled-model disk cache directory. Defaults to
    /// `$RL_OPENVINO_CACHE_DIR/scnet` or `~/.cache/realtime-lyrics/openvino-cache/scnet`;
    /// set `None` to disable disk caching.
    pub cache_dir: Option<PathBuf>,
    /// Sliding window geometry (offline equivalent of the streaming Python prototype).
    pub hop_s: f64,
    pub lag_s: f64,
    pub fade_ms: f64,
}

impl Default for ScnetConfig {
    fn default() -> Self {
        Self {
            model_path: default_scnet_onnx_path(),
            device: ScnetDevice::Auto,
            cache_dir: default_scnet_cache_dir(),
            hop_s: 1.5,
            lag_s: 0.4,
            fade_ms: 8.0,
        }
    }
}

impl ScnetConfig {
    pub fn model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_path = path.into();
        self
    }

    pub fn device(mut self, device: ScnetDevice) -> Self {
        self.device = device;
        self
    }

    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

struct Runtime {
    _compiled: CompiledModel,
    request: InferRequest,
}

/// Window-level DSP buffers and FFT plans (reused for every inference window).
struct WindowDsp {
    /// STFT/ISTFT window. SCNet's training code calls torch.stft without a
    /// window argument, i.e. a rectangular (all-ones) window; using Hann here
    /// would mis-match the network and attenuate the output.
    window: Vec<f32>,
    /// Overlap-added squared synthesis window at full padded ISTFT length.
    wsum: Vec<f32>,
    r2c: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    c2r: std::sync::Arc<dyn realfft::ComplexToReal<f32>>,
}

impl WindowDsp {
    fn new() -> Result<Self> {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(N_FFT);
        let c2r = planner.plan_fft_inverse(N_FFT);
        let window = vec![1.0f32; N_FFT]; // rectangular window (torch.stft default)
        let mut wsum = vec![0.0f32; ISTFT_LEN];
        for t in 0..T_FRAMES {
            for n in 0..N_FFT {
                wsum[t * HOP_LENGTH + n] += window[n] * window[n];
            }
        }
        for value in &mut wsum {
            *value = value.max(1e-8);
        }
        Ok(Self {
            window,
            wsum,
            r2c,
            c2r,
        })
    }

    #[cfg(test)]
    fn reflect_index(i: usize, len: usize, pad: usize) -> usize {
        if i < pad {
            pad - i
        } else if i < pad + len {
            i - pad
        } else {
            let k = i - (pad + len);
            len - 2 - k
        }
    }

    fn forward_spec(&self, left: &[f32], right: &[f32], mean: f32, std: f32) -> Result<Vec<f32>> {
        let mut spec = vec![0.0f32; 4 * N_BINS * T_FRAMES];
        let inv_sqrt_n = 1.0f32 / (N_FFT as f32).sqrt();
        let mut frame = self.r2c.make_input_vec();
        let mut spectrum = self.r2c.make_output_vec();
        let mut padded = vec![0.0f32; PADDED_LEN + N_FFT];

        for (ch, plane) in [left, right].into_iter().enumerate() {
            // Normalize, zero-pad to PADDED_LEN, then reflect-pad n_fft/2 on both sides.
            for i in 0..WINDOW_SAMPLES {
                padded[CENTER_PAD + i] = (plane[i] - mean) / std;
            }
            for i in 0..PADDING {
                padded[CENTER_PAD + WINDOW_SAMPLES + i] = 0.0;
            }
            for i in 0..CENTER_PAD {
                padded[i] = padded[CENTER_PAD + (CENTER_PAD - i)];
                padded[CENTER_PAD + PADDED_LEN + i] = padded[CENTER_PAD + (PADDED_LEN - 2 - i)];
            }
            for t in 0..T_FRAMES {
                let start = t * HOP_LENGTH;
                for n in 0..N_FFT {
                    frame[n] = padded[start + n] * self.window[n];
                }
                self.r2c
                    .process(&mut frame, &mut spectrum)
                    .map_err(|e| Error::Separation(format!("STFT failed: {e}")))?;
                let re_base = (ch * 2) * N_BINS * T_FRAMES;
                let im_base = (ch * 2 + 1) * N_BINS * T_FRAMES;
                for f in 0..N_BINS {
                    spec[re_base + f * T_FRAMES + t] = spectrum[f].re * inv_sqrt_n;
                    spec[im_base + f * T_FRAMES + t] = spectrum[f].im * inv_sqrt_n;
                }
            }
        }
        Ok(spec)
    }

    /// Inverse STFT of the vocals source from the full core output, returning
    /// unnormalized `(left, right)` vocals of length `WINDOW_SAMPLES`.
    fn inverse_vocals(
        &self,
        core_out: &[f32],
        mean: f32,
        std: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let inv_sqrt_n = 1.0f32 / (N_FFT as f32).sqrt();
        let mut left_out = vec![0.0f32; WINDOW_SAMPLES];
        let mut right_out = vec![0.0f32; WINDOW_SAMPLES];
        let mut spectrum = self.r2c.make_output_vec();
        let mut frame = self.c2r.make_output_vec();
        let mut overlap = vec![0.0f32; ISTFT_LEN];

        for (ch, out) in [&mut left_out, &mut right_out].into_iter().enumerate() {
            overlap.fill(0.0);
            let group = VOCALS_SOURCE_INDEX * SOURCE_CHANNELS + ch; // 6 or 7
            let re_base = (group * 2) * N_BINS * T_FRAMES;
            let im_base = (group * 2 + 1) * N_BINS * T_FRAMES;
            for t in 0..T_FRAMES {
                for f in 0..N_BINS {
                    spectrum[f] = Complex32::new(
                        core_out[re_base + f * T_FRAMES + t],
                        core_out[im_base + f * T_FRAMES + t],
                    );
                }
                // A real signal has purely real DC and Nyquist bins; torch.istft ignores
                // their imaginary parts, while realfft rejects them. Drop them here.
                spectrum[0].im = 0.0;
                spectrum[N_BINS - 1].im = 0.0;
                self.c2r
                    .process(&mut spectrum, &mut frame)
                    .map_err(|e| Error::Separation(format!("ISTFT failed: {e}")))?;
                let start = t * HOP_LENGTH;
                for n in 0..N_FFT {
                    overlap[start + n] += frame[n] * inv_sqrt_n * self.window[n];
                }
            }
            // torch.istft(center=True): crop n_fft/2 from both ends, divide by window-sum.
            for (i, value) in out.iter_mut().enumerate() {
                let p = CENTER_PAD + i;
                *value = overlap[p] / self.wsum[p] * std + mean;
            }
        }
        Ok((left_out, right_out))
    }
}

struct RuntimeState {
    runtime: Mutex<Runtime>,
    dsp: WindowDsp,
    device_name: String,
    load_s: f64,
}

fn scnet_runtime_cache() -> &'static Mutex<HashMap<String, Arc<RuntimeState>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<RuntimeState>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn scnet_load_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Drop all process-wide cached SCNet runtimes (existing separators keep their
/// loaded runtime Arcs; new constructions will reload from disk).
pub fn clear_scnet_model_cache() {
    if let Ok(mut guard) = scnet_runtime_cache().lock() {
        guard.clear();
    }
}

/// SCNet-small separator backed by OpenVINO.
///
/// Construction compiles/loads the ONNX core and resolves the device (GPU when
/// requested/available; Auto falls back to CPU). The separator is `Send + Sync`;
/// inference is serialized behind a mutex.
pub struct ScnetOpenVinoSeparator {
    config: ScnetConfig,
    state: Arc<RuntimeState>,
}

impl std::fmt::Debug for ScnetOpenVinoSeparator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScnetOpenVinoSeparator")
            .field("model_path", &self.config.model_path)
            .field("device", &self.state.device_name)
            .field("load_s", &self.state.load_s)
            .finish()
    }
}

fn ov_err(context: &str, err: impl std::fmt::Display) -> Error {
    Error::Separation(format!(
        "{context}: {err}. Is the OpenVINO runtime staged (see rust/scripts/stage_openvino_runtime.sh / OPENVINO_INSTALL_DIR)?"
    ))
}

impl ScnetOpenVinoSeparator {
    pub fn new(config: ScnetConfig) -> Result<Self> {
        if config.hop_s <= 0.0 {
            return Err(Error::Config("SCNet hop_s must be > 0".into()));
        }
        if config.lag_s < 0.0 || config.lag_s >= WINDOW_SAMPLES as f64 / SCNET_SAMPLE_RATE as f64 {
            return Err(Error::Config("SCNet lag_s must be in [0, 5.0)".into()));
        }
        if !config.model_path.is_file() {
            return Err(Error::Model(format!(
                "SCNet window ONNX not found at {}; export it once with the Python prototype \
                 (`uv run python -m realtime_lyrics.openvino_separator export --window-s 5.0`) \
                 or pass --scnet-onnx",
                config.model_path.display()
            )));
        }
        // Validate the sidecar metadata when present.
        let meta_path = config.model_path.with_extension("json");
        if meta_path.is_file() {
            let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path)?)
                .map_err(|e| {
                    Error::Model(format!(
                        "invalid SCNet metadata {}: {e}",
                        meta_path.display()
                    ))
                })?;
            let check = |key: &str, expected: u64| -> Result<()> {
                if let Some(actual) = value.get(key).and_then(|v| v.as_u64()) {
                    if actual != expected {
                        return Err(Error::Model(format!(
                            "SCNet metadata mismatch for {key}: {actual}, expected {expected} (export window 5.0 s)"
                        )));
                    }
                }
                Ok(())
            };
            check("window_samples", WINDOW_SAMPLES as u64)?;
            check("padding", PADDING as u64)?;
            check("t_frames", T_FRAMES as u64)?;
            check("n_fft", N_FFT as u64)?;
            check("hop_length", HOP_LENGTH as u64)?;
            check("sample_rate", SCNET_SAMPLE_RATE as u64)?;
        }

        let canonical_model = config
            .model_path
            .canonicalize()
            .unwrap_or_else(|_| config.model_path.clone());
        let cache_label = config
            .cache_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_string());
        let cache_key = format!(
            "{}|device={:?}|cache={}",
            canonical_model.display(),
            config.device,
            config
                .cache_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "-".to_string())
        );
        {
            let guard = scnet_runtime_cache()
                .lock()
                .map_err(|_| Error::Separation("SCNet model cache mutex poisoned".into()))?;
            if let Some(state) = guard.get(&cache_key) {
                tracing::info!(
                    device = %state.device_name,
                    model = %config.model_path.display(),
                    cache_dir = %cache_label,
                    "reused cached SCNet core (5.0s window, T=218)"
                );
                return Ok(Self {
                    config,
                    state: state.clone(),
                });
            }
        }

        // Single-flight model load across concurrent batch workers.
        let _load_guard = scnet_load_lock()
            .lock()
            .map_err(|_| Error::Separation("SCNet model load lock poisoned".into()))?;
        {
            let guard = scnet_runtime_cache()
                .lock()
                .map_err(|_| Error::Separation("SCNet model cache mutex poisoned".into()))?;
            if let Some(state) = guard.get(&cache_key) {
                tracing::info!(
                    device = %state.device_name,
                    model = %config.model_path.display(),
                    cache_dir = %cache_label,
                    "reused cached SCNet core (5.0s window, T=218)"
                );
                return Ok(Self {
                    config,
                    state: state.clone(),
                });
            }
        }
        let t0 = Instant::now();
        let mut core = Core::new().map_err(|e| ov_err("failed to initialize OpenVINO", e))?;
        let available = core
            .available_devices()
            .map_err(|e| ov_err("failed to list OpenVINO devices", e))?;
        let has_gpu = available.iter().any(|d| matches!(d, DeviceType::GPU));
        let has_cpu = available.iter().any(|d| matches!(d, DeviceType::CPU));
        let device_name = match config.device {
            ScnetDevice::Gpu => {
                if !has_gpu {
                    return Err(Error::Separation(
                        "OpenVINO GPU device not available".into(),
                    ));
                }
                "GPU"
            }
            ScnetDevice::Cpu => {
                if !has_cpu {
                    return Err(Error::Separation(
                        "OpenVINO CPU device not available".into(),
                    ));
                }
                "CPU"
            }
            ScnetDevice::Auto => {
                if has_gpu {
                    "GPU"
                } else if has_cpu {
                    "CPU"
                } else {
                    return Err(Error::Separation(format!(
                        "OpenVINO reports no usable devices (available: {available:?})"
                    )));
                }
            }
        };

        if let Some(cache) = &config.cache_dir {
            let _ = std::fs::create_dir_all(cache);
            if let Some(cache_str) = cache.to_str() {
                let _ = core.set_property(
                    &DeviceType::from(device_name),
                    &RwPropertyKey::CacheDir,
                    cache_str,
                );
            }
        }

        let model_path = config
            .model_path
            .to_str()
            .ok_or_else(|| Error::Config("SCNet model path is not valid UTF-8".into()))?;
        let model = core
            .read_model_from_file(model_path, "")
            .map_err(|e| ov_err("failed to read SCNet ONNX", e))?;
        let compiled = core
            .compile_model(&model, DeviceType::from(device_name))
            .map_err(|e| ov_err("failed to compile SCNet ONNX", e))?;
        let request = compiled
            .create_infer_request()
            .map_err(|e| ov_err("failed to create inference request", e))?;

        let device_name = device_name.to_string();
        let dsp = WindowDsp::new()?;
        let load_s = t0.elapsed().as_secs_f64();
        tracing::info!(
            device = %device_name,
            load_s = format!("{load_s:.2}"),
            model = %config.model_path.display(),
            cache_dir = %cache_label,
            "loaded SCNet core (5.0s window, T=218)"
        );
        let state = Arc::new(RuntimeState {
            runtime: Mutex::new(Runtime {
                _compiled: compiled,
                request,
            }),
            dsp,
            device_name,
            load_s,
        });
        let entry = {
            let mut guard = scnet_runtime_cache()
                .lock()
                .map_err(|_| Error::Separation("SCNet model cache mutex poisoned".into()))?;
            guard
                .entry(cache_key)
                .or_insert_with(|| state.clone())
                .clone()
        };
        Ok(Self {
            config,
            state: entry,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.state.device_name
    }

    pub fn load_seconds(&self) -> f64 {
        self.state.load_s
    }

    pub fn config(&self) -> &ScnetConfig {
        &self.config
    }

    /// Run one fixed 5 s window: planar stereo 44.1 kHz in, planar stereo vocals out.
    pub fn separate_window(&self, left: &[f32], right: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if left.len() != WINDOW_SAMPLES || right.len() != WINDOW_SAMPLES {
            return Err(Error::Separation(format!(
                "SCNet requires exactly {WINDOW_SAMPLES} frames per channel, got {} and {}",
                left.len(),
                right.len()
            )));
        }
        // Mono mean/std over the window (population std + 1e-8, matching the Python prototype).
        let n = WINDOW_SAMPLES as f64;
        let mut sum = 0.0f64;
        for i in 0..WINDOW_SAMPLES {
            sum += 0.5 * (left[i] as f64 + right[i] as f64);
        }
        let mean64 = sum / n;
        let mut var = 0.0f64;
        for i in 0..WINDOW_SAMPLES {
            let mono = 0.5 * (left[i] as f64 + right[i] as f64);
            let d = mono - mean64;
            var += d * d;
        }
        let mean = mean64 as f32;
        let std = ((var / n).sqrt() as f32) + 1e-8;

        let spec = self.state.dsp.forward_spec(left, right, mean, std)?;
        let mut runtime = self
            .state
            .runtime
            .lock()
            .map_err(|_| Error::Separation("SCNet inference mutex poisoned".into()))?;

        {
            let mut input = runtime
                .request
                .get_input_tensor()
                .map_err(|e| ov_err("failed to get input tensor", e))?;
            if input
                .get_size()
                .map_err(|e| ov_err("input tensor size", e))?
                != spec.len()
            {
                return Err(Error::Separation("SCNet input tensor size mismatch".into()));
            }
            let data = input
                .get_data_mut::<f32>()
                .map_err(|e| ov_err("failed to access input tensor", e))?;
            data.copy_from_slice(&spec);
            runtime
                .request
                .set_input_tensor(&input)
                .map_err(|e| ov_err("failed to set input tensor", e))?;
        }
        runtime
            .request
            .infer()
            .map_err(|e| ov_err("SCNet inference failed", e))?;
        let output = runtime
            .request
            .get_output_tensor()
            .map_err(|e| ov_err("failed to get output tensor", e))?;
        let expected = CORE_OUT_CHANNELS * N_BINS * T_FRAMES;
        if output
            .get_size()
            .map_err(|e| ov_err("output tensor size", e))?
            != expected
        {
            return Err(Error::Separation(format!(
                "SCNet output tensor size mismatch (expected {expected} f32 values)"
            )));
        }
        let data = output
            .get_data::<f32>()
            .map_err(|e| ov_err("failed to read output tensor", e))?;
        let result = self.state.dsp.inverse_vocals(data, mean, std)?;
        Ok(result)
    }
}

impl VocalSeparator for ScnetOpenVinoSeparator {
    fn separate(&self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let t0 = Instant::now();
        let input_44k = input.resample(SCNET_SAMPLE_RATE)?;
        let stereo = input_44k.to_stereo();
        let left = stereo.plane(0);
        let right = stereo.plane(1);
        let total_frames = stereo.frames();
        let total_s = total_frames as f64 / SCNET_SAMPLE_RATE as f64;
        if total_frames == 0 {
            return Err(Error::Separation("cannot separate empty audio".into()));
        }

        let window_s = WINDOW_SAMPLES as f64 / SCNET_SAMPLE_RATE as f64;
        let fade_len = ((self.config.fade_ms / 1000.0) * SCNET_SAMPLE_RATE as f64).round() as usize;
        let mut out_left: Vec<f32> = Vec::with_capacity(total_frames);
        let mut out_right: Vec<f32> = Vec::with_capacity(total_frames);
        let mut emitted_until = 0.0f64;
        let mut step: u64 = 1;
        let mut windows_run = 0usize;
        let mut win_l = vec![0.0f32; WINDOW_SAMPLES];
        let mut win_r = vec![0.0f32; WINDOW_SAMPLES];

        while emitted_until < total_s - 1e-9 {
            let t_k = step as f64 * self.config.hop_s;
            step += 1;
            if step > 1_000_000 {
                return Err(Error::Separation("window loop safety limit reached".into()));
            }
            let emit_end = (t_k - self.config.lag_s).min(total_s);
            if emit_end <= emitted_until + 1e-9 {
                // Even at the tail we always make progress because hop_s > 0; ignore windows
                // whose emit interval is entirely in the future beyond the track.
                if t_k - self.config.lag_s > total_s + self.config.hop_s {
                    break;
                }
                continue;
            }
            let window_start_s = t_k - window_s;
            let start_sample = (window_start_s * SCNET_SAMPLE_RATE as f64).round() as i64;
            for i in 0..WINDOW_SAMPLES {
                let src = start_sample + i as i64;
                if src >= 0 && (src as usize) < total_frames {
                    let idx = src as usize;
                    win_l[i] = left[idx];
                    win_r[i] = right[idx];
                } else {
                    win_l[i] = 0.0;
                    win_r[i] = 0.0;
                }
            }
            let (voc_l, voc_r) = self.separate_window(&win_l, &win_r)?;
            windows_run += 1;

            let rel_a = (((emitted_until - window_start_s) * SCNET_SAMPLE_RATE as f64).round()
                as i64)
                .clamp(0, WINDOW_SAMPLES as i64) as usize;
            let rel_b = (((emit_end - window_start_s) * SCNET_SAMPLE_RATE as f64).round() as i64)
                .clamp(0, WINDOW_SAMPLES as i64) as usize;
            if rel_b > rel_a {
                let mut chunk_l = voc_l[rel_a..rel_b].to_vec();
                let mut chunk_r = voc_r[rel_a..rel_b].to_vec();
                let fl = fade_len.min(chunk_l.len() / 2);
                if fl > 1 {
                    for i in 0..fl {
                        let ramp = i as f32 / (fl as f32 - 1.0);
                        chunk_l[i] *= ramp;
                        chunk_r[i] *= ramp;
                        let m = chunk_l.len() - fl + i;
                        let r = 1.0 - ramp;
                        chunk_l[m] *= r;
                        chunk_r[m] *= r;
                    }
                }
                out_left.extend_from_slice(&chunk_l);
                out_right.extend_from_slice(&chunk_r);
            }
            emitted_until = emit_end;
        }
        // Keep output sample-exact with the (resampled) input length.
        out_left.resize(total_frames, 0.0);
        out_right.resize(total_frames, 0.0);
        let result = AudioBuffer::from_planar(SCNET_SAMPLE_RATE, vec![out_left, out_right])?;
        tracing::info!(
            windows = windows_run,
            elapsed_s = format!("{:.2}", t0.elapsed().as_secs_f64()),
            rtf = format!("{:.3}", t0.elapsed().as_secs_f64() / total_s.max(1e-9)),
            "vocals separated (OpenVINO {})",
            self.state.device_name
        );
        Ok(result)
    }

    fn name(&self) -> &str {
        "scnet-openvino"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_padding_matches_pytorch_layout() {
        // For [a,b,c,d] with pad 2: [c,b,a,b,c,d,c,b].
        let src = [10usize, 20, 30, 40];
        let got: Vec<usize> = (0..src.len() + 4)
            .map(|i| src[WindowDsp::reflect_index(i, src.len(), 2)])
            .collect();
        assert_eq!(got, vec![30, 20, 10, 20, 30, 40, 30, 20]);
    }

    #[test]
    fn stft_istft_identity_roundtrip() {
        let dsp = WindowDsp::new().unwrap();
        let n = WINDOW_SAMPLES;
        let left: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.013).sin() * 0.3 + ((i as f32) * 0.071).cos() * 0.1)
            .collect();
        let right: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.017 + 0.4).sin() * 0.25)
            .collect();
        let spec = dsp.forward_spec(&left, &right, 0.0, 1.0).unwrap();
        let mut core_out = vec![0.0f32; CORE_OUT_CHANNELS * N_BINS * T_FRAMES];
        for ch in 0..2usize {
            let group = VOCALS_SOURCE_INDEX * SOURCE_CHANNELS + ch;
            let re_dst = (group * 2) * N_BINS * T_FRAMES;
            let im_dst = (group * 2 + 1) * N_BINS * T_FRAMES;
            let re_src = (ch * 2) * N_BINS * T_FRAMES;
            let im_src = (ch * 2 + 1) * N_BINS * T_FRAMES;
            let len = N_BINS * T_FRAMES;
            core_out[re_dst..re_dst + len].copy_from_slice(&spec[re_src..re_src + len]);
            core_out[im_dst..im_dst + len].copy_from_slice(&spec[im_src..im_src + len]);
        }
        let (ol, or) = dsp.inverse_vocals(&core_out, 0.0, 1.0).unwrap();
        let max_err = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let rms = |a: &[f32]| (a.iter().map(|x| x * x).sum::<f32>() / a.len() as f32).sqrt();
        eprintln!(
            "roundtrip rms in/out: {} / {} ; max err {} / {}",
            rms(&left),
            rms(&ol),
            max_err(&left, &ol),
            max_err(&right, &or)
        );
        assert!((rms(&ol) / rms(&left) - 1.0).abs() < 0.02);
        assert!(max_err(&left, &ol) < 0.05);
    }

    #[test]
    fn window_dsp_roundtrip_is_finite() {
        // Pure DSP round-trip: STFT then inverse with an identity "core" is not
        // directly exposed, but the plans and buffers can be constructed.
        let dsp = WindowDsp::new().unwrap();
        assert_eq!(dsp.window.len(), N_FFT);
        assert!(dsp.window.iter().all(|x| *x == 1.0));
        assert!(dsp.wsum.iter().all(|x| *x > 0.0));
    }
}
