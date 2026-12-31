// SPDX-License-Identifier: MIT OR Apache-2.0
//! Audio primitives: planar buffers, pure-Rust decoding (Symphonia) and resampling (rubato).

use std::fs::File;
use std::path::Path;

use rubato::{FftFixedInOut, Resampler};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::error::{Error, Result};

/// Planar float32 audio buffer. `planes[channel][frame]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    sample_rate: u32,
    planes: Vec<Vec<f32>>,
}

impl AudioBuffer {
    /// Build from per-channel planes; every plane must have the same length.
    pub fn from_planar(sample_rate: u32, planes: Vec<Vec<f32>>) -> Result<Self> {
        if sample_rate == 0 {
            return Err(Error::Config("audio sample rate must be > 0".into()));
        }
        if planes.is_empty() {
            return Err(Error::Config("audio must have at least one channel".into()));
        }
        let frames = planes[0].len();
        if planes.iter().any(|p| p.len() != frames) {
            return Err(Error::Config("audio planes have different lengths".into()));
        }
        Ok(Self {
            sample_rate,
            planes,
        })
    }

    pub fn from_mono(sample_rate: u32, samples: Vec<f32>) -> Result<Self> {
        Self::from_planar(sample_rate, vec![samples])
    }

    /// Build from channel-interleaved samples.
    pub fn from_interleaved(
        sample_rate: u32,
        channels: usize,
        interleaved: &[f32],
    ) -> Result<Self> {
        if channels == 0 {
            return Err(Error::Config("audio must have at least one channel".into()));
        }
        if interleaved.len() % channels != 0 {
            return Err(Error::Config(format!(
                "interleaved sample count {} is not divisible by channel count {channels}",
                interleaved.len()
            )));
        }
        let frames = interleaved.len() / channels;
        let mut planes = vec![vec![0.0f32; frames]; channels];
        for (i, &sample) in interleaved.iter().enumerate() {
            planes[i % channels][i / channels] = sample;
        }
        Self::from_planar(sample_rate, planes)
    }

    pub fn silence(sample_rate: u32, channels: usize, frames: usize) -> Result<Self> {
        Self::from_planar(sample_rate, vec![vec![0.0f32; frames]; channels])
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.planes.len()
    }

    pub fn frames(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }

    pub fn duration_s(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    pub fn is_empty(&self) -> bool {
        self.frames() == 0
    }

    pub fn plane(&self, channel: usize) -> &[f32] {
        &self.planes[channel]
    }

    pub fn planes(&self) -> &[Vec<f32>] {
        &self.planes
    }

    /// Average all channels into a single mono buffer at the same sample rate.
    pub fn to_mono(&self) -> AudioBuffer {
        if self.channels() == 1 {
            return self.clone();
        }
        let inv = 1.0 / self.channels() as f32;
        let mut mono = vec![0.0f32; self.frames()];
        for plane in &self.planes {
            for (dst, &src) in mono.iter_mut().zip(plane) {
                *dst += src * inv;
            }
        }
        AudioBuffer {
            sample_rate: self.sample_rate,
            planes: vec![mono],
        }
    }

    /// Resample to `out_rate` using a band-limited FFT resampler (`rubato`).
    ///
    /// Output length is `round(frames * out_rate / in_rate)`, so the duration is
    /// preserved to within half a sample. No-op when rates already match.
    pub fn resample(&self, out_rate: u32) -> Result<AudioBuffer> {
        if out_rate == 0 {
            return Err(Error::Config("output sample rate must be > 0".into()));
        }
        if self.is_empty() || out_rate == self.sample_rate {
            return Ok(AudioBuffer {
                sample_rate: out_rate,
                planes: self.planes.clone(),
            });
        }
        let channels = self.channels();
        let in_frames = self.frames();
        let mut resampler =
            FftFixedInOut::<f32>::new(self.sample_rate as usize, out_rate as usize, 1024, channels)
                .map_err(|e| Error::Audio {
                    path: std::path::PathBuf::from("<buffer>"),
                    message: format!(
                        "cannot create resampler {} -> {out_rate}: {e}",
                        self.sample_rate
                    ),
                })?;

        let target_frames = ((in_frames as u128 * out_rate as u128
            + (self.sample_rate as u128) / 2)
            / self.sample_rate as u128) as usize;
        // FFT overlap-save resampling introduces `output_delay()` frames of latency
        // (half an output chunk). Feed enough zero-padded input to flush the tail and
        // drop that delay so the result stays time-aligned with the input.
        let delay = resampler.output_delay();
        let mut out = vec![Vec::with_capacity(target_frames + delay + 1024); channels];
        let mut pos = 0usize;
        loop {
            let need = resampler.input_frames_next();
            let take = (in_frames - pos).min(need);
            let mut chunk = vec![vec![0.0f32; need]; channels];
            for (c, plane) in chunk.iter_mut().enumerate() {
                plane[..take].copy_from_slice(&self.planes[c][pos..pos + take]);
            }
            let processed = resampler.process(&chunk, None).map_err(|e| Error::Audio {
                path: std::path::PathBuf::from("<buffer>"),
                message: format!("resampling failed: {e}"),
            })?;
            for (dst, src) in out.iter_mut().zip(processed.iter()) {
                dst.extend_from_slice(src);
            }
            pos += take;
            if take < need {
                break;
            }
        }
        while out[0].len() < target_frames + delay {
            let need = resampler.input_frames_next();
            let chunk = vec![vec![0.0f32; need]; channels];
            let processed = resampler.process(&chunk, None).map_err(|e| Error::Audio {
                path: std::path::PathBuf::from("<buffer>"),
                message: format!("resampling failed: {e}"),
            })?;
            for (dst, src) in out.iter_mut().zip(processed.iter()) {
                dst.extend_from_slice(src);
            }
        }
        for plane in &mut out {
            *plane = plane[delay..delay + target_frames].to_vec();
        }
        AudioBuffer::from_planar(out_rate, out)
    }

    /// Mono 16 kHz buffer for Whisper / pause analysis.
    pub fn to_mono_16k(&self) -> Result<AudioBuffer> {
        self.to_mono().resample(16_000)
    }

    /// Return a stereo buffer, duplicating mono or downmixing >2 channels.
    ///
    /// For more than two channels, even-indexed planes are summed to the left and
    /// odd-indexed planes to the right (the last odd channel contributes half to
    /// both when the channel count is odd), then normalized by the number of pairs.
    pub fn to_stereo(&self) -> AudioBuffer {
        match self.channels() {
            2 => self.clone(),
            1 => AudioBuffer {
                sample_rate: self.sample_rate,
                planes: vec![self.planes[0].clone(), self.planes[0].clone()],
            },
            n => {
                let frames = self.frames();
                let mut left = vec![0.0f32; frames];
                let mut right = vec![0.0f32; frames];
                let pairs = n / 2;
                for c in 0..pairs {
                    for i in 0..frames {
                        left[i] += self.planes[c * 2][i];
                        right[i] += self.planes[c * 2 + 1][i];
                    }
                }
                if n % 2 == 1 {
                    for i in 0..frames {
                        let extra = self.planes[n - 1][i] * 0.5;
                        left[i] += extra;
                        right[i] += extra;
                    }
                }
                let inv = 1.0 / pairs as f32;
                for i in 0..frames {
                    left[i] *= inv;
                    right[i] *= inv;
                }
                AudioBuffer {
                    sample_rate: self.sample_rate,
                    planes: vec![left, right],
                }
            }
        }
    }
}

/// Decode an audio file to a planar float buffer at its native sample rate.
pub trait AudioDecoder: Send + Sync {
    fn decode(&self, path: &Path) -> Result<AudioBuffer>;
    fn name(&self) -> &str;
}

/// Pure-Rust decoder built on Symphonia (WAV/FLAC/MP3/OGG/Vorbis/AAC/M4A/ALAC/...).
#[derive(Debug, Clone, Default)]
pub struct SymphoniaDecoder;

impl SymphoniaDecoder {
    pub fn new() -> Self {
        Self
    }
}

impl AudioDecoder for SymphoniaDecoder {
    fn decode(&self, path: &Path) -> Result<AudioBuffer> {
        let err = |msg: String| Error::Audio {
            path: path.to_path_buf(),
            message: msg,
        };
        let file = File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let format_opt = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|e| err(format!("unsupported or malformed audio format: {e}")))?;
        let mut format = format_opt;
        let track = format
            .default_track(TrackType::Audio)
            .ok_or_else(|| err("no audio track found".into()))?;
        let track_id = track.id;
        let audio_params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or_else(|| err("audio track has no codec parameters".into()))?;
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
            .map_err(|e| err(format!("unsupported audio codec: {e}")))?;

        let mut interleaved: Vec<f32> = Vec::new();
        let mut sample_rate = 0u32;
        let mut channels = 0usize;
        loop {
            let packet = match format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(SymphoniaError::ResetRequired) => break,
                Err(SymphoniaError::IoError(e)) => return Err(err(format!("read error: {e}"))),
                Err(e) => return Err(err(format!("demux error: {e}"))),
            };
            if packet.track_id != track_id {
                continue;
            }
            match decoder.decode(&packet) {
                Ok(buf) => {
                    let spec = buf.spec();
                    if sample_rate == 0 {
                        sample_rate = spec.rate();
                        channels = spec.channels().count();
                        if sample_rate == 0 || channels == 0 {
                            return Err(err(
                                "decoder reported invalid sample rate/channel count".into()
                            ));
                        }
                    }
                    let n = buf.samples_interleaved();
                    let start = interleaved.len();
                    interleaved.resize(start + n, 0.0f32);
                    buf.copy_to_slice_interleaved(&mut interleaved[start..]);
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(SymphoniaError::IoError(_)) => continue,
                Err(e) => return Err(err(format!("decode error: {e}"))),
            };
        }
        if interleaved.is_empty() {
            return Err(err("decoded zero audio frames".into()));
        }
        AudioBuffer::from_interleaved(sample_rate, channels, &interleaved)
    }

    fn name(&self) -> &str {
        "symphonia"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_roundtrip_and_mono() {
        let buf = AudioBuffer::from_interleaved(8000, 2, &[1.0, 3.0, 5.0, 7.0]).unwrap();
        assert_eq!(buf.plane(0), &[1.0, 5.0]);
        assert_eq!(buf.plane(1), &[3.0, 7.0]);
        assert_eq!(buf.to_mono().plane(0), &[2.0, 6.0]);
    }

    #[test]
    fn resample_preserves_duration() {
        let sr = 44_100u32;
        let n = sr as usize; // 1 second
        let mono: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![mono.clone(), mono]).unwrap();
        let out = buf.resample(16_000).unwrap();
        assert_eq!(out.sample_rate(), 16_000);
        assert_eq!(out.channels(), 2);
        assert!((out.frames() as i64 - 16_000).abs() <= 1);
        // The sine wave survives resampling with energy close to the input and
        // stays time-aligned (output delay compensated) with the expected 440 Hz tone.
        let rms: f32 =
            (out.plane(0).iter().map(|x| x * x).sum::<f32>() / out.frames() as f32).sqrt();
        assert!((rms - 0.707).abs() < 0.03, "rms={rms}");
        let expected: Vec<f32> = (0..out.frames())
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let got = out.plane(0);
        // Skip 200 samples at both ends to avoid FFT-block edge transients.
        let a = &expected[200..out.frames() - 200];
        let b = &got[200..out.frames() - 200];
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let corr = dot / (na * nb);
        assert!(corr > 0.99, "time-aligned correlation too low: {corr}");
    }

    #[test]
    fn stereo_downmix() {
        let buf =
            AudioBuffer::from_planar(8000, vec![vec![1.0; 4], vec![3.0; 4], vec![5.0; 4]]).unwrap();
        let st = buf.to_stereo();
        assert_eq!(st.channels(), 2);
        // 3 channels: ch0 + 0.5*ch2 for left, ch1 + 0.5*ch2 for right.
        assert_eq!(st.plane(0), &[3.5; 4]);
        assert_eq!(st.plane(1), &[5.5; 4]);
    }
}
