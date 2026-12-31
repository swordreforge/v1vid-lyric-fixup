// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reference-lyrics quality checks: CTC confidence + vocal energy.
//!
//! Reference-lyrics mode force-aligns every supplied line even if it was never
//! sung (extra verse, copied chorus not in the recording). Such lines are
//! squeezed into whatever frames remain and tend to have low CTC confidence
//! and/or low vocal energy. [`evaluate_line`] combines both signals so the
//! pipeline can warn about (or, when configured, drop and re-align around)
//! those lines.

use crate::error::{Error, Result};
use crate::model::TimedWord;

/// Action applied to reference-lyrics lines flagged by the quality check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LowConfidenceAction {
    /// Do not evaluate line quality (no warnings/drops and no post-alignment
    /// validation of ASR-filled lines).
    Off,
    /// Log a warning for each flagged line and keep it in the output.
    #[default]
    Warn,
    /// Log a warning, remove flagged lines, and re-align the remaining lines
    /// against the audio (a second alignment pass so kept lines get clean timings).
    Drop,
}

impl LowConfidenceAction {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::Off),
            "warn" | "warning" => Ok(Self::Warn),
            "drop" | "remove" => Ok(Self::Drop),
            other => Err(Error::Config(format!(
                "unknown --low-confidence-lines value {other:?}; use warn, drop or off"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Warn => "warn",
            Self::Drop => "drop",
        }
    }
}

/// Thresholds for reference-lyrics line quality checks. A line is flagged when
/// its average CTC confidence is below `min_confidence` **or** its vocal-energy
/// ratio is below `min_energy`. A threshold of `0` disables that criterion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceQualityConfig {
    pub action: LowConfidenceAction,
    /// Minimum average CTC confidence in `[0, 1]` (default 0.35). Also used to
    /// validate ASR-filled lines after combined re-alignment.
    pub min_confidence: f32,
    /// Minimum vocal-activity ratio in `[0, 1]` (default 0.15). Also used as the
    /// candidate energy gate for ASR fill runs and to validate filled lines.
    pub min_energy: f32,
    /// Minimum duration in seconds of an inserted ASR run to become a fill line
    /// (default 0.5; `0` allows any non-empty run).
    pub fill_min_duration_s: f64,
    /// Adaptive confidence calibration: when a track has at least 3 measured
    /// lines, the effective confidence threshold is lowered to
    /// `min(min_confidence, p75_confidence * relative_confidence)` (75th
    /// percentile) so models / languages with a lower overall confidence scale
    /// do not flag every line while a majority of low-confidence fake lines
    /// cannot drag the baseline down. `0` disables this relative adjustment
    /// (default 0.5).
    pub relative_confidence: f32,
    /// Adaptive energy calibration factor of the track's 75th-percentile line
    /// energy (default 0.25; `0` disables relative adjustment).
    pub relative_energy: f32,
}

impl Default for ReferenceQualityConfig {
    fn default() -> Self {
        Self {
            action: LowConfidenceAction::Warn,
            min_confidence: 0.35,
            min_energy: 0.15,
            fill_min_duration_s: 0.5,
            relative_confidence: 0.5,
            relative_energy: 0.25,
        }
    }
}

impl ReferenceQualityConfig {
    pub fn new(action: LowConfidenceAction) -> Self {
        Self {
            action,
            ..Default::default()
        }
    }

    pub fn min_confidence(mut self, value: f32) -> Self {
        self.min_confidence = value;
        self
    }

    pub fn min_energy(mut self, value: f32) -> Self {
        self.min_energy = value;
        self
    }

    pub fn fill_min_duration(mut self, value: f64) -> Self {
        self.fill_min_duration_s = value;
        self
    }

    pub fn relative_confidence(mut self, value: f32) -> Self {
        self.relative_confidence = value;
        self
    }

    pub fn relative_energy(mut self, value: f32) -> Self {
        self.relative_energy = value;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if !self.min_confidence.is_finite() || self.min_confidence < 0.0 {
            return Err(Error::Config(
                "min line confidence must be a finite number >= 0".into(),
            ));
        }
        if !self.min_energy.is_finite() || self.min_energy < 0.0 {
            return Err(Error::Config(
                "min line energy must be a finite number >= 0".into(),
            ));
        }
        if !self.fill_min_duration_s.is_finite() || self.fill_min_duration_s < 0.0 {
            return Err(Error::Config(
                "min fill duration must be a finite number >= 0".into(),
            ));
        }
        if !self.relative_confidence.is_finite() || self.relative_confidence < 0.0 {
            return Err(Error::Config(
                "relative confidence factor must be a finite number >= 0".into(),
            ));
        }
        if !self.relative_energy.is_finite() || self.relative_energy < 0.0 {
            return Err(Error::Config(
                "relative energy factor must be a finite number >= 0".into(),
            ));
        }
        Ok(())
    }

    /// Effective `(min_confidence, min_energy)` thresholds for one track.
    ///
    /// When at least 3 lines have metrics, each threshold is lowered to
    /// `min(configured, p75 * relative_factor)` using the 75th percentile
    /// (linear interpolation). The upper quartile adapts to tracks/models whose
    /// overall scale is lower than the absolute defaults, but unlike the median
    /// it is not dragged down when more than half of the lines are low-confidence
    /// fake/unsung lines. With fewer than 3 lines (or relative factors set to
    /// `0`) the configured absolute thresholds are returned unchanged.
    pub fn effective_thresholds(&self, metrics: &[LineMetrics]) -> (f32, f32) {
        let mut confidence = self.min_confidence;
        let mut energy = self.min_energy;
        if metrics.len() < 3 {
            return (confidence, energy);
        }
        if self.min_confidence > 0.0 && self.relative_confidence > 0.0 {
            let values: Vec<f32> = metrics
                .iter()
                .filter_map(|metric| metric.confidence)
                .collect();
            if values.len() >= 3 {
                if let Some(p75) = percentile_75(values) {
                    confidence = confidence.min(p75 * self.relative_confidence);
                }
            }
        }
        if self.min_energy > 0.0 && self.relative_energy > 0.0 {
            let values: Vec<f32> = metrics.iter().map(|metric| metric.energy).collect();
            if values.len() >= 3 {
                if let Some(p75) = percentile_75(values) {
                    energy = energy.min(p75 * self.relative_energy);
                }
            }
        }
        (confidence.max(0.0), energy.max(0.0))
    }
}

/// 75th percentile (linear interpolation between closest ranks).
fn percentile_75(mut values: Vec<f32>) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if values.len() == 1 {
        return Some(values[0]);
    }
    let position = 0.75 * (values.len() - 1) as f32;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        Some(values[lower])
    } else {
        let fraction = position - lower as f32;
        Some(values[lower] + (values[upper] - values[lower]) * fraction)
    }
}

/// Frame-level vocal activity profile (20 ms frames, 10 ms hop; an active frame
/// has RMS >= 5% of the loudest frame, the same threshold as [`crate::line_builder::PauseMap`]).
#[derive(Debug, Clone)]
pub struct VocalActivity {
    frame_s: f64,
    hop_s: f64,
    duration_s: f64,
    active: Vec<bool>,
}

impl VocalActivity {
    pub fn from_samples(samples: &[f32], sample_rate: u32) -> Self {
        if samples.is_empty() || sample_rate == 0 {
            return Self {
                frame_s: 0.02,
                hop_s: 0.01,
                duration_s: 0.0,
                active: Vec::new(),
            };
        }
        let sr = sample_rate as f64;
        let frame = ((sr * 0.020).round() as usize).max(1);
        let hop = (frame / 2).max(1);
        let duration_s = samples.len() as f64 / sr;
        let mut rms = Vec::with_capacity(samples.len() / hop + 1);
        let mut start = 0usize;
        while start < samples.len() {
            let end = (start + frame).min(samples.len());
            let slice = &samples[start..end];
            let mean_sq = slice.iter().map(|&s| s * s).sum::<f32>() / slice.len() as f32;
            rms.push(mean_sq.sqrt());
            start += hop;
        }
        let peak = rms.iter().copied().fold(0.0f32, f32::max);
        let active = if peak < 1e-5 {
            vec![false; rms.len()]
        } else {
            let threshold = peak * 0.05;
            rms.iter().map(|&r| r >= threshold).collect()
        };
        Self {
            frame_s: frame as f64 / sr,
            hop_s: hop as f64 / sr,
            duration_s,
            active,
        }
    }

    /// Fraction of `[start_s, end_s]` covered by active frames, clamped to the
    /// audio duration. Returns `0.0` for empty/invalid ranges or silent audio.
    pub fn active_fraction(&self, start_s: f64, end_s: f64) -> f64 {
        if end_s <= start_s || self.active.is_empty() || self.duration_s <= 0.0 {
            return 0.0;
        }
        let start = start_s.clamp(0.0, self.duration_s);
        let end = end_s.clamp(0.0, self.duration_s);
        if end <= start {
            return 0.0;
        }
        let first = ((start / self.hop_s).floor() as isize - 1).max(0) as usize;
        let last = ((end / self.hop_s).ceil() as usize + 1).min(self.active.len());
        let mut active_duration = 0.0;
        for i in first..last {
            if !self.active[i] {
                continue;
            }
            let frame_start = i as f64 * self.hop_s;
            let frame_end = (frame_start + self.frame_s).min(self.duration_s);
            let overlap = frame_end.min(end) - frame_start.max(start);
            if overlap > 0.0 {
                active_duration += overlap;
            }
        }
        (active_duration / (end - start)).clamp(0.0, 1.0)
    }
}

/// Raw metrics measured for one aligned reference line before thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineMetrics {
    pub confidence: Option<f32>,
    pub energy: f32,
}

/// Quality metrics for one aligned reference line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineQuality {
    /// Average CTC confidence of the line's words, or `None` when the aligner
    /// did not provide word confidences.
    pub confidence: Option<f32>,
    /// Duration-weighted vocal-activity ratio over the line's words (in `[0, 1]`).
    pub energy: f32,
    pub low_confidence: bool,
    pub low_energy: bool,
}

impl LineQuality {
    pub fn flagged(&self) -> bool {
        self.low_confidence || self.low_energy
    }
}

/// Evaluate one reference line's words against the configured thresholds.
///
/// `energy` is the duration-weighted average of [`VocalActivity::active_fraction`]
/// over each word's `[start_s, end_s]` (word times must be on the audio timeline,
/// i.e. before any `offset_ms` shift). Using word spans instead of the whole line
/// span keeps long intentional pauses inside a reference line from lowering the
/// score. When `activity` is `None` or the action is `Off`, energy checks are
/// disabled.
/// Measure a line's raw CTC confidence and vocal energy independent of any
/// thresholds. Energy is `0.0` when `activity` is `None`.
pub fn measure_line(words: &[&TimedWord], activity: Option<&VocalActivity>) -> LineMetrics {
    let confidences: Vec<f32> = words.iter().filter_map(|w| w.confidence).collect();
    let confidence = if confidences.is_empty() {
        None
    } else {
        Some((confidences.iter().sum::<f32>() / confidences.len() as f32).clamp(0.0, 1.0))
    };
    let energy = match activity {
        Some(activity) => {
            let mut weighted = 0.0f64;
            let mut weight = 0.0f64;
            for word in words {
                let duration = (word.end_s - word.start_s).max(0.0);
                if duration <= 0.0 {
                    continue;
                }
                weighted += activity.active_fraction(word.start_s, word.end_s) * duration;
                weight += duration;
            }
            if weight > 0.0 {
                (weighted / weight) as f32
            } else {
                0.0
            }
        }
        None => 0.0,
    };
    LineMetrics { confidence, energy }
}

/// Evaluate one reference line's words against the configured thresholds.
pub fn evaluate_line(
    words: &[&TimedWord],
    activity: Option<&VocalActivity>,
    config: &ReferenceQualityConfig,
) -> LineQuality {
    let metrics = measure_line(words, activity);
    let low_confidence = config.action != LowConfidenceAction::Off
        && config.min_confidence > 0.0
        && metrics
            .confidence
            .is_some_and(|c| c < config.min_confidence);
    let low_energy = config.action != LowConfidenceAction::Off
        && activity.is_some()
        && config.min_energy > 0.0
        && metrics.energy < config.min_energy;
    LineQuality {
        confidence: metrics.confidence,
        energy: metrics.energy,
        low_confidence,
        low_energy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(sr: u32, seconds: f64) -> Vec<f32> {
        let n = (seconds * sr as f64) as usize;
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.4)
            .collect()
    }

    #[test]
    fn activity_separates_silence_from_tone() {
        let sr = 16_000u32;
        let mut samples = vec![0.0f32; sr as usize];
        samples.extend(tone(sr, 1.0));
        let activity = VocalActivity::from_samples(&samples, sr);
        assert!(activity.active_fraction(0.1, 0.9) < 0.05);
        assert!(activity.active_fraction(1.1, 1.9) > 0.9);
        assert_eq!(activity.active_fraction(0.5, 0.5), 0.0);
        // Out-of-range ranges are clamped.
        assert_eq!(activity.active_fraction(5.0, 6.0), 0.0);
    }

    #[test]
    fn evaluate_line_flags_low_confidence_and_low_energy() {
        let sr = 16_000u32;
        let mut samples = vec![0.0f32; sr as usize];
        samples.extend(tone(sr, 1.0));
        let activity = VocalActivity::from_samples(&samples, sr);

        let silent_word = TimedWord::new("um", 0.1, 0.8).with_confidence(0.9);
        let sung_word = TimedWord::new("la", 1.1, 1.8).with_confidence(0.9);
        let low_conf_word = TimedWord::new("extra", 1.1, 1.8).with_confidence(0.1);

        let config = ReferenceQualityConfig::default();
        let q_silent = evaluate_line(&[&silent_word], Some(&activity), &config);
        assert!(!q_silent.low_confidence);
        assert!(q_silent.low_energy);
        assert!(q_silent.flagged());

        let q_sung = evaluate_line(&[&sung_word], Some(&activity), &config);
        assert!(!q_sung.flagged(), "{q_sung:?}");
        assert!(q_sung.energy > 0.9);

        let q_low_conf = evaluate_line(&[&low_conf_word], Some(&activity), &config);
        assert!(q_low_conf.low_confidence);
        assert!(!q_low_conf.low_energy);

        // Missing confidence is neutral for the confidence criterion.
        let unconfident = TimedWord::new("la", 1.1, 1.8);
        let q_na = evaluate_line(&[&unconfident], Some(&activity), &config);
        assert_eq!(q_na.confidence, None);
        assert!(!q_na.flagged(), "{q_na:?}");

        // Action Off disables checks, thresholds of 0 disable individual criteria.
        let off = ReferenceQualityConfig::new(LowConfidenceAction::Off);
        assert!(!evaluate_line(&[&low_conf_word], Some(&activity), &off).flagged());
        let no_conf = ReferenceQualityConfig::default().min_confidence(0.0);
        assert!(!evaluate_line(&[&low_conf_word], Some(&activity), &no_conf).low_confidence);
        let no_energy = ReferenceQualityConfig::default().min_energy(0.0);
        assert!(!evaluate_line(&[&silent_word], None, &no_energy).low_energy);
    }

    #[test]
    fn adaptive_thresholds_lower_only_for_low_scale_tracks() {
        let config = ReferenceQualityConfig::default();
        let high_scale = vec![
            LineMetrics {
                confidence: Some(0.80),
                energy: 0.90,
            },
            LineMetrics {
                confidence: Some(0.85),
                energy: 0.95,
            },
            LineMetrics {
                confidence: Some(0.90),
                energy: 0.85,
            },
            LineMetrics {
                confidence: Some(0.87),
                energy: 0.92,
            },
        ];
        let (conf, energy) = config.effective_thresholds(&high_scale);
        assert!((conf - 0.35).abs() < 1e-6);
        assert!((energy - 0.15).abs() < 1e-6);

        let low_scale = vec![
            LineMetrics {
                confidence: Some(0.22),
                energy: 0.35,
            },
            LineMetrics {
                confidence: Some(0.25),
                energy: 0.40,
            },
            LineMetrics {
                confidence: Some(0.24),
                energy: 0.36,
            },
            LineMetrics {
                confidence: Some(0.08),
                energy: 0.38,
            },
        ];
        let (conf, energy) = config.effective_thresholds(&low_scale);
        // p75 conf: 0.24 + 0.25*(0.25-0.24) = 0.2425 -> *0.5 = 0.12125
        // p75 energy: 0.38 + 0.25*(0.40-0.38) = 0.385 -> *0.25 = 0.09625
        assert!((conf - 0.12125).abs() < 1e-6, "{conf}");
        assert!((energy - 0.09625).abs() < 1e-4, "{energy}");
        // The 0.08 outlier is still below the adaptive threshold; normal low-scale
        // lines above 0.12125 are no longer flagged by the absolute 0.35 threshold.
        let calibrated = ReferenceQualityConfig::default()
            .min_confidence(conf)
            .min_energy(energy);
        let real = TimedWord::new("line", 0.0, 1.0).with_confidence(0.22);
        let fake = TimedWord::new("line", 0.0, 1.0).with_confidence(0.08);
        assert!(!evaluate_line(&[&real], None, &calibrated).low_confidence);
        assert!(evaluate_line(&[&fake], None, &calibrated).low_confidence);

        // Majority-fake track: median would be dragged down to 0.125 and miss
        // 0.10/0.15 fakes, while p75 (0.3375 * 0.5 = 0.16875) still flags them.
        let majority_fake = vec![
            LineMetrics {
                confidence: Some(0.05),
                energy: 0.9,
            },
            LineMetrics {
                confidence: Some(0.10),
                energy: 0.9,
            },
            LineMetrics {
                confidence: Some(0.15),
                energy: 0.9,
            },
            LineMetrics {
                confidence: Some(0.90),
                energy: 0.9,
            },
        ];
        let (conf, _) = config.effective_thresholds(&majority_fake);
        assert!((conf - 0.16875).abs() < 1e-4, "{conf}");
        let calibrated_fake = config.min_confidence(conf);
        for value in [0.05f32, 0.10, 0.15] {
            let word = TimedWord::new("fake", 0.0, 1.0).with_confidence(value);
            assert!(
                evaluate_line(&[&word], None, &calibrated_fake).low_confidence,
                "{value} should remain flagged with conf {conf}"
            );
        }

        // Too few lines: no adaptation. Relative factors of 0 disable adaptation.
        assert_eq!(config.effective_thresholds(&low_scale[..2]), (0.35, 0.15));
        let disabled = ReferenceQualityConfig::default()
            .relative_confidence(0.0)
            .relative_energy(0.0);
        assert_eq!(disabled.effective_thresholds(&low_scale), (0.35, 0.15));
    }

    #[test]
    fn parses_actions_and_validates_thresholds() {
        assert_eq!(
            LowConfidenceAction::parse("WARN").unwrap(),
            LowConfidenceAction::Warn
        );
        assert_eq!(
            LowConfidenceAction::parse("drop").unwrap(),
            LowConfidenceAction::Drop
        );
        assert_eq!(
            LowConfidenceAction::parse("off").unwrap(),
            LowConfidenceAction::Off
        );
        assert!(LowConfidenceAction::parse("bogus").is_err());
        assert!(ReferenceQualityConfig::default().validate().is_ok());
        assert!(
            ReferenceQualityConfig::default()
                .min_confidence(-0.1)
                .validate()
                .is_err()
        );
        assert!(
            ReferenceQualityConfig::default()
                .min_energy(f32::NAN)
                .validate()
                .is_err()
        );
        assert!(
            ReferenceQualityConfig::default()
                .fill_min_duration(-0.5)
                .validate()
                .is_err()
        );
        assert!(
            ReferenceQualityConfig::default()
                .relative_confidence(-0.1)
                .validate()
                .is_err()
        );
        assert!(
            ReferenceQualityConfig::default()
                .relative_energy(-0.1)
                .validate()
                .is_err()
        );
    }
}
