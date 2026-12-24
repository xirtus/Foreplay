// SPDX-License-Identifier: GPL-3.0-only
//! Visual fidelity and composite efficiency gate for TMEM-Zero experiments.

use std::num::NonZeroU64;

use flip_rs::{DEFAULT_PPD, RgbImage, ldr_flip};
use foreplay_render::compute_ssim_rgba8;

/// One view of the reference and candidate, captured at the same settings.
#[derive(Clone, Copy, Debug)]
pub struct TmemVisualSample<'a> {
    pub width: u32,
    pub height: u32,
    /// Tightly packed, row-major sRGB RGBA8. Alpha is excluded from both metrics.
    pub baseline_rgba8: &'a [u8],
    /// Tightly packed, row-major sRGB RGBA8. Alpha is excluded from both metrics.
    pub candidate_rgba8: &'a [u8],
}

/// Measured resident bytes and comparable elapsed time for one implementation.
#[derive(Clone, Copy, Debug)]
pub struct TmemVisualWork {
    pub bytes: NonZeroU64,
    pub nanoseconds: NonZeroU64,
}

/// Measurements for the same workload under fixed benchmark conditions.
#[derive(Clone, Copy, Debug)]
pub struct TmemVisualComparison {
    pub baseline: TmemVisualWork,
    pub candidate: TmemVisualWork,
}

/// Visual evidence for the TMEM-Zero A/B gate in roadmap section 5.4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TmemVisualReport {
    pub lowest_ssim: f64,
    pub highest_mean_flip: f32,
    pub composite_efficiency: f64,
    pub sample_count: usize,
}

/// Perceptual scores for captures, including backends without GPU timestamps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TmemVisualFidelity {
    pub lowest_ssim: f64,
    pub highest_mean_flip: f32,
    pub sample_count: usize,
}

/// Invalid or absent evidence for an A/B comparison.
#[derive(Debug)]
pub enum TmemVisualError {
    NoSamples,
    InvalidFrame {
        sample_index: usize,
    },
    Flip {
        sample_index: usize,
        error: flip_rs::FlipError,
    },
}

impl std::fmt::Display for TmemVisualError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSamples => out.write_str("no visual comparison samples"),
            Self::InvalidFrame { sample_index } => {
                write!(out, "invalid RGBA8 frame at sample {sample_index}")
            }
            Self::Flip {
                sample_index,
                error,
            } => write!(out, "FLIP failed at sample {sample_index}: {error}"),
        }
    }
}

impl std::error::Error for TmemVisualError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Flip { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl TmemVisualComparison {
    /// Compute worst-view SSIM and mean FLIP using the FLIP reference viewing
    /// distance, and compute the byte-by-time efficiency ratio.
    ///
    /// # Errors
    ///
    /// Requires at least one sample with valid, equal-size RGBA8 frames and a
    /// successful FLIP evaluation for every view.
    pub fn evaluate(
        self,
        samples: &[TmemVisualSample<'_>],
    ) -> Result<TmemVisualReport, TmemVisualError> {
        let scores = TmemVisualFidelity::measure(samples)?;
        Ok(TmemVisualReport {
            lowest_ssim: scores.lowest_ssim,
            highest_mean_flip: scores.highest_mean_flip,
            composite_efficiency: (self.baseline.bytes.get() as f64
                / self.candidate.bytes.get() as f64)
                * (self.baseline.nanoseconds.get() as f64
                    / self.candidate.nanoseconds.get() as f64),
            sample_count: scores.sample_count,
        })
    }
}

impl TmemVisualFidelity {
    /// Compare reference and candidate frames independently of timing.
    pub fn measure(samples: &[TmemVisualSample<'_>]) -> Result<Self, TmemVisualError> {
        if samples.is_empty() {
            return Err(TmemVisualError::NoSamples);
        }

        let mut lowest_ssim = 1.0_f64;
        let mut highest_mean_flip = 0.0_f32;
        for (sample_index, sample) in samples.iter().enumerate() {
            let width = sample.width as usize;
            let height = sample.height as usize;
            let bytes = width
                .checked_mul(height)
                .and_then(|pixels| pixels.checked_mul(4));
            if width == 0
                || height == 0
                || bytes != Some(sample.baseline_rgba8.len())
                || bytes != Some(sample.candidate_rgba8.len())
            {
                return Err(TmemVisualError::InvalidFrame { sample_index });
            }
            let rgb = |rgba: &[u8]| {
                let pixels = rgba
                    .chunks_exact(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                RgbImage::new(width, height, pixels)
            };
            let flip = (|| {
                let reference = rgb(sample.baseline_rgba8)?;
                let candidate = rgb(sample.candidate_rgba8)?;
                ldr_flip(&reference, &candidate, DEFAULT_PPD)
            })()
            .map_err(|error| TmemVisualError::Flip {
                sample_index,
                error,
            })?;

            let ssim = compute_ssim_rgba8(
                sample.baseline_rgba8,
                sample.candidate_rgba8,
                sample.width,
                sample.height,
            );
            let mean_flip = flip.statistics().mean;
            if !ssim.is_finite() || !mean_flip.is_finite() {
                return Err(TmemVisualError::InvalidFrame { sample_index });
            }
            lowest_ssim = lowest_ssim.min(ssim);
            highest_mean_flip = highest_mean_flip.max(mean_flip);
        }

        Ok(Self {
            lowest_ssim,
            highest_mean_flip,
            sample_count: samples.len(),
        })
    }
}

impl TmemVisualReport {
    /// Whether the measured visual and efficiency subset of the A/B gate passes.
    #[must_use]
    pub fn passes_visual_efficiency(&self) -> bool {
        self.sample_count > 0
            && self.lowest_ssim >= 0.970
            && self.highest_mean_flip <= 0.050
            && self.composite_efficiency >= 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comparison(baseline_bytes: u64) -> TmemVisualComparison {
        TmemVisualComparison {
            baseline: TmemVisualWork {
                bytes: NonZeroU64::new(baseline_bytes).unwrap(),
                nanoseconds: NonZeroU64::new(100).unwrap(),
            },
            candidate: TmemVisualWork {
                bytes: NonZeroU64::new(10).unwrap(),
                nanoseconds: NonZeroU64::new(10).unwrap(),
            },
        }
    }

    #[test]
    fn tmem_visual_reports_worst_view_and_rejects_low_efficiency() {
        let a = [0; 64 * 4];
        let b = [255; 64 * 4];
        let matched = TmemVisualSample {
            width: 8,
            height: 8,
            baseline_rgba8: &a,
            candidate_rgba8: &a,
        };
        let different = TmemVisualSample {
            candidate_rgba8: &b,
            ..matched
        };
        let identical = comparison(100).evaluate(&[matched]).unwrap();
        assert_eq!(identical.lowest_ssim, 1.0);
        assert!(identical.highest_mean_flip < 1.0e-6);
        assert_eq!(identical.composite_efficiency, 100.0);
        assert!(identical.passes_visual_efficiency());
        let mixed = comparison(100).evaluate(&[matched, different]).unwrap();
        assert_eq!(mixed.sample_count, 2);
        assert!(mixed.lowest_ssim < 0.970);
        assert!(mixed.highest_mean_flip > 0.050);
        assert!(!mixed.passes_visual_efficiency());
        assert!(
            !comparison(99)
                .evaluate(&[matched])
                .unwrap()
                .passes_visual_efficiency()
        );
    }

    #[test]
    fn tmem_visual_rejects_missing_or_malformed_evidence() {
        assert!(matches!(
            comparison(100).evaluate(&[]),
            Err(TmemVisualError::NoSamples)
        ));
        let invalid = TmemVisualSample {
            width: u32::MAX,
            height: u32::MAX,
            baseline_rgba8: &[],
            candidate_rgba8: &[],
        };
        assert!(matches!(
            comparison(100).evaluate(&[invalid]),
            Err(TmemVisualError::InvalidFrame { sample_index: 0 })
        ));
    }
}
