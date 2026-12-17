// SPDX-License-Identifier: MPL-2.0
//! Zero-config ray-traced acoustic occlusion and reverb mixer.
//!
//! Decoupled from `foreplay-render`: consumes plain [`AcousticEnvironmentSample`] snapshots
//! (such as those produced by `CwbvhBatchRaycaster::probe_acoustic_environment`) and applies
//! a zero-allocation real-time one-pole low-pass occlusion filter plus a pre-allocated circular
//! early-reflection / reverb delay line.

use std::f32::consts::TAU;

/// Acoustic environment measurements sampled from scene geometry.
///
/// Mirrors `foreplay_render::cwbvh_batch_ray::AcousticProbeSnapshot` field-for-field so
/// callers can bridge rendering and audio with zero crate dependency cycles.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AcousticEnvironmentSample {
    pub direct_occluded: bool,
    pub occlusion_factor: f32,
    pub mean_free_path_m: f32,
    pub open_sky_ratio: f32,
    pub estimated_rt60_secs: f32,
    pub early_reflection_delay_ms: f32,
}

impl AcousticEnvironmentSample {
    /// Open-air preset with unobstructed direct sound and minimal reflections.
    #[must_use]
    pub const fn open_air() -> Self {
        Self {
            direct_occluded: false,
            occlusion_factor: 0.0,
            mean_free_path_m: 30.0,
            open_sky_ratio: 1.0,
            estimated_rt60_secs: 0.05,
            early_reflection_delay_ms: 80.0,
        }
    }

    /// Enclosed room preset with a solid occluding wall between source and listener.
    #[must_use]
    pub const fn occluded_room() -> Self {
        Self {
            direct_occluded: true,
            occlusion_factor: 0.9,
            mean_free_path_m: 6.0,
            open_sky_ratio: 0.1,
            estimated_rt60_secs: 1.1,
            early_reflection_delay_ms: 12.0,
        }
    }
}

/// Real-time DSP filter parameters derived from an [`AcousticEnvironmentSample`].
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AcousticFilterParams {
    pub lowpass_cutoff_hz: f32,
    pub direct_gain: f32,
    pub wet_reverb_gain: f32,
    pub early_delay_samples: usize,
    pub feedback_decay: f32,
}

impl AcousticFilterParams {
    /// Derive bounded, BIBO-stable filter and reverb parameters from an acoustic sample.
    #[must_use]
    pub fn from_environment(
        env: &AcousticEnvironmentSample,
        sample_rate: f32,
        max_delay_samples: usize,
    ) -> Self {
        let sr = sample_rate.max(8_000.0);
        let raw_occ = env.occlusion_factor.clamp(0.0, 1.0);
        let eff_occ = if env.direct_occluded {
            raw_occ.max(0.25)
        } else {
            raw_occ
        };

        let max_cutoff = (sr * 0.45).min(18_000.0);
        let min_cutoff = 600.0_f32;
        let lowpass_cutoff_hz = max_cutoff * (min_cutoff / max_cutoff).powf(eff_occ);

        let direct_gain = (1.0 - 0.65 * eff_occ).clamp(0.1, 1.0);

        let enclosure = 1.0 - env.open_sky_ratio.clamp(0.0, 1.0);
        let wet_reverb_gain = (0.02 + 0.43 * enclosure).clamp(0.0, 0.5);

        let max_delay = max_delay_samples.max(1);
        let raw_delay = ((env.early_reflection_delay_ms.max(0.5) * 0.001) * sr).round() as usize;
        let early_delay_samples = raw_delay.clamp(1, max_delay);

        let delay_secs = (early_delay_samples as f32) / sr;
        let rt60 = env.estimated_rt60_secs.clamp(0.05, 6.0);
        let raw_decay = 10.0_f32.powf(-3.0 * delay_secs / rt60);
        let feedback_decay = (raw_decay * enclosure).clamp(0.0, 0.92);

        Self {
            lowpass_cutoff_hz,
            direct_gain,
            wet_reverb_gain,
            early_delay_samples,
            feedback_decay,
        }
    }
}

/// Zero-allocation real-time acoustic occlusion and early-reflection reverb mixer.
///
/// Combines a one-pole low-pass occlusion filter with a pre-allocated circular delay line.
/// Once constructed, [`Self::process_block_in_place`] performs zero heap allocations.
#[derive(Clone, Debug)]
pub struct AcousticRaytraceMixer {
    sample_rate: f32,
    lp_state: f32,
    reverb_lp_state: f32,
    delay_line: Vec<f32>,
    write_index: usize,
    last_params: AcousticFilterParams,
}

impl AcousticRaytraceMixer {
    /// Default pre-allocated circular delay buffer duration (250 ms).
    pub const DEFAULT_MAX_DELAY_MS: f32 = 250.0;

    /// Create a mixer with a pre-allocated 250 ms circular reverb delay line.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        Self::with_max_delay_ms(sample_rate, Self::DEFAULT_MAX_DELAY_MS)
    }

    /// Create a mixer with a custom pre-allocated circular delay line duration in milliseconds.
    #[must_use]
    pub fn with_max_delay_ms(sample_rate: f32, max_delay_ms: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let delay_samples = ((max_delay_ms.max(1.0) * 0.001) * sr).ceil() as usize;
        let buffer_len = delay_samples.max(2) + 1;
        Self {
            sample_rate: sr,
            lp_state: 0.0,
            reverb_lp_state: 0.0,
            delay_line: vec![0.0; buffer_len],
            write_index: 0,
            last_params: AcousticFilterParams::default(),
        }
    }

    /// Configured audio sample rate in Hz.
    #[inline]
    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Pre-allocated circular delay line length in samples.
    #[inline]
    #[must_use]
    pub fn delay_line_len(&self) -> usize {
        self.delay_line.len()
    }

    /// Filter parameters computed during the most recent [`Self::process_block_in_place`] call.
    #[inline]
    #[must_use]
    pub const fn last_params(&self) -> AcousticFilterParams {
        self.last_params
    }

    /// Reset internal filter states and clear the circular delay line without reallocating.
    pub fn reset(&mut self) {
        self.lp_state = 0.0;
        self.reverb_lp_state = 0.0;
        self.delay_line.fill(0.0);
        self.write_index = 0;
    }

    /// Compute DSP parameters for `env` using this mixer's sample rate and delay capacity.
    #[must_use]
    pub fn compute_filter_params(&self, env: &AcousticEnvironmentSample) -> AcousticFilterParams {
        let max_delay = self.delay_line.len().saturating_sub(1).max(1);
        AcousticFilterParams::from_environment(env, self.sample_rate, max_delay)
    }

    /// Process a mono audio block in-place with zero heap allocations.
    ///
    /// Applies one-pole low-pass occlusion filtering to the direct path and mixes in
    /// early reflections / feedback reverb from the pre-allocated circular delay line.
    pub fn process_block_in_place(
        &mut self,
        samples: &mut [f32],
        env: &AcousticEnvironmentSample,
    ) -> AcousticFilterParams {
        let params = self.compute_filter_params(env);
        self.last_params = params;

        let lp_alpha = if !env.direct_occluded && env.occlusion_factor <= 1e-4 {
            1.0
        } else {
            (1.0 - (-TAU * params.lowpass_cutoff_hz / self.sample_rate).exp()).clamp(0.0001, 1.0)
        };

        let buf_len = self.delay_line.len();
        let delay = params.early_delay_samples.min(buf_len.saturating_sub(1)).max(1);
        let direct_gain = params.direct_gain;
        let wet_gain = params.wet_reverb_gain;
        let feedback = params.feedback_decay;

        for sample in samples.iter_mut() {
            let dry_in = *sample;

            // One-pole low-pass occlusion filter on the direct signal path
            self.lp_state += lp_alpha * (dry_in - self.lp_state);
            let direct = self.lp_state * direct_gain;

            // Circular early-reflection / feedback reverb delay line
            let read_idx = (self.write_index + buf_len - delay) % buf_len;
            let delayed = self.delay_line[read_idx];

            // Gentle high-frequency damping inside the reverb feedback loop; feed the
            // occlusion-filtered signal so high frequencies do not bypass wall occlusion.
            self.reverb_lp_state += 0.5 * (delayed - self.reverb_lp_state);
            self.delay_line[self.write_index] = self.lp_state + self.reverb_lp_state * feedback;
            self.write_index = (self.write_index + 1) % buf_len;

            *sample = direct + delayed * wet_gain;
        }

        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_sine(freq_hz: f32, sample_rate: f32, num_samples: usize) -> Vec<f32> {
        (0..num_samples)
            .map(|i| (TAU * freq_hz * (i as f32) / sample_rate).sin())
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
        (sum_sq / samples.len() as f32).sqrt()
    }

    #[test]
    fn occluded_wall_attenuates_high_frequencies_and_breach_restores_brightness() {
        let sample_rate = 48_000.0;
        let mut mixer = AcousticRaytraceMixer::new(sample_rate);
        let initial_len = mixer.delay_line_len();
        let initial_ptr = mixer.delay_line.as_ptr();

        let occluded_env = AcousticEnvironmentSample::occluded_room();
        let open_env = AcousticEnvironmentSample::open_air();

        // High-frequency 6 kHz tone should be strongly muffled when occluded
        let mut high_occluded = generate_sine(6_000.0, sample_rate, 1024);
        let params_occ = mixer.process_block_in_place(&mut high_occluded, &occluded_env);
        assert!(params_occ.lowpass_cutoff_hz < 1_500.0);
        let rms_high_occluded = rms(&high_occluded[256..]);

        // Compare against a 200 Hz low-frequency tone under the same occlusion
        mixer.reset();
        let mut low_occluded = generate_sine(200.0, sample_rate, 1024);
        mixer.process_block_in_place(&mut low_occluded, &occluded_env);
        let rms_low_occluded = rms(&low_occluded[256..]);

        assert!(
            rms_high_occluded < rms_low_occluded * 0.5,
            "6 kHz occluded RMS ({rms_high_occluded}) must be strongly attenuated relative to 200 Hz ({rms_low_occluded})"
        );

        // Breach the wall -> open-air environment immediately restores bright 6 kHz direct audio
        mixer.reset();
        let mut high_breached = generate_sine(6_000.0, sample_rate, 1024);
        let params_open = mixer.process_block_in_place(&mut high_breached, &open_env);
        assert!(params_open.lowpass_cutoff_hz >= 17_000.0);
        assert!((params_open.direct_gain - 1.0).abs() < 1e-4);
        let rms_high_breached = rms(&high_breached[256..]);

        assert!(
            rms_high_breached > rms_high_occluded * 3.0,
            "breaching the wall must restore bright 6 kHz audio (breached={rms_high_breached}, occluded={rms_high_occluded})"
        );

        // Confirm zero reallocation of the pre-allocated delay line
        assert_eq!(mixer.delay_line_len(), initial_len);
        assert_eq!(mixer.delay_line.as_ptr(), initial_ptr);
    }

    #[test]
    fn circular_reverb_delay_line_produces_early_reflection_and_decays_stably() {
        let sample_rate = 48_000.0;
        let mut mixer = AcousticRaytraceMixer::new(sample_rate);
        let room = AcousticEnvironmentSample {
            direct_occluded: false,
            occlusion_factor: 0.0,
            mean_free_path_m: 8.0,
            open_sky_ratio: 0.0,
            estimated_rt60_secs: 0.8,
            early_reflection_delay_ms: 10.0,
        };

        // Feed a single impulse followed by silence
        let mut block = vec![0.0_f32; 2048];
        block[0] = 1.0;

        let params = mixer.process_block_in_place(&mut block, &room);
        assert_eq!(params.early_delay_samples, 480); // 10 ms at 48 kHz
        assert!(params.wet_reverb_gain > 0.3);
        assert!(params.feedback_decay > 0.0 && params.feedback_decay <= 0.92);

        // Early reflection should arrive at sample index 480
        let early_peak = block[480].abs();
        assert!(
            early_peak > 0.2,
            "expected early reflection impulse at sample 480, got {early_peak}"
        );

        // Subsequent feedback tail must decay monotonically and remain finite
        let mut tail = vec![0.0_f32; 4096];
        mixer.process_block_in_place(&mut tail, &room);
        assert!(tail.iter().all(|s| s.is_finite()));
        assert!(rms(&tail[2048..]) < rms(&tail[..2048]));
    }
}
