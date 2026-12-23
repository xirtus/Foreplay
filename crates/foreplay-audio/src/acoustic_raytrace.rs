// SPDX-License-Identifier: MPL-2.0
//! Zero-config ray-traced acoustic occlusion and reverb mixer.
//!
//! Decoupled from `foreplay-render`: consumes plain [`AcousticEnvironmentSample`] snapshots
//! (such as those produced by `CwbvhBatchRaycaster::probe_acoustic_environment`) and applies
//! a zero-allocation real-time one-pole low-pass occlusion filter plus a pre-allocated circular
//! early-reflection / reverb delay line.

use crate::klank_canopy::CanopyAcousticFieldReport;
use bevy_math::Vec3;
use foreplay_core::causal_field::{GaussianKernel3, WorldField, WorldFieldCell32};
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

    /// Derive an [`AcousticEnvironmentSample`] directly from a ray-traced
    /// [`CanopyAcousticFieldReport`] (`klank_canopy`).
    #[must_use]
    pub fn from_canopy_report(report: &CanopyAcousticFieldReport) -> Self {
        let hf_atten = (1.0 - report.band_transmission[2]).clamp(0.0, 1.0);
        let air_atten = (1.0 - report.air_hf_attenuation).clamp(0.0, 1.0);
        let occlusion_factor = (hf_atten * 0.72 + air_atten * 0.28).clamp(0.0, 0.96);
        Self {
            direct_occluded: report.band_transmission[1] < 0.45,
            occlusion_factor,
            mean_free_path_m: report.mean_free_path_m.clamp(1.0, 120.0),
            open_sky_ratio: report.open_sky_ratio.clamp(0.0, 1.0),
            estimated_rt60_secs: report.estimated_rt60_secs.clamp(0.05, 6.0),
            early_reflection_delay_ms: report.wet_cliff_delay_ms.clamp(2.0, 320.0),
        }
    }

    /// Modulate an existing [`AcousticEnvironmentSample`] by a live [`WorldFieldCell32`]
    /// (`moisture`, `temperature`, `carbonization`) for fog/air HF damping, wet-wall
    /// reflectivity, and fire-cleared openness.
    #[must_use]
    pub fn modulated_by_causal_cell(self, cell: &WorldFieldCell32) -> Self {
        let moist = cell.moisture().clamp(0.0, 1.0);
        let temp = cell.temperature_c().clamp(-40.0, 1200.0);
        let char_f = cell.carbonization().clamp(0.0, 1.0);
        let fog_factor = (moist * (1.0 + ((-temp + 15.0) / 35.0).clamp(0.0, 0.8))).clamp(0.0, 1.5);
        let extra_hf_occ = (fog_factor * 0.22 + char_f * 0.06).clamp(0.0, 0.45);
        let occ =
            (self.occlusion_factor + (1.0 - self.occlusion_factor) * extra_hf_occ).clamp(0.0, 1.0);
        let rt60_scale = (1.0 - 0.38 * moist + 0.14 * char_f).clamp(0.35, 1.35);
        // Speed-of-sound temperature correction relative to 20 C (343 m/s)
        let c_ratio = 343.0 / (331.3 + 0.606 * temp.clamp(-40.0, 80.0)).clamp(300.0, 390.0);
        Self {
            direct_occluded: self.direct_occluded,
            occlusion_factor: occ,
            mean_free_path_m: self.mean_free_path_m,
            open_sky_ratio: self.open_sky_ratio,
            estimated_rt60_secs: (self.estimated_rt60_secs * rt60_scale).clamp(0.05, 6.0),
            early_reflection_delay_ms: (self.early_reflection_delay_ms * c_ratio).clamp(0.5, 320.0),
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

/// Bounded participating-medium response with authored pressure attenuation at DC and Nyquist.
/// Solid occluders, reflected travel paths, and the room impulse response come from the geometry.
#[derive(Clone, Copy, Debug)]
pub struct GaussianAcousticAbsorber {
    kernel: GaussianKernel3,
    low_pressure_db_per_m: f64,
    high_pressure_db_per_m: f64,
}

impl GaussianAcousticAbsorber {
    pub fn new(kernel: GaussianKernel3, low_db_per_m: f64, high_db_per_m: f64) -> Option<Self> {
        if !low_db_per_m.is_finite()
            || !high_db_per_m.is_finite()
            || low_db_per_m < 0.0
            || high_db_per_m < low_db_per_m
        {
            return None;
        }
        Some(Self {
            kernel,
            low_pressure_db_per_m: low_db_per_m,
            high_pressure_db_per_m: high_db_per_m,
        })
    }
}

/// Direct sound through one finite source-to-listener segment. Evaluate outside the mixer callback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAcousticPath {
    low_pressure_gain: f32,
    high_relative_gain: f32,
}

impl GaussianAcousticPath {
    pub fn evaluate(
        source_m: Vec3,
        listener_m: Vec3,
        absorbers: &[GaussianAcousticAbsorber],
    ) -> Option<Self> {
        if !source_m.is_finite() || !listener_m.is_finite() {
            return None;
        }
        let mut low_loss_db = 0.0;
        let mut extra_high_loss_db = 0.0;
        for absorber in absorbers {
            let distance = absorber.kernel.segment_integral(source_m, listener_m)?;
            low_loss_db += distance * absorber.low_pressure_db_per_m;
            extra_high_loss_db +=
                distance * (absorber.high_pressure_db_per_m - absorber.low_pressure_db_per_m);
        }
        Some(Self {
            low_pressure_gain: 10.0_f64.powf(-low_loss_db / 20.0) as f32,
            high_relative_gain: 10.0_f64.powf(-extra_high_loss_db / 20.0) as f32,
        })
    }

    #[must_use]
    pub fn pressure_gains(self) -> [f32; 2] {
        [
            self.low_pressure_gain,
            self.low_pressure_gain * self.high_relative_gain,
        ]
    }
}

impl AcousticFilterParams {
    /// Derive bounded, BIBO-stable filter and reverb parameters from an acoustic sample.
    #[must_use]
    pub fn from_environment(
        env: &AcousticEnvironmentSample,
        sample_rate: f32,
        max_delay_samples: usize,
    ) -> Self {
        Self::from_causal_environment(env, None, sample_rate, max_delay_samples)
    }

    /// Derive bounded, BIBO-stable filter and reverb parameters coupled to an optional
    /// live [`WorldFieldCell32`] (`moisture`, `temperature_c`, `carbonization`).
    #[must_use]
    pub fn from_causal_environment(
        env: &AcousticEnvironmentSample,
        air_cell: Option<&WorldFieldCell32>,
        sample_rate: f32,
        max_delay_samples: usize,
    ) -> Self {
        let effective_env = air_cell.map_or(*env, |c| env.modulated_by_causal_cell(c));
        let sr = sample_rate.max(8_000.0);
        let raw_occ = effective_env.occlusion_factor.clamp(0.0, 1.0);
        let eff_occ = if effective_env.direct_occluded {
            raw_occ.max(0.25)
        } else {
            raw_occ
        };

        let max_cutoff = (sr * 0.45).min(18_000.0);
        let min_cutoff = 600.0_f32;
        let lowpass_cutoff_hz = max_cutoff * (min_cutoff / max_cutoff).powf(eff_occ);

        let direct_gain = (1.0 - 0.65 * eff_occ).clamp(0.1, 1.0);

        let enclosure = 1.0 - effective_env.open_sky_ratio.clamp(0.0, 1.0);
        let wet_reverb_gain = (0.02 + 0.43 * enclosure).clamp(0.0, 0.5);

        let max_delay = max_delay_samples.max(1);
        let raw_delay =
            ((effective_env.early_reflection_delay_ms.max(0.5) * 0.001) * sr).round() as usize;
        let early_delay_samples = raw_delay.clamp(1, max_delay);

        let delay_secs = (early_delay_samples as f32) / sr;
        let rt60 = effective_env.estimated_rt60_secs.clamp(0.05, 6.0);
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
    medium_lp_state: f32,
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
            medium_lp_state: 0.0,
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
        self.medium_lp_state = 0.0;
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

    /// Compute DSP parameters for `env` modulated by a live [`WorldField`] cell at `listener_pos`.
    #[must_use]
    pub fn compute_causal_filter_params(
        &self,
        env: &AcousticEnvironmentSample,
        field: &WorldField,
        listener_pos: Vec3,
    ) -> AcousticFilterParams {
        let max_delay = self.delay_line.len().saturating_sub(1).max(1);
        let cell = field.get_cell(field.world_to_cell(listener_pos));
        AcousticFilterParams::from_causal_environment(env, cell, self.sample_rate, max_delay)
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
        let bypass_lp = !env.direct_occluded && env.occlusion_factor <= 1e-4;
        self.process_with_params(samples, params, bypass_lp, None);
        params
    }

    /// Process a mono audio block in-place coupled to a [`WorldField`] air/fog cell at
    /// `listener_pos` with zero heap allocations.
    pub fn process_block_with_causal_field(
        &mut self,
        samples: &mut [f32],
        env: &AcousticEnvironmentSample,
        field: &WorldField,
        listener_pos: Vec3,
    ) -> AcousticFilterParams {
        let cell = field.get_cell(field.world_to_cell(listener_pos));
        let eff_env = cell.map_or(*env, |c| env.modulated_by_causal_cell(c));
        let params = self.compute_filter_params(&eff_env);
        let bypass_lp = !eff_env.direct_occluded && eff_env.occlusion_factor <= 1e-4;
        self.process_with_params(samples, params, bypass_lp, None);
        params
    }

    /// Apply a precomputed Gaussian medium to the direct path while retaining geometry-based reflections.
    pub fn process_block_with_gaussian_path(
        &mut self,
        samples: &mut [f32],
        env: &AcousticEnvironmentSample,
        path: GaussianAcousticPath,
    ) -> AcousticFilterParams {
        let params = self.compute_filter_params(env);
        let bypass_lp = !env.direct_occluded && env.occlusion_factor <= 1e-4;
        self.process_with_params(samples, params, bypass_lp, Some(path));
        params
    }

    /// Process a mono audio block in-place using a ray-traced [`CanopyAcousticFieldReport`].
    pub fn process_canopy_block_in_place(
        &mut self,
        samples: &mut [f32],
        report: &CanopyAcousticFieldReport,
    ) -> AcousticFilterParams {
        let env = AcousticEnvironmentSample::from_canopy_report(report);
        self.process_block_in_place(samples, &env)
    }

    fn process_with_params(
        &mut self,
        samples: &mut [f32],
        params: AcousticFilterParams,
        bypass_lp: bool,
        path: Option<GaussianAcousticPath>,
    ) {
        self.last_params = params;

        let lp_alpha = if bypass_lp {
            1.0
        } else {
            (1.0 - (-TAU * params.lowpass_cutoff_hz / self.sample_rate).exp()).clamp(0.0001, 1.0)
        };

        let buf_len = self.delay_line.len();
        let delay = params
            .early_delay_samples
            .min(buf_len.saturating_sub(1))
            .max(1);
        let direct_gain = params.direct_gain;
        let medium = path
            .filter(|path| path.low_pressure_gain != 1.0 || path.high_relative_gain != 1.0)
            .map(|path| {
                let ratio = path.high_relative_gain;
                // One pole with gain at Nyquist equal to alpha / (2 - alpha).
                let alpha = (2.0 * ratio / (1.0 + ratio)).max(1.0e-6);
                (alpha, path.low_pressure_gain)
            });
        let wet_gain = params.wet_reverb_gain;
        let feedback = params.feedback_decay;

        for sample in samples.iter_mut() {
            let dry_in = if sample.is_finite() { *sample } else { 0.0 };

            // One-pole low-pass occlusion filter on the direct signal path
            self.lp_state += lp_alpha * (dry_in - self.lp_state);
            let direct = if let Some((alpha, medium_gain)) = medium {
                self.medium_lp_state += alpha * (self.lp_state - self.medium_lp_state);
                self.medium_lp_state * medium_gain * direct_gain
            } else {
                self.lp_state * direct_gain
            };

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
        if medium.is_none() {
            self.medium_lp_state = self.lp_state;
        }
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
    fn gaussian_acoustic_path_matches_segment_quadrature_and_direct_pressure() {
        use bevy_math::Quat;

        let kernel = GaussianKernel3::new(
            Vec3::new(0.15, 0.0, 0.1),
            Vec3::new(0.9, 1.2, 0.8),
            Quat::from_rotation_y(0.7),
        )
        .unwrap();
        let source = Vec3::new(-3.0, 0.1, -0.15);
        let listener = Vec3::new(4.0, 0.2, 0.3);
        let first = GaussianAcousticAbsorber::new(kernel, 1.25, 5.0).unwrap();
        let second = GaussianAcousticAbsorber::new(kernel, 0.75, 3.0).unwrap();
        let path = GaussianAcousticPath::evaluate(source, listener, &[first, second]).unwrap();
        assert!(GaussianAcousticAbsorber::new(kernel, 1.0, 0.5).is_none());
        assert_eq!(
            path,
            GaussianAcousticPath::evaluate(listener, source, &[second, first]).unwrap()
        );
        let midpoint_count = 8192;
        let column = (0..midpoint_count)
            .map(|i| {
                let position = source.lerp(listener, (i as f32 + 0.5) / midpoint_count as f32);
                kernel.value_and_gradient(position).unwrap().0
            })
            .sum::<f64>()
            * f64::from(source.distance(listener))
            / f64::from(midpoint_count);
        let expected = [2.0, 8.0].map(|density| 10.0_f64.powf(-column * density / 20.0) as f32);
        for (actual, expected) in path.pressure_gains().into_iter().zip(expected) {
            assert!((actual - expected).abs() < 2.0e-6);
        }

        let mut mixer = AcousticRaytraceMixer::new(48_000.0);
        let env = AcousticEnvironmentSample::open_air();
        let mut low = vec![1.0; 1024];
        let params = mixer.process_block_with_gaussian_path(&mut low, &env, path);
        assert_eq!(params, mixer.compute_filter_params(&env));
        mixer.reset();
        let mut high: Vec<_> = (0..1024)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        mixer.process_block_with_gaussian_path(&mut high, &env, path);
        let measured = [rms(&low[512..]), rms(&high[512..])];
        assert!((measured[0] - expected[0]).abs() < 2.0e-6);
        assert!((measured[1] - expected[1]).abs() < 2.0e-6);
        let empty = GaussianAcousticPath::evaluate(source, listener, &[]).unwrap();
        mixer.reset();
        let mut dry = generate_sine(3000.0, 48_000.0, 1024);
        let mut baseline = dry.clone();
        mixer.process_block_with_gaussian_path(&mut dry, &env, empty);
        mixer.reset();
        mixer.process_block_in_place(&mut baseline, &env);
        assert_eq!(dry, baseline);
        println!("Gaussian acoustic column {column:.6} m; measured pressure gain {measured:?}");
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

    #[test]
    fn causal_world_field_fog_and_canopy_report_modulate_raytrace_mixer() {
        use foreplay_core::causal_field::{FieldCellCoord, PhysTalkCommand, ResponseCardId};

        let sample_rate = 48_000.0;
        let mut mixer = AcousticRaytraceMixer::new(sample_rate);
        let initial_ptr = mixer.delay_line.as_ptr();

        let mut field = WorldField::new(1.0);
        let listener_pos = Vec3::new(0.5, 0.5, 0.5);
        let mut dry_cell = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 24.0);
        dry_cell.set_moisture(0.05);
        field.set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, dry_cell);

        let base_env = AcousticEnvironmentSample {
            direct_occluded: false,
            occlusion_factor: 0.1,
            mean_free_path_m: 14.0,
            open_sky_ratio: 0.35,
            estimated_rt60_secs: 0.65,
            early_reflection_delay_ms: 18.0,
        };

        let mut dry_6k = generate_sine(6_000.0, sample_rate, 1024);
        let dry_params =
            mixer.process_block_with_causal_field(&mut dry_6k, &base_env, &field, listener_pos);
        let dry_rms = rms(&dry_6k[256..]);

        // Inject cold mist/moisture via PhysTalkCommand::InjectMoisture
        field.apply_command(&PhysTalkCommand::InjectMoisture {
            center: listener_pos,
            radius_m: 3.0,
            delta_moisture: 0.90,
            delta_water_depth_m: 0.0,
        });
        field.apply_command(&PhysTalkCommand::InjectHeat {
            center: listener_pos,
            radius_m: 3.0,
            delta_temp_c: -22.0,
            max_temp_c: 5.0,
        });

        mixer.reset();
        let mut foggy_6k = generate_sine(6_000.0, sample_rate, 1024);
        let fog_params =
            mixer.process_block_with_causal_field(&mut foggy_6k, &base_env, &field, listener_pos);
        let fog_rms = rms(&foggy_6k[256..]);

        assert!(
            fog_params.lowpass_cutoff_hz < dry_params.lowpass_cutoff_hz,
            "cold humid fog must lower HF cutoff: dry={}, fog={}",
            dry_params.lowpass_cutoff_hz,
            fog_params.lowpass_cutoff_hz
        );
        assert!(
            fog_params.feedback_decay < dry_params.feedback_decay,
            "humid fog must damp reverb decay: dry={}, fog={}",
            dry_params.feedback_decay,
            fog_params.feedback_decay
        );
        assert!(fog_rms < dry_rms);
        assert!(foggy_6k.iter().all(|s| s.is_finite()));
        assert_eq!(mixer.delay_line.as_ptr(), initial_ptr);

        // Bridge CanopyAcousticFieldReport into AcousticRaytraceMixer
        let report = CanopyAcousticFieldReport {
            band_transmission: [0.85, 0.42, 0.18],
            open_sky_ratio: 0.2,
            estimated_rt60_secs: 0.52,
            wet_cliff_delay_ms: 24.0,
            air_hf_attenuation: 0.65,
            mean_free_path_m: 11.0,
            ..CanopyAcousticFieldReport::default()
        };
        let mut block = generate_sine(1_200.0, sample_rate, 512);
        let canopy_params = mixer.process_canopy_block_in_place(&mut block, &report);
        assert!(canopy_params.lowpass_cutoff_hz < 8_000.0);
        assert!(block.iter().all(|s| s.is_finite()));
    }
}
