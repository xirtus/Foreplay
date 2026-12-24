// SPDX-License-Identifier: MPL-2.0
//! Godot 4 Parity & Binaural 3D Spatial Audio Processing (`AudioStreamPlayer3D`, `AudioListener3D`, `Area3D` Reverb Zones).
//!
//! Clean-room `MPL-2.0` implementation covering:
//! - Distance attenuation models (`Inverse`, `InverseSquare`, `Logarithmic`, `Disabled`)
//! - Equal-power azimuth panning ($g_L^2 + g_R^2 = 1.0$)
//! - Radial source + listener Doppler pitch shift with fractional-delay resampling & safe clamping
//! - Binaural Woodworth Interaural Time Difference (ITD) micro-delay + spherical head-shadow LPF
//! - Distance-dependent atmospheric air-absorption LPF
//! - `Area3D` Acoustic Reverb Zone SDF containment & smooth bus-send crossfade blending
//!
//! Mirrors `AudioStreamPlayer3D` (`scene/3d/audio_stream_player_3d.h`),
//! `AudioListener3D` (`scene/3d/audio_listener_3d.h`), and
//! `Area3D` audio/reverb bus overrides (`scene/3d/area_3d.h`).

use crate::db_to_linear;
use crate::effects::{AudioEffect, AudioEffectReverb};
use bevy_math::{Quat, Vec3};
use std::collections::BTreeMap;
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

/// Default sample rate for 3D spatial DSP delay lines and filters (48 kHz).
pub const DEFAULT_SPATIAL_SAMPLE_RATE: f32 = 48_000.0;

#[inline]
fn sanitize_f32(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-24 {
        0.0
    } else {
        x.clamp(-1e6, 1e6)
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_f32(v.x, 0.0),
        sanitize_f32(v.y, 0.0),
        sanitize_f32(v.z, 0.0),
    )
}

#[inline]
fn read_delay_linear(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
    let len = buf.len();
    if len == 0 {
        return 0.0;
    }
    let max_d = (len.saturating_sub(2)) as f32;
    let d = sanitize_f32(delay_samples, 0.0).clamp(0.0, max_d);
    let d_int = d.floor() as usize;
    let frac = d - (d_int as f32);
    let idx0 = (write_idx + len - d_int) % len;
    let idx1 = (write_idx + len - (d_int + 1)) % len;
    buf[idx0] * (1.0 - frac) + buf[idx1] * frac
}

/// Distance attenuation models matching Godot 4 `AudioStreamPlayer3D.AttenuationModel`.
///
/// Mirrors `AudioStreamPlayer3D::AttenuationModel` (`scene/3d/audio_stream_player_3d.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AttenuationModel {
    /// Inverse distance attenuation ($1 / d$).
    #[default]
    InverseDistance,
    /// Inverse square distance attenuation ($1 / d^2$, physically accurate sound pressure roll-off).
    InverseSquareDistance,
    /// Logarithmic roll-off curve.
    Logarithmic,
    /// No distance attenuation (constant 0 dB regardless of distance).
    Disabled,
}

/// 3D audio listener representing ears in the virtual world (Godot 4 `AudioListener3D`).
///
/// Mirrors `AudioListener3D` (`scene/3d/audio_listener_3d.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AudioListener3D {
    /// World position of the listener.
    pub position: Vec3,
    /// Forward orientation vector (default `(0.0, 0.0, -1.0)`).
    pub forward: Vec3,
    /// Up orientation vector (default `(0.0, 1.0, 0.0)`).
    pub up: Vec3,
    /// Linear velocity vector for Doppler calculation in m/s.
    pub velocity: Vec3,
}

impl Default for AudioListener3D {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
        }
    }
}

impl AudioListener3D {
    /// Create a new 3D audio listener with position and orientation.
    #[must_use]
    pub fn new(position: Vec3, forward: Vec3, up: Vec3) -> Self {
        Self {
            position: sanitize_vec3(position),
            forward: sanitize_vec3(forward).normalize_or_zero(),
            up: sanitize_vec3(up).normalize_or_zero(),
            velocity: Vec3::ZERO,
        }
    }

    /// Compute the right-hand orthogonal vector.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        let fwd = sanitize_vec3(self.forward);
        let up = sanitize_vec3(self.up);
        let f = if fwd.length_squared() > 1e-6 {
            fwd.normalize()
        } else {
            Vec3::NEG_Z
        };
        let u = if up.length_squared() > 1e-6 {
            up.normalize()
        } else {
            Vec3::Y
        };
        f.cross(u).normalize_or_zero()
    }
}

/// 3D positional audio stream emitter with binaural ITD, head-shadow, air absorption,
/// and fractional-delay Doppler pitch shifting (`AudioStreamPlayer3D`).
///
/// Mirrors `AudioStreamPlayer3D` (`scene/3d/audio_stream_player_3d.h`).
#[derive(Clone, Debug)]
pub struct AudioStreamPlayer3D {
    /// World position of the emitter.
    pub position: Vec3,
    /// Forward emission orientation vector.
    pub forward: Vec3,
    /// Linear velocity vector for Doppler calculation in m/s.
    pub velocity: Vec3,
    /// Reference distance at which attenuation begins (Godot `unit_size`, default 1.0).
    pub unit_size: f32,
    /// Maximum distance beyond which audio is silent or clamped (default 100.0).
    pub max_distance: f32,
    /// Roll-off factor governing attenuation steepness (default 1.0).
    pub rolloff: f32,
    /// Attenuation curve model.
    pub attenuation_model: AttenuationModel,
    /// Whether Doppler frequency tracking & fractional pitch resampling is enabled.
    pub doppler_tracking: bool,
    /// Speed of sound in meters per second (default 343.0 m/s at 20°C).
    pub speed_of_sound: f32,
    /// Minimum clamped Doppler pitch multiplier (default `0.1`).
    pub doppler_min_pitch: f32,
    /// Maximum clamped Doppler pitch multiplier (default `5.0`).
    pub doppler_max_pitch: f32,
    /// Inner cone angle in degrees (default 180.0, omni-directional if >= 180.0).
    pub emission_angle_degrees: f32,
    /// Attenuation applied outside the emission cone in decibels (default -12.0 dB).
    pub emission_angle_filter_attenuation_db: f32,
    /// Whether high-frequency air absorption damping is active.
    pub air_absorption_enabled: bool,
    /// Air absorption attenuation strength coefficient (default 0.05).
    pub air_absorption_rolloff: f32,
    /// Whether binaural Woodworth ITD micro-delay and head-shadow filtering are active.
    pub binaural_enabled: bool,
    /// Effective spherical head radius in meters for Woodworth ITD (default `0.0875 m`).
    pub head_radius_m: f32,
    /// Contralateral head-shadow intensity in `0.0..=1.0` (default `1.0`).
    pub head_shadow_strength: f32,
    /// Audio sample rate in Hz used for ITD, head-shadow, and Doppler DSP (default `48_000.0`).
    pub sample_rate: f32,
    // Stateful one-pole air absorption LPF memory
    prev_filter_l: f32,
    prev_filter_r: f32,
    // Stateful one-pole contralateral head-shadow LPF memory
    shadow_filter_l: f32,
    shadow_filter_r: f32,
    // Binaural ITD circular delay buffer (mono pre-ear signal)
    itd_buf: Vec<f32>,
    itd_write_idx: usize,
    // Doppler fractional delay line + click-free crossfade wrap state
    doppler_buf: Vec<f32>,
    doppler_write_idx: usize,
    doppler_samples_written: usize,
    doppler_delay: f32,
    doppler_old_delay: f32,
    doppler_xfade_rem: usize,
}

impl Default for AudioStreamPlayer3D {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioStreamPlayer3D {
    const DOPPLER_BUF_LEN: usize = 8192;
    const DOPPLER_INIT_DELAY: f32 = 1024.0;
    const ITD_BUF_LEN: usize = 512;

    /// Initialize a 3D audio emitter with default Godot 4 + binaural acoustics.
    #[must_use]
    pub fn new() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            velocity: Vec3::ZERO,
            unit_size: 1.0,
            max_distance: 100.0,
            rolloff: 1.0,
            attenuation_model: AttenuationModel::InverseDistance,
            doppler_tracking: false,
            speed_of_sound: 343.0,
            doppler_min_pitch: 0.1,
            doppler_max_pitch: 5.0,
            emission_angle_degrees: 180.0,
            emission_angle_filter_attenuation_db: -12.0,
            air_absorption_enabled: true,
            air_absorption_rolloff: 0.05,
            binaural_enabled: true,
            head_radius_m: 0.0875,
            head_shadow_strength: 1.0,
            sample_rate: DEFAULT_SPATIAL_SAMPLE_RATE,
            prev_filter_l: 0.0,
            prev_filter_r: 0.0,
            shadow_filter_l: 0.0,
            shadow_filter_r: 0.0,
            itd_buf: vec![0.0; Self::ITD_BUF_LEN],
            itd_write_idx: 0,
            doppler_buf: vec![0.0; Self::DOPPLER_BUF_LEN],
            doppler_write_idx: 0,
            doppler_samples_written: 0,
            doppler_delay: Self::DOPPLER_INIT_DELAY,
            doppler_old_delay: Self::DOPPLER_INIT_DELAY,
            doppler_xfade_rem: 0,
        }
    }

    /// Builder configuring sample rate in Hz.
    #[must_use]
    pub fn with_sample_rate(mut self, sample_rate: f32) -> Self {
        self.sample_rate =
            sanitize_f32(sample_rate, DEFAULT_SPATIAL_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        self
    }

    /// Builder enabling or disabling binaural ITD + head-shadow processing.
    #[must_use]
    pub fn with_binaural(mut self, enabled: bool) -> Self {
        self.binaural_enabled = enabled;
        self
    }

    /// Reset internal IIR filter states and ITD / Doppler delay lines.
    pub fn reset_filter(&mut self) {
        self.prev_filter_l = 0.0;
        self.prev_filter_r = 0.0;
        self.shadow_filter_l = 0.0;
        self.shadow_filter_r = 0.0;
        self.itd_buf.fill(0.0);
        self.itd_write_idx = 0;
        self.doppler_buf.fill(0.0);
        self.doppler_write_idx = 0;
        self.doppler_samples_written = 0;
        self.doppler_delay = Self::DOPPLER_INIT_DELAY;
        self.doppler_old_delay = Self::DOPPLER_INIT_DELAY;
        self.doppler_xfade_rem = 0;
    }

    /// Compute distance attenuation linear gain factor according to active `AttenuationModel`.
    #[must_use]
    pub fn compute_distance_attenuation(&self, distance: f32) -> f32 {
        if self.attenuation_model == AttenuationModel::Disabled {
            return 1.0;
        }

        let dist = sanitize_f32(distance, 0.0).max(0.0);
        let ref_dist = sanitize_f32(self.unit_size, 1.0).max(0.001);
        let max_dist = sanitize_f32(self.max_distance, 100.0).max(ref_dist + 0.001);

        if dist <= ref_dist {
            return 1.0;
        }
        if dist >= max_dist {
            return 0.0;
        }

        let delta = dist - ref_dist;
        let rolloff = sanitize_f32(self.rolloff, 1.0).max(0.0);

        match self.attenuation_model {
            AttenuationModel::InverseDistance => {
                let denom = ref_dist + rolloff * delta;
                if denom > 1e-6 {
                    (ref_dist / denom).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            }
            AttenuationModel::InverseSquareDistance => {
                let denom = ref_dist + rolloff * delta;
                if denom > 1e-6 {
                    let base = ref_dist / denom;
                    (base * base).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            }
            AttenuationModel::Logarithmic => {
                let ratio = (delta / (max_dist - ref_dist)).clamp(0.0, 1.0);
                (1.0 - ratio).powf(rolloff.max(0.1)).clamp(0.0, 1.0)
            }
            AttenuationModel::Disabled => 1.0,
        }
    }

    /// Compute signed horizontal azimuth projection `pan` in `[-1.0, 1.0]` (`-1` = left, `+1` = right).
    #[must_use]
    pub fn compute_azimuth_pan(&self, listener: &AudioListener3D) -> f32 {
        let diff = sanitize_vec3(self.position) - sanitize_vec3(listener.position);
        let dist = diff.length();
        if dist <= 1e-6 {
            return 0.0;
        }
        let dir = diff / dist;
        dir.dot(listener.right()).clamp(-1.0, 1.0)
    }

    /// Compute stereo equal-power azimuth panning gains `[gain_left, gain_right]`.
    ///
    /// Preserves total energy ($g_L^2 + g_R^2 = 1.0$).
    #[must_use]
    pub fn compute_equal_power_panning(&self, listener: &AudioListener3D) -> [f32; 2] {
        let diff = sanitize_vec3(self.position) - sanitize_vec3(listener.position);
        let dist = diff.length();
        if dist <= 1e-6 {
            return [FRAC_1_SQRT_2, FRAC_1_SQRT_2];
        }

        let pan = self.compute_azimuth_pan(listener);
        let angle = (pan + 1.0) * 0.25 * PI;
        [angle.cos(), angle.sin()]
    }

    /// Compute signed Woodworth spherical-head Interaural Time Difference (ITD) in milliseconds.
    ///
    /// Positive ITD means the source is to the right (left ear delayed); negative means source is
    /// to the left (right ear delayed).
    #[must_use]
    pub fn compute_binaural_itd_ms(&self, listener: &AudioListener3D) -> f32 {
        let pan = self.compute_azimuth_pan(listener);
        let c = sanitize_f32(self.speed_of_sound, 343.0).max(10.0);
        let r = sanitize_f32(self.head_radius_m, 0.0875).clamp(0.03, 0.15);
        let abs_pan = pan.abs().clamp(0.0, 1.0);
        let theta = abs_pan.asin();
        let itd_secs = (r / c) * (theta + abs_pan);
        itd_secs * 1000.0 * pan.signum()
    }

    /// Compute ear-specific head-shadow low-pass cutoff frequencies `[left_hz, right_hz]`.
    #[must_use]
    pub fn compute_head_shadow_cutoffs_hz(&self, listener: &AudioListener3D) -> [f32; 2] {
        if !self.binaural_enabled {
            return [20_000.0, 20_000.0];
        }
        let pan = self.compute_azimuth_pan(listener);
        let strength = sanitize_f32(self.head_shadow_strength, 1.0).clamp(0.0, 1.0);
        let shadow_factor = (pan.abs() * strength).clamp(0.0, 1.0);
        let far_cutoff = 18_000.0 * (1_800.0_f32 / 18_000.0_f32).powf(shadow_factor);
        let near_cutoff = 18_000.0;
        if pan >= 0.0 {
            [far_cutoff, near_cutoff]
        } else {
            [near_cutoff, far_cutoff]
        }
    }

    /// Compute Doppler pitch frequency multiplier ($f' / f$) from radial source + listener velocities.
    #[must_use]
    pub fn compute_doppler_pitch(&self, listener: &AudioListener3D) -> f32 {
        if !self.doppler_tracking {
            return 1.0;
        }

        let min_p = sanitize_f32(self.doppler_min_pitch, 0.1).clamp(0.05, 1.0);
        let max_p = sanitize_f32(self.doppler_max_pitch, 5.0).clamp(1.0, 16.0);
        self.compute_doppler_pitch_clamped(listener, min_p, max_p)
    }

    /// Compute Doppler pitch multiplier with explicit `[min_pitch, max_pitch]` bounds.
    #[must_use]
    pub fn compute_doppler_pitch_clamped(
        &self,
        listener: &AudioListener3D,
        min_pitch: f32,
        max_pitch: f32,
    ) -> f32 {
        if !self.doppler_tracking {
            return 1.0;
        }

        let diff = sanitize_vec3(self.position) - sanitize_vec3(listener.position);
        let dist = diff.length();
        if dist <= 1e-6 {
            return 1.0;
        }

        let u = diff / dist; // Unit vector from listener to emitter
        let c = sanitize_f32(self.speed_of_sound, 343.0).max(10.0);

        let v_l = sanitize_vec3(listener.velocity).dot(u);
        let v_s = sanitize_vec3(self.velocity).dot(u);

        let numerator = (c + v_l).max(1.0);
        let denominator = (c + v_s).max(1.0);

        let lo = sanitize_f32(min_pitch, 0.1).clamp(0.01, 1.0);
        let hi = sanitize_f32(max_pitch, 5.0).max(lo);
        (numerator / denominator).clamp(lo, hi)
    }

    /// Compute emission cone directivity gain.
    #[must_use]
    pub fn compute_emission_cone_gain(&self, listener: &AudioListener3D) -> f32 {
        let cone_deg = sanitize_f32(self.emission_angle_degrees, 180.0);
        if cone_deg >= 180.0 {
            return 1.0;
        }

        let diff = sanitize_vec3(listener.position) - sanitize_vec3(self.position);
        let dist = diff.length();
        if dist <= 1e-6 {
            return 1.0;
        }

        let dir_to_listener = diff / dist;
        let fwd_raw = sanitize_vec3(self.forward);
        let forward = if fwd_raw.length_squared() > 1e-6 {
            fwd_raw.normalize()
        } else {
            Vec3::NEG_Z
        };

        let cos_angle = forward.dot(dir_to_listener).clamp(-1.0, 1.0);
        let angle_deg = cos_angle.acos().to_degrees();
        let half_cone = cone_deg.max(0.0) * 0.5;

        if angle_deg <= half_cone {
            1.0
        } else {
            db_to_linear(sanitize_f32(
                self.emission_angle_filter_attenuation_db,
                -12.0,
            ))
        }
    }

    /// Compute effective air-absorption LPF cutoff frequency in Hz for a given `distance`.
    #[must_use]
    pub fn air_absorption_cutoff_hz(&self, distance: f32) -> f32 {
        let sr =
            sanitize_f32(self.sample_rate, DEFAULT_SPATIAL_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        if !self.air_absorption_enabled {
            return sr * 0.45;
        }
        let d = sanitize_f32(distance, 0.0).max(0.0);
        let roll = sanitize_f32(self.air_absorption_rolloff, 0.05).max(0.0);
        let pole = (1.0 - (-roll * d * 0.5).exp()).clamp(0.0, 0.95);
        if pole <= 1e-5 {
            return sr * 0.45;
        }
        // For y[n] = (1 - pole)*x[n] + pole*y[n-1], -3 dB cutoff satisfies pole = exp(-TAU * fc / sr)
        (-(pole).ln() * sr / TAU).clamp(250.0, sr * 0.45)
    }

    /// Process a single stereo frame through 3D spatial acoustics (distance, Doppler pitch
    /// resampling, binaural ITD + head shadow, equal-power azimuth panning, and air absorption).
    pub fn process_spatial_frame(
        &mut self,
        listener: &AudioListener3D,
        input: [f32; 2],
    ) -> SpatialAudioFrame {
        let sr =
            sanitize_f32(self.sample_rate, DEFAULT_SPATIAL_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        let diff = sanitize_vec3(self.position) - sanitize_vec3(listener.position);
        let distance = diff.length();

        let dist_gain = self.compute_distance_attenuation(distance);
        let pan_gains = self.compute_equal_power_panning(listener);
        let cone_gain = self.compute_emission_cone_gain(listener);
        let doppler_pitch = self.compute_doppler_pitch(listener);

        let in_l = sanitize_sample(input[0]);
        let in_r = sanitize_sample(input[1]);
        let mono_raw = (in_l + in_r) * 0.5;

        // 1. Fractional-delay Doppler pitch resampler (when doppler_tracking is enabled)
        let doppler_mono = if self.doppler_tracking {
            let cap = self.doppler_buf.len();
            self.doppler_buf[self.doppler_write_idx] = mono_raw;
            self.doppler_samples_written = (self.doppler_samples_written + 1).min(cap - 2);

            let delta_delay = 1.0 - doppler_pitch;
            self.doppler_delay += delta_delay;
            if self.doppler_xfade_rem == 0
                && (self.doppler_delay < 64.0 || self.doppler_delay > (cap - 64) as f32)
            {
                let valid_half =
                    ((self.doppler_samples_written / 2) as f32).clamp(128.0, (cap / 2) as f32);
                self.doppler_old_delay = self.doppler_delay.clamp(1.0, (cap - 3) as f32);
                self.doppler_delay = valid_half;
                self.doppler_xfade_rem = 128;
            }
            self.doppler_delay = self.doppler_delay.clamp(1.0, (cap - 3) as f32);

            let s_new = read_delay_linear(
                &self.doppler_buf,
                self.doppler_write_idx,
                self.doppler_delay,
            );
            let res = if self.doppler_xfade_rem > 0 {
                self.doppler_old_delay =
                    (self.doppler_old_delay + delta_delay).clamp(1.0, (cap - 3) as f32);
                let s_old = read_delay_linear(
                    &self.doppler_buf,
                    self.doppler_write_idx,
                    self.doppler_old_delay,
                );
                let t = (129 - self.doppler_xfade_rem) as f32 / 128.0;
                self.doppler_xfade_rem -= 1;
                s_old * (1.0 - t) + s_new * t
            } else {
                s_new
            };
            self.doppler_write_idx = (self.doppler_write_idx + 1) % cap;
            res
        } else {
            mono_raw
        };

        // 2. Binaural Woodworth ITD micro-delay + head-shadow LPF
        let itd_ms = if self.binaural_enabled {
            self.compute_binaural_itd_ms(listener)
        } else {
            0.0
        };
        let head_shadow_cutoffs_hz = self.compute_head_shadow_cutoffs_hz(listener);

        let (ear_l, ear_r) = if self.binaural_enabled {
            let max_itd_samples = (self.itd_buf.len() - 2) as f32;
            let itd_samples = (itd_ms.abs() * 0.001 * sr).clamp(0.0, max_itd_samples);
            let (delay_l, delay_r) = if itd_ms >= 0.0 {
                (itd_samples, 0.0)
            } else {
                (0.0, itd_samples)
            };

            self.itd_buf[self.itd_write_idx] = doppler_mono;
            let raw_l = read_delay_linear(&self.itd_buf, self.itd_write_idx, delay_l);
            let raw_r = read_delay_linear(&self.itd_buf, self.itd_write_idx, delay_r);
            self.itd_write_idx = (self.itd_write_idx + 1) % self.itd_buf.len();

            // Brown-Duda contralateral head-shadow 1-pole filter
            let alpha_sh_l = (1.0 - (-TAU * head_shadow_cutoffs_hz[0] / sr).exp()).clamp(0.01, 1.0);
            let alpha_sh_r = (1.0 - (-TAU * head_shadow_cutoffs_hz[1] / sr).exp()).clamp(0.01, 1.0);
            self.shadow_filter_l += alpha_sh_l * (raw_l - self.shadow_filter_l);
            self.shadow_filter_r += alpha_sh_r * (raw_r - self.shadow_filter_r);

            (self.shadow_filter_l, self.shadow_filter_r)
        } else {
            (doppler_mono, doppler_mono)
        };

        // 3. Distance, cone, and equal-power azimuth panning gains
        let total_emitter_gain = dist_gain * cone_gain;
        let mut out_l = ear_l * pan_gains[0] * total_emitter_gain;
        let mut out_r = ear_r * pan_gains[1] * total_emitter_gain;

        // 4. Air-absorption high-frequency damping LPF
        let filter_alpha = if self.air_absorption_enabled {
            let roll = sanitize_f32(self.air_absorption_rolloff, 0.05).max(0.0);
            (1.0 - (-roll * distance * 0.5).exp()).clamp(0.0, 0.95)
        } else {
            0.0
        };

        if self.air_absorption_enabled && filter_alpha > 0.0 {
            out_l = (1.0 - filter_alpha) * out_l + filter_alpha * self.prev_filter_l;
            out_r = (1.0 - filter_alpha) * out_r + filter_alpha * self.prev_filter_r;
            self.prev_filter_l = out_l;
            self.prev_filter_r = out_r;
        }

        SpatialAudioFrame {
            left: sanitize_sample(out_l),
            right: sanitize_sample(out_r),
            distance,
            distance_gain: dist_gain,
            pan_gains,
            cone_gain,
            doppler_pitch,
            filter_alpha,
            itd_ms,
            head_shadow_cutoffs_hz,
        }
    }

    /// Process an entire buffer of interleaved stereo frames in-place with 3D acoustics.
    pub fn process_buffer(&mut self, listener: &AudioListener3D, frames: &mut [[f32; 2]]) {
        for frame in frames.iter_mut() {
            let processed = self.process_spatial_frame(listener, *frame);
            *frame = [processed.left, processed.right];
        }
    }
}

/// Diagnostic metadata result from processing a 3D spatial audio frame.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SpatialAudioFrame {
    pub left: f32,
    pub right: f32,
    pub distance: f32,
    pub distance_gain: f32,
    pub pan_gains: [f32; 2],
    pub cone_gain: f32,
    pub doppler_pitch: f32,
    pub filter_alpha: f32,
    /// Signed Woodworth binaural ITD in milliseconds (`+` = source on right).
    pub itd_ms: f32,
    /// Ear-specific head-shadow low-pass cutoffs `[left_hz, right_hz]`.
    pub head_shadow_cutoffs_hz: [f32; 2],
}

// ---------------------------------------------------------------------------
// Area3D Acoustic Reverb Zone Blending (Bus Send Crossfades)
// ---------------------------------------------------------------------------

/// Spatial containment geometry for an `Area3D`-style acoustic reverb volume.
///
/// Mirrors `CollisionShape3D` primitives attached to `Area3D` (`scene/3d/area_3d.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum AcousticZoneShape {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Capsule { radius: f32, half_height: f32 },
}

/// `Area3D` reverb bus override volume for smooth listener-driven acoustic zone crossfading.
///
/// Mirrors `Area3D` audio properties (`reverb_bus_enabled`, `reverb_bus_name`,
/// `reverb_bus_amount`, `reverb_bus_uniformity`, `priority`).
#[derive(Clone, PartialEq, Debug)]
pub struct AcousticReverbZone {
    pub name: String,
    pub reverb_bus_name: String,
    pub center: Vec3,
    pub rotation: Quat,
    pub shape: AcousticZoneShape,
    /// Smooth transition feathering thickness outside the shape boundary in meters.
    pub fade_distance: f32,
    /// Higher priority zones dominate lower priority overlapping zones.
    pub priority: i32,
    /// Wet reverb send amount in `0.0..=1.0` (`reverb_bus_amount`).
    pub reverb_amount: f32,
    /// Diffuse uniformity across stereo field in `0.0..=1.0` (`reverb_bus_uniformity`).
    pub reverb_uniformity: f32,
    /// Reverb room size parameter (`0.0..=0.98`) used by integrated DSP processors.
    pub room_size: f32,
    /// High-frequency damping parameter (`0.0..=1.0`).
    pub damping: f32,
    /// Whether this zone overrides the primary audio bus routing.
    pub audio_bus_override: bool,
    pub enabled: bool,
}

impl AcousticReverbZone {
    /// Construct an axis-aligned spherical reverb zone.
    #[must_use]
    pub fn sphere(
        name: impl Into<String>,
        reverb_bus_name: impl Into<String>,
        center: Vec3,
        radius: f32,
        fade_distance: f32,
    ) -> Self {
        Self {
            name: name.into(),
            reverb_bus_name: reverb_bus_name.into(),
            center: sanitize_vec3(center),
            rotation: Quat::IDENTITY,
            shape: AcousticZoneShape::Sphere {
                radius: sanitize_f32(radius, 5.0).max(0.01),
            },
            fade_distance: sanitize_f32(fade_distance, 2.0).max(0.0),
            priority: 0,
            reverb_amount: 0.5,
            reverb_uniformity: 0.5,
            room_size: 0.75,
            damping: 0.45,
            audio_bus_override: true,
            enabled: true,
        }
    }

    /// Construct an oriented box reverb zone.
    #[must_use]
    pub fn aabb(
        name: impl Into<String>,
        reverb_bus_name: impl Into<String>,
        center: Vec3,
        half_extents: Vec3,
        fade_distance: f32,
    ) -> Self {
        Self {
            name: name.into(),
            reverb_bus_name: reverb_bus_name.into(),
            center: sanitize_vec3(center),
            rotation: Quat::IDENTITY,
            shape: AcousticZoneShape::Box {
                half_extents: sanitize_vec3(half_extents).max(Vec3::splat(0.01)),
            },
            fade_distance: sanitize_f32(fade_distance, 2.0).max(0.0),
            priority: 0,
            reverb_amount: 0.5,
            reverb_uniformity: 0.5,
            room_size: 0.75,
            damping: 0.45,
            audio_bus_override: true,
            enabled: true,
        }
    }

    /// Builder setting zone priority and reverb amount/room parameters.
    #[must_use]
    pub fn with_reverb_params(
        mut self,
        priority: i32,
        reverb_amount: f32,
        room_size: f32,
        damping: f32,
    ) -> Self {
        self.priority = priority;
        self.reverb_amount = sanitize_f32(reverb_amount, 0.5).clamp(0.0, 1.0);
        self.room_size = sanitize_f32(room_size, 0.75).clamp(0.0, 0.98);
        self.damping = sanitize_f32(damping, 0.45).clamp(0.0, 1.0);
        self
    }

    /// Exact signed distance from `point` to the zone surface (`<= 0` inside, `> 0` outside).
    #[must_use]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        let p_world = sanitize_vec3(point) - sanitize_vec3(self.center);
        let rot = if self.rotation.is_finite() && self.rotation.length_squared() > 1e-6 {
            self.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let p = rot.inverse() * p_world;

        match self.shape {
            AcousticZoneShape::Sphere { radius } => p.length() - radius.max(0.01),
            AcousticZoneShape::Box { half_extents } => {
                let b = half_extents.max(Vec3::splat(0.01));
                let q = p.abs() - b;
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            AcousticZoneShape::Capsule {
                radius,
                half_height,
            } => {
                let hh = half_height.max(0.0);
                let py_clamped = p.y.clamp(-hh, hh);
                let pa = Vec3::new(p.x, p.y - py_clamped, p.z);
                pa.length() - radius.max(0.01)
            }
        }
    }

    /// Smooth containment weight in `0.0..=1.0` (`1.0` inside, smoothstep fade across `fade_distance`).
    #[must_use]
    pub fn containment_weight(&self, point: Vec3) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        let sdf = self.signed_distance(point);
        if sdf <= 0.0 {
            return 1.0;
        }
        let fade = sanitize_f32(self.fade_distance, 0.0).max(0.0);
        if fade <= 1e-5 || sdf >= fade {
            return 0.0;
        }
        let t = (sdf / fade).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        1.0 - s
    }
}

/// Active send level toward an acoustic reverb bus after zone priority & fade blending.
#[derive(Clone, PartialEq, Debug)]
pub struct ReverbBusSend {
    pub bus_name: String,
    /// Crossfaded send gain (`0.0..=1.0`) combining zone containment and `reverb_amount`.
    pub send_gain: f32,
    /// Normalized spatial blend weight (`sum <= 1.0`).
    pub weight: f32,
    pub uniformity: f32,
    pub zone_priority: i32,
    pub room_size: f32,
    pub damping: f32,
}

/// Snapshot of blended `Area3D` reverb bus sends at a listener position.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct AcousticZoneBlendState {
    pub sends: Vec<ReverbBusSend>,
    pub primary_bus: Option<String>,
    pub total_reverb_send: f32,
    pub blended_room_size: f32,
    pub blended_damping: f32,
}

#[derive(Clone, Debug)]
struct BusReverbSlot {
    bus_name: String,
    current_send: f32,
    target_send: f32,
    weight: f32,
    uniformity: f32,
    zone_priority: i32,
    room_size: f32,
    damping: f32,
    reverb: AudioEffectReverb,
}

#[inline]
fn smoothing_alpha(smoothing_time_secs: f32, dt: f32) -> f32 {
    let tau = sanitize_f32(smoothing_time_secs, 0.08).max(0.0);
    let dt_clamped = sanitize_f32(dt, 0.0).max(0.0);
    if tau <= 1e-5 || dt_clamped <= 0.0 {
        1.0
    } else {
        (1.0 - (-dt_clamped / tau).exp()).clamp(0.0, 1.0)
    }
}

/// Computes priority-occluded effective zone weights `(zone_idx, weight)` into reusable scratch buffers.
fn compute_weighted_zones(
    zones: &[AcousticReverbZone],
    point: Vec3,
    active: &mut Vec<(usize, f32)>,
    weighted: &mut Vec<(usize, f32)>,
) {
    active.clear();
    weighted.clear();
    let p = sanitize_vec3(point);
    for (idx, z) in zones.iter().enumerate() {
        let w = z.containment_weight(p);
        if w > 1e-5 {
            active.push((idx, w));
        }
    }
    if active.is_empty() {
        return;
    }

    // Sort highest priority first (deterministic tie-break by name).
    active.sort_by(|&(ia, _), &(ib, _)| {
        zones[ib]
            .priority
            .cmp(&zones[ia].priority)
            .then_with(|| zones[ia].name.cmp(&zones[ib].name))
    });

    // Priority occlusion: higher priority zone masks lower priority zones proportionally to its weight.
    let mut remaining_mask = 1.0_f32;
    let mut idx = 0usize;
    while idx < active.len() && remaining_mask > 1e-5 {
        let prio = zones[active[idx].0].priority;
        let mut group_end = idx + 1;
        while group_end < active.len() && zones[active[group_end].0].priority == prio {
            group_end += 1;
        }

        let group = &active[idx..group_end];
        let group_raw_sum: f32 = group.iter().map(|&(_, w)| w).sum();
        let group_cover = group
            .iter()
            .map(|&(_, w)| w)
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0);
        let group_share = remaining_mask * group_cover;

        if group_raw_sum > 1e-6 {
            for &(zone_idx, raw_w) in group {
                let eff_w = group_share * (raw_w / group_raw_sum);
                if eff_w > 1e-5 {
                    weighted.push((zone_idx, eff_w));
                }
            }
        }

        remaining_mask *= 1.0 - group_cover;
        idx = group_end;
    }
}

/// Evaluates overlapping `Area3D` acoustic reverb zones, computes priority-aware
/// bus send crossfades, and processes live stereo reverb bus sends without clicks.
///
/// Mirrors `Area3D` bus override + reverb send blending (`scene/3d/area_3d.h`).
#[derive(Clone, Debug)]
pub struct AcousticReverbZoneBlender {
    zones: Vec<AcousticReverbZone>,
    /// Exponential smoothing time constant in seconds for listener movement across boundaries.
    pub smoothing_time_secs: f32,
    buses: Vec<BusReverbSlot>,
    bus_indices: BTreeMap<String, usize>,
    zone_bus_slots: Vec<usize>,
    scratch_active: Vec<(usize, f32)>,
    scratch_weighted: Vec<(usize, f32)>,
    scratch_bus_order: Vec<usize>,
    send_pool: Vec<ReverbBusSend>,
    primary_bus_pool: Option<String>,
    last_state: AcousticZoneBlendState,
    sample_rate: f32,
}

impl Default for AcousticReverbZoneBlender {
    fn default() -> Self {
        Self::new(DEFAULT_SPATIAL_SAMPLE_RATE)
    }
}

impl AcousticReverbZoneBlender {
    /// Construct a new `Area3D` acoustic reverb zone blender.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        Self {
            zones: Vec::new(),
            smoothing_time_secs: 0.08,
            buses: Vec::new(),
            bus_indices: BTreeMap::new(),
            zone_bus_slots: Vec::new(),
            scratch_active: Vec::new(),
            scratch_weighted: Vec::new(),
            scratch_bus_order: Vec::new(),
            send_pool: Vec::new(),
            primary_bus_pool: None,
            last_state: AcousticZoneBlendState::default(),
            sample_rate: sanitize_f32(sample_rate, DEFAULT_SPATIAL_SAMPLE_RATE)
                .clamp(8_000.0, 192_000.0),
        }
    }

    fn ensure_bus_slot(&mut self, zone: &AcousticReverbZone) -> usize {
        if let Some(&slot) = self.bus_indices.get(&zone.reverb_bus_name) {
            return slot;
        }
        let mut rev = AudioEffectReverb::new(zone.room_size, zone.damping, 1.0);
        rev.dry_mix = 0.0;
        rev.set_sample_rate(self.sample_rate);
        let slot = self.buses.len();
        self.bus_indices.insert(zone.reverb_bus_name.clone(), slot);
        self.buses.push(BusReverbSlot {
            bus_name: zone.reverb_bus_name.clone(),
            current_send: 0.0,
            target_send: 0.0,
            weight: 0.0,
            uniformity: 0.0,
            zone_priority: zone.priority,
            room_size: zone.room_size,
            damping: zone.damping,
            reverb: rev,
        });
        slot
    }

    fn sync_zone_bus_slots(&mut self) {
        if self.zone_bus_slots.len() == self.zones.len()
            && self
                .zones
                .iter()
                .zip(&self.zone_bus_slots)
                .all(|(z, &s)| self.buses[s].bus_name == z.reverb_bus_name)
        {
            return;
        }
        self.zone_bus_slots.clear();
        for idx in 0..self.zones.len() {
            let zone_clone = self.zones[idx].clone();
            let slot = self.ensure_bus_slot(&zone_clone);
            self.zone_bus_slots.push(slot);
        }
    }

    /// Add an `Area3D` acoustic reverb zone.
    pub fn add_zone(&mut self, zone: AcousticReverbZone) {
        let slot = self.ensure_bus_slot(&zone);
        self.zone_bus_slots.push(slot);
        self.zones.push(zone);
    }

    /// Immutable slice of registered reverb zones.
    #[must_use]
    pub fn zones(&self) -> &[AcousticReverbZone] {
        &self.zones
    }

    /// Mutable slice of registered reverb zones.
    pub fn zones_mut(&mut self) -> &mut [AcousticReverbZone] {
        &mut self.zones
    }

    /// Most recent temporally smoothed blend state.
    #[must_use]
    pub const fn last_state(&self) -> &AcousticZoneBlendState {
        &self.last_state
    }

    /// Deterministically evaluate instantaneous priority-layered bus crossfade weights at `point`.
    #[must_use]
    pub fn evaluate_at(&self, point: Vec3) -> AcousticZoneBlendState {
        let mut active = Vec::new();
        let mut weighted = Vec::new();
        compute_weighted_zones(&self.zones, point, &mut active, &mut weighted);
        if weighted.is_empty() {
            return AcousticZoneBlendState::default();
        }

        let mut per_bus: BTreeMap<&str, ReverbBusSend> = BTreeMap::new();
        for (zone_idx, w) in weighted {
            let zone = &self.zones[zone_idx];
            let entry = per_bus
                .entry(zone.reverb_bus_name.as_str())
                .or_insert_with(|| ReverbBusSend {
                    bus_name: zone.reverb_bus_name.clone(),
                    send_gain: 0.0,
                    weight: 0.0,
                    uniformity: 0.0,
                    zone_priority: zone.priority,
                    room_size: 0.0,
                    damping: 0.0,
                });
            entry.weight += w;
            entry.send_gain += w * zone.reverb_amount.clamp(0.0, 1.0);
            entry.uniformity += w * zone.reverb_uniformity.clamp(0.0, 1.0);
            entry.room_size += w * zone.room_size.clamp(0.0, 0.98);
            entry.damping += w * zone.damping.clamp(0.0, 1.0);
            entry.zone_priority = entry.zone_priority.max(zone.priority);
        }

        let mut sends: Vec<ReverbBusSend> = per_bus
            .into_values()
            .map(|mut s| {
                if s.weight > 1e-5 {
                    s.uniformity /= s.weight;
                    s.room_size /= s.weight;
                    s.damping /= s.weight;
                }
                s
            })
            .collect();

        sends.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| a.bus_name.cmp(&b.bus_name))
        });

        let total_weight: f32 = sends.iter().map(|s| s.weight).sum();
        let total_reverb_send: f32 = sends.iter().map(|s| s.send_gain).sum();
        let blended_room_size = if total_weight > 1e-5 {
            sends.iter().map(|s| s.room_size * s.weight).sum::<f32>() / total_weight
        } else {
            0.0
        };
        let blended_damping = if total_weight > 1e-5 {
            sends.iter().map(|s| s.damping * s.weight).sum::<f32>() / total_weight
        } else {
            0.0
        };
        let primary_bus = sends.first().map(|s| s.bus_name.clone());

        AcousticZoneBlendState {
            sends,
            primary_bus,
            total_reverb_send: total_reverb_send.clamp(0.0, 1.0),
            blended_room_size,
            blended_damping,
        }
    }

    /// Evaluates priority-occluded targets into `self.buses` and updates reverb parameters
    /// with zero heap allocations.
    fn prepare_targets(&mut self, listener_pos: Vec3) {
        self.sync_zone_bus_slots();
        compute_weighted_zones(
            &self.zones,
            listener_pos,
            &mut self.scratch_active,
            &mut self.scratch_weighted,
        );

        for slot in &mut self.buses {
            slot.target_send = 0.0;
            slot.weight = 0.0;
            slot.uniformity = 0.0;
            slot.room_size = 0.0;
            slot.damping = 0.0;
            slot.zone_priority = i32::MIN;
        }

        for &(zone_idx, w) in &self.scratch_weighted {
            let zone = &self.zones[zone_idx];
            let slot = &mut self.buses[self.zone_bus_slots[zone_idx]];
            slot.weight += w;
            slot.target_send += w * zone.reverb_amount.clamp(0.0, 1.0);
            slot.uniformity += w * zone.reverb_uniformity.clamp(0.0, 1.0);
            slot.room_size += w * zone.room_size.clamp(0.0, 0.98);
            slot.damping += w * zone.damping.clamp(0.0, 1.0);
            slot.zone_priority = slot.zone_priority.max(zone.priority);
        }

        self.scratch_bus_order.clear();
        for (bus_idx, slot) in self.buses.iter_mut().enumerate() {
            if slot.weight > 1e-5 {
                slot.uniformity /= slot.weight;
                slot.room_size /= slot.weight;
                slot.damping /= slot.weight;
                slot.reverb.room_size = slot.room_size;
                slot.reverb.damping = slot.damping;
                self.scratch_bus_order.push(bus_idx);
            }
        }
    }

    /// Rebuilds `self.last_state` in-place from `self.buses`, reusing all string/Vec allocations.
    fn finalize_last_state(&mut self) {
        let buses = &self.buses;
        self.scratch_bus_order.sort_by(|&ia, &ib| {
            buses[ib]
                .weight
                .total_cmp(&buses[ia].weight)
                .then_with(|| buses[ia].bus_name.cmp(&buses[ib].bus_name))
        });

        let active_count = self.scratch_bus_order.len();
        while self.last_state.sends.len() > active_count {
            if let Some(old) = self.last_state.sends.pop() {
                self.send_pool.push(old);
            }
        }
        while self.last_state.sends.len() < active_count {
            let recycled = self.send_pool.pop().unwrap_or_else(|| ReverbBusSend {
                bus_name: String::new(),
                send_gain: 0.0,
                weight: 0.0,
                uniformity: 0.0,
                zone_priority: 0,
                room_size: 0.0,
                damping: 0.0,
            });
            self.last_state.sends.push(recycled);
        }

        let mut total_weight = 0.0_f32;
        let mut room_acc = 0.0_f32;
        let mut damp_acc = 0.0_f32;
        for (out_idx, &bus_idx) in self.scratch_bus_order.iter().enumerate() {
            let slot = &self.buses[bus_idx];
            let dst = &mut self.last_state.sends[out_idx];
            dst.bus_name.clear();
            dst.bus_name.push_str(&slot.bus_name);
            dst.send_gain = slot.current_send;
            dst.weight = slot.weight;
            dst.uniformity = slot.uniformity;
            dst.zone_priority = slot.zone_priority;
            dst.room_size = slot.room_size;
            dst.damping = slot.damping;
            total_weight += slot.weight;
            room_acc += slot.room_size * slot.weight;
            damp_acc += slot.damping * slot.weight;
        }

        let total_reverb_send: f32 = self.buses.iter().map(|s| s.current_send).sum();
        self.last_state.total_reverb_send = total_reverb_send.clamp(0.0, 1.0);
        if total_weight > 1e-5 {
            self.last_state.blended_room_size = room_acc / total_weight;
            self.last_state.blended_damping = damp_acc / total_weight;
        } else {
            self.last_state.blended_room_size = 0.0;
            self.last_state.blended_damping = 0.0;
        }

        if let Some(&first_idx) = self.scratch_bus_order.first() {
            let name = &self.buses[first_idx].bus_name;
            let buf = self
                .last_state
                .primary_bus
                .get_or_insert_with(|| self.primary_bus_pool.take().unwrap_or_default());
            buf.clear();
            buf.push_str(name);
        } else if let Some(prev) = self.last_state.primary_bus.take() {
            self.primary_bus_pool = Some(prev);
        }
    }

    /// Update temporally smoothed reverb bus send gains for `listener_pos` over `dt` seconds.
    pub fn update(&mut self, listener_pos: Vec3, dt: f32) -> &AcousticZoneBlendState {
        self.prepare_targets(listener_pos);
        let alpha = smoothing_alpha(self.smoothing_time_secs, dt);
        for slot in &mut self.buses {
            slot.current_send += alpha * (slot.target_send - slot.current_send);
        }
        self.finalize_last_state();
        &self.last_state
    }

    /// Process a stereo frame through all active `Area3D` reverb bus sends and mix
    /// the wet bus outputs back onto `dry_frame`.
    pub fn process_frame(&mut self, listener_pos: Vec3, dt: f32, dry_frame: [f32; 2]) -> [f32; 2] {
        self.update(listener_pos, dt);
        let dl = sanitize_sample(dry_frame[0]);
        let dr = sanitize_sample(dry_frame[1]);

        let mut wet_l = 0.0_f32;
        let mut wet_r = 0.0_f32;

        for slot in &mut self.buses {
            if slot.current_send <= 1e-5 {
                continue;
            }
            let (rl, rr) = slot
                .reverb
                .process_stereo(dl * slot.current_send, dr * slot.current_send);
            wet_l += rl;
            wet_r += rr;
        }

        [sanitize_sample(dl + wet_l), sanitize_sample(dr + wet_r)]
    }

    /// Process an entire stereo block through all active `Area3D` reverb bus sends with
    /// zero heap allocations and a single zone-weight evaluation per block.
    pub fn process_block(
        &mut self,
        listener_pos: Vec3,
        dt_frame: f32,
        dry_in: &[[f32; 2]],
        out_stereo: &mut [[f32; 2]],
    ) {
        let n = dry_in.len().min(out_stereo.len());
        if n == 0 {
            return;
        }
        self.prepare_targets(listener_pos);
        let alpha = smoothing_alpha(self.smoothing_time_secs, dt_frame);

        for (dst, &dry) in out_stereo[..n].iter_mut().zip(&dry_in[..n]) {
            let dl = sanitize_sample(dry[0]);
            let dr = sanitize_sample(dry[1]);
            let mut wet_l = 0.0_f32;
            let mut wet_r = 0.0_f32;
            for slot in &mut self.buses {
                slot.current_send += alpha * (slot.target_send - slot.current_send);
                if slot.current_send > 1e-5 {
                    let (rl, rr) = slot
                        .reverb
                        .process_stereo(dl * slot.current_send, dr * slot.current_send);
                    wet_l += rl;
                    wet_r += rr;
                }
            }
            *dst = [sanitize_sample(dl + wet_l), sanitize_sample(dr + wet_r)];
        }
        for dst in &mut out_stereo[n..] {
            *dst = [0.0, 0.0];
        }

        self.finalize_last_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distance_attenuation_curves() {
        let mut player = AudioStreamPlayer3D::new();
        player.unit_size = 1.0;
        player.max_distance = 10.0;
        player.rolloff = 1.0;

        assert_eq!(player.compute_distance_attenuation(0.5), 1.0);
        assert_eq!(player.compute_distance_attenuation(1.0), 1.0);
        assert_eq!(player.compute_distance_attenuation(10.0), 0.0);
        assert_eq!(player.compute_distance_attenuation(15.0), 0.0);

        player.attenuation_model = AttenuationModel::InverseDistance;
        let g_inv = player.compute_distance_attenuation(2.0);
        assert!((g_inv - 0.5).abs() < 1e-4);

        player.attenuation_model = AttenuationModel::InverseSquareDistance;
        let g_sq = player.compute_distance_attenuation(2.0);
        assert!((g_sq - 0.25).abs() < 1e-4);

        player.attenuation_model = AttenuationModel::Logarithmic;
        let g_log = player.compute_distance_attenuation(5.5);
        assert!(g_log > 0.0 && g_log < 1.0);

        player.attenuation_model = AttenuationModel::Disabled;
        assert_eq!(player.compute_distance_attenuation(50.0), 1.0);
    }

    #[test]
    fn test_equal_power_azimuth_panning_energy_conservation() {
        let player = AudioStreamPlayer3D::new();
        let listener = AudioListener3D {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
        };

        assert!((listener.right() - Vec3::X).length() < 1e-4);

        let mut p_right = player.clone();
        p_right.position = Vec3::new(5.0, 0.0, 0.0);
        let pan_r = p_right.compute_equal_power_panning(&listener);
        assert!(pan_r[1] > pan_r[0]);
        assert!((pan_r[0] * pan_r[0] + pan_r[1] * pan_r[1] - 1.0).abs() < 1e-4);

        let mut p_left = player.clone();
        p_left.position = Vec3::new(-5.0, 0.0, 0.0);
        let pan_l = p_left.compute_equal_power_panning(&listener);
        assert!(pan_l[0] > pan_l[1]);
        assert!((pan_l[0] * pan_l[0] + pan_l[1] * pan_l[1] - 1.0).abs() < 1e-4);

        let mut p_center = player;
        p_center.position = Vec3::new(0.0, 0.0, -5.0);
        let pan_c = p_center.compute_equal_power_panning(&listener);
        assert!((pan_c[0] - pan_c[1]).abs() < 1e-4);
        assert!((pan_c[0] * pan_c[0] + pan_c[1] * pan_c[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_doppler_pitch_shift_source_and_listener_clamping() {
        let mut player = AudioStreamPlayer3D::new();
        player.doppler_tracking = true;
        player.speed_of_sound = 343.0;
        player.position = Vec3::new(0.0, 0.0, 10.0);

        let mut listener = AudioListener3D {
            position: Vec3::ZERO,
            ..Default::default()
        };

        assert_eq!(player.compute_doppler_pitch(&listener), 1.0);

        // Listener approaches source (+Z)
        listener.velocity = Vec3::new(0.0, 0.0, 34.3);
        let pitch_approach = player.compute_doppler_pitch(&listener);
        assert!(
            (pitch_approach - 1.1).abs() < 1e-4,
            "Expected 1.1, got {pitch_approach}"
        );

        // Listener recedes (-Z)
        listener.velocity = Vec3::new(0.0, 0.0, -34.3);
        let pitch_recede = player.compute_doppler_pitch(&listener);
        assert!(
            (pitch_recede - 0.9).abs() < 1e-4,
            "Expected 0.9, got {pitch_recede}"
        );

        // Source approaches listener (-Z) while listener also approaches (+Z)
        listener.velocity = Vec3::new(0.0, 0.0, 34.3);
        player.velocity = Vec3::new(0.0, 0.0, -34.3);
        let combined = player.compute_doppler_pitch(&listener);
        // (343 + 34.3) / (343 - 34.3) = 1.1 / 0.9 = 1.2222...
        assert!(
            (combined - (1.1 / 0.9)).abs() < 1e-3,
            "Expected ~1.222, got {combined}"
        );

        // Supersonic clamping bounds
        player.velocity = Vec3::new(0.0, 0.0, -1000.0);
        let clamped_hi = player.compute_doppler_pitch(&listener);
        assert_eq!(clamped_hi, player.doppler_max_pitch);

        // Verify live fractional-delay Doppler DSP shifts a 500 Hz sine wave upward when approaching
        player.velocity = Vec3::new(0.0, 0.0, -85.75); // 0.25 Mach approach
        listener.velocity = Vec3::ZERO;
        player.position = Vec3::new(0.0, 0.0, 5.0);
        player.binaural_enabled = false;
        player.air_absorption_enabled = false;
        player.reset_filter();

        let sr = 48_000.0;
        let expected_ratio = player.compute_doppler_pitch(&listener); // 343 / (343 - 85.75) = 1.3333
        assert!((expected_ratio - (4.0 / 3.0)).abs() < 1e-3);

        let mut out = Vec::with_capacity(2800);
        for i in 0..2800 {
            let s = (TAU * 600.0 * (i as f32) / sr).sin();
            out.push(player.process_spatial_frame(&listener, [s, s]).left);
        }
        // Measure frequency in [1024..2600] (after initial 1024-sample delay fills cleanly) via upward zero-crossings
        let mut crossings = 0usize;
        for w in out[1024..2600].windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        let duration_secs = (2600 - 1024) as f32 / sr;
        let measured_hz = crossings as f32 / duration_secs;
        let target_hz = 600.0 * expected_ratio; // ~800 Hz
        assert!(
            (measured_hz - target_hz).abs() < 35.0,
            "Live Doppler DSP must shift 600 Hz -> ~{target_hz} Hz, got {measured_hz} Hz"
        );
    }

    #[test]
    fn test_binaural_itd_head_shadow_and_air_absorption() {
        let mut player = AudioStreamPlayer3D::new();
        player.position = Vec3::new(3.0, 0.0, 0.0); // Hard right (+X)
        player.binaural_enabled = true;
        player.air_absorption_enabled = true;

        let listener = AudioListener3D::default();

        // Woodworth ITD at 90 degrees right: ~0.656 ms (+ sign)
        let itd_ms = player.compute_binaural_itd_ms(&listener);
        assert!(
            itd_ms > 0.55 && itd_ms < 0.75,
            "Unexpected Woodworth ITD: {itd_ms} ms"
        );

        // Head shadow: contralateral left ear must have much lower LPF cutoff than right ear
        let cutoffs = player.compute_head_shadow_cutoffs_hz(&listener);
        assert!(
            cutoffs[0] < 3_000.0 && cutoffs[1] > 15_000.0,
            "Head shadow cutoffs: {cutoffs:?}"
        );

        // Verify impulse arrives at right ear before left ear (~31 samples ITD at 48 kHz)
        player.reset_filter();
        let mut ir_l = Vec::with_capacity(96);
        let mut ir_r = Vec::with_capacity(96);
        for i in 0..96 {
            let imp = if i == 0 { 1.0 } else { 0.0 };
            let f = player.process_spatial_frame(&listener, [imp, imp]);
            ir_l.push(f.left);
            ir_r.push(f.right);
        }
        let peak_idx_l = ir_l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        let peak_idx_r = ir_r
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(peak_idx_r, 0, "Ipsilateral right ear must peak immediately");
        assert!(
            (26..=36).contains(&peak_idx_l),
            "Contralateral left ear must be delayed by ~31 samples ITD, peaked at {peak_idx_l}"
        );

        // Air absorption LPF: 10 kHz tone must attenuate more strongly at 40 m than at 2 m
        player.binaural_enabled = false;
        player.attenuation_model = AttenuationModel::Disabled;
        let measure_hf = |dist_m: f32| -> f32 {
            let mut p = player.clone();
            p.position = Vec3::new(0.0, 0.0, -dist_m);
            p.reset_filter();
            let mut sum_sq = 0.0_f32;
            for i in 0..512 {
                let s = (TAU * 10_000.0 * (i as f32) / 48_000.0).sin();
                let out = p.process_spatial_frame(&listener, [s, s]).left;
                if i >= 128 {
                    sum_sq += out * out;
                }
            }
            (sum_sq / 384.0).sqrt()
        };
        let rms_near = measure_hf(2.0);
        let rms_far = measure_hf(40.0);
        assert!(
            rms_near > rms_far * 2.0,
            "Air absorption must damp 10 kHz at 40m: near={rms_near}, far={rms_far}"
        );
    }

    #[test]
    fn test_emission_cone_directivity() {
        let mut player = AudioStreamPlayer3D::new();
        player.position = Vec3::ZERO;
        player.forward = Vec3::NEG_Z;
        player.emission_angle_degrees = 90.0;
        player.emission_angle_filter_attenuation_db = -6.0;

        let mut listener = AudioListener3D {
            position: Vec3::new(0.0, 0.0, -10.0),
            ..Default::default()
        };

        assert_eq!(player.compute_emission_cone_gain(&listener), 1.0);

        listener.position = Vec3::new(0.0, 0.0, 10.0);
        let cone_outside = player.compute_emission_cone_gain(&listener);
        assert!((cone_outside - 0.5011).abs() < 0.05);
    }

    #[test]
    fn test_area3d_acoustic_reverb_zone_blending() {
        let mut blender = AcousticReverbZoneBlender::new(48_000.0);
        blender.smoothing_time_secs = 0.0; // Deterministic spatial snapshot

        // Large cavern hall (priority 0)
        blender.add_zone(
            AcousticReverbZone::aabb(
                "CavernHall",
                "ReverbCavern",
                Vec3::ZERO,
                Vec3::new(20.0, 10.0, 20.0),
                4.0,
            )
            .with_reverb_params(0, 0.6, 0.85, 0.35),
        );

        // Nested metal tunnel inside cavern (priority 10, sphere at x=5, r=3, fade=2)
        blender.add_zone(
            AcousticReverbZone::sphere(
                "MetalTunnel",
                "ReverbTunnel",
                Vec3::new(5.0, 0.0, 0.0),
                3.0,
                2.0,
            )
            .with_reverb_params(10, 0.8, 0.35, 0.15),
        );

        // Deep inside cavern, outside tunnel (x = -10) -> 100% ReverbCavern
        let s_cavern = blender.evaluate_at(Vec3::new(-10.0, 0.0, 0.0));
        assert_eq!(s_cavern.primary_bus.as_deref(), Some("ReverbCavern"));
        assert!((s_cavern.total_reverb_send - 0.6).abs() < 1e-4);

        // At tunnel boundary fade midpoint (x = 1.0 -> dist from center (5,0,0) = 4.0 -> 1.0 m into 2.0 m fade -> weight 0.5!)
        let s_blend = blender.evaluate_at(Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(
            s_blend.sends.len(),
            2,
            "Boundary must smoothly crossfade both buses"
        );
        let tunnel_send = s_blend
            .sends
            .iter()
            .find(|s| s.bus_name == "ReverbTunnel")
            .unwrap();
        let cavern_send = s_blend
            .sends
            .iter()
            .find(|s| s.bus_name == "ReverbCavern")
            .unwrap();
        assert!((tunnel_send.weight - 0.5).abs() < 1e-4);
        assert!((cavern_send.weight - 0.5).abs() < 1e-4);
        assert!((tunnel_send.weight + cavern_send.weight - 1.0).abs() < 1e-4);

        // Deep inside tunnel (x = 5.0) -> 100% higher-priority ReverbTunnel
        let s_tunnel = blender.evaluate_at(Vec3::new(5.0, 0.0, 0.0));
        assert_eq!(s_tunnel.primary_bus.as_deref(), Some("ReverbTunnel"));
        assert!((s_tunnel.total_reverb_send - 0.8).abs() < 1e-4);

        // Far outside both zones (x = 40.0) -> 0.0 send
        let s_outside = blender.evaluate_at(Vec3::new(40.0, 0.0, 0.0));
        assert!(s_outside.sends.is_empty());
        assert_eq!(s_outside.total_reverb_send, 0.0);

        // Live audio frame processing through zone reverbs produces finite stereo output
        let mut dry = [1.0, 1.0];
        let mut max_wet = 0.0_f32;
        for i in 0..2400 {
            let inp = if i == 0 { dry } else { [0.0, 0.0] };
            let out = blender.process_frame(Vec3::new(5.0, 0.0, 0.0), 1.0 / 48_000.0, inp);
            assert!(out[0].is_finite() && out[1].is_finite());
            if i > 100 {
                max_wet = max_wet.max(out[0].abs().max(out[1].abs()));
            }
            dry = [0.0, 0.0];
        }
        assert!(
            max_wet > 0.01,
            "Active reverb zone must generate reverberant tail"
        );
    }

    #[test]
    fn test_spatial_frame_and_buffer_processing() {
        let mut player = AudioStreamPlayer3D::new();
        player.position = Vec3::new(2.0, 0.0, 0.0);
        player.air_absorption_enabled = true;

        let listener = AudioListener3D::default();
        let frame = player.process_spatial_frame(&listener, [1.0, 1.0]);

        assert!(frame.distance > 0.0);
        assert!(
            frame.right > frame.left,
            "Right ear must receive louder signal"
        );
        assert!(frame.filter_alpha >= 0.0);

        let mut buf = vec![[0.8, 0.8]; 64];
        player.process_buffer(&listener, &mut buf);
        assert!(buf[0][1] > buf[0][0]);
    }
}
