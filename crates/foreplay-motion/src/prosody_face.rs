// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![forbid(unsafe_code)]

//! Live audio-to-prosody extraction, phoneme-guarded facial driver, and
//! leave-one-subject-out benchmark comparing [`FaceInstinct`] against a
//! nearest-context inverse-distance pose-blend baseline.
//!
//! All processing is pure Rust with zero external dependencies, sanitizes
//! non-finite inputs cleanly, and avoids panicking unwraps in production code.

use std::f32::consts::PI;

use crate::face_instinct::{
    FACE_CONTEXT_DIM, FACE_MUSCLE_CHANNELS, FaceContext, FaceInstinct, FaceMuscleState,
    is_bipolar_channel,
};
use crate::flow_engine::bus::ProsodyFrame;
use crate::speech::{Phone, Sound, Talk};

/// Default audio sample rate in Hz for [`AudioProsodyExtractor`].
pub const DEFAULT_SAMPLE_RATE_HZ: f32 = 16_000.0;
/// Lower pitch detection bound in Hz for the YIN CMNDF detector.
const PITCH_MIN_HZ: f32 = 70.0;
/// Upper pitch detection bound in Hz for the YIN CMNDF detector.
const PITCH_MAX_HZ: f32 = 420.0;
/// Primary YIN CMNDF dip threshold for confident periodicity.
const YIN_THRESHOLD: f64 = 0.15;
/// Secondary YIN CMNDF ceiling when no lag crosses `YIN_THRESHOLD`.
const YIN_FALLBACK_THRESHOLD: f64 = 0.35;
/// RMS loudness threshold above which a frame is considered active speech.
const SPEECH_RMS_THRESHOLD: f32 = 0.018;
/// Default initial speaker pitch baseline in Hz before seeding from voiced frames.
const DEFAULT_F0_BASELINE_HZ: f32 = 165.0;
/// Maximum allowed utterance duration cached from [`Talk::say`], seconds.
const MAX_CACHED_TALK_DURATION_S: f32 = 60.0;
/// Half-width of the sliding [`Talk::say`] synthesis window for long utterances, seconds.
const TALK_WINDOW_HALF_S: f32 = 2.0;
/// Re-center margin before shifting the cached sliding window, seconds.
const TALK_WINDOW_MARGIN_S: f32 = 0.75;
/// Extra coarticulation context retained on each side of a sliding window, seconds.
const TALK_WINDOW_PAD_S: f32 = 0.5;
/// Exponential release time constant when decaying an active contact guard on exit, seconds.
const CONTACT_GUARD_RELEASE_TAU_S: f32 = 0.018;
/// Fixed sample rate used when sampling [`Talk::say`].
const TALK_SAMPLE_FPS: f32 = 60.0;
/// Number of neighbors used in the inverse-distance pose-blend benchmark baseline.
const BLEND_TOP_K: usize = 5;

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn clean_non_neg(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn sanitize_sample_rate(sr: f32) -> f32 {
    if sr.is_finite() && sr > 0.0 {
        sr.clamp(4_000.0, 192_000.0)
    } else {
        DEFAULT_SAMPLE_RATE_HZ
    }
}

#[inline]
fn one_pole_alpha(cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || sample_rate_hz <= 0.0 {
        return 0.0;
    }
    (1.0 - (-2.0 * PI * cutoff_hz / sample_rate_hz).exp()).clamp(0.0, 1.0)
}

#[inline]
fn contact_priority(phone: Phone) -> u8 {
    match phone {
        Phone::B | Phone::P => 3,
        Phone::M => 2,
        Phone::F | Phone::V => 1,
        _ => 0,
    }
}

/// Real-time mono PCM prosody and coarse phoneme extractor.
///
/// Uses a clean-room YIN cumulative mean normalized difference function (CMNDF)
/// pitch estimator with parabolic sub-sample interpolation over `[70, 420] Hz`,
/// 1-pole low/mid/high band energy splitting, zero-crossing rate, and adaptive
/// speaker baseline tracking.
#[derive(Clone, Debug)]
pub struct AudioProsodyExtractor {
    sample_rate_hz: f32,
    last_pitch_hz: Option<f32>,
    f0_baseline_hz: f32,
    baseline_seeded: bool,
    prev_pitch_norm: f32,
    prev_rms: f32,
    pause_sec: f32,
    lp_low: f32,
    lp_mid: f32,
    clean_buf: Vec<f32>,
    diff_buf: Vec<f64>,
    cmndf_buf: Vec<f64>,
}

impl Default for AudioProsodyExtractor {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE_HZ)
    }
}

impl AudioProsodyExtractor {
    /// Creates an extractor configured for `sample_rate_hz` (default `16_000.0`).
    #[must_use]
    pub fn new(sample_rate_hz: f32) -> Self {
        Self {
            sample_rate_hz: sanitize_sample_rate(sample_rate_hz),
            last_pitch_hz: None,
            f0_baseline_hz: DEFAULT_F0_BASELINE_HZ,
            baseline_seeded: false,
            prev_pitch_norm: 0.0,
            prev_rms: 0.0,
            pause_sec: 0.0,
            lp_low: 0.0,
            lp_mid: 0.0,
            clean_buf: Vec::new(),
            diff_buf: Vec::new(),
            cmndf_buf: Vec::new(),
        }
    }

    /// Resets running pitch, energy, filter, and pause states while preserving sample rate.
    pub fn reset(&mut self) {
        self.last_pitch_hz = None;
        self.f0_baseline_hz = DEFAULT_F0_BASELINE_HZ;
        self.baseline_seeded = false;
        self.prev_pitch_norm = 0.0;
        self.prev_rms = 0.0;
        self.pause_sec = 0.0;
        self.lp_low = 0.0;
        self.lp_mid = 0.0;
        self.clean_buf.clear();
        self.diff_buf.clear();
        self.cmndf_buf.clear();
    }

    /// Returns the most recently estimated voiced fundamental frequency in Hz, if any.
    #[must_use]
    pub fn last_pitch_hz(&self) -> Option<f32> {
        self.last_pitch_hz
    }

    /// Processes a mono PCM frame and returns an updated [`ProsodyFrame`].
    ///
    /// Non-finite samples (`NaN`, `±Inf`) are sanitized to `0.0` before analysis.
    pub fn process_frame(&mut self, pcm: &[f32]) -> ProsodyFrame {
        if pcm.is_empty() {
            self.last_pitch_hz = None;
            return ProsodyFrame {
                speaking: false,
                phone: Phone::Rest,
                rms_energy: 0.0,
                pitch_norm: 0.0,
                pitch_slope: 0.0,
                syllable_onset: 0.0,
                emphasis: 0.0,
                pause_sec: self.pause_sec,
            };
        }

        let n = pcm.len();
        let frame_dt_s = (n as f32 / self.sample_rate_hz).clamp(0.0, 1.0);

        self.clean_buf.clear();
        self.clean_buf.reserve(n);

        let a_low = one_pole_alpha(450.0, self.sample_rate_hz);
        let a_mid = one_pole_alpha(1_800.0, self.sample_rate_hz);

        let mut sum_sq = 0.0f64;
        let mut e_low = 0.0f64;
        let mut e_mid = 0.0f64;
        let mut e_high = 0.0f64;
        let mut crossings = 0usize;
        let mut prev_sign_pos = false;

        for (i, &raw) in pcm.iter().enumerate() {
            let x = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.clean_buf.push(x);
            sum_sq += f64::from(x) * f64::from(x);

            let sign_pos = x >= 0.0;
            if i > 0 && sign_pos != prev_sign_pos {
                crossings += 1;
            }
            prev_sign_pos = sign_pos;

            self.lp_low += a_low * (x - self.lp_low);
            self.lp_mid += a_mid * (x - self.lp_mid);
            let low = self.lp_low;
            let mid = self.lp_mid - self.lp_low;
            let high = x - self.lp_mid;

            e_low += f64::from(low) * f64::from(low);
            e_mid += f64::from(mid) * f64::from(mid);
            e_high += f64::from(high) * f64::from(high);
        }

        let rms = (sum_sq / n as f64).sqrt().clamp(0.0, 1.0) as f32;
        let zcr = if n > 1 {
            (crossings as f32 / (n - 1) as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let e_total = (e_low + e_mid + e_high).max(1e-12);
        let low_r = (e_low / e_total) as f32;
        let mid_r = (e_mid / e_total) as f32;
        let high_r = (e_high / e_total) as f32;

        let speaking = rms >= SPEECH_RMS_THRESHOLD;
        let pitch_hz = if speaking {
            self.detect_pitch_yin()
        } else {
            None
        };
        self.last_pitch_hz = pitch_hz;

        let pitch_norm = if let Some(f0) = pitch_hz {
            if !self.baseline_seeded {
                self.f0_baseline_hz = f0;
                self.baseline_seeded = true;
            } else {
                self.f0_baseline_hz += (f0 - self.f0_baseline_hz) * 0.08;
            }
            self.f0_baseline_hz = self.f0_baseline_hz.clamp(PITCH_MIN_HZ, PITCH_MAX_HZ);
            let ratio = (f0 / self.f0_baseline_hz.max(1e-3)).max(1e-3);
            clean_bipolar(ratio.log2() * 2.0)
        } else if speaking {
            self.prev_pitch_norm * 0.85
        } else {
            0.0
        };

        let pitch_slope = if pitch_hz.is_some() && frame_dt_s > 1e-5 {
            clean_bipolar((pitch_norm - self.prev_pitch_norm) / (frame_dt_s * 10.0))
        } else {
            0.0
        };

        let energy_flux = (rms - self.prev_rms).max(0.0);
        let syllable_onset = if speaking {
            clean_unit(energy_flux * 6.0)
        } else {
            0.0
        };

        let emphasis = if speaking {
            clean_unit(
                0.45 * clean_unit(rms * 2.2) + 0.30 * pitch_norm.abs() + 0.25 * syllable_onset,
            )
        } else {
            0.0
        };

        if speaking || pitch_hz.is_some() {
            self.pause_sec = 0.0;
        } else {
            self.pause_sec = (self.pause_sec + frame_dt_s).min(60.0);
        }

        let phone = classify_coarse_phone(speaking, pitch_hz.is_some(), rms, zcr, low_r, mid_r, high_r);

        self.prev_rms = rms;
        self.prev_pitch_norm = pitch_norm;

        ProsodyFrame {
            speaking,
            phone,
            rms_energy: rms,
            pitch_norm,
            pitch_slope,
            syllable_onset,
            emphasis,
            pause_sec: self.pause_sec,
        }
    }

    /// YIN CMNDF fundamental frequency estimator over `[70.0, 420.0]` Hz with
    /// parabolic sub-sample interpolation.
    fn detect_pitch_yin(&mut self) -> Option<f32> {
        let len = self.clean_buf.len();
        if len < 16 {
            return None;
        }
        let sr = f64::from(self.sample_rate_hz);
        if !sr.is_finite() || sr <= 0.0 {
            return None;
        }

        let window = len / 2;
        let min_lag = (sr / f64::from(PITCH_MAX_HZ)).floor().max(2.0) as usize;
        let max_lag_ideal = (sr / f64::from(PITCH_MIN_HZ)).ceil() as usize;
        let max_lag = max_lag_ideal.min(window.saturating_sub(1));
        if max_lag <= min_lag + 2 || window < 4 {
            return None;
        }

        self.diff_buf.clear();
        self.diff_buf.resize(max_lag + 1, 0.0);
        self.cmndf_buf.clear();
        self.cmndf_buf.resize(max_lag + 1, 1.0);

        for tau in 1..=max_lag {
            let mut sum = 0.0f64;
            for j in 0..window {
                let d = f64::from(self.clean_buf[j]) - f64::from(self.clean_buf[j + tau]);
                sum += d * d;
            }
            self.diff_buf[tau] = sum;
        }

        let mut running_sum = 0.0f64;
        for tau in 1..=max_lag {
            running_sum += self.diff_buf[tau];
            self.cmndf_buf[tau] = if running_sum > 1e-12 {
                self.diff_buf[tau] * (tau as f64) / running_sum
            } else {
                1.0
            };
        }

        // Step 4: absolute threshold picking the first local dip below YIN_THRESHOLD.
        let mut chosen: Option<usize> = None;
        let mut tau = min_lag;
        while tau <= max_lag {
            if self.cmndf_buf[tau] < YIN_THRESHOLD {
                while tau + 1 <= max_lag && self.cmndf_buf[tau + 1] < self.cmndf_buf[tau] {
                    tau += 1;
                }
                chosen = Some(tau);
                break;
            }
            tau += 1;
        }

        let best_tau = match chosen {
            Some(t) => t,
            None => {
                let mut argmin = min_lag;
                let mut min_val = self.cmndf_buf[min_lag];
                for t in (min_lag + 1)..=max_lag {
                    let v = self.cmndf_buf[t];
                    if v < min_val {
                        min_val = v;
                        argmin = t;
                    }
                }
                if min_val < YIN_FALLBACK_THRESHOLD {
                    argmin
                } else {
                    return None;
                }
            }
        };

        // Step 5: parabolic sub-sample interpolation around best_tau.
        let refined_tau = if best_tau >= 2 && best_tau < max_lag {
            let s0 = self.cmndf_buf[best_tau - 1];
            let s1 = self.cmndf_buf[best_tau];
            let s2 = self.cmndf_buf[best_tau + 1];
            let denom = 2.0 * (s0 - 2.0 * s1 + s2);
            if denom.abs() > 1e-12 {
                let shift = ((s0 - s2) / denom).clamp(-1.0, 1.0);
                best_tau as f64 + shift
            } else {
                best_tau as f64
            }
        } else {
            best_tau as f64
        };

        if !refined_tau.is_finite() || refined_tau <= 0.0 {
            return None;
        }
        let hz = sr / refined_tau;
        if hz.is_finite() && hz >= f64::from(PITCH_MIN_HZ) && hz <= f64::from(PITCH_MAX_HZ) {
            Some(hz as f32)
        } else {
            None
        }
    }
}

fn classify_coarse_phone(
    speaking: bool,
    voiced: bool,
    rms: f32,
    zcr: f32,
    low_r: f32,
    mid_r: f32,
    high_r: f32,
) -> Phone {
    if !speaking {
        return Phone::Rest;
    }
    if !voiced {
        return if rms < 0.06 && low_r > 0.45 {
            Phone::P
        } else if high_r > 0.50 && zcr > 0.28 {
            Phone::S
        } else if high_r > 0.30 && mid_r > 0.25 && zcr > 0.16 {
            Phone::Sh
        } else if zcr > 0.12 {
            Phone::F
        } else {
            Phone::P
        };
    }
    if low_r > 0.80 && rms < 0.12 {
        Phone::M
    } else if high_r > 0.35 && zcr > 0.16 {
        Phone::V
    } else if low_r > 0.72 {
        Phone::U
    } else if low_r > 0.52 && mid_r < 0.38 {
        Phone::O
    } else if mid_r >= 0.35 && low_r <= 0.55 {
        Phone::A
    } else if high_r > 0.18 || mid_r > 0.28 {
        Phone::I
    } else {
        Phone::A
    }
}

/// Configuration for [`ProsodyFaceDriver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProsodyFaceConfig {
    /// Base exponential muscle smoothing time constant in seconds.
    pub tau_s: f32,
    /// Gain mapping elevated pitch/emphasis to inner & outer brow lift.
    pub brow_pitch_gain: f32,
    /// Gain mapping syllable onsets to transient head nod amplitude (radians).
    pub nod_onset_gain: f32,
    /// Gain mapping pitch slope and elevation to subtle head tilt (radians).
    pub tilt_gain: f32,
    /// Resting breath cycle frequency in Hz.
    pub breath_rate_hz: f32,
    /// Biological left/right onset & subtle amplitude asymmetry factor (`0.0..=0.25`).
    pub asymmetry_factor: f32,
    /// Minimum `lips_together` seal activation enforced during bilabial `M/B/P`.
    pub bilabial_seal_strength: f32,
    /// Minimum `roll_lower_lip` tuck activation enforced during labiodental `F/V`.
    pub labiodental_tuck_strength: f32,
}

impl Default for ProsodyFaceConfig {
    fn default() -> Self {
        Self {
            tau_s: 0.045,
            brow_pitch_gain: 0.55,
            nod_onset_gain: 0.14,
            tilt_gain: 0.08,
            breath_rate_hz: 0.24,
            asymmetry_factor: 0.045,
            bilabial_seal_strength: 0.98,
            labiodental_tuck_strength: 0.88,
        }
    }
}

impl ProsodyFaceConfig {
    #[must_use]
    fn sanitized(self) -> Self {
        Self {
            tau_s: if self.tau_s.is_finite() && self.tau_s > 1e-4 {
                self.tau_s.clamp(0.005, 1.0)
            } else {
                0.045
            },
            brow_pitch_gain: clean_non_neg(self.brow_pitch_gain, 0.55).min(2.0),
            nod_onset_gain: clean_non_neg(self.nod_onset_gain, 0.14).min(0.6),
            tilt_gain: clean_non_neg(self.tilt_gain, 0.08).min(0.4),
            breath_rate_hz: if self.breath_rate_hz.is_finite() && self.breath_rate_hz > 0.0 {
                self.breath_rate_hz.clamp(0.05, 2.0)
            } else {
                0.24
            },
            asymmetry_factor: clean_non_neg(self.asymmetry_factor, 0.045).min(0.25),
            bilabial_seal_strength: clean_unit(self.bilabial_seal_strength).max(0.90),
            labiodental_tuck_strength: clean_unit(self.labiodental_tuck_strength).max(0.75),
        }
    }
}

/// Per-frame output from [`ProsodyFaceDriver`].
#[derive(Clone, Debug)]
pub struct ProsodyFaceOutput {
    /// 65-channel facial muscle state.
    pub muscles: FaceMuscleState,
    /// Pitch-axis micro head nod angle in radians.
    pub head_nod_rad: f32,
    /// Roll-axis subtle head tilt angle in radians.
    pub head_tilt_rad: f32,
    /// Normalized respiration cycle phase in `[0.0, 1.0)`.
    pub breath_phase: f32,
    /// Estimated normalized inter-lip gap (`0.0` = sealed, `1.0` = wide open).
    pub lip_gap_estimate: f32,
}

/// Live audio-prosody and timed-phoneme facial driver with guaranteed bilabial seals
/// and labiodental lower-lip tuck.
#[derive(Clone, Debug)]
pub struct ProsodyFaceDriver {
    config: ProsodyFaceConfig,
    muscles: FaceMuscleState,
    head_nod_rad: f32,
    head_tilt_rad: f32,
    breath_phase: f32,
    nod_impulse: f32,
    onset_pulse: f32,
    last_contact_phone: Option<Phone>,
    contact_guard_weight: f32,
    cached_sounds: Vec<Sound>,
    cached_window_start_s: f32,
    cached_duration_s: f32,
    cached_frames: Vec<FaceMuscleState>,
}

impl Default for ProsodyFaceDriver {
    fn default() -> Self {
        Self::new(ProsodyFaceConfig::default())
    }
}

impl ProsodyFaceDriver {
    /// Creates a new driver with sanitized `config`.
    #[must_use]
    pub fn new(config: ProsodyFaceConfig) -> Self {
        Self {
            config: config.sanitized(),
            muscles: FaceMuscleState::neutral(),
            head_nod_rad: 0.0,
            head_tilt_rad: 0.0,
            breath_phase: 0.0,
            nod_impulse: 0.0,
            onset_pulse: 0.0,
            last_contact_phone: None,
            contact_guard_weight: 0.0,
            cached_sounds: Vec::new(),
            cached_window_start_s: 0.0,
            cached_duration_s: 0.0,
            cached_frames: Vec::new(),
        }
    }

    /// Resets dynamic muscle, head, and respiration state to neutral.
    pub fn reset(&mut self) {
        self.muscles = FaceMuscleState::neutral();
        self.head_nod_rad = 0.0;
        self.head_tilt_rad = 0.0;
        self.breath_phase = 0.0;
        self.nod_impulse = 0.0;
        self.onset_pulse = 0.0;
        self.last_contact_phone = None;
        self.contact_guard_weight = 0.0;
        self.cached_sounds.clear();
        self.cached_window_start_s = 0.0;
        self.cached_duration_s = 0.0;
        self.cached_frames.clear();
    }

    /// Estimates normalized inter-lip gap from `muscles` (`0.0` sealed, `1.0` wide open).
    #[must_use]
    pub fn estimate_lip_gap(muscles: &FaceMuscleState) -> f32 {
        let jaw = clean_unit(muscles.values[57]);
        let seal = 0.5 * (clean_unit(muscles.values[44]) + clean_unit(muscles.values[45]));
        let press = 0.5 * (clean_unit(muscles.values[40]) + clean_unit(muscles.values[41]));
        let tuck = 0.5 * (clean_unit(muscles.values[38]) + clean_unit(muscles.values[39]));
        let open = jaw * (1.0 - 0.96 * seal).max(0.0);
        let residual = open * (1.0 - 0.65 * press).max(0.0) * (1.0 - 0.35 * tuck).max(0.0);
        let base_gap = (1.0 - seal) * 0.08 * jaw;
        (residual + base_gap).clamp(0.0, 1.0)
    }

    /// Steps the driver directly from a live [`ProsodyFrame`].
    pub fn step_prosody(&mut self, frame: &ProsodyFrame, dt_s: f32) -> ProsodyFaceOutput {
        let cfg = self.config.sanitized();
        let dt = clean_non_neg(dt_s, 0.0).min(0.25);
        let rms = clean_unit(frame.rms_energy);

        let mut target = FaceMuscleState::neutral();
        let pause_breath = self.apply_upper_face_prosody(&mut target, frame, dt, cfg);

        // Coarse phoneme mouth articulation.
        apply_coarse_phone_target(&mut target, frame.phone, rms, pause_breath);
        // Reinforce target before smoothing so the internal state glides smoothly toward contact.
        enforce_contact_guards(&mut target, frame.phone, cfg, 1.0);

        // Smooth with subtle biological L/R onset asymmetry.
        self.smooth_toward(&target, dt, cfg.tau_s, cfg.asymmetry_factor);

        // Apply contact guard on an emitted copy so self.muscles is never hard-overwritten.
        let emitted = self.emit_with_contact_guard(frame.phone, dt, cfg);

        let lip_gap_estimate = Self::estimate_lip_gap(&emitted);
        ProsodyFaceOutput {
            muscles: emitted,
            head_nod_rad: self.head_nod_rad,
            head_tilt_rad: self.head_tilt_rad,
            breath_phase: self.breath_phase,
            lip_gap_estimate,
        }
    }

    /// Steps the driver from timed [`Sound`] segments using [`Talk::builtin`] when
    /// available, layered with optional upper-face prosody and guaranteed bilabial
    /// (`M/B/P`) closure (`lip_gap_estimate <= 0.02`) and labiodental (`F/V`) tuck.
    pub fn step_timed_sounds(
        &mut self,
        sounds: &[Sound],
        t_sec: f32,
        dt_s: f32,
        prosody: Option<&ProsodyFrame>,
    ) -> ProsodyFaceOutput {
        let cfg = self.config.sanitized();
        let t = clean_non_neg(t_sec, 0.0);
        let dt = clean_non_neg(dt_s, 0.0).min(0.25);

        // Sample learned coarticulated mouth trajectory from Talk::builtin().
        let mut target = self.sample_talk_pose(sounds, t);

        // Layer upper-face prosody micro-life (or relax cleanly when absent).
        if let Some(p) = prosody {
            let _ = self.apply_upper_face_prosody(&mut target, p, dt, cfg);
        } else {
            self.breath_phase = (self.breath_phase + dt * cfg.breath_rate_hz).rem_euclid(1.0);
            let decay_onset = if dt > 0.0 { (-dt / 0.14).exp() } else { 1.0 };
            self.onset_pulse *= decay_onset;
            let decay_nod = if dt > 0.0 { (-dt / 0.18).exp() } else { 1.0 };
            self.nod_impulse *= decay_nod;
            self.head_nod_rad *= decay_nod;
            self.head_tilt_rad *= decay_nod;
        }

        // Determine highest-priority active phoneme at t (including fast 60 ms stops).
        let active_phone = find_active_phone(sounds, t, dt);
        enforce_contact_guards(&mut target, active_phone, cfg, 1.0);

        self.smooth_toward(&target, dt, cfg.tau_s, cfg.asymmetry_factor);
        let emitted = self.emit_with_contact_guard(active_phone, dt, cfg);

        let lip_gap_estimate = Self::estimate_lip_gap(&emitted);
        ProsodyFaceOutput {
            muscles: emitted,
            head_nod_rad: self.head_nod_rad,
            head_tilt_rad: self.head_tilt_rad,
            breath_phase: self.breath_phase,
            lip_gap_estimate,
        }
    }

    /// Advances head/breath/onset dynamics for `frame`, layers upper-face prosody
    /// channels (brows `0..=3`, eyelid/brow helpers `8, 9, 16, 17`, cheeks `28, 29`,
    /// nostrils `48, 49`) onto `target` via `max`, and returns `pause_breath`.
    fn apply_upper_face_prosody(
        &mut self,
        target: &mut FaceMuscleState,
        frame: &ProsodyFrame,
        dt: f32,
        cfg: ProsodyFaceConfig,
    ) -> f32 {
        let rms = clean_unit(frame.rms_energy);
        let pitch_norm = clean_bipolar(frame.pitch_norm);
        let pitch_slope = clean_bipolar(frame.pitch_slope);
        let onset = clean_unit(frame.syllable_onset);
        let emphasis = clean_unit(frame.emphasis);
        let pause_sec = clean_non_neg(frame.pause_sec, 0.0);

        // Advance respiration phase; slight boost during speaking pauses models inhale.
        let inhale_boost = if !frame.speaking && pause_sec > 0.35 {
            1.4
        } else {
            1.0
        };
        self.breath_phase =
            (self.breath_phase + dt * cfg.breath_rate_hz * inhale_boost).rem_euclid(1.0);
        let breath_inhale = (0.5 - 0.5 * (2.0 * PI * self.breath_phase).cos()).clamp(0.0, 1.0);

        // Transient onset pulse & head nod/tilt dynamics.
        let decay_onset = if dt > 0.0 { (-dt / 0.14).exp() } else { 1.0 };
        self.onset_pulse = (self.onset_pulse * decay_onset).max(onset);

        let decay_nod = if dt > 0.0 { (-dt / 0.18).exp() } else { 1.0 };
        self.nod_impulse = (self.nod_impulse * decay_nod
            + onset * cfg.nod_onset_gain * (0.65 + 0.35 * emphasis))
            .clamp(-0.28, 0.28);

        let nod_alpha = if dt > 0.0 {
            (1.0 - (-dt / 0.05).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.head_nod_rad += (self.nod_impulse - self.head_nod_rad) * nod_alpha;

        let tilt_target =
            ((pitch_slope * 0.6 + pitch_norm * 0.3) * cfg.tilt_gain).clamp(-0.22, 0.22);
        let tilt_alpha = if dt > 0.0 {
            (1.0 - (-dt / 0.18).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.head_tilt_rad += (tilt_target - self.head_tilt_rad) * tilt_alpha;

        // Upper-face prosody: pitch-peak brow elevation + onset cheek/eyelid helpers.
        let r_scale = 1.0 - 0.5 * cfg.asymmetry_factor;
        let brow_drive =
            clean_unit((pitch_norm.max(0.0) + 0.35 * emphasis) * cfg.brow_pitch_gain);
        target.values[0] = target.values[0].max(brow_drive);
        target.values[1] = target.values[1].max(brow_drive * r_scale);
        target.values[2] = target.values[2].max(brow_drive * 0.78);
        target.values[3] = target.values[3].max(brow_drive * 0.78 * r_scale);

        let cheek_drive = clean_unit(0.28 * self.onset_pulse + 0.18 * emphasis + 0.12 * rms);
        target.values[28] = target.values[28].max(cheek_drive);
        target.values[29] = target.values[29].max(cheek_drive * r_scale);
        target.values[8] = target.values[8].max(cheek_drive * 0.35);
        target.values[9] = target.values[9].max(cheek_drive * 0.35 * r_scale);
        target.values[16] = target.values[16].max(cheek_drive * 0.24);
        target.values[17] = target.values[17].max(cheek_drive * 0.24 * r_scale);

        // Pause-triggered breath intake adds subtle nostril flare and relaxed parting.
        let pause_breath = if !frame.speaking && pause_sec > 0.35 {
            breath_inhale * ((pause_sec - 0.35) / 0.5).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let nostril_drive = pause_breath * 0.32 + emphasis * 0.18;
        target.values[48] = target.values[48].max(nostril_drive);
        target.values[49] = target.values[49].max(nostril_drive);
        pause_breath
    }

    /// Returns a copy of `self.muscles` with active contact guards applied and
    /// smooth exponential release decay on exit, leaving `self.muscles` untouched.
    fn emit_with_contact_guard(
        &mut self,
        phone: Phone,
        dt: f32,
        cfg: ProsodyFaceConfig,
    ) -> FaceMuscleState {
        let mut emitted = self.muscles;
        if contact_priority(phone) > 0 {
            self.last_contact_phone = Some(phone);
            self.contact_guard_weight = 1.0;
            enforce_contact_guards(&mut emitted, phone, cfg, 1.0);
        } else if let Some(prev_phone) = self.last_contact_phone {
            let decay = if dt > 0.0 {
                (-dt / CONTACT_GUARD_RELEASE_TAU_S).exp()
            } else {
                1.0
            };
            self.contact_guard_weight *= decay;
            if self.contact_guard_weight > 1e-3 {
                enforce_contact_guards(&mut emitted, prev_phone, cfg, self.contact_guard_weight);
            } else {
                self.contact_guard_weight = 0.0;
                self.last_contact_phone = None;
            }
        }
        emitted
    }

    fn sample_talk_pose(&mut self, sounds: &[Sound], t_sec: f32) -> FaceMuscleState {
        if sounds.is_empty() {
            return FaceMuscleState::neutral();
        }
        let all_finite = sounds
            .iter()
            .all(|s| s.start.is_finite() && s.end.is_finite() && s.end >= s.start);
        if !all_finite {
            return FaceMuscleState::neutral();
        }

        let max_end = sounds
            .iter()
            .map(|s| s.end.max(0.0))
            .fold(0.0f32, f32::max);
        if max_end <= 1e-6 {
            return FaceMuscleState::neutral();
        }
        let total_duration_s = max_end + 0.1;
        if t_sec > total_duration_s {
            return FaceMuscleState::neutral();
        }

        let same_sounds = self.cached_sounds.len() == sounds.len()
            && self
                .cached_sounds
                .iter()
                .zip(sounds.iter())
                .all(|(a, b)| a == b);

        let windowed = total_duration_s > MAX_CACHED_TALK_DURATION_S;
        let cache_hit = if !same_sounds || self.cached_frames.is_empty() {
            false
        } else if !windowed {
            self.cached_window_start_s == 0.0
                && (self.cached_duration_s - total_duration_s.max(0.05)).abs() < 1e-4
        } else {
            let win_start = self.cached_window_start_s;
            let win_end = win_start + self.cached_duration_s;
            let inside_left = if win_start > 1e-4 {
                t_sec >= win_start + TALK_WINDOW_MARGIN_S
            } else {
                t_sec >= 0.0
            };
            let inside_right = if win_end < total_duration_s - 1e-4 {
                t_sec <= win_end - TALK_WINDOW_MARGIN_S
            } else {
                t_sec <= win_end
            };
            inside_left && inside_right
        };

        if !cache_hit {
            if !windowed {
                let duration_s = total_duration_s.max(0.05);
                self.cached_sounds = sounds.to_vec();
                self.cached_window_start_s = 0.0;
                self.cached_duration_s = duration_s;
                self.cached_frames = Talk::builtin().say(sounds, duration_s, TALK_SAMPLE_FPS);
            } else {
                let win_start = (t_sec - TALK_WINDOW_HALF_S)
                    .clamp(0.0, (total_duration_s - 0.05).max(0.0));
                let win_end = (t_sec + TALK_WINDOW_HALF_S)
                    .min(total_duration_s)
                    .max(win_start + 0.05);
                let duration_s = (win_end - win_start).clamp(0.05, MAX_CACHED_TALK_DURATION_S);
                let shifted: Vec<Sound> = sounds
                    .iter()
                    .filter_map(|s| {
                        let s_start = s.start.max(0.0);
                        let s_end = s.end.max(s_start);
                        if s_end < win_start - TALK_WINDOW_PAD_S
                            || s_start > win_end + TALK_WINDOW_PAD_S
                        {
                            return None;
                        }
                        Some(Sound {
                            phone: s.phone,
                            start: s_start - win_start,
                            end: s_end - win_start,
                        })
                    })
                    .collect();
                if shifted.is_empty() {
                    return FaceMuscleState::neutral();
                }
                self.cached_sounds = sounds.to_vec();
                self.cached_window_start_s = win_start;
                self.cached_duration_s = duration_s;
                self.cached_frames = Talk::builtin().say(&shifted, duration_s, TALK_SAMPLE_FPS);
            }
        }

        if self.cached_frames.is_empty() {
            return FaceMuscleState::neutral();
        }
        let local_t = t_sec - self.cached_window_start_s;
        if local_t < 0.0 || local_t > self.cached_duration_s {
            return FaceMuscleState::neutral();
        }

        let max_idx = (self.cached_frames.len() - 1) as f32;
        let x = (local_t * TALK_SAMPLE_FPS - 0.5).clamp(0.0, max_idx);
        let i0 = x as usize;
        let i1 = (i0 + 1).min(self.cached_frames.len() - 1);
        let frac = x.fract();

        let a = &self.cached_frames[i0];
        let b = &self.cached_frames[i1];
        let mut out = FaceMuscleState::neutral();
        for c in 0..FACE_MUSCLE_CHANNELS {
            out.values[c] = a.values[c] + (b.values[c] - a.values[c]) * frac;
        }
        out.sanitized();
        out
    }

    fn smooth_toward(
        &mut self,
        target: &FaceMuscleState,
        dt: f32,
        base_tau: f32,
        asym: f32,
    ) {
        if dt <= 0.0 {
            self.muscles = target.clamped();
            return;
        }
        let tau_l = (base_tau * (1.0 - asym)).max(0.004);
        let tau_r = (base_tau * (1.0 + asym)).max(0.004);
        let alpha_l = (1.0 - (-dt / tau_l).exp()).clamp(0.0, 1.0);
        let alpha_r = (1.0 - (-dt / tau_r).exp()).clamp(0.0, 1.0);
        let alpha_mid = (1.0 - (-dt / base_tau.max(0.004)).exp()).clamp(0.0, 1.0);

        for c in 0..FACE_MUSCLE_CHANNELS {
            let alpha = if c >= 56 {
                alpha_mid
            } else if c % 2 == 0 {
                alpha_l
            } else {
                alpha_r
            };
            let cur = if self.muscles.values[c].is_finite() {
                self.muscles.values[c]
            } else {
                0.0
            };
            let tgt = if is_bipolar_channel(c) {
                clean_bipolar(target.values[c])
            } else {
                clean_unit(target.values[c])
            };
            self.muscles.values[c] = cur + (tgt - cur) * alpha;
        }
        self.muscles.sanitized();
    }
}

fn find_active_phone(sounds: &[Sound], t_sec: f32, dt_s: f32) -> Phone {
    let half_dt = 0.5 * dt_s.max(0.0);
    let mut best = Phone::Rest;
    let mut best_prio = 0u8;
    for s in sounds {
        if !s.start.is_finite() || !s.end.is_finite() || s.end < s.start {
            continue;
        }
        let start = s.start.max(0.0);
        let end = s.end.max(start);
        if t_sec + half_dt >= start && t_sec - half_dt <= end {
            let prio = contact_priority(s.phone);
            if best == Phone::Rest || prio > best_prio {
                best = s.phone;
                best_prio = prio;
            }
        }
    }
    best
}

fn apply_coarse_phone_target(
    target: &mut FaceMuscleState,
    phone: Phone,
    rms: f32,
    pause_breath: f32,
) {
    let energy = clean_unit(rms * 2.2);
    match phone {
        Phone::M => {
            target.values[44] = 0.98;
            target.values[45] = 0.98;
            target.values[40] = 0.48;
            target.values[41] = 0.48;
            target.values[26] = 0.36;
            target.values[27] = 0.36;
            target.values[56] = 0.14;
            target.values[57] = 0.0;
        }
        Phone::B | Phone::P => {
            target.values[44] = 0.98;
            target.values[45] = 0.98;
            target.values[40] = 0.74;
            target.values[41] = 0.74;
            target.values[42] = 0.32;
            target.values[43] = 0.32;
            target.values[26] = 0.44;
            target.values[27] = 0.44;
            target.values[56] = 0.18;
            target.values[57] = 0.0;
        }
        Phone::F | Phone::V => {
            target.values[38] = 0.88;
            target.values[39] = 0.88;
            target.values[42] = 0.56;
            target.values[43] = 0.56;
            target.values[14] = 0.34;
            target.values[15] = 0.34;
            target.values[44] = 0.36;
            target.values[45] = 0.36;
            target.values[40] = 0.22;
            target.values[41] = 0.22;
            target.values[56] = 0.28;
            target.values[57] = 0.10;
        }
        Phone::A => {
            target.values[57] = (0.18 + 0.30 * energy).clamp(0.0, 0.52);
            target.values[22] = 0.24 * energy;
            target.values[23] = 0.24 * energy;
            target.values[14] = 0.14 * energy;
            target.values[15] = 0.14 * energy;
        }
        Phone::O => {
            target.values[57] = (0.14 + 0.20 * energy).clamp(0.0, 0.38);
            target.values[26] = 0.56;
            target.values[27] = 0.56;
            target.values[34] = 0.64;
            target.values[35] = 0.64;
            target.values[60] = 0.12;
        }
        Phone::U => {
            target.values[57] = (0.10 + 0.14 * energy).clamp(0.0, 0.28);
            target.values[26] = 0.68;
            target.values[27] = 0.68;
            target.values[34] = 0.82;
            target.values[35] = 0.82;
            target.values[60] = 0.16;
        }
        Phone::I => {
            target.values[57] = (0.10 + 0.14 * energy).clamp(0.0, 0.28);
            target.values[24] = 0.38;
            target.values[25] = 0.38;
            target.values[16] = target.values[16].max(0.18);
            target.values[17] = target.values[17].max(0.18);
        }
        Phone::S => {
            target.values[57] = 0.09;
            target.values[24] = 0.26;
            target.values[25] = 0.26;
            target.values[42] = 0.22;
            target.values[43] = 0.22;
        }
        Phone::Sh => {
            target.values[57] = 0.11;
            target.values[34] = 0.46;
            target.values[35] = 0.46;
            target.values[42] = 0.18;
            target.values[43] = 0.18;
        }
        Phone::Rest => {
            target.values[57] = pause_breath * 0.04;
        }
        _ => {
            target.values[57] = (0.12 * energy).clamp(0.0, 0.24);
        }
    }
}

#[inline]
fn blend_floor(val: &mut f32, floor: f32, weight: f32) {
    let clamped = val.max(floor);
    *val += (clamped - *val) * weight;
}

#[inline]
fn blend_ceil(val: &mut f32, ceil: f32, weight: f32) {
    let clamped = val.min(ceil);
    *val += (clamped - *val) * weight;
}

/// Guarantees airtight bilabial lip seal (`M/B/P`) and crisp labiodental tuck (`F/V`),
/// blended by `weight` in `[0.0, 1.0]` so callers can reinforce targets and apply
/// guards onto emitted copies without hard-overwriting internal smoother state.
fn enforce_contact_guards(
    muscles: &mut FaceMuscleState,
    phone: Phone,
    cfg: ProsodyFaceConfig,
    weight: f32,
) {
    let w = clean_unit(weight);
    if w <= 0.0 {
        return;
    }
    match phone {
        Phone::M | Phone::B | Phone::P => {
            let seal = cfg.bilabial_seal_strength;
            let press = if matches!(phone, Phone::B | Phone::P) {
                0.72
            } else {
                0.48
            };
            blend_floor(&mut muscles.values[44], seal, w);
            blend_floor(&mut muscles.values[45], seal, w);
            blend_floor(&mut muscles.values[40], press, w);
            blend_floor(&mut muscles.values[41], press, w);
            blend_floor(&mut muscles.values[26], 0.34, w);
            blend_floor(&mut muscles.values[27], 0.34, w);
            blend_ceil(&mut muscles.values[57], 0.012, w);
        }
        Phone::F | Phone::V => {
            let tuck = cfg.labiodental_tuck_strength;
            blend_floor(&mut muscles.values[38], tuck, w);
            blend_floor(&mut muscles.values[39], tuck, w);
            blend_floor(&mut muscles.values[42], 0.50, w);
            blend_floor(&mut muscles.values[43], 0.50, w);
            blend_floor(&mut muscles.values[14], 0.28, w);
            blend_floor(&mut muscles.values[15], 0.28, w);
            blend_floor(&mut muscles.values[56], 0.24, w);
            blend_ceil(&mut muscles.values[57], 0.14, w);
            blend_ceil(&mut muscles.values[44], 0.50, w);
            blend_ceil(&mut muscles.values[45], 0.50, w);
        }
        _ => {}
    }
    muscles.sanitized();
}

/// Labeled facial sample associated with a speaker/subject identifier for
/// leave-one-subject-out cross-validation.
#[derive(Clone, Debug)]
pub struct SubjectSample {
    /// Subject identifier used to group held-out CV folds.
    pub subject_id: u32,
    /// Input facial context vector.
    pub context: FaceContext,
    /// Ground-truth 65-channel muscle activation target.
    pub target: FaceMuscleState,
    /// Optional active phoneme label (used to compute `bilabial_seal_rate` on `M/B/P`).
    pub phone: Option<Phone>,
}

/// Summary metrics from [`evaluate_face_instinct_vs_blend`].
#[derive(Clone, Debug)]
pub struct FaceBenchmarkReport {
    /// Number of held-out subjects evaluated.
    pub subjects_evaluated: usize,
    /// Mean absolute error of [`FaceInstinct`] across all held-out samples and channels.
    pub instinct_mae: f32,
    /// Mean absolute error of the inverse-distance pose-blend baseline.
    pub blend_mae: f32,
    /// Root mean squared error of [`FaceInstinct`].
    pub instinct_rmse: f32,
    /// Root mean squared error of the inverse-distance pose-blend baseline.
    pub blend_rmse: f32,
    /// Pearson correlation `r` of [`FaceInstinct`] predictions vs targets.
    pub instinct_pearson_r: f32,
    /// Pearson correlation `r` of the inverse-distance pose-blend baseline vs targets.
    pub blend_pearson_r: f32,
    /// Fraction of held-out `M/B/P` samples achieving firm bilabial lip seal.
    pub bilabial_seal_rate: f32,
    /// `true` iff `instinct_mae < blend_mae` (and both are finite).
    pub beats_blend: bool,
}

#[derive(Default)]
struct MetricAccum {
    n: usize,
    abs_err: f64,
    sq_err: f64,
    sum_p: f64,
    sum_t: f64,
    sum_pp: f64,
    sum_tt: f64,
    sum_pt: f64,
}

impl MetricAccum {
    fn push(&mut self, pred: &FaceMuscleState, target: &FaceMuscleState) {
        for c in 0..FACE_MUSCLE_CHANNELS {
            let p = f64::from(if pred.values[c].is_finite() {
                pred.values[c]
            } else {
                0.0
            });
            let t = f64::from(if target.values[c].is_finite() {
                target.values[c]
            } else {
                0.0
            });
            let d = p - t;
            self.n += 1;
            self.abs_err += d.abs();
            self.sq_err += d * d;
            self.sum_p += p;
            self.sum_t += t;
            self.sum_pp += p * p;
            self.sum_tt += t * t;
            self.sum_pt += p * t;
        }
    }

    fn finish(&self) -> (f32, f32, f32) {
        if self.n == 0 {
            return (0.0, 0.0, 0.0);
        }
        let inv_n = 1.0 / self.n as f64;
        let mae = (self.abs_err * inv_n) as f32;
        let rmse = (self.sq_err * inv_n).sqrt() as f32;
        let cov = self.sum_pt - self.sum_p * self.sum_t * inv_n;
        let var_p = (self.sum_pp - self.sum_p * self.sum_p * inv_n).max(0.0);
        let var_t = (self.sum_tt - self.sum_t * self.sum_t * inv_n).max(0.0);
        let denom = (var_p * var_t).sqrt();
        let r = if denom > 1e-12 {
            (cov / denom).clamp(-1.0, 1.0) as f32
        } else {
            0.0
        };
        (mae, rmse, r)
    }
}

fn inverse_distance_blend(
    train: &[(FaceContext, FaceMuscleState)],
    query: &FaceContext,
    k: usize,
) -> FaceMuscleState {
    if train.is_empty() {
        return FaceMuscleState::neutral();
    }
    let q = query.sanitized().to_array();
    let mut dists: Vec<(f32, usize)> = Vec::with_capacity(train.len());
    for (idx, (ctx, _)) in train.iter().enumerate() {
        let a = ctx.sanitized().to_array();
        let mut d2 = 0.0f32;
        for j in 0..FACE_CONTEXT_DIM {
            let diff = q[j] - a[j];
            d2 += diff * diff;
        }
        dists.push((d2, idx));
    }
    dists.sort_by(|x, y| x.0.total_cmp(&y.0));
    let take_n = k.max(1).min(dists.len());

    let mut acc = [0.0f64; FACE_MUSCLE_CHANNELS];
    let mut w_sum = 0.0f64;
    for &(d2, idx) in dists.iter().take(take_n) {
        let w = 1.0 / (f64::from(d2.max(0.0)) + 1e-4);
        let st = &train[idx].1;
        for (c, slot) in acc.iter_mut().enumerate() {
            *slot += f64::from(st.values[c]) * w;
        }
        w_sum += w;
    }

    let mut out = FaceMuscleState::neutral();
    if w_sum > 1e-12 {
        for (c, dst) in out.values.iter_mut().enumerate() {
            *dst = (acc[c] / w_sum) as f32;
        }
    }
    out.clamped()
}

/// Evaluates [`FaceInstinct`] against a top-`k` nearest-context inverse-distance
/// pose-blend baseline using true leave-one-subject-out cross-validation.
///
/// Returns a zeroed report with `beats_blend = false` when fewer than 2 distinct
/// subjects are present.
#[must_use]
pub fn evaluate_face_instinct_vs_blend(
    samples: &[SubjectSample],
    epochs: usize,
) -> FaceBenchmarkReport {
    let mut subject_ids: Vec<u32> = samples.iter().map(|s| s.subject_id).collect();
    subject_ids.sort_unstable();
    subject_ids.dedup();

    if subject_ids.len() < 2 {
        return FaceBenchmarkReport {
            subjects_evaluated: 0,
            instinct_mae: 0.0,
            blend_mae: 0.0,
            instinct_rmse: 0.0,
            blend_rmse: 0.0,
            instinct_pearson_r: 0.0,
            blend_pearson_r: 0.0,
            bilabial_seal_rate: 0.0,
            beats_blend: false,
        };
    }

    let mut instinct_acc = MetricAccum::default();
    let mut blend_acc = MetricAccum::default();
    let mut bilabial_total = 0usize;
    let mut bilabial_sealed = 0usize;
    let mut evaluated = 0usize;

    for &held_out in &subject_ids {
        let mut train: Vec<(FaceContext, FaceMuscleState)> = Vec::new();
        let mut test: Vec<&SubjectSample> = Vec::new();
        for s in samples {
            if s.subject_id == held_out {
                test.push(s);
            } else {
                train.push((s.context.sanitized(), s.target.clamped()));
            }
        }
        if train.is_empty() || test.is_empty() {
            continue;
        }

        let seed = 0x5EED_0001u32.wrapping_add(held_out.wrapping_mul(2_654_435_761));
        let model = FaceInstinct::train_from_samples(&train, epochs, seed, "loso_cv");

        for s in test {
            let ctx = s.context.sanitized();
            let target = s.target.clamped();
            let pred_instinct = model.predict(&ctx);
            let pred_blend = inverse_distance_blend(&train, &ctx, BLEND_TOP_K);

            instinct_acc.push(&pred_instinct, &target);
            blend_acc.push(&pred_blend, &target);

            if matches!(s.phone, Some(Phone::M | Phone::B | Phone::P)) {
                bilabial_total += 1;
                let seal = 0.5 * (pred_instinct.values[44] + pred_instinct.values[45]);
                let jaw = pred_instinct.values[57];
                if seal >= 0.70 && jaw <= 0.15 {
                    bilabial_sealed += 1;
                }
            }
        }
        evaluated += 1;
    }

    let (instinct_mae, instinct_rmse, instinct_pearson_r) = instinct_acc.finish();
    let (blend_mae, blend_rmse, blend_pearson_r) = blend_acc.finish();
    let bilabial_seal_rate = if bilabial_total > 0 {
        bilabial_sealed as f32 / bilabial_total as f32
    } else {
        0.0
    };
    let beats_blend = instinct_mae.is_finite()
        && blend_mae.is_finite()
        && instinct_mae < blend_mae;

    FaceBenchmarkReport {
        subjects_evaluated: evaluated,
        instinct_mae,
        blend_mae,
        instinct_rmse,
        blend_rmse,
        instinct_pearson_r,
        blend_pearson_r,
        bilabial_seal_rate,
        beats_blend,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_harmonic(freq_hz: f32, sample_rate_hz: f32, len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / sample_rate_hz;
                let w = 2.0 * PI * freq_hz * t;
                amp * (0.65 * w.sin() + 0.25 * (2.0 * w).sin() + 0.10 * (3.0 * w).sin())
            })
            .collect()
    }

    fn all_finite(st: &FaceMuscleState) -> bool {
        st.values.iter().all(|v| v.is_finite())
    }

    fn frame_all_finite(f: &ProsodyFrame) -> bool {
        f.rms_energy.is_finite()
            && f.pitch_norm.is_finite()
            && f.pitch_slope.is_finite()
            && f.syllable_onset.is_finite()
            && f.emphasis.is_finite()
            && f.pause_sec.is_finite()
    }

    #[test]
    fn yin_pitch_accuracy_150hz() {
        let sr = 16_000.0;
        let pcm = synth_harmonic(150.0, sr, 512, 0.5);
        let mut ext = AudioProsodyExtractor::new(sr);
        let frame = ext.process_frame(&pcm);
        assert!(frame.speaking);
        let hz = ext.last_pitch_hz().expect("expected pitch lock at 150 Hz");
        let rel_err = (hz - 150.0).abs() / 150.0;
        assert!(
            rel_err < 0.025,
            "150 Hz pitch error too high: got {hz:.2} Hz (rel_err={rel_err:.4})"
        );
    }

    #[test]
    fn yin_pitch_accuracy_240hz() {
        let sr = 16_000.0;
        let pcm = synth_harmonic(240.0, sr, 512, 0.5);
        let mut ext = AudioProsodyExtractor::new(sr);
        let frame = ext.process_frame(&pcm);
        assert!(frame.speaking);
        let hz = ext.last_pitch_hz().expect("expected pitch lock at 240 Hz");
        let rel_err = (hz - 240.0).abs() / 240.0;
        assert!(
            rel_err < 0.025,
            "240 Hz pitch error too high: got {hz:.2} Hz (rel_err={rel_err:.4})"
        );
    }

    #[test]
    fn silence_frame_updates_pause_and_unvoiced() {
        let sr = 16_000.0;
        let mut ext = AudioProsodyExtractor::new(sr);
        let silence = vec![0.0f32; 512];
        let f1 = ext.process_frame(&silence);
        assert!(!f1.speaking);
        assert_eq!(f1.phone, Phone::Rest);
        assert_eq!(ext.last_pitch_hz(), None);
        assert!(f1.pause_sec > 0.0);

        let f2 = ext.process_frame(&silence);
        assert!(!f2.speaking);
        assert!(f2.pause_sec > f1.pause_sec);
        assert_eq!(ext.last_pitch_hz(), None);
    }

    #[test]
    fn speech_burst_triggers_syllable_onset() {
        let sr = 16_000.0;
        let mut ext = AudioProsodyExtractor::new(sr);
        let silence = vec![0.0f32; 512];
        let burst = synth_harmonic(180.0, sr, 512, 0.55);

        let f0 = ext.process_frame(&silence);
        assert!(!f0.speaking);
        assert_eq!(f0.syllable_onset, 0.0);

        let f1 = ext.process_frame(&burst);
        assert!(f1.speaking);
        assert_eq!(f1.pause_sec, 0.0);
        assert!(
            f1.syllable_onset > 0.5,
            "expected strong onset pulse on burst, got {}",
            f1.syllable_onset
        );
    }

    #[test]
    fn bilabial_seal_guaranteed_on_fast_60ms_mbp() {
        for &bilabial in &[Phone::M, Phone::B, Phone::P] {
            let sounds = [
                Sound { phone: Phone::A, start: 0.00, end: 0.12 },
                Sound { phone: bilabial, start: 0.12, end: 0.18 },
                Sound { phone: Phone::A, start: 0.18, end: 0.30 },
            ];
            let mut driver = ProsodyFaceDriver::default();
            let dt = 1.0 / 60.0;
            let mut tested_frames = 0usize;
            let mut t = 0.0f32;
            while t < 0.30 {
                let out = driver.step_timed_sounds(&sounds, t, dt, None);
                assert!(all_finite(&out.muscles));
                if t >= 0.12 && t <= 0.18 {
                    tested_frames += 1;
                    assert!(
                        out.lip_gap_estimate <= 0.02,
                        "bilabial {bilabial:?} leaked at t={t:.4}: lip_gap_estimate={}",
                        out.lip_gap_estimate
                    );
                }
                t += dt;
            }
            assert!(tested_frames >= 3, "expected multiple frames inside 60 ms stop");
        }
    }

    #[test]
    fn labiodental_fv_lower_lip_tuck() {
        for &fricative in &[Phone::F, Phone::V] {
            let mut driver = ProsodyFaceDriver::default();
            let frame = ProsodyFrame {
                speaking: true,
                phone: fricative,
                rms_energy: 0.25,
                pitch_norm: 0.0,
                pitch_slope: 0.0,
                syllable_onset: 0.2,
                emphasis: 0.2,
                pause_sec: 0.0,
            };
            let out = driver.step_prosody(&frame, 1.0 / 60.0);
            assert!(
                out.muscles.values[38] >= 0.85 && out.muscles.values[39] >= 0.85,
                "expected raised roll_lower_lip for {fricative:?}, got ({}, {})",
                out.muscles.values[38],
                out.muscles.values[39]
            );
            assert!(
                out.muscles.values[44] <= 0.55 && out.muscles.values[45] <= 0.55,
                "labiodental {fricative:?} should stay distinct from flat bilabial seal"
            );

            let sounds = [Sound { phone: fricative, start: 0.0, end: 0.08 }];
            let mut timed_driver = ProsodyFaceDriver::default();
            let timed_out = timed_driver.step_timed_sounds(&sounds, 0.04, 1.0 / 60.0, None);
            assert!(timed_out.muscles.values[38] >= 0.85);
            assert!(timed_out.muscles.values[39] >= 0.85);
        }
    }

    #[test]
    fn pitch_peak_brow_nod_and_lr_asymmetry() {
        let mut driver = ProsodyFaceDriver::default();
        let high_prosody = ProsodyFrame {
            speaking: true,
            phone: Phone::A,
            rms_energy: 0.45,
            pitch_norm: 0.9,
            pitch_slope: 0.6,
            syllable_onset: 0.9,
            emphasis: 0.85,
            pause_sec: 0.0,
        };
        let mut out = driver.step_prosody(&high_prosody, 1.0 / 60.0);
        for _ in 0..8 {
            out = driver.step_prosody(&high_prosody, 1.0 / 60.0);
        }
        assert!(
            out.muscles.values[0] > 0.30 && out.muscles.values[1] > 0.30,
            "expected brow raise on pitch peak, got ({}, {})",
            out.muscles.values[0],
            out.muscles.values[1]
        );
        assert!(
            out.head_nod_rad > 0.02,
            "expected positive micro head nod on onset, got {}",
            out.head_nod_rad
        );
        assert!(
            out.muscles.values[28] > 0.15,
            "expected cheek lift on emphasis/onset, got {}",
            out.muscles.values[28]
        );
        assert!(
            (out.muscles.values[0] - out.muscles.values[1]).abs() > 1e-4,
            "expected biological L/R brow asymmetry"
        );
    }

    #[test]
    fn leave_one_subject_out_benchmark_finite_metrics() {
        // Fewer than 2 subjects must return a graceful empty report.
        let single_subject = [SubjectSample {
            subject_id: 1,
            context: FaceContext::default(),
            target: FaceMuscleState::neutral(),
            phone: None,
        }];
        let empty_report = evaluate_face_instinct_vs_blend(&single_subject, 20);
        assert_eq!(empty_report.subjects_evaluated, 0);
        assert!(!empty_report.beats_blend);

        // Synthetic 4-subject dataset with nonlinear expression + bilabial mapping.
        let mut samples = Vec::new();
        let presets: [(FaceContext, FaceMuscleState, Option<Phone>); 5] = [
            (
                FaceContext { valence: 0.8, arousal: 0.4, social_smile: 0.9, ..FaceContext::default() },
                FaceMuscleState::smile(),
                None,
            ),
            (
                FaceContext { valence: -0.7, arousal: 0.7, dominance: 0.6, ..FaceContext::default() },
                FaceMuscleState::angry(),
                None,
            ),
            (
                FaceContext { arousal: 0.8, surprise: 0.9, speech_open: 0.5, ..FaceContext::default() },
                FaceMuscleState::surprised(),
                None,
            ),
            (
                FaceContext { speech_energy: 0.75, speech_open: 0.0, ..FaceContext::default() },
                FaceMuscleState::bilabial_closure_plosive(),
                Some(Phone::P),
            ),
            (
                FaceContext { speech_energy: 0.65, speech_open: 0.45, ..FaceContext::default() },
                FaceMuscleState::talk_ah(),
                Some(Phone::A),
            ),
        ];

        for subj in 0..4u32 {
            let offset = (subj as f32 - 1.5) * 0.025;
            for (ctx, tgt, phone) in &presets {
                let mut c = *ctx;
                c.valence = (c.valence + offset).clamp(-1.0, 1.0);
                c.arousal = (c.arousal - offset * 0.5).clamp(0.0, 1.0);
                let mut t = *tgt;
                for ch in 0..16 {
                    t.values[ch] = (t.values[ch] + offset * 0.4).clamp(0.0, 1.0);
                }
                samples.push(SubjectSample {
                    subject_id: subj,
                    context: c.sanitized(),
                    target: t.clamped(),
                    phone: *phone,
                });
            }
        }

        let report = evaluate_face_instinct_vs_blend(&samples, 80);
        assert_eq!(report.subjects_evaluated, 4);
        assert!(report.instinct_mae.is_finite() && report.instinct_mae >= 0.0);
        assert!(report.blend_mae.is_finite() && report.blend_mae >= 0.0);
        assert!(report.instinct_rmse.is_finite() && report.instinct_rmse >= 0.0);
        assert!(report.blend_rmse.is_finite() && report.blend_rmse >= 0.0);
        assert!(
            report.instinct_pearson_r.is_finite()
                && (-1.0..=1.0).contains(&report.instinct_pearson_r)
        );
        assert!(
            report.blend_pearson_r.is_finite()
                && (-1.0..=1.0).contains(&report.blend_pearson_r)
        );
        assert!(
            report.bilabial_seal_rate.is_finite()
                && (0.0..=1.0).contains(&report.bilabial_seal_rate)
        );
    }

    #[test]
    fn non_finite_pcm_sanitization() {
        let mut ext = AudioProsodyExtractor::default();
        let bad_pcm = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            f32::NAN,
            f32::INFINITY,
        ];
        let mut padded = Vec::with_capacity(512);
        while padded.len() < 512 {
            padded.extend_from_slice(&bad_pcm);
        }
        padded.truncate(512);

        let frame = ext.process_frame(&padded);
        assert!(frame_all_finite(&frame));
        assert!(ext.last_pitch_hz().is_none_or(f32::is_finite));

        let mut driver = ProsodyFaceDriver::default();
        let out = driver.step_prosody(&frame, f32::NAN);
        assert!(all_finite(&out.muscles));
        assert!(out.head_nod_rad.is_finite());
        assert!(out.head_tilt_rad.is_finite());
        assert!(out.breath_phase.is_finite());
        assert!(out.lip_gap_estimate.is_finite());
    }

    #[test]
    fn contact_guard_preserves_internal_smoother_state() {
        let mut driver = ProsodyFaceDriver::default();
        let dt = 1.0 / 60.0;
        let vowel = ProsodyFrame {
            speaking: true,
            phone: Phone::A,
            rms_energy: 0.45,
            pitch_norm: 0.0,
            pitch_slope: 0.0,
            syllable_onset: 0.2,
            emphasis: 0.2,
            pause_sec: 0.0,
        };
        for _ in 0..15 {
            let _ = driver.step_prosody(&vowel, dt);
        }
        let jaw_before = driver.muscles.values[57];
        assert!(
            jaw_before > 0.15,
            "expected open jaw after vowel, got {jaw_before}"
        );

        let bilabial = ProsodyFrame { phone: Phone::M, ..vowel };
        let out_m = driver.step_prosody(&bilabial, dt);
        assert!(
            driver.muscles.values[57] > 0.10,
            "internal smoother jaw must not be hard-overwritten: {}",
            driver.muscles.values[57]
        );
        assert!(
            out_m.lip_gap_estimate <= 0.02,
            "emitted bilabial seal leaked: {}",
            out_m.lip_gap_estimate
        );
        assert!(all_finite(&out_m.muscles));

        let out_release = driver.step_prosody(&vowel, dt);
        assert!(
            driver.contact_guard_weight > 0.0 && driver.contact_guard_weight < 1.0,
            "expected smooth release decay weight, got {}",
            driver.contact_guard_weight
        );
        assert!(all_finite(&out_release.muscles));
    }

    #[test]
    fn long_utterance_past_60s_keeps_articulating() {
        let sounds = [
            Sound { phone: Phone::A, start: 0.0, end: 0.2 },
            Sound { phone: Phone::M, start: 65.0, end: 65.06 },
            Sound { phone: Phone::A, start: 65.06, end: 65.4 },
        ];
        let mut driver = ProsodyFaceDriver::default();
        let dt = 1.0 / 60.0;

        let out_stop = driver.step_timed_sounds(&sounds, 65.03, dt, None);
        assert!(all_finite(&out_stop.muscles));
        assert!(
            out_stop.lip_gap_estimate <= 0.02,
            "expected bilabial seal past 60s, got {}",
            out_stop.lip_gap_estimate
        );

        let pose_vowel = driver.sample_talk_pose(&sounds, 65.25);
        assert!(all_finite(&pose_vowel));
        assert!(
            pose_vowel.values.iter().any(|&v| v.abs() > 1e-3),
            "expected active coarticulated pose past 60s instead of neutral"
        );

        let pose_after = driver.sample_talk_pose(&sounds, 65.8);
        assert!(pose_after.values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn timed_sounds_layers_upper_face_prosody_helpers() {
        let sounds = [Sound { phone: Phone::A, start: 0.0, end: 0.5 }];
        let prosody = ProsodyFrame {
            speaking: true,
            phone: Phone::A,
            rms_energy: 0.5,
            pitch_norm: 0.9,
            pitch_slope: 0.4,
            syllable_onset: 0.9,
            emphasis: 0.85,
            pause_sec: 0.0,
        };
        let mut driver = ProsodyFaceDriver::default();
        let dt = 1.0 / 60.0;
        let mut out = driver.step_timed_sounds(&sounds, 0.05, dt, Some(&prosody));
        for step in 1..5 {
            out = driver.step_timed_sounds(&sounds, 0.05 + step as f32 * dt, dt, Some(&prosody));
        }
        assert!(all_finite(&out.muscles));
        assert!(
            out.muscles.values[8] > 0.05 && out.muscles.values[9] > 0.05,
            "expected eyelid/brow helper channels 8/9 active, got ({}, {})",
            out.muscles.values[8],
            out.muscles.values[9]
        );
        assert!(
            out.muscles.values[16] > 0.05 && out.muscles.values[17] > 0.05,
            "expected helper channels 16/17 active, got ({}, {})",
            out.muscles.values[16],
            out.muscles.values[17]
        );
        assert!((out.muscles.values[8] - out.muscles.values[9]).abs() > 1e-4);
        assert!((out.muscles.values[16] - out.muscles.values[17]).abs() > 1e-4);
    }
}
