// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Autonomic facial micro-life, and talking faces by way of [`crate::speech`].
//!
//! Operates directly on the frozen 65-channel [`FaceMuscleState`] layout
//! (`+X` = character left; bipolar channels `{52..=55, 59, 61, 63, 64}`).
//! Pure Rust with zero external crates, zero global mutable state, and strict
//! NaN/Inf sanitization on all inputs and outputs.

use std::f32::consts::{PI, TAU};

use crate::face_instinct::FaceMuscleState;
use crate::speech::{self, Talk};

/// Maximum number of concurrent transient micro-expression bursts tracked by [`FaceMicroLife`].
const MAX_ACTIVE_MICROS: usize = 8;

/// Minimum and maximum stochastic blink intervals in seconds.
const BLINK_INTERVAL_MIN_S: f32 = 2.5;
const BLINK_INTERVAL_MAX_S: f32 = 5.5;

/// Minimum and maximum blink lid-closure durations in seconds.
const BLINK_DURATION_MIN_S: f32 = 0.14;
const BLINK_DURATION_MAX_S: f32 = 0.22;

/// Gaze jump magnitude that triggers a coupled blink reflex.
const SACCADE_BLINK_THRESHOLD: f32 = 0.35;

/// Transient asymmetric facial micro-expression categories (`150–350 ms` bursts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MicroExpressionKind {
    FlashSmile,
    FlashFrown,
    FlashSurprise,
    FlashDisgust,
    FlashContempt,
    BrowPunctuation,
}

#[derive(Clone, Copy, Debug)]
struct ActiveMicro {
    kind: MicroExpressionKind,
    intensity: f32,
    elapsed_s: f32,
    duration_s: f32,
    left_dominant: bool,
    asymmetry: f32,
}

#[derive(Clone, Copy, Debug)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        // Ensure non-zero state via a fixed odd constant.
        let s = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed ^ 0xD1B5_4A32_D192_ED03
        };
        Self(if s == 0 { 1 } else { s })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_unit() * (hi - lo)
    }
}

#[inline]
fn clean_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

/// Deterministic autonomic facial life layer (seeded xorshift RNG, zero global state).
///
/// Synthesizes:
/// - Natural stochastic blinking (`2.5–5.5 s` interval, `140–220 ms` bell-shaped closure,
///   plus reflex blinks coupled to large gaze saccades).
/// - Eyelid-follows-gaze coupling (`look_up > 0` lifts `levator_palpebrae`, `look_up < 0`
///   drapes `blink` lids gently).
/// - Subtle saccadic eye darts (micro-fixations biased by target gaze).
/// - Breathing nostril flare and jaw relax pulse synced to `breath_phase`.
/// - Transient asymmetric micro-expression bursts (`150–350 ms`).
#[derive(Clone, Debug)]
pub struct FaceMicroLife {
    rng: XorShift64,
    blink_cooldown_s: f32,
    blink_elapsed_s: f32,
    blink_duration_s: f32,
    blinking: bool,
    double_blink_pending: bool,
    fatigue: f32,
    last_gaze: [f32; 2],
    has_gaze: bool,
    saccade_cooldown_s: f32,
    saccade_target: [f32; 2],
    saccade_current: [f32; 2],
    micros: Vec<ActiveMicro>,
}

impl Default for FaceMicroLife {
    fn default() -> Self {
        Self::new(0xF4CE_11FE_2026_0001)
    }
}

impl FaceMicroLife {
    /// Creates a new deterministic autonomic facial life controller seeded with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let blink_cooldown_s = rng.range(BLINK_INTERVAL_MIN_S, BLINK_INTERVAL_MAX_S);
        let saccade_cooldown_s = rng.range(0.35, 1.25);
        Self {
            rng,
            blink_cooldown_s,
            blink_elapsed_s: 0.0,
            blink_duration_s: BLINK_DURATION_MIN_S,
            blinking: false,
            double_blink_pending: false,
            fatigue: 0.0,
            last_gaze: [0.0, 0.0],
            has_gaze: false,
            saccade_cooldown_s,
            saccade_target: [0.0, 0.0],
            saccade_current: [0.0, 0.0],
            micros: Vec::with_capacity(MAX_ACTIVE_MICROS),
        }
    }

    /// Returns `true` if a blink closure is currently active.
    #[must_use]
    pub fn is_blinking(&self) -> bool {
        self.blinking
    }

    /// Triggers a transient asymmetric micro-expression burst (`150–350 ms`).
    ///
    /// Non-finite or out-of-range inputs are sanitized safely.
    pub fn trigger_micro(&mut self, kind: MicroExpressionKind, intensity: f32, duration_s: f32) {
        let intensity = clean_unit(intensity);
        if intensity <= 1e-4 {
            return;
        }
        let duration_s = clean_finite(duration_s, 0.22).clamp(0.15, 0.35);
        let left_dominant = (self.rng.next_u64() & 1) == 0;
        let asymmetry = self.rng.range(0.55, 0.85);

        if self.micros.len() >= MAX_ACTIVE_MICROS {
            // Evict the oldest active burst to stay strictly bounded.
            self.micros.remove(0);
        }
        self.micros.push(ActiveMicro {
            kind,
            intensity,
            elapsed_s: 0.0,
            duration_s,
            left_dominant,
            asymmetry,
        });
    }

    /// Sets autonomic fatigue level (`0..=1`), lengthening blink closure and
    /// modestly increasing blink rate and double-blink probability.
    pub fn set_fatigue(&mut self, fatigue: f32) {
        self.fatigue = clean_unit(fatigue);
    }

    fn start_blink(&mut self, arousal: f32, fatigue: f32) {
        self.blinking = true;
        self.blink_elapsed_s = 0.0;
        let dur_scale = (1.0 - 0.22 * arousal + 0.55 * fatigue).clamp(0.72, 1.65);
        let interval_scale = (1.0 - 0.35 * arousal - 0.28 * fatigue).clamp(0.45, 1.15);
        self.blink_duration_s =
            self.rng.range(BLINK_DURATION_MIN_S, BLINK_DURATION_MAX_S) * dur_scale;
        if self.double_blink_pending {
            self.double_blink_pending = false;
            self.blink_cooldown_s =
                self.rng.range(BLINK_INTERVAL_MIN_S, BLINK_INTERVAL_MAX_S) * interval_scale;
        } else {
            let dbl_prob = (0.08 + 0.14 * arousal + 0.10 * fatigue).min(0.35);
            if self.rng.next_unit() < dbl_prob {
                self.double_blink_pending = true;
                self.blink_cooldown_s = self.rng.range(0.10, 0.22);
            } else {
                self.blink_cooldown_s =
                    self.rng.range(BLINK_INTERVAL_MIN_S, BLINK_INTERVAL_MAX_S) * interval_scale;
            }
        }
    }

    /// Advances autonomic life with explicit fatigue (`0..=1`) and overlays blinks,
    /// Bell's phenomenon, orbicularis follow-through, gaze-lid coupling, vergence,
    /// saccades, breathing motion, and active micro-expressions onto `state`.
    pub fn apply_with_fatigue(
        &mut self,
        dt: f32,
        breath_phase: f32,
        arousal: f32,
        fatigue: f32,
        gaze: [f32; 2],
        state: &mut FaceMuscleState,
    ) {
        self.fatigue = clean_unit(fatigue);
        self.apply(dt, breath_phase, arousal, gaze, state);
    }

    /// Advances autonomic life timers by `dt` seconds and overlays blinks, gaze-lid
    /// coupling, saccades, breathing motion, and active micro-expressions onto `state`.
    pub fn apply(
        &mut self,
        dt: f32,
        breath_phase: f32,
        arousal: f32,
        gaze: [f32; 2],
        state: &mut FaceMuscleState,
    ) {
        let dt_safe = if dt.is_finite() && dt > 0.0 {
            dt.min(10.0)
        } else {
            0.0
        };
        let arousal = clean_unit(arousal);
        let phase = if breath_phase.is_finite() {
            breath_phase.rem_euclid(1.0)
        } else {
            0.0
        };
        let gx = clean_bipolar(gaze[0]);
        let gy = clean_bipolar(gaze[1]);

        // Sanitize incoming state before overlaying autonomic layers.
        state.sanitized();

        // 1. Saccadic gaze jump detection -> reflex blink coupling.
        if self.has_gaze {
            let dx = gx - self.last_gaze[0];
            let dy = gy - self.last_gaze[1];
            let jump = (dx * dx + dy * dy).sqrt();
            if jump >= SACCADE_BLINK_THRESHOLD && !self.blinking {
                self.start_blink(arousal, self.fatigue);
            }
        }
        self.last_gaze = [gx, gy];
        self.has_gaze = true;

        // 2. Stochastic blink scheduler scaled by arousal and fatigue (+ double-blink burst).
        let blink_weight = if self.blinking {
            self.blink_elapsed_s += dt_safe;
            let p = (self.blink_elapsed_s / self.blink_duration_s.max(1e-3)).clamp(0.0, 1.0);
            if p >= 1.0 {
                self.blinking = false;
                0.0
            } else {
                // Slightly asymmetric natural blink: fast close, softer reopen.
                (PI * p.powf(0.75)).sin().clamp(0.0, 1.0)
            }
        } else {
            self.blink_cooldown_s -= dt_safe;
            if self.blink_cooldown_s <= 0.0 {
                self.start_blink(arousal, self.fatigue);
                let p = (self.blink_elapsed_s / self.blink_duration_s.max(1e-3)).clamp(0.0, 1.0);
                (PI * p.powf(0.75)).sin().clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        if blink_weight > 0.0 {
            state.values[10] = state.values[10].max(blink_weight);
            state.values[11] = state.values[11].max(blink_weight);
            // Lower-lid orbicularis_oculi (8/9) squint follow-through at blink peak.
            let lid_follow = blink_weight * blink_weight * 0.28;
            state.values[8] = state.values[8].max(lid_follow);
            state.values[9] = state.values[9].max(lid_follow);
        }

        // 3. Subtle saccadic eye darts biased around target gaze.
        self.saccade_cooldown_s -= dt_safe;
        if self.saccade_cooldown_s <= 0.0 {
            let max_x = 0.06 + 0.03 * arousal;
            let max_y = 0.035 + 0.02 * arousal;
            let bias_x = gx * 0.025;
            let bias_y = gy * 0.015;
            self.saccade_target[0] = (self.rng.range(-max_x, max_x) + bias_x).clamp(-0.12, 0.12);
            self.saccade_target[1] = (self.rng.range(-max_y, max_y) + bias_y).clamp(-0.08, 0.08);
            let min_cd = 0.28 + (1.0 - arousal) * 0.20;
            let max_cd = 0.90 + (1.0 - arousal) * 0.70;
            self.saccade_cooldown_s = self.rng.range(min_cd, max_cd);
        }

        let saccade_alpha = if dt_safe > 0.0 {
            (1.0 - (-dt_safe / 0.025).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.saccade_current[0] += (self.saccade_target[0] - self.saccade_current[0]) * saccade_alpha;
        self.saccade_current[1] += (self.saccade_target[1] - self.saccade_current[1]) * saccade_alpha;

        // Subtle horizontal eye vergence (inward convergence for close focus / calm conversation).
        // +X is character left: left eye inward is negative (52), right eye inward is positive (53).
        let vergence = (0.015 + 0.030 * (1.0 - arousal)) * (1.0 - 0.5 * gx.abs()).max(0.2);
        state.values[52] += self.saccade_current[0] - vergence;
        state.values[53] += self.saccade_current[0] + vergence;
        // Bell's phenomenon: subtle upward eye roll during blink peak.
        let bells_up = blink_weight * blink_weight * 0.18;
        state.values[54] += self.saccade_current[1] + bells_up;
        state.values[55] += self.saccade_current[1] + bells_up;

        // 4. Eyelid-follows-gaze coupling using effective vertical gaze (blink-gated).
        let effective_look_up = clean_bipolar(gy + self.saccade_current[1]);
        if effective_look_up > 0.0 {
            let lift = effective_look_up * 0.45;
            state.values[6] = state.values[6].max(lift * (1.0 - state.values[10].clamp(0.0, 1.0))); // levator_palpebrae_l
            state.values[7] = state.values[7].max(lift * (1.0 - state.values[11].clamp(0.0, 1.0))); // levator_palpebrae_r
        } else if effective_look_up < 0.0 {
            let drape = (-effective_look_up) * 0.32;
            state.values[10] = state.values[10].max(drape); // blink_l
            state.values[11] = state.values[11].max(drape); // blink_r
        }

        // 5. Breathing nostril flare and subtle jaw relax pulse.
        // Sharp inhale across [0, 0.5) of breath phase, gentle exhale relaxation across [0.5, 1.0).
        let breath_inhale = (phase * TAU).sin().max(0.0);
        let nostril_pulse = (0.04 + 0.14 * arousal) * breath_inhale;
        let jaw_pulse = (0.015 + 0.045 * arousal) * breath_inhale;
        state.values[48] += nostril_pulse;
        state.values[49] += nostril_pulse;
        state.values[57] += jaw_pulse;

        // 6. Active transient asymmetric micro-expressions.
        let mut i = 0;
        while i < self.micros.len() {
            let m = &mut self.micros[i];
            m.elapsed_s += dt_safe;
            let t = m.elapsed_s / m.duration_s.max(1e-3);
            if t >= 1.0 {
                self.micros.remove(i);
                continue;
            }
            let env = if t < 0.20 {
                // Fast organic onset.
                (t / 0.20 * PI * 0.5).sin()
            } else if t < 0.45 {
                1.0
            } else {
                // Smooth cosine release.
                let r = ((t - 0.45) / 0.55).clamp(0.0, 1.0);
                0.5 * (1.0 + (r * PI).cos())
            };
            let w = m.intensity * env;
            let (wl, wr) = if m.left_dominant {
                (w, w * m.asymmetry)
            } else {
                (w * m.asymmetry, w)
            };
            overlay_micro(m.kind, w, wl, wr, m.left_dominant, state);
            i += 1;
        }

        state.sanitized();
    }
}

#[inline]
fn overlay_micro(
    kind: MicroExpressionKind,
    w: f32,
    wl: f32,
    wr: f32,
    left_dominant: bool,
    state: &mut FaceMuscleState,
) {
    match kind {
        MicroExpressionKind::FlashSmile => {
            state.values[16] += 0.65 * wl; // zygomaticus_major_l
            state.values[17] += 0.65 * wr; // zygomaticus_major_r
            state.values[28] += 0.30 * wl; // cheek_raiser_l
            state.values[29] += 0.30 * wr; // cheek_raiser_r
            state.values[8] += 0.16 * wl; // orbicularis_oculi_l
            state.values[9] += 0.16 * wr; // orbicularis_oculi_r
        }
        MicroExpressionKind::FlashFrown => {
            state.values[4] += 0.72 * wl; // corrugator_l
            state.values[5] += 0.72 * wr; // corrugator_r
            state.values[20] += 0.48 * wl; // depressor_anguli_oris_l
            state.values[21] += 0.48 * wr; // depressor_anguli_oris_r
            state.values[40] += 0.28 * wl; // lip_press_l
            state.values[41] += 0.28 * wr; // lip_press_r
        }
        MicroExpressionKind::FlashSurprise => {
            state.values[0] += 0.78 * wl; // frontalis_inner_l
            state.values[1] += 0.78 * wr; // frontalis_inner_r
            state.values[2] += 0.72 * wl; // frontalis_outer_l
            state.values[3] += 0.72 * wr; // frontalis_outer_r
            state.values[6] += 0.65 * wl; // levator_palpebrae_l
            state.values[7] += 0.65 * wr; // levator_palpebrae_r
            state.values[57] += 0.22 * w; // jaw_open
        }
        MicroExpressionKind::FlashDisgust => {
            state.values[12] += 0.75 * wl; // levator_labii_alaeque_nasi_l
            state.values[13] += 0.75 * wr; // levator_labii_alaeque_nasi_r
            state.values[14] += 0.55 * wl; // levator_labii_l
            state.values[15] += 0.55 * wr; // levator_labii_r
            state.values[50] += 0.42 * wl; // nostril_press_l
            state.values[51] += 0.42 * wr; // nostril_press_r
            state.values[58] += 0.45 * w; // upper_lip_shrug
        }
        MicroExpressionKind::FlashContempt => {
            // Classic unilateral lip-corner pull (+X = character left).
            if left_dominant {
                state.values[16] += 0.72 * w;
                state.values[18] += 0.48 * w;
                state.values[42] += 0.36 * w;
                state.values[61] += 0.28 * w;
            } else {
                state.values[17] += 0.72 * w;
                state.values[19] += 0.48 * w;
                state.values[43] += 0.36 * w;
                state.values[61] -= 0.28 * w;
            }
        }
        MicroExpressionKind::BrowPunctuation => {
            state.values[0] += 0.55 * wl; // frontalis_inner_l
            state.values[1] += 0.55 * wr; // frontalis_inner_r
            state.values[2] += 0.48 * wl; // frontalis_outer_l
            state.values[3] += 0.48 * wr; // frontalis_outer_r
            state.values[8] += 0.14 * wl; // orbicularis_oculi_l
            state.values[9] += 0.14 * wr; // orbicularis_oculi_r
        }
    }
}

/// Talking faces as [`FaceMuscleState`] timelines, from the learned
/// [`crate::speech`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeechVisemeDriver;

impl SpeechVisemeDriver {
    /// The face while `text` is said in `duration_s`: [`speech::spell`], then
    /// [`Talk::say`].
    #[must_use]
    pub fn from_text(text: &str, duration_s: f32, fps: f32) -> Vec<FaceMuscleState> {
        Talk::builtin().say(&speech::spell(text, duration_s), duration_s, fps)
    }

    /// The face of the voice in `samples` (mono PCM): [`Talk::hear`].
    #[must_use]
    pub fn from_pcm_frames(samples: &[f32], sample_rate: u32, fps: f32) -> Vec<FaceMuscleState> {
        Talk::builtin().hear(samples, sample_rate, fps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn micro_life_blinks_gaze_lid_coupling_and_nan_dt() {
        let mut life = FaceMicroLife::new(42);
        let mut saw_blink = false;
        let mut max_blink = 0.0f32;
        let mut max_nostril = 0.0f32;

        // Run 6.5 s at 60 Hz: stochastic blink (2.5–5.5 s interval) must occur.
        for i in 0..390 {
            let phase = (i as f32 / 180.0) % 1.0;
            let mut st = FaceMuscleState::neutral();
            life.apply(1.0 / 60.0, phase, 0.5, [0.0, 0.0], &mut st);
            assert!(st.values.iter().all(|v| v.is_finite()));
            if st.values[10] > 0.5 && st.values[11] > 0.5 {
                saw_blink = true;
            }
            max_blink = max_blink.max(st.values[10]);
            max_nostril = max_nostril.max(st.values[48]);
        }
        assert!(saw_blink, "expected at least one stochastic blink in 6.5 s");
        assert!(max_blink > 0.8);
        assert!(max_nostril > 0.05, "expected breathing nostril flare pulse");

        // Large gaze jump couples with a reflex blink.
        let mut saccade_life = FaceMicroLife::new(99);
        let mut st0 = FaceMuscleState::neutral();
        saccade_life.apply(1.0 / 60.0, 0.0, 0.2, [0.0, 0.0], &mut st0);
        let mut st1 = FaceMuscleState::neutral();
        saccade_life.apply(1.0 / 60.0, 0.0, 0.2, [0.8, 0.0], &mut st1);
        assert!(
            saccade_life.is_blinking(),
            "large gaze saccade should trigger coupled blink"
        );

        // Eyelid-follows-gaze coupling: up lifts levator, down drapes blink.
        let mut gaze_life = FaceMicroLife::new(7);
        let mut up_st = FaceMuscleState::neutral();
        gaze_life.apply(0.016, 0.0, 0.0, [0.0, 0.8], &mut up_st);
        let mut dn_st = FaceMuscleState::neutral();
        gaze_life.apply(0.016, 0.0, 0.0, [0.0, -0.8], &mut dn_st);
        assert!(up_st.values[6] > 0.25 && up_st.values[7] > 0.25);
        assert!(dn_st.values[10] > 0.15 && dn_st.values[11] > 0.15);

        // Micro-expression burst rises then fully decays.
        let mut micro_life = FaceMicroLife::new(123);
        micro_life.trigger_micro(MicroExpressionKind::FlashContempt, 0.9, 0.20);
        let mut peak = 0.0f32;
        for _ in 0..8 {
            let mut st = FaceMuscleState::neutral();
            micro_life.apply(0.02, 0.0, 0.0, [0.0, 0.0], &mut st);
            peak = peak.max(st.values[16].max(st.values[17]));
        }
        assert!(peak > 0.4, "micro-expression burst should peak visibly: {peak}");
        let mut after = FaceMuscleState::neutral();
        micro_life.apply(0.5, 0.0, 0.0, [0.0, 0.0], &mut after);
        assert!(
            after.values[16] < 1e-4 && after.values[17] < 1e-4,
            "micro-expression should decay completely after duration"
        );

        // NaN / Inf / negative dt and inputs stay finite and panic-free.
        let mut wild = FaceMuscleState::neutral();
        wild.values[57] = f32::NAN;
        micro_life.trigger_micro(MicroExpressionKind::FlashSmile, f32::NAN, f32::INFINITY);
        micro_life.apply(f32::NAN, f32::INFINITY, -2.0, [f32::NAN, f32::NEG_INFINITY], &mut wild);
        micro_life.apply(-1.0, f32::NEG_INFINITY, f32::INFINITY, [5.0, -5.0], &mut wild);
        assert!(wild.values.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn micro_life_saccades_and_breathing_sync() {
        let mut life = FaceMicroLife::new(2026);
        let mut min_gx = 1.0f32;
        let mut max_gx = -1.0f32;
        for _ in 0..180 {
            let mut st = FaceMuscleState::neutral();
            life.apply(1.0 / 60.0, 0.0, 0.8, [0.1, 0.0], &mut st);
            min_gx = min_gx.min(st.values[52]);
            max_gx = max_gx.max(st.values[52]);
        }
        assert!(
            (max_gx - min_gx) > 0.01,
            "expected subtle saccadic eye darts around fixation: [{min_gx}, {max_gx}]"
        );

        let mut breath_life = FaceMicroLife::new(55);
        let mut at_zero = FaceMuscleState::neutral();
        breath_life.apply(0.016, 0.0, 0.9, [0.0, 0.0], &mut at_zero);
        let mut at_inhale_peak = FaceMuscleState::neutral();
        breath_life.apply(0.016, 0.25, 0.9, [0.0, 0.0], &mut at_inhale_peak);
        let mut at_exhale = FaceMuscleState::neutral();
        breath_life.apply(0.016, 0.75, 0.9, [0.0, 0.0], &mut at_exhale);
        assert!(at_inhale_peak.values[48] > at_zero.values[48] + 0.08);
        assert!(at_inhale_peak.values[57] > at_zero.values[57] + 0.02);
        assert!(
            at_exhale.values[48] < at_inhale_peak.values[48] * 0.25,
            "exhale should relax nostril flare: inhale={} exhale={}",
            at_inhale_peak.values[48],
            at_exhale.values[48]
        );
    }

    #[test]
    fn micro_life_bells_phenomenon_orbicularis_vergence_and_fatigue_blinks() {
        // Vergence converges eyes nasally (left < 0, right > 0) more strongly at low arousal.
        let mut calm_life = FaceMicroLife::new(11);
        let mut calm = FaceMuscleState::neutral();
        calm_life.apply(0.0, 0.0, 0.0, [0.0, 0.0], &mut calm);
        assert!(calm.values[52] < -0.02 && calm.values[53] > 0.02);

        let mut alert_life = FaceMicroLife::new(11);
        let mut alert = FaceMuscleState::neutral();
        alert_life.apply(0.0, 0.0, 1.0, [0.0, 0.0], &mut alert);
        assert!(
            calm.values[53] > alert.values[53],
            "calm conversation should converge more than high arousal: {} vs {}",
            calm.values[53],
            alert.values[53]
        );

        // Trigger blink via saccade jump and verify Bell's phenomenon + lower-lid orbicularis follow-through.
        let mut b = FaceMicroLife::new(22);
        let mut s0 = FaceMuscleState::neutral();
        b.apply(0.016, 0.0, 0.3, [0.0, 0.0], &mut s0);
        let mut peak_up = 0.0f32;
        let mut peak_oculi = 0.0f32;
        let mut peak_blink = 0.0f32;
        for _ in 0..20 {
            let mut s = FaceMuscleState::neutral();
            b.apply(0.016, 0.0, 0.3, [0.7, 0.0], &mut s);
            peak_blink = peak_blink.max(s.values[10]);
            peak_oculi = peak_oculi.max(s.values[8]);
            peak_up = peak_up.max(s.values[54]);
        }
        assert!(peak_blink > 0.8);
        assert!(peak_oculi > 0.18, "lower-lid orbicularis follow-through missing: {peak_oculi}");
        assert!(peak_up > 0.10, "Bell's phenomenon upward gaze roll missing: {peak_up}");

        // Fatigued blink duration is noticeably longer than alert blink duration.
        let mut tired_b = FaceMicroLife::new(77);
        tired_b.set_fatigue(1.0);
        let mut alert_b = FaceMicroLife::new(77);
        let mut st = FaceMuscleState::neutral();
        tired_b.apply(0.016, 0.0, 0.0, [0.0, 0.0], &mut st);
        alert_b.apply(0.016, 0.0, 1.0, [0.0, 0.0], &mut st);
        tired_b.start_blink(0.0, 1.0);
        alert_b.start_blink(1.0, 0.0);
        assert!(
            tired_b.blink_duration_s > alert_b.blink_duration_s * 1.4,
            "fatigued blink ({}) should last longer than alert blink ({})",
            tired_b.blink_duration_s,
            alert_b.blink_duration_s
        );
    }

    #[test]
    fn a_said_text_opens_shuts_and_flows() {
        let frames = SpeechVisemeDriver::from_text("mama papa", 1.2, 60.0);
        assert_eq!(frames.len(), 72);
        let most = |k: usize| frames.iter().map(|f| f.values[k]).fold(0.0f32, f32::max);
        assert!(most(44) > 0.9, "lips meet: {}", most(44));
        // People open far less in talk than in a yawn.
        assert!((0.12..0.4).contains(&most(57)), "jaw: {}", most(57));
        let step = frames.windows(2).map(|w| (w[1].values[57] - w[0].values[57]).abs()).fold(0.0f32, f32::max);
        assert!(step < 0.06, "jaw jumps by {step}");
        assert!(SpeechVisemeDriver::from_text("hi", 0.0, 60.0).is_empty());
        assert!(SpeechVisemeDriver::from_text("hi", 1.0, 0.0).is_empty());
        assert_eq!(SpeechVisemeDriver::from_text("   ", 0.5, 30.0).len(), 15);
    }

    #[test]
    fn silence_rests_the_mouth() {
        let silence = SpeechVisemeDriver::from_pcm_frames(&[0.0; 8_000], 16_000, 60.0);
        assert_eq!(silence.len(), 30);
        assert!(silence.iter().all(|f| *f == FaceMuscleState::neutral()));
        assert!(SpeechVisemeDriver::from_pcm_frames(&[], 16_000, 60.0).is_empty());
    }
}
