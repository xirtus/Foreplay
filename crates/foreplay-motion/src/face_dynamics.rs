// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Autonomic facial micro-life and co-articulated speech viseme drivers.
//!
//! Operates directly on the frozen 65-channel [`FaceMuscleState`] layout
//! (`+X` = character left; bipolar channels `{52..=55, 59, 61, 63, 64}`).
//! Pure Rust with zero external crates, zero global mutable state, and strict
//! NaN/Inf sanitization on all inputs and outputs.

use std::f32::consts::PI;

use crate::face_instinct::{FACE_MUSCLE_CHANNELS, FaceMuscleState};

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

/// Co-articulation raised-cosine half-window in seconds (`±145 ms` symmetric blend
/// for smooth C1 anticipation on vowels and open consonants without phase lag).
const COARTIC_HALF_SPAN_S: f32 = 0.145;

/// Minimum guaranteed articulatory hold durations for hard lip-contact phonemes.
const MIN_BILABIAL_HOLD_S: f32 = 0.065;
const MIN_LABIODENTAL_HOLD_S: f32 = 0.060;

/// Coarse articulatory viseme classes for timed speech schedules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhonemeClass {
    Silence,
    BilabialMBP,
    LabiodentalFV,
    OpenAh,
    RoundOo,
    WideEe,
    SibilantSZ,
    AlveolarTDNL,
    OtherConsonant,
}

/// A single phoneme interval `[start_s, end_s]` in seconds on a speech timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimedPhoneme {
    pub class: PhonemeClass,
    pub start_s: f32,
    pub end_s: f32,
}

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

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return 0.0;
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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

    fn start_blink(&mut self) {
        self.blinking = true;
        self.blink_elapsed_s = 0.0;
        self.blink_duration_s = self.rng.range(BLINK_DURATION_MIN_S, BLINK_DURATION_MAX_S);
        self.blink_cooldown_s = self.rng.range(BLINK_INTERVAL_MIN_S, BLINK_INTERVAL_MAX_S);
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
                self.start_blink();
            }
        }
        self.last_gaze = [gx, gy];
        self.has_gaze = true;

        // 2. Stochastic blink scheduler (2.5–5.5 s interval, 140–220 ms bell curve).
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
                self.start_blink();
                let p = (self.blink_elapsed_s / self.blink_duration_s.max(1e-3)).clamp(0.0, 1.0);
                (PI * p.powf(0.75)).sin().clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        if blink_weight > 0.0 {
            state.values[10] = state.values[10].max(blink_weight);
            state.values[11] = state.values[11].max(blink_weight);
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

        state.values[52] += self.saccade_current[0];
        state.values[53] += self.saccade_current[0];
        state.values[54] += self.saccade_current[1];
        state.values[55] += self.saccade_current[1];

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
        let breath_inhale = (phase * PI).sin().max(0.0);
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

fn viseme_bilabial() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.0; // jaw_open (closed jaw -> LipSeal seals the vermilion seam at 0 mm)
    // Gentle AU24 bilabial contact: `lips_together` (`mouthClose`) closes over an open jaw,
    // so over a closed jaw (`jaw_open = 0`) keep it moderate (~0.24) paired with soft `lip_press`
    // (~0.45) to seal cleanly without over-crushing or rolling the vermilion inward.
    s.values[40] = 0.45; // lip_press_l
    s.values[41] = 0.45; // lip_press_r
    s.values[44] = 0.24; // lips_together_l
    s.values[45] = 0.24; // lips_together_r
    s.values[26] = 0.14; // orbicularis_oris_l
    s.values[27] = 0.14; // orbicularis_oris_r
    s
}

fn viseme_labiodental() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.06; // jaw_open
    s.values[38] = 0.78; // roll_lower_lip_l
    s.values[39] = 0.78; // roll_lower_lip_r
    s.values[14] = 0.34; // levator_labii_l
    s.values[15] = 0.34; // levator_labii_r
    s.values[42] = 0.35; // lip_tighten_l
    s.values[43] = 0.35; // lip_tighten_r
    s.values[44] = 0.0; // lips_together_l
    s.values[45] = 0.0; // lips_together_r
    s
}

fn viseme_open_ah() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.76; // jaw_open
    s.values[22] = 0.38; // depressor_labii_l
    s.values[23] = 0.38; // depressor_labii_r
    s.values[14] = 0.24; // levator_labii_l
    s.values[15] = 0.24; // levator_labii_r
    s.values[24] = 0.20; // risorius_l
    s.values[25] = 0.20; // risorius_r
    s
}

fn viseme_spread_ee() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[24] = 0.58; // risorius_l
    s.values[25] = 0.58; // risorius_r
    s.values[16] = 0.26; // zygomaticus_major_l
    s.values[17] = 0.26; // zygomaticus_major_r
    s.values[22] = 0.22; // depressor_labii_l
    s.values[23] = 0.22; // depressor_labii_r
    s.values[57] = 0.24; // jaw_open
    s
}

fn viseme_rounded_oo() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[26] = 0.58; // orbicularis_oris_l
    s.values[27] = 0.58; // orbicularis_oris_r
    s.values[34] = 0.72; // funnel_l
    s.values[35] = 0.72; // funnel_r
    s.values[57] = 0.16; // jaw_open
    s.values[60] = 0.08; // jaw_forward
    s
}

fn viseme_sibilant() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[42] = 0.48; // lip_tighten_l
    s.values[43] = 0.48; // lip_tighten_r
    s.values[24] = 0.34; // risorius_l
    s.values[25] = 0.34; // risorius_r
    s.values[22] = 0.16; // depressor_labii_l
    s.values[23] = 0.16; // depressor_labii_r
    s.values[57] = 0.09; // jaw_open
    s
}

fn viseme_alveolar() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.22; // jaw_open
    s.values[64] = 0.35; // tongue_up
    s.values[42] = 0.14; // lip_tighten_l
    s.values[43] = 0.14; // lip_tighten_r
    s
}

fn viseme_other_consonant() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.30; // jaw_open
    s.values[22] = 0.16; // depressor_labii_l
    s.values[23] = 0.16; // depressor_labii_r
    s
}

fn phoneme_pose(class: PhonemeClass) -> FaceMuscleState {
    match class {
        PhonemeClass::Silence => FaceMuscleState::neutral(),
        PhonemeClass::BilabialMBP => viseme_bilabial(),
        PhonemeClass::LabiodentalFV => viseme_labiodental(),
        PhonemeClass::OpenAh => viseme_open_ah(),
        PhonemeClass::RoundOo => viseme_rounded_oo(),
        PhonemeClass::WideEe => viseme_spread_ee(),
        PhonemeClass::SibilantSZ => viseme_sibilant(),
        PhonemeClass::AlveolarTDNL => viseme_alveolar(),
        PhonemeClass::OtherConsonant => viseme_other_consonant(),
    }
}

#[inline]
fn is_contact_phoneme(class: PhonemeClass) -> bool {
    matches!(class, PhonemeClass::BilabialMBP | PhonemeClass::LabiodentalFV)
}

#[derive(Clone, Copy, Debug)]
struct RawPhonemeToken {
    class: PhonemeClass,
    nominal_s: f32,
    min_hold_s: f32,
}

fn parse_text_tokens(text: &str) -> Vec<RawPhonemeToken> {
    let chars: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();

        if let Some(n) = next {
            let digraph = match (c, n) {
                ('p', 'h') => Some(RawPhonemeToken {
                    class: PhonemeClass::LabiodentalFV,
                    nominal_s: 0.072,
                    min_hold_s: MIN_LABIODENTAL_HOLD_S,
                }),
                ('o', 'o') | ('o', 'u') | ('o', 'w') => Some(RawPhonemeToken {
                    class: PhonemeClass::RoundOo,
                    nominal_s: 0.115,
                    min_hold_s: 0.0,
                }),
                ('e', 'e') | ('e', 'a') | ('i', 'y') => Some(RawPhonemeToken {
                    class: PhonemeClass::WideEe,
                    nominal_s: 0.110,
                    min_hold_s: 0.0,
                }),
                ('s', 'h') | ('c', 'h') | ('t', 'h') => Some(RawPhonemeToken {
                    class: PhonemeClass::SibilantSZ,
                    nominal_s: 0.090,
                    min_hold_s: 0.0,
                }),
                ('n', 'g') => Some(RawPhonemeToken {
                    class: PhonemeClass::OtherConsonant,
                    nominal_s: 0.070,
                    min_hold_s: 0.0,
                }),
                _ => None,
            };
            if let Some(tok) = digraph {
                tokens.push(tok);
                i += 2;
                continue;
            }
        }

        let single = match c {
            'm' | 'b' | 'p' => Some(RawPhonemeToken {
                class: PhonemeClass::BilabialMBP,
                nominal_s: 0.075,
                min_hold_s: MIN_BILABIAL_HOLD_S,
            }),
            'f' | 'v' => Some(RawPhonemeToken {
                class: PhonemeClass::LabiodentalFV,
                nominal_s: 0.070,
                min_hold_s: MIN_LABIODENTAL_HOLD_S,
            }),
            'w' => Some(RawPhonemeToken {
                class: PhonemeClass::RoundOo,
                nominal_s: 0.095,
                min_hold_s: 0.0,
            }),
            'a' | 'o' | 'u' => Some(RawPhonemeToken {
                class: PhonemeClass::OpenAh,
                nominal_s: 0.110,
                min_hold_s: 0.0,
            }),
            'e' | 'i' | 'y' => Some(RawPhonemeToken {
                class: PhonemeClass::WideEe,
                nominal_s: 0.100,
                min_hold_s: 0.0,
            }),
            's' | 'z' => Some(RawPhonemeToken {
                class: PhonemeClass::SibilantSZ,
                nominal_s: 0.085,
                min_hold_s: 0.0,
            }),
            't' | 'd' | 'n' | 'l' | 'r' => Some(RawPhonemeToken {
                class: PhonemeClass::AlveolarTDNL,
                nominal_s: 0.068,
                min_hold_s: 0.0,
            }),
            'c' | 'g' | 'h' | 'j' | 'k' | 'q' | 'x' => Some(RawPhonemeToken {
                class: PhonemeClass::OtherConsonant,
                nominal_s: 0.068,
                min_hold_s: 0.0,
            }),
            ' ' | '\t' | '\n' | '\r' => Some(RawPhonemeToken {
                class: PhonemeClass::Silence,
                nominal_s: 0.045,
                min_hold_s: 0.0,
            }),
            ',' | ';' | ':' => Some(RawPhonemeToken {
                class: PhonemeClass::Silence,
                nominal_s: 0.120,
                min_hold_s: 0.0,
            }),
            '.' | '!' | '?' => Some(RawPhonemeToken {
                class: PhonemeClass::Silence,
                nominal_s: 0.200,
                min_hold_s: 0.0,
            }),
            _ => None,
        };
        if let Some(tok) = single {
            tokens.push(tok);
        }
        i += 1;
    }

    tokens
}

/// Evaluates a C1-smooth contact plateau envelope in `0.0..=1.0`.
/// Squaring the raised-cosine shoulder keeps the override gentle while the co-articulated
/// vowel track is still wide open, then locks crisply onto the `1.0` contact plateau.
#[inline]
fn contact_envelope(t: f32, left_limit: f32, p_lo: f32, p_hi: f32, right_limit: f32) -> f32 {
    if t >= p_lo && t <= p_hi {
        1.0
    } else if t > left_limit && t < p_lo {
        let span = (p_lo - left_limit).max(1e-5);
        let u = ((t - left_limit) / span).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 - (PI * u).cos());
        c * c
    } else if t > p_hi && t < right_limit {
        let span = (right_limit - p_hi).max(1e-5);
        let u = ((right_limit - t) / span).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 - (PI * u).cos());
        c * c
    } else {
        0.0
    }
}

/// Co-articulated speech viseme engine producing smooth 65-channel [`FaceMuscleState`] timelines
/// with guaranteed full bilabial (`m/b/p`) closure plateaus and crisp labiodental (`f/v/ph`)
/// lower-lip-to-teeth contacts.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeechVisemeDriver;

impl SpeechVisemeDriver {
    /// Parses `text` into a normalized [`TimedPhoneme`] schedule spanning `[0.0, duration_s]`.
    ///
    /// Handles common English digraphs (`ph`, `oo`/`ou`/`ow`, `ee`/`ea`/`iy`, `sh`/`ch`/`th`,
    /// `ng`) and enforces physically realistic minimum holds (`>= 65 ms` for `BilabialMBP`
    /// and `>= 60 ms` for `LabiodentalFV` whenever `duration_s` accommodates them).
    #[must_use]
    pub fn text_to_phonemes(text: &str, duration_s: f32) -> Vec<TimedPhoneme> {
        if !duration_s.is_finite() || duration_s <= 0.0 {
            return Vec::new();
        }
        let tokens = parse_text_tokens(text);
        if tokens.is_empty() {
            return Vec::new();
        }

        let n = tokens.len();
        let mut durs = vec![0.0f32; n];
        let mut pinned = vec![false; n];
        let mut remaining_dur = duration_s;

        // Water-fill floor-preserving normalization so fast speech never starves
        // bilabial (`m/b/p`) or labiodental (`f/v/ph`) contact holds below their minimum.
        let total_min: f32 = tokens.iter().map(|t| t.min_hold_s).sum();
        let has_unconstrained = tokens.iter().any(|t| t.min_hold_s <= 0.0);
        let can_honor_mins = if has_unconstrained {
            total_min <= duration_s * 0.85
        } else {
            total_min <= duration_s
        };

        if can_honor_mins {
            for _ in 0..3 {
                let unpinned_nom: f32 = tokens
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !pinned[*idx])
                    .map(|(_, tok)| tok.nominal_s)
                    .sum();
                if unpinned_nom <= 1e-6 || remaining_dur <= 0.0 {
                    break;
                }
                let scale = remaining_dur / unpinned_nom;
                let mut newly_pinned = false;
                for idx in 0..n {
                    if pinned[idx] {
                        continue;
                    }
                    let proposed = tokens[idx].nominal_s * scale;
                    if tokens[idx].min_hold_s > 0.0 && proposed < tokens[idx].min_hold_s {
                        durs[idx] = tokens[idx].min_hold_s;
                        pinned[idx] = true;
                        remaining_dur = (remaining_dur - durs[idx]).max(0.0);
                        newly_pinned = true;
                    } else {
                        durs[idx] = proposed;
                    }
                }
                if !newly_pinned {
                    break;
                }
            }
        } else {
            let total_nom: f32 = tokens.iter().map(|t| t.nominal_s).sum();
            let inv = if total_nom > 1e-6 {
                duration_s / total_nom
            } else {
                duration_s / n as f32
            };
            for idx in 0..n {
                durs[idx] = tokens[idx].nominal_s * inv;
            }
        }

        let mut schedule = Vec::with_capacity(n);
        let mut cursor = 0.0f32;
        for (idx, tok) in tokens.iter().enumerate() {
            let start_s = cursor;
            let end_s = if idx + 1 == n {
                duration_s
            } else {
                (cursor + durs[idx]).min(duration_s)
            };
            schedule.push(TimedPhoneme {
                class: tok.class,
                start_s,
                end_s,
            });
            cursor = end_s;
        }
        schedule
    }

    /// Synthesizes a 65-channel [`FaceMuscleState`] timeline from a timed phoneme schedule.
    ///
    /// Vowels and open consonants are co-articulated with a zero-phase raised-cosine
    /// blending window, while [`PhonemeClass::BilabialMBP`] and [`PhonemeClass::LabiodentalFV`]
    /// enforce hard articulatory contact plateaus that are never washed out by smoothing.
    #[must_use]
    pub fn from_timed_phonemes(
        phonemes: &[TimedPhoneme],
        duration_s: f32,
        fps: f32,
    ) -> Vec<FaceMuscleState> {
        if !duration_s.is_finite() || duration_s <= 0.0 || !fps.is_finite() || fps <= 0.0 {
            return Vec::new();
        }
        let fps = fps.clamp(1.0, 1000.0);
        let frame_count = (duration_s * fps).round().clamp(1.0, 100_000.0) as usize;

        // Sanitize incoming intervals safely.
        let mut clean: Vec<TimedPhoneme> = Vec::with_capacity(phonemes.len());
        for &p in phonemes {
            if !p.start_s.is_finite() || !p.end_s.is_finite() {
                continue;
            }
            let s = p.start_s.clamp(0.0, duration_s);
            let e = p.end_s.clamp(0.0, duration_s);
            if e > s + 1e-6 {
                clean.push(TimedPhoneme {
                    class: p.class,
                    start_s: s,
                    end_s: e,
                });
            }
        }
        if clean.is_empty() {
            return vec![FaceMuscleState::neutral(); frame_count];
        }
        clean.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));

        // Stage 1: sample raw phoneme targets per frame and apply zero-phase raised-cosine
        // co-articulation so vowels and open consonants blend smoothly without phase lag.
        let mut raw = Vec::with_capacity(frame_count);
        let mut p_idx = 0usize;
        for f in 0..frame_count {
            let t = (f as f32 + 0.5) / fps;
            while p_idx + 1 < clean.len() && t > clean[p_idx].end_s {
                p_idx += 1;
            }
            let active = &clean[p_idx];
            if t >= active.start_s && t <= active.end_s {
                raw.push(phoneme_pose(active.class));
            } else {
                raw.push(FaceMuscleState::neutral());
            }
        }

        let span_frames = (COARTIC_HALF_SPAN_S * fps).ceil().clamp(0.0, 100_000.0) as isize;
        let mut base = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let mut sum = [0.0f32; FACE_MUSCLE_CHANNELS];
            let mut wsum = 0.0f32;
            let lo = (f as isize).saturating_sub(span_frames).max(0) as usize;
            let hi = (f as isize)
                .saturating_add(span_frames)
                .min(frame_count as isize - 1) as usize;
            for k in lo..=hi {
                let dt = (k as f32 - f as f32) / fps;
                let u = dt / COARTIC_HALF_SPAN_S;
                if u.abs() >= 1.0 {
                    continue;
                }
                let w = 0.5 * (1.0 + (PI * u).cos());
                wsum += w;
                let src = &raw[k].values;
                for c in 0..FACE_MUSCLE_CHANNELS {
                    sum[c] += src[c] * w;
                }
            }
            let inv_w = if wsum > 1e-6 { 1.0 / wsum } else { 0.0 };
            let mut st = FaceMuscleState::neutral();
            for c in 0..FACE_MUSCLE_CHANNELS {
                st.values[c] = sum[c] * inv_w;
            }
            st.sanitized();
            base.push(st);
        }

        // Precompute hard-contact plateau spans for bilabials and labiodentals.
        struct ContactSpan {
            class: PhonemeClass,
            left_limit: f32,
            p_lo: f32,
            p_hi: f32,
            right_limit: f32,
        }
        let mut contacts = Vec::new();
        let min_frame_plateau = 1.05 / fps;
        for (idx, p) in clean.iter().enumerate() {
            if !is_contact_phoneme(p.class) {
                continue;
            }
            let d = p.end_s - p.start_s;
            let center = 0.5 * (p.start_s + p.end_s);
            let target_plateau = (d * 0.28).min(0.036);
            let plateau_w = target_plateau.max(min_frame_plateau.min(d * 0.85)).min(d);
            let half_p = 0.5 * plateau_w;
            let p_lo = (center - half_p).max(p.start_s);
            let p_hi = (center + half_p).min(p.end_s);

            let left_limit = if idx == 0 {
                0.0
            } else if is_contact_phoneme(clean[idx - 1].class) {
                p.start_s
            } else {
                let prev_mid = 0.5 * (clean[idx - 1].start_s + clean[idx - 1].end_s);
                prev_mid.max(p.start_s - 0.150).min(p.start_s)
            };
            let right_limit = if idx + 1 == clean.len() {
                duration_s
            } else if is_contact_phoneme(clean[idx + 1].class) {
                p.end_s
            } else {
                let next_mid = 0.5 * (clean[idx + 1].start_s + clean[idx + 1].end_s);
                next_mid.min(p.end_s + 0.150).max(p.end_s)
            };
            contacts.push(ContactSpan {
                class: p.class,
                left_limit,
                p_lo,
                p_hi,
                right_limit,
            });
        }

        if contacts.is_empty() {
            return base;
        }

        // Stage 2: enforce hard bilabial closure and crisp labiodental contact plateaus
        // directly over the co-articulated vowel track so closures are never washed out.
        let pose_bilab = viseme_bilabial();
        let pose_labio = viseme_labiodental();
        for (f, st) in base.iter_mut().enumerate() {
            let t = (f as f32 + 0.5) / fps;
            let mut w_bilab = 0.0f32;
            let mut w_labio = 0.0f32;
            for span in &contacts {
                if t <= span.left_limit || t >= span.right_limit {
                    continue;
                }
                let env = contact_envelope(t, span.left_limit, span.p_lo, span.p_hi, span.right_limit);
                match span.class {
                    PhonemeClass::BilabialMBP => w_bilab = w_bilab.max(env),
                    PhonemeClass::LabiodentalFV => w_labio = w_labio.max(env),
                    _ => {}
                }
            }
            let w_sum = w_bilab + w_labio;
            if w_sum > 1e-5 {
                let blend = w_sum.min(1.0);
                let rb = w_bilab / w_sum;
                let rl = w_labio / w_sum;
                for c in 0..FACE_MUSCLE_CHANNELS {
                    let target_c = rb * pose_bilab.values[c] + rl * pose_labio.values[c];
                    st.values[c] += (target_c - st.values[c]) * blend;
                }
                st.sanitized();
            }
        }

        base
    }

    /// Generates a co-articulated speech viseme timeline from `text`.
    ///
    /// Delegates through [`Self::text_to_phonemes`] and [`Self::from_timed_phonemes`]
    /// so vowels anticipate smoothly while bilabial (`m/b/p`) and labiodental (`f/v/ph`)
    /// articulations reach full contact even in rapid speech.
    #[must_use]
    pub fn from_text(text: &str, duration_s: f32, fps: f32) -> Vec<FaceMuscleState> {
        if !duration_s.is_finite() || duration_s <= 0.0 || !fps.is_finite() || fps <= 0.0 {
            return Vec::new();
        }
        let phonemes = Self::text_to_phonemes(text, duration_s);
        Self::from_timed_phonemes(&phonemes, duration_s, fps)
    }

    /// Generates a smooth 65-channel viseme timeline directly from mono PCM samples.
    ///
    /// Uses per-frame RMS energy, zero-crossing rate, and three-band spectral energy ratios
    /// to separate rounded `oo`, open `ah`, spread `ee`, unvoiced sibilants (`s`/`sh`),
    /// lower-energy mid-high labiodental fricatives (`f`/`v`), and plosive/nasal silence
    /// dips preceded/followed by low-frequency voiced energy as full `BilabialMBP` closures.
    /// Strictly NaN-safe with zero panics on empty/short slices or `sample_rate == 0`.
    #[must_use]
    pub fn from_pcm_frames(samples: &[f32], sample_rate: u32, fps: f32) -> Vec<FaceMuscleState> {
        if samples.is_empty() || sample_rate == 0 || !fps.is_finite() || fps <= 0.0 {
            return Vec::new();
        }
        let sr = sample_rate as f32;
        let hop = (sr / fps).max(1.0);
        let frame_count = ((samples.len() as f32 / hop).ceil() as usize).clamp(1, 200_000);
        let win = ((sr * 0.040).max(hop) as usize)
            .clamp(1, samples.len())
            .min(sample_rate as usize);

        let alpha_low = (2.0 * PI * 500.0 / sr).clamp(0.005, 0.99);
        let alpha_mid = (2.0 * PI * 1500.0 / sr).clamp(0.01, 0.995);

        let pose_ah = viseme_open_ah();
        let pose_oo = viseme_rounded_oo();
        let pose_ee = viseme_spread_ee();
        let pose_sib = viseme_sibilant();
        let pose_labio = viseme_labiodental();
        let pose_bilab = viseme_bilabial();

        #[derive(Clone, Copy)]
        struct PcmStats {
            rms: f32,
            f_low: f32,
            f_mid: f32,
        }

        let mut stats = Vec::with_capacity(frame_count);
        let mut raw = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let start = ((f as f32 * hop).round() as usize).min(samples.len() - 1);
            let end = start.saturating_add(win).min(samples.len());
            let slice = &samples[start..end];
            if slice.is_empty() {
                stats.push(PcmStats {
                    rms: 0.0,
                    f_low: 0.0,
                    f_mid: 0.0,
                });
                raw.push(FaceMuscleState::neutral());
                continue;
            }

            let mut sum_sq = 0.0f32;
            let mut crossings = 0usize;
            let mut prev = clean_bipolar(slice[0]);
            let mut lp_low = 0.0f32;
            let mut lp_mid = 0.0f32;
            let mut e_low = 0.0f32;
            let mut e_mid = 0.0f32;
            let mut e_high = 0.0f32;

            for &raw_s in slice {
                let x = clean_bipolar(raw_s);
                sum_sq += x * x;
                if (x >= 0.0 && prev < 0.0) || (x < 0.0 && prev >= 0.0) {
                    crossings += 1;
                }
                prev = x;

                lp_low += alpha_low * (x - lp_low);
                lp_mid += alpha_mid * (x - lp_mid);
                let mid = lp_mid - lp_low;
                let high = x - lp_mid;

                e_low += lp_low * lp_low;
                e_mid += mid * mid;
                e_high += high * high;
            }

            let n = slice.len() as f32;
            let rms = (sum_sq / n).sqrt();
            let e_total = e_low + e_mid + e_high + 1e-12;
            let f_low = e_low / e_total;
            let f_mid = e_mid / e_total;
            let f_high = e_high / e_total;
            stats.push(PcmStats { rms, f_low, f_mid });

            let energy = ((rms - 0.015) / 0.25).clamp(0.0, 1.0);
            if energy <= 1e-4 {
                raw.push(FaceMuscleState::neutral());
                continue;
            }

            let zcr = if slice.len() > 1 {
                crossings as f32 / (slice.len() - 1) as f32
            } else {
                0.0
            };
            let zcr_hz = zcr * sr * 0.5;

            // Moderate mid-high fricative band with lower energy than strong sibilants -> `f`/`v`.
            let labio_zcr = smoothstep(1250.0, 1850.0, zcr_hz)
                * (1.0 - smoothstep(2850.0, 3550.0, zcr_hz));
            let labio_spec = smoothstep(0.35, 0.72, f_mid + f_high);
            let labio_energy_gate = 1.0 - smoothstep(0.55, 0.85, energy);
            let labio_w = (labio_zcr * labio_spec * labio_energy_gate).clamp(0.0, 1.0);

            // High ZCR + high-band dominance indicates unvoiced sibilant (`s`/`sh`).
            let sib_from_zcr = smoothstep(1800.0, 3400.0, zcr_hz);
            let sib_from_spec = smoothstep(0.35, 0.70, f_high);
            let sib_w = ((0.65 * sib_from_zcr + 0.35 * sib_from_spec) * (1.0 - labio_w))
                .clamp(0.0, 1.0);
            let voiced_w = (1.0 - sib_w - labio_w).max(0.0);

            // Voiced vowel balance: low band -> rounded `oo`, mid band -> open `ah`, upper -> spread `ee`.
            let oo_raw = smoothstep(0.45, 0.85, f_low);
            let ah_raw =
                smoothstep(0.22, 0.62, f_mid) + (1.0 - oo_raw) * (1.0 - sib_from_spec) * 0.35;
            let ee_raw = smoothstep(0.20, 0.55, f_high) * (1.0 - sib_from_zcr);
            let vowel_sum = (oo_raw + ah_raw + ee_raw).max(1e-4);

            let oo_w = voiced_w * (oo_raw / vowel_sum);
            let ah_w = voiced_w * (ah_raw / vowel_sum);
            let ee_w = voiced_w * (ee_raw / vowel_sum);

            // Soft labiodental fricatives have lower acoustic RMS than vowels; boost articulation gain
            // gently so the lower lip still makes clean contact with the upper teeth.
            let labio_gain = energy.sqrt().clamp(0.0, 1.0);

            let mut st = FaceMuscleState::neutral();
            for c in 0..FACE_MUSCLE_CHANNELS {
                st.values[c] = energy
                    * (ah_w * pose_ah.values[c]
                        + oo_w * pose_oo.values[c]
                        + ee_w * pose_ee.values[c]
                        + sib_w * pose_sib.values[c])
                    + labio_gain * labio_w * pose_labio.values[c];
            }
            st.sanitized();
            raw.push(st);
        }

        // Light forward-biased temporal smoothing (~25 ms) on the vowel/fricative track.
        let alpha = (1.0 - (-1.0 / (fps * 0.025).max(1.0)).exp()).clamp(0.15, 1.0);
        let mut out = Vec::with_capacity(raw.len());
        let mut cur = FaceMuscleState::neutral();
        for target in raw {
            for c in 0..FACE_MUSCLE_CHANNELS {
                cur.values[c] += (target.values[c] - cur.values[c]) * alpha;
            }
            cur.sanitized();
            out.push(cur);
        }

        // Detect plosive/nasal closure dips preceded by voiced energy and followed by a
        // low/mid-frequency burst, then enforce full `BilabialMBP` closure post-smoothing.
        let look_before = ((0.16 * fps).ceil() as usize).max(2);
        let look_after = ((0.14 * fps).ceil() as usize).max(2);
        let max_dip_frames = ((0.24 * fps).ceil() as usize).max(2);

        let mut closure_env = vec![0.0f32; frame_count];
        let mut idx = 0usize;
        while idx < frame_count {
            let is_low = stats[idx].rms < 0.055;
            if !is_low {
                idx += 1;
                continue;
            }
            let d_start = idx;
            while idx < frame_count && stats[idx].rms < 0.055 {
                idx += 1;
            }
            let d_end = idx - 1;
            let dip_len = d_end - d_start + 1;
            if dip_len > max_dip_frames {
                continue;
            }

            let pre_lo = d_start.saturating_sub(look_before);
            let pre_peak = stats[pre_lo..d_start]
                .iter()
                .map(|s| s.rms)
                .fold(0.0f32, f32::max);

            let post_hi = d_end
                .saturating_add(1)
                .saturating_add(look_after)
                .min(frame_count);
            let post_burst = stats[(d_end + 1)..post_hi]
                .iter()
                .filter(|s| (s.f_low + s.f_mid) >= 0.45)
                .map(|s| s.rms)
                .fold(0.0f32, f32::max);

            let dip_min = stats[d_start..=d_end]
                .iter()
                .map(|s| s.rms)
                .fold(f32::INFINITY, f32::min);

            let surrounded_by_speech = pre_peak >= 0.06 && post_burst >= 0.06;
            let deep_occlusion = dip_min <= 0.30 * pre_peak.min(post_burst);
            if surrounded_by_speech && deep_occlusion {
                for f in d_start..=d_end {
                    closure_env[f] = 1.0;
                }
                if d_start > 0 {
                    closure_env[d_start - 1] = closure_env[d_start - 1].max(0.45);
                }
                if d_end + 1 < frame_count {
                    closure_env[d_end + 1] = closure_env[d_end + 1].max(0.45);
                }
            }
        }

        for (f, &w) in closure_env.iter().enumerate() {
            if w > 1e-4 {
                for c in 0..FACE_MUSCLE_CHANNELS {
                    out[f].values[c] += (pose_bilab.values[c] - out[f].values[c]) * w;
                }
                out[f].sanitized();
            }
        }

        out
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
        let mut at_peak = FaceMuscleState::neutral();
        breath_life.apply(0.016, 0.5, 0.9, [0.0, 0.0], &mut at_peak);
        assert!(at_peak.values[48] > at_zero.values[48] + 0.08);
        assert!(at_peak.values[57] > at_zero.values[57] + 0.02);
    }

    #[test]
    fn speech_viseme_from_text_contrast_and_smoothness() {
        let frames = SpeechVisemeDriver::from_text("mama papa", 1.8, 60.0);
        assert_eq!(frames.len(), 108);
        assert!(frames.iter().all(|f| f.values.iter().all(|v| v.is_finite())));

        let max_lip_press = frames.iter().map(|f| f.values[40]).fold(0.0f32, f32::max);
        let max_lips_together = frames.iter().map(|f| f.values[44]).fold(0.0f32, f32::max);
        let max_jaw_open = frames.iter().map(|f| f.values[57]).fold(0.0f32, f32::max);
        assert!(
            max_lip_press > 0.35 && max_lips_together > 0.18,
            "bilabials should close lips cleanly: lip_press={max_lip_press}, lips_together={max_lips_together}"
        );
        assert!(
            max_jaw_open > 0.35,
            "open vowels should open jaw: {max_jaw_open}"
        );

        // Co-articulation guarantees pop-free inter-frame steps while still allowing
        // crisp ~40-60 ms bilabial stop closures (`m`/`b`/`p`) at 60 fps.
        let max_step = frames
            .windows(2)
            .map(|w| (w[1].values[57] - w[0].values[57]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.18, "expected smooth co-articulated jaw step: {max_step}");

        // Edge cases.
        assert!(SpeechVisemeDriver::from_text("hi", 0.0, 60.0).is_empty());
        assert!(SpeechVisemeDriver::from_text("hi", f32::NAN, 60.0).is_empty());
        assert!(SpeechVisemeDriver::from_text("hi", 1.0, 0.0).is_empty());
        let empty_text = SpeechVisemeDriver::from_text("   ", 0.5, 30.0);
        assert_eq!(empty_text.len(), 15);
        assert_eq!(empty_text[0], FaceMuscleState::neutral());
    }

    #[test]
    fn speech_viseme_from_pcm_vowel_vs_sibilant_vs_silence() {
        let sr = 16_000u32;
        let fps = 60.0f32;
        let n = (sr as usize) / 2;

        // 1. Silence -> strictly neutral.
        let silence = vec![0.0f32; n];
        let sil_frames = SpeechVisemeDriver::from_pcm_frames(&silence, sr, fps);
        assert!(!sil_frames.is_empty());
        assert!(sil_frames.iter().all(|f| f.values.iter().all(|&v| v == 0.0)));

        // 2. Voiced open-vowel proxy (~800 Hz sine).
        let vowel: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 800.0 * i as f32 / sr as f32).sin())
            .collect();
        let vowel_frames = SpeechVisemeDriver::from_pcm_frames(&vowel, sr, fps);
        let vowel_jaw = vowel_frames.last().unwrap().values[57];
        let vowel_tight = vowel_frames.last().unwrap().values[42];

        // 3. Unvoiced sibilant proxy (~4200 Hz sine).
        let sib: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 4200.0 * i as f32 / sr as f32).sin())
            .collect();
        let sib_frames = SpeechVisemeDriver::from_pcm_frames(&sib, sr, fps);
        let sib_jaw = sib_frames.last().unwrap().values[57];
        let sib_tight = sib_frames.last().unwrap().values[42];

        assert!(
            vowel_jaw > sib_jaw + 0.15,
            "voiced vowel should open jaw more than sibilant: vowel={vowel_jaw}, sib={sib_jaw}"
        );
        assert!(
            sib_tight > vowel_tight + 0.15,
            "sibilant should tighten lips more than vowel: sib={sib_tight}, vowel={vowel_tight}"
        );

        // Edge cases: empty, sample_rate == 0, non-finite PCM samples.
        assert!(SpeechVisemeDriver::from_pcm_frames(&[], sr, fps).is_empty());
        assert!(SpeechVisemeDriver::from_pcm_frames(&vowel, 0, fps).is_empty());
        assert!(SpeechVisemeDriver::from_pcm_frames(&vowel, sr, f32::NAN).is_empty());

        let dirty = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.2, -0.2];
        let dirty_frames = SpeechVisemeDriver::from_pcm_frames(&dirty, sr, fps);
        assert!(!dirty_frames.is_empty());
        assert!(dirty_frames.iter().all(|f| f.values.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn fast_speech_bilabial_closure_hits_full_plateau_on_every_mbp() {
        // 6 syllables ("ma-ma pa-pa ba-by") at ~140 ms/syllable (0.84 s total).
        let text = "mama papa baby";
        let duration_s = 0.84;
        let fps = 60.0;
        let phonemes = SpeechVisemeDriver::text_to_phonemes(text, duration_s);
        let mbp_slots: Vec<TimedPhoneme> = phonemes
            .iter()
            .copied()
            .filter(|p| p.class == PhonemeClass::BilabialMBP)
            .collect();
        assert_eq!(mbp_slots.len(), 6, "expected 6 bilabials in {text:?}");
        for slot in &mbp_slots {
            let hold = slot.end_s - slot.start_s;
            assert!(
                hold >= MIN_BILABIAL_HOLD_S - 1e-4,
                "bilabial hold too short: {hold:.4}s"
            );
        }

        let frames = SpeechVisemeDriver::from_timed_phonemes(&phonemes, duration_s, fps);
        let frames_via_text = SpeechVisemeDriver::from_text(text, duration_s, fps);
        assert_eq!(frames, frames_via_text);

        for (i, slot) in mbp_slots.iter().enumerate() {
            let f_lo = ((slot.start_s * fps).floor() as usize).min(frames.len() - 1);
            let f_hi = ((slot.end_s * fps).ceil() as usize).min(frames.len() - 1);
            let mut peak_lips = 0.0f32;
            let mut peak_press = 0.0f32;
            let mut min_jaw = 1.0f32;
            for f in &frames[f_lo..=f_hi] {
                peak_lips = peak_lips.max(f.values[44].min(f.values[45]));
                peak_press = peak_press.max(f.values[40].min(f.values[41]));
                min_jaw = min_jaw.min(f.values[57]);
            }
            assert!(
                peak_lips >= 0.20 && peak_press >= 0.40 && min_jaw <= 0.02,
                "bilabial #{i} failed full closure: lips_together={peak_lips:.3}, lip_press={peak_press:.3}, jaw_open={min_jaw:.3}"
            );
        }
    }

    #[test]
    fn labiodental_fv_and_ph_hit_crisp_lower_lip_contact() {
        let text = "five vivid photos";
        let duration_s = 1.10;
        let fps = 60.0;
        let phonemes = SpeechVisemeDriver::text_to_phonemes(text, duration_s);
        let fv_slots: Vec<TimedPhoneme> = phonemes
            .iter()
            .copied()
            .filter(|p| p.class == PhonemeClass::LabiodentalFV)
            .collect();
        assert_eq!(fv_slots.len(), 5, "expected 5 labiodentals (f, v, v, v, ph)");
        for slot in &fv_slots {
            let hold = slot.end_s - slot.start_s;
            assert!(
                hold >= MIN_LABIODENTAL_HOLD_S - 1e-4,
                "labiodental hold too short: {hold:.4}s"
            );
        }

        let frames = SpeechVisemeDriver::from_text(text, duration_s, fps);
        for (i, slot) in fv_slots.iter().enumerate() {
            let f_lo = ((slot.start_s * fps).floor() as usize).min(frames.len() - 1);
            let f_hi = ((slot.end_s * fps).ceil() as usize).min(frames.len() - 1);
            let mut peak_roll = 0.0f32;
            let mut min_jaw = 1.0f32;
            for f in &frames[f_lo..=f_hi] {
                peak_roll = peak_roll.max(f.values[38].min(f.values[39]));
                min_jaw = min_jaw.min(f.values[57]);
            }
            assert!(
                peak_roll >= 0.70 && min_jaw <= 0.10,
                "labiodental #{i} failed crisp contact: roll_lower_lip={peak_roll:.3}, jaw_open={min_jaw:.3}"
            );
        }
    }

    #[test]
    fn pcm_voiced_closure_dip_burst_produces_full_lip_closure_and_labiodental() {
        let sr = 16_000u32;
        let fps = 60.0f32;
        // 200 ms voiced vowel (800 Hz) -> 80 ms bilabial occlusion dip -> 220 ms low-freq burst + vowel (320 Hz).
        let n_pre = (sr as usize * 200) / 1000;
        let n_dip = (sr as usize * 80) / 1000;
        let n_post = (sr as usize * 220) / 1000;
        let mut pcm = Vec::with_capacity(n_pre + n_dip + n_post);
        for i in 0..n_pre {
            pcm.push(0.45 * (2.0 * PI * 800.0 * i as f32 / sr as f32).sin());
        }
        for _ in 0..n_dip {
            pcm.push(0.002);
        }
        for i in 0..n_post {
            pcm.push(0.50 * (2.0 * PI * 320.0 * i as f32 / sr as f32).sin());
        }

        let frames = SpeechVisemeDriver::from_pcm_frames(&pcm, sr, fps);
        let peak_press = frames
            .iter()
            .map(|f| f.values[40].min(f.values[41]))
            .fold(0.0f32, f32::max);
        let peak_lips = frames
            .iter()
            .map(|f| f.values[44].min(f.values[45]))
            .fold(0.0f32, f32::max);
        let min_jaw_at_closure = frames
            .iter()
            .filter(|f| f.values[40] >= 0.40)
            .map(|f| f.values[57])
            .fold(1.0f32, f32::min);
        assert!(
            peak_press >= 0.40 && peak_lips >= 0.20 && min_jaw_at_closure <= 0.03,
            "PCM closure dip should hit full lip closure: peak_press={peak_press:.3}, peak_lips={peak_lips:.3}, jaw_at_closure={min_jaw_at_closure:.3}"
        );

        // Lower-energy mid-high fricative (~2200 Hz, rms ~0.07) -> LabiodentalFV roll_lower_lip.
        let n_fv = (sr as usize * 250) / 1000;
        let fv_pcm: Vec<f32> = (0..n_fv)
            .map(|i| 0.10 * (2.0 * PI * 2200.0 * i as f32 / sr as f32).sin())
            .collect();
        let fv_frames = SpeechVisemeDriver::from_pcm_frames(&fv_pcm, sr, fps);
        let peak_roll = fv_frames
            .iter()
            .map(|f| f.values[38].min(f.values[39]))
            .fold(0.0f32, f32::max);
        assert!(
            peak_roll >= 0.25,
            "PCM labiodental fricative should tuck lower lip: peak_roll={peak_roll:.3}"
        );
    }
}
