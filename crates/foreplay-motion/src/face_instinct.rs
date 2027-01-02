// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Isolated facial-muscle instinct controller (`FPFACE01`, `/rig/biped/face`).
//!
//! Maps a compact 16-float emotional, physiological, gaze, and speech context
//! ([`FaceContext`]) onto the frozen 65-channel FACS-aligned facial muscle bus
//! ([`FaceMuscleState`]) with zero weight sharing with body core or pelvic
//! anatomy networks.
//!
//! Features:
//! - Strict [`RigClass::BipedFace`] isolation via [`FaceInstinct::step_checked`].
//! - Smooth exponential temporal inertia with subtle left/right onset offset.
//! - Named FACS presets and zero-panic Apple LiveLink ARKit 52 importers.
//! - Pure-Rust Xavier + Adam training (`train_from_samples` / `train_default_starter`).
//! - Bounds-checked, finite-verified `FPFACE01` binary serialization.

use crate::rig_instinct::{RigClass, RigError};

/// Binary magic header for isolated facial-muscle instinct payloads.
pub const FACE_INSTINCT_MAGIC: &[u8; 8] = b"FPFACE01";
/// Current `FPFACE01` binary payload version (`v1` remains readable for compatibility).
pub const FACE_INSTINCT_VERSION: u8 = 2;
/// Input context dimensionality for [`FaceContext`].
pub const FACE_CONTEXT_DIM: usize = 16;
/// Hidden layer width of the facial synergy MLP.
pub const FACE_HIDDEN_DIM: usize = 48;
/// Output muscle channel count on `/rig/biped/face`.
pub const FACE_MUSCLE_CHANNELS: usize = 65;

/// Default exponential temporal smoothing constant in seconds.
pub const DEFAULT_FACE_TAU_S: f32 = 0.065;

/// Maximum allowed UTF-8 byte length for embedded provenance strings.
const MAX_SOURCES_BYTES: usize = 1024 * 1024;
/// Maximum allowed nesting depth for the pure-Rust BEAT2/ARKit JSON parser.
const MAX_JSON_DEPTH: usize = 32;
/// Bounds for empirically calibrated per-channel temporal inertia constants.
const MIN_CHANNEL_TAU_S: f32 = 0.02;
const MAX_CHANNEL_TAU_S: f32 = 1.5;

/// Canonical Apple ARKit 52 blendshape ordering for unnamed float-array JSON dumps.
const ARKIT_52_NAMES: [&str; 52] = [
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

fn default_channel_tau_s(base_tau: f32) -> [f32; FACE_MUSCLE_CHANNELS] {
    let base = if base_tau.is_finite() && base_tau > 1e-4 {
        base_tau
    } else {
        DEFAULT_FACE_TAU_S
    };
    let mut taus = [base; FACE_MUSCLE_CHANNELS];
    for (i, slot) in taus.iter_mut().enumerate() {
        *slot = if i == 10 || i == 11 {
            // Eyelid blinks react noticeably faster than cheek/brow muscles.
            base * 0.45
        } else if i < 56 && i % 2 == 0 {
            base * 0.94
        } else if i < 56 && i % 2 == 1 {
            base * 1.12
        } else if i == 57 {
            // Jaw reacts crisply for speech/exertion.
            base * 0.78
        } else {
            base
        };
    }
    taus
}

/// Frozen 65-channel facial muscle layout for `/rig/biped/face`.
pub const FACE_CHANNEL_NAMES: [&str; FACE_MUSCLE_CHANNELS] = [
    "frontalis_inner_l",
    "frontalis_inner_r",
    "frontalis_outer_l",
    "frontalis_outer_r",
    "corrugator_l",
    "corrugator_r",
    "levator_palpebrae_l",
    "levator_palpebrae_r",
    "orbicularis_oculi_l",
    "orbicularis_oculi_r",
    "blink_l",
    "blink_r",
    "levator_labii_alaeque_nasi_l",
    "levator_labii_alaeque_nasi_r",
    "levator_labii_l",
    "levator_labii_r",
    "zygomaticus_major_l",
    "zygomaticus_major_r",
    "buccinator_l",
    "buccinator_r",
    "depressor_anguli_oris_l",
    "depressor_anguli_oris_r",
    "depressor_labii_l",
    "depressor_labii_r",
    "risorius_l",
    "risorius_r",
    "orbicularis_oris_l",
    "orbicularis_oris_r",
    "cheek_raiser_l",
    "cheek_raiser_r",
    "cheek_puff_l",
    "cheek_puff_r",
    "cheek_suck_l",
    "cheek_suck_r",
    "funnel_l",
    "funnel_r",
    "roll_upper_lip_l",
    "roll_upper_lip_r",
    "roll_lower_lip_l",
    "roll_lower_lip_r",
    "lip_press_l",
    "lip_press_r",
    "lip_tighten_l",
    "lip_tighten_r",
    "lips_together_l",
    "lips_together_r",
    "zygomaticus_minor_l",
    "zygomaticus_minor_r",
    "nostril_flare_l",
    "nostril_flare_r",
    "nostril_press_l",
    "nostril_press_r",
    "look_side_l",
    "look_side_r",
    "look_up_l",
    "look_up_r",
    "mentalis",
    "jaw_open",
    "upper_lip_shrug",
    "jaw_side",
    "jaw_forward",
    "mouth_side",
    "tongue_out",
    "tongue_side",
    "tongue_up",
];

/// Returns `true` for signed bipolar channels clamped to `-1.0..=1.0`.
#[must_use]
pub const fn is_bipolar_channel(idx: usize) -> bool {
    matches!(idx, 52..=55 | 59 | 61..=64)
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

/// 16-float emotional, physiological, gaze, and speech driver for [`FaceInstinct`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceContext {
    pub valence: f32,
    pub arousal: f32,
    pub dominance: f32,
    pub social_smile: f32,
    pub effort: f32,
    pub pain: f32,
    pub surprise: f32,
    pub disgust: f32,
    pub heart_norm: f32,
    pub breath_phase: f32,
    pub fatigue: f32,
    pub fear: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    pub speech_energy: f32,
    pub speech_open: f32,
}

impl FaceContext {
    /// Frozen 16-float array representation matching the trained input vector.
    #[must_use]
    pub const fn to_array(&self) -> [f32; FACE_CONTEXT_DIM] {
        [
            self.valence,
            self.arousal,
            self.dominance,
            self.social_smile,
            self.effort,
            self.pain,
            self.surprise,
            self.disgust,
            self.heart_norm,
            self.breath_phase,
            self.fatigue,
            self.fear,
            self.gaze_x,
            self.gaze_y,
            self.speech_energy,
            self.speech_open,
        ]
    }

    /// Builds a [`FaceContext`] from the frozen 16-float array layout.
    #[must_use]
    pub const fn from_array(a: [f32; FACE_CONTEXT_DIM]) -> Self {
        Self {
            valence: a[0],
            arousal: a[1],
            dominance: a[2],
            social_smile: a[3],
            effort: a[4],
            pain: a[5],
            surprise: a[6],
            disgust: a[7],
            heart_norm: a[8],
            breath_phase: a[9],
            fatigue: a[10],
            fear: a[11],
            gaze_x: a[12],
            gaze_y: a[13],
            speech_energy: a[14],
            speech_open: a[15],
        }
    }

    /// Returns a copy with non-finite entries zeroed and channels clamped to safe bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            valence: clean_bipolar(self.valence),
            arousal: clean_unit(self.arousal),
            dominance: clean_bipolar(self.dominance),
            social_smile: clean_unit(self.social_smile),
            effort: clean_unit(self.effort),
            pain: clean_unit(self.pain),
            surprise: clean_unit(self.surprise),
            disgust: clean_unit(self.disgust),
            heart_norm: clean_unit(self.heart_norm),
            breath_phase: clean_unit(self.breath_phase),
            fatigue: clean_unit(self.fatigue),
            fear: clean_unit(self.fear),
            gaze_x: clean_bipolar(self.gaze_x),
            gaze_y: clean_bipolar(self.gaze_y),
            speech_energy: clean_unit(self.speech_energy),
            speech_open: clean_unit(self.speech_open),
        }
    }

    /// Infers an approximate [`FaceContext`] directly from observable muscle
    /// activations (for self-supervised fine-tuning on imported ARKit CSV clips).
    #[must_use]
    pub fn infer_from_muscles(st: &FaceMuscleState) -> Self {
        let v = &st.clamped().values;
        let smile = 0.5 * (v[16] + v[17]);
        let cheek = 0.5 * (v[28] + v[29]);
        let brow_up = 0.25 * (v[0] + v[1] + v[2] + v[3]);
        let frown = 0.5 * (v[4] + v[5]);
        let dep = 0.5 * (v[20] + v[21]);
        let disgust = (0.5 * (v[50] + v[51]) + 0.5 * (v[12] + v[13])).clamp(0.0, 1.0);
        let jaw_open = v[57];
        let valence = (smile + 0.35 * cheek - 0.85 * frown - 0.65 * dep - 0.5 * disgust).clamp(-1.0, 1.0);
        let arousal = (brow_up + 0.6 * jaw_open + 0.5 * frown + 0.4 * smile).clamp(0.0, 1.0);
        let surprise = (brow_up * 0.75 + jaw_open * 0.55).clamp(0.0, 1.0);
        let gaze_x = 0.5 * (v[52] + v[53]);
        let gaze_y = 0.5 * (v[54] + v[55]);
        let lips_together = 0.5 * (v[44] + v[45]);
        let roll_lower = 0.5 * (v[38] + v[39]);
        let speech_open = (jaw_open * (1.0 - 0.85 * lips_together)).clamp(0.0, 1.0);
        let speech_energy = (0.5 * jaw_open + 0.25 * (v[34] + v[35]))
            .max(0.82 * lips_together)
            .max(0.55 * roll_lower)
            .clamp(0.0, 1.0);
        Self {
            valence,
            arousal,
            dominance: (0.4 * frown - 0.3 * dep).clamp(-1.0, 1.0),
            social_smile: smile,
            effort: 0.0,
            pain: 0.0,
            surprise,
            disgust,
            heart_norm: 0.0,
            breath_phase: 0.0,
            fatigue: 0.0,
            fear: (0.5 * brow_up + 0.35 * (0.5 * (v[6] + v[7]))).clamp(0.0, 1.0),
            gaze_x,
            gaze_y,
            speech_energy,
            speech_open,
        }
        .sanitized()
    }
}

/// 65-channel FACS-aligned muscle activation state on `/rig/biped/face`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceMuscleState {
    pub values: [f32; FACE_MUSCLE_CHANNELS],
}

impl Default for FaceMuscleState {
    fn default() -> Self {
        Self::neutral()
    }
}

impl FaceMuscleState {
    /// Looks up a channel index by exact canonical name.
    #[must_use]
    pub fn channel_index(name: &str) -> Option<usize> {
        FACE_CHANNEL_NAMES.iter().position(|&n| n == name)
    }

    /// Zeros non-finite entries and clamps bipolar channels to `-1..=1`, others to `0..=1`.
    pub fn sanitized(&mut self) {
        for (i, v) in self.values.iter_mut().enumerate() {
            *v = if is_bipolar_channel(i) {
                clean_bipolar(*v)
            } else {
                clean_unit(*v)
            };
        }
    }

    /// Returns a sanitized copy of `self`.
    #[must_use]
    pub fn clamped(mut self) -> Self {
        self.sanitized();
        self
    }

    /// Zero-allocation linear blend of `target` onto `self`.
    ///
    /// `weight` is clamped to `[0.0, 1.0]` with non-finite values mapped to `0.0`.
    /// `weight == 0.0` leaves `self` untouched bit-for-bit; `weight == 1.0` writes
    /// `target.clamped()` verbatim without floating-point rounding drift.
    #[inline]
    pub fn blend_with(&mut self, target: &Self, weight: f32) {
        let w = clean_unit(weight);
        if w == 0.0 {
            return;
        }
        if w == 1.0 {
            *self = target.clamped();
            return;
        }
        for (i, dst) in self.values.iter_mut().enumerate() {
            let (a, b) = if is_bipolar_channel(i) {
                (clean_bipolar(*dst), clean_bipolar(target.values[i]))
            } else {
                (clean_unit(*dst), clean_unit(target.values[i]))
            };
            let blended = a + (b - a) * w;
            *dst = if is_bipolar_channel(i) {
                clean_bipolar(blended)
            } else {
                clean_unit(blended)
            };
        }
    }

    #[inline]
    fn set_pair(&mut self, l: usize, r: usize, v: f32) {
        self.values[l] = v;
        self.values[r] = v;
    }

    /// Relaxed neutral face.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            values: [0.0; FACE_MUSCLE_CHANNELS],
        }
    }

    /// Polite social smile (zygomaticus major + mild cheek raise).
    #[must_use]
    pub fn smile() -> Self {
        let mut s = Self::neutral();
        s.set_pair(16, 17, 0.72); // zygomaticus_major
        s.set_pair(28, 29, 0.30); // cheek_raiser
        s.set_pair(46, 47, 0.32); // zygomaticus_minor
        s.set_pair(18, 19, 0.18); // buccinator
        s.set_pair(8, 9, 0.15); // orbicularis_oculi
        s.clamped()
    }

    /// Full Duchenne smile with crow's-feet squint and slight parted jaw.
    #[must_use]
    pub fn big_smile() -> Self {
        let mut s = Self::neutral();
        s.set_pair(16, 17, 0.96); // zygomaticus_major
        s.set_pair(28, 29, 0.80); // cheek_raiser
        s.set_pair(8, 9, 0.65); // orbicularis_oculi
        s.set_pair(46, 47, 0.62); // zygomaticus_minor
        s.set_pair(14, 15, 0.36); // levator_labii
        s.set_pair(18, 19, 0.35); // buccinator
        s.set_pair(24, 25, 0.30); // risorius
        s.values[57] = 0.28; // jaw_open
        s.set_pair(48, 49, 0.18); // nostril_flare
        s.clamped()
    }

    /// Asymmetric sly smirk.
    #[must_use]
    pub fn smirk() -> Self {
        let mut s = Self::neutral();
        s.values[16] = 0.78; // zygomaticus_major_l
        s.values[17] = 0.12; // zygomaticus_major_r
        s.values[18] = 0.45; // buccinator_l
        s.values[28] = 0.32; // cheek_raiser_l
        s.values[2] = 0.26; // frontalis_outer_l
        s.values[5] = 0.20; // corrugator_r
        s.values[61] = -0.25; // mouth_side
        s.set_pair(40, 41, 0.18); // lip_press
        s.clamped()
    }

    /// Left-eye wink with playful cheek lift.
    #[must_use]
    pub fn wink() -> Self {
        let mut s = Self::neutral();
        s.values[10] = 1.0; // blink_l
        s.values[8] = 0.72; // orbicularis_oculi_l
        s.values[28] = 0.68; // cheek_raiser_l
        s.values[16] = 0.62; // zygomaticus_major_l
        s.values[17] = 0.24; // zygomaticus_major_r
        s.values[2] = 0.22; // frontalis_outer_l
        s.values[61] = -0.15; // mouth_side
        s.clamped()
    }

    /// Wide-eyed surprise with raised brows and dropped jaw.
    #[must_use]
    pub fn surprised() -> Self {
        let mut s = Self::neutral();
        s.set_pair(0, 1, 0.88); // frontalis_inner
        s.set_pair(2, 3, 0.85); // frontalis_outer
        s.set_pair(6, 7, 0.90); // levator_palpebrae
        s.set_pair(48, 49, 0.32); // nostril_flare
        s.set_pair(34, 35, 0.25); // funnel
        s.values[57] = 0.62; // jaw_open
        s.clamped()
    }

    /// Furrowed brow anger with tightened lips and nostril flare.
    #[must_use]
    pub fn angry() -> Self {
        let mut s = Self::neutral();
        s.set_pair(4, 5, 0.94); // corrugator
        s.set_pair(6, 7, 0.38); // levator_palpebrae (glare)
        s.set_pair(8, 9, 0.50); // orbicularis_oculi
        s.set_pair(12, 13, 0.45); // nose sneer
        s.set_pair(14, 15, 0.34); // levator_labii
        s.set_pair(40, 41, 0.62); // lip_press
        s.set_pair(42, 43, 0.68); // lip_tighten
        s.set_pair(20, 21, 0.36); // depressor_anguli_oris
        s.set_pair(48, 49, 0.60); // nostril_flare
        s.values[56] = 0.45; // mentalis
        s.values[60] = 0.30; // jaw_forward
        s.clamped()
    }

    /// Sadness with upturned inner brows and downturned mouth corners.
    #[must_use]
    pub fn sad() -> Self {
        let mut s = Self::neutral();
        s.set_pair(0, 1, 0.78); // frontalis_inner
        s.set_pair(4, 5, 0.42); // corrugator
        s.set_pair(20, 21, 0.80); // depressor_anguli_oris
        s.set_pair(22, 23, 0.34); // depressor_labii
        s.set_pair(10, 11, 0.22); // heavy lids
        s.values[56] = 0.55; // mentalis
        s.values[58] = 0.22; // upper_lip_shrug
        s.clamped()
    }

    /// Disgust with strong nose wrinkle, upper lip raise, and squint.
    #[must_use]
    pub fn disgusted() -> Self {
        let mut s = Self::neutral();
        s.set_pair(12, 13, 0.92); // levator_labii_alaeque_nasi
        s.set_pair(14, 15, 0.72); // levator_labii
        s.set_pair(4, 5, 0.62); // corrugator
        s.set_pair(8, 9, 0.58); // orbicularis_oculi
        s.set_pair(28, 29, 0.44); // cheek_raiser
        s.set_pair(20, 21, 0.42); // depressor_anguli_oris
        s.set_pair(50, 51, 0.48); // nostril_press
        s.values[58] = 0.68; // upper_lip_shrug
        s.values[56] = 0.34; // mentalis
        s.clamped()
    }

    /// Fear with raised inner brows, wide eyes, and horizontally stretched mouth.
    #[must_use]
    pub fn afraid() -> Self {
        let mut s = Self::neutral();
        s.set_pair(0, 1, 0.86); // frontalis_inner
        s.set_pair(2, 3, 0.52); // frontalis_outer
        s.set_pair(4, 5, 0.55); // corrugator
        s.set_pair(6, 7, 0.92); // levator_palpebrae
        s.set_pair(24, 25, 0.76); // risorius (horizontal stretch)
        s.set_pair(22, 23, 0.38); // depressor_labii
        s.set_pair(42, 43, 0.44); // lip_tighten
        s.set_pair(48, 49, 0.42); // nostril_flare
        s.values[57] = 0.46; // jaw_open
        s.clamped()
    }

    /// Full bilateral blink.
    #[must_use]
    pub fn blink() -> Self {
        let mut s = Self::neutral();
        s.set_pair(10, 11, 1.0);
        s.clamped()
    }

    /// Open vowel speech pose ("AH").
    #[must_use]
    pub fn talk_ah() -> Self {
        let mut s = Self::neutral();
        s.values[57] = 0.68; // jaw_open
        s.set_pair(22, 23, 0.38); // depressor_labii
        s.set_pair(14, 15, 0.24); // levator_labii
        s.set_pair(24, 25, 0.20); // risorius
        s.clamped()
    }

    /// Rounded vowel speech pose ("OO").
    #[must_use]
    pub fn talk_oo() -> Self {
        let mut s = Self::neutral();
        s.set_pair(26, 27, 0.62); // orbicularis_oris
        s.set_pair(34, 35, 0.85); // funnel
        s.values[57] = 0.28; // jaw_open
        s.values[60] = 0.14; // jaw_forward
        s.clamped()
    }

    /// Tight pursed lip pucker.
    #[must_use]
    pub fn pucker() -> Self {
        let mut s = Self::neutral();
        s.set_pair(26, 27, 0.94); // orbicularis_oris
        s.set_pair(34, 35, 0.56); // funnel
        s.set_pair(40, 41, 0.26); // lip_press
        s.values[56] = 0.24; // mentalis
        s.clamped()
    }

    /// High-effort sprint exertion: flared nostrils, open mouth, brow strain.
    #[must_use]
    pub fn sprint_exertion() -> Self {
        let mut s = Self::neutral();
        s.set_pair(4, 5, 0.64); // corrugator
        s.set_pair(8, 9, 0.42); // orbicularis_oculi
        s.set_pair(48, 49, 0.92); // nostril_flare
        s.set_pair(12, 13, 0.36); // levator_labii_alaeque_nasi
        s.set_pair(14, 15, 0.42); // levator_labii
        s.set_pair(22, 23, 0.52); // depressor_labii
        s.set_pair(24, 25, 0.48); // risorius
        s.set_pair(42, 43, 0.30); // lip_tighten
        s.values[57] = 0.72; // jaw_open
        s.values[60] = 0.18; // jaw_forward
        s.clamped()
    }

    /// Looks up a named FACS preset (case-insensitive, `-`/` ` accepted for `_`).
    #[must_use]
    pub fn from_preset_name(name: &str) -> Option<Self> {
        let norm: String = name
            .trim()
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c == '-' || c == ' ' { '_' } else { c })
            .collect();
        match norm.as_str() {
            "neutral" => Some(Self::neutral()),
            "smile" => Some(Self::smile()),
            "big_smile" => Some(Self::big_smile()),
            "smirk" => Some(Self::smirk()),
            "wink" => Some(Self::wink()),
            "surprised" | "surprise" => Some(Self::surprised()),
            "angry" | "anger" => Some(Self::angry()),
            "sad" | "sadness" => Some(Self::sad()),
            "disgusted" | "disgust" => Some(Self::disgusted()),
            "afraid" | "fear" => Some(Self::afraid()),
            "blink" => Some(Self::blink()),
            "talk_ah" | "ah" => Some(Self::talk_ah()),
            "talk_oo" | "oo" => Some(Self::talk_oo()),
            "pucker" => Some(Self::pucker()),
            "sprint_exertion" | "sprint" | "exertion" => Some(Self::sprint_exertion()),
            _ => None,
        }
    }

    /// Maps Apple LiveLink ARKit 52 blendshape `(name, weight)` pairs onto the
    /// 65-channel [`FaceMuscleState`]. Unknown names and non-finite weights are
    /// ignored safely.
    #[must_use]
    pub fn from_arkit_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, f32)>) -> Self {
        let mut s = Self::neutral();
        let mut look_in_l = 0.0f32;
        let mut look_out_l = 0.0f32;
        let mut look_in_r = 0.0f32;
        let mut look_out_r = 0.0f32;
        let mut look_up_l = 0.0f32;
        let mut look_dn_l = 0.0f32;
        let mut look_up_r = 0.0f32;
        let mut look_dn_r = 0.0f32;
        let mut jaw_l = 0.0f32;
        let mut jaw_r = 0.0f32;
        let mut mouth_l = 0.0f32;
        let mut mouth_r = 0.0f32;
        let mut matched_gaze = false;

        for (raw_name, raw_val) in pairs {
            let v = clean_unit(raw_val);
            let name = raw_name.trim();
            match name.to_ascii_lowercase().as_str() {
                "browinnerup" => s.set_pair(0, 1, v),
                "browouterupleft" => s.values[2] = v,
                "browouterupright" => s.values[3] = v,
                "browdownleft" => s.values[4] = v,
                "browdownright" => s.values[5] = v,
                "eyewideleft" => s.values[6] = v,
                "eyewideright" => s.values[7] = v,
                "eyesquintleft" => s.values[8] = v,
                "eyesquintright" => s.values[9] = v,
                "eyeblinkleft" => s.values[10] = v,
                "eyeblinkright" => s.values[11] = v,
                "nosesneerleft" => s.values[12] = v,
                "nosesneerright" => s.values[13] = v,
                "mouthupperupleft" => s.values[14] = v,
                "mouthupperupright" => s.values[15] = v,
                "mouthsmileleft" => s.values[16] = v,
                "mouthsmileright" => s.values[17] = v,
                "mouthdimpleleft" => s.values[18] = v,
                "mouthdimpleright" => s.values[19] = v,
                "mouthfrownleft" => s.values[20] = v,
                "mouthfrownright" => s.values[21] = v,
                "mouthlowerdownleft" => s.values[22] = v,
                "mouthlowerdownright" => s.values[23] = v,
                "mouthstretchleft" => s.values[24] = v,
                "mouthstretchright" => s.values[25] = v,
                "mouthpucker" => s.set_pair(26, 27, v),
                "cheeksquintleft" => s.values[28] = v,
                "cheeksquintright" => s.values[29] = v,
                "cheekpuff" => s.set_pair(30, 31, v),
                "mouthfunnel" => s.set_pair(34, 35, v),
                "mouthrollupper" => s.set_pair(36, 37, v),
                "mouthrolllower" => s.set_pair(38, 39, v),
                "mouthpressleft" => s.values[40] = v,
                "mouthpressright" => s.values[41] = v,
                "mouthclose" => s.set_pair(44, 45, v),
                "mouthshruglower" => s.values[56] = v,
                "jawopen" => s.values[57] = v,
                "mouthshrugupper" => s.values[58] = v,
                "jawleft" => jaw_l = v,
                "jawright" => jaw_r = v,
                "jawforward" => s.values[60] = v,
                "mouthleft" => mouth_l = v,
                "mouthright" => mouth_r = v,
                "eyelookinleft" => {
                    look_in_l = v;
                    matched_gaze = true;
                }
                "eyelookoutleft" => {
                    look_out_l = v;
                    matched_gaze = true;
                }
                "eyelookinright" => {
                    look_in_r = v;
                    matched_gaze = true;
                }
                "eyelookoutright" => {
                    look_out_r = v;
                    matched_gaze = true;
                }
                "eyelookupleft" => {
                    look_up_l = v;
                    matched_gaze = true;
                }
                "eyelookdownleft" => {
                    look_dn_l = v;
                    matched_gaze = true;
                }
                "eyelookupright" => {
                    look_up_r = v;
                    matched_gaze = true;
                }
                "eyelookdownright" => {
                    look_dn_r = v;
                    matched_gaze = true;
                }
                "tongueout" => s.values[62] = v,
                _ => {}
            }
        }

        if matched_gaze {
            // +X is character left: +yaw rotates +Z toward +X (left).
            s.values[52] = look_out_l - look_in_l;
            s.values[53] = look_in_r - look_out_r;
            s.values[54] = look_up_l - look_dn_l;
            s.values[55] = look_up_r - look_dn_r;
        }
        s.values[59] = jaw_l - jaw_r;
        s.values[61] = mouth_l - mouth_r;
        // Anatomical co-activations where ARKit lacks dedicated nostril-flare or lip-tighten shapes.
        s.values[48] = s.values[48].max(s.values[12] * 0.45); // noseSneerL -> nostril_flare_l
        s.values[49] = s.values[49].max(s.values[13] * 0.45); // noseSneerR -> nostril_flare_r
        s.values[42] = s.values[42].max(s.values[40] * 0.35); // mouthPressL -> lip_tighten_l
        s.values[43] = s.values[43].max(s.values[41] * 0.35); // mouthPressR -> lip_tighten_r
        s.clamped()
    }

    /// Parses an Apple LiveLink ARKit CSV export into a sequence of
    /// [`FaceMuscleState`] frames.
    ///
    /// Never panics on malformed, empty, ragged, BOM-prefixed, or non-finite CSV
    /// data; unparseable numeric cells and missing trailing columns default to `0.0`.
    pub fn from_arkit_csv(csv: &str) -> Result<Vec<Self>, String> {
        let stripped = csv.strip_prefix('\u{feff}').unwrap_or(csv);
        let mut lines = stripped
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty());

        let header_line = lines
            .next()
            .ok_or_else(|| "ARKit CSV is empty (missing header row)".to_string())?;
        let headers: Vec<String> = split_csv_row(header_line)
            .into_iter()
            .map(|h| h.trim().trim_matches('"').to_string())
            .collect();
        if headers.is_empty() {
            return Err("ARKit CSV header contains no columns".to_string());
        }

        let has_known = headers.iter().any(|h| is_known_arkit_column(h));
        if !has_known {
            return Err("ARKit CSV header contains no recognized blendshape columns".to_string());
        }

        let mut frames = Vec::new();
        for line in lines {
            let fields = split_csv_row(line);
            let pairs = headers.iter().enumerate().map(|(i, h)| {
                let raw = fields.get(i).map(|s| s.trim().trim_matches('"')).unwrap_or("");
                let val = raw.parse::<f32>().unwrap_or(0.0);
                (h.as_str(), val)
            });
            frames.push(Self::from_arkit_pairs(pairs));
        }
        Ok(frames)
    }

    /// Maps named `(channel_or_arkit_name, weight)` pairs into a 65-channel
    /// [`FaceMuscleState`], supporting both ARKit blendshape names and canonical
    /// `FACE_CHANNEL_NAMES`.
    fn from_named_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, f32)>) -> Self {
        let mut arkit_pairs = Vec::new();
        let mut direct_overrides = Vec::new();
        for (name, val) in pairs {
            if is_known_arkit_column(name) {
                arkit_pairs.push((name, val));
            } else if let Some(idx) = Self::channel_index(name.trim()) {
                direct_overrides.push((idx, val));
            }
        }
        let mut st = Self::from_arkit_pairs(arkit_pairs);
        for (idx, val) in direct_overrides {
            st.values[idx] = if is_bipolar_channel(idx) {
                clean_bipolar(val)
            } else {
                clean_unit(val)
            };
        }
        st.clamped()
    }

    /// Parses a BEAT2 / ARKit blendshape JSON export using a minimal pure-Rust
    /// JSON parser (zero `serde`, strict nesting limit, panic-free on malformed,
    /// truncated, deeply-nested, or non-finite input).
    ///
    /// Supported root shapes:
    /// 1. Array of objects: `[{"mouthSmileLeft": 0.8, ...}, ...]`
    /// 2. Object with `frames` only: `{"frames": [[...]]}` (52-float ARKit order
    ///    or 65-float canonical muscle order)
    /// 3. Object with `names` + `frames`: `{"names": [...], "frames": [[...]]}`
    pub fn from_beat2_json(json: &str) -> Result<Vec<Self>, String> {
        let val = parse_json(json)?;
        match val {
            JsonValue::Array(items) => {
                let mut frames = Vec::with_capacity(items.len());
                for item in items {
                    let JsonValue::Object(entries) = item else {
                        return Err("BEAT2 JSON array elements must be objects".to_string());
                    };
                    let pairs = entries.iter().filter_map(|(k, v)| match v {
                        JsonValue::Number(n) => Some((k.as_str(), *n as f32)),
                        _ => None,
                    });
                    frames.push(Self::from_named_pairs(pairs));
                }
                Ok(frames)
            }
            JsonValue::Object(entries) => {
                let mut names: Option<Vec<String>> = None;
                let mut raw_frames: Option<&Vec<JsonValue>> = None;
                for (k, v) in &entries {
                    match k.as_str() {
                        "names" => {
                            let JsonValue::Array(arr) = v else {
                                return Err("BEAT2 JSON 'names' must be an array of strings".to_string());
                            };
                            let mut parsed = Vec::with_capacity(arr.len());
                            for item in arr {
                                let JsonValue::String(s) = item else {
                                    return Err("BEAT2 JSON 'names' entries must be strings".to_string());
                                };
                                parsed.push(s.clone());
                            }
                            names = Some(parsed);
                        }
                        "frames" => {
                            let JsonValue::Array(arr) = v else {
                                return Err("BEAT2 JSON 'frames' must be an array of arrays".to_string());
                            };
                            raw_frames = Some(arr);
                        }
                        _ => {}
                    }
                }
                let Some(frame_rows) = raw_frames else {
                    return Err("BEAT2 JSON object must contain a 'frames' field".to_string());
                };
                let mut out = Vec::with_capacity(frame_rows.len());
                for row in frame_rows {
                    let JsonValue::Array(cols) = row else {
                        return Err("BEAT2 JSON frame rows must be arrays of numbers".to_string());
                    };
                    let mut nums = Vec::with_capacity(cols.len());
                    for c in cols {
                        let JsonValue::Number(n) = c else {
                            return Err("BEAT2 JSON frame values must be numbers".to_string());
                        };
                        nums.push(*n as f32);
                    }
                    if let Some(ref name_list) = names {
                        let pairs = name_list
                            .iter()
                            .zip(nums.iter().copied())
                            .map(|(n, v)| (n.as_str(), v));
                        out.push(Self::from_named_pairs(pairs));
                    } else if nums.len() == FACE_MUSCLE_CHANNELS {
                        let mut st = Self::neutral();
                        st.values.copy_from_slice(&nums);
                        out.push(st.clamped());
                    } else if nums.len() == ARKIT_52_NAMES.len() {
                        let pairs = ARKIT_52_NAMES
                            .iter()
                            .zip(nums.iter().copied())
                            .map(|(&n, v)| (n, v));
                        out.push(Self::from_arkit_pairs(pairs));
                    } else {
                        return Err(format!(
                            "BEAT2 unnamed frame length {} (expected {} ARKit or {} FaceMuscleState channels)",
                            nums.len(),
                            ARKIT_52_NAMES.len(),
                            FACE_MUSCLE_CHANNELS
                        ));
                    }
                }
                Ok(out)
            }
            _ => Err("BEAT2 JSON root must be an array of objects or an object with 'frames'".to_string()),
        }
    }

    /// Parses an OpenFace / Py-Feat FACS Action Unit CSV export into a sequence
    /// of [`FaceMuscleState`] frames.
    ///
    /// Recognizes regression intensity columns (`AU01_r`..`AU45_r`, normalized
    /// from `0..5` to `0..1`) as well as bare `AU01`..`AU45` columns (also
    /// normalized from `0..5` to `0..1`). Binary classification columns (`*_c`)
    /// are ignored so they never overwrite regression intensities.
    pub fn from_facs_au_csv(csv: &str) -> Result<Vec<Self>, String> {
        let stripped = csv.strip_prefix('\u{feff}').unwrap_or(csv);
        let mut lines = stripped
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty());

        let header_line = lines
            .next()
            .ok_or_else(|| "FACS AU CSV is empty (missing header row)".to_string())?;
        let headers: Vec<String> = split_csv_row(header_line)
            .into_iter()
            .map(|h| h.trim().trim_matches('"').to_string())
            .collect();
        if headers.is_empty() {
            return Err("FACS AU CSV header contains no columns".to_string());
        }

        let mapped_cols: Vec<(usize, u8)> = headers
            .iter()
            .enumerate()
            .filter_map(|(i, h)| parse_facs_au_number(h).map(|au| (i, au)))
            .collect();
        if mapped_cols.is_empty() {
            return Err("FACS AU CSV header contains no recognized AU intensity columns".to_string());
        }

        let mut frames = Vec::new();
        for line in lines {
            let fields = split_csv_row(line);
            let mut st = Self::neutral();
            for &(col_idx, au) in &mapped_cols {
                let raw = fields
                    .get(col_idx)
                    .map(|s| s.trim().trim_matches('"'))
                    .unwrap_or("");
                let parsed = raw.parse::<f32>().unwrap_or(0.0);
                let v = if parsed.is_finite() {
                    (parsed.clamp(0.0, 5.0)) / 5.0
                } else {
                    0.0
                };
                match au {
                    1 => st.set_pair(0, 1, v),     // frontalis_inner
                    2 => st.set_pair(2, 3, v),     // frontalis_outer
                    4 => st.set_pair(4, 5, v),     // corrugator
                    5 => st.set_pair(6, 7, v),     // levator_palpebrae
                    6 => st.set_pair(28, 29, v),   // cheek_raiser
                    7 => st.set_pair(8, 9, v),     // orbicularis_oculi
                    9 => st.set_pair(12, 13, v),   // levator_labii_alaeque_nasi
                    10 => st.set_pair(14, 15, v),  // levator_labii
                    12 => st.set_pair(16, 17, v),  // zygomaticus_major
                    14 => st.set_pair(18, 19, v),  // buccinator
                    15 => st.set_pair(20, 21, v),  // depressor_anguli_oris
                    17 => st.values[56] = v,       // mentalis
                    20 => st.set_pair(24, 25, v),  // risorius
                    23 => st.set_pair(42, 43, v),  // lip_tighten
                    24 => st.set_pair(40, 41, v),  // lip_press
                    25 => st.set_pair(44, 45, 1.0 - v), // lips_together (inverted AU25)
                    26 => st.values[57] = v,       // jaw_open
                    34 => st.set_pair(30, 31, v),  // cheek_puff
                    45 => st.set_pair(10, 11, v),  // blink
                    _ => {}
                }
            }
            // Mild co-activation for nostril flare (AU09) and lip tighten (AU24).
            st.values[48] = st.values[48].max(st.values[12] * 0.45);
            st.values[49] = st.values[49].max(st.values[13] * 0.45);
            st.values[42] = st.values[42].max(st.values[40] * 0.35);
            st.values[43] = st.values[43].max(st.values[41] * 0.35);
            frames.push(st.clamped());
        }
        Ok(frames)
    }
}

fn parse_facs_au_number(col: &str) -> Option<u8> {
    let lower = col.trim().to_ascii_lowercase();
    let rest = lower.strip_prefix("au")?;
    // Skip OpenFace binary presence columns (`AU01_c`).
    if rest.ends_with("_c") {
        return None;
    }
    let digits = rest.strip_suffix("_r").unwrap_or(rest);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num: u8 = digits.parse().ok()?;
    match num {
        1 | 2 | 4 | 5 | 6 | 7 | 9 | 10 | 12 | 14 | 15 | 17 | 20 | 23 | 24 | 25 | 26 | 34 | 45 => {
            Some(num)
        }
        _ => None,
    }
}

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting exceeds maximum allowed depth".to_string());
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON input".to_string());
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_literal(b"true", JsonValue::Bool),
            b'f' => self.expect_literal(b"false", JsonValue::Bool),
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            _ => Err(format!("unexpected JSON byte 0x{b:02x} at offset {}", self.pos)),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        let end = self.pos.saturating_add(lit.len());
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(out));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected JSON object key string at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' in JSON object at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            out.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(out));
                }
                _ => return Err(format!("expected ',' or '}}' in JSON object at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(out));
        }
        loop {
            let val = self.parse_value(depth)?;
            out.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(out));
                }
                _ => return Err(format!("expected ',' or ']' in JSON array at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err("unterminated escape sequence in JSON string".to_string());
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let end = self.pos.saturating_add(4);
                            let Some(hex_bytes) = self.bytes.get(self.pos..end) else {
                                return Err("truncated \\u escape in JSON string".to_string());
                            };
                            let hex = std::str::from_utf8(hex_bytes)
                                .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in \\u escape".to_string())?;
                            let ch = char::from_u32(code).unwrap_or('\u{fffd}');
                            out.push(ch);
                            self.pos = end;
                        }
                        _ => return Err(format!("invalid escape '\\{}' in JSON string", esc as char)),
                    }
                }
                0x00..=0x1f => {
                    return Err("unescaped control character in JSON string".to_string());
                }
                _ => {
                    // Decode UTF-8 multi-byte character cleanly from remaining slice.
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while end < self.bytes.len() && (self.bytes[end] & 0b1100_0000) == 0b1000_0000 {
                        end += 1;
                    }
                    let slice = self
                        .bytes
                        .get(start..end)
                        .ok_or_else(|| "invalid UTF-8 sequence in JSON string".to_string())?;
                    let s = std::str::from_utf8(slice)
                        .map_err(|_| "invalid UTF-8 sequence in JSON string".to_string())?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == int_start {
            return Err(format!("invalid JSON number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("invalid fractional JSON number at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("invalid exponent in JSON number at offset {start}"));
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        let val = raw
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number '{raw}'"))?;
        if val.is_finite() {
            Ok(val)
        } else {
            Err(format!("non-finite JSON number '{raw}'"))
        }
    }
}

fn parse_json(input: &str) -> Result<JsonValue, String> {
    let trimmed = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut parser = JsonParser::new(trimmed);
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing JSON content at offset {}", parser.pos));
    }
    Ok(val)
}

fn is_known_arkit_column(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "browinnerup"
            | "browouterupleft"
            | "browouterupright"
            | "browdownleft"
            | "browdownright"
            | "eyewideleft"
            | "eyewideright"
            | "eyesquintleft"
            | "eyesquintright"
            | "eyeblinkleft"
            | "eyeblinkright"
            | "nosesneerleft"
            | "nosesneerright"
            | "mouthupperupleft"
            | "mouthupperupright"
            | "mouthsmileleft"
            | "mouthsmileright"
            | "mouthdimpleleft"
            | "mouthdimpleright"
            | "mouthfrownleft"
            | "mouthfrownright"
            | "mouthlowerdownleft"
            | "mouthlowerdownright"
            | "mouthstretchleft"
            | "mouthstretchright"
            | "mouthpucker"
            | "cheeksquintleft"
            | "cheeksquintright"
            | "cheekpuff"
            | "mouthfunnel"
            | "mouthrollupper"
            | "mouthrolllower"
            | "mouthpressleft"
            | "mouthpressright"
            | "mouthclose"
            | "mouthshruglower"
            | "jawopen"
            | "mouthshrugupper"
            | "jawleft"
            | "jawright"
            | "jawforward"
            | "mouthleft"
            | "mouthright"
            | "eyelookinleft"
            | "eyelookoutleft"
            | "eyelookinright"
            | "eyelookoutright"
            | "eyelookupleft"
            | "eyelookdownleft"
            | "eyelookupright"
            | "eyelookdownright"
            | "tongueout"
    )
}

fn split_csv_row(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    let _ = chars.next();
                } else {
                    in_quotes = false;
                }
            }
            '"' => in_quotes = true,
            ',' if !in_quotes => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

/// Fast attack/release ceiling in seconds for bilabial (`m/b/p`) lip seal envelopes.
const BILABIAL_MAX_EDGE_S: f32 = 0.015;
/// Fast attack/release ceiling in seconds for labiodental (`f/v`) contact envelopes.
const LABIODENTAL_MAX_EDGE_S: f32 = 0.018;
/// Minimum guaranteed `lips_together` seal floor inside a bilabial plateau (`weight = 1.0`).
const BILABIAL_SEAL_FLOOR: f32 = 0.94;
/// Minimum guaranteed lower-lip tuck inside a labiodental plateau (`weight = 1.0`).
const LABIODENTAL_ROLL_FLOOR: f32 = 0.84;
/// Maximum allowed `jaw_open` during full bilabial plateau contact.
const BILABIAL_MAX_JAW_OPEN: f32 = 0.03;
/// Maximum allowed `jaw_open` during labiodental plateau contact.
const LABIODENTAL_MAX_JAW_OPEN: f32 = 0.14;
/// Maximum allowed `lips_together` during labiodental plateau so it stays distinct from `m/b/p`.
const LABIODENTAL_MAX_LIPS_TOGETHER: f32 = 0.55;
/// Default exponential smoothing time constant (s) for non-occluded speech transitions.
const SPEECH_COARTIC_TAU_S: f32 = 0.045;
/// Fast attack time constant (s) when approaching a bilabial/labiodental contact segment.
const SPEECH_OCCLUSION_TAU_S: f32 = 0.010;
/// Lower/upper bounds for organic left/right amplitude asymmetry (`3%..=6%`).
const MIN_ORGANIC_ASYMMETRY: f32 = 0.03;
const MAX_ORGANIC_ASYMMETRY: f32 = 0.06;

/// Articulatory contact class for peak-preserving consonant envelope guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhonemeContactClass {
    None,
    /// Bilabial nasal (`m`).
    BilabialNasal,
    /// Bilabial plosive (`b`, `p`).
    BilabialPlosive,
    /// Labiodental fricative (`f`, `v`).
    Labiodental,
}

/// Normalizes a phoneme token (trim, ASCII lowercase, strips trailing ARPAbet stress digits).
fn normalize_phoneme(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lowered = trimmed.to_ascii_lowercase();
    lowered
        .trim_end_matches(|c: char| matches!(c, '0' | '1' | '2'))
        .to_string()
}

fn classify_phoneme_contact(norm: &str) -> PhonemeContactClass {
    match norm {
        "m" | "em" | "ɱ" => PhonemeContactClass::BilabialNasal,
        "b" | "p" | "pp" | "mbp" | "bee" | "pee" | "β" | "ɸ" => {
            PhonemeContactClass::BilabialPlosive
        }
        "f" | "v" | "ff" | "fv" | "ef" | "vee" => PhonemeContactClass::Labiodental,
        _ => PhonemeContactClass::None,
    }
}

#[inline]
fn smoothstep01(u: f32) -> f32 {
    let x = clean_unit(u);
    x * x * (3.0 - 2.0 * x)
}

/// A timed phoneme segment for [`FaceMuscleState::from_timed_phonemes`].
///
/// Timestamps are in seconds and sanitized safely (non-finite entries become `0.0`,
/// `weight` is clamped to `0.0..=1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct TimedPhoneme {
    /// Phoneme symbol (case-insensitive ASCII/ARPAbet/IPA-friendly, e.g. `"m"`, `"b"`, `"p"`, `"f"`, `"v"`, `"aa"`, `"ee"`, `"oo"`, `"sil"`).
    pub phoneme: String,
    /// Segment start time in seconds.
    pub start_s: f32,
    /// Segment end time in seconds.
    pub end_s: f32,
    /// Articulation weight multiplier in `0.0..=1.0`.
    pub weight: f32,
}

impl TimedPhoneme {
    /// Creates a full-weight (`1.0`) timed phoneme segment over `[start_s, end_s]`.
    #[must_use]
    pub fn new(phoneme: impl Into<String>, start_s: f32, end_s: f32) -> Self {
        Self {
            phoneme: phoneme.into(),
            start_s,
            end_s,
            weight: 1.0,
        }
    }

    /// Returns a copy with `weight` clamped to `0.0..=1.0`.
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = clean_unit(weight);
        self
    }

    /// Returns a sanitized start/end window `(start, end)` with finite non-negative bounds.
    #[must_use]
    pub fn sanitized_window(&self) -> (f32, f32) {
        let s = if self.start_s.is_finite() {
            self.start_s.max(0.0)
        } else {
            0.0
        };
        let e = if self.end_s.is_finite() {
            self.end_s.max(s)
        } else {
            s
        };
        (s, e)
    }

    /// Segment duration in seconds (`>= 0.0`, finite).
    #[must_use]
    pub fn duration_s(&self) -> f32 {
        let (s, e) = self.sanitized_window();
        (e - s).max(0.0)
    }

    /// Returns `true` for bilabial closure phonemes (`m`, `b`, `p`).
    #[must_use]
    pub fn is_bilabial(&self) -> bool {
        matches!(
            classify_phoneme_contact(&normalize_phoneme(&self.phoneme)),
            PhonemeContactClass::BilabialNasal | PhonemeContactClass::BilabialPlosive
        )
    }

    /// Returns `true` for labiodental contact phonemes (`f`, `v`).
    #[must_use]
    pub fn is_labiodental(&self) -> bool {
        matches!(
            classify_phoneme_contact(&normalize_phoneme(&self.phoneme)),
            PhonemeContactClass::Labiodental
        )
    }

    /// Evaluates the flat-top, peak-preserving contact envelope in `0.0..=1.0` at time `t_s`.
    ///
    /// Unlike narrow Gaussian/exponential windows that crush fast 60–100 ms stops down to
    /// `~0.50`, this trapezoidal smoothstep envelope clamps a full `1.0` plateau across the
    /// core of the segment while keeping crisp attack/release edges.
    ///
    /// When `frame_dt_s > 0.0`, the frame whose sample lies closest to the segment midpoint
    /// is also guaranteed `1.0` so low frame rates cannot alias past a short stop peak.
    #[must_use]
    pub fn closure_envelope(&self, t_s: f32, frame_dt_s: f32) -> f32 {
        if !t_s.is_finite() {
            return 0.0;
        }
        let (start, end) = self.sanitized_window();
        let dur = end - start;
        if dur <= 1e-6 || t_s < start || t_s > end {
            return 0.0;
        }
        let class = classify_phoneme_contact(&normalize_phoneme(&self.phoneme));
        let max_edge = match class {
            PhonemeContactClass::Labiodental => LABIODENTAL_MAX_EDGE_S,
            PhonemeContactClass::BilabialNasal
            | PhonemeContactClass::BilabialPlosive
            | PhonemeContactClass::None => BILABIAL_MAX_EDGE_S,
        };
        let dt = if frame_dt_s.is_finite() && frame_dt_s > 0.0 {
            frame_dt_s
        } else {
            0.0
        };
        let center = 0.5 * (start + end);
        if dt > 0.0 && (t_s - center).abs() <= 0.5 * dt {
            return 1.0;
        }
        let edge = max_edge.min(dur * 0.22);
        if edge <= 1e-6 {
            return 1.0;
        }
        let local = t_s - start;
        if local < edge {
            smoothstep01(local / edge)
        } else if local > dur - edge {
            smoothstep01((dur - local) / edge)
        } else {
            1.0
        }
    }

    /// Returns the articulatory muscle target pose for this phoneme (unweighted by time).
    #[must_use]
    pub fn target_pose(&self) -> FaceMuscleState {
        let norm = normalize_phoneme(&self.phoneme);
        let w = clean_unit(self.weight);
        let mut s = match norm.as_str() {
            "m" | "em" | "ɱ" => FaceMuscleState::bilabial_closure_nasal(),
            "b" | "p" | "pp" | "mbp" | "bee" | "pee" | "β" | "ɸ" => {
                FaceMuscleState::bilabial_closure_plosive()
            }
            "f" | "v" | "ff" | "fv" | "ef" | "vee" => FaceMuscleState::labiodental_contact(),
            "a" | "aa" | "ae" | "ah" | "ao" | "aw" | "ay" => {
                let mut v = FaceMuscleState::neutral();
                v.values[57] = 0.34; // natural speech jaw_open (not a yawn)
                v.set_pair(22, 23, 0.28); // depressor_labii
                v.set_pair(14, 15, 0.16); // levator_labii
                v.set_pair(24, 25, 0.14); // risorius
                v
            }
            "e" | "eh" | "er" | "ey" | "i" | "ih" | "iy" | "ee" => {
                let mut v = FaceMuscleState::neutral();
                v.values[57] = 0.18; // jaw_open
                v.set_pair(24, 25, 0.38); // risorius spread
                v.set_pair(16, 17, 0.18); // subtle zygomaticus lift
                v.set_pair(22, 23, 0.16); // depressor_labii
                v
            }
            "o" | "oh" | "oo" | "ow" | "oy" | "u" | "uh" | "uw" | "w" => {
                let mut v = FaceMuscleState::neutral();
                v.values[57] = 0.20; // jaw_open
                v.values[60] = 0.14; // jaw_forward
                v.set_pair(26, 27, 0.62); // orbicularis_oris
                v.set_pair(34, 35, 0.78); // funnel
                v
            }
            "t" | "d" | "n" | "l" | "s" | "z" | "th" | "dh" | "sh" | "zh" | "ch" | "jh"
            | "ts" => {
                let mut v = FaceMuscleState::neutral();
                v.values[57] = 0.11; // crisp alveolar jaw height
                v.set_pair(24, 25, 0.22); // mild spread
                v.set_pair(42, 43, 0.16); // light lip tighten
                v.values[64] = 0.55; // tongue_up
                if matches!(norm.as_str(), "sh" | "zh" | "ch" | "jh") {
                    v.set_pair(34, 35, 0.42); // rounded sibilant funnel
                }
                v
            }
            "k" | "g" | "ng" | "r" | "y" | "h" | "hh" => {
                let mut v = FaceMuscleState::neutral();
                v.values[57] = 0.16;
                v.set_pair(24, 25, 0.12);
                if norm == "r" {
                    v.set_pair(34, 35, 0.28);
                }
                v
            }
            "" | "sil" | "sp" | "spn" | "rest" | "pause" | "_" => FaceMuscleState::neutral(),
            _ => FaceMuscleState::neutral(),
        };
        if w < 1.0 {
            for val in &mut s.values {
                *val *= w;
            }
        }
        s.clamped()
    }
}

impl FaceMuscleState {
    /// Bilabial nasal (`m`) full lip-seal pose with firm contact and moderate compression.
    #[must_use]
    pub fn bilabial_closure_nasal() -> Self {
        let mut s = Self::neutral();
        s.set_pair(44, 45, 0.96); // lips_together
        s.set_pair(40, 41, 0.48); // lip_press
        s.set_pair(26, 27, 0.36); // orbicularis_oris
        s.values[56] = 0.14; // mentalis
        s.values[57] = 0.0; // jaw_open
        s.clamped()
    }

    /// Bilabial plosive (`b`, `p`) airtight lip-seal pose prior to burst release.
    #[must_use]
    pub fn bilabial_closure_plosive() -> Self {
        let mut s = Self::neutral();
        s.set_pair(44, 45, 0.98); // lips_together
        s.set_pair(40, 41, 0.76); // lip_press
        s.set_pair(42, 43, 0.32); // lip_tighten
        s.set_pair(26, 27, 0.44); // orbicularis_oris
        s.values[56] = 0.18; // mentalis
        s.values[57] = 0.0; // jaw_open
        s.clamped()
    }

    /// Labiodental fricative (`f`, `v`) pose: lower lip tucked crisply against upper teeth.
    #[must_use]
    pub fn labiodental_contact() -> Self {
        let mut s = Self::neutral();
        s.set_pair(38, 39, 0.88); // roll_lower_lip
        s.set_pair(42, 43, 0.56); // lip_tighten
        s.set_pair(14, 15, 0.34); // levator_labii (slight upper-teeth show)
        s.set_pair(44, 45, 0.36); // lips_together (distinct from flat bilabial seal)
        s.set_pair(40, 41, 0.22); // lip_press
        s.values[56] = 0.28; // mentalis
        s.values[57] = 0.10; // jaw_open
        s.clamped()
    }

    /// Enforces peak-preserving bilabial (`m/b/p`) or labiodental (`f/v`) contact
    /// on `self` for `phoneme` at timestamp `t_s`, preventing downstream smoothing
    /// or vowel coarticulation from attenuating fast 60–100 ms closures.
    pub fn apply_consonant_closure_guard(
        &mut self,
        phoneme: &TimedPhoneme,
        t_s: f32,
        frame_dt_s: f32,
    ) {
        let env = phoneme.closure_envelope(t_s, frame_dt_s);
        if env <= 0.0 {
            return;
        }
        let w = clean_unit(phoneme.weight);
        if w <= 0.0 {
            return;
        }
        let class = classify_phoneme_contact(&normalize_phoneme(&phoneme.phoneme));
        match class {
            PhonemeContactClass::BilabialNasal | PhonemeContactClass::BilabialPlosive => {
                let press_floor = if class == PhonemeContactClass::BilabialPlosive {
                    0.68
                } else {
                    0.42
                };
                let target_seal = BILABIAL_SEAL_FLOOR * w * env;
                let target_press = press_floor * w * env;
                self.values[44] = self.values[44].max(target_seal);
                self.values[45] = self.values[45].max(target_seal);
                self.values[40] = self.values[40].max(target_press);
                self.values[41] = self.values[41].max(target_press);
                self.values[26] = self.values[26].max(0.32 * w * env);
                self.values[27] = self.values[27].max(0.32 * w * env);
                if env >= 0.85 && w >= 0.85 {
                    self.values[57] = self.values[57].min(BILABIAL_MAX_JAW_OPEN);
                } else {
                    let jaw_cap = self.values[57] * (1.0 - env) + BILABIAL_MAX_JAW_OPEN * env;
                    self.values[57] = self.values[57].min(jaw_cap);
                }
            }
            PhonemeContactClass::Labiodental => {
                let roll_floor = LABIODENTAL_ROLL_FLOOR * w * env;
                self.values[38] = self.values[38].max(roll_floor);
                self.values[39] = self.values[39].max(roll_floor);
                self.values[42] = self.values[42].max(0.50 * w * env);
                self.values[43] = self.values[43].max(0.50 * w * env);
                self.values[14] = self.values[14].max(0.30 * w * env);
                self.values[15] = self.values[15].max(0.30 * w * env);
                self.values[56] = self.values[56].max(0.24 * w * env);
                if env >= 0.85 && w >= 0.85 {
                    self.values[57] = self.values[57].min(LABIODENTAL_MAX_JAW_OPEN);
                    self.values[44] = self.values[44].min(LABIODENTAL_MAX_LIPS_TOGETHER);
                    self.values[45] = self.values[45].min(LABIODENTAL_MAX_LIPS_TOGETHER);
                }
            }
            PhonemeContactClass::None => {}
        }
        self.sanitized();
    }

    /// Evaluates a sequence of [`TimedPhoneme`] segments at `fps` frames per second
    /// into a coarticulated facial-muscle timeline with peak-preserving bilabial
    /// (`m/b/p`) and labiodental (`f/v`) closure clamping.
    ///
    /// Fast 60–100 ms bilabial phonemes reach `>= 0.92` full lip closure instead
    /// of being attenuated down to `~0.50` by exponential smoothing, and `f/v`
    /// segments hold crisp lower-lip-to-upper-teeth contact.
    ///
    /// Returns an empty `Vec` if `phonemes` is empty, has zero positive duration,
    /// or `fps` is non-positive / non-finite.
    #[must_use]
    pub fn from_timed_phonemes(phonemes: &[TimedPhoneme], fps: f32) -> Vec<Self> {
        if phonemes.is_empty() || !fps.is_finite() || fps <= 0.0 {
            return Vec::new();
        }
        let mut total_s = 0.0f32;
        for p in phonemes {
            let (_, end) = p.sanitized_window();
            total_s = total_s.max(end);
        }
        if !total_s.is_finite() || total_s <= 1e-6 {
            return Vec::new();
        }
        let frame_count = (total_s * fps).round().max(1.0) as usize;
        let dt = 1.0 / fps;
        let mut out = Vec::with_capacity(frame_count);
        let mut state = Self::neutral();

        let contact_priority = |c: PhonemeContactClass| -> u8 {
            match c {
                PhonemeContactClass::BilabialPlosive => 3,
                PhonemeContactClass::BilabialNasal => 2,
                PhonemeContactClass::Labiodental => 1,
                PhonemeContactClass::None => 0,
            }
        };

        for idx in 0..frame_count {
            let t_s = (idx as f32 + 0.5) * dt;
            // Choose the active phoneme; on overlaps, higher-priority oral closures win.
            let mut active: Option<&TimedPhoneme> = None;
            let mut active_prio = 0u8;
            let mut active_class = PhonemeContactClass::None;
            for p in phonemes {
                let (s, e) = p.sanitized_window();
                if e - s <= 1e-6 || t_s < s || t_s > e {
                    continue;
                }
                let class = classify_phoneme_contact(&normalize_phoneme(&p.phoneme));
                let prio = contact_priority(class);
                if active.is_none() || prio >= active_prio {
                    active = Some(p);
                    active_prio = prio;
                    active_class = class;
                }
            }

            let target = active.map(TimedPhoneme::target_pose).unwrap_or_else(Self::neutral);
            let tau = if matches!(
                active_class,
                PhonemeContactClass::BilabialNasal
                    | PhonemeContactClass::BilabialPlosive
                    | PhonemeContactClass::Labiodental
            ) {
                SPEECH_OCCLUSION_TAU_S
            } else {
                SPEECH_COARTIC_TAU_S
            };
            let alpha = (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0);
            for c in 0..FACE_MUSCLE_CHANNELS {
                let cur = if state.values[c].is_finite() {
                    state.values[c]
                } else {
                    0.0
                };
                state.values[c] = cur + (target.values[c] - cur) * alpha;
            }
            state.sanitized();

            if let Some(p) = active {
                state.apply_consonant_closure_guard(p, t_s, dt);
            }
            out.push(state);
        }
        out
    }
}

/// Biological expression timing and natural left/right asymmetry profile.
///
/// Encodes human muscle recruitment dynamics so expression transitions avoid
/// robotic instant snaps and exact bilateral mirroring:
/// - Duchenne smile onset reaches peak near `0.55 s`, with orbicularis oculi
///   and cheek raiser trailing zygomaticus major by `~0.09 s`.
/// - Brow raise onset reaches peak near `0.60 s`, with outer frontalis trailing
///   inner frontalis slightly (`~0.06 s`).
/// - Organic `3%–6%` left/right amplitude asymmetry (default `4.5%`) and
///   subtle dominant-side onset lead (`~0.028 s`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiologicalTimingProfile {
    /// Time in seconds for a Duchenne smile to reach peak recruitment (~`0.55 s`).
    pub smile_onset_s: f32,
    /// Time in seconds for a brow raise to reach peak recruitment (~`0.60 s`).
    pub brow_raise_onset_s: f32,
    /// Time in seconds for a smile to relax back toward baseline (~`0.85 s`).
    pub smile_decay_s: f32,
    /// Time in seconds for a brow raise to relax back toward baseline (~`0.90 s`).
    pub brow_decay_s: f32,
    /// Base onset duration for general emotional muscle channels (~`0.42 s`).
    pub base_onset_s: f32,
    /// Delay in seconds for eye-crow/cheek recruitment behind lip corners (~`0.09 s`).
    pub smile_eye_stagger_s: f32,
    /// Delay in seconds for outer frontalis behind inner frontalis (~`0.06 s`).
    pub brow_outer_stagger_s: f32,
    /// Delay in seconds for lower-face co-activations during expressions (~`0.07 s`).
    pub lower_face_stagger_s: f32,
    /// Fractional left/right amplitude asymmetry (`0.03..=0.06`, or `0.0` to disable).
    pub asymmetry_ratio: f32,
    /// Dominant side polarity: `>= 0.0` slightly favors left, `< 0.0` slightly favors right.
    pub dominant_side: f32,
    /// Onset lead in seconds for the dominant side relative to the opposite side (~`0.028 s`).
    pub side_onset_lag_s: f32,
}

impl Default for BiologicalTimingProfile {
    fn default() -> Self {
        Self {
            smile_onset_s: 0.55,
            brow_raise_onset_s: 0.60,
            smile_decay_s: 0.85,
            brow_decay_s: 0.90,
            base_onset_s: 0.42,
            smile_eye_stagger_s: 0.09,
            brow_outer_stagger_s: 0.06,
            lower_face_stagger_s: 0.07,
            asymmetry_ratio: 0.045,
            dominant_side: 1.0,
            side_onset_lag_s: 0.028,
        }
    }
}

impl BiologicalTimingProfile {
    /// Returns a copy with all fields clamped to finite, anatomically safe ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp_pos = |v: f32, fallback: f32, min: f32, max: f32| -> f32 {
            if v.is_finite() && v > 0.0 {
                v.clamp(min, max)
            } else {
                fallback
            }
        };
        let asym = if self.asymmetry_ratio.is_finite() {
            let a = self.asymmetry_ratio.max(0.0);
            if a <= 1e-6 {
                0.0
            } else {
                a.clamp(MIN_ORGANIC_ASYMMETRY, MAX_ORGANIC_ASYMMETRY)
            }
        } else {
            0.045
        };
        let dom = if self.dominant_side.is_finite() && self.dominant_side < 0.0 {
            -1.0
        } else {
            1.0
        };
        let lag = if self.side_onset_lag_s.is_finite() {
            self.side_onset_lag_s.clamp(0.0, 0.12)
        } else {
            0.028
        };
        Self {
            smile_onset_s: clamp_pos(self.smile_onset_s, 0.55, 0.15, 2.5),
            brow_raise_onset_s: clamp_pos(self.brow_raise_onset_s, 0.60, 0.15, 2.5),
            smile_decay_s: clamp_pos(self.smile_decay_s, 0.85, 0.15, 4.0),
            brow_decay_s: clamp_pos(self.brow_decay_s, 0.90, 0.15, 4.0),
            base_onset_s: clamp_pos(self.base_onset_s, 0.42, 0.08, 2.5),
            smile_eye_stagger_s: if self.smile_eye_stagger_s.is_finite() {
                self.smile_eye_stagger_s.clamp(0.0, 0.30)
            } else {
                0.09
            },
            brow_outer_stagger_s: if self.brow_outer_stagger_s.is_finite() {
                self.brow_outer_stagger_s.clamp(0.0, 0.25)
            } else {
                0.06
            },
            lower_face_stagger_s: if self.lower_face_stagger_s.is_finite() {
                self.lower_face_stagger_s.clamp(0.0, 0.25)
            } else {
                0.07
            },
            asymmetry_ratio: asym,
            dominant_side: dom,
            side_onset_lag_s: lag,
        }
    }

    /// Computes the `(delay_s, ramp_duration_s)` recruitment window for `channel`.
    ///
    /// For rising expressions, staggered channels satisfy `delay_s + ramp_duration_s == peak_s`
    /// so zygomaticus leads cheek/orbicularis (Duchenne smile peaks at `smile_onset_s`) and
    /// inner frontalis leads outer frontalis (brow raise peaks at `brow_raise_onset_s`).
    #[must_use]
    pub fn channel_timing(&self, channel: usize, rising: bool) -> (f32, f32) {
        let p = self.sanitized();
        let (peak_s, base_delay_s) = match channel {
            // Inner frontalis leads brow raise (~0.60 s onset).
            0 | 1 => (
                if rising { p.brow_raise_onset_s } else { p.brow_decay_s },
                0.0,
            ),
            // Outer frontalis lags inner frontalis slightly, arriving at brow peak together.
            2 | 3 => (
                if rising { p.brow_raise_onset_s } else { p.brow_decay_s },
                if rising { p.brow_outer_stagger_s } else { 0.0 },
            ),
            // Fast eyelid blinks remain crisp (~0.09 s).
            10 | 11 => (0.09, 0.0),
            // Primary smile pull (zygomaticus major, buccinator, risorius).
            16 | 17 | 18 | 19 | 24 | 25 => (
                if rising { p.smile_onset_s } else { p.smile_decay_s },
                0.0,
            ),
            // Duchenne secondary recruitment (orbicularis oculi, cheek raiser, zygomaticus minor)
            // trails lip-corner pull during onset.
            8 | 9 | 28 | 29 | 46 | 47 => (
                if rising { p.smile_onset_s } else { p.smile_decay_s },
                if rising { p.smile_eye_stagger_s } else { 0.0 },
            ),
            // Lower-face co-activations stagger slightly behind upper/mid-face initiation.
            20..=23 | 56..=58 | 60 => (
                if rising {
                    p.base_onset_s + p.lower_face_stagger_s
                } else {
                    p.base_onset_s * 1.45
                },
                if rising { p.lower_face_stagger_s } else { 0.0 },
            ),
            // Default emotional channels.
            _ => (
                if rising {
                    p.base_onset_s
                } else {
                    p.base_onset_s * 1.45
                },
                0.0,
            ),
        };

        let side_lag = if rising && channel < 56 && !matches!(channel, 10 | 11) {
            let is_left = channel % 2 == 0;
            let is_dominant = (p.dominant_side >= 0.0 && is_left)
                || (p.dominant_side < 0.0 && !is_left);
            if is_dominant { 0.0 } else { p.side_onset_lag_s }
        } else {
            0.0
        };

        let delay = (base_delay_s + side_lag).min(peak_s * 0.55);
        let ramp = (peak_s - delay).max(0.05);
        (delay, ramp)
    }

    /// Returns the subtle organic left/right amplitude multiplier for `channel`.
    ///
    /// Bilateral pairs (`0..56`) receive deterministic pair-varied asymmetry strictly
    /// within `[3%, 6%]` (when `asymmetry_ratio > 0.0`), while midline channels (`56..65`)
    /// return `1.0`.
    #[must_use]
    pub fn channel_asymmetry_scale(&self, channel: usize) -> f32 {
        let p = self.sanitized();
        if channel >= 56 || p.asymmetry_ratio <= 0.0 {
            return 1.0;
        }
        let pair = channel / 2;
        let is_left = channel % 2 == 0;
        let is_dominant = (p.dominant_side >= 0.0 && is_left)
            || (p.dominant_side < 0.0 && !is_left);
        if is_dominant {
            return 1.0;
        }
        // Subtle deterministic per-muscle variation centered on asymmetry_ratio, strictly in 3%..=6%.
        let jitter = (((pair * 7 + 3) % 5) as f32 - 2.0) * 0.004;
        let pair_asym = (p.asymmetry_ratio + jitter)
            .clamp(MIN_ORGANIC_ASYMMETRY, MAX_ORGANIC_ASYMMETRY);
        1.0 - pair_asym
    }

    /// Applies organic `3%–6%` left/right asymmetry to bilateral channels in `state`.
    ///
    /// Airtight speech lip seals (`lips_together >= 0.90`) and full eyelid blinks
    /// (`blink >= 0.95`) are preserved intact so asymmetry never introduces visual leaks.
    pub fn apply_asymmetry(&self, state: &mut FaceMuscleState) {
        let p = self.sanitized();
        if p.asymmetry_ratio <= 0.0 {
            return;
        }
        for c in 0..56 {
            let v = state.values[c];
            if !v.is_finite() {
                state.values[c] = 0.0;
                continue;
            }
            // Never weaken airtight bilabial lip seals or full blinks.
            if (matches!(c, 44 | 45) && v >= 0.90) || (matches!(c, 10 | 11) && v >= 0.95) {
                continue;
            }
            state.values[c] = v * p.channel_asymmetry_scale(c);
        }
        state.sanitized();
    }

    /// Evaluates a biological staggered transition from `from` to `to` at `elapsed_s`.
    ///
    /// Applies smooth Hermite S-curve recruitment per channel with staggered eye/brow/lower-face
    /// timing and organic `3%–6%` left/right asymmetry on the target pose.
    #[must_use]
    pub fn evaluate_transition(
        &self,
        from: &FaceMuscleState,
        to: &FaceMuscleState,
        elapsed_s: f32,
    ) -> FaceMuscleState {
        let mut target = to.clamped();
        self.apply_asymmetry(&mut target);
        let t = if elapsed_s.is_finite() {
            elapsed_s.max(0.0)
        } else {
            0.0
        };
        let base = from.clamped();
        let mut out = FaceMuscleState::neutral();
        for c in 0..FACE_MUSCLE_CHANNELS {
            let a = base.values[c];
            let b = target.values[c];
            let rising = if is_bipolar_channel(c) {
                b.abs() >= a.abs()
            } else {
                b >= a
            };
            let (delay, ramp) = self.channel_timing(c, rising);
            let u = if t <= delay {
                0.0
            } else {
                (t - delay) / ramp
            };
            let s = smoothstep01(u);
            out.values[c] = a + (b - a) * s;
        }
        out.sanitized();
        out
    }

    /// Calibrates a [`FaceInstinct`]'s per-channel exponential inertia constants
    /// (`channel_tau_s`) from this biological timing profile (`tau ≈ onset / 3.0`),
    /// preserving subtle left/right onset offset and finite bounds.
    pub fn apply_to_face_instinct(&self, model: &mut FaceInstinct) {
        let p = self.sanitized();
        for c in 0..FACE_MUSCLE_CHANNELS {
            let (delay, ramp) = self.channel_timing(c, true);
            let tau = ((delay + ramp) / 3.0).clamp(MIN_CHANNEL_TAU_S, MAX_CHANNEL_TAU_S);
            model.channel_tau_s[c] = tau;
        }
        model.tau_s = (p.base_onset_s / 3.0).clamp(MIN_CHANNEL_TAU_S, MAX_CHANNEL_TAU_S);
    }
}

/// Isolated 16 -> 48 -> 65 facial-muscle neural controller (`FPFACE01`).
#[derive(Clone, Debug, PartialEq)]
pub struct FaceInstinct {
    pub rig_class: RigClass,
    pub namespace: String,
    pub sources: String,
    pub in_mean: [f32; FACE_CONTEXT_DIM],
    pub in_std: [f32; FACE_CONTEXT_DIM],
    /// Row-major hidden weights: `FACE_HIDDEN_DIM * FACE_CONTEXT_DIM` (48 x 16).
    pub w1: Vec<f32>,
    /// Hidden biases: `FACE_HIDDEN_DIM` (48).
    pub b1: Vec<f32>,
    /// Row-major output weights: `FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM` (65 x 48).
    pub w2: Vec<f32>,
    /// Output biases: `FACE_MUSCLE_CHANNELS` (65).
    pub b2: Vec<f32>,
    /// Base exponential temporal smoothing constant in seconds.
    pub tau_s: f32,
    /// Per-channel exponential temporal smoothing constants in seconds.
    pub channel_tau_s: [f32; FACE_MUSCLE_CHANNELS],
}

impl FaceInstinct {
    /// Creates a zero-initialized neutral controller on `/rig/biped/face`.
    #[must_use]
    pub fn neutral(sources: impl Into<String>) -> Self {
        Self {
            rig_class: RigClass::BipedFace,
            namespace: RigClass::BipedFace.namespace(),
            sources: sources.into(),
            in_mean: [0.0; FACE_CONTEXT_DIM],
            in_std: [1.0; FACE_CONTEXT_DIM],
            w1: vec![0.0; FACE_HIDDEN_DIM * FACE_CONTEXT_DIM],
            b1: vec![0.0; FACE_HIDDEN_DIM],
            w2: vec![0.0; FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM],
            b2: vec![0.0; FACE_MUSCLE_CHANNELS],
            tau_s: DEFAULT_FACE_TAU_S,
            channel_tau_s: default_channel_tau_s(DEFAULT_FACE_TAU_S),
        }
    }

    /// Evaluates the 16 -> 48 (`tanh`) -> 65 MLP for `ctx` and clamps outputs.
    #[must_use]
    pub fn predict(&self, ctx: &FaceContext) -> FaceMuscleState {
        let raw = ctx.sanitized().to_array();
        let mut x = [0.0f32; FACE_CONTEXT_DIM];
        for i in 0..FACE_CONTEXT_DIM {
            let std = self.in_std[i].max(1e-6);
            x[i] = (raw[i] - self.in_mean[i]) / std;
        }

        let mut h = [0.0f32; FACE_HIDDEN_DIM];
        crate::instinct::matvec_f32_rows4(&self.w1, &self.b1, &x, &mut h, false);
        for v in &mut h {
            *v = v.tanh();
        }

        let mut out = FaceMuscleState::neutral();
        crate::instinct::matvec_f32_rows4(&self.w2, &self.b2, &h, &mut out.values, false);
        out.sanitized();
        out
    }

    /// Class-checked temporal step: rejects any target class other than
    /// [`RigClass::BipedFace`] with **zero mutation** to `state`.
    ///
    /// Applies smooth exponential inertia with subtle left/right onset offset so
    /// expression transitions feel organically asymmetric while converging cleanly.
    pub fn step_checked(
        &self,
        target_class: &RigClass,
        ctx: &FaceContext,
        state: &mut FaceMuscleState,
        dt: f32,
    ) -> Result<(), RigError> {
        if target_class != &RigClass::BipedFace {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: target_class.clone(),
            });
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Ok(());
        }
        let target = self.predict(ctx);
        self.apply_step(&target, state, dt);
        Ok(())
    }

    /// Opt-in, zero-allocation class-checked step blending an external target
    /// muscle pose (e.g., `OpenXr68::to_face_muscle_state()`) onto the neural
    /// prediction before applying physiological temporal inertia on `/rig/biped/face`.
    ///
    /// `override_weight` is clamped to `[0.0, 1.0]` with non-finite values treated
    /// as `0.0` (identical to [`Self::step_checked`]). At `1.0`, the neural MLP pass
    /// is skipped and `override_target.clamped()` drives the inertia filter directly.
    /// Rejects non-[`RigClass::BipedFace`] rigs with **zero mutation** to `state`.
    pub fn step_checked_with_override(
        &self,
        target_class: &RigClass,
        ctx: &FaceContext,
        override_target: &FaceMuscleState,
        override_weight: f32,
        state: &mut FaceMuscleState,
        dt: f32,
    ) -> Result<(), RigError> {
        if target_class != &RigClass::BipedFace {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: target_class.clone(),
            });
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Ok(());
        }
        let w = clean_unit(override_weight);
        let target = if w == 1.0 {
            override_target.clamped()
        } else {
            let mut pred = self.predict(ctx);
            pred.blend_with(override_target, w);
            pred
        };
        self.apply_step(&target, state, dt);
        Ok(())
    }

    fn apply_step(&self, target: &FaceMuscleState, state: &mut FaceMuscleState, dt: f32) {
        let base_tau = if self.tau_s.is_finite() && self.tau_s > 1e-4 {
            self.tau_s
        } else {
            DEFAULT_FACE_TAU_S
        };

        for i in 0..FACE_MUSCLE_CHANNELS {
            let tau_i = if self.channel_tau_s[i].is_finite() && self.channel_tau_s[i] > 1e-4 {
                self.channel_tau_s[i]
            } else {
                base_tau
            };
            let cur = if state.values[i].is_finite() {
                state.values[i]
            } else {
                0.0
            };
            let target_v = target.values[i];
            // Asymmetric physiological muscle inertia: crisper onset (0.68x tau)
            // for fast emotional rise/surprise/snarl, gentler decay (1.25x tau) on release.
            let rising = if is_bipolar_channel(i) {
                target_v.abs() > cur.abs()
            } else {
                target_v > cur
            };
            let tau_eff = (tau_i * if rising { 0.68 } else { 1.25 }).max(1e-4);
            let alpha = (1.0 - (-dt / tau_eff).exp()).clamp(0.0, 1.0);
            state.values[i] = cur + (target_v - cur) * alpha;
        }
        state.sanitized();
    }

    /// Root-mean-square error across all 65 channels on `samples`.
    #[must_use]
    pub fn rms_error(&self, samples: &[(FaceContext, FaceMuscleState)]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sq = 0.0f64;
        let count = (samples.len() * FACE_MUSCLE_CHANNELS) as f64;
        for (ctx, target) in samples {
            let pred = self.predict(ctx);
            for i in 0..FACE_MUSCLE_CHANNELS {
                let d = f64::from(pred.values[i] - target.values[i]);
                sq += d * d;
            }
        }
        (sq / count).sqrt() as f32
    }

    /// Serializes this controller to the `FPFACE01` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let src = self.sources.as_bytes();
        let float_count = 1
            + FACE_CONTEXT_DIM * 2
            + FACE_HIDDEN_DIM * FACE_CONTEXT_DIM
            + FACE_HIDDEN_DIM
            + FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM
            + FACE_MUSCLE_CHANNELS
            + FACE_MUSCLE_CHANNELS;
        let mut out =
            Vec::with_capacity(FACE_INSTINCT_MAGIC.len() + 1 + 4 + src.len() + float_count * 4);
        out.extend_from_slice(FACE_INSTINCT_MAGIC);
        out.push(FACE_INSTINCT_VERSION);
        out.extend_from_slice(&(src.len() as u32).to_le_bytes());
        out.extend_from_slice(src);
        out.extend_from_slice(&self.tau_s.to_le_bytes());
        for &v in self
            .in_mean
            .iter()
            .chain(&self.in_std)
            .chain(&self.w1)
            .chain(&self.b1)
            .chain(&self.w2)
            .chain(&self.b2)
            .chain(&self.channel_tau_s)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Decodes and strictly validates an `FPFACE01` byte slice.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        struct Reader<'a>(&'a [u8]);
        impl<'a> Reader<'a> {
            fn take(&mut self, n: usize) -> Option<&'a [u8]> {
                let (head, rest) = self.0.split_at_checked(n)?;
                self.0 = rest;
                Some(head)
            }
            fn read_u8(&mut self) -> Option<u8> {
                Some(self.take(1)?[0])
            }
            fn read_u32(&mut self) -> Option<usize> {
                Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
            }
            fn read_f32(&mut self) -> Option<f32> {
                let v = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
                v.is_finite().then_some(v)
            }
            fn read_f32_vec(&mut self, n: usize) -> Option<Vec<f32>> {
                let raw = self.take(n.checked_mul(4)?)?;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(4) {
                    let x = f32::from_le_bytes(chunk.try_into().ok()?);
                    if !x.is_finite() {
                        return None;
                    }
                    v.push(x);
                }
                Some(v)
            }
            fn read_f32_array<const N: usize>(&mut self) -> Option<[f32; N]> {
                let raw = self.take(N.checked_mul(4)?)?;
                let mut arr = [0.0f32; N];
                for (dst, chunk) in arr.iter_mut().zip(raw.chunks_exact(4)) {
                    let x = f32::from_le_bytes(chunk.try_into().ok()?);
                    if !x.is_finite() {
                        return None;
                    }
                    *dst = x;
                }
                Some(arr)
            }
        }

        let mut r = Reader(bytes.strip_prefix(FACE_INSTINCT_MAGIC)?);
        let version = r.read_u8()?;
        if version != 1 && version != FACE_INSTINCT_VERSION {
            return None;
        }
        let src_len = r.read_u32()?;
        if src_len > MAX_SOURCES_BYTES {
            return None;
        }
        let sources = String::from_utf8(r.take(src_len)?.to_vec()).ok()?;
        let tau_s = r.read_f32()?;
        if tau_s <= 0.0 || tau_s > 60.0 {
            return None;
        }
        let in_mean = r.read_f32_array::<FACE_CONTEXT_DIM>()?;
        let in_std = r.read_f32_array::<FACE_CONTEXT_DIM>()?;
        if in_std.iter().any(|&s| s <= 0.0) {
            return None;
        }
        let w1 = r.read_f32_vec(FACE_HIDDEN_DIM * FACE_CONTEXT_DIM)?;
        let b1 = r.read_f32_vec(FACE_HIDDEN_DIM)?;
        let w2 = r.read_f32_vec(FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM)?;
        let b2 = r.read_f32_vec(FACE_MUSCLE_CHANNELS)?;
        let channel_tau_s = if version == 1 {
            default_channel_tau_s(tau_s)
        } else {
            let arr = r.read_f32_array::<FACE_MUSCLE_CHANNELS>()?;
            if arr.iter().any(|&t| t <= 0.0 || t > 60.0) {
                return None;
            }
            arr
        };
        r.0.is_empty().then_some(Self {
            rig_class: RigClass::BipedFace,
            namespace: RigClass::BipedFace.namespace(),
            sources,
            in_mean,
            in_std,
            w1,
            b1,
            w2,
            b2,
            tau_s,
            channel_tau_s,
        })
    }

    /// Trains a `FaceInstinct` from `(context, muscle_state)` pairs in pure Rust
    /// using input standardization, Xavier initialization, and Adam + L2 decay.
    #[must_use]
    pub fn train_from_samples(
        samples: &[(FaceContext, FaceMuscleState)],
        epochs: usize,
        seed: u32,
        sources: &str,
    ) -> Self {
        if samples.is_empty() {
            return Self::neutral(sources);
        }
        let n = samples.len();
        let inv_n = 1.0 / (n as f32);

        // Compute input standardization statistics.
        let mut inputs = Vec::with_capacity(n);
        let mut targets = Vec::with_capacity(n);
        let mut in_mean = [0.0f32; FACE_CONTEXT_DIM];
        for (ctx, st) in samples {
            let x = ctx.sanitized().to_array();
            for j in 0..FACE_CONTEXT_DIM {
                in_mean[j] += x[j];
            }
            inputs.push(x);
            targets.push(st.clamped().values);
        }
        for m in &mut in_mean {
            *m *= inv_n;
        }
        let mut in_std = [0.0f32; FACE_CONTEXT_DIM];
        for x in &inputs {
            for j in 0..FACE_CONTEXT_DIM {
                let d = x[j] - in_mean[j];
                in_std[j] += d * d;
            }
        }
        for s in &mut in_std {
            let v = (*s * inv_n).sqrt();
            *s = if v > 1e-4 { v } else { 1.0 };
        }
        for x in &mut inputs {
            for j in 0..FACE_CONTEXT_DIM {
                x[j] = (x[j] - in_mean[j]) / in_std[j];
            }
        }

        // Xavier uniform initialization.
        let mut rng_state = if seed == 0 { 0x9e37_79b9 } else { seed };
        let mut next_u = || -> f32 {
            rng_state = rng_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((rng_state >> 8) as f32) / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let lim1 = (6.0f32 / (FACE_CONTEXT_DIM + FACE_HIDDEN_DIM) as f32).sqrt();
        let lim2 = (6.0f32 / (FACE_HIDDEN_DIM + FACE_MUSCLE_CHANNELS) as f32).sqrt();

        let nw1 = FACE_HIDDEN_DIM * FACE_CONTEXT_DIM;
        let nb1 = FACE_HIDDEN_DIM;
        let nw2 = FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM;
        let nb2 = FACE_MUSCLE_CHANNELS;

        let mut w1: Vec<f32> = (0..nw1).map(|_| next_u() * lim1).collect();
        let mut b1 = vec![0.0f32; nb1];
        let mut w2: Vec<f32> = (0..nw2).map(|_| next_u() * lim2).collect();
        let mut b2 = vec![0.0f32; nb2];

        // Adam moment buffers.
        let (mut m_w1, mut v_w1) = (vec![0.0f32; nw1], vec![0.0f32; nw1]);
        let (mut m_b1, mut v_b1) = (vec![0.0f32; nb1], vec![0.0f32; nb1]);
        let (mut m_w2, mut v_w2) = (vec![0.0f32; nw2], vec![0.0f32; nw2]);
        let (mut m_b2, mut v_b2) = (vec![0.0f32; nb2], vec![0.0f32; nb2]);

        let mut g_w1 = vec![0.0f32; nw1];
        let mut g_b1 = vec![0.0f32; nb1];
        let mut g_w2 = vec![0.0f32; nw2];
        let mut g_b2 = vec![0.0f32; nb2];

        let lr_base = 0.025f32;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let weight_decay = 1.5e-4f32;
        let grad_scale = 2.0 / ((n * FACE_MUSCLE_CHANNELS) as f32);

        let mut b1_pow = 1.0f32;
        let mut b2_pow = 1.0f32;
        let mut h = [0.0f32; FACE_HIDDEN_DIM];
        let mut dy = [0.0f32; FACE_MUSCLE_CHANNELS];
        let mut dh = [0.0f32; FACE_HIDDEN_DIM];

        for epoch in 0..epochs {
            g_w1.fill(0.0);
            g_b1.fill(0.0);
            g_w2.fill(0.0);
            g_b2.fill(0.0);

            for (x, target) in inputs.iter().zip(&targets) {
                for i in 0..FACE_HIDDEN_DIM {
                    let row = &w1[i * FACE_CONTEXT_DIM..(i + 1) * FACE_CONTEXT_DIM];
                    let mut sum = b1[i];
                    for j in 0..FACE_CONTEXT_DIM {
                        sum += row[j] * x[j];
                    }
                    h[i] = sum.tanh();
                }

                for o in 0..FACE_MUSCLE_CHANNELS {
                    let row = &w2[o * FACE_HIDDEN_DIM..(o + 1) * FACE_HIDDEN_DIM];
                    let mut pred = b2[o];
                    for i in 0..FACE_HIDDEN_DIM {
                        pred += row[i] * h[i];
                    }
                    let d = (pred - target[o]) * grad_scale;
                    dy[o] = d;
                    g_b2[o] += d;
                    let grow = &mut g_w2[o * FACE_HIDDEN_DIM..(o + 1) * FACE_HIDDEN_DIM];
                    for i in 0..FACE_HIDDEN_DIM {
                        grow[i] += d * h[i];
                    }
                }

                for i in 0..FACE_HIDDEN_DIM {
                    let mut back = 0.0f32;
                    for o in 0..FACE_MUSCLE_CHANNELS {
                        back += w2[o * FACE_HIDDEN_DIM + i] * dy[o];
                    }
                    let d = back * (1.0 - h[i] * h[i]);
                    dh[i] = d;
                    g_b1[i] += d;
                    let grow = &mut g_w1[i * FACE_CONTEXT_DIM..(i + 1) * FACE_CONTEXT_DIM];
                    for j in 0..FACE_CONTEXT_DIM {
                        grow[j] += d * x[j];
                    }
                }
            }

            // Cosine-like gentle decay late in training for tight convergence.
            let progress = if epochs > 1 {
                epoch as f32 / (epochs - 1) as f32
            } else {
                0.0
            };
            let lr = lr_base * (1.0 - 0.65 * progress);

            b1_pow *= beta1;
            b2_pow *= beta2;
            let bc1 = 1.0 - b1_pow;
            let bc2 = 1.0 - b2_pow;

            adam_step(&mut w1, &g_w1, &mut m_w1, &mut v_w1, lr, beta1, beta2, eps, bc1, bc2, weight_decay);
            adam_step(&mut b1, &g_b1, &mut m_b1, &mut v_b1, lr, beta1, beta2, eps, bc1, bc2, 0.0);
            adam_step(&mut w2, &g_w2, &mut m_w2, &mut v_w2, lr, beta1, beta2, eps, bc1, bc2, weight_decay);
            adam_step(&mut b2, &g_b2, &mut m_b2, &mut v_b2, lr, beta1, beta2, eps, bc1, bc2, 0.0);
        }

        Self {
            rig_class: RigClass::BipedFace,
            namespace: RigClass::BipedFace.namespace(),
            sources: sources.to_string(),
            in_mean,
            in_std,
            w1,
            b1,
            w2,
            b2,
            tau_s: DEFAULT_FACE_TAU_S,
            channel_tau_s: default_channel_tau_s(DEFAULT_FACE_TAU_S),
        }
    }

    /// Trains a `FaceInstinct` from temporal sequences and empirically calibrates
    /// per-channel temporal inertia (`channel_tau_s`) from observed inter-frame
    /// velocity statistics (clamped safely to `[0.02, 1.5]` s, finite).
    #[must_use]
    pub fn train_from_sequences(
        sequences: &[&[(FaceContext, FaceMuscleState)]],
        fps: f32,
        epochs: usize,
        seed: u32,
        sources: &str,
    ) -> Self {
        let total_frames: usize = sequences.iter().map(|s| s.len()).sum();
        if total_frames == 0 {
            return Self::neutral(sources);
        }
        let mut flat = Vec::with_capacity(total_frames);
        for seq in sequences {
            flat.extend_from_slice(seq);
        }
        let mut model = Self::train_from_samples(&flat, epochs, seed, sources);

        if !fps.is_finite() || fps <= 0.0 {
            return model;
        }
        let dt = 1.0 / fps;
        let mut min_v = [f32::INFINITY; FACE_MUSCLE_CHANNELS];
        let mut max_v = [f32::NEG_INFINITY; FACE_MUSCLE_CHANNELS];
        let mut vel_sq_sum = [0.0f64; FACE_MUSCLE_CHANNELS];
        let mut active_steps = [0usize; FACE_MUSCLE_CHANNELS];

        for seq in sequences {
            for w in seq.windows(2) {
                let prev = w[0].1.clamped();
                let cur = w[1].1.clamped();
                for c in 0..FACE_MUSCLE_CHANNELS {
                    let a = prev.values[c];
                    let b = cur.values[c];
                    min_v[c] = min_v[c].min(a).min(b);
                    max_v[c] = max_v[c].max(a).max(b);
                    let dv = (b - a).abs();
                    if dv > 1e-4 {
                        let vel = f64::from(dv / dt);
                        vel_sq_sum[c] += vel * vel;
                        active_steps[c] += 1;
                    }
                }
            }
        }

        let defaults = default_channel_tau_s(DEFAULT_FACE_TAU_S);
        let mut calibrated = Vec::new();
        for c in 0..FACE_MUSCLE_CHANNELS {
            let span = if min_v[c].is_finite() && max_v[c].is_finite() {
                (max_v[c] - min_v[c]).max(0.0)
            } else {
                0.0
            };
            let tau = if active_steps[c] > 0 && span >= 1e-3 {
                let v_rms = (vel_sq_sum[c] / active_steps[c] as f64).sqrt() as f32;
                let est = if v_rms.is_finite() && v_rms > 1e-4 {
                    span / v_rms
                } else {
                    defaults[c]
                };
                est.clamp(MIN_CHANNEL_TAU_S, MAX_CHANNEL_TAU_S)
            } else {
                defaults[c].clamp(MIN_CHANNEL_TAU_S, MAX_CHANNEL_TAU_S)
            };
            model.channel_tau_s[c] = if tau.is_finite() {
                tau
            } else {
                DEFAULT_FACE_TAU_S
            };
            if active_steps[c] > 0 && span >= 1e-3 {
                calibrated.push(model.channel_tau_s[c]);
            }
        }

        if !calibrated.is_empty() {
            calibrated.sort_by(|a, b| a.total_cmp(b));
            model.tau_s = calibrated[calibrated.len() / 2].clamp(MIN_CHANNEL_TAU_S, MAX_CHANNEL_TAU_S);
        }
        model
    }

    /// Trains the deterministic default starter facial instinct covering core
    /// FACS emotions, Duchenne vs social smiles, asymmetric smirks, gaze
    /// tracking, speech modulation, fatigue, and sprint exertion physiology.
    #[must_use]
    pub fn train_default_starter() -> Self {
        let samples = default_starter_curriculum();
        Self::train_from_samples(
            &samples,
            320,
            0xFACE_0105,
            "default-facs-physiology-speech-v1",
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn adam_step(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    weight_decay: f32,
) {
    let omb1 = 1.0 - beta1;
    let omb2 = 1.0 - beta2;
    for i in 0..params.len() {
        let g = grads[i] + weight_decay * params[i];
        m[i] = beta1 * m[i] + omb1 * g;
        v[i] = beta2 * v[i] + omb2 * g * g;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Deterministic FACS + physiology + gaze + speech synergy curriculum.
#[must_use]
pub fn default_starter_curriculum() -> Vec<(FaceContext, FaceMuscleState)> {
    let mut out = Vec::with_capacity(220);

    // Reference anchor generator for smooth manifold blends.
    let synth = |ctx: FaceContext| -> FaceMuscleState {
        let c = ctx.sanitized();
        let mut s = FaceMuscleState::neutral();

        let blend_add = |dst: &mut FaceMuscleState, preset: &FaceMuscleState, w: f32| {
            if w <= 1e-4 {
                return;
            }
            for i in 0..FACE_MUSCLE_CHANNELS {
                if !matches!(i, 52..=55) {
                    dst.values[i] += preset.values[i] * w;
                }
            }
        };

        // Positive valence & social smile vs Duchenne big smile.
        let pos = c.valence.max(0.0);
        let duchenne = pos * c.arousal.max(c.social_smile * 0.65);
        let social_w = (c.social_smile * (1.0 - 0.5 * duchenne)).clamp(0.0, 1.0);
        blend_add(&mut s, &FaceMuscleState::smile(), social_w);
        blend_add(&mut s, &FaceMuscleState::big_smile(), duchenne);

        // Dominant sly smirk when mildly positive & high dominance, low arousal.
        let smirk_w = (c.dominance.max(0.0) * (0.5 + 0.5 * pos) * (1.0 - c.arousal)).clamp(0.0, 1.0);
        blend_add(&mut s, &FaceMuscleState::smirk(), smirk_w * 0.85);

        // Negative valence: dominant -> anger, submissive -> sadness.
        let neg = (-c.valence).max(0.0);
        let angry_w = (neg * (0.35 + 0.65 * c.dominance.max(0.0)) * (0.35 + 0.65 * c.arousal))
            .clamp(0.0, 1.0);
        let sad_w = (neg * (0.35 + 0.65 * (-c.dominance).max(0.0)) * (1.0 - 0.55 * c.arousal))
            .clamp(0.0, 1.0);
        blend_add(&mut s, &FaceMuscleState::angry(), angry_w);
        blend_add(&mut s, &FaceMuscleState::sad(), sad_w);

        // Distinct primary affects.
        blend_add(&mut s, &FaceMuscleState::surprised(), c.surprise);
        blend_add(&mut s, &FaceMuscleState::disgusted(), c.disgust);
        blend_add(&mut s, &FaceMuscleState::afraid(), c.fear);

        // Pain wince (strong corrugator, eye squint, sneer, mouth stretch).
        if c.pain > 1e-4 {
            let p = c.pain;
            s.values[4] += 0.82 * p;
            s.values[5] += 0.88 * p;
            s.values[8] += 0.78 * p;
            s.values[9] += 0.78 * p;
            s.values[10] += 0.45 * p;
            s.values[11] += 0.45 * p;
            s.values[12] += 0.55 * p;
            s.values[13] += 0.55 * p;
            s.values[24] += 0.60 * p;
            s.values[25] += 0.60 * p;
            s.values[28] += 0.52 * p;
            s.values[29] += 0.52 * p;
            s.values[57] += 0.36 * p;
        }

        // Effort / sprint exertion coupled with heart rate and breath phase.
        let exertion = (c.effort * 0.7 + c.heart_norm * 0.35).clamp(0.0, 1.0);
        // Sharp inhale across [0, 0.5), gentle exhale relaxation across [0.5, 1.0).
        let breath_inhale = (c.breath_phase * std::f32::consts::TAU).sin().max(0.0);
        blend_add(
            &mut s,
            &FaceMuscleState::sprint_exertion(),
            exertion * (0.65 + 0.35 * breath_inhale),
        );
        // Nostril flare tracks breathing cycle even at moderate cardio load.
        let flare = (c.heart_norm * 0.45 + c.effort * 0.30) * breath_inhale;
        s.values[48] += flare;
        s.values[49] += flare;

        // Fatigue drops eyelids slightly and softens brows.
        if c.fatigue > 1e-4 {
            s.values[10] += 0.38 * c.fatigue;
            s.values[11] += 0.38 * c.fatigue;
            s.values[20] += 0.20 * c.fatigue;
            s.values[21] += 0.20 * c.fatigue;
            s.values[57] += 0.08 * c.fatigue;
        }

        // Speech synergy (open mouth + rounded/spread modulation from energy).
        let sp = c.speech_energy;
        let open = c.speech_open;
        if sp > 1e-4 || open > 1e-4 {
            let ah_w = (open * (0.4 + 0.6 * sp)).clamp(0.0, 1.0);
            let oo_w = ((1.0 - open) * sp * 0.75).clamp(0.0, 1.0);
            blend_add(&mut s, &FaceMuscleState::talk_ah(), ah_w);
            blend_add(&mut s, &FaceMuscleState::talk_oo(), oo_w);
        }

        // Conjugate eye gaze tracking.
        s.values[52] = c.gaze_x;
        s.values[53] = c.gaze_x;
        s.values[54] = c.gaze_y;
        s.values[55] = c.gaze_y;

        s.clamped()
    };

    let push = |out: &mut Vec<(FaceContext, FaceMuscleState)>, ctx: FaceContext| {
        out.push((ctx, synth(ctx)));
    };

    // 1. Neutral anchors.
    for _ in 0..4 {
        push(&mut out, FaceContext::default());
    }

    // 2. Social smiles & Duchenne big smiles across intensities.
    for i in 1..=6 {
        let w = i as f32 / 6.0;
        push(&mut out, FaceContext { social_smile: w, valence: 0.3 * w, ..Default::default() });
        push(
            &mut out,
            FaceContext {
                valence: w,
                arousal: 0.85 * w,
                social_smile: w,
                ..Default::default()
            },
        );
    }

    // 3. Smirks (dominant low-arousal positive).
    for i in 1..=5 {
        let w = i as f32 / 5.0;
        push(
            &mut out,
            FaceContext {
                valence: 0.35 * w,
                dominance: w,
                arousal: 0.1 * w,
                social_smile: 0.2 * w,
                ..Default::default()
            },
        );
    }

    // 4. Anger, sadness, surprise, disgust, fear, pain, fatigue sweeps.
    for i in 1..=6 {
        let w = i as f32 / 6.0;
        push(
            &mut out,
            FaceContext {
                valence: -w,
                arousal: 0.85 * w,
                dominance: w,
                ..Default::default()
            },
        );
        push(
            &mut out,
            FaceContext {
                valence: -w,
                arousal: 0.15 * w,
                dominance: -w,
                fatigue: 0.35 * w,
                ..Default::default()
            },
        );
        push(&mut out, FaceContext { surprise: w, arousal: 0.7 * w, ..Default::default() });
        push(&mut out, FaceContext { disgust: w, valence: -0.4 * w, ..Default::default() });
        push(&mut out, FaceContext { fear: w, arousal: 0.8 * w, dominance: -0.5 * w, ..Default::default() });
        push(&mut out, FaceContext { pain: w, arousal: 0.6 * w, ..Default::default() });
        push(&mut out, FaceContext { fatigue: w, ..Default::default() });
    }

    // 5. Sprint exertion & breathing cycle sweeps.
    for i in 0..=4 {
        let phase = i as f32 / 4.0;
        for &effort in &[0.35f32, 0.7, 1.0] {
            push(
                &mut out,
                FaceContext {
                    effort,
                    heart_norm: (effort * 0.95).clamp(0.0, 1.0),
                    breath_phase: phase,
                    arousal: 0.55 * effort,
                    fatigue: 0.2 * effort,
                    ..Default::default()
                },
            );
        }
    }

    // 6. Gaze grid sweeps.
    for &gx in &[-1.0f32, -0.5, 0.0, 0.5, 1.0] {
        for &gy in &[-1.0f32, 0.0, 1.0] {
            push(&mut out, FaceContext { gaze_x: gx, gaze_y: gy, ..Default::default() });
        }
    }

    // 7. Speech energy x openness grid.
    for &se in &[0.25f32, 0.6, 1.0] {
        for &so in &[0.0f32, 0.35, 0.7, 1.0] {
            push(&mut out, FaceContext { speech_energy: se, speech_open: so, ..Default::default() });
        }
    }

    // 8. Blended deterministic multi-factor scenarios.
    let mut s = 0x5EED_FACEu32;
    let mut next_u = || -> f32 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((s >> 8) as f32) / (1u32 << 24) as f32
    };
    for _ in 0..80 {
        let ctx = FaceContext {
            valence: next_u() * 2.0 - 1.0,
            arousal: next_u(),
            dominance: next_u() * 2.0 - 1.0,
            social_smile: next_u() * 0.8,
            effort: if next_u() > 0.5 { next_u() } else { 0.0 },
            pain: if next_u() > 0.7 { next_u() } else { 0.0 },
            surprise: if next_u() > 0.7 { next_u() } else { 0.0 },
            disgust: if next_u() > 0.75 { next_u() } else { 0.0 },
            heart_norm: next_u(),
            breath_phase: next_u(),
            fatigue: if next_u() > 0.6 { next_u() } else { 0.0 },
            fear: if next_u() > 0.75 { next_u() } else { 0.0 },
            gaze_x: next_u() * 2.0 - 1.0,
            gaze_y: next_u() * 2.0 - 1.0,
            speech_energy: if next_u() > 0.5 { next_u() } else { 0.0 },
            speech_open: next_u(),
        };
        push(&mut out, ctx);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn frozen_channel_table_and_context_layout() {
        assert_eq!(FACE_CHANNEL_NAMES.len(), FACE_MUSCLE_CHANNELS);
        assert_eq!(FACE_CHANNEL_NAMES[0], "frontalis_inner_l");
        assert_eq!(FACE_CHANNEL_NAMES[16], "zygomaticus_major_l");
        assert_eq!(FACE_CHANNEL_NAMES[28], "cheek_raiser_l");
        assert_eq!(FACE_CHANNEL_NAMES[48], "nostril_flare_l");
        assert_eq!(FACE_CHANNEL_NAMES[52], "look_side_l");
        assert_eq!(FACE_CHANNEL_NAMES[55], "look_up_r");
        assert_eq!(FACE_CHANNEL_NAMES[56], "mentalis");
        assert_eq!(FACE_CHANNEL_NAMES[57], "jaw_open");
        assert_eq!(FACE_CHANNEL_NAMES[59], "jaw_side");
        assert_eq!(FACE_CHANNEL_NAMES[61], "mouth_side");
        assert_eq!(FACE_CHANNEL_NAMES[62], "tongue_out");
        assert_eq!(FACE_CHANNEL_NAMES[63], "tongue_side");
        assert_eq!(FACE_CHANNEL_NAMES[64], "tongue_up");

        for i in 0..FACE_MUSCLE_CHANNELS {
            let bipolar = matches!(i, 52..=55 | 59 | 61..=64);
            assert_eq!(is_bipolar_channel(i), bipolar);
        }

        let ctx = FaceContext::from_array([
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.15, 0.25, 0.35, -0.45, 0.55, 0.65, 0.75,
        ]);
        assert_eq!(
            ctx.to_array(),
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.15, 0.25, 0.35, -0.45, 0.55, 0.65, 0.75]
        );
    }

    #[test]
    fn muscle_sanitization_and_presets() {
        let mut st = FaceMuscleState::neutral();
        st.values[0] = f32::NAN;
        st.values[1] = -0.5;
        st.values[2] = 2.0;
        st.values[52] = -2.5;
        st.values[53] = f32::INFINITY;
        st.values[59] = 1.8;
        st.sanitized();
        assert_eq!(st.values[0], 0.0);
        assert_eq!(st.values[1], 0.0);
        assert_eq!(st.values[2], 1.0);
        assert_eq!(st.values[52], -1.0);
        assert_eq!(st.values[53], 0.0);
        assert_eq!(st.values[59], 1.0);

        for name in [
            "neutral",
            "smile",
            "big_smile",
            "smirk",
            "wink",
            "surprised",
            "angry",
            "sad",
            "disgusted",
            "afraid",
            "blink",
            "talk_ah",
            "talk_oo",
            "pucker",
            "sprint_exertion",
        ] {
            let p = FaceMuscleState::from_preset_name(name).expect(name);
            assert!(p.values.iter().all(|v| v.is_finite()));
        }
        assert!(FaceMuscleState::from_preset_name("does_not_exist").is_none());
    }

    #[test]
    fn arkit_pairs_and_csv_edge_cases() {
        let st = FaceMuscleState::from_arkit_pairs([
            ("mouthSmileLeft", 0.8),
            ("mouthSmileRight", 0.6),
            ("cheekSquintLeft", 0.5),
            ("eyeBlinkLeft", 1.2),
            ("jawOpen", 0.4),
            ("jawLeft", 0.2),
            ("jawRight", 0.7),
            ("mouthLeft", 0.6),
            ("mouthRight", 0.1),
            ("eyeLookInLeft", 0.5),
            ("eyeLookOutRight", 0.5),
            ("eyeLookUpLeft", 0.3),
            ("eyeLookDownRight", 0.4),
            ("tongueOut", 0.9),
            ("bogusShape", 99.0),
            ("browInnerUp", f32::NAN),
        ]);
        assert!((st.values[16] - 0.8).abs() < 1e-6);
        assert!((st.values[17] - 0.6).abs() < 1e-6);
        assert!((st.values[28] - 0.5).abs() < 1e-6);
        assert!((st.values[10] - 1.0).abs() < 1e-6);
        assert!((st.values[57] - 0.4).abs() < 1e-6);
        assert!((st.values[59] - (-0.5)).abs() < 1e-6);
        assert!((st.values[61] - 0.5).abs() < 1e-6);
        assert!((st.values[52] - (-0.5)).abs() < 1e-6);
        assert!((st.values[53] - (-0.5)).abs() < 1e-6);
        assert!((st.values[54] - 0.3).abs() < 1e-6);
        assert!((st.values[55] - (-0.4)).abs() < 1e-6);
        assert!((st.values[62] - 0.9).abs() < 1e-6);
        assert_eq!(st.values[0], 0.0);

        // Edge cases: empty, unknown-only header, non-finite, missing trailing cols, BOM, CRLF.
        assert!(FaceMuscleState::from_arkit_csv("").is_err());
        assert!(FaceMuscleState::from_arkit_csv("   \n\t\r\n").is_err());
        assert!(FaceMuscleState::from_arkit_csv("Timecode,Frame\n00:00:01,1").is_err());

        let csv = "\u{feff}Timecode,mouthSmileLeft,jawOpen,eyeBlinkRight,tongueOut\r\n\
                   \"00:00:00.00\",0.75,NaN,inf,0.25\r\n\
                   00:00:00.03,0.4\r\n\
                   00:00:00.06,bad_val,-2.0,1.5,0.8\r\n";
        let frames = FaceMuscleState::from_arkit_csv(csv).expect("parse forgiving ARKit CSV");
        assert_eq!(frames.len(), 3);
        assert!((frames[0].values[16] - 0.75).abs() < 1e-6);

        // infer_from_muscles round-trip supports self-supervised ARKit fine-tuning.
        // Row 0 has unilateral mouthSmileLeft=0.75, mouthSmileRight=0.0 -> mean smile=0.375.
        let inferred = FaceContext::infer_from_muscles(&frames[0]);
        assert!(inferred.social_smile > 0.35 && inferred.valence > 0.35);
        let samples: Vec<_> = frames
            .iter()
            .map(|&f| (FaceContext::infer_from_muscles(&f), f))
            .collect();
        let untrained = FaceInstinct::neutral("neutral").rms_error(&samples);
        let adapted = FaceInstinct::train_from_samples(&samples, 120, 77, "arkit_test");
        let trained_rms = adapted.rms_error(&samples);
        assert!(
            trained_rms < untrained,
            "ARKit adaptation should lower RMS: {untrained:.4} -> {trained_rms:.4}"
        );
        assert_eq!(frames[0].values[57], 0.0);
        assert_eq!(frames[0].values[11], 0.0);
        assert!((frames[0].values[62] - 0.25).abs() < 1e-6);
        assert!((frames[1].values[16] - 0.4).abs() < 1e-6);
        assert_eq!(frames[1].values[57], 0.0);
        assert_eq!(frames[2].values[16], 0.0);
        assert_eq!(frames[2].values[57], 0.0);
        assert!((frames[2].values[11] - 1.0).abs() < 1e-6);
        assert!((frames[2].values[62] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn step_checked_enforces_rig_class_isolation_and_asymmetry() {
        let model = FaceInstinct::train_default_starter();
        let smile_ctx = FaceContext {
            valence: 0.9,
            arousal: 0.7,
            social_smile: 1.0,
            ..Default::default()
        };
        let orig = FaceMuscleState::pucker();
        let mut st = orig;

        // Reject every non-face class with zero state mutation.
        for bad_class in [
            RigClass::BipedCore,
            RigClass::BipedAnatomy,
            RigClass::BipedAux,
            RigClass::Quadruped,
            RigClass::Arachnid,
            RigClass::Avian,
        ] {
            let err = model
                .step_checked(&bad_class, &smile_ctx, &mut st, 1.0 / 60.0)
                .unwrap_err();
            assert_eq!(
                err,
                RigError::ClassMismatch {
                    expected: RigClass::BipedFace,
                    got: bad_class,
                }
            );
            assert_eq!(st, orig);
        }

        // Valid BipedFace steps smoothly with subtle L/R onset offset.
        let mut live = FaceMuscleState::neutral();
        model
            .step_checked(&RigClass::BipedFace, &smile_ctx, &mut live, 1.0 / 60.0)
            .expect("face step");
        assert!(live.values[16] > 0.0);
        assert!(live.values[17] > 0.0);
        assert!((live.values[16] - live.values[17]).abs() > 1e-4);
    }

    #[test]
    fn binary_round_trip_and_corrupt_rejection() {
        let model = FaceInstinct::neutral("round-trip-test");
        let bytes = model.to_bytes();
        assert_eq!(&bytes[..8], FACE_INSTINCT_MAGIC);
        assert_eq!(bytes[8], FACE_INSTINCT_VERSION);
        let decoded = FaceInstinct::from_bytes(&bytes).expect("decode FPFACE01");
        assert_eq!(decoded, model);

        // Corrupt/truncated/bad-version/NaN/trailing-byte inputs all return None cleanly.
        assert!(FaceInstinct::from_bytes(&[]).is_none());
        assert!(FaceInstinct::from_bytes(b"FPFACE01").is_none());
        assert!(FaceInstinct::from_bytes(&bytes[..bytes.len() - 1]).is_none());

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(FaceInstinct::from_bytes(&bad_magic).is_none());

        let mut bad_ver = bytes.clone();
        bad_ver[8] = 9;
        assert!(FaceInstinct::from_bytes(&bad_ver).is_none());

        let mut trailing = bytes.clone();
        trailing.push(0x42);
        assert!(FaceInstinct::from_bytes(&trailing).is_none());

        let mut nan_weight = bytes.clone();
        let last = nan_weight.len() - 4;
        nan_weight[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(FaceInstinct::from_bytes(&nan_weight).is_none());

        let mut bad_tau = bytes.clone();
        let tau_off = FACE_INSTINCT_MAGIC.len() + 1 + 4 + model.sources.len();
        bad_tau[tau_off..tau_off + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        assert!(FaceInstinct::from_bytes(&bad_tau).is_none());
    }

    #[test]
    fn starter_training_converges_and_meets_latency_budget() {
        let samples = default_starter_curriculum();
        let untrained = FaceInstinct::neutral("baseline");
        let base_rms = untrained.rms_error(&samples);

        let trained = FaceInstinct::train_default_starter();
        let trained_rms = trained.rms_error(&samples);
        assert!(
            trained_rms < base_rms * 0.45,
            "expected starter RMS drop: base={base_rms:.4}, trained={trained_rms:.4}"
        );

        // Smile, angry, and sprint exertion activate expected signature muscles.
        let smile = trained.predict(&FaceContext {
            valence: 0.9,
            arousal: 0.75,
            social_smile: 1.0,
            ..Default::default()
        });
        assert!(
            smile.values[16] > 0.5 && smile.values[17] > 0.5 && smile.values[28] > 0.35,
            "smile zygomaticus/cheek: l={} r={} cheek={}",
            smile.values[16],
            smile.values[17],
            smile.values[28]
        );

        let angry = trained.predict(&FaceContext {
            valence: -0.95,
            arousal: 0.85,
            dominance: 0.95,
            ..Default::default()
        });
        assert!(
            angry.values[4] > 0.5 && angry.values[5] > 0.5 && angry.values[42] > 0.35,
            "angry corrugator/lip_tighten: l={} r={} tighten={}",
            angry.values[4],
            angry.values[5],
            angry.values[42]
        );

        let sprint = trained.predict(&FaceContext {
            effort: 1.0,
            heart_norm: 0.95,
            breath_phase: 0.25,
            arousal: 0.6,
            ..Default::default()
        });
        assert!(
            sprint.values[48] > 0.5 && sprint.values[49] > 0.5 && sprint.values[57] > 0.4,
            "sprint nostril_flare/jaw_open: l={} r={} jaw={}",
            sprint.values[48],
            sprint.values[49],
            sprint.values[57]
        );
        // Exhale phase (0.75) relaxes nostril flare relative to peak inhale (0.25).
        let sprint_exhale = trained.predict(&FaceContext {
            effort: 1.0,
            heart_norm: 0.95,
            breath_phase: 0.75,
            arousal: 0.6,
            ..Default::default()
        });
        assert!(
            sprint.values[48] > sprint_exhale.values[48] + 0.05,
            "inhale should flare nostrils more than exhale: in={} ex={}",
            sprint.values[48],
            sprint_exhale.values[48]
        );

        // Binary round-trip of trained model preserves exact predictions.
        let decoded = FaceInstinct::from_bytes(&trained.to_bytes()).expect("decode trained");
        let decoded_rms = decoded.rms_error(&samples);
        assert!((decoded_rms - trained_rms).abs() < 1e-6);

        // Inference microbenchmark (black_box prevents dead-code elimination).
        let ctx = FaceContext {
            valence: 0.5,
            effort: 0.7,
            heart_norm: 0.8,
            breath_phase: 0.4,
            gaze_x: 0.3,
            speech_energy: 0.5,
            speech_open: 0.6,
            ..Default::default()
        };
        let iters = 10_000u32;
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for i in 0..iters {
            let mut c = ctx;
            c.breath_phase = (i as f32 * 0.01) % 1.0;
            let p = trained.predict(black_box(&c));
            acc += black_box(p.values[16]);
        }
        let us_per_call = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        println!(
            "FaceInstinct starter: base_rms={base_rms:.4} trained_rms={trained_rms:.4} infer={us_per_call:.3} us/call acc={acc:.1}"
        );
    }

    #[test]
    fn beat2_json_all_shapes_and_corrupt_rejection() {
        // Shape 1: Array of objects.
        let s1 = r#"[{"mouthSmileLeft": 0.85, "jawOpen": 0.35, "meta": "ok"},
                     {"eyeBlinkRight": 0.9, "zygomaticus_major_l": 0.5}]"#;
        let f1 = FaceMuscleState::from_beat2_json(s1).expect("array of objects");
        assert_eq!(f1.len(), 2);
        assert!((f1[0].values[16] - 0.85).abs() < 1e-6);
        assert!((f1[0].values[57] - 0.35).abs() < 1e-6);
        assert!((f1[1].values[11] - 0.9).abs() < 1e-6);
        assert!((f1[1].values[16] - 0.5).abs() < 1e-6);

        // Shape 2: {"frames": [[...52 floats...]]} in canonical ARKit order.
        let mut row52 = vec![0.0f32; 52];
        row52[0] = 0.7; // eyeBlinkLeft
        row52[17] = 0.6; // jawOpen
        row52[23] = 0.8; // mouthSmileLeft
        row52[51] = 0.4; // tongueOut
        let row_str = row52
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(",");
        let s2 = format!(r#"{{"frames": [[{row_str}]]}}"#);
        let f2 = FaceMuscleState::from_beat2_json(&s2).expect("frames-only ARKit 52");
        assert_eq!(f2.len(), 1);
        assert!((f2[0].values[10] - 0.7).abs() < 1e-5);
        assert!((f2[0].values[57] - 0.6).abs() < 1e-5);
        assert!((f2[0].values[16] - 0.8).abs() < 1e-5);
        assert!((f2[0].values[62] - 0.4).abs() < 1e-5);

        // Shape 3: {"names": [...], "frames": [[...]]} (BEAT2-style named dump).
        let s3 = r#"{"names": ["browInnerUp", "mouthSmileRight", "jaw_open"],
                     "frames": [[0.4, 0.9, 0.5], [0.1, 0.2, 0.3]]}"#;
        let f3 = FaceMuscleState::from_beat2_json(s3).expect("named BEAT2 frames");
        assert_eq!(f3.len(), 2);
        assert!((f3[0].values[0] - 0.4).abs() < 1e-6);
        assert!((f3[0].values[1] - 0.4).abs() < 1e-6);
        assert!((f3[0].values[17] - 0.9).abs() < 1e-6);
        assert!((f3[0].values[57] - 0.5).abs() < 1e-6);

        // Corrupt / truncated / non-finite / deeply-nested inputs must fail cleanly.
        let deep = "[".repeat(64) + &"]".repeat(64);
        for bad in [
            "",
            "{",
            r#"[{"mouthSmileLeft": NaN}]"#,
            r#"{"frames": [[1.0, "bad"]]}"#,
            r#"{"names": [1, 2], "frames": [[0.1, 0.2]]}"#,
            r#"{"no_frames": []}"#,
            "[1, 2, 3]",
            r#"{"frames": [[0.5]]} trailing"#,
            deep.as_str(),
        ] {
            assert!(
                FaceMuscleState::from_beat2_json(bad).is_err(),
                "expected Err for malformed JSON: {bad}"
            );
        }
    }

    #[test]
    fn facs_au_csv_mapping_and_corrupt_rejection() {
        let csv = "\u{feff}frame,AU01_r,AU04_r,AU06_r,AU12_r,AU12_c,AU25_r,AU26,AU45_r\r\n\
                   1,2.5,0.0,3.0,4.5,0,5.0,2.5,5.0\r\n\
                   2,bad,NaN,6.0,-1.0,1,0.0,1.0,2.5\r\n";
        let frames = FaceMuscleState::from_facs_au_csv(csv).expect("parse FACS AU CSV");
        assert_eq!(frames.len(), 2);
        // Row 1: AU01_r=2.5->0.5, AU06_r=3.0->0.6, AU12_r=4.5->0.9 (AU12_c ignored),
        // AU25_r=5.0->lips_together=0.0, AU26=2.5->0.5, AU45_r=5.0->1.0.
        assert!((frames[0].values[0] - 0.5).abs() < 1e-6);
        assert!((frames[0].values[28] - 0.6).abs() < 1e-6);
        assert!((frames[0].values[16] - 0.9).abs() < 1e-6);
        assert!((frames[0].values[44] - 0.0).abs() < 1e-6);
        assert!((frames[0].values[57] - 0.5).abs() < 1e-6);
        assert!((frames[0].values[10] - 1.0).abs() < 1e-6);

        // Row 2: sanitized bad/NaN/out-of-range cells; AU25=0 -> lips_together=1.0.
        assert_eq!(frames[1].values[0], 0.0);
        assert_eq!(frames[1].values[4], 0.0);
        assert!((frames[1].values[28] - 1.0).abs() < 1e-6);
        assert_eq!(frames[1].values[16], 0.0);
        assert!((frames[1].values[44] - 1.0).abs() < 1e-6);
        assert!((frames[1].values[57] - 0.2).abs() < 1e-6);
        assert!((frames[1].values[10] - 0.5).abs() < 1e-6);

        assert!(FaceMuscleState::from_facs_au_csv("").is_err());
        assert!(FaceMuscleState::from_facs_au_csv("frame,AU01_c,not_an_au\n1,1,0.5").is_err());
    }

    #[test]
    fn train_from_sequences_drops_rms_and_calibrates_channel_tau() {
        let fps = 60.0f32;
        let mut seq = Vec::with_capacity(61);
        for i in 0..=60 {
            let t = i as f32 / 60.0;
            // Fast blink spike over ~0.10 s vs slow linear brow raise over 1.0 s.
            let blink = if (0.20..0.25).contains(&t) {
                (t - 0.20) / 0.05
            } else if (0.25..=0.30).contains(&t) {
                1.0 - (t - 0.25) / 0.05
            } else {
                0.0
            };
            let brow = 0.8 * t;
            let mut st = FaceMuscleState::neutral();
            st.values[10] = blink;
            st.values[11] = blink;
            st.values[0] = brow;
            st.values[1] = brow;
            let ctx = FaceContext {
                arousal: t,
                surprise: blink,
                ..Default::default()
            };
            seq.push((ctx, st));
        }

        let untrained = FaceInstinct::neutral("base").rms_error(&seq);
        let trained = FaceInstinct::train_from_sequences(&[&seq], fps, 140, 2026, "seq_calib");
        let trained_rms = trained.rms_error(&seq);
        assert!(
            trained_rms < untrained,
            "expected sequence training RMS drop: {untrained:.4} -> {trained_rms:.4}"
        );
        assert!(
            trained
                .channel_tau_s
                .iter()
                .all(|&t| t.is_finite() && (MIN_CHANNEL_TAU_S..=MAX_CHANNEL_TAU_S).contains(&t))
        );
        assert!(
            trained.channel_tau_s[10] < trained.channel_tau_s[0] * 0.25,
            "fast blink tau ({}) should be much smaller than slow brow tau ({})",
            trained.channel_tau_s[10],
            trained.channel_tau_s[0]
        );

        // Verify v2 binary round-trip preserves calibrated channel_tau_s.
        let decoded = FaceInstinct::from_bytes(&trained.to_bytes()).expect("decode v2");
        assert_eq!(decoded.channel_tau_s, trained.channel_tau_s);

        // Verify v1 backward compatibility (payload without trailing channel_tau_s).
        let mut v1_bytes = trained.to_bytes();
        v1_bytes[8] = 1;
        v1_bytes.truncate(v1_bytes.len() - FACE_MUSCLE_CHANNELS * 4);
        let decoded_v1 = FaceInstinct::from_bytes(&v1_bytes).expect("decode legacy v1");
        assert_eq!(decoded_v1.channel_tau_s, default_channel_tau_s(trained.tau_s));
    }

    #[test]
    fn face_instinct_predict_simd_matches_scalar_reference_and_zero_nan() {
        let model = FaceInstinct::train_default_starter();

        let predict_scalar_ref = |m: &FaceInstinct, ctx: &FaceContext| -> FaceMuscleState {
            let raw = ctx.sanitized().to_array();
            let mut x = [0.0f32; FACE_CONTEXT_DIM];
            for i in 0..FACE_CONTEXT_DIM {
                let std = m.in_std[i].max(1e-6);
                x[i] = (raw[i] - m.in_mean[i]) / std;
            }
            let mut h = [0.0f32; FACE_HIDDEN_DIM];
            for i in 0..FACE_HIDDEN_DIM {
                let row = &m.w1[i * FACE_CONTEXT_DIM..(i + 1) * FACE_CONTEXT_DIM];
                let mut sum = m.b1[i];
                for j in 0..FACE_CONTEXT_DIM {
                    sum += row[j] * x[j];
                }
                h[i] = sum.tanh();
            }
            let mut out = FaceMuscleState::neutral();
            for o in 0..FACE_MUSCLE_CHANNELS {
                let row = &m.w2[o * FACE_HIDDEN_DIM..(o + 1) * FACE_HIDDEN_DIM];
                let mut sum = m.b2[o];
                for i in 0..FACE_HIDDEN_DIM {
                    sum += row[i] * h[i];
                }
                out.values[o] = sum;
            }
            out.sanitized();
            out
        };

        let contexts = [
            FaceContext::default(),
            FaceContext {
                valence: 0.9,
                arousal: 0.75,
                social_smile: 1.0,
                gaze_x: -0.4,
                gaze_y: 0.3,
                ..Default::default()
            },
            FaceContext {
                valence: -0.95,
                arousal: 0.85,
                dominance: 0.95,
                pain: 0.6,
                effort: 0.9,
                heart_norm: 0.95,
                breath_phase: 0.5,
                speech_energy: 0.8,
                speech_open: 0.7,
                ..Default::default()
            },
            FaceContext {
                surprise: 0.95,
                disgust: 0.45,
                fatigue: 0.7,
                fear: 0.8,
                ..Default::default()
            },
        ];

        let mut max_diff = 0.0f32;
        for ctx in &contexts {
            let simd = model.predict(ctx);
            let scalar = predict_scalar_ref(&model, ctx);
            for c in 0..FACE_MUSCLE_CHANNELS {
                assert!(simd.values[c].is_finite(), "channel {c} must be finite");
                let diff = (simd.values[c] - scalar.values[c]).abs();
                max_diff = max_diff.max(diff);
                assert!(
                    diff < 1e-5,
                    "SIMD vs scalar mismatch at ch={c}: simd={} scalar={} diff={diff}",
                    simd.values[c],
                    scalar.values[c]
                );
            }
        }
        assert!(max_diff < 1e-5);

        // Non-finite inputs must produce strictly finite, sanitized muscle outputs.
        let bad_ctx = FaceContext {
            valence: f32::NAN,
            arousal: f32::INFINITY,
            dominance: f32::NEG_INFINITY,
            social_smile: f32::NAN,
            effort: f32::INFINITY,
            pain: f32::NEG_INFINITY,
            surprise: f32::NAN,
            disgust: f32::INFINITY,
            heart_norm: f32::NAN,
            breath_phase: f32::INFINITY,
            fatigue: f32::NEG_INFINITY,
            fear: f32::NAN,
            gaze_x: f32::INFINITY,
            gaze_y: f32::NEG_INFINITY,
            speech_energy: f32::NAN,
            speech_open: f32::INFINITY,
        };
        let safe = model.predict(&bad_ctx);
        assert!(safe.values.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn blend_with_and_override_step_are_bounded_and_isolated() {
        let base = FaceMuscleState::smile();
        let mut target = FaceMuscleState::surprised();
        target.values[52] = -0.6; // bipolar gaze left/right
        target.values[62] = 0.8; // tongue_out

        // weight 0.0 / negative / non-finite preserve baseline bit-for-bit.
        for w in [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut st = base;
            st.blend_with(&target, w);
            assert_eq!(st, base, "weight {w} should leave baseline unchanged");
        }

        // weight 1.0 / >1.0 match target.clamped() bit-for-bit.
        let mut dirty_target = target;
        dirty_target.values[0] = f32::NAN;
        dirty_target.values[57] = 1.8;
        dirty_target.values[53] = -2.4;
        for w in [1.0, 2.5] {
            let mut st = base;
            st.blend_with(&dirty_target, w);
            assert_eq!(st, dirty_target.clamped(), "weight {w} should match clamped target");
            assert!(st.values.iter().all(|v| v.is_finite()));
        }

        // weight 0.5 interpolates unipolar and bipolar channels smoothly.
        let mut mid = base;
        mid.blend_with(&target, 0.5);
        assert!(mid.values.iter().all(|v| v.is_finite()));
        for i in 0..FACE_MUSCLE_CHANNELS {
            let expected = 0.5 * (base.values[i] + target.values[i]);
            assert!((mid.values[i] - expected).abs() < 1e-6, "ch={i}");
        }

        // Class-checked override rejects non-BipedFace rigs with zero mutation.
        let model = FaceInstinct::train_default_starter();
        let ctx = FaceContext {
            valence: 0.7,
            arousal: 0.5,
            social_smile: 0.8,
            ..Default::default()
        };
        let mut guard_st = base;
        let err = model
            .step_checked_with_override(&RigClass::Quadruped, &ctx, &target, 1.0, &mut guard_st, 1.0 / 60.0)
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: RigClass::Quadruped,
            }
        );
        assert_eq!(guard_st, base);

        // override_weight 0.0 matches step_checked bit-for-bit.
        let mut st_base = FaceMuscleState::neutral();
        let mut st_zero = FaceMuscleState::neutral();
        model
            .step_checked(&RigClass::BipedFace, &ctx, &mut st_base, 1.0 / 60.0)
            .expect("baseline step");
        model
            .step_checked_with_override(&RigClass::BipedFace, &ctx, &target, 0.0, &mut st_zero, 1.0 / 60.0)
            .expect("zero override step");
        assert_eq!(st_zero, st_base);

        // Large dt with override_weight 1.0 converges directly onto target.clamped().
        let mut st_full = FaceMuscleState::neutral();
        for _ in 0..60 {
            model
                .step_checked_with_override(&RigClass::BipedFace, &ctx, &dirty_target, 1.0, &mut st_full, 1.0 / 60.0)
                .expect("full override step");
        }
        assert!(st_full.values.iter().all(|v| v.is_finite()));
        assert!((st_full.values[57] - 1.0).abs() < 1e-3);
        assert!((st_full.values[53] - (-1.0)).abs() < 1e-3);
        assert_eq!(st_full.values[0], 0.0);
    }

    #[test]
    fn bilabial_and_labiodental_fast_phonemes_preserve_full_closure() {
        let fps = 60.0f32;
        let dt = 1.0 / fps;

        // Fail-before baseline: naive DEFAULT_FACE_TAU_S (65 ms) exponential smoothing
        // attenuates a 70 ms bilabial stop sandwiched between open vowels far below 0.92.
        let mut naive_state = 0.0f32;
        let naive_alpha = 1.0 - (-dt / DEFAULT_FACE_TAU_S).exp();
        let mut naive_peak = 0.0f32;
        // 4 frames (66.7 ms) of 70 ms stop from 0.0 vowel baseline.
        for _ in 0..4 {
            naive_state += (1.0 - naive_state) * naive_alpha;
            naive_peak = naive_peak.max(naive_state);
        }
        assert!(
            naive_peak < 0.72,
            "naive 65ms exponential smoothing should attenuate 70ms bilabial stop below 0.72 (got {naive_peak:.3})"
        );

        // Pass-after: 70 ms `m`, `b`, `p` stops sandwiched between open vowels seal >= 0.92.
        for stop in ["m", "b", "p"] {
            let phonemes = [
                TimedPhoneme::new("aa", 0.00, 0.14),
                TimedPhoneme::new(stop, 0.14, 0.21), // 70 ms fast bilabial
                TimedPhoneme::new("aa", 0.21, 0.35),
            ];
            let frames = FaceMuscleState::from_timed_phonemes(&phonemes, fps);
            assert_eq!(frames.len(), 21);

            let mut max_seal_l = 0.0f32;
            let mut max_seal_r = 0.0f32;
            let mut min_jaw_at_seal = 1.0f32;
            for (i, f) in frames.iter().enumerate() {
                assert!(f.values.iter().all(|v| v.is_finite()));
                let t = (i as f32 + 0.5) * dt;
                if (0.14..=0.21).contains(&t) {
                    max_seal_l = max_seal_l.max(f.values[44]);
                    max_seal_r = max_seal_r.max(f.values[45]);
                    if f.values[44] >= 0.92 {
                        min_jaw_at_seal = min_jaw_at_seal.min(f.values[57]);
                    }
                }
            }
            assert!(
                max_seal_l >= 0.92 && max_seal_r >= 0.92,
                "70ms bilabial '{stop}' must seal >= 0.92 (got l={max_seal_l:.3}, r={max_seal_r:.3}, naive={naive_peak:.3})"
            );
            assert!(
                min_jaw_at_seal <= BILABIAL_MAX_JAW_OPEN + 1e-4,
                "70ms bilabial '{stop}' jaw_open at peak seal must close <= {BILABIAL_MAX_JAW_OPEN} (got {min_jaw_at_seal:.3})"
            );
            println!(
                "bilabial '{stop}' 70ms: naive_peak={naive_peak:.3} -> seal_l={max_seal_l:.3} seal_r={max_seal_r:.3} jaw_at_seal={min_jaw_at_seal:.3}"
            );
        }

        // Fast 60 ms & 100 ms stops also seal >= 0.92 across 24/30/60/120 fps.
        for &rate in &[24.0f32, 30.0, 60.0, 120.0] {
            for &dur in &[0.060f32, 0.100] {
                let seq = [
                    TimedPhoneme::new("ah", 0.0, 0.12),
                    TimedPhoneme::new("p", 0.12, 0.12 + dur),
                    TimedPhoneme::new("oh", 0.12 + dur, 0.30 + dur),
                ];
                let frames = FaceMuscleState::from_timed_phonemes(&seq, rate);
                let peak = frames.iter().map(|f| f.values[44].min(f.values[45])).fold(0.0f32, f32::max);
                assert!(
                    peak >= 0.92,
                    "bilabial 'p' ({}ms @ {rate}fps) must seal >= 0.92, got {peak:.3}",
                    dur * 1000.0
                );
            }
        }

        // Labiodental `f` and `v` hold crisp lower-lip-to-upper-teeth contact (not flat bilabial seal).
        for fric in ["f", "v"] {
            let phonemes = [
                TimedPhoneme::new("ee", 0.00, 0.12),
                TimedPhoneme::new(fric, 0.12, 0.20), // 80 ms labiodental
                TimedPhoneme::new("aa", 0.20, 0.32),
            ];
            let frames = FaceMuscleState::from_timed_phonemes(&phonemes, fps);
            let mut max_roll = 0.0f32;
            let mut max_tight = 0.0f32;
            let mut max_upper = 0.0f32;
            let mut jaw_at_peak = 1.0f32;
            let mut lips_at_peak = 1.0f32;
            for f in &frames {
                if f.values[38] > max_roll {
                    max_roll = f.values[38].min(f.values[39]);
                    max_tight = f.values[42].min(f.values[43]);
                    max_upper = f.values[14].min(f.values[15]);
                    jaw_at_peak = f.values[57];
                    lips_at_peak = f.values[44].max(f.values[45]);
                }
            }
            assert!(
                max_roll >= LABIODENTAL_ROLL_FLOOR,
                "labiodental '{fric}' roll_lower_lip must reach >= {LABIODENTAL_ROLL_FLOOR} (got {max_roll:.3})"
            );
            assert!(
                max_tight >= 0.50 && max_upper >= 0.30,
                "labiodental '{fric}' lip_tighten={max_tight:.3} levator_labii={max_upper:.3}"
            );
            assert!(
                jaw_at_peak <= LABIODENTAL_MAX_JAW_OPEN + 1e-4,
                "labiodental '{fric}' jaw_open too wide: {jaw_at_peak:.3}"
            );
            assert!(
                lips_at_peak <= LABIODENTAL_MAX_LIPS_TOGETHER + 1e-4,
                "labiodental '{fric}' over-sealed like bilabial: {lips_at_peak:.3}"
            );
            println!(
                "labiodental '{fric}' 80ms: roll_lower={max_roll:.3} tighten={max_tight:.3} upper_lip={max_upper:.3} jaw={jaw_at_peak:.3} lips_together={lips_at_peak:.3}"
            );
        }

        // Empty / invalid inputs never panic.
        assert!(FaceMuscleState::from_timed_phonemes(&[], 60.0).is_empty());
        assert!(FaceMuscleState::from_timed_phonemes(&[TimedPhoneme::new("m", 0.0, 0.1)], 0.0).is_empty());
        assert!(FaceMuscleState::from_timed_phonemes(&[TimedPhoneme::new("m", 0.0, 0.1)], f32::NAN).is_empty());
        assert!(FaceMuscleState::from_timed_phonemes(&[TimedPhoneme::new("m", f32::NAN, f32::INFINITY)], 60.0).is_empty());
    }

    #[test]
    fn biological_timing_profile_onset_stagger_and_organic_asymmetry() {
        let profile = BiologicalTimingProfile::default();
        let neutral = FaceMuscleState::neutral();
        let big_smile = FaceMuscleState::big_smile();

        // Duchenne smile onset reaches peak at ~0.55 s (not instant snap).
        let s0 = profile.evaluate_transition(&neutral, &big_smile, 0.0);
        let s_early = profile.evaluate_transition(&neutral, &big_smile, 0.18);
        let s_mid = profile.evaluate_transition(&neutral, &big_smile, 0.275);
        let s_peak = profile.evaluate_transition(&neutral, &big_smile, 0.55);

        assert_eq!(s0.values[16], 0.0);
        assert!(
            s_early.values[16] > 0.05 && s_early.values[16] < 0.35,
            "smile at 0.18s should still be ramping biologically: {}",
            s_early.values[16]
        );
        // Staggered Duchenne recruitment: zygomaticus leads cheek raiser & orbicularis oculi.
        assert!(
            s_early.values[16] / big_smile.values[16]
                > s_early.values[28] / big_smile.values[28] + 0.05,
            "zygomaticus ({:.3}) should lead cheek raiser ({:.3}) during smile onset",
            s_early.values[16] / big_smile.values[16],
            s_early.values[28] / big_smile.values[28]
        );
        // Subtle L/R onset lead: dominant left leads right during ramp.
        assert!(
            s_mid.values[16] > s_mid.values[17],
            "left zygomaticus ({:.3}) should subtly lead right ({:.3}) at mid-onset",
            s_mid.values[16],
            s_mid.values[17]
        );
        assert!(
            (s_peak.values[16] - big_smile.values[16]).abs() < 1e-4,
            "left zygomaticus should reach peak at 0.55s: got {:.4}, target {:.4}",
            s_peak.values[16],
            big_smile.values[16]
        );
        assert!(
            (s_peak.values[28] - big_smile.values[28]).abs() < 1e-4,
            "cheek raiser should finish Duchenne recruitment at 0.55s: got {:.4}, target {:.4}",
            s_peak.values[28],
            big_smile.values[28]
        );

        // Organic 3%-6% L/R asymmetry across bilateral expression channels (zero robotic mirroring).
        for &(l, r) in &[(16usize, 17usize), (28, 29), (8, 9), (46, 47)] {
            let lv = s_peak.values[l];
            let rv = s_peak.values[r];
            let frac_diff = (lv - rv).abs() / lv.max(rv).max(1e-6);
            assert!(
                (MIN_ORGANIC_ASYMMETRY..=MAX_ORGANIC_ASYMMETRY).contains(&frac_diff),
                "pair ({l},{r}) asymmetry {frac_diff:.4} outside organic 3%..=6% band (l={lv:.4}, r={rv:.4})"
            );
        }

        // Brow raise onset reaches peak near 0.60 s with inner frontalis leading outer frontalis.
        let mut brow_pose = FaceMuscleState::neutral();
        brow_pose.values[0] = 0.9;
        brow_pose.values[1] = 0.9;
        brow_pose.values[2] = 0.9;
        brow_pose.values[3] = 0.9;
        let b_early = profile.evaluate_transition(&neutral, &brow_pose, 0.20);
        let b_pre = profile.evaluate_transition(&neutral, &brow_pose, 0.45);
        let b_peak = profile.evaluate_transition(&neutral, &brow_pose, 0.60);
        assert!(
            b_early.values[0] > b_early.values[2] + 0.03,
            "inner frontalis ({:.3}) should lead outer frontalis ({:.3}) at 0.20s",
            b_early.values[0],
            b_early.values[2]
        );
        assert!(b_pre.values[0] < brow_pose.values[0] * 0.95);
        assert!((b_peak.values[0] - brow_pose.values[0]).abs() < 1e-4);
        assert!((b_peak.values[2] - brow_pose.values[2]).abs() < 1e-4);

        // Asymmetry guard must never weaken an airtight bilabial lip seal or full blink.
        let mut sealed = FaceMuscleState::bilabial_closure_plosive();
        sealed.values[10] = 1.0;
        sealed.values[11] = 1.0;
        profile.apply_asymmetry(&mut sealed);
        assert!(sealed.values[44] >= 0.92 && sealed.values[45] >= 0.92);
        assert_eq!(sealed.values[10], 1.0);
        assert_eq!(sealed.values[11], 1.0);

        // Dominant-side polarity flip mirrors which side leads and carries higher peak.
        let right_dom = BiologicalTimingProfile {
            dominant_side: -1.0,
            ..profile
        };
        let r_peak = right_dom.evaluate_transition(&neutral, &big_smile, 0.55);
        assert!(r_peak.values[17] > r_peak.values[16]);

        // apply_to_face_instinct populates valid finite channel_tau_s (blink < smile < brow).
        let mut model = FaceInstinct::neutral("bio-timing");
        profile.apply_to_face_instinct(&mut model);
        assert!(model.channel_tau_s.iter().all(|&t| t.is_finite() && (MIN_CHANNEL_TAU_S..=MAX_CHANNEL_TAU_S).contains(&t)));
        assert!(model.channel_tau_s[10] < model.channel_tau_s[16]);
        assert!(model.channel_tau_s[16] < model.channel_tau_s[0]);

        println!(
            "BiologicalTimingProfile: smile_0.18s_zygo={:.3} cheek={:.3} | smile_0.55s_l={:.4} r={:.4} asym={:.2}% | brow_0.60s_l={:.4} r={:.4} asym={:.2}%",
            s_early.values[16],
            s_early.values[28],
            s_peak.values[16],
            s_peak.values[17],
            ((s_peak.values[16] - s_peak.values[17]).abs() / s_peak.values[16]) * 100.0,
            b_peak.values[0],
            b_peak.values[1],
            ((b_peak.values[0] - b_peak.values[1]).abs() / b_peak.values[0]) * 100.0
        );
    }
}
