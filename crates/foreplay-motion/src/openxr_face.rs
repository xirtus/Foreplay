// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust, zero-allocation bridge from OpenXR-68 (`XR_ANDROID_face_tracking` /
//! Google GNM expression mapper output) to ARKit-52 and [`FaceMuscleState`].
//!
//! Channel order note:
//! [`OPENXR_68_NAMES`] follows Khronos `XR_ANDROID_face_tracking`
//! (`XrFaceParameterIndicesANDROID`, indices `0..68`) in lowercase `snake_case`,
//! matching the channel names checked by `scripts/verify-persona-gnm-mapper.py`
//! (`jaw_drop`, `eyes_closed_l`, `eyes_closed_r`, `eyes_look_*`). Because
//! `google/GNM` LiteRT checkpoint `metadata.json` (`output_expression_names`)
//! is not bundled in this checkout, callers ingesting positional 68-float rows
//! from a new checkpoint should validate its order against [`OPENXR_68_NAMES`].

use crate::face_instinct::{FaceContext, FaceInstinct, FaceMuscleState};
use crate::rig_instinct::{RigClass, RigError};

/// Number of OpenXR `XR_ANDROID_face_tracking` blendshape parameters (63 face + 5 tongue).
pub const OPENXR_68_COUNT: usize = 68;
/// Number of canonical Apple ARKit blendshape parameters.
pub const ARKIT_52_COUNT: usize = 52;
/// Binary magic header emitted by `scripts/extract_gnm_open_dataset.py` (`<8sIIfI`).
pub const FPXR6801_MAGIC: &[u8; 8] = b"FPXR6801";
/// Fixed little-endian header size in bytes (`magic[8] + frames u32 + channels u32 + fps f32 + flags u32`).
pub const FPXR6801_HEADER_BYTES: usize = 24;
/// Payload size in bytes per OpenXR-68 frame (`68 * sizeof(f32)`).
pub const FPXR6801_FRAME_BYTES: usize = OPENXR_68_COUNT * 4;
/// Header flag bit indicating eye-gaze channels are populated in the clip.
pub const FPXR6801_FLAG_EYE_GAZE_POPULATED: u32 = 1;
/// Mask of all recognized `FPXR6801` header flag bits.
pub const FPXR6801_KNOWN_FLAGS: u32 = FPXR6801_FLAG_EYE_GAZE_POPULATED;

/// Maximum JSON nesting depth accepted by [`OpenXr68::from_gnm_json_row`].
const MAX_JSON_DEPTH: usize = 32;

/// Canonical Khronos `XR_ANDROID_face_tracking` (`XrFaceParameterIndicesANDROID`) names.
///
/// Indices `0..=62` are facial expressions; indices `63..=67` are tongue shapes.
pub const OPENXR_68_NAMES: [&str; OPENXR_68_COUNT] = [
    "brow_lowerer_l",         // 0
    "brow_lowerer_r",         // 1
    "cheek_puff_l",           // 2
    "cheek_puff_r",           // 3
    "cheek_raiser_l",         // 4
    "cheek_raiser_r",         // 5
    "cheek_suck_l",           // 6
    "cheek_suck_r",           // 7
    "chin_raiser_b",          // 8
    "chin_raiser_t",          // 9
    "dimpler_l",              // 10
    "dimpler_r",              // 11
    "eyes_closed_l",          // 12
    "eyes_closed_r",          // 13
    "eyes_look_down_l",       // 14
    "eyes_look_down_r",       // 15
    "eyes_look_left_l",       // 16
    "eyes_look_left_r",       // 17
    "eyes_look_right_l",      // 18
    "eyes_look_right_r",      // 19
    "eyes_look_up_l",         // 20
    "eyes_look_up_r",         // 21
    "inner_brow_raiser_l",    // 22
    "inner_brow_raiser_r",    // 23
    "jaw_drop",               // 24
    "jaw_sideways_left",      // 25
    "jaw_sideways_right",     // 26
    "jaw_thrust",             // 27
    "lid_tightener_l",        // 28
    "lid_tightener_r",        // 29
    "lip_corner_depressor_l", // 30
    "lip_corner_depressor_r", // 31
    "lip_corner_puller_l",    // 32
    "lip_corner_puller_r",    // 33
    "lip_funneler_lb",        // 34
    "lip_funneler_lt",        // 35
    "lip_funneler_rb",        // 36
    "lip_funneler_rt",        // 37
    "lip_pressor_l",          // 38
    "lip_pressor_r",          // 39
    "lip_pucker_l",           // 40
    "lip_pucker_r",           // 41
    "lip_stretcher_l",        // 42
    "lip_stretcher_r",        // 43
    "lip_suck_lb",            // 44
    "lip_suck_lt",            // 45
    "lip_suck_rb",            // 46
    "lip_suck_rt",            // 47
    "lip_tightener_l",        // 48
    "lip_tightener_r",        // 49
    "lips_toward",            // 50
    "lower_lip_depressor_l",  // 51
    "lower_lip_depressor_r",  // 52
    "mouth_left",             // 53
    "mouth_right",            // 54
    "nose_wrinkler_l",        // 55
    "nose_wrinkler_r",        // 56
    "outer_brow_raiser_l",    // 57
    "outer_brow_raiser_r",    // 58
    "upper_lid_raiser_l",     // 59
    "upper_lid_raiser_r",     // 60
    "upper_lip_raiser_l",     // 61
    "upper_lip_raiser_r",     // 62
    "tongue_out",             // 63
    "tongue_left",            // 64
    "tongue_right",           // 65
    "tongue_up",              // 66
    "tongue_down",            // 67
];

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn avg2(a: f32, b: f32) -> f32 {
    clean_unit(0.5 * (clean_unit(a) + clean_unit(b)))
}

#[inline]
fn avg4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    clean_unit(0.25 * (clean_unit(a) + clean_unit(b) + clean_unit(c) + clean_unit(d)))
}

/// Resolves an OpenXR-68 channel name (case-insensitive, optionally wrapped as
/// `XR_FACE_PARAMETER_INDICES_<NAME>_ANDROID`) to its canonical index `0..68`.
#[must_use]
pub fn openxr_68_index(name: &str) -> Option<usize> {
    let trimmed = name.trim();
    let mut norm = trimmed.to_ascii_lowercase();
    if let Some(rest) = norm.strip_prefix("xr_face_parameter_indices_") {
        norm = rest.to_string();
    }
    let stripped = norm.strip_suffix("_android").unwrap_or(&norm);
    OPENXR_68_NAMES.iter().position(|&n| n == stripped)
}

/// Fixed-size OpenXR-68 facial & tongue weight vector clamped to `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenXr68 {
    pub weights: [f32; OPENXR_68_COUNT],
}

impl Default for OpenXr68 {
    fn default() -> Self {
        Self::neutral()
    }
}

impl OpenXr68 {
    /// Returns an all-zero neutral OpenXR-68 expression state.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            weights: [0.0; OPENXR_68_COUNT],
        }
    }

    /// Constructs from raw weights, mapping non-finite values to `0.0` and clamping to `[0.0, 1.0]`.
    #[must_use]
    pub fn from_raw(raw: [f32; OPENXR_68_COUNT]) -> Self {
        let mut weights = [0.0; OPENXR_68_COUNT];
        for (dst, src) in weights.iter_mut().zip(raw) {
            *dst = clean_unit(src);
        }
        Self { weights }
    }

    /// Constructs from a slice that must have length [`OPENXR_68_COUNT`].
    pub fn from_slice(raw: &[f32]) -> Result<Self, String> {
        let arr: [f32; OPENXR_68_COUNT] = raw.try_into().map_err(|_| {
            format!(
                "expected {} OpenXR weights, got {}",
                OPENXR_68_COUNT,
                raw.len()
            )
        })?;
        Ok(Self::from_raw(arr))
    }

    /// Builds an [`OpenXr68`] vector from named `(channel, weight)` pairs.
    ///
    /// Unknown names are ignored; non-finite values map to `0.0`.
    #[must_use]
    pub fn from_named_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, f32)>) -> Self {
        let mut out = Self::neutral();
        for (name, val) in pairs {
            if let Some(idx) = openxr_68_index(name) {
                out.weights[idx] = clean_unit(val);
            }
        }
        out
    }

    /// Returns a clamped copy where non-finite entries become `0.0` and values lie in `[0.0, 1.0]`.
    #[must_use]
    pub fn clamped(&self) -> Self {
        Self::from_raw(self.weights)
    }

    /// Returns the clamped weight for channel `idx`, or `0.0` if out of bounds.
    #[must_use]
    pub fn get(&self, idx: usize) -> f32 {
        self.weights.get(idx).copied().map_or(0.0, clean_unit)
    }

    /// Returns the sanitized `tongue_out` weight (`weights[63]`).
    #[must_use]
    pub fn tongue_out(&self) -> f32 {
        clean_unit(self.weights[63])
    }

    /// Zero-allocation linear interpolation between `self` and `other`.
    ///
    /// `t` is clamped to `[0.0, 1.0]` with non-finite values mapped to `0.0`.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let alpha = clean_unit(t);
        if alpha == 0.0 {
            return self.clamped();
        }
        if alpha == 1.0 {
            return other.clamped();
        }
        let mut weights = [0.0f32; OPENXR_68_COUNT];
        for (i, dst) in weights.iter_mut().enumerate() {
            let a = clean_unit(self.weights[i]);
            let b = clean_unit(other.weights[i]);
            *dst = clean_unit(a + (b - a) * alpha);
        }
        Self { weights }
    }

    /// Zero-allocation opt-in blend onto a human [`FaceMuscleState`].
    ///
    /// `weight` is clamped to `[0.0, 1.0]` (non-finite maps to `0.0`, preserving `dst`
    /// bit-for-bit). Does not touch any animal face modules.
    #[inline]
    pub fn blend_into_face_muscle_state(&self, dst: &mut FaceMuscleState, weight: f32) {
        if clean_unit(weight) == 0.0 {
            return;
        }
        dst.blend_with(&self.to_face_muscle_state(), weight);
    }

    /// Class-checked playback bridge blending this OpenXR-68 frame onto a human
    /// [`FaceInstinct`] controller's `/rig/biped/face` step target.
    ///
    /// At `blend_weight == 0.0` (or non-finite/negative), delegates straight to
    /// [`FaceInstinct::step_checked`] with zero extra conversion work. Rejects
    /// non-[`RigClass::BipedFace`] rigs with zero mutation to `state`.
    pub fn step_face_instinct_checked(
        &self,
        instinct: &FaceInstinct,
        target_class: &RigClass,
        ctx: &FaceContext,
        blend_weight: f32,
        state: &mut FaceMuscleState,
        dt: f32,
    ) -> Result<(), RigError> {
        if clean_unit(blend_weight) == 0.0 {
            return instinct.step_checked(target_class, ctx, state, dt);
        }
        let target = self.to_face_muscle_state();
        instinct.step_checked_with_override(target_class, ctx, &target, blend_weight, state, dt)
    }

    /// Zero-allocation mapping from OpenXR-68 onto canonical Apple ARKit-52 order
    /// (matching `face_instinct::ARKIT_52_NAMES`).
    ///
    /// Preserves asymmetric eye-lid, brow, smile, frown, cheek-squint, lip, nose,
    /// gaze (`eyeLookOutLeft`/`eyeLookInRight` for character-left), and `tongueOut`.
    #[must_use]
    pub fn to_arkit52(&self) -> [f32; ARKIT_52_COUNT] {
        let w = &self.weights;
        [
            clean_unit(w[12]),                     // 0  eyeBlinkLeft      <- eyes_closed_l
            clean_unit(w[14]),                     // 1  eyeLookDownLeft   <- eyes_look_down_l
            clean_unit(w[18]),                     // 2  eyeLookInLeft     <- eyes_look_right_l
            clean_unit(w[16]),                     // 3  eyeLookOutLeft    <- eyes_look_left_l
            clean_unit(w[20]),                     // 4  eyeLookUpLeft     <- eyes_look_up_l
            clean_unit(w[28]),                     // 5  eyeSquintLeft     <- lid_tightener_l
            clean_unit(w[59]),                     // 6  eyeWideLeft       <- upper_lid_raiser_l
            clean_unit(w[13]),                     // 7  eyeBlinkRight     <- eyes_closed_r
            clean_unit(w[15]),                     // 8  eyeLookDownRight  <- eyes_look_down_r
            clean_unit(w[17]),                     // 9  eyeLookInRight    <- eyes_look_left_r
            clean_unit(w[19]),                     // 10 eyeLookOutRight   <- eyes_look_right_r
            clean_unit(w[21]),                     // 11 eyeLookUpRight    <- eyes_look_up_r
            clean_unit(w[29]),                     // 12 eyeSquintRight    <- lid_tightener_r
            clean_unit(w[60]),                     // 13 eyeWideRight      <- upper_lid_raiser_r
            clean_unit(w[27]),                     // 14 jawForward        <- jaw_thrust
            clean_unit(w[25]),                     // 15 jawLeft           <- jaw_sideways_left
            clean_unit(w[26]),                     // 16 jawRight          <- jaw_sideways_right
            clean_unit(w[24]),                     // 17 jawOpen           <- jaw_drop
            clean_unit(w[50]),                     // 18 mouthClose        <- lips_toward
            avg4(w[34], w[35], w[36], w[37]),      // 19 mouthFunnel       <- lip_funneler_{lb,lt,rb,rt}
            avg2(w[40], w[41]),                    // 20 mouthPucker       <- lip_pucker_{l,r}
            clean_unit(w[53]),                     // 21 mouthLeft         <- mouth_left
            clean_unit(w[54]),                     // 22 mouthRight        <- mouth_right
            clean_unit(w[32]),                     // 23 mouthSmileLeft    <- lip_corner_puller_l
            clean_unit(w[33]),                     // 24 mouthSmileRight   <- lip_corner_puller_r
            clean_unit(w[30]),                     // 25 mouthFrownLeft    <- lip_corner_depressor_l
            clean_unit(w[31]),                     // 26 mouthFrownRight   <- lip_corner_depressor_r
            clean_unit(w[10]),                     // 27 mouthDimpleLeft   <- dimpler_l
            clean_unit(w[11]),                     // 28 mouthDimpleRight  <- dimpler_r
            clean_unit(w[42]),                     // 29 mouthStretchLeft  <- lip_stretcher_l
            clean_unit(w[43]),                     // 30 mouthStretchRight <- lip_stretcher_r
            avg2(w[44], w[46]),                    // 31 mouthRollLower    <- lip_suck_{lb,rb}
            avg2(w[45], w[47]),                    // 32 mouthRollUpper    <- lip_suck_{lt,rt}
            clean_unit(w[8]),                      // 33 mouthShrugLower   <- chin_raiser_b
            clean_unit(w[9]),                      // 34 mouthShrugUpper   <- chin_raiser_t
            clean_unit(w[38]),                     // 35 mouthPressLeft    <- lip_pressor_l
            clean_unit(w[39]),                     // 36 mouthPressRight   <- lip_pressor_r
            clean_unit(w[51]),                     // 37 mouthLowerDownLeft  <- lower_lip_depressor_l
            clean_unit(w[52]),                     // 38 mouthLowerDownRight <- lower_lip_depressor_r
            clean_unit(w[61]),                     // 39 mouthUpperUpLeft    <- upper_lip_raiser_l
            clean_unit(w[62]),                     // 40 mouthUpperUpRight   <- upper_lip_raiser_r
            clean_unit(w[0]),                      // 41 browDownLeft      <- brow_lowerer_l
            clean_unit(w[1]),                      // 42 browDownRight     <- brow_lowerer_r
            avg2(w[22], w[23]),                    // 43 browInnerUp       <- inner_brow_raiser_{l,r}
            clean_unit(w[57]),                     // 44 browOuterUpLeft   <- outer_brow_raiser_l
            clean_unit(w[58]),                     // 45 browOuterUpRight  <- outer_brow_raiser_r
            avg2(w[2], w[3]),                      // 46 cheekPuff         <- cheek_puff_{l,r}
            clean_unit(w[4]),                      // 47 cheekSquintLeft   <- cheek_raiser_l
            clean_unit(w[5]),                      // 48 cheekSquintRight  <- cheek_raiser_r
            clean_unit(w[55]),                     // 49 noseSneerLeft     <- nose_wrinkler_l
            clean_unit(w[56]),                     // 50 noseSneerRight    <- nose_wrinkler_r
            clean_unit(w[63]),                     // 51 tongueOut         <- tongue_out
        ]
    }

    /// Zero-allocation mapping from OpenXR-68 directly onto the 65-channel
    /// [`FaceMuscleState`], keeping asymmetric inner-brow, cheek puff/suck,
    /// lip funnel/roll/tighten, and full 3-axis tongue channels intact.
    #[must_use]
    pub fn to_face_muscle_state(&self) -> FaceMuscleState {
        let w = &self.weights;
        let mut s = FaceMuscleState::neutral();
        let v = &mut s.values;

        v[0] = clean_unit(w[22]); // frontalis_inner_l <- inner_brow_raiser_l
        v[1] = clean_unit(w[23]); // frontalis_inner_r <- inner_brow_raiser_r
        v[2] = clean_unit(w[57]); // frontalis_outer_l <- outer_brow_raiser_l
        v[3] = clean_unit(w[58]); // frontalis_outer_r <- outer_brow_raiser_r
        v[4] = clean_unit(w[0]); // corrugator_l <- brow_lowerer_l
        v[5] = clean_unit(w[1]); // corrugator_r <- brow_lowerer_r
        v[6] = clean_unit(w[59]); // levator_palpebrae_l <- upper_lid_raiser_l
        v[7] = clean_unit(w[60]); // levator_palpebrae_r <- upper_lid_raiser_r
        v[8] = clean_unit(w[28]); // orbicularis_oculi_l <- lid_tightener_l
        v[9] = clean_unit(w[29]); // orbicularis_oculi_r <- lid_tightener_r
        v[10] = clean_unit(w[12]); // blink_l <- eyes_closed_l
        v[11] = clean_unit(w[13]); // blink_r <- eyes_closed_r
        v[12] = clean_unit(w[55]); // levator_labii_alaeque_nasi_l <- nose_wrinkler_l
        v[13] = clean_unit(w[56]); // levator_labii_alaeque_nasi_r <- nose_wrinkler_r
        v[14] = clean_unit(w[61]); // levator_labii_l <- upper_lip_raiser_l
        v[15] = clean_unit(w[62]); // levator_labii_r <- upper_lip_raiser_r
        v[16] = clean_unit(w[32]); // zygomaticus_major_l <- lip_corner_puller_l
        v[17] = clean_unit(w[33]); // zygomaticus_major_r <- lip_corner_puller_r
        v[18] = clean_unit(w[10]); // buccinator_l <- dimpler_l
        v[19] = clean_unit(w[11]); // buccinator_r <- dimpler_r
        v[20] = clean_unit(w[30]); // depressor_anguli_oris_l <- lip_corner_depressor_l
        v[21] = clean_unit(w[31]); // depressor_anguli_oris_r <- lip_corner_depressor_r
        v[22] = clean_unit(w[51]); // depressor_labii_l <- lower_lip_depressor_l
        v[23] = clean_unit(w[52]); // depressor_labii_r <- lower_lip_depressor_r
        v[24] = clean_unit(w[42]); // risorius_l <- lip_stretcher_l
        v[25] = clean_unit(w[43]); // risorius_r <- lip_stretcher_r
        v[26] = clean_unit(w[40]); // orbicularis_oris_l <- lip_pucker_l
        v[27] = clean_unit(w[41]); // orbicularis_oris_r <- lip_pucker_r
        v[28] = clean_unit(w[4]); // cheek_raiser_l <- cheek_raiser_l
        v[29] = clean_unit(w[5]); // cheek_raiser_r <- cheek_raiser_r
        v[30] = clean_unit(w[2]); // cheek_puff_l <- cheek_puff_l
        v[31] = clean_unit(w[3]); // cheek_puff_r <- cheek_puff_r
        v[32] = clean_unit(w[6]); // cheek_suck_l <- cheek_suck_l
        v[33] = clean_unit(w[7]); // cheek_suck_r <- cheek_suck_r
        v[34] = avg2(w[34], w[35]); // funnel_l <- lip_funneler_{lb,lt}
        v[35] = avg2(w[36], w[37]); // funnel_r <- lip_funneler_{rb,rt}
        v[36] = clean_unit(w[45]); // roll_upper_lip_l <- lip_suck_lt
        v[37] = clean_unit(w[47]); // roll_upper_lip_r <- lip_suck_rt
        v[38] = clean_unit(w[44]); // roll_lower_lip_l <- lip_suck_lb
        v[39] = clean_unit(w[46]); // roll_lower_lip_r <- lip_suck_rb
        v[40] = clean_unit(w[38]); // lip_press_l <- lip_pressor_l
        v[41] = clean_unit(w[39]); // lip_press_r <- lip_pressor_r
        v[42] = clean_unit(w[48]).max(v[40] * 0.35); // lip_tighten_l <- lip_tightener_l
        v[43] = clean_unit(w[49]).max(v[41] * 0.35); // lip_tighten_r <- lip_tightener_r
        let toward = clean_unit(w[50]);
        v[44] = toward; // lips_together_l <- lips_toward
        v[45] = toward; // lips_together_r <- lips_toward
        v[48] = v[12] * 0.45; // nostril_flare_l co-activation
        v[49] = v[13] * 0.45; // nostril_flare_r co-activation

        // +X is character left: +yaw rotates +Z toward +X (left).
        v[52] = clean_unit(w[16]) - clean_unit(w[18]); // look_side_l
        v[53] = clean_unit(w[17]) - clean_unit(w[19]); // look_side_r
        v[54] = clean_unit(w[20]) - clean_unit(w[14]); // look_up_l
        v[55] = clean_unit(w[21]) - clean_unit(w[15]); // look_up_r

        v[56] = clean_unit(w[8]); // mentalis <- chin_raiser_b
        v[57] = clean_unit(w[24]); // jaw_open <- jaw_drop
        v[58] = clean_unit(w[9]); // upper_lip_shrug <- chin_raiser_t
        v[59] = clean_unit(w[25]) - clean_unit(w[26]); // jaw_side
        v[60] = clean_unit(w[27]); // jaw_forward <- jaw_thrust
        v[61] = clean_unit(w[53]) - clean_unit(w[54]); // mouth_side
        v[62] = clean_unit(w[63]); // tongue_out
        v[63] = clean_unit(w[64]) - clean_unit(w[65]); // tongue_side (left - right)
        v[64] = clean_unit(w[66]) - clean_unit(w[67]); // tongue_up (up - down)

        s.clamped()
    }

    /// Parses a single JSON row emitted by `scripts/extract_gnm_open_dataset.py`
    /// or `scripts/verify-persona-gnm-mapper.py`.
    ///
    /// Accepted root shapes (panic-free, bounded nesting, zero external crates):
    /// 1. Frame object containing `"openxr_68": [f0, ..., f67]` (extra fields such as
    ///    `"t_sec"`, `"head_pose_6d"`, and `"expression_383"` are skipped cleanly).
    /// 2. Bare 68-element JSON float array `[f0, ..., f67]`.
    /// 3. Named OpenXR weight object `{"jaw_drop": 0.8, "eyes_closed_l": 0.4, ...}`
    ///    (also accepts `XR_FACE_PARAMETER_INDICES_*_ANDROID` keys).
    pub fn from_gnm_json_row(json: &str) -> Result<Self, String> {
        let mut cur = JsonCursor::new(json);
        cur.skip_ws();
        let out = match cur.peek() {
            Some(b'[') => cur.parse_openxr_array()?,
            Some(b'{') => cur.parse_object_row()?,
            Some(_) => {
                return Err("GNM JSON row must be an array or object".to_string());
            }
            None => return Err("GNM JSON row is empty".to_string()),
        };
        cur.skip_ws();
        if !cur.is_eof() {
            return Err(format!(
                "unexpected trailing token at byte {}",
                cur.pos
            ));
        }
        Ok(out)
    }
}

/// Strict validation errors returned by [`Fpxr68Clip::from_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fpxr68Error {
    /// Buffer shorter than [`FPXR6801_HEADER_BYTES`] (24 bytes).
    TruncatedHeader { got: usize },
    /// First 8 bytes do not match [`FPXR6801_MAGIC`] (`b"FPXR6801"`).
    InvalidMagic([u8; 8]),
    /// `channel_count` header field is not [`OPENXR_68_COUNT`] (`68`).
    InvalidChannelCount { expected: u32, got: u32 },
    /// `frame_count` header field is `0`.
    ZeroFrames,
    /// `fps` header field is non-finite or `<= 0.0`.
    InvalidFps { bits: u32 },
    /// `flags` header field contains bits outside [`FPXR6801_KNOWN_FLAGS`].
    UnknownFlags(u32),
    /// Byte-size calculation `24 + frame_count * 68 * 4` overflowed `usize`.
    SizeOverflow,
    /// Total buffer length does not exactly equal `24 + frame_count * 68 * 4`.
    LengthMismatch { expected: usize, got: usize },
    /// A weight float is non-finite or outside `[0.0, 1.0]`.
    InvalidWeight {
        frame: usize,
        channel: usize,
        bits: u32,
    },
}

impl core::fmt::Display for Fpxr68Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::TruncatedHeader { got } => write!(
                f,
                "truncated FPXR6801 header: expected at least {FPXR6801_HEADER_BYTES} bytes, got {got}"
            ),
            Self::InvalidMagic(magic) => write!(f, "invalid FPXR6801 magic: {magic:?}"),
            Self::InvalidChannelCount { expected, got } => {
                write!(f, "invalid FPXR6801 channel count: expected {expected}, got {got}")
            }
            Self::ZeroFrames => f.write_str("FPXR6801 clip contains zero frames"),
            Self::InvalidFps { bits } => {
                write!(f, "invalid FPXR6801 fps: {}", f32::from_bits(bits))
            }
            Self::UnknownFlags(flags) => {
                write!(f, "unknown FPXR6801 header flags: 0x{flags:08x}")
            }
            Self::SizeOverflow => f.write_str("FPXR6801 payload byte size overflow"),
            Self::LengthMismatch { expected, got } => {
                write!(f, "FPXR6801 size mismatch: expected {expected} bytes, got {got}")
            }
            Self::InvalidWeight {
                frame,
                channel,
                bits,
            } => write!(
                f,
                "invalid FPXR6801 weight at frame {frame} channel {channel}: {}",
                f32::from_bits(bits)
            ),
        }
    }
}

impl std::error::Error for Fpxr68Error {}

/// Strictly validated OpenXR-68 animation clip decoded from `FPXR6801` binary bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Fpxr68Clip {
    fps: f32,
    flags: u32,
    frames: Vec<OpenXr68>,
}

impl Fpxr68Clip {
    /// Decodes and strictly validates a little-endian `FPXR6801` binary buffer
    /// emitted by `scripts/extract_gnm_open_dataset.py`.
    ///
    /// Wire layout (`<8sIIfI`, 24 bytes packed, no padding):
    /// - `0..8`: magic `b"FPXR6801"`
    /// - `8..12`: `frame_count` (`u32` LE, must be `> 0`)
    /// - `12..16`: `channel_count` (`u32` LE, must equal `68`)
    /// - `16..20`: `fps` (`f32` LE, must be finite and `> 0.0`)
    /// - `20..24`: `flags` (`u32` LE, must be a subset of [`FPXR6801_KNOWN_FLAGS`])
    /// - `24..`: `frame_count * 68` packed `f32` LE weights, each finite in `[0.0, 1.0]`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Fpxr68Error> {
        let Some(header) = bytes.get(..FPXR6801_HEADER_BYTES) else {
            return Err(Fpxr68Error::TruncatedHeader { got: bytes.len() });
        };

        let magic: [u8; 8] = header[0..8]
            .try_into()
            .map_err(|_| Fpxr68Error::TruncatedHeader { got: bytes.len() })?;
        if &magic != FPXR6801_MAGIC {
            return Err(Fpxr68Error::InvalidMagic(magic));
        }

        let frame_count = u32::from_le_bytes(
            header[8..12]
                .try_into()
                .map_err(|_| Fpxr68Error::TruncatedHeader { got: bytes.len() })?,
        );
        let channel_count = u32::from_le_bytes(
            header[12..16]
                .try_into()
                .map_err(|_| Fpxr68Error::TruncatedHeader { got: bytes.len() })?,
        );
        let fps_bits = u32::from_le_bytes(
            header[16..20]
                .try_into()
                .map_err(|_| Fpxr68Error::TruncatedHeader { got: bytes.len() })?,
        );
        let flags = u32::from_le_bytes(
            header[20..24]
                .try_into()
                .map_err(|_| Fpxr68Error::TruncatedHeader { got: bytes.len() })?,
        );

        if channel_count != OPENXR_68_COUNT as u32 {
            return Err(Fpxr68Error::InvalidChannelCount {
                expected: OPENXR_68_COUNT as u32,
                got: channel_count,
            });
        }
        if frame_count == 0 {
            return Err(Fpxr68Error::ZeroFrames);
        }
        let fps = f32::from_bits(fps_bits);
        if !fps.is_finite() || fps <= 0.0 {
            return Err(Fpxr68Error::InvalidFps { bits: fps_bits });
        }
        if (flags & !FPXR6801_KNOWN_FLAGS) != 0 {
            return Err(Fpxr68Error::UnknownFlags(flags));
        }

        let frame_count_usize = usize::try_from(frame_count).map_err(|_| Fpxr68Error::SizeOverflow)?;
        let payload_bytes = frame_count_usize
            .checked_mul(FPXR6801_FRAME_BYTES)
            .ok_or(Fpxr68Error::SizeOverflow)?;
        let expected_len = FPXR6801_HEADER_BYTES
            .checked_add(payload_bytes)
            .ok_or(Fpxr68Error::SizeOverflow)?;
        if bytes.len() != expected_len {
            return Err(Fpxr68Error::LengthMismatch {
                expected: expected_len,
                got: bytes.len(),
            });
        }

        let payload = &bytes[FPXR6801_HEADER_BYTES..expected_len];
        let mut frames = Vec::with_capacity(frame_count_usize);
        for (frame_idx, frame_bytes) in payload.chunks_exact(FPXR6801_FRAME_BYTES).enumerate() {
            let mut weights = [0.0f32; OPENXR_68_COUNT];
            for (ch, slot) in weights.iter_mut().enumerate() {
                let off = ch * 4;
                let bits = u32::from_le_bytes([
                    frame_bytes[off],
                    frame_bytes[off + 1],
                    frame_bytes[off + 2],
                    frame_bytes[off + 3],
                ]);
                let v = f32::from_bits(bits);
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(Fpxr68Error::InvalidWeight {
                        frame: frame_idx,
                        channel: ch,
                        bits,
                    });
                }
                *slot = if v == 0.0 { 0.0 } else { v };
            }
            frames.push(OpenXr68 { weights });
        }

        Ok(Self { fps, flags, frames })
    }

    /// Clip frame rate in frames per second (guaranteed finite and `> 0.0`).
    #[must_use]
    pub const fn fps(&self) -> f32 {
        self.fps
    }

    /// Header flag bitfield.
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    /// Returns `true` when [`FPXR6801_FLAG_EYE_GAZE_POPULATED`] is set.
    #[must_use]
    pub const fn eye_gaze_populated(&self) -> bool {
        (self.flags & FPXR6801_FLAG_EYE_GAZE_POPULATED) != 0
    }

    /// Total number of frames in the clip.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` if the clip contains zero frames.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Span in seconds from frame `0` to the final frame (`0.0` for single-frame clips).
    #[must_use]
    pub fn duration_sec(&self) -> f32 {
        if self.frames.len() <= 1 || !self.fps.is_finite() || self.fps <= 0.0 {
            return 0.0;
        }
        ((self.frames.len() - 1) as f64 / f64::from(self.fps)) as f32
    }

    /// Read-only slice of all decoded frames.
    #[must_use]
    pub fn frames(&self) -> &[OpenXr68] {
        &self.frames
    }

    /// Returns frame `idx`, or `None` if out of bounds.
    #[must_use]
    pub fn frame(&self, idx: usize) -> Option<&OpenXr68> {
        self.frames.get(idx)
    }

    /// Samples the clip at timestamp `t_sec` using zero-allocation linear interpolation.
    ///
    /// Returns `None` if the clip is empty or `t_sec` is non-finite. Finite timestamps
    /// outside `[0.0, duration_sec()]` clamp cleanly to the first or last frame.
    #[must_use]
    pub fn sample_at_time(&self, t_sec: f32) -> Option<OpenXr68> {
        let len = self.frames.len();
        if len == 0 || !t_sec.is_finite() || !self.fps.is_finite() || self.fps <= 0.0 {
            return None;
        }
        if len == 1 || t_sec <= 0.0 {
            return Some(self.frames[0].clamped());
        }
        let max_idx = (len - 1) as f64;
        let pos = (f64::from(t_sec) * f64::from(self.fps)).clamp(0.0, max_idx);
        let i0 = pos.floor() as usize;
        if i0 >= len - 1 {
            return Some(self.frames[len - 1].clamped());
        }
        let alpha = (pos - i0 as f64) as f32;
        Some(self.frames[i0].lerp(&self.frames[i0 + 1], alpha))
    }
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(format!(
                "expected '{}' at byte {}",
                expected as char, self.pos
            )),
        }
    }

    fn parse_openxr_array(&mut self) -> Result<OpenXr68, String> {
        self.expect_byte(b'[')?;
        let mut weights = [0.0f32; OPENXR_68_COUNT];
        let mut count = 0usize;
        self.skip_ws();
        if self.peek() == Some(b']') {
            return Err(format!(
                "expected {} OpenXR weights in array, got 0",
                OPENXR_68_COUNT
            ));
        }
        loop {
            self.skip_ws();
            let val = self.parse_number()?;
            if count >= OPENXR_68_COUNT {
                return Err(format!(
                    "OpenXR array exceeds {} elements",
                    OPENXR_68_COUNT
                ));
            }
            weights[count] = clean_unit(val);
            count += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!("expected ',' or ']' at byte {}", self.pos));
                }
            }
        }
        if count != OPENXR_68_COUNT {
            return Err(format!(
                "expected {} OpenXR weights in array, got {}",
                OPENXR_68_COUNT, count
            ));
        }
        Ok(OpenXr68 { weights })
    }

    fn parse_object_row(&mut self) -> Result<OpenXr68, String> {
        self.expect_byte(b'{')?;
        let mut named = OpenXr68::neutral();
        let mut openxr_field: Option<OpenXr68> = None;
        let mut matched_named = false;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Err("GNM JSON object contains no OpenXR weights".to_string());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            if key == "openxr_68" {
                if self.peek() != Some(b'[') {
                    return Err("GNM JSON 'openxr_68' field must be an array".to_string());
                }
                openxr_field = Some(self.parse_openxr_array()?);
            } else if let Some(idx) = openxr_68_index(&key) {
                let val = self.parse_number()?;
                named.weights[idx] = clean_unit(val);
                matched_named = true;
            } else {
                self.skip_value(1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!("expected ',' or '}}' at byte {}", self.pos));
                }
            }
        }
        if let Some(arr) = openxr_field {
            Ok(arr)
        } else if matched_named {
            Ok(named)
        } else {
            Err("GNM JSON object contains neither 'openxr_68' nor recognized OpenXR channel keys"
                .to_string())
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape sequence in JSON string".to_string())?;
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
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| "invalid unicode escape in JSON string".to_string())?;
                            out.push(ch);
                        }
                        _ => return Err(format!("invalid escape '\\{}' in JSON string", esc as char)),
                    }
                }
                0x00..=0x1f => return Err("unescaped control character in JSON string".to_string()),
                _ => {
                    let start = self.pos - 1;
                    while let Some(nb) = self.peek() {
                        if nb == b'"' || nb == b'\\' || nb < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = core::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(slice);
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let end = self.pos.saturating_add(4);
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated \\u escape in JSON string".to_string())?;
        let text = core::str::from_utf8(slice)
            .map_err(|_| "invalid \\u escape in JSON string".to_string())?;
        self.pos = end;
        u32::from_str_radix(text, 16)
            .map_err(|_| "invalid hex digits in \\u escape".to_string())
    }

    fn parse_number(&mut self) -> Result<f32, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(format!("expected JSON number at byte {}", start));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("invalid fraction in JSON number at byte {}", start));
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
                return Err(format!("invalid exponent in JSON number at byte {}", start));
            }
        }
        let text = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        text.parse::<f64>()
            .map(|n| n as f32)
            .map_err(|_| format!("invalid JSON number '{text}'"))
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting exceeds limit ({MAX_JSON_DEPTH})"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
                    }
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number()?;
                Ok(())
            }
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            _ => Err(format!("unexpected JSON token at byte {}", self.pos)),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        let end = self.pos.saturating_add(lit.len());
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(())
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_names_are_unique_and_anchored() {
        assert_eq!(OPENXR_68_NAMES.len(), OPENXR_68_COUNT);
        for (i, name) in OPENXR_68_NAMES.iter().enumerate() {
            assert_eq!(openxr_68_index(name), Some(i), "duplicate or mismatch at {name}");
        }
        assert_eq!(openxr_68_index("XR_FACE_PARAMETER_INDICES_JAW_DROP_ANDROID"), Some(24));
        assert_eq!(openxr_68_index("EYES_CLOSED_L"), Some(12));
        assert_eq!(openxr_68_index("eyes_closed_r"), Some(13));
        assert_eq!(openxr_68_index("tongue_out"), Some(63));
        assert_eq!(openxr_68_index("tongue_down"), Some(67));
        assert_eq!(openxr_68_index("unknown_channel"), None);
    }

    #[test]
    fn non_finite_and_out_of_range_weights_are_clamped() {
        let mut raw = [0.25f32; OPENXR_68_COUNT];
        raw[0] = f32::NAN;
        raw[1] = f32::INFINITY;
        raw[2] = f32::NEG_INFINITY;
        raw[12] = 1.75;
        raw[13] = -0.4;
        raw[63] = 2.5;
        let xr = OpenXr68::from_raw(raw);
        assert_eq!(xr.weights[0], 0.0);
        assert_eq!(xr.weights[1], 0.0);
        assert_eq!(xr.weights[2], 0.0);
        assert_eq!(xr.weights[12], 1.0);
        assert_eq!(xr.weights[13], 0.0);
        assert_eq!(xr.tongue_out(), 1.0);

        // Even direct mutation cannot leak NaN/Inf out of to_arkit52 or to_face_muscle_state.
        let mut dirty = xr;
        dirty.weights[24] = f32::NAN;
        dirty.weights[34] = f32::INFINITY;
        let arkit = dirty.to_arkit52();
        assert!(arkit.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert_eq!(arkit[17], 0.0);
        let muscles = dirty.to_face_muscle_state();
        assert!(muscles.values.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn preserves_asymmetry_gaze_and_tongue_into_arkit_and_face_instinct() {
        let xr = OpenXr68::from_named_pairs([
            ("brow_lowerer_l", 0.8),
            ("brow_lowerer_r", 0.15),
            ("outer_brow_raiser_l", 0.1),
            ("outer_brow_raiser_r", 0.9),
            ("inner_brow_raiser_l", 0.7),
            ("inner_brow_raiser_r", 0.2),
            ("eyes_closed_l", 0.95),
            ("eyes_closed_r", 0.05),
            ("upper_lid_raiser_l", 0.0),
            ("upper_lid_raiser_r", 0.65),
            ("eyes_look_left_l", 0.6),
            ("eyes_look_left_r", 0.55),
            ("jaw_drop", 0.72),
            ("lip_corner_puller_l", 0.85),
            ("lip_corner_puller_r", 0.2),
            ("cheek_puff_l", 0.75),
            ("cheek_puff_r", 0.1),
            ("nose_wrinkler_l", 0.4),
            ("tongue_out", 0.82),
            ("tongue_left", 0.5),
            ("tongue_up", 0.3),
        ]);

        let arkit = xr.to_arkit52();
        assert!((arkit[0] - 0.95).abs() < 1e-6); // eyeBlinkLeft
        assert!((arkit[7] - 0.05).abs() < 1e-6); // eyeBlinkRight
        assert!((arkit[3] - 0.6).abs() < 1e-6); // eyeLookOutLeft
        assert!((arkit[2] - 0.0).abs() < 1e-6); // eyeLookInLeft
        assert!((arkit[9] - 0.55).abs() < 1e-6); // eyeLookInRight
        assert!((arkit[10] - 0.0).abs() < 1e-6); // eyeLookOutRight
        assert!((arkit[13] - 0.65).abs() < 1e-6); // eyeWideRight
        assert!((arkit[17] - 0.72).abs() < 1e-6); // jawOpen
        assert!((arkit[23] - 0.85).abs() < 1e-6); // mouthSmileLeft
        assert!((arkit[24] - 0.2).abs() < 1e-6); // mouthSmileRight
        assert!((arkit[41] - 0.8).abs() < 1e-6); // browDownLeft
        assert!((arkit[42] - 0.15).abs() < 1e-6); // browDownRight
        assert!((arkit[43] - 0.45).abs() < 1e-6); // browInnerUp avg
        assert!((arkit[44] - 0.1).abs() < 1e-6); // browOuterUpLeft
        assert!((arkit[45] - 0.9).abs() < 1e-6); // browOuterUpRight
        assert!((arkit[46] - 0.425).abs() < 1e-6); // cheekPuff avg
        assert!((arkit[51] - 0.82).abs() < 1e-6); // tongueOut

        // Direct FaceMuscleState preserves asymmetric inner brow, cheek puff, and 3-axis tongue.
        let m = xr.to_face_muscle_state();
        assert!((m.values[0] - 0.7).abs() < 1e-6);
        assert!((m.values[1] - 0.2).abs() < 1e-6);
        assert!((m.values[10] - 0.95).abs() < 1e-6);
        assert!((m.values[11] - 0.05).abs() < 1e-6);
        assert!((m.values[30] - 0.75).abs() < 1e-6);
        assert!((m.values[31] - 0.1).abs() < 1e-6);
        assert!((m.values[48] - 0.18).abs() < 1e-6); // nostril_flare_l co-activation
        assert!((m.values[52] - 0.6).abs() < 1e-6); // look_side_l (+X left)
        assert!((m.values[53] - 0.55).abs() < 1e-6); // look_side_r (+X left)
        assert!((m.values[62] - 0.82).abs() < 1e-6); // tongue_out
        assert!((m.values[63] - 0.5).abs() < 1e-6); // tongue_side
        assert!((m.values[64] - 0.3).abs() < 1e-6); // tongue_up

        // Round-trip through FaceMuscleState::from_beat2_json matches ARKit-52 contract.
        let mut json = String::from("{\"frames\":[[");
        for (i, v) in arkit.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!("{v:.6}"));
        }
        json.push_str("]]}");
        let parsed = FaceMuscleState::from_beat2_json(&json).expect("ARKit-52 round-trip");
        assert_eq!(parsed.len(), 1);
        assert!((parsed[0].values[10] - 0.95).abs() < 1e-5);
        assert!((parsed[0].values[16] - 0.85).abs() < 1e-5);
        assert!((parsed[0].values[52] - 0.6).abs() < 1e-5);
        assert!((parsed[0].values[53] - 0.55).abs() < 1e-5);
        assert!((parsed[0].values[57] - 0.72).abs() < 1e-5);
        assert!((parsed[0].values[62] - 0.82).abs() < 1e-5);
    }

    #[test]
    fn from_gnm_json_row_parses_all_shapes_and_rejects_bad_inputs() {
        // Shape 1: extractor frame object with extra fields (t_sec, head_pose_6d, expression_383)
        let mut ox = [0.0f32; OPENXR_68_COUNT];
        ox[12] = 0.88;
        ox[24] = 0.61;
        ox[63] = 0.44;
        ox[67] = 1.5; // should clamp to 1.0
        let ox_str = ox
            .iter()
            .map(|v| format!("{v}"))
            .collect::<Vec<_>>()
            .join(",");
        let expr_str = (0..383).map(|_| "0.01").collect::<Vec<_>>().join(",");
        let row_obj = format!(
            "{{\"t_sec\":0.03333,\"head_pose_6d\":[1,0,0,0,1,0],\"expression_383\":[{expr_str}],\"openxr_68\":[{ox_str}],\"note\":null,\"ok\":true}}"
        );
        let parsed_obj = OpenXr68::from_gnm_json_row(&row_obj).expect("frame object row");
        assert!((parsed_obj.weights[12] - 0.88).abs() < 1e-6);
        assert!((parsed_obj.weights[24] - 0.61).abs() < 1e-6);
        assert!((parsed_obj.weights[63] - 0.44).abs() < 1e-6);
        assert_eq!(parsed_obj.weights[67], 1.0);

        // Shape 2: bare 68-float array
        let parsed_arr = OpenXr68::from_gnm_json_row(&format!("[{ox_str}]")).expect("bare array");
        assert_eq!(parsed_arr, parsed_obj);

        // Shape 3: named OpenXR weight dict (matches verify-persona-gnm-mapper.py format)
        let row_named = "{\"eyes_closed_l\":0.7,\"XR_FACE_PARAMETER_INDICES_JAW_DROP_ANDROID\":0.5,\"tongue_out\":1.2,\"extra\":false}";
        let parsed_named = OpenXr68::from_gnm_json_row(row_named).expect("named object row");
        assert!((parsed_named.weights[12] - 0.7).abs() < 1e-6);
        assert!((parsed_named.weights[24] - 0.5).abs() < 1e-6);
        assert_eq!(parsed_named.tongue_out(), 1.0);

        // Invalid inputs fail cleanly without panicking
        assert!(OpenXr68::from_gnm_json_row("").is_err());
        assert!(OpenXr68::from_gnm_json_row("[]").is_err());
        assert!(OpenXr68::from_gnm_json_row("[0.1, 0.2]").is_err());
        assert!(OpenXr68::from_gnm_json_row("{}").is_err());
        assert!(OpenXr68::from_gnm_json_row("{\"openxr_68\":[0.1]}").is_err());
        assert!(OpenXr68::from_gnm_json_row("{\"unknown\":1.0}").is_err());
        assert!(OpenXr68::from_gnm_json_row("[0] trailing").is_err());
        let deep = format!("{{\"skip\":{}}}", "[".repeat(40) + &"]".repeat(40));
        assert!(OpenXr68::from_gnm_json_row(&deep).is_err());
        assert!(OpenXr68::from_slice(&[0.0; 67]).is_err());
    }

    #[test]
    fn cross_verifies_sample_row_from_extract_gnm_script() {
        let script = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/extract_gnm_open_dataset.py");
        let output = std::process::Command::new("python3")
            .arg(&script)
            .arg("--emit-sample-row")
            .output()
            .expect("invoke scripts/extract_gnm_open_dataset.py --emit-sample-row");
        assert!(
            output.status.success(),
            "extractor failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let row = String::from_utf8(output.stdout).expect("UTF-8 sample row");
        assert!(!row.contains("identity_253"), "identity vector leaked into exported row");

        let parsed = OpenXr68::from_gnm_json_row(row.trim()).expect("parse extractor sample row");
        assert!(parsed.weights.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!((parsed.weights[0] - 0.78).abs() < 1e-6); // brow_lowerer_l
        assert!((parsed.weights[1] - 0.12).abs() < 1e-6); // brow_lowerer_r
        assert!((parsed.weights[12] - 0.91).abs() < 1e-6); // eyes_closed_l
        assert!((parsed.weights[13] - 0.08).abs() < 1e-6); // eyes_closed_r
        assert!((parsed.weights[24] - 0.64).abs() < 1e-6); // jaw_drop
        assert!((parsed.weights[32] - 0.85).abs() < 1e-6); // lip_corner_puller_l
        assert!((parsed.weights[33] - 0.22).abs() < 1e-6); // lip_corner_puller_r
        assert!((parsed.tongue_out() - 0.73).abs() < 1e-6);
        assert!((parsed.weights[64] - 0.41).abs() < 1e-6); // tongue_left
        assert!((parsed.weights[66] - 0.29).abs() < 1e-6); // tongue_up

        let muscles = parsed.to_face_muscle_state();
        assert!(muscles.values.iter().all(|v| v.is_finite()));
        assert!((muscles.values[10] - 0.91).abs() < 1e-6); // blink_l
        assert!((muscles.values[11] - 0.08).abs() < 1e-6); // blink_r
        assert!((muscles.values[57] - 0.64).abs() < 1e-6); // jaw_open
        assert!((muscles.values[62] - 0.73).abs() < 1e-6); // tongue_out
        assert!((muscles.values[63] - 0.41).abs() < 1e-6); // tongue_side
        assert!((muscles.values[64] - 0.29).abs() < 1e-6); // tongue_up
    }

    fn build_test_fpxr(frames: &[[f32; OPENXR_68_COUNT]], fps: f32, flags: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(FPXR6801_HEADER_BYTES + frames.len() * FPXR6801_FRAME_BYTES);
        out.extend_from_slice(FPXR6801_MAGIC);
        out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        out.extend_from_slice(&(OPENXR_68_COUNT as u32).to_le_bytes());
        out.extend_from_slice(&fps.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        for frame in frames {
            for &v in frame {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn fpxr6801_rejects_malformed_and_adversarial_buffers() {
        let frame0 = [0.25f32; OPENXR_68_COUNT];
        let valid = build_test_fpxr(&[frame0], 30.0, FPXR6801_FLAG_EYE_GAZE_POPULATED);
        assert_eq!(valid.len(), FPXR6801_HEADER_BYTES + FPXR6801_FRAME_BYTES);
        assert!(Fpxr68Clip::from_bytes(&valid).is_ok());

        // Truncated header
        assert_eq!(
            Fpxr68Clip::from_bytes(&[]),
            Err(Fpxr68Error::TruncatedHeader { got: 0 })
        );
        assert_eq!(
            Fpxr68Clip::from_bytes(&valid[..23]),
            Err(Fpxr68Error::TruncatedHeader { got: 23 })
        );

        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[7] = b'0';
        assert!(matches!(
            Fpxr68Clip::from_bytes(&bad_magic),
            Err(Fpxr68Error::InvalidMagic(_))
        ));

        // Channel count != 68
        let mut bad_ch = valid.clone();
        bad_ch[12..16].copy_from_slice(&67u32.to_le_bytes());
        assert_eq!(
            Fpxr68Clip::from_bytes(&bad_ch),
            Err(Fpxr68Error::InvalidChannelCount {
                expected: 68,
                got: 67
            })
        );

        // Zero frames
        let mut zero_frames = valid[..FPXR6801_HEADER_BYTES].to_vec();
        zero_frames[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            Fpxr68Clip::from_bytes(&zero_frames),
            Err(Fpxr68Error::ZeroFrames)
        );

        // Non-finite or non-positive fps
        for bad_fps in [0.0f32, -24.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut buf = valid.clone();
            buf[16..20].copy_from_slice(&bad_fps.to_le_bytes());
            assert!(
                matches!(Fpxr68Clip::from_bytes(&buf), Err(Fpxr68Error::InvalidFps { .. })),
                "expected InvalidFps for {bad_fps:?}"
            );
        }

        // Unknown flags
        for bad_flags in [0x2u32, 0x8000_0000, u32::MAX] {
            let mut buf = valid.clone();
            buf[20..24].copy_from_slice(&bad_flags.to_le_bytes());
            assert_eq!(
                Fpxr68Clip::from_bytes(&buf),
                Err(Fpxr68Error::UnknownFlags(bad_flags))
            );
        }

        // Overflow / gigantic frame_count without allocating
        let mut overflow = valid[..FPXR6801_HEADER_BYTES].to_vec();
        overflow[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            Fpxr68Clip::from_bytes(&overflow),
            Err(Fpxr68Error::SizeOverflow | Fpxr68Error::LengthMismatch { .. })
        ));

        // Truncated payload & trailing byte
        assert!(matches!(
            Fpxr68Clip::from_bytes(&valid[..valid.len() - 1]),
            Err(Fpxr68Error::LengthMismatch { .. })
        ));
        assert!(matches!(
            Fpxr68Clip::from_bytes(&valid[..valid.len() - 4]),
            Err(Fpxr68Error::LengthMismatch { .. })
        ));
        let mut trailing = valid.clone();
        trailing.push(0xAA);
        assert!(matches!(
            Fpxr68Clip::from_bytes(&trailing),
            Err(Fpxr68Error::LengthMismatch { .. })
        ));

        // Non-finite and out-of-range weights rejected strictly (no silent clamp)
        for bad_w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.001, 1.001] {
            let mut f = frame0;
            f[24] = bad_w;
            let buf = build_test_fpxr(&[f], 30.0, 0);
            assert!(
                matches!(
                    Fpxr68Clip::from_bytes(&buf),
                    Err(Fpxr68Error::InvalidWeight {
                        frame: 0,
                        channel: 24,
                        ..
                    })
                ),
                "expected InvalidWeight for {bad_w:?}"
            );
        }
    }

    #[test]
    fn fpxr6801_cross_language_round_trip_and_sampling() {
        let python_ok = std::process::Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !python_ok {
            eprintln!("skipping FPXR6801 python3 cross-language test: python3 unavailable");
            return;
        }
        let scripts_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
        let py_code = r#"
import sys
sys.path.insert(0, sys.argv[1])
import extract_gnm_open_dataset as g
row0 = g.build_sample_export_row()["openxr_68"]
row1 = [0.0] * g.OPENXR_FACE_BLENDSHAPES
row1[12] = 0.11  # eyes_closed_l
row1[24] = 0.24  # jaw_drop
row1[63] = 0.13  # tongue_out
blob = g.encode_fpxr6801([row0, row1], 24.0, flags=g.FPXR6801_FLAG_EYE_GAZE_POPULATED)
sys.stdout.buffer.write(blob)
"#;
        let output = std::process::Command::new("python3")
            .arg("-B")
            .arg("-c")
            .arg(py_code)
            .arg(&scripts_dir)
            .output()
            .expect("invoke python3 encode_fpxr6801");
        assert!(
            output.status.success(),
            "python3 encode_fpxr6801 failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let blob = output.stdout;
        assert_eq!(blob.len(), FPXR6801_HEADER_BYTES + 2 * FPXR6801_FRAME_BYTES);

        let clip = Fpxr68Clip::from_bytes(&blob).expect("decode Python FPXR6801 blob");
        assert!((clip.fps() - 24.0).abs() < 1e-6);
        assert_eq!(clip.flags(), FPXR6801_FLAG_EYE_GAZE_POPULATED);
        assert!(clip.eye_gaze_populated());
        assert_eq!(clip.frame_count(), 2);
        assert!(!clip.is_empty());
        assert!((clip.duration_sec() - (1.0 / 24.0)).abs() < 1e-6);
        assert!(clip.frame(2).is_none());

        // Byte-exact comparison against payload f32 words
        let f0 = clip.frame(0).expect("frame 0");
        let f1 = clip.frame(1).expect("frame 1");
        for ch in 0..OPENXR_68_COUNT {
            let off0 = FPXR6801_HEADER_BYTES + ch * 4;
            let expected0 = f32::from_le_bytes(blob[off0..off0 + 4].try_into().unwrap());
            assert_eq!(f0.weights[ch].to_bits(), expected0.to_bits());
            let off1 = off0 + FPXR6801_FRAME_BYTES;
            let expected1 = f32::from_le_bytes(blob[off1..off1 + 4].try_into().unwrap());
            assert_eq!(f1.weights[ch].to_bits(), expected1.to_bits());
        }

        // Sampling clamps out-of-bounds, rejects non-finite, interpolates linearly
        assert_eq!(clip.sample_at_time(f32::NAN), None);
        assert_eq!(clip.sample_at_time(f32::INFINITY), None);
        assert_eq!(clip.sample_at_time(f32::NEG_INFINITY), None);
        assert_eq!(clip.sample_at_time(-1.0), Some(*f0));
        assert_eq!(clip.sample_at_time(0.0), Some(*f0));
        assert_eq!(clip.sample_at_time(10.0), Some(*f1));
        assert_eq!(clip.sample_at_time(1.0 / 24.0), Some(*f1));

        let mid = clip.sample_at_time(0.5 / 24.0).expect("midpoint sample");
        assert!((mid.weights[12] - 0.5 * (f0.weights[12] + 0.11)).abs() < 1e-6);
        assert!((mid.weights[24] - 0.5 * (f0.weights[24] + 0.24)).abs() < 1e-6);
        assert!((mid.weights[63] - 0.5 * (f0.weights[63] + 0.13)).abs() < 1e-6);
    }

    #[test]
    fn openxr_blend_into_human_face_instinct_is_smooth_bounded_and_isolated() {
        let xr = OpenXr68::from_named_pairs([
            ("eyes_closed_l", 0.9),
            ("jaw_drop", 0.7),
            ("lip_corner_puller_l", 0.8),
            ("tongue_out", 0.65),
            ("eyes_look_left_l", 0.5),
        ]);
        let target = xr.to_face_muscle_state();
        let baseline = FaceMuscleState::sad();

        // weight 0.0 / NaN preserve baseline bit-for-bit
        let mut st0 = baseline;
        xr.blend_into_face_muscle_state(&mut st0, 0.0);
        assert_eq!(st0, baseline);
        xr.blend_into_face_muscle_state(&mut st0, f32::NAN);
        assert_eq!(st0, baseline);

        // weight 1.0 matches to_face_muscle_state() bit-for-bit
        let mut st1 = baseline;
        xr.blend_into_face_muscle_state(&mut st1, 1.0);
        assert_eq!(st1, target);

        // weight 0.5 interpolates smoothly without NaNs
        let mut st_half = baseline;
        xr.blend_into_face_muscle_state(&mut st_half, 0.5);
        assert!(st_half.values.iter().all(|v| v.is_finite()));
        assert!((st_half.values[10] - 0.5 * (baseline.values[10] + target.values[10])).abs() < 1e-6);
        assert!((st_half.values[57] - 0.5 * (baseline.values[57] + target.values[57])).abs() < 1e-6);
        assert!((st_half.values[62] - 0.5 * (baseline.values[62] + target.values[62])).abs() < 1e-6);

        // step_face_instinct_checked rejects non-human rig classes with zero mutation
        let model = FaceInstinct::train_default_starter();
        let ctx = FaceContext::default();
        let mut guarded = baseline;
        assert!(
            xr.step_face_instinct_checked(&model, &RigClass::BipedCore, &ctx, 1.0, &mut guarded, 1.0 / 60.0)
                .is_err()
        );
        assert_eq!(guarded, baseline);

        // weight 0.0 matches FaceInstinct::step_checked bit-for-bit
        let mut a = FaceMuscleState::neutral();
        let mut b = FaceMuscleState::neutral();
        model
            .step_checked(&RigClass::BipedFace, &ctx, &mut a, 1.0 / 60.0)
            .expect("base step");
        xr.step_face_instinct_checked(&model, &RigClass::BipedFace, &ctx, 0.0, &mut b, 1.0 / 60.0)
            .expect("blend 0 step");
        assert_eq!(a, b);

        // weight 1.0 converges smoothly to OpenXr68 target on BipedFace
        let mut played = FaceMuscleState::neutral();
        for _ in 0..60 {
            xr.step_face_instinct_checked(&model, &RigClass::BipedFace, &ctx, 1.0, &mut played, 1.0 / 60.0)
                .expect("blend 1 step");
        }
        assert!(played.values.iter().all(|v| v.is_finite()));
        assert!((played.values[10] - 0.9).abs() < 1e-3);
        assert!((played.values[57] - 0.7).abs() < 1e-3);
        assert!((played.values[62] - 0.65).abs() < 1e-3);
    }
}
