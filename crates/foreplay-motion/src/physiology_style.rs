// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
#![forbid(unsafe_code)]

//! Live physiology, fatigue, age, pain, and carried-load conditioning bridge.
//!
//! Translates a lightweight [`PhysiologySnapshot`] (decoupled from any external
//! physiology crate) into Instinct FLOW's 12D [`StyleVector`] and kinematic
//! [`StrideModulation`], with frame-rate-independent exponential smoothing and
//! zero heap allocations on the per-tick path.

use crate::control::Wish;
use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::style_cond::PostureBias;
use bevy_math::Vec3;

/// Number of localized muscular fatigue channels in [`PhysiologySnapshot`].
///
/// Index order:
/// - `0`: ankle
/// - `1`: knee
/// - `2`: trunk
/// - `3`: shoulder
/// - `4`: elbow
/// - `5`: grip
/// - `6`: general
pub const FATIGUE_GROUP_COUNT: usize = 7;

const DEFAULT_RESTING_HR_BPM: f32 = 64.0;
const DEFAULT_HEART_RATE_BPM: f32 = 68.0;
const DEFAULT_MAX_HR_BPM: f32 = 190.0;
const DEFAULT_SPO2: f32 = 0.985;
const DEFAULT_LACTATE_MMOL: f32 = 1.1;
const DEFAULT_CORE_TEMP_C: f32 = 37.0;
const DEFAULT_AGE_YEARS: f32 = 28.0;
const DEFAULT_BODY_MASS_KG: f32 = 72.0;
const DEFAULT_CONFIDENCE: f32 = 0.5;
const DEFAULT_TAU_S: f32 = 0.35;

const MIN_BREATH_HZ: f32 = 0.22;
const MAX_BREATH_HZ: f32 = 0.85;
const REST_BREATH_DEPTH: f32 = 0.18;

const MIN_STRIDE_SCALE: f32 = 0.42;
const MIN_CADENCE_SCALE: f32 = 0.50;
const MAX_TORSO_STOOP_RAD: f32 = 0.55;
const MAX_HEAD_DROOP_RAD: f32 = 0.45;

/// Locomotion/postural weighting over the 7 fatigue groups (sums to `1.0`).
const FATIGUE_GROUP_WEIGHTS: [f32; FATIGUE_GROUP_COUNT] = [
    0.16, // ankle
    0.20, // knee
    0.18, // trunk
    0.08, // shoulder
    0.05, // elbow
    0.03, // grip
    0.30, // general
];

/// Pure physiological and affective input snapshot for motion conditioning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiologySnapshot {
    pub heart_rate_bpm: f32,
    pub resting_hr_bpm: f32,
    pub max_hr_bpm: f32,
    /// Arterial oxygen saturation fraction (`0.0..=1.0`).
    pub spo2: f32,
    /// Blood lactate concentration in `mmol/L`.
    pub lactate_mmol: f32,
    /// Core body temperature in degrees Celsius.
    pub core_temp_c: f32,
    /// Localized fatigue fractions (`0.0..=1.0`) in order:
    /// `[ankle, knee, trunk, shoulder, elbow, grip, general]`.
    pub fatigue_groups: [f32; FATIGUE_GROUP_COUNT],
    /// Left-side pain/injury intensity (`0.0..=1.0`).
    pub pain_left: f32,
    /// Right-side pain/injury intensity (`0.0..=1.0`).
    pub pain_right: f32,
    /// Chronological age in years (nominally `18.0..=90.0`).
    pub age_years: f32,
    /// External carried load in kilograms.
    pub carried_load_kg: f32,
    /// Unladen body mass in kilograms.
    pub body_mass_kg: f32,
    pub fear: f32,
    pub anger: f32,
    pub sadness: f32,
    pub joy: f32,
    pub confidence: f32,
    pub martial_tension: f32,
}

impl Default for PhysiologySnapshot {
    #[inline]
    fn default() -> Self {
        Self {
            heart_rate_bpm: DEFAULT_HEART_RATE_BPM,
            resting_hr_bpm: DEFAULT_RESTING_HR_BPM,
            max_hr_bpm: DEFAULT_MAX_HR_BPM,
            spo2: DEFAULT_SPO2,
            lactate_mmol: DEFAULT_LACTATE_MMOL,
            core_temp_c: DEFAULT_CORE_TEMP_C,
            fatigue_groups: [0.0; FATIGUE_GROUP_COUNT],
            pain_left: 0.0,
            pain_right: 0.0,
            age_years: DEFAULT_AGE_YEARS,
            carried_load_kg: 0.0,
            body_mass_kg: DEFAULT_BODY_MASS_KG,
            fear: 0.0,
            anger: 0.0,
            sadness: 0.0,
            joy: 0.0,
            confidence: DEFAULT_CONFIDENCE,
            martial_tension: 0.0,
        }
    }
}

/// Kinematic gait, posture, asymmetry, and breathing modulation outputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrideModulation {
    pub stride_length_scale: f32,
    pub cadence_scale: f32,
    /// Forward sagittal trunk stoop in radians (`>= 0`).
    pub torso_stoop_rad: f32,
    /// Forward head droop in radians (`>= 0`).
    pub head_droop_rad: f32,
    pub arm_swing_scale: f32,
    pub knee_lift_scale: f32,
    /// Signed limp asymmetry (`-1.0..=1.0`): positive favors/limps left,
    /// negative favors/limps right.
    pub asymmetric_limp: f32,
    /// Respiratory cycle frequency in Hz (`0.22..=0.85`).
    pub breath_hz: f32,
    /// Normalized respiratory depth (`0.0..=1.0`).
    pub breath_depth: f32,
}

impl Default for StrideModulation {
    #[inline]
    fn default() -> Self {
        Self {
            stride_length_scale: 1.0,
            cadence_scale: 1.0,
            torso_stoop_rad: 0.0,
            head_droop_rad: 0.0,
            arm_swing_scale: 1.0,
            knee_lift_scale: 1.0,
            asymmetric_limp: 0.0,
            breath_hz: MIN_BREATH_HZ,
            breath_depth: REST_BREATH_DEPTH,
        }
    }
}

impl StrideModulation {
    #[inline]
    #[must_use]
    fn lerp(self, other: Self, t: f32) -> Self {
        let k = t.clamp(0.0, 1.0);
        Self {
            stride_length_scale: lerp_f32(self.stride_length_scale, other.stride_length_scale, k),
            cadence_scale: lerp_f32(self.cadence_scale, other.cadence_scale, k),
            torso_stoop_rad: lerp_f32(self.torso_stoop_rad, other.torso_stoop_rad, k),
            head_droop_rad: lerp_f32(self.head_droop_rad, other.head_droop_rad, k),
            arm_swing_scale: lerp_f32(self.arm_swing_scale, other.arm_swing_scale, k),
            knee_lift_scale: lerp_f32(self.knee_lift_scale, other.knee_lift_scale, k),
            asymmetric_limp: lerp_f32(self.asymmetric_limp, other.asymmetric_limp, k)
                .clamp(-1.0, 1.0),
            breath_hz: lerp_f32(self.breath_hz, other.breath_hz, k)
                .clamp(MIN_BREATH_HZ, MAX_BREATH_HZ),
            breath_depth: lerp_f32(self.breath_depth, other.breath_depth, k).clamp(0.0, 1.0),
        }
    }
}

/// Stateful, frame-rate-independent bridge from [`PhysiologySnapshot`] to
/// [`StyleVector`] and [`StrideModulation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiologyStyleBridge {
    tau_s: f32,
    style: StyleVector,
    modulation: StrideModulation,
}

impl Default for PhysiologyStyleBridge {
    #[inline]
    fn default() -> Self {
        Self::new(DEFAULT_TAU_S)
    }
}

impl PhysiologyStyleBridge {
    /// Create a bridge with exponential smoothing time constant `tau_s` (seconds).
    ///
    /// Initialized to the healthy rested baseline snapshot. Non-finite `tau_s`
    /// falls back to `0.35 s`; negative values clamp to `0.0` (instant snap).
    #[inline]
    #[must_use]
    pub fn new(tau_s: f32) -> Self {
        let tau = if tau_s.is_finite() {
            tau_s.max(0.0)
        } else {
            DEFAULT_TAU_S
        };
        let (style, modulation) = Self::map_instant(&PhysiologySnapshot::default());
        Self { tau_s: tau, style, modulation }
    }

    /// Snap the smoothed state immediately to `snap`.
    #[inline]
    pub fn reset(&mut self, snap: &PhysiologySnapshot) {
        let (style, modulation) = Self::map_instant(snap);
        self.style = style;
        self.modulation = modulation;
    }

    /// Current smoothed [`StyleVector`].
    #[inline]
    #[must_use]
    pub fn style(&self) -> StyleVector {
        self.style
    }

    /// Current smoothed [`StrideModulation`].
    #[inline]
    #[must_use]
    pub fn modulation(&self) -> StrideModulation {
        self.modulation
    }

    /// Pure stateless biomechanical mapping from [`PhysiologySnapshot`] to
    /// `(StyleVector, StrideModulation)`.
    ///
    /// All non-finite fields are sanitized to safe physiological baselines
    /// before evaluation, guaranteeing finite clamped outputs.
    #[must_use]
    pub fn map_instant(snap: &PhysiologySnapshot) -> (StyleVector, StrideModulation) {
        // Cardiovascular reserve fraction: (hr - rest) / (max - rest).
        let rest_hr = clean_clamp(snap.resting_hr_bpm, 30.0, 160.0, DEFAULT_RESTING_HR_BPM);
        let max_hr = clean_clamp(snap.max_hr_bpm, rest_hr + 10.0, 230.0, DEFAULT_MAX_HR_BPM);
        let hr = clean_clamp(snap.heart_rate_bpm, rest_hr * 0.5, max_hr, rest_hr);
        let hr_reserve = ((hr - rest_hr) / (max_hr - rest_hr)).clamp(0.0, 1.0);

        // Blood lactate (1..=16 mmol/L), core temperature (37.0..=40.5 C), and hypoxia (SpO2 < 0.94).
        let lactate = clean_clamp(snap.lactate_mmol, 0.0, 30.0, DEFAULT_LACTATE_MMOL);
        let lactate_norm = ((lactate - 1.0) / 15.0).clamp(0.0, 1.0);

        let core_temp = clean_clamp(snap.core_temp_c, 32.0, 43.0, DEFAULT_CORE_TEMP_C);
        let thermal_norm = ((core_temp - 37.0) / 3.5).clamp(0.0, 1.0);

        let spo2 = clean_clamp(snap.spo2, 0.0, 1.0, DEFAULT_SPO2);
        let hypoxia = ((0.94 - spo2) / 0.24).clamp(0.0, 1.0);

        // Localized 7-group fatigue: [ankle, knee, trunk, shoulder, elbow, grip, general].
        let mut g = [0.0f32; FATIGUE_GROUP_COUNT];
        let mut weighted_group_fatigue = 0.0f32;
        for i in 0..FATIGUE_GROUP_COUNT {
            let v = clean_unit(snap.fatigue_groups[i]);
            g[i] = v;
            weighted_group_fatigue += v * FATIGUE_GROUP_WEIGHTS[i];
        }
        weighted_group_fatigue = weighted_group_fatigue.clamp(0.0, 1.0);

        let lower_limb_fatigue = (0.45 * g[0] + 0.55 * g[1]).clamp(0.0, 1.0);
        let trunk_fatigue = (0.65 * g[2] + 0.35 * g[6]).clamp(0.0, 1.0);
        let upper_limb_fatigue = (0.50 * g[3] + 0.35 * g[4] + 0.15 * g[5]).clamp(0.0, 1.0);

        // Combined physiological fatigue with hypoxia compounding.
        let metabolic_strain = (0.34 * hr_reserve
            + 0.32 * lactate_norm
            + 0.14 * thermal_norm
            + 0.20 * hypoxia)
            .clamp(0.0, 1.0);
        let fatigue_base = 0.52 * weighted_group_fatigue + 0.48 * metabolic_strain;
        let fatigue =
            (fatigue_base + hypoxia * (0.28 + 0.20 * (1.0 - fatigue_base))).clamp(0.0, 1.0);

        // Carried load normalized to body mass (safe against zero/negative mass).
        let body_mass = clean(snap.body_mass_kg, DEFAULT_BODY_MASS_KG);
        let carried_load = clean(snap.carried_load_kg, 0.0).max(0.0);
        let load_ratio = if body_mass > 1e-3 {
            (carried_load / body_mass).clamp(0.0, 1.5)
        } else {
            0.0
        };
        let heaviness = (load_ratio / 0.50).clamp(0.0, 1.0);

        // Chronological age normalized across 18..=90 years.
        let age_years = clean_clamp(snap.age_years, 0.0, 120.0, DEFAULT_AGE_YEARS);
        let age = ((age_years - 18.0) / 72.0).clamp(0.0, 1.0);

        // Unilateral pain drives injury channels and signed limp asymmetry.
        let pain_left = clean_unit(snap.pain_left);
        let pain_right = clean_unit(snap.pain_right);
        let pain_max = pain_left.max(pain_right);
        let asymmetric_limp = (pain_left - pain_right).clamp(-1.0, 1.0);

        let style = StyleVector {
            fatigue,
            fear: clean_unit(snap.fear),
            confidence: clean_unit(snap.confidence),
            anger: clean_unit(snap.anger),
            sadness: clean_unit(snap.sadness),
            joy: clean_unit(snap.joy),
            injured_left: pain_left,
            injured_right: pain_right,
            age,
            heaviness,
            superhero_power: 0.0,
            martial_tension: clean_unit(snap.martial_tension),
        };

        // Biomechanical stride and posture modulation.
        let stride_length_scale = (1.0
            - 0.24 * fatigue
            - 0.14 * lower_limb_fatigue
            - 0.18 * heaviness
            - 0.16 * age
            - 0.22 * pain_max)
            .clamp(MIN_STRIDE_SCALE, 1.05);

        let cadence_scale = (1.0
            - 0.18 * fatigue
            - 0.10 * heaviness
            - 0.18 * age
            - 0.18 * pain_max)
            .clamp(MIN_CADENCE_SCALE, 1.05);

        let torso_stoop_rad = (0.19 * fatigue
            + 0.09 * trunk_fatigue
            + 0.16 * heaviness
            + 0.13 * age
            + 0.06 * pain_max)
            .clamp(0.0, MAX_TORSO_STOOP_RAD);

        let head_droop_rad = (0.17 * fatigue
            + 0.07 * trunk_fatigue
            + 0.08 * heaviness
            + 0.09 * age
            + 0.04 * pain_max)
            .clamp(0.0, MAX_HEAD_DROOP_RAD);

        let arm_swing_scale = (1.0
            - 0.28 * fatigue
            - 0.22 * upper_limb_fatigue
            - 0.14 * heaviness
            - 0.12 * age)
            .clamp(0.30, 1.05);

        let knee_lift_scale = (1.0
            - 0.26 * fatigue
            - 0.22 * lower_limb_fatigue
            - 0.12 * heaviness
            - 0.14 * age
            - 0.18 * pain_max)
            .clamp(0.35, 1.05);

        let breath_drive = (0.42 * hr_reserve
            + 0.30 * lactate_norm
            + 0.12 * thermal_norm
            + 0.38 * hypoxia
            + 0.16 * weighted_group_fatigue
            + 0.08 * heaviness)
            .clamp(0.0, 1.0);
        let breath_hz =
            (MIN_BREATH_HZ + (MAX_BREATH_HZ - MIN_BREATH_HZ) * breath_drive)
                .clamp(MIN_BREATH_HZ, MAX_BREATH_HZ);
        let breath_depth =
            (REST_BREATH_DEPTH + (1.0 - REST_BREATH_DEPTH) * breath_drive).clamp(0.0, 1.0);

        let modulation = StrideModulation {
            stride_length_scale,
            cadence_scale,
            torso_stoop_rad,
            head_droop_rad,
            arm_swing_scale,
            knee_lift_scale,
            asymmetric_limp,
            breath_hz,
            breath_depth,
        };

        (style, modulation)
    }

    /// Advance the smoothed bridge state by `dt_s` seconds toward `snap`.
    ///
    /// Uses exact exponential filtering `alpha = 1 - exp(-dt_s / tau_s)` so
    /// convergence is independent of frame rate. Zero heap allocations.
    #[inline]
    pub fn update(
        &mut self,
        snap: &PhysiologySnapshot,
        dt_s: f32,
    ) -> (StyleVector, StrideModulation) {
        let (target_style, target_mod) = Self::map_instant(snap);
        let alpha = smoothing_alpha(dt_s, self.tau_s);
        if alpha >= 1.0 {
            self.style = target_style;
            self.modulation = target_mod;
        } else if alpha > 0.0 {
            self.style = self.style.lerp(target_style, alpha);
            self.modulation = self.modulation.lerp(target_mod, alpha);
        }
        (self.style, self.modulation)
    }
}

/// Scale a [`Wish`]'s horizontal ground velocity by `stride_length_scale * cadence_scale`.
///
/// Preserves vertical component and finite facing yaw, sanitizing any non-finite input.
#[inline]
#[must_use]
pub fn modulate_wish(wish: &Wish, m: &StrideModulation) -> Wish {
    let stride = clean_clamp(m.stride_length_scale, 0.0, 2.0, 1.0);
    let cadence = clean_clamp(m.cadence_scale, 0.0, 2.0, 1.0);
    let speed_scale = stride * cadence;
    let vx = clean(wish.velocity.x, 0.0) * speed_scale;
    let vy = clean(wish.velocity.y, 0.0);
    let vz = clean(wish.velocity.z, 0.0) * speed_scale;
    let facing = wish.facing.filter(|yaw| yaw.is_finite());
    Wish { velocity: Vec3::new(vx, vy, vz), facing }
}

/// Blend physiological [`StrideModulation`] onto a baseline [`PostureBias`].
///
/// Adds forward stoop, head droop, coupled shoulder drop, lateral limp lean
/// (matching [`PostureBias::from_style`]'s sign convention: positive leans right
/// to guard an injured left side), and multiplies stride/cadence scales, with
/// safe clamping.
#[inline]
#[must_use]
pub fn blend_posture_bias(base: &PostureBias, m: &StrideModulation) -> PostureBias {
    let stoop = clean_clamp(m.torso_stoop_rad, 0.0, MAX_TORSO_STOOP_RAD, 0.0);
    let droop = clean_clamp(m.head_droop_rad, 0.0, MAX_HEAD_DROOP_RAD, 0.0);
    let stride = clean_clamp(m.stride_length_scale, 0.25, 1.5, 1.0);
    let cadence = clean_clamp(m.cadence_scale, 0.25, 1.5, 1.0);
    let limp = clean_clamp(m.asymmetric_limp, -1.0, 1.0, 0.0);

    PostureBias {
        spine_lean_rad: (clean(base.spine_lean_rad, 0.0) + stoop)
            .clamp(-0.25, MAX_TORSO_STOOP_RAD),
        shoulder_drop: (clean(base.shoulder_drop, 0.0) + 0.09 * stoop).clamp(-0.045, 0.080),
        stride_scale: (clean(base.stride_scale, 1.0) * stride).clamp(MIN_STRIDE_SCALE, 1.35),
        head_pitch_rad: (clean(base.head_pitch_rad, 0.0) + droop)
            .clamp(-0.35, MAX_HEAD_DROOP_RAD),
        cadence_scale: (clean(base.cadence_scale, 1.0) * cadence).clamp(MIN_CADENCE_SCALE, 1.35),
        lateral_lean_rad: (clean(base.lateral_lean_rad, 0.0) + 0.18 * limp).clamp(-0.22, 0.22),
    }
}

#[inline]
fn clean(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    clean(v, fallback).clamp(lo, hi)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothing_alpha(dt_s: f32, tau_s: f32) -> f32 {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return 0.0;
    }
    if tau_s <= 1e-6 {
        return 1.0;
    }
    (1.0 - (-dt_s / tau_s).exp()).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exhausted_sprint() -> PhysiologySnapshot {
        PhysiologySnapshot {
            heart_rate_bpm: 186.0,
            resting_hr_bpm: 64.0,
            max_hr_bpm: 190.0,
            spo2: 0.93,
            lactate_mmol: 14.5,
            core_temp_c: 39.6,
            fatigue_groups: [0.80, 0.88, 0.72, 0.55, 0.45, 0.35, 0.85],
            ..PhysiologySnapshot::default()
        }
    }

    #[test]
    fn rested_baseline_vs_exhausted_sprint() {
        let rested = PhysiologySnapshot::default();
        let (s_rest, m_rest) = PhysiologyStyleBridge::map_instant(&rested);
        let (s_ex, m_ex) = PhysiologyStyleBridge::map_instant(&exhausted_sprint());

        assert!(s_rest.fatigue < 0.05, "rested fatigue={}", s_rest.fatigue);
        assert!(s_ex.fatigue > 0.70, "exhausted fatigue={}", s_ex.fatigue);
        assert!(m_ex.stride_length_scale < m_rest.stride_length_scale - 0.20);
        assert!(m_ex.cadence_scale < m_rest.cadence_scale - 0.10);
        assert!(m_ex.knee_lift_scale < m_rest.knee_lift_scale - 0.25);
        assert!(m_ex.arm_swing_scale < m_rest.arm_swing_scale - 0.25);
        assert!(m_ex.torso_stoop_rad > m_rest.torso_stoop_rad + 0.18);
        assert!(m_ex.head_droop_rad > m_rest.head_droop_rad + 0.15);
        assert!(m_rest.breath_hz >= 0.22 && m_rest.breath_hz < 0.30);
        assert!(m_ex.breath_hz > 0.70 && m_ex.breath_hz <= 0.85);
        assert!(m_ex.breath_depth > 0.80 && m_ex.breath_depth <= 1.0);
    }

    #[test]
    fn unilateral_pain_drives_limp_sign_and_injury_channels() {
        let left_hurt = PhysiologySnapshot { pain_left: 0.75, pain_right: 0.0, ..PhysiologySnapshot::default() };
        let right_hurt = PhysiologySnapshot { pain_left: 0.0, pain_right: 0.75, ..PhysiologySnapshot::default() };

        let (sl, ml) = PhysiologyStyleBridge::map_instant(&left_hurt);
        let (sr, mr) = PhysiologyStyleBridge::map_instant(&right_hurt);

        assert!((sl.injured_left - 0.75).abs() < 1e-6);
        assert_eq!(sl.injured_right, 0.0);
        assert!(ml.asymmetric_limp > 0.70);

        assert_eq!(sr.injured_left, 0.0);
        assert!((sr.injured_right - 0.75).abs() < 1e-6);
        assert!(mr.asymmetric_limp < -0.70);
        assert!((ml.asymmetric_limp + mr.asymmetric_limp).abs() < 1e-6);

        let balanced = PhysiologySnapshot { pain_left: 0.5, pain_right: 0.5, ..PhysiologySnapshot::default() };
        let (_, mb) = PhysiologyStyleBridge::map_instant(&balanced);
        assert!(mb.asymmetric_limp.abs() < 1e-6);
    }

    #[test]
    fn elderly_stoops_and_slows_cadence_relative_to_young() {
        let young = PhysiologySnapshot { age_years: 25.0, ..PhysiologySnapshot::default() };
        let elder = PhysiologySnapshot { age_years: 80.0, ..PhysiologySnapshot::default() };

        let (sy, my) = PhysiologyStyleBridge::map_instant(&young);
        let (se, me) = PhysiologyStyleBridge::map_instant(&elder);

        assert!(se.age > 0.80 && sy.age < 0.15);
        assert!(me.torso_stoop_rad > my.torso_stoop_rad + 0.08);
        assert!(me.head_droop_rad > my.head_droop_rad + 0.05);
        assert!(me.cadence_scale < my.cadence_scale - 0.10);
        assert!(me.stride_length_scale < my.stride_length_scale - 0.10);
    }

    #[test]
    fn heavy_load_increases_heaviness_and_forward_lean() {
        let unloaded = PhysiologySnapshot::default();
        let loaded = PhysiologySnapshot { carried_load_kg: 25.0, ..PhysiologySnapshot::default() };

        let (su, mu) = PhysiologyStyleBridge::map_instant(&unloaded);
        let (sl, ml) = PhysiologyStyleBridge::map_instant(&loaded);

        assert_eq!(su.heaviness, 0.0);
        assert!(sl.heaviness > 0.60 && sl.heaviness <= 1.0);
        assert!(ml.torso_stoop_rad > mu.torso_stoop_rad + 0.09);
        assert!(ml.stride_length_scale < mu.stride_length_scale - 0.10);
        assert!(ml.cadence_scale < mu.cadence_scale - 0.05);
    }

    #[test]
    fn hypoxia_compounds_fatigue_and_breathing() {
        let normoxic = PhysiologySnapshot {
            heart_rate_bpm: 130.0,
            lactate_mmol: 4.5,
            spo2: 0.98,
            ..PhysiologySnapshot::default()
        };
        let hypoxic = PhysiologySnapshot { spo2: 0.85, ..normoxic };

        let (sn, mn) = PhysiologyStyleBridge::map_instant(&normoxic);
        let (sh, mh) = PhysiologyStyleBridge::map_instant(&hypoxic);

        assert!(sh.fatigue > sn.fatigue + 0.15);
        assert!(mh.breath_hz > mn.breath_hz + 0.07);
        assert!(mh.breath_depth > mn.breath_depth + 0.10);
    }

    #[test]
    fn temporal_smoothing_converges_independently_of_dt() {
        let target = exhausted_sprint();
        let (target_style, target_mod) = PhysiologyStyleBridge::map_instant(&target);

        let mut coarse = PhysiologyStyleBridge::new(0.40);
        let mut fine = PhysiologyStyleBridge::new(0.40);

        for _ in 0..10 {
            coarse.update(&target, 0.05);
        }
        for _ in 0..50 {
            fine.update(&target, 0.01);
        }

        assert!((coarse.style().fatigue - fine.style().fatigue).abs() < 1e-4);
        assert!((coarse.modulation().breath_hz - fine.modulation().breath_hz).abs() < 1e-4);
        assert!(coarse.style().fatigue > 0.45 && coarse.style().fatigue < target_style.fatigue);

        for _ in 0..200 {
            coarse.update(&target, 0.05);
        }
        assert!((coarse.style().fatigue - target_style.fatigue).abs() < 1e-4);
        assert!((coarse.modulation().stride_length_scale - target_mod.stride_length_scale).abs() < 1e-4);

        let mut snapped = PhysiologyStyleBridge::default();
        snapped.reset(&target);
        assert_eq!(snapped.style(), target_style);
        assert_eq!(snapped.modulation(), target_mod);
    }

    #[test]
    fn modulate_wish_and_blend_posture_bias_behave_correctly() {
        let wish = Wish { velocity: Vec3::new(3.0, 0.5, -4.0), facing: Some(1.25) };
        let m = StrideModulation {
            stride_length_scale: 0.80,
            cadence_scale: 0.75,
            torso_stoop_rad: 0.20,
            head_droop_rad: 0.15,
            arm_swing_scale: 0.70,
            knee_lift_scale: 0.70,
            asymmetric_limp: 0.50,
            breath_hz: 0.60,
            breath_depth: 0.80,
        };
        let out_wish = modulate_wish(&wish, &m);
        let expected_scale = 0.80 * 0.75;
        assert!((out_wish.velocity.x - 3.0 * expected_scale).abs() < 1e-6);
        assert!((out_wish.velocity.y - 0.5).abs() < 1e-6);
        assert!((out_wish.velocity.z - (-4.0) * expected_scale).abs() < 1e-6);
        assert_eq!(out_wish.facing, Some(1.25));

        let base = PostureBias::default();
        let blended = blend_posture_bias(&base, &m);
        assert!((blended.spine_lean_rad - 0.20).abs() < 1e-6);
        assert!((blended.head_pitch_rad - 0.15).abs() < 1e-6);
        assert!(blended.shoulder_drop > 0.01);
        assert!((blended.stride_scale - 0.80).abs() < 1e-6);
        assert!((blended.cadence_scale - 0.75).abs() < 1e-6);
        assert!((blended.lateral_lean_rad - 0.09).abs() < 1e-6);

        let identity = blend_posture_bias(&base, &StrideModulation::default());
        assert_eq!(identity, base);
    }

    #[test]
    fn blend_posture_bias_preserves_extreme_map_instant_bounds() {
        let extreme = PhysiologySnapshot {
            heart_rate_bpm: 190.0,
            resting_hr_bpm: 64.0,
            max_hr_bpm: 190.0,
            spo2: 0.70,
            lactate_mmol: 16.0,
            core_temp_c: 40.5,
            fatigue_groups: [1.0; FATIGUE_GROUP_COUNT],
            pain_left: 1.0,
            age_years: 90.0,
            carried_load_kg: 40.0,
            body_mass_kg: 72.0,
            ..PhysiologySnapshot::default()
        };
        let (_, m) = PhysiologyStyleBridge::map_instant(&extreme);
        let blended = blend_posture_bias(&PostureBias::default(), &m);
        assert!((m.torso_stoop_rad - MAX_TORSO_STOOP_RAD).abs() < 1e-6);
        assert!((m.stride_length_scale - MIN_STRIDE_SCALE).abs() < 1e-6);
        assert!((m.cadence_scale - MIN_CADENCE_SCALE).abs() < 1e-6);
        assert!((blended.spine_lean_rad - m.torso_stoop_rad).abs() < 1e-6);
        assert!((blended.head_pitch_rad - m.head_droop_rad).abs() < 1e-6);
        assert!((blended.stride_scale - m.stride_length_scale).abs() < 1e-6);
        assert!((blended.cadence_scale - m.cadence_scale).abs() < 1e-6);
    }

    #[test]
    fn non_finite_and_zero_mass_inputs_are_sanitized() {
        let bad = PhysiologySnapshot {
            heart_rate_bpm: f32::NAN,
            resting_hr_bpm: f32::INFINITY,
            max_hr_bpm: f32::NEG_INFINITY,
            spo2: f32::NAN,
            lactate_mmol: f32::INFINITY,
            core_temp_c: f32::NAN,
            fatigue_groups: [f32::NAN; FATIGUE_GROUP_COUNT],
            pain_left: f32::INFINITY,
            pain_right: f32::NEG_INFINITY,
            age_years: f32::NAN,
            carried_load_kg: 20.0,
            body_mass_kg: 0.0,
            fear: f32::NAN,
            anger: f32::INFINITY,
            sadness: f32::NEG_INFINITY,
            joy: f32::NAN,
            confidence: f32::NAN,
            martial_tension: f32::INFINITY,
        };
        let (style, m) = PhysiologyStyleBridge::map_instant(&bad);
        assert!(style.as_array().iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        assert_eq!(style.heaviness, 0.0);
        assert!(m.stride_length_scale.is_finite());
        assert!(m.cadence_scale.is_finite());
        assert!(m.torso_stoop_rad.is_finite());
        assert!(m.head_droop_rad.is_finite());
        assert!(m.arm_swing_scale.is_finite());
        assert!(m.knee_lift_scale.is_finite());
        assert!(m.asymmetric_limp.is_finite() && m.asymmetric_limp.abs() <= 1.0);
        assert!(m.breath_hz.is_finite() && m.breath_hz >= 0.22 && m.breath_hz <= 0.85);
        assert!(m.breath_depth.is_finite() && m.breath_depth >= 0.0 && m.breath_depth <= 1.0);

        let mut bridge = PhysiologyStyleBridge::new(f32::NAN);
        let (s2, m2) = bridge.update(&bad, f32::NAN);
        assert!(s2.as_array().iter().all(|v| v.is_finite()));
        assert!(m2.breath_hz.is_finite());

        let bad_wish = Wish { velocity: Vec3::new(f32::NAN, 0.0, f32::INFINITY), facing: Some(f32::NAN) };
        let clean_wish = modulate_wish(&bad_wish, &m);
        assert!(clean_wish.velocity.is_finite());
        assert_eq!(clean_wish.facing, None);
    }

    #[test]
    fn emotions_map_clamped_into_style_vector() {
        let snap = PhysiologySnapshot {
            fear: 1.4,
            anger: -0.2,
            sadness: 0.35,
            joy: 0.80,
            confidence: 0.65,
            martial_tension: 0.90,
            ..PhysiologySnapshot::default()
        };
        let (style, _) = PhysiologyStyleBridge::map_instant(&snap);
        assert_eq!(style.fear, 1.0);
        assert_eq!(style.anger, 0.0);
        assert!((style.sadness - 0.35).abs() < 1e-6);
        assert!((style.joy - 0.80).abs() < 1e-6);
        assert!((style.confidence - 0.65).abs() < 1e-6);
        assert!((style.martial_tension - 0.90).abs() < 1e-6);
    }
}
