// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! EMG-prior full-body muscle recruitment and constant-volume fusiform bulge.
//!
//! Models 24 bilateral prime movers driven by signed joint torques using
//! asymmetric first-order neuromuscular activation dynamics
//! (`TAU_ACT_S = 0.015 s` rise vs `TAU_DEACT_S = 0.050 s` decay), symmetric
//! agonist/antagonist stabilizing co-contraction (`~18%`), exact
//! constant-volume fusiform scaling (`L * R^2 == 1.0`), load-bearing postural
//! chain recruitment, and physiological fatigue/lactate/hyperemia coupling.
//!
//! Crate-level `#![forbid(unsafe_code)]` applies. Every call runs entirely on
//! the stack with zero heap allocations and zero panicking unwraps.

use bevy_math::Vec3;
use std::f32::consts::TAU;

/// Fast neuromuscular activation rise time constant (seconds).
pub const TAU_ACT_S: f32 = 0.015;
/// Slower neuromuscular deactivation decay time constant (seconds).
pub const TAU_DEACT_S: f32 = 0.050;
/// Fiber length-ratio filter time constant (seconds).
const TAU_LEN_S: f32 = 0.025;
/// Micro-tremor envelope smoothing time constant (seconds).
const TAU_TREMOR_S: f32 = 0.120;
/// Hyperemia ("vascular pump") onset time constant (seconds).
const TAU_PUMP_RISE_S: f32 = 4.0;
/// Hyperemia ("vascular pump") relaxation time constant (seconds).
const TAU_PUMP_DECAY_S: f32 = 25.0;

/// Minimum allowed normalized muscle belly length ratio.
pub const LENGTH_RATIO_MIN: f32 = 0.72;
/// Maximum allowed normalized muscle belly length ratio.
pub const LENGTH_RATIO_MAX: f32 = 1.28;

/// Stabilizing antagonist co-contraction ratio (`~18%`).
pub const CO_CONTRACTION_RATIO: f32 = 0.18;

/// Reference load (kg) that drives full postural chain recruitment scaling.
const FULL_LOAD_KG: f32 = 40.0;

/// Hard per-vertex radial displacement ceiling as a fraction of body height.
const MAX_DISPLACEMENT_HEIGHT_FRAC: f32 = 0.025;

/// Number of anatomical fatigue groups referenced by [`PhysiologyDrive::fatigue_groups`].
pub const FATIGUE_GROUPS: usize = 7;

/// Twenty-four bilateral prime movers tracked by [`EmgMuscleRig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PrimeMover {
    DeltoidL = 0,
    DeltoidR = 1,
    BicepsL = 2,
    BicepsR = 3,
    TricepsL = 4,
    TricepsR = 5,
    PectoralisL = 6,
    PectoralisR = 7,
    LatissimusL = 8,
    LatissimusR = 9,
    RectusAbdominisL = 10,
    RectusAbdominisR = 11,
    ObliqueL = 12,
    ObliqueR = 13,
    GluteusMaximusL = 14,
    GluteusMaximusR = 15,
    QuadricepsL = 16,
    QuadricepsR = 17,
    HamstringL = 18,
    HamstringR = 19,
    GastrocnemiusL = 20,
    GastrocnemiusR = 21,
    TrapeziusL = 22,
    TrapeziusR = 23,
}

impl PrimeMover {
    /// Total number of bilateral prime movers.
    pub const COUNT: usize = 24;

    /// Ordered table of all 24 prime movers, indexed identically to [`Self::idx`].
    pub const ALL: [Self; Self::COUNT] = [
        Self::DeltoidL,
        Self::DeltoidR,
        Self::BicepsL,
        Self::BicepsR,
        Self::TricepsL,
        Self::TricepsR,
        Self::PectoralisL,
        Self::PectoralisR,
        Self::LatissimusL,
        Self::LatissimusR,
        Self::RectusAbdominisL,
        Self::RectusAbdominisR,
        Self::ObliqueL,
        Self::ObliqueR,
        Self::GluteusMaximusL,
        Self::GluteusMaximusR,
        Self::QuadricepsL,
        Self::QuadricepsR,
        Self::HamstringL,
        Self::HamstringR,
        Self::GastrocnemiusL,
        Self::GastrocnemiusR,
        Self::TrapeziusL,
        Self::TrapeziusR,
    ];

    /// Dense array index in `0..24`.
    #[must_use]
    pub const fn idx(self) -> usize {
        self as usize
    }

    /// Anatomical fatigue group index in `0..7`:
    /// `0` shoulder/neck, `1` upper arm, `2` chest/back, `3` trunk,
    /// `4` hip/glute, `5` thigh, `6` calf.
    #[must_use]
    pub const fn fatigue_group(self) -> usize {
        match self {
            Self::DeltoidL | Self::DeltoidR | Self::TrapeziusL | Self::TrapeziusR => 0,
            Self::BicepsL | Self::BicepsR | Self::TricepsL | Self::TricepsR => 1,
            Self::PectoralisL | Self::PectoralisR | Self::LatissimusL | Self::LatissimusR => 2,
            Self::RectusAbdominisL
            | Self::RectusAbdominisR
            | Self::ObliqueL
            | Self::ObliqueR => 3,
            Self::GluteusMaximusL | Self::GluteusMaximusR => 4,
            Self::QuadricepsL | Self::QuadricepsR | Self::HamstringL | Self::HamstringR => 5,
            Self::GastrocnemiusL | Self::GastrocnemiusR => 6,
        }
    }

    /// Primary mechanical antagonist on the same side, when modeled as a pair.
    #[must_use]
    pub const fn antagonist(self) -> Option<Self> {
        match self {
            Self::BicepsL => Some(Self::TricepsL),
            Self::BicepsR => Some(Self::TricepsR),
            Self::TricepsL => Some(Self::BicepsL),
            Self::TricepsR => Some(Self::BicepsR),
            Self::DeltoidL => Some(Self::LatissimusL),
            Self::DeltoidR => Some(Self::LatissimusR),
            Self::PectoralisL => Some(Self::LatissimusL),
            Self::PectoralisR => Some(Self::LatissimusR),
            Self::LatissimusL => Some(Self::PectoralisL),
            Self::LatissimusR => Some(Self::PectoralisR),
            Self::QuadricepsL => Some(Self::HamstringL),
            Self::QuadricepsR => Some(Self::HamstringR),
            Self::HamstringL => Some(Self::QuadricepsL),
            Self::HamstringR => Some(Self::QuadricepsR),
            Self::RectusAbdominisL
            | Self::RectusAbdominisR
            | Self::ObliqueL
            | Self::ObliqueR
            | Self::GluteusMaximusL
            | Self::GluteusMaximusR
            | Self::GastrocnemiusL
            | Self::GastrocnemiusR
            | Self::TrapeziusL
            | Self::TrapeziusR => None,
        }
    }
}

/// Symmetric agonist/antagonist pairs participating in stabilizing co-contraction.
const CO_CONTRACTION_PAIRS: [(PrimeMover, PrimeMover); 8] = [
    (PrimeMover::BicepsL, PrimeMover::TricepsL),
    (PrimeMover::BicepsR, PrimeMover::TricepsR),
    (PrimeMover::DeltoidL, PrimeMover::LatissimusL),
    (PrimeMover::DeltoidR, PrimeMover::LatissimusR),
    (PrimeMover::PectoralisL, PrimeMover::LatissimusL),
    (PrimeMover::PectoralisR, PrimeMover::LatissimusR),
    (PrimeMover::QuadricepsL, PrimeMover::HamstringL),
    (PrimeMover::QuadricepsR, PrimeMover::HamstringR),
];

/// Signed joint torque command driving bilateral muscle recruitment.
///
/// Array indices are `[left, right]`. Signed torque values are clamped to
/// `-1.0..=1.0`, where positive drives the named action and negative drives
/// its opposing action.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointTorqueDrive {
    /// Shoulder flexion (`+`) / extension (`-`), `[left, right]`, `-1.0..=1.0`.
    pub shoulder_flex: [f32; 2],
    /// Elbow flexion (`+`) / extension (`-`), `[left, right]`, `-1.0..=1.0`.
    pub elbow_flex: [f32; 2],
    /// Hip extension (`+`) / flexion (`-`), `[left, right]`, `-1.0..=1.0`.
    pub hip_ext: [f32; 2],
    /// Knee extension (`+`) / flexion (`-`), `[left, right]`, `-1.0..=1.0`.
    pub knee_ext: [f32; 2],
    /// Ankle plantarflexion (`+`) / dorsiflexion (`-`), `[left, right]`, `-1.0..=1.0`.
    pub ankle_plantar: [f32; 2],
    /// Trunk bracing / anti-flexion co-activation, `0.0..=1.0`.
    pub trunk_brace: f32,
    /// Carried external mass in kilograms (`>= 0.0`).
    pub carried_load_kg: f32,
}

/// Zero-dependency physiological drive snapshot consumed by [`EmgMuscleRig::step`].
///
/// Bridges data from `foreplay_physiology::plugin::PhysiologySnapshot` and
/// `foreplay_sim::vitals::SimLivingSnapshot` (neither crate is a dependency of
/// `foreplay-people`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiologyDrive {
    /// Heart rate in beats per minute (`35.0..=220.0`).
    pub heart_bpm: f32,
    /// Blood lactate concentration in mmol/L (`0.0..=25.0`).
    pub lactate_mmol: f32,
    /// Per-group neuromuscular fatigue (`0.0..=1.0`) across [`FATIGUE_GROUPS`] zones.
    pub fatigue_groups: [f32; FATIGUE_GROUPS],
    /// Normalized whole-body exertion (`0.0..=1.0`).
    pub effort: f32,
    /// Additional carried load reported by the caller (kg, `>= 0.0`).
    pub carried_load_kg: f32,
}

impl Default for PhysiologyDrive {
    fn default() -> Self {
        Self {
            heart_bpm: 68.0,
            lactate_mmol: 1.0,
            fatigue_groups: [0.0; FATIGUE_GROUPS],
            effort: 0.0,
            carried_load_kg: 0.0,
        }
    }
}

/// Dynamic state of all 24 fusiform muscle bellies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuscleBelliesState {
    /// Filtered neuromuscular EMG activation per muscle (`0.0..=1.0`).
    pub activation: [f32; PrimeMover::COUNT],
    /// Normalized belly length ratio (`0.72..=1.28`; `< 1.0` shortened, `> 1.0` stretched).
    pub length_ratio: [f32; PrimeMover::COUNT],
    /// Constant-volume radial scale `sqrt(1.0 / length_ratio)` so `L * R^2 == 1.0`.
    pub radial_bulge_scale: [f32; PrimeMover::COUNT],
    /// Fatigue/lactate-driven micro-tremor envelope (`0.0..=1.0`).
    pub tremor_amp: [f32; PrimeMover::COUNT],
    /// Transient exercise-induced hyperemia / vascular engorgement (`0.0..=1.0`).
    pub vascular_pump: [f32; PrimeMover::COUNT],
}

impl Default for MuscleBelliesState {
    fn default() -> Self {
        Self {
            activation: [0.0; PrimeMover::COUNT],
            length_ratio: [1.0; PrimeMover::COUNT],
            radial_bulge_scale: [1.0; PrimeMover::COUNT],
            tremor_amp: [0.0; PrimeMover::COUNT],
            vascular_pump: [0.0; PrimeMover::COUNT],
        }
    }
}

/// Anatomical placement of one muscle belly in normalized body-height coordinates.
///
/// Convention matches `foreplay-people`: `+Y` up from feet (`0.0`) to crown
/// (`1.0`), `+Z` forward, `+X` is the person's left.
struct MuscleBellySpec {
    center: Vec3,
    inv_radii: Vec3,
    outward: Vec3,
    max_bulge_frac: f32,
}

const fn belly(
    x: f32,
    y: f32,
    z: f32,
    rx: f32,
    ry: f32,
    rz: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    max_bulge_frac: f32,
) -> MuscleBellySpec {
    MuscleBellySpec {
        center: Vec3::new(x, y, z),
        inv_radii: Vec3::new(1.0 / rx, 1.0 / ry, 1.0 / rz),
        outward: Vec3::new(ox, oy, oz),
        max_bulge_frac,
    }
}

/// Indexed strictly by [`PrimeMover::idx`].
const BELLY_SPECS: [MuscleBellySpec; PrimeMover::COUNT] = [
    // Deltoid L / R
    belly(0.115, 0.800, 0.005, 0.055, 0.055, 0.055, 0.96, 0.25, 0.12, 0.0075),
    belly(-0.115, 0.800, 0.005, 0.055, 0.055, 0.055, -0.96, 0.25, 0.12, 0.0075),
    // Biceps L / R
    belly(0.145, 0.700, 0.025, 0.042, 0.068, 0.042, 0.35, 0.0, 0.93, 0.0085),
    belly(-0.145, 0.700, 0.025, 0.042, 0.068, 0.042, -0.35, 0.0, 0.93, 0.0085),
    // Triceps L / R
    belly(0.145, 0.710, -0.030, 0.044, 0.072, 0.044, 0.35, 0.0, -0.93, 0.0080),
    belly(-0.145, 0.710, -0.030, 0.044, 0.072, 0.044, -0.35, 0.0, -0.93, 0.0080),
    // Pectoralis L / R
    belly(0.055, 0.740, 0.075, 0.065, 0.055, 0.050, 0.28, 0.08, 0.95, 0.0070),
    belly(-0.055, 0.740, 0.075, 0.065, 0.055, 0.050, -0.28, 0.08, 0.95, 0.0070),
    // Latissimus L / R
    belly(0.085, 0.690, -0.065, 0.068, 0.095, 0.050, 0.62, 0.0, -0.78, 0.0065),
    belly(-0.085, 0.690, -0.065, 0.068, 0.095, 0.050, -0.62, 0.0, -0.78, 0.0065),
    // RectusAbdominis L / R
    belly(0.028, 0.610, 0.072, 0.038, 0.115, 0.042, 0.12, 0.0, 0.99, 0.0050),
    belly(-0.028, 0.610, 0.072, 0.038, 0.115, 0.042, -0.12, 0.0, 0.99, 0.0050),
    // Oblique L / R
    belly(0.082, 0.590, 0.035, 0.048, 0.085, 0.050, 0.85, 0.0, 0.52, 0.0050),
    belly(-0.082, 0.590, 0.035, 0.048, 0.085, 0.050, -0.85, 0.0, 0.52, 0.0050),
    // GluteusMaximus L / R
    belly(0.058, 0.510, -0.082, 0.065, 0.072, 0.060, 0.30, 0.0, -0.95, 0.0085),
    belly(-0.058, 0.510, -0.082, 0.065, 0.072, 0.060, -0.30, 0.0, -0.95, 0.0085),
    // Quadriceps L / R
    belly(0.058, 0.390, 0.052, 0.058, 0.125, 0.058, 0.22, 0.0, 0.97, 0.0100),
    belly(-0.058, 0.390, 0.052, 0.058, 0.125, 0.058, -0.22, 0.0, 0.97, 0.0100),
    // Hamstring L / R
    belly(0.058, 0.380, -0.052, 0.054, 0.120, 0.052, 0.18, 0.0, -0.98, 0.0080),
    belly(-0.058, 0.380, -0.052, 0.054, 0.120, 0.052, -0.18, 0.0, -0.98, 0.0080),
    // Gastrocnemius L / R
    belly(0.050, 0.190, -0.042, 0.046, 0.082, 0.048, 0.18, 0.0, -0.98, 0.0070),
    belly(-0.050, 0.190, -0.042, 0.046, 0.082, 0.048, -0.18, 0.0, -0.98, 0.0070),
    // Trapezius L / R
    belly(0.055, 0.830, -0.045, 0.062, 0.055, 0.052, 0.42, 0.55, -0.72, 0.0055),
    belly(-0.055, 0.830, -0.045, 0.062, 0.055, 0.052, -0.42, 0.55, -0.72, 0.0055),
];

/// Stateful EMG-prior full-body muscle recruitment and bulge solver.
#[derive(Clone, Debug)]
pub struct EmgMuscleRig {
    state: MuscleBelliesState,
    tremor_phase_rad: f32,
}

impl Default for EmgMuscleRig {
    fn default() -> Self {
        Self::new()
    }
}

impl EmgMuscleRig {
    /// Creates a rested rig with neutral belly lengths and zero activation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: MuscleBelliesState::default(),
            tremor_phase_rad: 0.0,
        }
    }

    /// Resets all activations, lengths, tremors, and hyperemia to resting state.
    pub fn reset(&mut self) {
        self.state = MuscleBelliesState::default();
        self.tremor_phase_rad = 0.0;
    }

    /// Returns the current 24-muscle state snapshot.
    #[must_use]
    pub fn state(&self) -> &MuscleBelliesState {
        &self.state
    }

    /// Advances EMG recruitment, constant-volume geometry, micro-tremor, and
    /// vascular hyperemia by `dt_s` seconds.
    ///
    /// Non-finite inputs and `dt_s <= 0.0` are safely sanitized without
    /// introducing `NaN` or `Inf`. Runs completely on the stack.
    pub fn step(
        &mut self,
        dt_s: f32,
        drive: &JointTorqueDrive,
        phys: Option<&PhysiologyDrive>,
    ) -> &MuscleBelliesState {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return &self.state;
        }
        let dt = dt_s.min(0.25);

        // Sanitize physiology snapshot inputs.
        let (hr_norm, lactate_norm, fatigue_groups, phys_load_kg) = match phys {
            Some(p) => {
                let hr = sanitize_nonneg(p.heart_bpm);
                let lac = sanitize_nonneg(p.lactate_mmol);
                let mut fg = [0.0f32; FATIGUE_GROUPS];
                for i in 0..FATIGUE_GROUPS {
                    fg[i] = sanitize_01(p.fatigue_groups[i]);
                }
                let eff = sanitize_01(p.effort);
                for g in &mut fg {
                    *g = g.max(eff * 0.15);
                }
                (
                    ((hr - 65.0) / 125.0).clamp(0.0, 1.0),
                    ((lac - 1.5) / 10.5).clamp(0.0, 1.0),
                    fg,
                    sanitize_nonneg(p.carried_load_kg),
                )
            }
            None => (0.0, 0.0, [0.0; FATIGUE_GROUPS], 0.0),
        };

        // 1. Map signed bilateral joint torques to raw agonist drives.
        let mut raw = [0.0f32; PrimeMover::COUNT];
        let mut stretch_bias = [0.0f32; PrimeMover::COUNT];

        let left_right = [
            (
                PrimeMover::DeltoidL,
                PrimeMover::BicepsL,
                PrimeMover::TricepsL,
                PrimeMover::PectoralisL,
                PrimeMover::LatissimusL,
                PrimeMover::RectusAbdominisL,
                PrimeMover::GluteusMaximusL,
                PrimeMover::QuadricepsL,
                PrimeMover::HamstringL,
                PrimeMover::GastrocnemiusL,
            ),
            (
                PrimeMover::DeltoidR,
                PrimeMover::BicepsR,
                PrimeMover::TricepsR,
                PrimeMover::PectoralisR,
                PrimeMover::LatissimusR,
                PrimeMover::RectusAbdominisR,
                PrimeMover::GluteusMaximusR,
                PrimeMover::QuadricepsR,
                PrimeMover::HamstringR,
                PrimeMover::GastrocnemiusR,
            ),
        ];

        for (s, m) in left_right.iter().enumerate() {
            let (delt, bic, tri, pec, lat, abs, glut, quad, ham, gast) = *m;

            let sh = sanitize_signed(drive.shoulder_flex[s]);
            if sh >= 0.0 {
                add_max(&mut raw, delt, sh);
                add_max(&mut raw, pec, sh * 0.55);
                stretch_bias[delt.idx()] -= sh * 0.06;
                stretch_bias[lat.idx()] += sh * 0.22;
            } else {
                let ext = -sh;
                add_max(&mut raw, lat, ext);
                stretch_bias[lat.idx()] -= ext * 0.06;
                stretch_bias[delt.idx()] += ext * 0.20;
                stretch_bias[pec.idx()] += ext * 0.22;
            }

            let el = sanitize_signed(drive.elbow_flex[s]);
            if el >= 0.0 {
                add_max(&mut raw, bic, el);
                stretch_bias[bic.idx()] -= el * 0.06;
                stretch_bias[tri.idx()] += el * 0.26;
            } else {
                let ext = -el;
                add_max(&mut raw, tri, ext);
                stretch_bias[tri.idx()] -= ext * 0.06;
                stretch_bias[bic.idx()] += ext * 0.26;
            }

            let hip = sanitize_signed(drive.hip_ext[s]);
            if hip >= 0.0 {
                add_max(&mut raw, glut, hip);
                add_max(&mut raw, ham, hip * 0.55);
                add_max(&mut raw, quad, hip * 0.12);
                stretch_bias[glut.idx()] -= hip * 0.05;
                stretch_bias[quad.idx()] += hip * 0.14;
            } else {
                let flx = -hip;
                add_max(&mut raw, quad, flx * 0.40);
                add_max(&mut raw, abs, flx * 0.25);
                stretch_bias[glut.idx()] += flx * 0.22;
                stretch_bias[ham.idx()] += flx * 0.18;
            }

            let knee = sanitize_signed(drive.knee_ext[s]);
            if knee >= 0.0 {
                add_max(&mut raw, quad, knee);
                stretch_bias[quad.idx()] -= knee * 0.06;
                stretch_bias[ham.idx()] += knee * 0.24;
            } else {
                let flx = -knee;
                add_max(&mut raw, ham, flx);
                stretch_bias[ham.idx()] -= flx * 0.06;
                stretch_bias[quad.idx()] += flx * 0.24;
            }

            let ank = sanitize_signed(drive.ankle_plantar[s]);
            if ank >= 0.0 {
                add_max(&mut raw, gast, ank);
                add_max(&mut raw, ham, ank * 0.15);
                stretch_bias[gast.idx()] -= ank * 0.06;
            } else {
                let dors = -ank;
                add_max(&mut raw, gast, dors * 0.18);
                stretch_bias[gast.idx()] += dors * 0.24;
            }
        }

        // 2. Trunk bracing drive.
        let brace = sanitize_01(drive.trunk_brace);
        if brace > 0.0 {
            add_max(&mut raw, PrimeMover::RectusAbdominisL, brace);
            add_max(&mut raw, PrimeMover::RectusAbdominisR, brace);
            add_max(&mut raw, PrimeMover::ObliqueL, brace * 0.90);
            add_max(&mut raw, PrimeMover::ObliqueR, brace * 0.90);
            add_max(&mut raw, PrimeMover::GluteusMaximusL, brace * 0.35);
            add_max(&mut raw, PrimeMover::GluteusMaximusR, brace * 0.35);
            add_max(&mut raw, PrimeMover::TrapeziusL, brace * 0.25);
            add_max(&mut raw, PrimeMover::TrapeziusR, brace * 0.25);
        }

        // 3. Load-bearing postural chain recruitment (traps, abs, obliques, quads, glutes, calves).
        let load_kg = sanitize_nonneg(drive.carried_load_kg).max(phys_load_kg);
        let load_norm = (load_kg / FULL_LOAD_KG).clamp(0.0, 1.0);
        if load_norm > 0.0 {
            add_clamped(&mut raw, PrimeMover::TrapeziusL, 0.85 * load_norm);
            add_clamped(&mut raw, PrimeMover::TrapeziusR, 0.85 * load_norm);
            add_clamped(&mut raw, PrimeMover::RectusAbdominisL, 0.65 * load_norm);
            add_clamped(&mut raw, PrimeMover::RectusAbdominisR, 0.65 * load_norm);
            add_clamped(&mut raw, PrimeMover::ObliqueL, 0.60 * load_norm);
            add_clamped(&mut raw, PrimeMover::ObliqueR, 0.60 * load_norm);
            add_clamped(&mut raw, PrimeMover::QuadricepsL, 0.55 * load_norm);
            add_clamped(&mut raw, PrimeMover::QuadricepsR, 0.55 * load_norm);
            add_clamped(&mut raw, PrimeMover::GluteusMaximusL, 0.50 * load_norm);
            add_clamped(&mut raw, PrimeMover::GluteusMaximusR, 0.50 * load_norm);
            add_clamped(&mut raw, PrimeMover::GastrocnemiusL, 0.45 * load_norm);
            add_clamped(&mut raw, PrimeMover::GastrocnemiusR, 0.45 * load_norm);
        }

        // 4. Symmetric agonist/antagonist stabilizing co-contraction (~18%).
        let mut target = raw;
        for &(a, b) in &CO_CONTRACTION_PAIRS {
            let co_from_b = raw[b.idx()] * CO_CONTRACTION_RATIO;
            let co_from_a = raw[a.idx()] * CO_CONTRACTION_RATIO;
            target[a.idx()] = target[a.idx()].max(co_from_b);
            target[b.idx()] = target[b.idx()].max(co_from_a);
        }

        // 5. Advance asymmetric EMG dynamics, constant-volume length/bulge,
        //    micro-tremor, and vascular hyperemia.
        let alpha_len = exp_alpha(dt, TAU_LEN_S);
        let alpha_tremor = exp_alpha(dt, TAU_TREMOR_S);
        let alpha_pump_rise = exp_alpha(dt, TAU_PUMP_RISE_S);
        let alpha_pump_decay = exp_alpha(dt, TAU_PUMP_DECAY_S);

        // Advance physiological ~10 Hz tremor carrier phase.
        self.tremor_phase_rad = (self.tremor_phase_rad + dt * 10.0 * TAU).rem_euclid(TAU);

        for &muscle in &PrimeMover::ALL {
            let i = muscle.idx();
            let fatigue_g = fatigue_groups[muscle.fatigue_group()];

            // Compensatory motor-unit recruitment rises with local fatigue and lactate.
            let comp_gain = 1.0 + 0.35 * fatigue_g + 0.25 * lactate_norm;
            let tgt_act = (target[i] * comp_gain).clamp(0.0, 1.0);

            let prev_act = self.state.activation[i];
            let tau_act = if tgt_act > prev_act {
                TAU_ACT_S
            } else {
                TAU_DEACT_S
            };
            let next_act =
                (prev_act + (tgt_act - prev_act) * exp_alpha(dt, tau_act)).clamp(0.0, 1.0);
            self.state.activation[i] = next_act;

            // Exact constant-volume fusiform invariant: L * R^2 == 1.0.
            let tgt_len = (1.0 - 0.22 * next_act + stretch_bias[i])
                .clamp(LENGTH_RATIO_MIN, LENGTH_RATIO_MAX);
            let next_len = (self.state.length_ratio[i]
                + (tgt_len - self.state.length_ratio[i]) * alpha_len)
                .clamp(LENGTH_RATIO_MIN, LENGTH_RATIO_MAX);
            self.state.length_ratio[i] = next_len;
            self.state.radial_bulge_scale[i] = (1.0 / next_len).sqrt();

            // Micro-tremor grows with activation, fatigue, and blood lactate.
            let tgt_tremor = (next_act * (0.04 + 0.52 * fatigue_g + 0.36 * lactate_norm)
                + 0.08 * fatigue_g * fatigue_g)
                .clamp(0.0, 1.0);
            let prev_tremor = self.state.tremor_amp[i];
            self.state.tremor_amp[i] =
                (prev_tremor + (tgt_tremor - prev_tremor) * alpha_tremor).clamp(0.0, 1.0);

            // Transient hyperemia builds during sustained work and lingers at rest.
            let tgt_pump = (next_act * (0.85 + 0.35 * hr_norm + 0.25 * lactate_norm)).clamp(0.0, 1.0);
            let prev_pump = self.state.vascular_pump[i];
            let alpha_pump = if tgt_pump > prev_pump {
                alpha_pump_rise
            } else {
                alpha_pump_decay
            };
            self.state.vascular_pump[i] =
                (prev_pump + (tgt_pump - prev_pump) * alpha_pump).clamp(0.0, 1.0);
        }

        &self.state
    }

    /// Displaces mesh vertices outward along unit normals according to the
    /// current muscle belly states and returns peak displacement in millimeters.
    ///
    /// # Coordinate Convention
    /// `positions` and `normals` **must** be in canonical standing rest-pose
    /// coordinates matching `BELLY_SPECS`: `+Y` up, `+Z` front, `+X` left,
    /// origin at the feet, and scaled by `body_height_m`. Passing posed,
    /// world-space, or differently oriented vertices will displace the wrong
    /// anatomical regions.
    ///
    /// `body_height_m` is clamped to the physical range `0.5..=3.0` meters
    /// after rejecting non-finite and non-positive values.
    ///
    /// Safe on empty, mismatched, or non-finite inputs (`positions.len().min(normals.len())`).
    /// Performs zero heap allocations.
    pub fn apply_muscle_bulge(
        &self,
        positions: &mut [Vec3],
        normals: &[Vec3],
        body_height_m: f32,
    ) -> f32 {
        if positions.is_empty()
            || normals.is_empty()
            || !body_height_m.is_finite()
            || body_height_m <= 0.0
        {
            return 0.0;
        }

        let body_height_m = body_height_m.clamp(0.5, 3.0);
        let inv_h = 1.0 / body_height_m;
        let max_disp_m = MAX_DISPLACEMENT_HEIGHT_FRAC * body_height_m;

        let mut gains = [0.0f32; PrimeMover::COUNT];
        let mut any_active = false;
        for i in 0..PrimeMover::COUNT {
            let radial = (self.state.radial_bulge_scale[i] - 1.0).max(0.0);
            let act = self.state.activation[i];
            let pump = self.state.vascular_pump[i];
            let tremor = self.state.tremor_amp[i];
            // Gate micro-tremor by activation so relaxed high-fatigue muscles
            // do not exhibit half-wave rectified flicker when clamped at 0.
            let tremor_mod = if act > 0.01 && tremor > 0.0 {
                0.025 * tremor * (self.tremor_phase_rad + i as f32 * 1.13).sin()
            } else {
                0.0
            };
            let g = (radial * 3.0 + 0.55 * act + 0.25 * pump + tremor_mod).clamp(0.0, 1.5);
            gains[i] = g;
            if g > 1e-6 {
                any_active = true;
            }
        }
        if !any_active {
            return 0.0;
        }

        let count = positions.len().min(normals.len());
        let mut peak_m = 0.0f32;

        for v in 0..count {
            let pos = positions[v];
            let nrm = normals[v];
            if !pos.is_finite() || !nrm.is_finite() {
                continue;
            }
            let n_len_sq = nrm.length_squared();
            if n_len_sq <= 1e-12 {
                continue;
            }
            let unit_n = nrm / n_len_sq.sqrt();
            let p_rel = pos * inv_h;

            let mut disp_m = 0.0f32;
            for i in 0..PrimeMover::COUNT {
                let g = gains[i];
                if g <= 1e-6 {
                    continue;
                }
                let spec = &BELLY_SPECS[i];
                let d = (p_rel - spec.center) * spec.inv_radii;
                let d2 = d.length_squared();
                if d2 < 1.0 {
                    let falloff = 1.0 - d2;
                    let w = falloff * falloff;
                    let orient = 0.35 + 0.65 * unit_n.dot(spec.outward).max(0.0);
                    disp_m += w * orient * g * spec.max_bulge_frac * body_height_m;
                }
            }

            if disp_m.is_finite() && disp_m != 0.0 {
                let clamped = disp_m.clamp(-max_disp_m, max_disp_m);
                let next_pos = pos + unit_n * clamped;
                if next_pos.is_finite() {
                    positions[v] = next_pos;
                    let mag = clamped.abs();
                    if mag > peak_m {
                        peak_m = mag;
                    }
                }
            }
        }

        peak_m * 1000.0
    }
}

#[inline]
fn add_max(dst: &mut [f32; PrimeMover::COUNT], muscle: PrimeMover, val: f32) {
    let i = muscle.idx();
    if val > dst[i] {
        dst[i] = val.min(1.0);
    }
}

#[inline]
fn add_clamped(dst: &mut [f32; PrimeMover::COUNT], muscle: PrimeMover, val: f32) {
    let i = muscle.idx();
    dst[i] = (dst[i] + val).clamp(0.0, 1.0);
}

#[inline]
fn exp_alpha(dt: f32, tau: f32) -> f32 {
    (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0)
}

#[inline]
fn sanitize_01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_signed(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_mover_all_has_24_unique_indices() {
        assert_eq!(PrimeMover::COUNT, 24);
        assert_eq!(PrimeMover::ALL.len(), 24);
        let mut seen = [false; 24];
        for (expected, &m) in PrimeMover::ALL.iter().enumerate() {
            let idx = m.idx();
            assert_eq!(idx, expected);
            assert!(!seen[idx], "duplicate index {idx}");
            seen[idx] = true;
            assert!(m.fatigue_group() < FATIGUE_GROUPS);
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn elbow_flexion_recruits_biceps_with_antagonist_co_contraction() {
        let mut rig = EmgMuscleRig::new();
        let drive = JointTorqueDrive {
            elbow_flex: [1.0, 1.0],
            ..JointTorqueDrive::default()
        };
        for _ in 0..40 {
            rig.step(0.01, &drive, None);
        }
        let s = rig.state();
        let bic_l = s.activation[PrimeMover::BicepsL.idx()];
        let bic_r = s.activation[PrimeMover::BicepsR.idx()];
        let tri_l = s.activation[PrimeMover::TricepsL.idx()];
        let tri_r = s.activation[PrimeMover::TricepsR.idx()];

        assert!(bic_l > 0.95 && bic_r > 0.95, "biceps should saturate: {bic_l}, {bic_r}");
        assert!(bic_l > tri_l * 3.0 && bic_r > tri_r * 3.0);
        assert!(tri_l > 0.05 && tri_r > 0.05, "triceps co-contraction missing: {tri_l}, {tri_r}");
        assert!(tri_l < 0.25 && tri_r < 0.25, "triceps co-contraction too high: {tri_l}, {tri_r}");
    }

    #[test]
    fn constant_volume_invariant_under_extreme_flex_and_extension() {
        let mut rig = EmgMuscleRig::new();
        let extreme_flex = JointTorqueDrive {
            shoulder_flex: [1.0, -1.0],
            elbow_flex: [1.0, -1.0],
            hip_ext: [1.0, -1.0],
            knee_ext: [1.0, -1.0],
            ankle_plantar: [1.0, -1.0],
            trunk_brace: 1.0,
            carried_load_kg: 50.0,
        };
        let extreme_ext = JointTorqueDrive {
            shoulder_flex: [-1.0, 1.0],
            elbow_flex: [-1.0, 1.0],
            hip_ext: [-1.0, 1.0],
            knee_ext: [-1.0, 1.0],
            ankle_plantar: [-1.0, 1.0],
            trunk_brace: 0.0,
            carried_load_kg: 0.0,
        };

        for phase in 0..60 {
            let d = if phase < 30 {
                &extreme_flex
            } else {
                &extreme_ext
            };
            let s = rig.step(0.016, d, None);
            for &m in &PrimeMover::ALL {
                let i = m.idx();
                let l = s.length_ratio[i];
                let r = s.radial_bulge_scale[i];
                assert!((LENGTH_RATIO_MIN..=LENGTH_RATIO_MAX).contains(&l));
                let vol_err = (l * r * r - 1.0).abs();
                assert!(vol_err < 1e-5, "muscle {m:?} volume error {vol_err} (L={l}, R={r})");
            }
        }
    }

    #[test]
    fn activation_rise_strictly_faster_than_decay() {
        let mut rig_rise = EmgMuscleRig::new();
        let flex = JointTorqueDrive {
            elbow_flex: [1.0, 0.0],
            ..JointTorqueDrive::default()
        };
        let s_rise = rig_rise.step(0.015, &flex, None);
        let rise_delta = s_rise.activation[PrimeMover::BicepsL.idx()];

        let mut rig_decay = EmgMuscleRig::new();
        for _ in 0..60 {
            rig_decay.step(0.01, &flex, None);
        }
        let peak = rig_decay.state().activation[PrimeMover::BicepsL.idx()];
        let rest = JointTorqueDrive::default();
        let s_decay = rig_decay.step(0.015, &rest, None);
        let decay_delta = peak - s_decay.activation[PrimeMover::BicepsL.idx()];

        assert!(
            TAU_ACT_S < TAU_DEACT_S,
            "tau_act must be strictly less than tau_deact"
        );
        assert!(
            rise_delta > decay_delta * 1.5,
            "rise {rise_delta} should be strictly faster than decay {decay_delta}"
        );
    }

    #[test]
    fn fatigue_and_lactate_raise_recruitment_and_tremor() {
        let drive = JointTorqueDrive {
            elbow_flex: [0.55, 0.55],
            knee_ext: [0.50, 0.50],
            ..JointTorqueDrive::default()
        };
        let rested = PhysiologyDrive::default();
        let fatigued = PhysiologyDrive {
            heart_bpm: 178.0,
            lactate_mmol: 11.5,
            fatigue_groups: [0.85; FATIGUE_GROUPS],
            effort: 0.9,
            carried_load_kg: 0.0,
        };

        let mut rig_rest = EmgMuscleRig::new();
        let mut rig_fat = EmgMuscleRig::new();
        for _ in 0..50 {
            rig_rest.step(0.016, &drive, Some(&rested));
            rig_fat.step(0.016, &drive, Some(&fatigued));
        }

        let bic = PrimeMover::BicepsL.idx();
        let quad = PrimeMover::QuadricepsR.idx();
        assert!(
            rig_fat.state().activation[bic] > rig_rest.state().activation[bic] + 0.10,
            "fatigued biceps recruitment should exceed rested"
        );
        assert!(
            rig_fat.state().activation[quad] > rig_rest.state().activation[quad] + 0.10,
            "fatigued quad recruitment should exceed rested"
        );
        assert!(
            rig_fat.state().tremor_amp[bic] > rig_rest.state().tremor_amp[bic] + 0.25,
            "fatigued tremor should exceed rested"
        );
    }

    #[test]
    fn heavy_carried_load_recruits_postural_chain() {
        let mut rig = EmgMuscleRig::new();
        let load = JointTorqueDrive {
            carried_load_kg: 30.0,
            ..JointTorqueDrive::default()
        };
        for _ in 0..40 {
            rig.step(0.016, &load, None);
        }
        let s = rig.state();
        let postural = [
            PrimeMover::TrapeziusL,
            PrimeMover::TrapeziusR,
            PrimeMover::RectusAbdominisL,
            PrimeMover::RectusAbdominisR,
            PrimeMover::ObliqueL,
            PrimeMover::ObliqueR,
            PrimeMover::QuadricepsL,
            PrimeMover::QuadricepsR,
            PrimeMover::GluteusMaximusL,
            PrimeMover::GluteusMaximusR,
            PrimeMover::GastrocnemiusL,
            PrimeMover::GastrocnemiusR,
        ];
        for &m in &postural {
            let a = s.activation[m.idx()];
            assert!(a > 0.25, "expected postural recruitment on {m:?}, got {a}");
        }
        // Unloaded biceps should stay near rest.
        assert!(s.activation[PrimeMover::BicepsL.idx()] < 0.01);
    }

    #[test]
    fn vascular_pump_builds_under_exertion_and_relaxes_at_rest() {
        let mut rig = EmgMuscleRig::new();
        let work = JointTorqueDrive {
            elbow_flex: [1.0, 1.0],
            knee_ext: [1.0, 1.0],
            ..JointTorqueDrive::default()
        };
        let high_hr = PhysiologyDrive {
            heart_bpm: 165.0,
            lactate_mmol: 8.0,
            ..PhysiologyDrive::default()
        };
        for _ in 0..40 {
            rig.step(0.1, &work, Some(&high_hr));
        }
        let bic = PrimeMover::BicepsL.idx();
        let pumped = rig.state().vascular_pump[bic];
        assert!(pumped > 0.45, "pump should build under exertion, got {pumped}");

        let rest = JointTorqueDrive::default();
        for _ in 0..100 {
            rig.step(0.1, &rest, None);
        }
        let relaxed = rig.state().vascular_pump[bic];
        assert!(relaxed < pumped * 0.75, "pump should relax at rest: {pumped} -> {relaxed}");
    }

    #[test]
    fn apply_muscle_bulge_is_bounded_finite_and_scales_with_height() {
        let mut rig = EmgMuscleRig::new();
        let flex = JointTorqueDrive {
            elbow_flex: [1.0, 1.0],
            ..JointTorqueDrive::default()
        };
        for _ in 0..40 {
            rig.step(0.016, &flex, None);
        }

        let spec = &BELLY_SPECS[PrimeMover::BicepsL.idx()];
        let h_short = 1.50;
        let h_tall = 2.00;

        let mut pos_short = [spec.center * h_short, Vec3::new(0.0, 0.5, 0.0)];
        let normals_short = [spec.outward, Vec3::Z];
        let peak_short = rig.apply_muscle_bulge(&mut pos_short, &normals_short, h_short);

        // Include mismatched slice length (more positions than normals).
        let mut pos_tall = [
            spec.center * h_tall,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(9.0, 9.0, 9.0),
        ];
        let normals_tall = [spec.outward, Vec3::Z];
        let peak_tall = rig.apply_muscle_bulge(&mut pos_tall, &normals_tall, h_tall);

        assert!(peak_short.is_finite() && peak_short > 0.5);
        assert!(peak_tall.is_finite() && peak_tall > peak_short);
        assert!(peak_tall < MAX_DISPLACEMENT_HEIGHT_FRAC * h_tall * 1000.0 + 1e-3);
        let ratio = peak_tall / peak_short;
        assert!(
            (ratio - (h_tall / h_short)).abs() < 1e-3,
            "displacement should scale linearly with height: ratio={ratio}"
        );
        // Untouched extra position beyond normals.len().
        assert_eq!(pos_tall[2], Vec3::new(9.0, 9.0, 9.0));
        assert!(pos_short.iter().all(|p| p.is_finite()));
        assert!(pos_tall.iter().all(|p| p.is_finite()));

        // Rested rig produces zero displacement.
        let rested_rig = EmgMuscleRig::new();
        let mut pos_rest = [spec.center * h_tall];
        let peak_rest = rested_rig.apply_muscle_bulge(&mut pos_rest, &[spec.outward], h_tall);
        assert_eq!(peak_rest, 0.0);
    }

    #[test]
    fn non_finite_inputs_are_sanitized() {
        let mut rig = EmgMuscleRig::new();
        let poisoned_drive = JointTorqueDrive {
            shoulder_flex: [f32::NAN, f32::INFINITY],
            elbow_flex: [f32::NEG_INFINITY, f32::NAN],
            hip_ext: [f32::NAN, f32::NAN],
            knee_ext: [f32::INFINITY, f32::NEG_INFINITY],
            ankle_plantar: [f32::NAN, f32::INFINITY],
            trunk_brace: f32::NAN,
            carried_load_kg: f32::NAN,
        };
        let poisoned_phys = PhysiologyDrive {
            heart_bpm: f32::NAN,
            lactate_mmol: f32::INFINITY,
            fatigue_groups: [f32::NAN; FATIGUE_GROUPS],
            effort: f32::NEG_INFINITY,
            carried_load_kg: -50.0,
        };

        // Invalid dt values must leave state untouched and finite.
        rig.step(0.0, &poisoned_drive, Some(&poisoned_phys));
        rig.step(-0.016, &poisoned_drive, Some(&poisoned_phys));
        rig.step(f32::NAN, &poisoned_drive, Some(&poisoned_phys));
        rig.step(f32::INFINITY, &poisoned_drive, Some(&poisoned_phys));

        // Valid dt with poisoned payloads must remain completely finite & bounded.
        let s = rig.step(0.016, &poisoned_drive, Some(&poisoned_phys));
        for i in 0..PrimeMover::COUNT {
            assert!(s.activation[i].is_finite() && (0.0..=1.0).contains(&s.activation[i]));
            assert!(
                s.length_ratio[i].is_finite()
                    && (LENGTH_RATIO_MIN..=LENGTH_RATIO_MAX).contains(&s.length_ratio[i])
            );
            assert!(s.radial_bulge_scale[i].is_finite() && s.radial_bulge_scale[i] > 0.0);
            assert!(s.tremor_amp[i].is_finite() && (0.0..=1.0).contains(&s.tremor_amp[i]));
            assert!(s.vascular_pump[i].is_finite() && (0.0..=1.0).contains(&s.vascular_pump[i]));
        }

        let mut pos = [Vec3::new(f32::NAN, 0.5, 0.0), Vec3::ZERO];
        let nrm = [Vec3::Z, Vec3::new(f32::INFINITY, 0.0, 0.0)];
        assert_eq!(rig.apply_muscle_bulge(&mut pos, &nrm, f32::NAN), 0.0);
        assert_eq!(rig.apply_muscle_bulge(&mut pos, &nrm, -1.7), 0.0);
        assert_eq!(rig.apply_muscle_bulge(&mut pos, &nrm, 1.75), 0.0);
    }

    #[test]
    fn rested_high_fatigue_has_zero_tremor_flicker() {
        let mut rig = EmgMuscleRig::new();
        let rest = JointTorqueDrive::default();
        let high_fatigue = PhysiologyDrive {
            heart_bpm: 180.0,
            lactate_mmol: 12.0,
            fatigue_groups: [1.0; FATIGUE_GROUPS],
            effort: 1.0,
            carried_load_kg: 0.0,
        };
        let bic = PrimeMover::BicepsL.idx();
        let spec = &BELLY_SPECS[bic];
        let h = 1.75;
        let base_pos = spec.center * h;

        // Sweep across many tremor carrier phases while activation stays zero.
        for _ in 0..80 {
            rig.step(0.017, &rest, Some(&high_fatigue));
            let mut pos = [base_pos];
            let peak = rig.apply_muscle_bulge(&mut pos, &[spec.outward], h);
            assert_eq!(peak, 0.0, "relaxed high-fatigue muscle must not flicker");
            assert_eq!(pos[0], base_pos);
        }
        assert_eq!(rig.state().activation[bic], 0.0);
        assert!(
            rig.state().tremor_amp[bic] > 0.01,
            "fatigue tremor envelope should be non-zero in this regression test"
        );
    }

    #[test]
    fn huge_finite_body_height_is_clamped_without_overflow() {
        let mut rig = EmgMuscleRig::new();
        let flex = JointTorqueDrive {
            elbow_flex: [1.0, 1.0],
            ..JointTorqueDrive::default()
        };
        for _ in 0..40 {
            rig.step(0.016, &flex, None);
        }
        let spec = &BELLY_SPECS[PrimeMover::BicepsL.idx()];
        let mut pos_huge = [spec.center * 3.0];
        let mut pos_max = [spec.center * 3.0];
        let nrm = [spec.outward];

        let peak_huge = rig.apply_muscle_bulge(&mut pos_huge, &nrm, 1e37);
        let peak_max = rig.apply_muscle_bulge(&mut pos_max, &nrm, 3.0);

        assert!(peak_huge.is_finite());
        assert!(peak_huge > 0.0);
        assert!(peak_huge <= MAX_DISPLACEMENT_HEIGHT_FRAC * 3.0 * 1000.0 + 1e-3);
        assert_eq!(peak_huge, peak_max);
        assert_eq!(pos_huge, pos_max);
        assert!(pos_huge[0].is_finite());
    }

    #[test]
    fn activation_step_is_frame_rate_independent() {
        let drive = JointTorqueDrive {
            elbow_flex: [1.0, 0.0],
            ..JointTorqueDrive::default()
        };
        let mut single = EmgMuscleRig::new();
        single.step(0.016, &drive, None);

        let mut split = EmgMuscleRig::new();
        split.step(0.008, &drive, None);
        split.step(0.008, &drive, None);

        let diff = (single.state().activation[PrimeMover::BicepsL.idx()]
            - split.state().activation[PrimeMover::BicepsL.idx()])
        .abs();
        assert!(diff < 1e-6, "frame-rate dependence detected: diff={diff}");
    }
}
