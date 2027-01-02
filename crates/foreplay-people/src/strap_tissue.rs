// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Thorax-driven 5-DOF nonlinear soft-tissue solver with 12 unilateral
//! smooth-corner skin and garment strap constraints.
//!
//! Models localized breast/chest soft-tissue dynamics in the thorax frame
//! under full non-inertial excitation (linear specific force, Euler angular
//! acceleration, centrifugal acceleration, Coriolis coupling, and arm-swing
//! fascia pull) across four [`SupportRegime`]s (`Bare`, `EverydayBra`,
//! `SportsBra`, `Bikini`) and continuous adult tissue volumes (`100..=1000` mL).
//!
//! Every step runs on fixed-size stack arrays with zero heap allocations,
//! substepped at `<= 2 ms` via semi-implicit Euler integration.

use crate::body_shape::BodyArea;
use bevy_math::Vec3;
use std::f32::consts::PI;

/// Standard gravitational acceleration (m/s^2).
pub const GRAVITY: f32 = 9.80665;

/// Mean adipose/glandular breast tissue density (g/mL).
pub const TISSUE_DENSITY_G_PER_ML: f32 = 0.935;

/// Maximum semi-implicit Euler substep duration (seconds).
pub const MAX_SUBSTEP_S: f32 = 0.002;

/// Maximum substeps executed in a single [`SoftTissueStrapSolver::step`] call.
const MAX_SUBSTEPS_PER_CALL: usize = 64;

/// Nine canonical adult tissue volumes (mL) spanning petite to full.
pub const CANONICAL_VOLUMES_ML: [f32; 9] = [
    100.0, 200.0, 300.0, 400.0, 534.21, 635.07, 743.54, 859.93, 984.55,
];

/// Garment / anatomical support condition controlling base stiffness, damping,
/// and unilateral strap slack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum SupportRegime {
    /// Unsupported bare tissue: softest response and largest strap slack.
    #[default]
    Bare,
    /// Everyday underwire/cup bra: moderate support and reduced downward/upward excursion.
    EverydayBra,
    /// High-impact sports bra: tautest straps, highest natural frequency, highest damping.
    SportsBra,
    /// Light bikini top: light containment between `Bare` and `EverydayBra`.
    Bikini,
}

impl SupportRegime {
    /// Linear modal stiffness multiplier relative to [`Self::Bare`].
    #[must_use]
    pub const fn stiffness_scale(self) -> f32 {
        match self {
            Self::Bare => 1.0,
            Self::Bikini => 1.65,
            Self::EverydayBra => 2.5,
            Self::SportsBra => 5.0,
        }
    }

    /// Viscous damping multiplier relative to [`Self::Bare`].
    #[must_use]
    pub const fn damping_scale(self) -> f32 {
        match self {
            Self::Bare => 1.0,
            Self::Bikini => 1.15,
            Self::EverydayBra => 1.35,
            Self::SportsBra => 1.85,
        }
    }

    /// Unilateral strap slack (`b_m`) multiplier relative to [`Self::Bare`].
    #[must_use]
    pub const fn slack_scale(self) -> f32 {
        match self {
            Self::Bare => 1.0,
            Self::Bikini => 0.68,
            Self::EverydayBra => 0.42,
            Self::SportsBra => 0.18,
        }
    }

    /// Garment strap stiffness multiplier relative to [`Self::Bare`].
    #[must_use]
    pub const fn strap_stiffness_scale(self) -> f32 {
        match self {
            Self::Bare => 1.0,
            Self::Bikini => 1.45,
            Self::EverydayBra => 2.1,
            Self::SportsBra => 3.8,
        }
    }
}

/// Body side in the Foreplay coordinate frame (`+X` is the person's left).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TissueSide {
    /// Person's left (`+X`).
    #[default]
    Left,
    /// Person's right (`-X`).
    Right,
}

impl TissueSide {
    /// Lateral X-axis sign (`+1.0` for [`Self::Left`], `-1.0` for [`Self::Right`]).
    #[must_use]
    pub const fn lateral_sign(self) -> f32 {
        match self {
            Self::Left => 1.0,
            Self::Right => -1.0,
        }
    }
}

/// Configuration parameters for [`SoftTissueStrapSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrapTissueParams {
    /// Tissue volume in millilitres (`100.0..=1000.0`).
    pub volume_ml: f32,
    /// Support garment regime.
    pub regime: SupportRegime,
    /// Left or right side (mirrors lateral X-axis).
    pub side: TissueSide,
    /// Softness compliance factor (`1.0..=2.0`): scales `S -> S / s` and `n -> n / sqrt(s)`.
    pub softness: f32,
    /// Damping multiplier (`0.25..=2.0`): scales `C -> c * C` and `d -> c * d`.
    pub damping_scale: f32,
}

impl StrapTissueParams {
    /// Creates parameters with default `softness = 1.0` and `damping_scale = 1.0`.
    #[must_use]
    pub const fn new(volume_ml: f32, regime: SupportRegime, side: TissueSide) -> Self {
        Self {
            volume_ml,
            regime,
            side,
            softness: 1.0,
            damping_scale: 1.0,
        }
    }

    /// Sets `softness` and `damping_scale` modifiers on the parameter struct.
    #[must_use]
    pub const fn with_modifiers(mut self, softness: f32, damping_scale: f32) -> Self {
        self.softness = softness;
        self.damping_scale = damping_scale;
        self
    }

    /// Derives adult soft-tissue parameters from a [`crate::PersonRecipe`],
    /// mapping `sex`, `body_fat`, `body` bust/chest sliders, and `mass_kg`
    /// onto a validated tissue volume in `100.0..=984.55` mL.
    #[must_use]
    pub fn from_person_recipe(
        recipe: &crate::PersonRecipe,
        regime: SupportRegime,
        side: TissueSide,
    ) -> Self {
        let sex = if recipe.sex.is_finite() {
            recipe.sex.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let female = 1.0 - sex;
        let body_fat = if recipe.body_fat.is_finite() {
            recipe.body_fat.clamp(0.04, 0.55)
        } else {
            0.22
        };
        let height_m = if recipe.height_m.is_finite() && recipe.height_m > 0.0 {
            recipe.height_m.clamp(1.30, 2.20)
        } else {
            1.70
        };
        let ref_mass_kg = 22.5 * height_m * height_m;
        let mass_factor = match recipe.mass_kg {
            Some(m) if m.is_finite() && m > 0.0 => (m / ref_mass_kg)
                .clamp(0.55, 2.4)
                .powf(0.45)
                .clamp(0.70, 1.60),
            _ => 1.0,
        };
        let clean_slider = |area: BodyArea| -> f32 {
            let v = recipe.body.get(area);
            if v.is_finite() {
                v.clamp(-5.0, 5.0)
            } else {
                0.0
            }
        };
        let bust_sd = clean_slider(BodyArea::Bust);
        let chest_sd = clean_slider(BodyArea::Chest);
        let slider_factor = (0.28 * bust_sd + 0.10 * chest_sd).exp().clamp(0.35, 2.8);
        let base_ml = 130.0 + 260.0 * female;
        let fat_factor = (1.0 + 1.35 * (body_fat - 0.22)).clamp(0.60, 1.75);
        let raw_ml = base_ml * fat_factor * mass_factor * slider_factor;
        let volume_ml = if raw_ml.is_finite() {
            raw_ml.clamp(100.0, 984.55)
        } else {
            300.0
        };
        Self::new(volume_ml, regime, side)
    }

    /// Tissue mass in kilograms (`volume_ml * TISSUE_DENSITY_G_PER_ML * 0.001`).
    #[must_use]
    pub fn mass_kg(&self) -> f32 {
        if !self.volume_ml.is_finite() {
            return 0.0;
        }
        self.volume_ml.clamp(100.0, 1000.0) * TISSUE_DENSITY_G_PER_ML * 0.001
    }
}

impl Default for StrapTissueParams {
    fn default() -> Self {
        Self::new(300.0, SupportRegime::Bare, TissueSide::Left)
    }
}

/// Non-inertial thorax excitation in the thorax local frame
/// (`+X` left, `+Y` up, `+Z` forward).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThoraxDrive {
    /// Gravity minus thorax linear acceleration in thorax frame (m/s^2).
    /// Standing upright at rest equals `Vec3::new(0.0, -GRAVITY, 0.0)`.
    pub specific_force: Vec3,
    /// Thorax angular velocity in thorax frame (rad/s).
    pub omega: Vec3,
    /// Thorax angular acceleration in thorax frame (rad/s^2).
    pub alpha: Vec3,
    /// Normalized arm-swing asymmetry in `-1.0..=1.0`.
    pub arm_swing: f32,
}

impl ThoraxDrive {
    /// Static upright standing drive (`specific_force = (0, -GRAVITY, 0)`, zero spin).
    #[must_use]
    pub const fn standing() -> Self {
        Self {
            specific_force: Vec3::new(0.0, -GRAVITY, 0.0),
            omega: Vec3::ZERO,
            alpha: Vec3::ZERO,
            arm_swing: 0.0,
        }
    }

    /// Derives normalized `arm_swing` in `-1.0..=1.0` from left/right upper-arm
    /// flexion angles in degrees.
    #[must_use]
    pub fn arm_swing_from_upper_arm_deg(left_deg: f32, right_deg: f32) -> f32 {
        if !left_deg.is_finite() || !right_deg.is_finite() {
            return 0.0;
        }
        ((left_deg - right_deg) / 90.0).clamp(-1.0, 1.0)
    }

    fn sanitized(self) -> Self {
        let specific_force = if self.specific_force.is_finite() {
            self.specific_force.clamp_length_max(500.0)
        } else {
            Vec3::new(0.0, -GRAVITY, 0.0)
        };
        let omega = if self.omega.is_finite() {
            self.omega.clamp_length_max(50.0)
        } else {
            Vec3::ZERO
        };
        let alpha = if self.alpha.is_finite() {
            self.alpha.clamp_length_max(500.0)
        } else {
            Vec3::ZERO
        };
        let arm_swing = if self.arm_swing.is_finite() {
            self.arm_swing.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        Self {
            specific_force,
            omega,
            alpha,
            arm_swing,
        }
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            specific_force: self.specific_force.lerp(other.specific_force, t),
            omega: self.omega.lerp(other.omega, t),
            alpha: self.alpha.lerp(other.alpha, t),
            arm_swing: self.arm_swing + (other.arm_swing - self.arm_swing) * t,
        }
    }
}

impl Default for ThoraxDrive {
    fn default() -> Self {
        Self::standing()
    }
}

/// Exact excess non-inertial specific force in the thorax frame relative to
/// static upright standing equilibrium:
///
/// `u = f - alpha x r - omega x (omega x r) - 2 * (omega x r_dot) + (0, GRAVITY, 0)`.
///
/// Returns `Vec3::ZERO` when standing still (`ThoraxDrive::standing()`, `r_dot = 0`)
/// or if any input component is non-finite.
#[must_use]
pub fn non_inertial_specific_force(drive: &ThoraxDrive, r: Vec3, r_dot: Vec3) -> Vec3 {
    if !drive.specific_force.is_finite()
        || !drive.omega.is_finite()
        || !drive.alpha.is_finite()
        || !r.is_finite()
        || !r_dot.is_finite()
    {
        return Vec3::ZERO;
    }
    drive.specific_force
        - drive.alpha.cross(r)
        - drive.omega.cross(drive.omega.cross(r))
        - 2.0 * drive.omega.cross(r_dot)
        + Vec3::new(0.0, GRAVITY, 0.0)
}

/// Smooth unilateral hinge `h(x) = 0.5 * (x + sqrt(x^2 + w^2))`.
#[inline]
#[must_use]
pub fn smooth_hinge(x: f32, corner_w: f32) -> f32 {
    let w = corner_w.abs();
    0.5 * (x + (x * x + w * w).sqrt())
}

/// Exact derivative of [`smooth_hinge`]: `h'(x) = 0.5 * (1 + x / sqrt(x^2 + w^2))`.
#[inline]
#[must_use]
pub fn smooth_hinge_prime(x: f32, corner_w: f32) -> f32 {
    let w = corner_w.abs();
    let denom = (x * x + w * w).sqrt();
    if denom <= 1e-12 {
        if x >= 0.0 { 1.0 } else { 0.0 }
    } else {
        0.5 * (1.0 + x / denom)
    }
}

/// One unilateral smooth-corner skin or garment strap constraint in 5-DOF space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrapConstraint {
    /// Unitized 5-DOF constraint direction (`||direction|| == 1.0`).
    pub direction: [f32; 5],
    /// Unilateral slack threshold `b_m` before the strap engages (m).
    pub slack_m: f32,
    /// Viscous damping `d_m` active when the strap engages (N*s/m).
    pub damping: f32,
    /// Elastic strap stiffness `k_m` when engaged (N/m).
    pub stiffness: f32,
}

impl StrapConstraint {
    fn new(raw_dir: [f32; 5], slack_m: f32, damping: f32, stiffness: f32) -> Self {
        Self {
            direction: normalize5(raw_dir),
            slack_m,
            damping,
            stiffness,
        }
    }
}

/// Output sample returned by [`SoftTissueStrapSolver::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrapTissueSample {
    /// Apex/tip displacement in thorax frame (m).
    pub tip_offset_m: Vec3,
    /// Center-of-mass displacement in thorax frame (m).
    pub mean_offset_m: Vec3,
    /// Maximum unilateral strap tension across the 12 straps (N).
    pub max_strap_tension: f32,
    /// Apex/tip linear speed in thorax frame (m/s).
    pub speed_mps: f32,
}

/// Zero-allocation 5-DOF nonlinear thorax-driven soft-tissue solver with 12
/// unilateral smooth-corner straps and radial stop protection.
#[derive(Clone, Debug)]
pub struct SoftTissueStrapSolver {
    params: StrapTissueParams,
    z: [f32; 5],
    z_dot: [f32; 5],
    straps: [StrapConstraint; 12],
    strap_h0: [f32; 12],
    prev_drive: ThoraxDrive,
    center: Vec3,
    corner_w: f32,
    stop_radius: f32,
    modal_mass: [f32; 5],
    stiffness: [[f32; 5]; 5],
    damping: [[f32; 5]; 5],
    side_sign: f32,
}

impl SoftTissueStrapSolver {
    /// Constructs a validated solver for the given [`StrapTissueParams`].
    ///
    /// Returns `Err` if `volume_ml` is non-finite or outside `100.0..=1000.0`,
    /// or if `softness` or `damping_scale` is non-finite or non-positive.
    pub fn new(params: StrapTissueParams) -> Result<Self, &'static str> {
        if !params.volume_ml.is_finite() || !(100.0..=1000.0).contains(&params.volume_ml) {
            return Err("volume_ml must be finite and within 100.0..=1000.0");
        }
        if !params.softness.is_finite() || params.softness <= 0.0 {
            return Err("softness must be finite and positive");
        }
        if !params.damping_scale.is_finite() || params.damping_scale <= 0.0 {
            return Err("damping_scale must be finite and positive");
        }

        let clean_params = StrapTissueParams {
            volume_ml: params.volume_ml,
            regime: params.regime,
            side: params.side,
            softness: params.softness.clamp(1.0, 2.0),
            damping_scale: params.damping_scale.clamp(0.25, 2.0),
        };

        let side_sign = clean_params.side.lateral_sign();
        let mass_kg = clean_params.mass_kg();
        let vol_m3 = clean_params.volume_ml * 1.0e-6;
        let radius_m = (3.0 * vol_m3 / (2.0 * PI)).powf(1.0 / 3.0);
        let radius_scale = (clean_params.volume_ml / 300.0).powf(1.0 / 3.0);

        let center = Vec3::new(
            side_sign * (0.088 + 0.12 * radius_m),
            -0.015 - 0.15 * radius_m,
            0.115 + 0.60 * radius_m,
        );

        let modal_mass = [
            mass_kg,
            mass_kg,
            mass_kg,
            0.45 * mass_kg,
            0.45 * mass_kg,
        ];

        // Bare natural frequencies scale roughly as V^(-0.30): smaller volumes
        // sit tighter and vibrate faster; larger volumes sway slower and further.
        let vol_ratio = (clean_params.volume_ml / 300.0).clamp(0.3, 3.5);
        let f_bare_y = 3.8 * vol_ratio.powf(-0.30);
        let freqs_hz = [
            0.92 * f_bare_y,
            f_bare_y,
            1.35 * f_bare_y,
            1.55 * f_bare_y,
            1.65 * f_bare_y,
        ];

        let reg_k = clean_params.regime.stiffness_scale();
        let reg_c = clean_params.regime.damping_scale();
        let mut s_diag = [0.0f32; 5];
        for i in 0..5 {
            let omega_n = 2.0 * PI * freqs_hz[i];
            s_diag[i] = modal_mass[i] * omega_n * omega_n * reg_k;
        }

        let mut stiffness = [[0.0f32; 5]; 5];
        for i in 0..5 {
            stiffness[i][i] = s_diag[i];
        }
        // Symmetric physical cross-couplings between translation and shape modes.
        let k_13 = 0.22 * (s_diag[1] * s_diag[3]).sqrt();
        stiffness[1][3] = k_13;
        stiffness[3][1] = k_13;

        let k_04 = 0.22 * (s_diag[0] * s_diag[4]).sqrt();
        stiffness[0][4] = k_04;
        stiffness[4][0] = k_04;

        let k_12 = -0.10 * (s_diag[1] * s_diag[2]).sqrt();
        stiffness[1][2] = k_12;
        stiffness[2][1] = k_12;

        let k_02 = 0.08 * side_sign * (s_diag[0] * s_diag[2]).sqrt();
        stiffness[0][2] = k_02;
        stiffness[2][0] = k_02;

        let zeta_bare = 0.18;
        let mut c_diag = [0.0f32; 5];
        for i in 0..5 {
            c_diag[i] = 2.0 * zeta_bare * reg_c * (modal_mass[i] * s_diag[i]).sqrt();
        }
        let mut damping = [[0.0f32; 5]; 5];
        for i in 0..5 {
            damping[i][i] = c_diag[i];
        }
        let c_13 = 0.15 * (c_diag[1] * c_diag[3]).sqrt();
        damping[1][3] = c_13;
        damping[3][1] = c_13;

        let c_04 = 0.15 * (c_diag[0] * c_diag[4]).sqrt();
        damping[0][4] = c_04;
        damping[4][0] = c_04;

        // Apply NatuPy-style modifiers: S -> S / softness, C -> damping_scale * C.
        let inv_s = 1.0 / clean_params.softness;
        let damp_c = clean_params.damping_scale;
        for i in 0..5 {
            for j in 0..5 {
                stiffness[i][j] *= inv_s;
                damping[i][j] *= damp_c;
            }
        }

        let corner_w = 0.0015;
        let stop_radius = 0.035 + 0.85 * radius_m;

        // Build 12 unilateral smooth-corner skin/garment straps.
        // Scaling n -> n / sqrt(s) with unitized direction translates to
        // k_m -> k_m / s and b_m -> b_m * sqrt(s).
        let sqrt_s = clean_params.softness.sqrt();
        let slack_reg = clean_params.regime.slack_scale();
        let k_reg = clean_params.regime.strap_stiffness_scale();
        let k_base = s_diag[1].max(1.0);
        let d_base = c_diag[1].max(0.1);

        let garment_slack = |base_m: f32| base_m * radius_scale * slack_reg * sqrt_s;
        let chest_slack = |base_m: f32| base_m * radius_scale * sqrt_s;
        let garment_k = |factor: f32| factor * k_base * k_reg * inv_s;
        let chest_k = |factor: f32| factor * k_base * inv_s;
        let strap_d = |factor: f32| factor * d_base * reg_c * damp_c;

        let straps = [
            // 1. Posterior ribcage stop (-Z)
            StrapConstraint::new(
                [0.0, 0.0, -1.0, 0.15, 0.0],
                chest_slack(0.0045),
                strap_d(1.4),
                chest_k(3.6),
            ),
            // 2. Upper-rib posterior-superior stop (-Z, +Y)
            StrapConstraint::new(
                [0.0, 0.35, -0.94, -0.25, 0.0],
                chest_slack(0.0055),
                strap_d(1.1),
                chest_k(2.6),
            ),
            // 3. Inferior skin / underband support (-Y)
            StrapConstraint::new(
                [0.0, -1.0, 0.0, -0.35, 0.0],
                garment_slack(0.011),
                strap_d(1.0),
                garment_k(1.8),
            ),
            // 4. Inferior-anterior inframammary sling (-Y, +Z)
            StrapConstraint::new(
                [0.0, -0.78, 0.62, -0.30, 0.0],
                garment_slack(0.013),
                strap_d(0.95),
                garment_k(1.6),
            ),
            // 5. Superior shoulder strap / upper-pole skin (+Y)
            StrapConstraint::new(
                [0.0, 1.0, 0.0, 0.30, 0.0],
                garment_slack(0.010),
                strap_d(1.05),
                garment_k(1.9),
            ),
            // 6. Superior-anterior bounce arrest (+Y, +Z)
            StrapConstraint::new(
                [0.0, 0.72, 0.69, 0.35, 0.0],
                garment_slack(0.012),
                strap_d(0.9),
                garment_k(1.5),
            ),
            // 7. Anterior cup compression (+Z)
            StrapConstraint::new(
                [0.0, 0.0, 1.0, -0.20, 0.0],
                garment_slack(0.014),
                strap_d(0.85),
                garment_k(1.4),
            ),
            // 8. Lateral side-sling (+side_sign * X, +Z)
            StrapConstraint::new(
                [side_sign * 0.85, 0.0, 0.52, 0.0, side_sign * 0.30],
                garment_slack(0.013),
                strap_d(0.85),
                garment_k(1.35),
            ),
            // 9. Lateral-inferior wing (+side_sign * X, -Y)
            StrapConstraint::new(
                [side_sign * 0.76, -0.65, 0.0, -0.20, side_sign * 0.30],
                garment_slack(0.012),
                strap_d(0.9),
                garment_k(1.45),
            ),
            // 10. Medial cleavage / gore strap (-side_sign * X)
            StrapConstraint::new(
                [-side_sign * 0.94, 0.0, 0.34, 0.0, -side_sign * 0.35],
                garment_slack(0.0085),
                strap_d(1.05),
                garment_k(1.95),
            ),
            // 11. Medial-superior cross-strap (-side_sign * X, +Y)
            StrapConstraint::new(
                [-side_sign * 0.68, 0.73, 0.0, 0.22, -side_sign * 0.30],
                garment_slack(0.0105),
                strap_d(0.95),
                garment_k(1.6),
            ),
            // 12. Pectoral / lateral-superior arm-swing strap (+side_sign * X, +Y)
            StrapConstraint::new(
                [side_sign * 0.65, 0.76, 0.0, 0.25, side_sign * 0.35],
                garment_slack(0.0115),
                strap_d(0.9),
                garment_k(1.5),
            ),
        ];

        let mut strap_h0 = [0.0f32; 12];
        for (i, strap) in straps.iter().enumerate() {
            strap_h0[i] = smooth_hinge(-strap.slack_m, corner_w);
        }

        Ok(Self {
            params: clean_params,
            z: [0.0; 5],
            z_dot: [0.0; 5],
            straps,
            strap_h0,
            prev_drive: ThoraxDrive::standing(),
            center,
            corner_w,
            stop_radius,
            modal_mass,
            stiffness,
            damping,
            side_sign,
        })
    }

    /// Resets the generalized state and drive history back to static standing equilibrium.
    pub fn reset(&mut self) {
        self.z = [0.0; 5];
        self.z_dot = [0.0; 5];
        self.prev_drive = ThoraxDrive::standing();
    }

    /// Returns the validated solver parameters.
    #[must_use]
    pub const fn params(&self) -> StrapTissueParams {
        self.params
    }

    /// Returns the thorax-frame lever arm from spine pivot to tissue CoM (m).
    #[must_use]
    pub const fn center(&self) -> Vec3 {
        self.center
    }

    /// Returns the 12 unilateral strap constraints.
    #[must_use]
    pub const fn straps(&self) -> &[StrapConstraint; 12] {
        &self.straps
    }

    /// Returns the current 5-DOF generalized displacement and velocity `(z, z_dot)`.
    #[must_use]
    pub const fn state(&self) -> ([f32; 5], [f32; 5]) {
        (self.z, self.z_dot)
    }

    /// Samples the current output without advancing time.
    #[must_use]
    pub fn sample(&self) -> StrapTissueSample {
        let mut max_strap_tension = 0.0f32;
        for (i, strap) in self.straps.iter().enumerate() {
            let proj = dot5(strap.direction, self.z);
            let h = smooth_hinge(proj - strap.slack_m, self.corner_w);
            let tension = (strap.stiffness * (h - self.strap_h0[i])).max(0.0);
            if tension > max_strap_tension {
                max_strap_tension = tension;
            }
        }
        StrapTissueSample {
            tip_offset_m: self.tip_offset_from_z(self.z),
            mean_offset_m: self.mean_offset_from_z(self.z),
            max_strap_tension,
            speed_mps: self.tip_offset_from_z(self.z_dot).length(),
        }
    }

    /// Advances the 5-DOF nonlinear solver across `dt_s` seconds under `drive`,
    /// linearly interpolating drive over `<= MAX_SUBSTEP_S` substeps (capped at
    /// 64 substeps per call) with zero heap allocations.
    pub fn step(&mut self, dt_s: f32, drive: ThoraxDrive) -> StrapTissueSample {
        let clean_drive = drive.sanitized();
        if !dt_s.is_finite() || dt_s <= 0.0 {
            self.prev_drive = clean_drive;
            return self.sample();
        }

        let dt_capped = dt_s.min(MAX_SUBSTEPS_PER_CALL as f32 * MAX_SUBSTEP_S);
        let substeps = ((dt_capped / MAX_SUBSTEP_S).ceil() as usize).clamp(1, MAX_SUBSTEPS_PER_CALL);
        let sub_dt = dt_capped / substeps as f32;
        let start_drive = self.prev_drive;
        let mass_kg = self.modal_mass[0];

        let mut max_strap_tension = 0.0f32;

        for step_idx in 1..=substeps {
            let alpha_t = step_idx as f32 / substeps as f32;
            let sub_drive = start_drive.lerp(clean_drive, alpha_t);

            let mean_off = self.mean_offset_from_z(self.z);
            let mean_vel = self.mean_offset_from_z(self.z_dot);
            let r = self.center + mean_off;
            let u_inertial = non_inertial_specific_force(&sub_drive, r, mean_vel);

            // Arm-swing fascia pull (zero when arm_swing == 0.0).
            let ipsi = sub_drive.arm_swing * self.side_sign;
            let u_arm = Vec3::new(-self.side_sign * 1.4 * ipsi, 0.9 * ipsi, 0.35 * ipsi.abs());
            let u = u_inertial + u_arm;

            // Virtual-work projection P^T * (m * u) onto the 5 generalized DOFs.
            let mut f_total = [
                mass_kg * u.x,
                mass_kg * u.y,
                mass_kg * u.z,
                mass_kg * (0.18 * u.y - 0.08 * u.z),
                mass_kg * (0.18 * u.x - 0.06 * self.side_sign * u.z),
            ];

            // Linear stiffness S * z and viscous damping C * z_dot.
            for i in 0..5 {
                let mut f_lin = 0.0f32;
                for j in 0..5 {
                    f_lin += self.stiffness[i][j] * self.z[j] + self.damping[i][j] * self.z_dot[j];
                }
                f_total[i] -= f_lin;
            }

            // 12 unilateral smooth-corner skin and garment straps.
            let mut step_max_tension = 0.0f32;
            for (m, strap) in self.straps.iter().enumerate() {
                let proj = dot5(strap.direction, self.z);
                let proj_vel = dot5(strap.direction, self.z_dot);
                let x = proj - strap.slack_m;
                let h = smooth_hinge(x, self.corner_w);
                let hp = smooth_hinge_prime(x, self.corner_w);
                let tension = (strap.stiffness * (h - self.strap_h0[m])).max(0.0);
                if tension > step_max_tension {
                    step_max_tension = tension;
                }
                let f_strap = strap.stiffness * (h - self.strap_h0[m]) + strap.damping * hp * proj_vel;
                for i in 0..5 {
                    f_total[i] -= f_strap * strap.direction[i];
                }
            }
            max_strap_tension = max_strap_tension.max(step_max_tension);

            // Radial stop spring to prevent unbounded excursion under extreme shocks.
            let r_sq = self.z[0] * self.z[0]
                + self.z[1] * self.z[1]
                + self.z[2] * self.z[2]
                + 0.35 * (self.z[3] * self.z[3] + self.z[4] * self.z[4]);
            let r_norm = r_sq.sqrt();
            if r_norm > self.stop_radius && r_norm > 1e-8 {
                let excess = r_norm - self.stop_radius;
                let k_stop = 6.0 * self.stiffness[1][1];
                let d_stop = 1.2 * (self.modal_mass[1] * k_stop).sqrt();
                let inv_r = 1.0 / r_norm;
                let radial_vel = (self.z[0] * self.z_dot[0]
                    + self.z[1] * self.z_dot[1]
                    + self.z[2] * self.z_dot[2]
                    + 0.35 * (self.z[3] * self.z_dot[3] + self.z[4] * self.z_dot[4]))
                    * inv_r;
                let f_stop = k_stop * excess + d_stop * radial_vel.max(0.0);
                let weights = [1.0f32, 1.0, 1.0, 0.35, 0.35];
                for i in 0..5 {
                    f_total[i] -= f_stop * weights[i] * self.z[i] * inv_r;
                }
            }

            // Semi-implicit Euler update.
            for i in 0..5 {
                let accel = f_total[i] / self.modal_mass[i];
                self.z_dot[i] += accel * sub_dt;
                self.z[i] += self.z_dot[i] * sub_dt;
            }

            self.sanitize_state();
        }

        self.prev_drive = clean_drive;

        StrapTissueSample {
            tip_offset_m: self.tip_offset_from_z(self.z),
            mean_offset_m: self.mean_offset_from_z(self.z),
            max_strap_tension,
            speed_mps: self.tip_offset_from_z(self.z_dot).length(),
        }
    }

    /// Returns `(freq_scale, damp_scale, hang_scale)` multipliers ready to
    /// compose with [`crate::SoftTissueProfile`] and [`crate::ModalJiggle`].
    #[must_use]
    pub fn to_soft_tissue_modifiers(&self) -> (f32, f32, f32) {
        let vol_factor = (300.0 / self.params.volume_ml).powf(0.22);
        let freq_scale =
            ((self.params.regime.stiffness_scale() / self.params.softness).sqrt() * vol_factor)
                .clamp(0.45, 2.2);
        let damp_scale =
            (self.params.regime.damping_scale() * self.params.damping_scale).clamp(0.35, 2.5);
        let hang_scale =
            (self.params.regime.slack_scale() * self.params.softness.sqrt() / vol_factor)
                .clamp(0.25, 2.5);
        (freq_scale, damp_scale, hang_scale)
    }

    #[inline]
    fn mean_offset_from_z(&self, v: [f32; 5]) -> Vec3 {
        Vec3::new(
            v[0] + 0.18 * v[4],
            v[1] + 0.18 * v[3],
            v[2] - 0.08 * v[3] - 0.06 * self.side_sign * v[4],
        )
    }

    #[inline]
    fn tip_offset_from_z(&self, v: [f32; 5]) -> Vec3 {
        Vec3::new(
            1.25 * v[0] + 0.55 * v[4],
            1.25 * v[1] + 0.55 * v[3],
            1.20 * v[2] - 0.25 * v[3] - 0.15 * self.side_sign * v[4],
        )
    }

    fn sanitize_state(&mut self) {
        for i in 0..5 {
            if !self.z[i].is_finite() || !self.z_dot[i].is_finite() {
                self.z = [0.0; 5];
                self.z_dot = [0.0; 5];
                return;
            }
        }
        let max_z = self.stop_radius * 2.0;
        let norm_sq: f32 = self.z.iter().map(|v| v * v).sum();
        if norm_sq > max_z * max_z {
            let scale = max_z / norm_sq.sqrt();
            for i in 0..5 {
                self.z[i] *= scale;
                self.z_dot[i] = self.z_dot[i].clamp(-10.0, 10.0);
            }
        }
    }
}

/// Applies the physically computed `(freq_scale, damp_scale, hang_scale)`
/// modifiers from [`SoftTissueStrapSolver::to_soft_tissue_modifiers`] onto the
/// chest region of `profile`, leaving all other soft-tissue regions untouched.
pub fn apply_strap_regime_to_profile(
    profile: &mut crate::SoftTissueProfile,
    params: StrapTissueParams,
) -> Result<(), &'static str> {
    let (freq_scale, damp_scale, hang_scale) =
        SoftTissueStrapSolver::new(params)?.to_soft_tissue_modifiers();
    let base = profile.base_region(crate::SoftTissueRegion::Chest);
    let mul_finite = |b: f32, s: f32, lo: f32, hi: f32| {
        let base_val = if b.is_finite() && b > 0.0 { b } else { 1.0 };
        let scale_val = if s.is_finite() && s > 0.0 { s } else { 1.0 };
        (base_val * scale_val).clamp(lo, hi)
    };
    profile.set_override(
        crate::SoftTissueRegion::Chest,
        Some(crate::SoftTissueRegionControl {
            stiffness: mul_finite(base.stiffness, freq_scale * freq_scale, 0.05, 25.0),
            damping: mul_finite(base.damping, damp_scale, 0.05, 25.0),
            hang: mul_finite(base.hang, hang_scale, 0.05, 10.0),
            firmness: mul_finite(base.firmness, freq_scale, 0.05, 10.0),
        }),
    );
    Ok(())
}

#[inline]
fn dot5(a: [f32; 5], b: [f32; 5]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4]
}

#[inline]
fn normalize5(v: [f32; 5]) -> [f32; 5] {
    let len = dot5(v, v).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        return [0.0, 1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / len;
    [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv, v[4] * inv]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak_vertical_amplitude(params: StrapTissueParams) -> f32 {
        let mut solver = SoftTissueStrapSolver::new(params).expect("valid params");
        let dt = 1.0 / 120.0;
        let run_hz = 2.9f32;
        let mut min_y = 0.0f32;
        let mut max_y = 0.0f32;
        for frame in 0..240 {
            let t = frame as f32 * dt;
            let phase = 2.0 * PI * run_hz * t;
            let accel_y = 1.45 * GRAVITY * phase.sin();
            let drive = ThoraxDrive {
                specific_force: Vec3::new(0.0, -GRAVITY - accel_y, 0.0),
                omega: Vec3::ZERO,
                alpha: Vec3::ZERO,
                arm_swing: 0.0,
            };
            let sample = solver.step(dt, drive);
            if frame >= 60 {
                min_y = min_y.min(sample.tip_offset_m.y);
                max_y = max_y.max(sample.tip_offset_m.y);
            }
        }
        max_y - min_y
    }

    fn estimate_natural_frequency_hz(params: StrapTissueParams) -> f32 {
        let mut solver = SoftTissueStrapSolver::new(params).expect("valid params");
        // Short downward impulse then free ringdown at standing drive.
        let impulse_drive = ThoraxDrive {
            specific_force: Vec3::new(0.0, -GRAVITY - 18.0, 0.0),
            ..ThoraxDrive::standing()
        };
        let dt = 0.002f32;
        for _ in 0..10 {
            solver.step(dt, impulse_drive);
        }
        let mut prev_y = solver.sample().tip_offset_m.y;
        let mut crossings = [0.0f32; 8];
        let mut count = 0usize;
        for step in 1..=1000 {
            let t = step as f32 * dt;
            let y = solver.step(dt, ThoraxDrive::standing()).tip_offset_m.y;
            if prev_y < 0.0 && y >= 0.0 && count < crossings.len() {
                let frac = -prev_y / (y - prev_y).max(1e-9);
                crossings[count] = t - dt + frac * dt;
                count += 1;
            }
            prev_y = y;
        }
        assert!(count >= 2, "expected >= 2 upward zero crossings, got {count}");
        let period = (crossings[count - 1] - crossings[0]) / (count - 1) as f32;
        1.0 / period
    }

    #[test]
    fn standing_equilibrium_has_zero_non_inertial_force_and_tiny_offset() {
        let standing = ThoraxDrive::standing();
        let u = non_inertial_specific_force(&standing, Vec3::new(0.09, -0.02, 0.14), Vec3::ZERO);
        assert!(u.length() < 1e-6, "standing u should be zero, got {u:?}");

        for &vol in &CANONICAL_VOLUMES_ML {
            for regime in [
                SupportRegime::Bare,
                SupportRegime::Bikini,
                SupportRegime::EverydayBra,
                SupportRegime::SportsBra,
            ] {
                let mut solver =
                    SoftTissueStrapSolver::new(StrapTissueParams::new(vol, regime, TissueSide::Left))
                        .expect("valid params");
                let mut max_tip = 0.0f32;
                for _ in 0..120 {
                    let s = solver.step(1.0 / 60.0, standing);
                    max_tip = max_tip.max(s.tip_offset_m.length());
                    assert!(s.max_strap_tension < 1e-5);
                }
                assert!(
                    max_tip < 1e-6,
                    "standing tip offset {max_tip} exceeded 1e-6 for vol={vol}, regime={regime:?}"
                );
            }
        }
    }

    #[test]
    fn coriolis_and_centrifugal_turn_response_mirrors_left_and_right() {
        let mut left = SoftTissueStrapSolver::new(StrapTissueParams::new(
            400.0,
            SupportRegime::Bare,
            TissueSide::Left,
        ))
        .expect("valid");
        let mut right = SoftTissueStrapSolver::new(StrapTissueParams::new(
            400.0,
            SupportRegime::Bare,
            TissueSide::Right,
        ))
        .expect("valid");

        // Analytical check of centrifugal + Coriolis components.
        let spin = ThoraxDrive {
            specific_force: Vec3::new(0.0, -GRAVITY, 0.0),
            omega: Vec3::new(0.0, 5.0, 0.0),
            alpha: Vec3::ZERO,
            arm_swing: 0.0,
        };
        let u_l = non_inertial_specific_force(&spin, left.center(), Vec3::new(0.0, 0.0, 0.2));
        let u_r = non_inertial_specific_force(&spin, right.center(), Vec3::new(0.0, 0.0, 0.2));
        assert!(u_l.z > 0.0 && u_r.z > 0.0, "centrifugal pushes forward");
        assert!((u_l.z - u_r.z).abs() < 1e-5);

        // Pure spin around +Y pushes Left outward (+X) and Right outward (-X).
        // Under the same axial spin +omega_y, Coriolis breaks reflection symmetry
        // transiently (since omega is a pseudovector). With mirrored spin (-omega_y)
        // the dynamic trajectory is an exact X mirror.
        let spin_mirror = ThoraxDrive {
            omega: Vec3::new(0.0, -5.0, 0.0),
            ..spin
        };
        let mut sample_l = StrapTissueSample::default();
        let mut sample_r = StrapTissueSample::default();
        for _ in 0..90 {
            sample_l = left.step(1.0 / 60.0, spin);
            sample_r = right.step(1.0 / 60.0, spin_mirror);
        }
        assert!(
            sample_l.tip_offset_m.x > 1e-4 && sample_r.tip_offset_m.x < -1e-4,
            "centrifugal turn must push left (+X) and right (-X) outward: L={:?} R={:?}",
            sample_l.tip_offset_m,
            sample_r.tip_offset_m
        );
        assert!((sample_l.tip_offset_m.x + sample_r.tip_offset_m.x).abs() < 1e-6);
        assert!((sample_l.tip_offset_m.y - sample_r.tip_offset_m.y).abs() < 1e-6);
        assert!((sample_l.tip_offset_m.z - sample_r.tip_offset_m.z).abs() < 1e-6);

        // Mirrored yaw angular acceleration (alpha_y vs -alpha_y) produces exact X mirror.
        left.reset();
        right.reset();
        let yaw_l = ThoraxDrive {
            specific_force: Vec3::new(0.0, -GRAVITY, 0.0),
            omega: Vec3::new(0.0, 3.0, 0.0),
            alpha: Vec3::new(0.0, 12.0, 0.0),
            arm_swing: 0.4,
        };
        let yaw_r = ThoraxDrive {
            specific_force: Vec3::new(0.0, -GRAVITY, 0.0),
            omega: Vec3::new(0.0, -3.0, 0.0),
            alpha: Vec3::new(0.0, -12.0, 0.0),
            arm_swing: -0.4,
        };
        for _ in 0..45 {
            sample_l = left.step(1.0 / 60.0, yaw_l);
            sample_r = right.step(1.0 / 60.0, yaw_r);
        }
        assert!((sample_l.tip_offset_m.x + sample_r.tip_offset_m.x).abs() < 1e-6);
        assert!((sample_l.tip_offset_m.y - sample_r.tip_offset_m.y).abs() < 1e-6);
        assert!((sample_l.tip_offset_m.z - sample_r.tip_offset_m.z).abs() < 1e-6);
    }

    #[test]
    fn support_regime_orders_peak_bounce_sports_bra_less_than_everyday_less_than_bare() {
        let vol = 534.21;
        let sports = peak_vertical_amplitude(StrapTissueParams::new(
            vol,
            SupportRegime::SportsBra,
            TissueSide::Left,
        ));
        let everyday = peak_vertical_amplitude(StrapTissueParams::new(
            vol,
            SupportRegime::EverydayBra,
            TissueSide::Left,
        ));
        let bikini = peak_vertical_amplitude(StrapTissueParams::new(
            vol,
            SupportRegime::Bikini,
            TissueSide::Left,
        ));
        let bare = peak_vertical_amplitude(StrapTissueParams::new(
            vol,
            SupportRegime::Bare,
            TissueSide::Left,
        ));

        assert!(
            sports < everyday && everyday < bikini && bikini < bare,
            "expected sports ({sports}) < everyday ({everyday}) < bikini ({bikini}) < bare ({bare})"
        );
    }

    #[test]
    fn larger_volume_increases_sway_and_lowers_natural_frequency() {
        let small = StrapTissueParams::new(100.0, SupportRegime::Bare, TissueSide::Left);
        let large = StrapTissueParams::new(984.55, SupportRegime::Bare, TissueSide::Left);

        let amp_small = peak_vertical_amplitude(small);
        let amp_large = peak_vertical_amplitude(large);
        assert!(
            amp_large > amp_small * 1.5,
            "expected 984.55 mL sway ({amp_large}) >> 100 mL sway ({amp_small})"
        );

        let f_small = estimate_natural_frequency_hz(small);
        let f_large = estimate_natural_frequency_hz(large);
        assert!(
            f_large < f_small,
            "expected 984.55 mL freq ({f_large} Hz) < 100 mL freq ({f_small} Hz)"
        );
    }

    #[test]
    fn softness_and_damping_scale_monotonicity() {
        let base = StrapTissueParams::new(400.0, SupportRegime::EverydayBra, TissueSide::Left);
        let s1 = peak_vertical_amplitude(base.with_modifiers(1.0, 1.0));
        let s2 = peak_vertical_amplitude(base.with_modifiers(1.5, 1.0));
        let s3 = peak_vertical_amplitude(base.with_modifiers(2.0, 1.0));
        assert!(
            s1 < s2 && s2 < s3,
            "higher softness must increase sway: {s1} < {s2} < {s3}"
        );

        let d1 = peak_vertical_amplitude(base.with_modifiers(1.0, 0.25));
        let d2 = peak_vertical_amplitude(base.with_modifiers(1.0, 1.0));
        let d3 = peak_vertical_amplitude(base.with_modifiers(1.0, 2.0));
        assert!(
            d1 > d2 && d2 > d3,
            "higher damping_scale must reduce sway: {d1} > {d2} > {d3}"
        );
    }

    #[test]
    fn non_finite_and_huge_dt_safety() {
        let mut solver = SoftTissueStrapSolver::new(StrapTissueParams::default()).expect("valid");
        let bad_drive = ThoraxDrive {
            specific_force: Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
            omega: Vec3::NAN,
            alpha: Vec3::INFINITY,
            arm_swing: f32::NAN,
        };

        for bad_dt in [f32::NAN, f32::INFINITY, -0.5, 0.0, 1000.0] {
            let sample = solver.step(bad_dt, bad_drive);
            assert!(sample.tip_offset_m.is_finite());
            assert!(sample.mean_offset_m.is_finite());
            assert!(sample.max_strap_tension.is_finite());
            assert!(sample.speed_mps.is_finite());
        }

        // Huge dt with extreme valid acceleration stays bounded and finite.
        let shock = ThoraxDrive {
            specific_force: Vec3::new(200.0, -300.0, 200.0),
            omega: Vec3::new(20.0, 20.0, 20.0),
            alpha: Vec3::new(100.0, 100.0, 100.0),
            arm_swing: 1.0,
        };
        let s = solver.step(50.0, shock);
        assert!(s.tip_offset_m.is_finite());
        assert!(s.tip_offset_m.length() < 0.5);
        assert!(s.speed_mps.is_finite());

        solver.reset();
        let after_reset = solver.sample();
        assert_eq!(after_reset.tip_offset_m, Vec3::ZERO);
    }

    #[test]
    fn zero_alloc_stack_step_and_soft_tissue_modifiers() {
        assert!(std::mem::size_of::<SoftTissueStrapSolver>() < 1024);
        let mut solver = SoftTissueStrapSolver::new(StrapTissueParams::new(
            300.0,
            SupportRegime::SportsBra,
            TissueSide::Right,
        ))
        .expect("valid");
        for strap in solver.straps() {
            let len_sq: f32 = strap.direction.iter().map(|v| v * v).sum();
            assert!((len_sq - 1.0).abs() < 1e-5, "strap direction must be unitized");
        }
        let drive = ThoraxDrive {
            specific_force: Vec3::new(0.0, -GRAVITY - 10.0, 0.0),
            omega: Vec3::new(0.0, 1.5, 0.0),
            alpha: Vec3::ZERO,
            arm_swing: ThoraxDrive::arm_swing_from_upper_arm_deg(35.0, -35.0),
        };
        for _ in 0..500 {
            let s = solver.step(1.0 / 120.0, drive);
            assert!(s.tip_offset_m.is_finite());
        }
        let (freq, damp, hang) = solver.to_soft_tissue_modifiers();
        assert!((0.45..=2.2).contains(&freq));
        assert!((0.35..=2.5).contains(&damp));
        assert!((0.25..=2.5).contains(&hang));
        assert!(freq > 1.5 && damp > 1.5 && hang < 0.5);
    }

    #[test]
    fn invalid_params_return_validation_error() {
        for bad_vol in [0.0, -100.0, 99.9, 1000.1, f32::NAN, f32::INFINITY] {
            let params = StrapTissueParams::new(bad_vol, SupportRegime::Bare, TissueSide::Left);
            assert!(
                SoftTissueStrapSolver::new(params).is_err(),
                "volume {bad_vol} should fail validation"
            );
        }
        for bad_mod in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let p1 = StrapTissueParams::default().with_modifiers(bad_mod, 1.0);
            let p2 = StrapTissueParams::default().with_modifiers(1.0, bad_mod);
            assert!(SoftTissueStrapSolver::new(p1).is_err());
            assert!(SoftTissueStrapSolver::new(p2).is_err());
        }
    }

    #[test]
    fn smooth_hinge_derivative_matches_finite_difference() {
        let w = 0.002;
        let eps = 1e-4;
        for x in [-0.02, -0.002, 0.0, 0.002, 0.02] {
            let fd = (smooth_hinge(x + eps, w) - smooth_hinge(x - eps, w)) / (2.0 * eps);
            let analytic = smooth_hinge_prime(x, w);
            assert!(
                (fd - analytic).abs() < 5e-3,
                "x={x}: fd={fd} vs analytic={analytic}"
            );
        }
    }

    #[test]
    fn person_recipe_applies_strap_regime_to_modal_jiggle() {
        use crate::{
            Jiggle, JiggleDrive, ModalJiggle, Motion, Person, PersonRecipe, SoftTissueRegion,
            VoluntaryFlex,
        };

        let mut extreme = PersonRecipe::woman(99, f32::NAN, 0.0);
        extreme.sex = f32::NEG_INFINITY;
        extreme.body_fat = f32::INFINITY;
        extreme.mass_kg = None;
        extreme.body.set(BodyArea::Bust, 20.0);
        let p_none =
            StrapTissueParams::from_person_recipe(&extreme, SupportRegime::Bare, TissueSide::Left);
        assert!(p_none.volume_ml.is_finite() && (100.0..=984.55).contains(&p_none.volume_ml));
        assert!(SoftTissueStrapSolver::new(p_none).is_ok());

        extreme.mass_kg = Some(f32::NAN);
        let p_nan =
            StrapTissueParams::from_person_recipe(&extreme, SupportRegime::SportsBra, TissueSide::Right);
        assert!(p_nan.volume_ml.is_finite() && (100.0..=984.55).contains(&p_nan.volume_ml));
        assert!(SoftTissueStrapSolver::new(p_nan).is_ok());

        let recipe = PersonRecipe::woman(7, 1.66, 62.0);
        let person = Person::new(&recipe).expect("person");
        let jiggle = Jiggle::new(&person).expect("jiggle");
        let base_profile = person.soft_tissue_profile(&VoluntaryFlex::RELAXED);

        let mut run_regime = |regime: SupportRegime| {
            let params = StrapTissueParams::from_person_recipe(&recipe, regime, TissueSide::Left);
            assert!(
                params.volume_ml.is_finite() && (100.0..=984.55).contains(&params.volume_ml),
                "unexpected volume {} for {regime:?}",
                params.volume_ml
            );
            let mut profile = base_profile;
            apply_strap_regime_to_profile(&mut profile, params).expect("apply strap regime");
            for region in SoftTissueRegion::ALL {
                if region != SoftTissueRegion::Chest {
                    assert_eq!(profile.region(region), base_profile.region(region));
                    assert_eq!(
                        profile.override_for(region),
                        base_profile.override_for(region)
                    );
                }
            }

            let mut modal = ModalJiggle::from_jiggle(&person, &jiggle);
            modal.apply_soft_tissue_profile(&profile);
            let freqs = modal.modal_frequencies_hz();
            let chest_stiffness = profile.region(SoftTissueRegion::Chest).stiffness;

            let dt = 1.0 / 60.0;
            for frame in 0..24 {
                let t = frame as f32 * dt;
                let pose = Motion::Run.pose(&person.anatomy, t);
                let mats = person.bone_matrices(&pose).expect("bone matrices");
                let skin = person.skin(&mats);
                let out = modal.step(&mats, &skin, &JiggleDrive::default(), dt);
                assert_eq!(out.len(), skin.len());
                for v in out {
                    assert!(v[0].is_finite() && v[1].is_finite() && v[2].is_finite());
                }
            }
            (freqs, chest_stiffness, modal.hang_freq_scale)
        };

        let (f_sports, k_sports, h_sports) = run_regime(SupportRegime::SportsBra);
        let (f_everyday, k_everyday, h_everyday) = run_regime(SupportRegime::EverydayBra);
        let (f_bare, k_bare, h_bare) = run_regime(SupportRegime::Bare);

        assert!(
            k_sports > k_everyday && k_everyday > k_bare,
            "expected chest stiffness ordering sports ({k_sports}) > everyday ({k_everyday}) > bare ({k_bare})"
        );
        for chest_mode in [6usize, 7usize] {
            assert!(
                f_sports[chest_mode] > f_everyday[chest_mode]
                    && f_everyday[chest_mode] > f_bare[chest_mode],
                "chest mode {chest_mode} Hz must order sports ({}) > everyday ({}) > bare ({})",
                f_sports[chest_mode],
                f_everyday[chest_mode],
                f_bare[chest_mode]
            );
        }
        for side in 0..2 {
            assert!(
                h_sports[side] > h_everyday[side] && h_everyday[side] > h_bare[side],
                "hang freq scale side {side} must order sports > everyday > bare"
            );
        }
        for leg_mode in 20..=23 {
            assert!(
                (f_sports[leg_mode] - f_bare[leg_mode]).abs() < 1e-6,
                "non-chest leg mode {leg_mode} drifted: {} vs {}",
                f_sports[leg_mode],
                f_bare[leg_mode]
            );
        }
    }

    #[test]
    fn strap_solver_1000_steps_budget() {
        use std::hint::black_box;
        use std::time::Instant;

        let params = StrapTissueParams::new(400.0, SupportRegime::EverydayBra, TissueSide::Left);
        let mut solver = SoftTissueStrapSolver::new(black_box(params)).expect("valid");
        let dt = 1.0 / 120.0;

        let start = Instant::now();
        let mut last = StrapTissueSample::default();
        for i in 0..1000u32 {
            let phase = 2.0 * PI * 2.9 * (i as f32 * dt);
            let drive = black_box(ThoraxDrive {
                specific_force: Vec3::new(
                    0.4 * phase.cos(),
                    -GRAVITY - 1.2 * GRAVITY * phase.sin(),
                    0.3 * phase.sin(),
                ),
                omega: Vec3::new(0.0, 1.5 * phase.cos(), 0.0),
                alpha: Vec3::new(0.0, -4.0 * phase.sin(), 0.0),
                arm_swing: 0.6 * phase.sin(),
            });
            last = black_box(solver.step(black_box(dt), drive));
        }
        let elapsed = start.elapsed();
        let us_per_step = elapsed.as_secs_f64() * 1_000_000.0 / 1000.0;
        println!("STRAP_BENCH_US_PER_STEP={us_per_step:.4}");

        assert!(last.tip_offset_m.is_finite());
        assert!(last.mean_offset_m.is_finite());
        assert!(last.max_strap_tension.is_finite());
        assert!(last.speed_mps.is_finite());
        assert!(
            last.tip_offset_m.length() < 0.25,
            "steady-state tip offset out of range: {:?}",
            last.tip_offset_m
        );
    }
}
