// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Closed-loop COM/ZMP Capture-Point active balance reflex.
//!
//! Models a standing biped with the Linear Inverted Pendulum Model (LIPM) and
//! Instantaneous Capture Point feedback (`xi = x_com + v_com / omega0`),
//! coupling ankle/COP stabilization, hip/CMP braking capped by the Coulomb
//! friction cone (`mu * g`), protective recovery stepping with parabolic swing
//! clearance, compensating trunk lean, and counter-rotating arm windmill cues.
//!
//! Units: metres, seconds, Y up, character faces +Z, +X left.

#![forbid(unsafe_code)]

use bevy_math::{Vec2, Vec3};

/// Standard gravitational acceleration (m/s^2).
const GRAVITY: f32 = 9.81;
/// Maximum integration substep duration (s).
const MAX_SUBSTEP_S: f32 = 1.0 / 120.0;
/// Maximum clamped frame delta-time accepted per call (s).
const MAX_FRAME_DT_S: f32 = 0.25;

/// Default half-length of each stance foot along Z (m).
const DEFAULT_FOOT_HALF_LENGTH_M: f32 = 0.13;
/// Default half-width of each stance foot along X (m).
const DEFAULT_FOOT_HALF_WIDTH_M: f32 = 0.055;
/// Default lateral half-spacing between stance feet (m).
const DEFAULT_STANCE_HALF_WIDTH_M: f32 = 0.12;
/// Minimum horizontal spacing enforced between stance and landing feet (m).
const MIN_FOOT_SEPARATION_M: f32 = 0.14;

/// Capture-point feedback gain for COP placement (`xi + k * (xi - center)`).
const CP_GAIN_BRACE: f32 = 1.6;
const CP_GAIN_RECOVER: f32 = 1.8;

/// Hip/CMP strategy damping and restoring caps (m/s^2).
const HIP_BRACE_VEL_GAIN: f32 = 2.2;
const HIP_BRACE_POS_GAIN: f32 = 1.2;
const HIP_BRACE_ACCEL_MAX: f32 = 2.2;
const HIP_RECOVER_VEL_GAIN: f32 = 1.8;
const HIP_RECOVER_POS_GAIN: f32 = 3.2;
const HIP_RECOVER_ACCEL_MAX: f32 = 2.6;
const SWING_LIPM_SCALE: f32 = 0.40;
const SWING_BRAKE_VEL_GAIN: f32 = 1.6;
const SWING_BRAKE_FRICTION_FRAC: f32 = 0.35;

/// Step target overshoot damping on dry ground and extra margin for low friction (m).
const STEP_OVERSHOOT_BASE_M: f32 = 0.05;
const STEP_OVERSHOOT_VEL_GAIN_S: f32 = 0.08;
const STEP_OVERSHOOT_FRICTION_REF: f32 = 0.85;
const STEP_OVERSHOOT_SLIP_GAIN_M: f32 = 0.14;
const STEP_CLEARANCE_MIN_M: f32 = 0.06;
const STEP_CLEARANCE_MAX_M: f32 = 0.16;

/// State transition thresholds.
const SETTLE_SPEED_MPS: f32 = 0.08;
const BRACE_SPEED_MPS: f32 = 0.15;
const FALL_SPEED_MPS: f32 = 4.6;
const FALL_TILT_RAD: f32 = 0.95;
const FALL_CAPTURE_DIST_M: f32 = 1.65;
const RECOVER_TILT_SETTLE_RAD: f32 = 0.08;
const RECOVER_ANG_VEL_SETTLE_RAD: f32 = 0.25;

/// Whole-body angular momentum spring-damper and output clamps.
const ANGULAR_STIFFNESS: f32 = 18.0;
const ANGULAR_DAMPING: f32 = 6.5;
const MAX_INTERNAL_TILT_RAD: f32 = 1.6;
const MAX_TRUNK_LEAN_RAD: f32 = 0.52;
const MAX_ARM_WINDMILL_RAD: f32 = 1.35;

/// Vertical COM spring-damper parameters.
const VERTICAL_STIFFNESS: f32 = 64.0;
const VERTICAL_DAMPING: f32 = 16.0;
const FALLEN_COM_HEIGHT_M: f32 = 0.18;

/// Parameter sanitization bounds.
const MIN_COM_HEIGHT_M: f32 = 0.25;
const MAX_COM_HEIGHT_M: f32 = 4.0;
const MIN_BODY_MASS_KG: f32 = 1.0;
const MAX_BODY_MASS_KG: f32 = 1000.0;
const MIN_STEP_REACH_M: f32 = 0.15;
const MAX_STEP_REACH_M: f32 = 2.0;
const MAX_BRACE_MARGIN_M: f32 = 0.5;
const MIN_STEP_DURATION_S: f32 = 0.10;
const MAX_STEP_DURATION_S: f32 = 2.0;
const MIN_FRICTION_MU: f32 = 0.02;
const MAX_FRICTION_MU: f32 = 2.5;

/// Physical configuration for [`CaptureBalanceController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceConfig {
    /// Standing center-of-mass height above the ground plane (m).
    pub com_height_m: f32,
    /// Total body mass (kg).
    pub body_mass_kg: f32,
    /// Maximum horizontal reach of a protective recovery step (m).
    pub max_step_reach_m: f32,
    /// Margin inside/outside the support boundary used for bracing hysteresis (m).
    pub brace_margin_m: f32,
    /// Duration of a protective recovery step swing (s).
    pub step_duration_s: f32,
    /// Coulomb ground friction coefficient (`mu >= 0`).
    pub friction_mu: f32,
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self {
            com_height_m: 0.96,
            body_mass_kg: 72.0,
            max_step_reach_m: 0.72,
            brace_margin_m: 0.04,
            step_duration_s: 0.28,
            friction_mu: 0.85,
        }
    }
}

/// Convex hull support polygon on the XZ ground plane built from stance feet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportPolygon {
    vertices: [[f32; 2]; 8],
    count: usize,
    center: [f32; 2],
}

impl SupportPolygon {
    /// Builds the convex hull of two rectangular stance footprints on XZ.
    #[must_use]
    pub fn from_feet(
        left_foot: Vec3,
        right_foot: Vec3,
        foot_half_length_m: f32,
        foot_half_width_m: f32,
    ) -> Self {
        let lf = sanitize_vec3(left_foot, Vec3::new(DEFAULT_STANCE_HALF_WIDTH_M, 0.0, 0.0));
        let rf = sanitize_vec3(right_foot, Vec3::new(-DEFAULT_STANCE_HALF_WIDTH_M, 0.0, 0.0));
        let hl = sanitize_positive(foot_half_length_m, DEFAULT_FOOT_HALF_LENGTH_M).max(0.01);
        let hw = sanitize_positive(foot_half_width_m, DEFAULT_FOOT_HALF_WIDTH_M).max(0.01);

        let mut pts = [
            [lf.x - hw, lf.z - hl],
            [lf.x + hw, lf.z - hl],
            [lf.x + hw, lf.z + hl],
            [lf.x - hw, lf.z + hl],
            [rf.x - hw, rf.z - hl],
            [rf.x + hw, rf.z - hl],
            [rf.x + hw, rf.z + hl],
            [rf.x - hw, rf.z + hl],
        ];
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));

        let mut unique = [[0.0_f32; 2]; 8];
        let mut unique_len = 0usize;
        for &p in &pts {
            if unique_len == 0
                || (p[0] - unique[unique_len - 1][0]).abs() > 1e-6
                || (p[1] - unique[unique_len - 1][1]).abs() > 1e-6
            {
                unique[unique_len] = p;
                unique_len += 1;
            }
        }

        let mut lower = [[0.0_f32; 2]; 8];
        let mut lower_len = 0usize;
        for &p in &unique[..unique_len] {
            while lower_len >= 2 && cross_xz(lower[lower_len - 2], lower[lower_len - 1], p) <= 0.0 {
                lower_len -= 1;
            }
            lower[lower_len] = p;
            lower_len += 1;
        }

        let mut upper = [[0.0_f32; 2]; 8];
        let mut upper_len = 0usize;
        for &p in unique[..unique_len].iter().rev() {
            while upper_len >= 2 && cross_xz(upper[upper_len - 2], upper[upper_len - 1], p) <= 0.0 {
                upper_len -= 1;
            }
            upper[upper_len] = p;
            upper_len += 1;
        }

        let mut vertices = [[0.0_f32; 2]; 8];
        let mut count = 0usize;
        for &p in &lower[..lower_len.saturating_sub(1)] {
            if count < vertices.len() {
                vertices[count] = p;
                count += 1;
            }
        }
        for &p in &upper[..upper_len.saturating_sub(1)] {
            if count < vertices.len() {
                vertices[count] = p;
                count += 1;
            }
        }

        Self {
            vertices,
            count,
            center: [0.5 * (lf.x + rf.x), 0.5 * (lf.z + rf.z)],
        }
    }

    /// Signed Euclidean distance in metres from `point_xz` to the polygon edge.
    ///
    /// Positive values lie strictly inside the polygon, zero on the boundary,
    /// and negative values outside.
    #[must_use]
    pub fn signed_distance_xz(&self, point_xz: [f32; 2]) -> f32 {
        if self.count < 3 {
            return 0.0;
        }
        let px = sanitize_f32(point_xz[0], self.center[0]);
        let pz = sanitize_f32(point_xz[1], self.center[1]);
        let p = [px, pz];

        let mut min_signed = f32::INFINITY;
        for i in 0..self.count {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % self.count];
            let ex = b[0] - a[0];
            let ez = b[1] - a[1];
            let len = (ex * ex + ez * ez).sqrt();
            if len <= 1e-6 {
                continue;
            }
            // Inward unit normal for a CCW edge in the (x, z) plane.
            let nx = -ez / len;
            let nz = ex / len;
            let signed = (px - a[0]) * nx + (pz - a[1]) * nz;
            min_signed = min_signed.min(signed);
        }

        if !min_signed.is_finite() {
            return 0.0;
        }
        if min_signed >= 0.0 {
            return min_signed;
        }

        let mut min_dist_sq = f32::INFINITY;
        for i in 0..self.count {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % self.count];
            let closest = closest_point_on_segment_xz(p, a, b);
            min_dist_sq = min_dist_sq.min(dist_sq_xz(p, closest));
        }
        -min_dist_sq.max(0.0).sqrt()
    }

    /// Returns `point_xz` when inside the polygon, or the closest boundary point.
    #[must_use]
    pub fn nearest_point_xz(&self, point_xz: [f32; 2]) -> [f32; 2] {
        let px = sanitize_f32(point_xz[0], self.center[0]);
        let pz = sanitize_f32(point_xz[1], self.center[1]);
        let p = [px, pz];
        if self.count < 3 {
            return self.center;
        }

        let mut inside = true;
        for i in 0..self.count {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % self.count];
            let ex = b[0] - a[0];
            let ez = b[1] - a[1];
            let len = (ex * ex + ez * ez).sqrt();
            if len <= 1e-6 {
                continue;
            }
            let nx = -ez / len;
            let nz = ex / len;
            if (px - a[0]) * nx + (pz - a[1]) * nz < 0.0 {
                inside = false;
                break;
            }
        }
        if inside {
            return p;
        }

        let mut best = self.center;
        let mut best_dist_sq = f32::INFINITY;
        for i in 0..self.count {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % self.count];
            let candidate = closest_point_on_segment_xz(p, a, b);
            let d_sq = dist_sq_xz(p, candidate);
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best = candidate;
            }
        }
        best
    }

    /// Geometric midpoint between the two stance feet on XZ (m).
    #[must_use]
    pub fn center_xz(&self) -> [f32; 2] {
        self.center
    }

    /// Lateral span of the support polygon along X (m).
    #[must_use]
    pub fn width_m(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        for &v in &self.vertices[..self.count] {
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
        }
        (max_x - min_x).max(0.0)
    }
}

/// Active balance state of [`CaptureBalanceController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecoveryPhase {
    Balanced,
    Bracing,
    Stepping,
    Recovering,
    Fallen,
}

/// Active protective swing step targeting the instantaneous capture point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoveryStep {
    /// True when the left foot is swinging; false when the right foot swings.
    pub swing_left: bool,
    /// Foot takeoff world position (m).
    pub start_pos: Vec3,
    /// Foot landing world position (m).
    pub target_pos: Vec3,
    /// Peak vertical foot clearance above the interpolated ground line (m).
    pub peak_clearance_m: f32,
    /// Elapsed swing time (s).
    pub elapsed_s: f32,
    /// Total swing duration (s).
    pub duration_s: f32,
}

impl RecoveryStep {
    /// Samples the swing foot position along a smooth cubic S-curve horizontally
    /// and a parabolic clearance arc vertically.
    #[must_use]
    pub fn sample_pos(&self) -> Vec3 {
        let dur = sanitize_positive(self.duration_s, MIN_STEP_DURATION_S);
        let u = (sanitize_f32(self.elapsed_s, 0.0) / dur).clamp(0.0, 1.0);
        let s = u * u * (3.0 - 2.0 * u);
        let start = sanitize_vec3(self.start_pos, Vec3::ZERO);
        let target = sanitize_vec3(self.target_pos, start);
        let mut pos = start.lerp(target, s);
        let clearance = sanitize_f32(self.peak_clearance_m, 0.0).max(0.0);
        pos.y += 4.0 * clearance * u * (1.0 - u);
        pos
    }
}

/// Per-tick balance reflex output consumed by pose synthesis and warping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceCommand {
    /// Current balance state.
    pub phase: RecoveryPhase,
    /// Instantaneous capture point on XZ (m).
    pub capture_point_xz: [f32; 2],
    /// Signed distance from capture point to the support polygon edge (m).
    pub support_margin_m: f32,
    /// Center-of-mass offset relative to stance center at nominal standing height (m).
    pub com_offset: Vec3,
    /// Compensating trunk lean angles `(pitch, yaw, roll)` (rad).
    pub trunk_lean_rad: Vec3,
    /// Counter-rotating left and right arm windmill angles `(pitch, yaw, roll)` (rad).
    pub arm_windmill_rad: [Vec3; 2],
    /// Active protective swing step when `phase == RecoveryPhase::Stepping`.
    pub active_step: Option<RecoveryStep>,
}

/// Closed-loop LIPM capture-point balance controller with protective stepping.
#[derive(Clone, Debug)]
pub struct CaptureBalanceController {
    config: BalanceConfig,
    phase: RecoveryPhase,
    com_pos: Vec3,
    com_vel: Vec3,
    ang_pos: Vec3,
    ang_vel: Vec3,
    left_foot: Vec3,
    right_foot: Vec3,
    last_caller_left: Vec3,
    last_caller_right: Vec3,
    feet_initialized: bool,
    active_step: Option<RecoveryStep>,
    prefer_left_next: bool,
    windmill_phase: f32,
    slope_xz: [f32; 2],
    residual_policy: Option<crate::balance_policy::BalanceResidualPolicy>,
}

impl Default for CaptureBalanceController {
    fn default() -> Self {
        Self::new(BalanceConfig::default())
    }
}

impl CaptureBalanceController {
    /// Creates a new controller with sanitized physical parameters.
    #[must_use]
    pub fn new(config: BalanceConfig) -> Self {
        let cfg = sanitize_config(config);
        Self {
            config: cfg,
            phase: RecoveryPhase::Balanced,
            com_pos: Vec3::new(0.0, cfg.com_height_m, 0.0),
            com_vel: Vec3::ZERO,
            ang_pos: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            left_foot: Vec3::new(DEFAULT_STANCE_HALF_WIDTH_M, 0.0, 0.0),
            right_foot: Vec3::new(-DEFAULT_STANCE_HALF_WIDTH_M, 0.0, 0.0),
            last_caller_left: Vec3::new(DEFAULT_STANCE_HALF_WIDTH_M, 0.0, 0.0),
            last_caller_right: Vec3::new(-DEFAULT_STANCE_HALF_WIDTH_M, 0.0, 0.0),
            feet_initialized: false,
            active_step: None,
            prefer_left_next: true,
            windmill_phase: 0.0,
            slope_xz: [0.0, 0.0],
            residual_policy: None,
        }
    }

    /// Sets the local ground slope in radians `(slope_x, slope_z)` fed into the
    /// optional residual balance policy (`±0.45 rad` clamp, non-finite -> `0.0`).
    pub fn set_slope(&mut self, slope_x_rad: f32, slope_z_rad: f32) {
        self.slope_xz = [
            sanitize_f32(slope_x_rad, 0.0).clamp(-0.45, 0.45),
            sanitize_f32(slope_z_rad, 0.0).clamp(-0.45, 0.45),
        ];
    }

    /// Current local ground slope in radians `(slope_x, slope_z)`.
    #[must_use]
    pub fn slope(&self) -> [f32; 2] {
        self.slope_xz
    }

    /// Installs or clears an optional learned [`crate::balance_policy::BalanceResidualPolicy`].
    pub fn set_residual_policy(
        &mut self,
        policy: Option<crate::balance_policy::BalanceResidualPolicy>,
    ) {
        self.residual_policy = policy;
    }

    /// Returns a reference to the installed residual balance policy, if any.
    #[must_use]
    pub fn residual_policy(&self) -> Option<&crate::balance_policy::BalanceResidualPolicy> {
        self.residual_policy.as_ref()
    }

    fn eval_policy_delta(
        &self,
        com_xz: Vec2,
        vel_xz: Vec2,
        support: &SupportPolygon,
    ) -> crate::balance_policy::BalancePolicyDelta {
        let Some(policy) = &self.residual_policy else {
            return crate::balance_policy::BalancePolicyDelta::default();
        };
        let omega0 = self.omega0();
        let xi = com_xz + vel_xz / omega0;
        let center = support.center_xz();
        let margin = support.signed_distance_xz([xi.x, xi.y]);
        policy.predict(&crate::balance_policy::BalancePolicyInput {
            com_rel_x: com_xz.x - center[0],
            com_rel_z: com_xz.y - center[1],
            vel_x: vel_xz.x,
            vel_z: vel_xz.y,
            xi_rel_x: xi.x - center[0],
            xi_rel_z: xi.y - center[1],
            support_margin_m: margin,
            friction_mu: self.config.friction_mu,
            ang_pos_x: self.ang_pos.x,
            ang_pos_z: self.ang_pos.z,
            ang_vel_x: self.ang_vel.x,
            ang_vel_z: self.ang_vel.z,
            slope_x: self.slope_xz[0],
            slope_z: self.slope_xz[1],
        })
    }

    /// Returns the sanitized configuration.
    #[must_use]
    pub fn config(&self) -> &BalanceConfig {
        &self.config
    }

    /// Updates ground friction coefficient `mu`, sanitizing non-finite values.
    pub fn set_friction(&mut self, mu: f32) {
        self.config.friction_mu =
            sanitize_f32(mu, self.config.friction_mu).clamp(MIN_FRICTION_MU, MAX_FRICTION_MU);
    }

    /// Returns the current recovery phase.
    #[must_use]
    pub fn phase(&self) -> RecoveryPhase {
        self.phase
    }

    /// Resets the controller to a calm [`RecoveryPhase::Balanced`] state.
    pub fn reset(&mut self, com_world_pos: Vec3) {
        let pos = sanitize_vec3(com_world_pos, Vec3::new(0.0, self.config.com_height_m, 0.0));
        let ground_y = pos.y - self.config.com_height_m;
        self.phase = RecoveryPhase::Balanced;
        self.com_pos = pos;
        self.com_vel = Vec3::ZERO;
        self.ang_pos = Vec3::ZERO;
        self.ang_vel = Vec3::ZERO;
        self.left_foot = Vec3::new(pos.x + DEFAULT_STANCE_HALF_WIDTH_M, ground_y, pos.z);
        self.right_foot = Vec3::new(pos.x - DEFAULT_STANCE_HALF_WIDTH_M, ground_y, pos.z);
        self.last_caller_left = self.left_foot;
        self.last_caller_right = self.right_foot;
        self.feet_initialized = false;
        self.active_step = None;
        self.prefer_left_next = true;
        self.windmill_phase = 0.0;
    }

    /// Current center-of-mass world position (m).
    #[must_use]
    pub fn com_pos(&self) -> Vec3 {
        self.com_pos
    }

    /// Current center-of-mass world velocity (m/s).
    #[must_use]
    pub fn com_vel(&self) -> Vec3 {
        self.com_vel
    }

    /// LIPM natural inverted-pendulum frequency `sqrt(g / com_height_m)` (rad/s).
    #[must_use]
    pub fn omega0(&self) -> f32 {
        (GRAVITY / self.config.com_height_m).sqrt()
    }

    /// Exact LIPM Instantaneous Capture Point `xi = x_com + v_com / omega0` on XZ.
    #[must_use]
    pub fn capture_point_xz(&self) -> [f32; 2] {
        let inv_w = 1.0 / self.omega0();
        [
            self.com_pos.x + self.com_vel.x * inv_w,
            self.com_pos.z + self.com_vel.z * inv_w,
        ]
    }

    /// Applies an external impulse (N*s) at `contact_height_m` above ground.
    ///
    /// Updates linear COM velocity by `impulse / mass` and pitch/roll angular
    /// momentum proportional to the vertical lever arm `contact_height_m - com_height_m`.
    pub fn apply_impulse(&mut self, impulse_ns: Vec3, contact_height_m: f32) {
        let imp = sanitize_vec3(impulse_ns, Vec3::ZERO);
        let h = sanitize_f32(contact_height_m, self.config.com_height_m);
        let dv = imp / self.config.body_mass_kg;
        self.com_vel = sanitize_vec3(self.com_vel + dv, self.com_vel);

        // Lever arm torque r x J with r = (0, contact_height - com_height, 0).
        let lever_y = (h - self.config.com_height_m).clamp(-1.5, 1.5);
        let inertia = (self.config.body_mass_kg * 0.18).max(0.5);
        let d_omega_x = (lever_y * imp.z) / inertia;
        let d_omega_z = (-lever_y * imp.x) / inertia;
        self.ang_vel.x = sanitize_f32(self.ang_vel.x + d_omega_x, self.ang_vel.x).clamp(-25.0, 25.0);
        self.ang_vel.z = sanitize_f32(self.ang_vel.z + d_omega_z, self.ang_vel.z).clamp(-25.0, 25.0);
    }

    /// Advances the balance controller by `dt` seconds and emits a [`BalanceCommand`].
    pub fn step(
        &mut self,
        dt: f32,
        left_foot: Vec3,
        right_foot: Vec3,
        ground_y: f32,
    ) -> BalanceCommand {
        let gy = sanitize_f32(ground_y, self.com_pos.y - self.config.com_height_m);
        let caller_l = sanitize_vec3(
            left_foot,
            Vec3::new(self.com_pos.x + DEFAULT_STANCE_HALF_WIDTH_M, gy, self.com_pos.z),
        );
        let caller_r = sanitize_vec3(
            right_foot,
            Vec3::new(self.com_pos.x - DEFAULT_STANCE_HALF_WIDTH_M, gy, self.com_pos.z),
        );

        let caller_moved = (caller_l - self.last_caller_left).length_squared() > 1e-6
            || (caller_r - self.last_caller_right).length_squared() > 1e-6;
        if !self.feet_initialized || (self.phase == RecoveryPhase::Balanced && caller_moved) {
            self.left_foot = Vec3::new(caller_l.x, gy, caller_l.z);
            self.right_foot = Vec3::new(caller_r.x, gy, caller_r.z);
            self.feet_initialized = true;
        }
        self.last_caller_left = caller_l;
        self.last_caller_right = caller_r;

        let clamped_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(MAX_FRAME_DT_S)
        } else {
            return self.build_command(gy);
        };

        let substeps = (clamped_dt / MAX_SUBSTEP_S).ceil().clamp(1.0, 32.0) as usize;
        let sub_dt = clamped_dt / substeps as f32;
        for _ in 0..substeps {
            self.substep(sub_dt, gy);
        }

        self.build_command(gy)
    }

    fn substep(&mut self, dt: f32, ground_y: f32) {
        let support = SupportPolygon::from_feet(
            self.left_foot,
            self.right_foot,
            DEFAULT_FOOT_HALF_LENGTH_M,
            DEFAULT_FOOT_HALF_WIDTH_M,
        );
        let xi = self.capture_point_xz();
        let margin = support.signed_distance_xz(xi);
        let speed_xz = Vec2::new(self.com_vel.x, self.com_vel.z).length();
        let center = support.center_xz();
        let cp_dist = Vec2::new(xi[0] - center[0], xi[1] - center[1]).length();

        // Check unrecoverable fall thresholds.
        if self.phase != RecoveryPhase::Fallen
            && (speed_xz > FALL_SPEED_MPS
                || self.ang_pos.length() > FALL_TILT_RAD
                || cp_dist > FALL_CAPTURE_DIST_M)
        {
            self.phase = RecoveryPhase::Fallen;
            self.active_step = None;
        }

        // Advance active swing step before force integration so touchdown is exact.
        if let Some(mut step) = self.active_step {
            step.elapsed_s += dt;
            if step.elapsed_s >= step.duration_s {
                let landed = Vec3::new(step.target_pos.x, ground_y, step.target_pos.z);
                if step.swing_left {
                    self.left_foot = landed;
                } else {
                    self.right_foot = landed;
                }
                self.active_step = None;

                let updated_support = SupportPolygon::from_feet(
                    self.left_foot,
                    self.right_foot,
                    DEFAULT_FOOT_HALF_LENGTH_M,
                    DEFAULT_FOOT_HALF_WIDTH_M,
                );
                let updated_margin = updated_support.signed_distance_xz(self.capture_point_xz());
                if updated_margin < -self.config.brace_margin_m {
                    self.start_recovery_step(ground_y);
                } else {
                    self.phase = RecoveryPhase::Recovering;
                }
            } else {
                self.active_step = Some(step);
                self.phase = RecoveryPhase::Stepping;
            }
        } else if self.phase != RecoveryPhase::Fallen {
            self.update_phase_transitions(margin, speed_xz, ground_y);
        }

        // Recompute support geometry after any touchdown or phase update.
        let support = SupportPolygon::from_feet(
            self.left_foot,
            self.right_foot,
            DEFAULT_FOOT_HALF_LENGTH_M,
            DEFAULT_FOOT_HALF_WIDTH_M,
        );
        let stance_anchor = match self.active_step {
            Some(step) => {
                let sf = if step.swing_left {
                    self.right_foot
                } else {
                    self.left_foot
                };
                [sf.x, sf.z]
            }
            None => support.center_xz(),
        };

        // Symplectic Velocity-Verlet integration for horizontal COM motion.
        let com_xz = Vec2::new(self.com_pos.x, self.com_pos.z);
        let vel_xz = Vec2::new(self.com_vel.x, self.com_vel.z);
        let a0 = self.horizontal_accel(com_xz, vel_xz, &support, stance_anchor);
        let com_next = com_xz + vel_xz * dt + a0 * (0.5 * dt * dt);
        let vel_half = vel_xz + a0 * (0.5 * dt);
        let a1 = self.horizontal_accel(com_next, vel_half, &support, stance_anchor);
        let vel_next = vel_half + a1 * (0.5 * dt);

        self.com_pos.x = sanitize_f32(com_next.x, self.com_pos.x);
        self.com_pos.z = sanitize_f32(com_next.y, self.com_pos.z);
        self.com_vel.x = sanitize_f32(vel_next.x, 0.0);
        self.com_vel.z = sanitize_f32(vel_next.y, 0.0);

        // Velocity-Verlet integration for vertical COM height with gentle recovery crouch.
        let crouch_dip = match self.phase {
            RecoveryPhase::Balanced => 0.0,
            RecoveryPhase::Bracing | RecoveryPhase::Recovering => (speed_xz * 0.04).min(0.05),
            RecoveryPhase::Stepping => (0.02 + speed_xz * 0.03).min(0.07),
            RecoveryPhase::Fallen => (self.config.com_height_m - FALLEN_COM_HEIGHT_M).max(0.0),
        };
        let target_y = ground_y + self.config.com_height_m - crouch_dip;
        let ay0 = VERTICAL_STIFFNESS * (target_y - self.com_pos.y) - VERTICAL_DAMPING * self.com_vel.y;
        let y_next = self.com_pos.y + self.com_vel.y * dt + 0.5 * ay0 * dt * dt;
        let vy_half = self.com_vel.y + 0.5 * ay0 * dt;
        let ay1 = VERTICAL_STIFFNESS * (target_y - y_next) - VERTICAL_DAMPING * vy_half;
        let vy_next = vy_half + 0.5 * ay1 * dt;
        self.com_pos.y = sanitize_f32(y_next, target_y).max(ground_y + 0.05);
        self.com_vel.y = sanitize_f32(vy_next, 0.0);

        // Velocity-Verlet integration for whole-body pitch/roll angular momentum.
        let ang_a0 = -self.ang_pos * ANGULAR_STIFFNESS - self.ang_vel * ANGULAR_DAMPING;
        let ang_next = self.ang_pos + self.ang_vel * dt + ang_a0 * (0.5 * dt * dt);
        let ang_v_half = self.ang_vel + ang_a0 * (0.5 * dt);
        let ang_a1 = -ang_next * ANGULAR_STIFFNESS - ang_v_half * ANGULAR_DAMPING;
        let ang_v_next = ang_v_half + ang_a1 * (0.5 * dt);
        self.ang_pos = sanitize_vec3(ang_next, Vec3::ZERO)
            .clamp(Vec3::splat(-MAX_INTERNAL_TILT_RAD), Vec3::splat(MAX_INTERNAL_TILT_RAD));
        self.ang_vel = sanitize_vec3(ang_v_next, Vec3::ZERO)
            .clamp(Vec3::splat(-25.0), Vec3::splat(25.0));

        if self.phase == RecoveryPhase::Stepping {
            self.windmill_phase = (self.windmill_phase + dt * 11.0).rem_euclid(std::f32::consts::TAU);
        } else {
            self.windmill_phase = 0.0;
        }
    }

    fn update_phase_transitions(&mut self, margin: f32, speed_xz: f32, ground_y: f32) {
        if margin < -self.config.brace_margin_m {
            self.start_recovery_step(ground_y);
            return;
        }

        match self.phase {
            RecoveryPhase::Balanced => {
                if margin < self.config.brace_margin_m || speed_xz > BRACE_SPEED_MPS {
                    self.phase = RecoveryPhase::Bracing;
                }
            }
            RecoveryPhase::Bracing => {
                if margin >= self.config.brace_margin_m && speed_xz <= SETTLE_SPEED_MPS {
                    self.phase = RecoveryPhase::Balanced;
                }
            }
            RecoveryPhase::Recovering => {
                if margin >= self.config.brace_margin_m
                    && speed_xz <= SETTLE_SPEED_MPS
                    && self.ang_pos.length() < RECOVER_TILT_SETTLE_RAD
                    && self.ang_vel.length() < RECOVER_ANG_VEL_SETTLE_RAD
                {
                    self.phase = RecoveryPhase::Balanced;
                }
            }
            RecoveryPhase::Stepping | RecoveryPhase::Fallen => {}
        }
    }

    fn start_recovery_step(&mut self, ground_y: f32) {
        let xi = self.capture_point_xz();
        let center = [
            0.5 * (self.left_foot.x + self.right_foot.x),
            0.5 * (self.left_foot.z + self.right_foot.z),
        ];
        let to_xi = Vec2::new(xi[0] - center[0], xi[1] - center[1]);
        let dist = to_xi.length();
        let dir = if dist > 1e-4 {
            to_xi / dist
        } else {
            let v = Vec2::new(self.com_vel.x, self.com_vel.z);
            let vl = v.length();
            if vl > 1e-4 { v / vl } else { Vec2::Y }
        };

        let left_xz = [self.left_foot.x, self.left_foot.z];
        let right_xz = [self.right_foot.x, self.right_foot.z];
        let lateral = dir.x.abs();
        let forward = dir.y.abs();

        let swing_left = if lateral > 0.55 * (lateral + forward) {
            // Sidestep with the fall-side foot unless it is already extended far past the
            // stance foot along the fall direction, in which case pull the trailing foot up.
            let max_lead = 0.65 * self.config.max_step_reach_m;
            if dir.x > 0.0 {
                let left_lead = self.left_foot.x - self.right_foot.x;
                left_lead <= max_lead
            } else {
                let right_lead = (-self.right_foot.x) - (-self.left_foot.x);
                right_lead > max_lead
            }
        } else {
            // Forward/backward shove: swing the trailing foot further from xi.
            let dl_sq = dist_sq_xz(left_xz, xi);
            let dr_sq = dist_sq_xz(right_xz, xi);
            if (dl_sq - dr_sq).abs() < 1e-4 {
                let pick = self.prefer_left_next;
                self.prefer_left_next = !pick;
                pick
            } else {
                dl_sq > dr_sq
            }
        };

        let (start_foot, stance_foot) = if swing_left {
            (self.left_foot, self.right_foot)
        } else {
            (self.right_foot, self.left_foot)
        };

        let slip_extra = (STEP_OVERSHOOT_FRICTION_REF - self.config.friction_mu).max(0.0)
            * STEP_OVERSHOOT_SLIP_GAIN_M;
        let vel_proj = (self.com_vel.x * dir.x + self.com_vel.z * dir.y).max(0.0);
        let overshoot = STEP_OVERSHOOT_BASE_M + vel_proj * STEP_OVERSHOOT_VEL_GAIN_S + slip_extra;
        let policy_support = SupportPolygon::from_feet(
            self.left_foot,
            self.right_foot,
            DEFAULT_FOOT_HALF_LENGTH_M,
            DEFAULT_FOOT_HALF_WIDTH_M,
        );
        let delta = self.eval_policy_delta(
            Vec2::new(self.com_pos.x, self.com_pos.z),
            Vec2::new(self.com_vel.x, self.com_vel.z),
            &policy_support,
        );
        let raw_target_xz = Vec2::new(
            xi[0] + dir.x * overshoot + delta.step_lead_dx,
            xi[1] + dir.y * overshoot + delta.step_lead_dz,
        );

        // Keep a natural lateral foot lane on mostly forward/backward steps.
        let mut desired = if lateral > 0.55 * (lateral + forward) {
            raw_target_xz
        } else {
            let side = if swing_left { 1.0 } else { -1.0 };
            Vec2::new(raw_target_xz.x + side * DEFAULT_STANCE_HALF_WIDTH_M, raw_target_xz.y)
        };

        // Prevent foot-on-foot collision near the stance foot.
        let stance_xz = Vec2::new(stance_foot.x, stance_foot.z);
        let sep = desired - stance_xz;
        if sep.length() < MIN_FOOT_SEPARATION_M {
            let side = if swing_left { 1.0 } else { -1.0 };
            let sep_dir = if sep.length_squared() > 1e-6 {
                sep.normalize()
            } else {
                Vec2::new(side, 0.0)
            };
            desired = stance_xz + sep_dir * MIN_FOOT_SEPARATION_M;
        }

        // Clamp step displacement to max_step_reach_m from the swing takeoff point.
        let start_xz = Vec2::new(start_foot.x, start_foot.z);
        let reach = (desired - start_xz).clamp_length_max(self.config.max_step_reach_m);
        let target_xz = start_xz + reach;
        let reach_len = reach.length();
        let clearance =
            (STEP_CLEARANCE_MIN_M + reach_len * 0.11).clamp(STEP_CLEARANCE_MIN_M, STEP_CLEARANCE_MAX_M);

        let step_dur = (self.config.step_duration_s * delta.step_dur_scale)
            .clamp(MIN_STEP_DURATION_S, MAX_STEP_DURATION_S);
        self.active_step = Some(RecoveryStep {
            swing_left,
            start_pos: Vec3::new(start_foot.x, ground_y, start_foot.z),
            target_pos: Vec3::new(target_xz.x, ground_y, target_xz.y),
            peak_clearance_m: clearance,
            elapsed_s: 0.0,
            duration_s: step_dur,
        });
        self.phase = RecoveryPhase::Stepping;
    }

    fn horizontal_accel(
        &self,
        com_xz: Vec2,
        vel_xz: Vec2,
        support: &SupportPolygon,
        stance_anchor: [f32; 2],
    ) -> Vec2 {
        let a_max = (self.config.friction_mu * GRAVITY).max(0.0);
        if a_max <= 1e-6 {
            return Vec2::ZERO;
        }
        let omega0 = self.omega0();
        let omega0_sq = omega0 * omega0;
        let center = Vec2::from_array(support.center_xz());
        let xi = com_xz + vel_xz / omega0;

        let raw = match self.phase {
            RecoveryPhase::Balanced => {
                let p_des = xi + (xi - center) * CP_GAIN_BRACE;
                let p_cop = Vec2::from_array(support.nearest_point_xz([p_des.x, p_des.y]));
                (com_xz - p_cop) * omega0_sq
            }
            RecoveryPhase::Bracing => {
                let p_des = xi + (xi - center) * CP_GAIN_BRACE;
                let p_cop = Vec2::from_array(support.nearest_point_xz([p_des.x, p_des.y]));
                let a_lipm = (com_xz - p_cop) * omega0_sq;
                let a_hip = (-vel_xz * HIP_BRACE_VEL_GAIN - (com_xz - center) * HIP_BRACE_POS_GAIN)
                    .clamp_length_max(HIP_BRACE_ACCEL_MAX);
                a_lipm + a_hip
            }
            RecoveryPhase::Stepping => {
                // Single-support dynamics: ankle COP is bounded inside the stance foot
                // rectangle, plus a friction-capped hip/angular-momentum braking term
                // (<= 0.35 * mu * g) so foot placement, not skyhook damping, arrests motion.
                let anchor = Vec2::from_array(stance_anchor);
                let anchor_pos = Vec3::new(anchor.x, 0.0, anchor.y);
                let stance_support = SupportPolygon::from_feet(
                    anchor_pos,
                    anchor_pos,
                    DEFAULT_FOOT_HALF_LENGTH_M,
                    DEFAULT_FOOT_HALF_WIDTH_M,
                );
                let p_des = xi + (xi - anchor) * CP_GAIN_BRACE;
                let p_cop = Vec2::from_array(stance_support.nearest_point_xz([p_des.x, p_des.y]));
                let a_lipm = (com_xz - p_cop) * (omega0_sq * SWING_LIPM_SCALE);
                let a_brake = (-vel_xz * SWING_BRAKE_VEL_GAIN)
                    .clamp_length_max(SWING_BRAKE_FRICTION_FRAC * a_max);
                a_lipm + a_brake
            }
            RecoveryPhase::Recovering => {
                let p_des = xi + (xi - center) * CP_GAIN_RECOVER;
                let p_cop = Vec2::from_array(support.nearest_point_xz([p_des.x, p_des.y]));
                let a_lipm = (com_xz - p_cop) * omega0_sq;
                let a_hip = (-vel_xz * HIP_RECOVER_VEL_GAIN - (com_xz - center) * HIP_RECOVER_POS_GAIN)
                    .clamp_length_max(HIP_RECOVER_ACCEL_MAX);
                a_lipm + a_hip
            }
            RecoveryPhase::Fallen => -vel_xz * 4.5,
        };

        let adjusted = if self.phase == RecoveryPhase::Fallen {
            raw
        } else {
            let delta = self.eval_policy_delta(com_xz, vel_xz, support);
            raw + Vec2::new(delta.hip_brake_x, delta.hip_brake_z)
        };
        adjusted.clamp_length_max(a_max)
    }

    fn build_command(&self, ground_y: f32) -> BalanceCommand {
        let support = SupportPolygon::from_feet(
            self.left_foot,
            self.right_foot,
            DEFAULT_FOOT_HALF_LENGTH_M,
            DEFAULT_FOOT_HALF_WIDTH_M,
        );
        let xi = self.capture_point_xz();
        let margin = support.signed_distance_xz(xi);
        let center = support.center_xz();
        let com_offset = self.com_pos
            - Vec3::new(center[0], ground_y + self.config.com_height_m, center[1]);

        let vel_xz = Vec2::new(self.com_vel.x, self.com_vel.z);
        let lean_gain = match self.phase {
            RecoveryPhase::Balanced => 0.0,
            RecoveryPhase::Bracing | RecoveryPhase::Recovering => 0.14,
            RecoveryPhase::Stepping => 0.22,
            RecoveryPhase::Fallen => 0.35,
        };
        let trunk_lean_rad = Vec3::new(
            (self.ang_pos.x + vel_xz.y * lean_gain).clamp(-MAX_TRUNK_LEAN_RAD, MAX_TRUNK_LEAN_RAD),
            0.0,
            (self.ang_pos.z - vel_xz.x * lean_gain).clamp(-MAX_TRUNK_LEAN_RAD, MAX_TRUNK_LEAN_RAD),
        );

        let speed_scale = (vel_xz.length() / 2.0).clamp(0.0, 1.0);
        let wave = if self.phase == RecoveryPhase::Stepping {
            self.windmill_phase.sin() * 0.28 * speed_scale
        } else {
            0.0
        };
        let left_arm = Vec3::new(
            (-0.35 * vel_xz.y - 0.12 * self.ang_vel.x - 0.45 * self.ang_pos.x + wave)
                .clamp(-MAX_ARM_WINDMILL_RAD, MAX_ARM_WINDMILL_RAD),
            0.0,
            (0.45 * vel_xz.x.max(0.0) + 0.18 * vel_xz.x.abs() + 0.10 * self.ang_vel.z)
                .clamp(-MAX_ARM_WINDMILL_RAD, MAX_ARM_WINDMILL_RAD),
        );
        let right_arm = Vec3::new(
            (-0.25 * vel_xz.y - 0.12 * self.ang_vel.x - 0.45 * self.ang_pos.x - wave)
                .clamp(-MAX_ARM_WINDMILL_RAD, MAX_ARM_WINDMILL_RAD),
            0.0,
            (-0.45 * (-vel_xz.x).max(0.0) - 0.18 * vel_xz.x.abs() + 0.10 * self.ang_vel.z)
                .clamp(-MAX_ARM_WINDMILL_RAD, MAX_ARM_WINDMILL_RAD),
        );

        BalanceCommand {
            phase: self.phase,
            capture_point_xz: [
                sanitize_f32(xi[0], center[0]),
                sanitize_f32(xi[1], center[1]),
            ],
            support_margin_m: sanitize_f32(margin, 0.0),
            com_offset: sanitize_vec3(com_offset, Vec3::ZERO),
            trunk_lean_rad: sanitize_vec3(trunk_lean_rad, Vec3::ZERO),
            arm_windmill_rad: [
                sanitize_vec3(left_arm, Vec3::ZERO),
                sanitize_vec3(right_arm, Vec3::ZERO),
            ],
            active_step: self.active_step,
        }
    }

    /// Converts an active protective [`RecoveryStep`] into a [`crate::motion_warp::WarpTarget`]
    /// so `MotionWarper` can solve swing-foot contact IK directly.
    ///
    /// Pass `t_sec = 0.0` when evaluating the returned target with
    /// `MotionWarper::apply_to_skeleton`: `world_pos` is already sampled at
    /// `step.elapsed_s`, and the window `WarpWindow::new(-1.0, 0.0, 1.0)` yields
    /// full weight (`1.0`) at `t_sec = 0.0` while tapering C2-smoothly to `0.0`
    /// at `t_sec = ±1.0`.
    #[must_use]
    pub fn to_warp_target(
        &self,
        cmd: &BalanceCommand,
    ) -> Option<crate::motion_warp::WarpTarget> {
        let step = cmd.active_step?;
        let limb = if step.swing_left {
            crate::motion_warp::WarpLimb::LeftFoot
        } else {
            crate::motion_warp::WarpLimb::RightFoot
        };
        let window = crate::motion_warp::WarpWindow::new(-1.0, 0.0, 1.0);
        Some(crate::motion_warp::WarpTarget::new(
            limb,
            step.sample_pos(),
            window,
        ))
    }
}

fn sanitize_config(cfg: BalanceConfig) -> BalanceConfig {
    let def = BalanceConfig::default();
    BalanceConfig {
        com_height_m: sanitize_positive(cfg.com_height_m, def.com_height_m)
            .clamp(MIN_COM_HEIGHT_M, MAX_COM_HEIGHT_M),
        body_mass_kg: sanitize_positive(cfg.body_mass_kg, def.body_mass_kg)
            .clamp(MIN_BODY_MASS_KG, MAX_BODY_MASS_KG),
        max_step_reach_m: sanitize_positive(cfg.max_step_reach_m, def.max_step_reach_m)
            .clamp(MIN_STEP_REACH_M, MAX_STEP_REACH_M),
        brace_margin_m: sanitize_f32(cfg.brace_margin_m, def.brace_margin_m)
            .clamp(0.0, MAX_BRACE_MARGIN_M),
        step_duration_s: sanitize_positive(cfg.step_duration_s, def.step_duration_s)
            .clamp(MIN_STEP_DURATION_S, MAX_STEP_DURATION_S),
        friction_mu: sanitize_f32(cfg.friction_mu, def.friction_mu)
            .clamp(MIN_FRICTION_MU, MAX_FRICTION_MU),
    }
}

fn sanitize_f32(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

fn sanitize_positive(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_f32(v.x, fallback.x),
        sanitize_f32(v.y, fallback.y),
        sanitize_f32(v.z, fallback.z),
    )
}

fn cross_xz(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn dist_sq_xz(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    dx * dx + dz * dz
}

fn closest_point_on_segment_xz(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let abx = b[0] - a[0];
    let abz = b[1] - a[1];
    let denom = abx * abx + abz * abz;
    if denom <= 1e-12 {
        return a;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * abz) / denom).clamp(0.0, 1.0);
    [a[0] + abx * t, a[1] + abz * t]
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 120.0;
    const LEFT: Vec3 = Vec3::new(0.12, 0.0, 0.0);
    const RIGHT: Vec3 = Vec3::new(-0.12, 0.0, 0.0);

    fn all_finite(cmd: &BalanceCommand) -> bool {
        cmd.capture_point_xz[0].is_finite()
            && cmd.capture_point_xz[1].is_finite()
            && cmd.support_margin_m.is_finite()
            && cmd.com_offset.is_finite()
            && cmd.trunk_lean_rad.is_finite()
            && cmd.arm_windmill_rad[0].is_finite()
            && cmd.arm_windmill_rad[1].is_finite()
            && cmd.active_step.is_none_or(|s| {
                s.start_pos.is_finite()
                    && s.target_pos.is_finite()
                    && s.peak_clearance_m.is_finite()
                    && s.elapsed_s.is_finite()
                    && s.duration_s.is_finite()
                    && s.sample_pos().is_finite()
            })
    }

    #[test]
    fn mild_shove_braces_without_stepping() {
        let mut ctrl = CaptureBalanceController::default();
        ctrl.apply_impulse(Vec3::new(0.0, 0.0, 25.0), 0.96);

        let mut saw_bracing = false;
        let mut last = ctrl.step(DT, LEFT, RIGHT, 0.0);
        for _ in 0..180 {
            if last.phase == RecoveryPhase::Bracing {
                saw_bracing = true;
            }
            assert_ne!(last.phase, RecoveryPhase::Stepping);
            assert_ne!(last.phase, RecoveryPhase::Fallen);
            last = ctrl.step(DT, LEFT, RIGHT, 0.0);
        }
        assert!(saw_bracing, "expected mild shove to enter Bracing");
        assert_eq!(last.phase, RecoveryPhase::Balanced);
    }

    #[test]
    fn strong_forward_shove_steps_toward_xi_and_recovers() {
        let mut ctrl = CaptureBalanceController::default();
        ctrl.apply_impulse(Vec3::new(0.0, 0.0, 150.0), 0.96);
        let initial_xi = ctrl.capture_point_xz();

        let mut first_step: Option<RecoveryStep> = None;
        let mut last = ctrl.step(DT, LEFT, RIGHT, 0.0);
        let mut recovered_at = None;
        for tick in 0..192 {
            assert!(all_finite(&last));
            assert_ne!(last.phase, RecoveryPhase::Fallen);
            if first_step.is_none()
                && let Some(step) = last.active_step
            {
                first_step = Some(step);
            }
            if tick > 10 && last.phase == RecoveryPhase::Balanced && recovered_at.is_none() {
                recovered_at = Some((tick + 1) as f32 * DT);
            }
            if tick < 191 {
                last = ctrl.step(DT, LEFT, RIGHT, 0.0);
            }
        }

        let step = first_step.expect("strong forward shove must trigger Stepping");
        assert!(step.target_pos.z > 0.3, "expected step forward toward xi, got {step:?}");
        assert!(
            (step.target_pos.z - initial_xi[1]).abs() < 0.25,
            "step target {:?} should track initial xi {:?}",
            step.target_pos,
            initial_xi
        );
        let mid = RecoveryStep {
            elapsed_s: step.duration_s * 0.5,
            ..step
        };
        assert!(mid.sample_pos().y > 0.05, "swing foot should clear the ground");
        assert!(recovered_at.is_some(), "expected recovery to Balanced within 1.6 s");
    }

    #[test]
    fn strong_lateral_shove_steps_with_matching_foot_and_recovers() {
        let mut ctrl = CaptureBalanceController::default();
        ctrl.apply_impulse(Vec3::new(150.0, 0.0, 0.0), 0.96);
        let mut first_left_step = None;
        let mut last = ctrl.step(DT, LEFT, RIGHT, 0.0);
        for _ in 0..192 {
            if first_left_step.is_none() {
                first_left_step = last.active_step;
            }
            assert_ne!(last.phase, RecoveryPhase::Fallen);
            last = ctrl.step(DT, LEFT, RIGHT, 0.0);
        }
        let left_step = first_left_step.expect("leftward shove should trigger Stepping");
        assert!(left_step.swing_left, "leftward shove (+X) should swing left foot");
        assert!(left_step.target_pos.x > 0.3);
        assert_eq!(last.phase, RecoveryPhase::Balanced);

        ctrl.reset(Vec3::new(0.0, 0.96, 0.0));
        ctrl.apply_impulse(Vec3::new(-150.0, 0.0, 0.0), 0.96);
        let mut first_right_step = None;
        let mut last_r = ctrl.step(DT, LEFT, RIGHT, 0.0);
        for _ in 0..192 {
            if first_right_step.is_none() {
                first_right_step = last_r.active_step;
            }
            assert_ne!(last_r.phase, RecoveryPhase::Fallen);
            last_r = ctrl.step(DT, LEFT, RIGHT, 0.0);
        }
        let right_step = first_right_step.expect("rightward shove should trigger Stepping");
        assert!(!right_step.swing_left, "rightward shove (-X) should swing right foot");
        assert!(right_step.target_pos.x < -0.3);
        assert_eq!(last_r.phase, RecoveryPhase::Balanced);
    }

    #[test]
    fn slick_surface_slows_braking_and_widens_step() {
        let mut dry = CaptureBalanceController::default();
        let mut slick = CaptureBalanceController::default();
        slick.set_friction(0.15);

        dry.apply_impulse(Vec3::new(0.0, 0.0, 120.0), 0.96);
        slick.apply_impulse(Vec3::new(0.0, 0.0, 120.0), 0.96);

        let dry_cmd = dry.step(DT, LEFT, RIGHT, 0.0);
        let slick_cmd = slick.step(DT, LEFT, RIGHT, 0.0);
        let dry_step = dry_cmd.active_step.expect("dry controller should step");
        let slick_step = slick_cmd.active_step.expect("slick controller should step");
        assert!(
            slick_step.target_pos.z > dry_step.target_pos.z,
            "slick step ({:.3}) should reach further than dry ({:.3})",
            slick_step.target_pos.z,
            dry_step.target_pos.z
        );

        for _ in 0..35 {
            let _ = dry.step(DT, LEFT, RIGHT, 0.0);
            let _ = slick.step(DT, LEFT, RIGHT, 0.0);
        }
        assert!(
            slick.com_vel().z > dry.com_vel().z,
            "slick velocity ({:.3}) should brake slower than dry ({:.3})",
            slick.com_vel().z,
            dry.com_vel().z
        );
    }

    #[test]
    fn extreme_impulse_transitions_to_fallen() {
        let mut ctrl = CaptureBalanceController::default();
        ctrl.apply_impulse(Vec3::new(0.0, 0.0, 500.0), 1.35);
        let cmd = ctrl.step(DT, LEFT, RIGHT, 0.0);
        assert_eq!(cmd.phase, RecoveryPhase::Fallen);
        assert_eq!(ctrl.phase(), RecoveryPhase::Fallen);

        for _ in 0..60 {
            let next = ctrl.step(DT, LEFT, RIGHT, 0.0);
            assert!(all_finite(&next));
            assert_eq!(next.phase, RecoveryPhase::Fallen);
        }
    }

    #[test]
    fn reset_restores_balanced_state() {
        let mut ctrl = CaptureBalanceController::default();
        ctrl.apply_impulse(Vec3::new(0.0, 0.0, 500.0), 1.2);
        let _ = ctrl.step(DT, LEFT, RIGHT, 0.0);
        assert_eq!(ctrl.phase(), RecoveryPhase::Fallen);

        let origin = Vec3::new(1.0, 0.96, -2.0);
        ctrl.reset(origin);
        assert_eq!(ctrl.phase(), RecoveryPhase::Balanced);
        assert_eq!(ctrl.com_pos(), origin);
        assert_eq!(ctrl.com_vel(), Vec3::ZERO);

        let cmd = ctrl.step(
            DT,
            Vec3::new(1.12, 0.0, -2.0),
            Vec3::new(0.88, 0.0, -2.0),
            0.0,
        );
        assert_eq!(cmd.phase, RecoveryPhase::Balanced);
        assert!(cmd.active_step.is_none());
        assert!(cmd.support_margin_m > ctrl.config().brace_margin_m);
    }

    #[test]
    fn long_run_10000_steps_stays_finite() {
        let mut ctrl = CaptureBalanceController::default();
        for tick in 0..10_000 {
            if tick > 0 && tick % 250 == 0 {
                let sign = if (tick / 250) % 2 == 0 { 1.0 } else { -1.0 };
                let impulse = if (tick / 250) % 3 == 0 {
                    Vec3::new(sign * 90.0, 0.0, 0.0)
                } else {
                    Vec3::new(0.0, 0.0, sign * 110.0)
                };
                ctrl.apply_impulse(impulse, 1.1);
            }
            let cmd = ctrl.step(DT, LEFT, RIGHT, 0.0);
            assert!(all_finite(&cmd), "non-finite command at tick {tick}: {cmd:?}");
            assert!(ctrl.com_pos().is_finite());
            assert!(ctrl.com_vel().is_finite());
            assert_ne!(cmd.phase, RecoveryPhase::Fallen, "unexpected fall at tick {tick}");
        }
    }

    #[test]
    fn degenerate_inputs_produce_zero_nans() {
        let mut ctrl = CaptureBalanceController::new(BalanceConfig {
            com_height_m: f32::NAN,
            body_mass_kg: -10.0,
            max_step_reach_m: 0.0,
            brace_margin_m: f32::INFINITY,
            step_duration_s: f32::NEG_INFINITY,
            friction_mu: f32::NAN,
        });
        assert!(ctrl.omega0().is_finite());
        ctrl.set_friction(f32::NAN);
        ctrl.set_friction(-5.0);
        ctrl.apply_impulse(Vec3::splat(f32::NAN), f32::INFINITY);
        ctrl.apply_impulse(Vec3::new(f32::INFINITY, f32::NEG_INFINITY, 0.0), f32::NAN);

        for dt in [0.0, -0.016, f32::NAN, f32::INFINITY] {
            let cmd = ctrl.step(dt, LEFT, RIGHT, 0.0);
            assert!(all_finite(&cmd));
        }
        let cmd = ctrl.step(
            DT,
            Vec3::splat(f32::NAN),
            Vec3::splat(f32::INFINITY),
            f32::NEG_INFINITY,
        );
        assert!(all_finite(&cmd));
        assert!(ctrl.com_pos().is_finite());
        assert!(ctrl.com_vel().is_finite());
        assert!(ctrl.capture_point_xz()[0].is_finite());
        assert!(ctrl.capture_point_xz()[1].is_finite());
    }

    #[test]
    fn support_polygon_signed_distance_and_nearest_point() {
        let poly = SupportPolygon::from_feet(LEFT, RIGHT, 0.13, 0.055);
        assert!((poly.center_xz()[0]).abs() < 1e-6);
        assert!((poly.center_xz()[1]).abs() < 1e-6);
        assert!((poly.width_m() - 0.35).abs() < 1e-5);

        let inside = poly.signed_distance_xz([0.0, 0.0]);
        assert!((inside - 0.13).abs() < 1e-5, "got {inside}");
        assert_eq!(poly.nearest_point_xz([0.0, 0.0]), [0.0, 0.0]);

        let edge = poly.signed_distance_xz([0.175, 0.0]);
        assert!(edge.abs() < 1e-5, "got {edge}");

        let outside = poly.signed_distance_xz([0.275, 0.0]);
        assert!((outside + 0.10).abs() < 1e-5, "got {outside}");
        let near_edge = poly.nearest_point_xz([0.275, 0.0]);
        assert!((near_edge[0] - 0.175).abs() < 1e-5);
        assert!(near_edge[1].abs() < 1e-5);

        let corner_dist = poly.signed_distance_xz([0.275, 0.23]);
        assert!((corner_dist + 0.02_f32.sqrt()).abs() < 1e-4, "got {corner_dist}");
        let near_corner = poly.nearest_point_xz([0.275, 0.23]);
        assert!((near_corner[0] - 0.175).abs() < 1e-5);
        assert!((near_corner[1] - 0.13).abs() < 1e-5);
    }

    #[test]
    fn lateral_overextended_fall_side_foot_pulls_trailing_foot_up() {
        let mut ctrl = CaptureBalanceController::default();
        // Falling -X with right foot already extended far out (-0.60 vs +0.12).
        ctrl.reset(Vec3::new(-0.24, 0.96, 0.0));
        ctrl.apply_impulse(Vec3::new(-150.0, 0.0, 0.0), 0.96);
        let cmd = ctrl.step(
            DT,
            Vec3::new(0.12, 0.0, 0.0),
            Vec3::new(-0.60, 0.0, 0.0),
            0.0,
        );
        let step = cmd.active_step.expect("extended -X fall should trigger Stepping");
        assert!(
            step.swing_left,
            "when falling -X with right foot overextended, trailing left foot must swing"
        );
        assert!(step.target_pos.x < step.start_pos.x);

        // Symmetric +X check: left foot extended far out (+0.60 vs -0.12) pulls right foot up.
        ctrl.reset(Vec3::new(0.24, 0.96, 0.0));
        ctrl.apply_impulse(Vec3::new(150.0, 0.0, 0.0), 0.96);
        let cmd_pos = ctrl.step(
            DT,
            Vec3::new(0.60, 0.0, 0.0),
            Vec3::new(-0.12, 0.0, 0.0),
            0.0,
        );
        let step_pos = cmd_pos
            .active_step
            .expect("extended +X fall should trigger Stepping");
        assert!(
            !step_pos.swing_left,
            "when falling +X with left foot overextended, trailing right foot must swing"
        );
        assert!(step_pos.target_pos.x > step_pos.start_pos.x);
    }

    #[test]
    fn stepping_dynamics_preserve_momentum_without_skyhook_braking() {
        let mut ctrl = CaptureBalanceController::default();
        ctrl.apply_impulse(Vec3::new(0.0, 0.0, 150.0), 0.96);
        let v0 = ctrl.com_vel().z;
        for _ in 0..20 {
            let cmd = ctrl.step(DT, LEFT, RIGHT, 0.0);
            assert_eq!(cmd.phase, RecoveryPhase::Stepping);
        }
        let v_mid = ctrl.com_vel().z;
        assert!(
            v_mid > 0.65 * v0,
            "swing phase should not skyhook-arrest velocity (v0={v0:.3}, v_mid={v_mid:.3})"
        );
    }

    #[test]
    fn to_warp_target_is_full_weight_at_t_zero() {
        let mut ctrl = CaptureBalanceController::default();
        let idle = ctrl.step(DT, LEFT, RIGHT, 0.0);
        assert!(ctrl.to_warp_target(&idle).is_none());

        ctrl.apply_impulse(Vec3::new(0.0, 0.0, 150.0), 0.96);
        let cmd = ctrl.step(DT, LEFT, RIGHT, 0.0);
        let step = cmd.active_step.expect("strong shove should trigger Stepping");
        let target = ctrl.to_warp_target(&cmd).expect("active step produces warp target");
        let expected_limb = if step.swing_left {
            crate::motion_warp::WarpLimb::LeftFoot
        } else {
            crate::motion_warp::WarpLimb::RightFoot
        };
        assert_eq!(target.limb, expected_limb);
        assert!((target.window.weight(0.0) - 1.0).abs() < 1e-6);
        assert!((target.world_pos - step.sample_pos()).length() < 1e-6);
    }
}
