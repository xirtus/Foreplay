//! UE5-Grade Motion Warping, Analytic 2-Bone Foot-IK, Pelvis Foot-Lock, and
//! Critically Damped Spring Banking & Hit-Stop (`foreplay-core::motion_warping`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Provides:
//! - [`WarpTarget`] & [`MotionWarpingController`]: C2 quintic smoothstep root-motion
//!   translation and yaw warping so dynamic vaults, mantles, ledges, and melee finishers
//!   land exact millimeter-perfect without foot-sliding.
//! - [`TwoBoneIkSolution`] & [`solve_two_bone_leg_ik`]: Exact analytic law-of-cosines
//!   2-bone IK solver with zero iterative drift and NaN-free handling of full extension
//!   and near-zero reach.
//! - [`PelvisFootLockSolver`]: Stair/slope pelvis drop, dual-leg analytic IK, and
//!   surface-normal ankle alignment quaternions.
//! - [`SpringLeanAndHitStop`]: Unconditionally stable analytical critically damped
//!   springs for turn banking/lean and directional impact flinch, plus deterministic
//!   frame-counted hit-stop freeze frames.

use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_4, PI, TAU};

/// Evaluates the C2-continuous quintic smoothstep polynomial
/// `6u^5 - 15u^4 + 10u^3` on `u` clamped to `[0.0, 1.0]`.
///
/// Satisfies `f(0) = 0`, `f(1) = 1`, `f'(0) = f'(1) = 0`, and `f''(0) = f''(1) = 0`.
#[inline]
pub fn quintic_smoothstep(u: f32) -> f32 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Wraps an angle in radians to `[-PI, PI]`.
#[inline]
pub fn wrap_angle_rad(angle: f32) -> f32 {
    let mut wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if wrapped <= -PI {
        wrapped += TAU;
    }
    wrapped
}

/// Computes the signed shortest angular difference `to - from` in `[-PI, PI]`.
#[inline]
pub fn shortest_angle_diff_rad(from: f32, to: f32) -> f32 {
    wrap_angle_rad(to - from)
}

/// Named dynamic root-motion warp target over a clip time window `[start_time, end_time]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpTarget {
    pub name: String,
    pub target_position: Vec3,
    pub target_yaw_rad: f32,
    pub start_time: f32,
    pub end_time: f32,
}

impl WarpTarget {
    /// Creates a new [`WarpTarget`] over `[start_time, end_time]`.
    pub fn new(
        name: impl Into<String>,
        target_position: Vec3,
        target_yaw_rad: f32,
        start_time: f32,
        end_time: f32,
    ) -> Self {
        Self {
            name: name.into(),
            target_position,
            target_yaw_rad,
            start_time,
            end_time,
        }
    }
}

/// UE5-style root-motion warping controller.
///
/// Smoothly warps an authored root-motion clip trajectory onto a dynamic [`WarpTarget`]
/// using a C2 quintic smoothstep curve so translation and yaw land exact millimeter-perfect
/// at `target.end_time` with zero velocity or acceleration discontinuities at window bounds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionWarpingController {
    /// Whether translation warping is enabled.
    pub warp_translation: bool,
    /// Whether yaw rotation warping is enabled.
    pub warp_rotation: bool,
    /// Optional cap on maximum translation offset magnitude (in meters). `None` allows exact landing at any distance.
    pub max_warp_distance: Option<f32>,
    /// Active named warp targets registered on this character.
    pub targets: Vec<WarpTarget>,
}

impl Default for MotionWarpingController {
    fn default() -> Self {
        Self {
            warp_translation: true,
            warp_rotation: true,
            max_warp_distance: None,
            targets: Vec::new(),
        }
    }
}

impl MotionWarpingController {
    /// Creates a new [`MotionWarpingController`] with translation and rotation warping enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a named [`WarpTarget`].
    pub fn set_target(&mut self, target: WarpTarget) {
        if let Some(existing) = self.targets.iter_mut().find(|t| t.name == target.name) {
            *existing = target;
        } else {
            self.targets.push(target);
        }
    }

    /// Removes a named [`WarpTarget`], returning `true` if one was removed.
    pub fn remove_target(&mut self, name: &str) -> bool {
        let prev = self.targets.len();
        self.targets.retain(|t| t.name != name);
        self.targets.len() != prev
    }

    /// Looks up a registered [`WarpTarget`] by name.
    pub fn get_target(&self, name: &str) -> Option<&WarpTarget> {
        self.targets.iter().find(|t| t.name == name)
    }

    /// Evaluates the warped root `(position, yaw_rad)` at `current_time`.
    ///
    /// - Before `target.start_time`, returns `(authored_pos, authored_yaw)` unmodified.
    /// - Inside `[target.start_time, target.end_time]`, blends the total translation delta
    ///   `target.target_position - authored_end_pos` and shortest-arc yaw delta using
    ///   [`quintic_smoothstep`].
    /// - At `current_time >= target.end_time` (when `authored_pos == authored_end_pos`),
    ///   lands exact on `(target.target_position, wrap_angle_rad(target.target_yaw_rad))`.
    pub fn evaluate_warped_root(
        &self,
        current_time: f32,
        authored_pos: Vec3,
        authored_end_pos: Vec3,
        authored_yaw: f32,
        target: &WarpTarget,
    ) -> (Vec3, f32) {
        let duration = target.end_time - target.start_time;
        let normalized_t = if duration <= 1e-6 {
            if current_time >= target.end_time {
                1.0
            } else {
                0.0
            }
        } else {
            ((current_time - target.start_time) / duration).clamp(0.0, 1.0)
        };

        let weight = quintic_smoothstep(normalized_t);

        let warped_pos = if self.warp_translation {
            let mut delta = target.target_position - authored_end_pos;
            if let Some(max_dist) = self.max_warp_distance {
                let max_d = max_dist.max(0.0);
                let len = delta.length();
                if len > max_d && len > 1e-6 {
                    delta *= max_d / len;
                }
            }
            authored_pos + delta * weight
        } else {
            authored_pos
        };

        let warped_yaw = if self.warp_rotation {
            let yaw_delta = shortest_angle_diff_rad(authored_yaw, target.target_yaw_rad);
            wrap_angle_rad(authored_yaw + yaw_delta * weight)
        } else {
            wrap_angle_rad(authored_yaw)
        };

        (warped_pos, warped_yaw)
    }
}

/// Result of an exact analytic two-bone leg IK solve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TwoBoneIkSolution {
    /// Solved world-space knee joint position.
    pub knee_pos: Vec3,
    /// Solved world-space foot/ankle joint position.
    pub foot_pos: Vec3,
    /// Angle (radians) between the hip-to-target axis and the upper leg bone.
    pub upper_angle_rad: f32,
    /// Knee bend angle in radians (`0.0` = fully straight leg, `PI` = fully folded).
    pub knee_bend_rad: f32,
    /// `true` if `target_foot` was outside the reachable annulus `[|upper_len - lower_len|, upper_len + lower_len]`.
    pub clamped_reach: bool,
}

/// Exact analytic Law-of-Cosines two-bone leg IK solver.
///
/// Guarantees:
/// - Zero iterative drift: `|knee_pos - hip| == upper_len` and `|foot_pos - knee_pos| == lower_len`.
/// - Clean, NaN-free handling of full overextension (`dist > upper_len + lower_len`),
///   near-zero reach (`dist < |upper_len - lower_len|`), and collinear pole hints.
/// - `pole_hint` is treated as a preferred knee-bend direction vector (projected orthogonal to
///   the hip-to-target axis).
pub fn solve_two_bone_leg_ik(
    hip: Vec3,
    target_foot: Vec3,
    pole_hint: Vec3,
    upper_len: f32,
    lower_len: f32,
) -> TwoBoneIkSolution {
    let l1 = upper_len.max(1e-5);
    let l2 = lower_len.max(1e-5);

    let hip_to_target = target_foot - hip;
    let raw_dist = hip_to_target.length();

    // Direction from hip toward target; fall back cleanly to straight down if target coincides with hip.
    let dir = if raw_dist > 1e-6 {
        hip_to_target / raw_dist
    } else {
        Vec3::NEG_Y
    };

    let min_reach = (l1 - l2).abs().max(1e-5);
    let max_reach = l1 + l2;

    let clamped_reach = raw_dist < min_reach || raw_dist > max_reach;
    let d = raw_dist.clamp(min_reach, max_reach);

    // Law of cosines for angle at hip: l2^2 = l1^2 + d^2 - 2 * l1 * d * cos(alpha)
    let cos_upper = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let upper_angle_rad = cos_upper.acos();
    let sin_upper = (1.0 - cos_upper * cos_upper).max(0.0).sqrt();

    // Law of cosines for interior knee angle: d^2 = l1^2 + l2^2 - 2 * l1 * l2 * cos(interior)
    let cos_interior = ((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let knee_bend_rad = (PI - cos_interior.acos()).max(0.0);

    // Build orthonormal bend direction in the plane spanned by `dir` and `pole_hint`.
    let pole_proj = pole_hint - dir * pole_hint.dot(dir);
    let bend_dir = if pole_proj.length_squared() > 1e-8 {
        pole_proj.normalize()
    } else {
        let fallback = if dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        (fallback - dir * fallback.dot(dir)).normalize()
    };

    let knee_pos = hip + dir * (l1 * cos_upper) + bend_dir * (l1 * sin_upper);

    // Place foot along exact lower_len from knee toward clamped target.
    let clamped_target = hip + dir * d;
    let knee_to_target = clamped_target - knee_pos;
    let lower_dir = if knee_to_target.length_squared() > 1e-12 {
        knee_to_target.normalize()
    } else {
        dir
    };
    let foot_pos = knee_pos + lower_dir * l2;

    TwoBoneIkSolution {
        knee_pos,
        foot_pos,
        upper_angle_rad,
        knee_bend_rad,
        clamped_reach,
    }
}

/// Output of [`PelvisFootLockSolver::solve`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PelvisFootLockSolution {
    /// Vertical pelvis offset (`<= 0.0`) required to keep the lower-step foot grounded.
    pub pelvis_drop_y: f32,
    /// Pelvis position after applying `pelvis_drop_y`.
    pub adjusted_pelvis_pos: Vec3,
    /// Analytic 2-bone IK solution for the left leg.
    pub left_leg: TwoBoneIkSolution,
    /// Analytic 2-bone IK solution for the right leg.
    pub right_leg: TwoBoneIkSolution,
    /// Slope-alignment rotation quaternion for the left ankle (`Vec3::Y` -> clamped left normal).
    pub left_ankle_alignment: Quat,
    /// Slope-alignment rotation quaternion for the right ankle (`Vec3::Y` -> clamped right normal).
    pub right_ankle_alignment: Quat,
}

/// Pelvis height adjustment and dual-foot terrain lock solver for stairs and slopes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PelvisFootLockSolver {
    /// Upper leg (thigh) bone length in meters.
    pub upper_leg_len: f32,
    /// Lower leg (shin) bone length in meters.
    pub lower_leg_len: f32,
    /// Local offset from pelvis to the left hip joint.
    pub left_hip_offset: Vec3,
    /// Local offset from pelvis to the right hip joint.
    pub right_hip_offset: Vec3,
    /// Vertical offset from ground surface to ankle joint (sole height).
    pub ankle_height: f32,
    /// Maximum downward pelvis drop magnitude in meters (positive scalar).
    pub max_pelvis_drop: f32,
    /// Maximum ankle slope tilt angle in radians.
    pub max_ankle_tilt_rad: f32,
}

impl Default for PelvisFootLockSolver {
    fn default() -> Self {
        Self {
            upper_leg_len: 0.45,
            lower_leg_len: 0.45,
            left_hip_offset: Vec3::new(-0.10, 0.0, 0.0),
            right_hip_offset: Vec3::new(0.10, 0.0, 0.0),
            ankle_height: 0.08,
            max_pelvis_drop: 0.45,
            max_ankle_tilt_rad: FRAC_PI_4,
        }
    }
}

impl PelvisFootLockSolver {
    /// Computes an ankle alignment quaternion rotating `Vec3::Y` onto `surface_normal`,
    /// clamped to `max_tilt_rad` so steep walls never invert the ankle.
    pub fn ankle_alignment_from_normal(surface_normal: Vec3, max_tilt_rad: f32) -> Quat {
        let normal = if surface_normal.length_squared() > 1e-8 {
            surface_normal.normalize()
        } else {
            return Quat::IDENTITY;
        };

        let cos_angle = Vec3::Y.dot(normal).clamp(-1.0, 1.0);
        let angle = cos_angle.acos();
        if angle <= 1e-5 {
            return Quat::IDENTITY;
        }

        let axis = Vec3::Y.cross(normal);
        if axis.length_squared() <= 1e-8 {
            return Quat::IDENTITY;
        }

        let clamped_angle = angle.min(max_tilt_rad.max(0.0));
        Quat::from_axis_angle(axis.normalize(), clamped_angle)
    }

    /// Solves pelvis drop, dual-leg analytic IK, and ankle slope alignment for a character
    /// standing on stairs or sloped terrain.
    ///
    /// - `pelvis_pos`: Nominal (unadjusted) world-space pelvis position.
    /// - `base_ground_y`: Nominal root ground height (e.g. capsule bottom Y).
    /// - `left_foot_xz`, `left_ground_y`, `left_normal`: Left foot ground sample.
    /// - `right_foot_xz`, `right_ground_y`, `right_normal`: Right foot ground sample.
    /// - `knee_pole_hint`: Preferred forward knee-bend direction (e.g. character forward).
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &self,
        pelvis_pos: Vec3,
        base_ground_y: f32,
        left_foot_xz: [f32; 2],
        left_ground_y: f32,
        left_normal: Vec3,
        right_foot_xz: [f32; 2],
        right_ground_y: f32,
        right_normal: Vec3,
        knee_pole_hint: Vec3,
    ) -> PelvisFootLockSolution {
        let min_ground_y = left_ground_y.min(right_ground_y);
        let raw_drop = (min_ground_y - base_ground_y).min(0.0);
        let max_drop = self.max_pelvis_drop.max(0.0);
        let pelvis_drop_y = raw_drop.clamp(-max_drop, 0.0);

        let adjusted_pelvis_pos = pelvis_pos + Vec3::Y * pelvis_drop_y;

        let left_hip = adjusted_pelvis_pos + self.left_hip_offset;
        let right_hip = adjusted_pelvis_pos + self.right_hip_offset;

        let left_target = Vec3::new(
            left_foot_xz[0],
            left_ground_y + self.ankle_height,
            left_foot_xz[1],
        );
        let right_target = Vec3::new(
            right_foot_xz[0],
            right_ground_y + self.ankle_height,
            right_foot_xz[1],
        );

        let left_leg = solve_two_bone_leg_ik(
            left_hip,
            left_target,
            knee_pole_hint,
            self.upper_leg_len,
            self.lower_leg_len,
        );
        let right_leg = solve_two_bone_leg_ik(
            right_hip,
            right_target,
            knee_pole_hint,
            self.upper_leg_len,
            self.lower_leg_len,
        );

        let left_ankle_alignment =
            Self::ankle_alignment_from_normal(left_normal, self.max_ankle_tilt_rad);
        let right_ankle_alignment =
            Self::ankle_alignment_from_normal(right_normal, self.max_ankle_tilt_rad);

        PelvisFootLockSolution {
            pelvis_drop_y,
            adjusted_pelvis_pos,
            left_leg,
            right_leg,
            left_ankle_alignment,
            right_ankle_alignment,
        }
    }
}

/// Analytical critically damped scalar spring step (`zeta = 1.0`).
///
/// Unconditionally stable for any `dt >= 0.0` with zero overshoot.
#[inline]
fn step_critically_damped_scalar(
    value: f32,
    velocity: f32,
    target: f32,
    omega: f32,
    dt: f32,
) -> (f32, f32) {
    if dt <= 0.0 || omega <= 0.0 {
        return (value, velocity);
    }
    let offset = value - target;
    let exp_term = (-omega * dt).exp();
    let coeff = velocity + omega * offset;
    let new_value = target + (offset + coeff * dt) * exp_term;
    let new_velocity = (velocity - omega * coeff * dt) * exp_term;
    (new_value, new_velocity)
}

/// Analytical critically damped 3D vector spring step (`zeta = 1.0`).
#[inline]
fn step_critically_damped_vec3(
    value: Vec3,
    velocity: Vec3,
    target: Vec3,
    omega: f32,
    dt: f32,
) -> (Vec3, Vec3) {
    if dt <= 0.0 || omega <= 0.0 {
        return (value, velocity);
    }
    let offset = value - target;
    let exp_term = (-omega * dt).exp();
    let coeff = velocity + offset * omega;
    let new_value = target + (offset + coeff * dt) * exp_term;
    let new_velocity = (velocity - coeff * (omega * dt)) * exp_term;
    (new_value, new_velocity)
}

/// Per-frame output from [`SpringLeanAndHitStop::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringStepResult {
    /// `true` if this frame was frozen by an active hit-stop countdown.
    pub frozen: bool,
    /// Current banking/lean angle in radians.
    pub lean_angle_rad: f32,
    /// Current directional impact flinch displacement vector.
    pub flinch_offset: Vec3,
    /// Remaining hit-stop freeze frames after this tick.
    pub hitstop_frames_remaining: u8,
}

/// Character banking/lean spring, directional impact flinch spring, and deterministic hit-stop controller.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringLeanAndHitStop {
    /// Current banking/lean roll angle in radians.
    pub lean_angle_rad: f32,
    /// Current banking/lean angular velocity in rad/s.
    pub lean_velocity: f32,
    /// Natural angular frequency `omega` (rad/s) for the critically damped lean spring.
    pub lean_omega: f32,
    /// Maximum allowed banking/lean angle magnitude in radians.
    pub max_lean_rad: f32,
    /// Current directional impact flinch offset (e.g. upper-body additive displacement).
    pub flinch_offset: Vec3,
    /// Current directional impact flinch velocity.
    pub flinch_velocity: Vec3,
    /// Natural angular frequency `omega` (rad/s) for the critically damped flinch recovery spring.
    pub flinch_omega: f32,
    /// Remaining deterministic hit-stop freeze frames.
    pub hitstop_frames_remaining: u8,
}

impl Default for SpringLeanAndHitStop {
    fn default() -> Self {
        Self {
            lean_angle_rad: 0.0,
            lean_velocity: 0.0,
            lean_omega: 12.0,
            max_lean_rad: 0.45,
            flinch_offset: Vec3::ZERO,
            flinch_velocity: Vec3::ZERO,
            flinch_omega: 18.0,
            hitstop_frames_remaining: 0,
        }
    }
}

impl SpringLeanAndHitStop {
    /// Creates a new [`SpringLeanAndHitStop`] with studio-tuned defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes a target banking angle in radians from turn yaw rate and forward speed.
    pub fn target_lean_from_turn(&self, yaw_rate_rad_s: f32, forward_speed: f32, gain: f32) -> f32 {
        (yaw_rate_rad_s * forward_speed * gain).clamp(-self.max_lean_rad, self.max_lean_rad)
    }

    /// Triggers deterministic hit-stop freeze for `frames` simulation ticks.
    ///
    /// Preserves the longer freeze if a stronger hit-stop is already active.
    pub fn trigger_hitstop(&mut self, frames: u8) {
        self.hitstop_frames_remaining = self.hitstop_frames_remaining.max(frames);
    }

    /// Returns `true` while hit-stop freeze frames remain.
    pub fn is_hitstop_active(&self) -> bool {
        self.hitstop_frames_remaining > 0
    }

    /// Applies a directional impact impulse to the critically damped flinch spring.
    pub fn apply_impact_flinch(&mut self, impulse_dir: Vec3, strength: f32) {
        if impulse_dir.length_squared() > 1e-8 && strength.is_finite() {
            self.flinch_velocity += impulse_dir.normalize() * strength;
        }
    }

    /// Advances the spring simulation by one deterministic tick of duration `dt`.
    ///
    /// While `hitstop_frames_remaining > 0`, decrements the frame counter by 1 and
    /// freezes both the lean and flinch springs completely (`frozen: true`).
    pub fn step(&mut self, dt: f32, target_lean_rad: f32) -> SpringStepResult {
        if self.hitstop_frames_remaining > 0 {
            self.hitstop_frames_remaining -= 1;
            return SpringStepResult {
                frozen: true,
                lean_angle_rad: self.lean_angle_rad,
                flinch_offset: self.flinch_offset,
                hitstop_frames_remaining: self.hitstop_frames_remaining,
            };
        }

        let clamped_target_lean = target_lean_rad.clamp(-self.max_lean_rad, self.max_lean_rad);
        let (next_lean, next_lean_vel) = step_critically_damped_scalar(
            self.lean_angle_rad,
            self.lean_velocity,
            clamped_target_lean,
            self.lean_omega,
            dt,
        );
        self.lean_angle_rad = next_lean;
        self.lean_velocity = next_lean_vel;

        let (next_flinch, next_flinch_vel) = step_critically_damped_vec3(
            self.flinch_offset,
            self.flinch_velocity,
            Vec3::ZERO,
            self.flinch_omega,
            dt,
        );
        self.flinch_offset = next_flinch;
        self.flinch_velocity = next_flinch_vel;

        SpringStepResult {
            frozen: false,
            lean_angle_rad: self.lean_angle_rad,
            flinch_offset: self.flinch_offset,
            hitstop_frames_remaining: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_warping_lands_exact_on_dynamic_vault_target_with_smooth_curve() {
        let controller = MotionWarpingController::new();

        // Authored vault clip moves linearly from (0, 0, 0) to (0, 1.0, 2.0) over t in [0.0, 0.5]
        let authored_start = Vec3::new(0.0, 0.0, 0.0);
        let authored_end = Vec3::new(0.0, 1.0, 2.0);
        let authored_yaw = 0.0_f32;

        // Dynamic vault ledge is higher, further, and shifted laterally with a yaw turn
        let target = WarpTarget::new(
            "VaultLedge",
            Vec3::new(0.35, 1.42, 2.85),
            0.75,
            0.0,
            0.5,
        );

        // At t = 0.0 (start of warp window): exact authored start, zero warp offset
        let (pos_start, yaw_start) = controller.evaluate_warped_root(
            0.0,
            authored_start,
            authored_end,
            authored_yaw,
            &target,
        );
        assert!((pos_start - authored_start).length() < 1e-6);
        assert!((yaw_start - authored_yaw).abs() < 1e-6);

        // At t = 0.25 (midpoint): quintic smoothstep(0.5) == 0.5 exactly
        let authored_mid = authored_start.lerp(authored_end, 0.5);
        let (pos_mid, yaw_mid) = controller.evaluate_warped_root(
            0.25,
            authored_mid,
            authored_end,
            authored_yaw,
            &target,
        );
        let expected_mid = authored_mid + (target.target_position - authored_end) * 0.5;
        assert!((pos_mid - expected_mid).length() < 1e-6);
        assert!((yaw_mid - 0.375).abs() < 1e-6);

        // Verify C2 smoothstep monotonicity and zero-slope endpoints via finite differences
        let mut prev_z = pos_start.z;
        let steps = 50;
        let mut first_delta_warp = 0.0_f32;
        let mut mid_delta_warp = 0.0_f32;
        for i in 1..=steps {
            let t = 0.5 * (i as f32 / steps as f32);
            let u = t / 0.5;
            let authored = authored_start.lerp(authored_end, u);
            let (warped, _) = controller.evaluate_warped_root(
                t,
                authored,
                authored_end,
                authored_yaw,
                &target,
            );
            assert!(warped.z > prev_z, "warped trajectory must be strictly monotonic");
            let warp_offset_z = (warped - authored).z;
            if i == 1 {
                first_delta_warp = warp_offset_z;
            }
            if i == steps / 2 {
                let prev_u = (i - 1) as f32 / steps as f32;
                let prev_authored = authored_start.lerp(authored_end, prev_u);
                let (prev_warped, _) = controller.evaluate_warped_root(
                    0.5 * prev_u,
                    prev_authored,
                    authored_end,
                    authored_yaw,
                    &target,
                );
                mid_delta_warp = warp_offset_z - (prev_warped - prev_authored).z;
            }
            prev_z = warped.z;
        }
        assert!(
            first_delta_warp < mid_delta_warp * 0.05,
            "C2 quintic smoothstep must ramp smoothly from zero derivative at t=start"
        );

        // At t = 0.5 (end of warp window): lands exact millimeter-perfect (< 1e-5 m) on target
        let (pos_end, yaw_end) = controller.evaluate_warped_root(
            0.5,
            authored_end,
            authored_end,
            authored_yaw,
            &target,
        );
        assert!(
            (pos_end - target.target_position).length() < 1e-5,
            "expected exact landing {:?}, got {:?}",
            target.target_position,
            pos_end
        );
        assert!(
            (yaw_end - target.target_yaw_rad).abs() < 1e-5,
            "expected exact yaw {}, got {}",
            target.target_yaw_rad,
            yaw_end
        );
    }

    #[test]
    fn two_bone_leg_ik_preserves_exact_bone_lengths_and_handles_overextension_without_nan() {
        let hip = Vec3::new(0.0, 1.0, 0.0);
        let pole_hint = Vec3::Z;
        let upper_len = 0.48;
        let lower_len = 0.44;

        // 1. Reachable bent-leg target
        let reachable_target = Vec3::new(0.05, 0.28, 0.12);
        let sol = solve_two_bone_leg_ik(hip, reachable_target, pole_hint, upper_len, lower_len);
        assert!(!sol.clamped_reach);
        assert!((sol.knee_pos.distance(hip) - upper_len).abs() < 1e-5);
        assert!((sol.foot_pos.distance(sol.knee_pos) - lower_len).abs() < 1e-5);
        assert!((sol.foot_pos - reachable_target).length() < 1e-5);
        assert!(sol.knee_pos.z > hip.z, "knee must bend toward +Z pole hint");
        assert!(sol.knee_bend_rad > 0.0 && sol.knee_bend_rad < PI);

        // 2. Overextended target beyond upper_len + lower_len
        let far_target = Vec3::new(0.0, -2.5, 0.3);
        let over = solve_two_bone_leg_ik(hip, far_target, pole_hint, upper_len, lower_len);
        assert!(over.clamped_reach);
        assert!(over.knee_pos.is_finite() && over.foot_pos.is_finite());
        assert!(over.upper_angle_rad.is_finite() && over.knee_bend_rad.is_finite());
        assert!((over.knee_pos.distance(hip) - upper_len).abs() < 1e-5);
        assert!((over.foot_pos.distance(over.knee_pos) - lower_len).abs() < 1e-5);
        assert!((over.foot_pos.distance(hip) - (upper_len + lower_len)).abs() < 1e-4);
        assert!(over.knee_bend_rad < 1e-3);

        // 3. Zero-distance degenerate target coinciding with hip
        let zero = solve_two_bone_leg_ik(hip, hip, pole_hint, upper_len, lower_len);
        assert!(zero.clamped_reach);
        assert!(zero.knee_pos.is_finite() && zero.foot_pos.is_finite());
        assert!(zero.upper_angle_rad.is_finite() && zero.knee_bend_rad.is_finite());
        assert!((zero.knee_pos.distance(hip) - upper_len).abs() < 1e-5);
        assert!((zero.foot_pos.distance(zero.knee_pos) - lower_len).abs() < 1e-5);
    }

    #[test]
    fn pelvis_foot_lock_drops_pelvis_for_stair_step_and_hitstop_freezes_deterministically() {
        let solver = PelvisFootLockSolver::default();
        let pelvis_pos = Vec3::new(0.0, 0.94, 0.0);
        let base_ground_y = 0.0;

        // Left foot on nominal step (y=0.0, flat), right foot on lower stair step (y=-0.22, sloped)
        let sloped_normal = Vec3::new(0.0, 0.866_025_4, 0.5).normalize();
        let lock = solver.solve(
            pelvis_pos,
            base_ground_y,
            [-0.10, 0.0],
            0.0,
            Vec3::Y,
            [0.10, 0.15],
            -0.22,
            sloped_normal,
            Vec3::Z,
        );

        // Pelvis must drop by exact -0.22 m so the lower stair foot reaches without overextending
        assert!((lock.pelvis_drop_y - (-0.22)).abs() < 1e-5);
        assert!((lock.adjusted_pelvis_pos.y - (pelvis_pos.y - 0.22)).abs() < 1e-5);
        assert!(!lock.left_leg.clamped_reach);
        assert!(!lock.right_leg.clamped_reach);
        assert!(
            lock.left_leg.knee_bend_rad > lock.right_leg.knee_bend_rad,
            "higher-step left leg must bend more than lower-step right leg"
        );
        // Flat left ankle is identity; sloped right ankle aligns Vec3::Y with sloped_normal
        assert!(lock.left_ankle_alignment.angle_between(Quat::IDENTITY) < 1e-5);
        let aligned_up = lock.right_ankle_alignment * Vec3::Y;
        assert!((aligned_up - sloped_normal).length() < 1e-4);

        // Spring lean + directional impact flinch + deterministic hit-stop freeze frames
        let mut spring = SpringLeanAndHitStop::new();
        let dt = 1.0 / 60.0;
        let target_lean = 0.30_f32;

        // Advance a couple frames so lean & flinch are actively moving
        spring.apply_impact_flinch(Vec3::NEG_Z, 4.0);
        let pre_step = spring.step(dt, target_lean);
        assert!(!pre_step.frozen);
        assert!(pre_step.lean_angle_rad > 0.0);
        assert!(pre_step.flinch_offset.z < 0.0);

        let frozen_lean = spring.lean_angle_rad;
        let frozen_flinch = spring.flinch_offset;

        // Trigger 4-frame deterministic hit-stop
        spring.trigger_hitstop(4);
        assert!(spring.is_hitstop_active());

        for expected_rem in (0..4_u8).rev() {
            let res = spring.step(dt, target_lean);
            assert!(res.frozen);
            assert_eq!(res.hitstop_frames_remaining, expected_rem);
            assert_eq!(res.lean_angle_rad, frozen_lean);
            assert_eq!(res.flinch_offset, frozen_flinch);
        }

        assert!(!spring.is_hitstop_active());

        // Next frame resumes smoothly and converges without overshoot
        let resumed = spring.step(dt, target_lean);
        assert!(!resumed.frozen);
        assert!(resumed.lean_angle_rad > frozen_lean);

        for _ in 0..180 {
            let s = spring.step(dt, target_lean);
            assert!(
                s.lean_angle_rad <= target_lean + 1e-4,
                "critically damped spring must not overshoot target lean"
            );
        }
        assert!((spring.lean_angle_rad - target_lean).abs() < 1e-3);
        assert!(spring.flinch_offset.length() < 1e-3);
    }
}
