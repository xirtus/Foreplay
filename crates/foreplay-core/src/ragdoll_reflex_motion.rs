// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! RAGE Euphoria + UE5.9 Motion Matching + Moonshot Rigging & Reflex Motion (`foreplay-core::ragdoll_reflex_motion`).
//!
//! Pure-Rust, allocation-free-hot-path procedural reflex and transition controllers operating
//! natively on [`PgaMotor3D`] (`R_{3,0,1}*` rigid screw motors) and `bevy_math`:
//!
//! 1. [`FullBodyPgaInertializer`]:
//!    Full-3D vector and `so(3)` left-Jacobian-compensated velocity-continuous inertialization
//!    over [`PgaMotor3D`] joint arrays with zero heap allocations in `evaluate_into`.
//! 2. [`AirborneJumpLandController`]:
//!    Phase-driven jump launch, mid-air pitch/arm-windmill balance, quadratic ground-lookahead
//!    (`time_to_impact_s`), impact-proportional knee/pelvis/spine absorption, and automatic
//!    `TuckAndRoll` transition when combined momentum exceeds foot-plant friction.
//! 3. [`VehicleImpactReflex`]:
//!    Euphoria-style vehicle collision physics with height-banded leg-sweep vs. torso-hood whip,
//!    pre-impact `anticipation_tense` stiffening, `BraceForImpact` arm shielding + chin tuck,
//!    hood-slide Coulomb friction, and `Prone`/`Supine`-aware `AdaptiveStandUp`.
//! 4. [`CombatPartialPhysicsBlender`]:
//!    Per-limb [`LimbPhysicsCompliance`] blending kinematic `PoseSearch` lower-body locomotion
//!    with directional PD/Euphoria upper-body and weapon-arm recoil.
//! 5. [`AnticipatoryZmpStepper`]:
//!    Zero-Moment-Point / Capture-Point (`x_ic = com_xz + v_xz * sqrt(h/g)`) stumble-step
//!    target prediction and muscle fatigue/adrenaline stiffness scaling.
//! 6. [`SdfAffordanceGrasper`]:
//!    Probe-free environmental SDF hand/foot affordance grasping (`p - d * n` surface projection)
//!    for wall catches, railing grabs, car-hood braces, and open-air brace fallback.

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::persona_anim_rig::{HUMANOID_RIG_BONE_COUNT, PgaMotor3D};

/// Standard gravitational acceleration (`m/s^2`).
pub const STANDARD_GRAVITY_MPS2: f32 = 9.81;

// ============================================================================
// Shared Geometry & Math Helpers (No Duplicated Logic)
// ============================================================================

#[inline]
fn sanitize_dt(dt: f32) -> f32 {
    if dt.is_finite() { dt.max(0.0) } else { 0.0 }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn sanitize_dir(v: Vec3, fallback: Vec3) -> Vec3 {
    let s = sanitize_vec3(v);
    let len2 = s.length_squared();
    if len2 > 1e-12 {
        s / len2.sqrt()
    } else {
        fallback
    }
}

#[inline]
fn smoothstep01(u: f32) -> f32 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn quintic_fade_out(u: f32) -> f32 {
    let t = u.clamp(0.0, 1.0);
    let om = 1.0 - t;
    om * om * om * (1.0 + 3.0 * t + 6.0 * t * t)
}

/// Extracts the shortest-arc `so(3)` rotation vector `r = axis * angle_rad` from `q_target` to `q_from`
/// using [`PgaMotor3D::log_bivector`] (`exp_rot(r) * q_target == q_from`).
#[inline]
fn pga_rotation_delta_vec3(q_from: Quat, q_target: Quat) -> Vec3 {
    let m_from = PgaMotor3D::from_pos_quat(Vec3::ZERO, q_from);
    let m_tgt = PgaMotor3D::from_pos_quat(Vec3::ZERO, q_target);
    let delta = m_from.compose(&m_tgt.reversed()).normalized();
    let biv = delta.log_bivector();
    Vec3::new(-2.0 * biv[0], -2.0 * biv[1], -2.0 * biv[2])
}

/// Converts an `so(3)` rotation vector `r = axis * angle_rad` into a pure rotation [`PgaMotor3D`]
/// via [`PgaMotor3D::exp_bivector`].
#[inline]
fn rot_vec3_to_pga_motor(r: Vec3) -> PgaMotor3D {
    let s = sanitize_vec3(r);
    PgaMotor3D::exp_bivector([-0.5 * s.x, -0.5 * s.y, -0.5 * s.z, 0.0, 0.0, 0.0])
}

/// Inverse left Jacobian `J_l(phi)^(-1) * omega` on `SO(3)`, ensuring exact `C1` angular velocity
/// continuity even across large multi-axis orientation jumps where `phi` and `omega` are non-collinear.
#[inline]
fn so3_left_jacobian_inv(phi: Vec3, omega: Vec3) -> Vec3 {
    let theta2 = phi.length_squared();
    let c1 = phi.cross(omega);
    let c2 = phi.cross(c1);
    let coef = if theta2 < 1e-4 {
        (1.0 / 12.0) + theta2 / 720.0
    } else {
        let theta = theta2.sqrt();
        let half = 0.5 * theta;
        let sin_h = half.sin();
        if sin_h.abs() < 1e-6 {
            1.0 / 12.0
        } else {
            let cot_h = half.cos() / sin_h;
            (1.0 / theta2) - cot_h / (2.0 * theta)
        }
    };
    omega - 0.5 * c1 + coef * c2
}

#[inline]
fn point_to_segment_distance_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let ab2 = ab.length_squared();
    if ab2 <= 1e-10 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / ab2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Canonical 16-bone humanoid skeleton indices matching [`crate::persona_anim_rig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum HumanoidBoneIdx {
    Pelvis = 0,
    Spine = 1,
    Chest = 2,
    Head = 3,
    LeftUpperArm = 4,
    LeftForearm = 5,
    RightUpperArm = 7,
    RightForearm = 8,
    LeftThigh = 10,
    LeftShin = 11,
    LeftFoot = 12,
    RightThigh = 13,
    RightShin = 14,
    RightFoot = 15,
}

/// Builds a 16-bone [`PgaMotor3D`] delta array from compact anatomical angle/offset parameters.
#[derive(Clone, Copy, Debug, Default)]
struct Humanoid16DeltaParams {
    pelvis_offset: Vec3,
    pelvis_rot: Vec3,
    spine_pitch: f32,
    chest_pitch: f32,
    head_pitch: f32,
    left_upper_arm_euler: Vec3,
    left_forearm_flex: f32,
    right_upper_arm_euler: Vec3,
    right_forearm_flex: f32,
    left_thigh_pitch: f32,
    left_knee_flex: f32,
    left_ankle_pitch: f32,
    right_thigh_pitch: f32,
    right_knee_flex: f32,
    right_ankle_pitch: f32,
}

fn build_humanoid16_motors(p: Humanoid16DeltaParams) -> [PgaMotor3D; HUMANOID_RIG_BONE_COUNT] {
    let mut out = [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT];
    out[HumanoidBoneIdx::Pelvis as usize] = PgaMotor3D::from_pos_quat(
        p.pelvis_offset,
        Quat::from_euler(
            bevy_math::EulerRot::XYZ,
            p.pelvis_rot.x,
            p.pelvis_rot.y,
            p.pelvis_rot.z,
        ),
    );
    out[HumanoidBoneIdx::Spine as usize] = PgaMotor3D::from_axis_angle(Vec3::X, p.spine_pitch);
    out[HumanoidBoneIdx::Chest as usize] = PgaMotor3D::from_axis_angle(Vec3::X, p.chest_pitch);
    out[HumanoidBoneIdx::Head as usize] = PgaMotor3D::from_axis_angle(Vec3::X, p.head_pitch);
    out[HumanoidBoneIdx::LeftUpperArm as usize] = PgaMotor3D::from_pos_quat(
        Vec3::ZERO,
        Quat::from_euler(
            bevy_math::EulerRot::XYZ,
            p.left_upper_arm_euler.x,
            p.left_upper_arm_euler.y,
            p.left_upper_arm_euler.z,
        ),
    );
    out[HumanoidBoneIdx::LeftForearm as usize] =
        PgaMotor3D::from_axis_angle(Vec3::Y, p.left_forearm_flex);
    out[HumanoidBoneIdx::RightUpperArm as usize] = PgaMotor3D::from_pos_quat(
        Vec3::ZERO,
        Quat::from_euler(
            bevy_math::EulerRot::XYZ,
            p.right_upper_arm_euler.x,
            p.right_upper_arm_euler.y,
            p.right_upper_arm_euler.z,
        ),
    );
    out[HumanoidBoneIdx::RightForearm as usize] =
        PgaMotor3D::from_axis_angle(Vec3::Y, p.right_forearm_flex);
    out[HumanoidBoneIdx::LeftThigh as usize] =
        PgaMotor3D::from_axis_angle(Vec3::X, p.left_thigh_pitch);
    out[HumanoidBoneIdx::LeftShin as usize] =
        PgaMotor3D::from_axis_angle(Vec3::X, p.left_knee_flex);
    out[HumanoidBoneIdx::LeftFoot as usize] =
        PgaMotor3D::from_axis_angle(Vec3::X, p.left_ankle_pitch);
    out[HumanoidBoneIdx::RightThigh as usize] =
        PgaMotor3D::from_axis_angle(Vec3::X, p.right_thigh_pitch);
    out[HumanoidBoneIdx::RightShin as usize] =
        PgaMotor3D::from_axis_angle(Vec3::X, p.right_knee_flex);
    out[HumanoidBoneIdx::RightFoot as usize] =
        PgaMotor3D::from_axis_angle(Vec3::X, p.right_ankle_pitch);
    out
}

// ============================================================================
// 1. FullBodyPgaInertializer — C1/C2 Velocity-Continuous PGA Inertialization
// ============================================================================

/// Decay curve formulation used by [`FullBodyPgaInertializer`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum InertialDecayCurve {
    /// Minimum-jerk `C2` quintic Hermite curve (`a(0) = 0`, `x(T) = v(T) = a(T) = 0`)
    /// preserving full 3D opening and closing velocities without clamping or frame-0 pops.
    #[default]
    QuinticHermite,
    /// Critically damped spring modulated by a `C2` quintic finite-horizon window (`omega = omega_scale / T`).
    CriticallyDampedSpringHermite { omega_scale: f32 },
}

/// Per-joint inertial offset state stored in [`FullBodyPgaInertializer`] in [`PgaMotor3D`] space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PgaJointInertialState {
    /// Initial shortest-arc rotation discrepancy magnitude in radians.
    pub angle_offset_rad: f32,
    /// Initial angular velocity projection along `rot_axis` (rad/s).
    pub ang_vel_rad_s: f32,
    /// Initial translational discrepancy (`prev_pos - target_pos`).
    pub pos_offset: Vec3,
    /// Initial translational velocity (`(prev_pos - prev_prev_pos) / dt`).
    pub vel_offset: Vec3,
    /// Normalized rotation axis corresponding to `angle_offset_rad`.
    pub rot_axis: Vec3,
    /// Full 3D rotation discrepancy vector (`rot_axis * angle_offset_rad`).
    pub rot_vec_offset: Vec3,
    /// Left-Jacobian-mapped `so(3)` velocity vector (`dr/dt(0)`).
    pub ang_vel_vec: Vec3,
    /// Transition duration in seconds.
    pub duration: f32,
    /// Elapsed time since [`FullBodyPgaInertializer::trigger_transition`] in seconds.
    pub elapsed: f32,
}

impl Default for PgaJointInertialState {
    fn default() -> Self {
        Self {
            angle_offset_rad: 0.0,
            ang_vel_rad_s: 0.0,
            pos_offset: Vec3::ZERO,
            vel_offset: Vec3::ZERO,
            rot_axis: Vec3::Y,
            rot_vec_offset: Vec3::ZERO,
            ang_vel_vec: Vec3::ZERO,
            duration: 0.0,
            elapsed: 0.0,
        }
    }
}

/// Full-body velocity-continuous inertializer operating directly on [`PgaMotor3D`] slices
/// with zero heap allocations during [`Self::evaluate_into`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FullBodyPgaInertializer {
    /// Per-joint inertial offsets across `N` joints.
    pub joints: Vec<PgaJointInertialState>,
    /// Decay polynomial / spring-Hermite formulation.
    pub curve: InertialDecayCurve,
}

impl Default for FullBodyPgaInertializer {
    fn default() -> Self {
        Self::new(HUMANOID_RIG_BONE_COUNT)
    }
}

impl FullBodyPgaInertializer {
    /// Pre-allocates a [`FullBodyPgaInertializer`] for `joint_count` joints.
    #[must_use]
    pub fn new(joint_count: usize) -> Self {
        Self {
            joints: vec![PgaJointInertialState::default(); joint_count],
            curve: InertialDecayCurve::QuinticHermite,
        }
    }

    /// Creates a [`FullBodyPgaInertializer`] using a custom [`InertialDecayCurve`].
    #[must_use]
    pub fn with_curve(joint_count: usize, curve: InertialDecayCurve) -> Self {
        Self {
            joints: vec![PgaJointInertialState::default(); joint_count],
            curve,
        }
    }

    /// Adapter for legacy single-vector [`crate::ik_motion::InertialBlendState`] callers,
    /// initializing a 1-joint [`FullBodyPgaInertializer`] with translational offset and velocity.
    #[must_use]
    pub fn from_single_vec3_offset(pos_offset: Vec3, vel_offset: Vec3, duration: f32) -> Self {
        Self {
            joints: vec![PgaJointInertialState {
                pos_offset,
                vel_offset,
                duration: duration.max(1e-3),
                ..Default::default()
            }],
            curve: InertialDecayCurve::QuinticHermite,
        }
    }

    /// Number of joint channels tracked.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    /// Returns `true` if any joint offset is still decaying.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.joints
            .iter()
            .any(|j| j.duration > 1e-6 && j.elapsed < j.duration)
    }

    /// Triggers an exact `C1` velocity-continuous transition across all joints on an abrupt pose switch.
    ///
    /// - `prev_pose`: outgoing pose at the switch instant (`t = 0`).
    /// - `prev_prev_pose`: outgoing pose one frame (`dt` seconds) earlier.
    /// - `target_pose`: new incoming pose at the switch instant.
    pub fn trigger_transition(
        &mut self,
        prev_pose: &[PgaMotor3D],
        prev_prev_pose: &[PgaMotor3D],
        target_pose: &[PgaMotor3D],
        dt: f32,
        duration: f32,
    ) {
        let n = prev_pose
            .len()
            .min(prev_prev_pose.len())
            .min(target_pose.len());
        if self.joints.len() != n {
            self.joints.resize(n, PgaJointInertialState::default());
        }

        let safe_dt = if dt.is_finite() && dt > 1e-6 {
            dt
        } else {
            1.0 / 60.0
        };
        let safe_dur = if duration.is_finite() && duration > 1e-6 {
            duration
        } else {
            0.0
        };
        let inv_dt = 1.0 / safe_dt;

        for (i, state) in self.joints.iter_mut().enumerate() {
            let (p_prev, q_prev) = prev_pose[i].normalized().to_pos_quat();
            let (p_pp, q_pp) = prev_prev_pose[i].normalized().to_pos_quat();
            let (p_tgt, q_tgt) = target_pose[i].normalized().to_pos_quat();

            let pos_offset = sanitize_vec3(p_prev - p_tgt);
            let vel_offset = sanitize_vec3((p_prev - p_pp) * inv_dt);

            let rot_vec_offset = sanitize_vec3(pga_rotation_delta_vec3(q_prev, q_tgt));
            let omega_world = sanitize_vec3(pga_rotation_delta_vec3(q_prev, q_pp) * inv_dt);
            let ang_vel_vec = sanitize_vec3(so3_left_jacobian_inv(rot_vec_offset, omega_world));

            let angle_offset_rad = rot_vec_offset.length();
            let rot_axis = if angle_offset_rad > 1e-6 {
                rot_vec_offset / angle_offset_rad
            } else {
                Vec3::Y
            };
            let ang_vel_rad_s = if angle_offset_rad > 1e-6 {
                omega_world.dot(rot_axis)
            } else {
                omega_world.length()
            };

            *state = PgaJointInertialState {
                angle_offset_rad,
                ang_vel_rad_s,
                pos_offset,
                vel_offset,
                rot_axis,
                rot_vec_offset,
                ang_vel_vec,
                duration: safe_dur,
                elapsed: 0.0,
            };
        }
    }

    /// Evaluates the inertialized pose at an explicit `time_since_switch` without mutating state
    /// and with zero heap allocations.
    pub fn evaluate_at(
        &self,
        target_pose: &[PgaMotor3D],
        time_since_switch: f32,
        out_pose: &mut [PgaMotor3D],
    ) {
        let t_query = sanitize_dt(time_since_switch);
        let n = self.joints.len().min(target_pose.len()).min(out_pose.len());
        for i in 0..n {
            out_pose[i] = eval_joint_motor(&self.joints[i], target_pose[i], t_query, self.curve);
        }
        let m = target_pose.len().min(out_pose.len());
        for i in n..m {
            out_pose[i] = target_pose[i].normalized();
        }
    }

    /// Advances inertial blend time by `dt` and writes the smoothly blended [`PgaMotor3D`] pose
    /// into `out_pose` with **zero heap allocations**.
    ///
    /// Calling with `dt = 0.0` immediately yields the exact `t = 0` outgoing pose (`prev_pose`);
    /// calling frame-by-frame with `dt > 0.0` yields `x(elapsed + dt)` so finite-difference
    /// velocity across the switch frame matches outgoing velocity continuously (`C1`).
    pub fn evaluate_into(
        &mut self,
        target_pose: &[PgaMotor3D],
        dt: f32,
        out_pose: &mut [PgaMotor3D],
    ) {
        let safe_dt = sanitize_dt(dt);
        let n = self.joints.len().min(target_pose.len()).min(out_pose.len());

        for i in 0..n {
            let state = &mut self.joints[i];
            if state.duration > 1e-6 {
                state.elapsed = (state.elapsed + safe_dt).min(state.duration);
            }
            out_pose[i] = eval_joint_motor(state, target_pose[i], state.elapsed, self.curve);
        }

        let m = target_pose.len().min(out_pose.len());
        for i in n..m {
            out_pose[i] = target_pose[i].normalized();
        }
    }
}

#[inline]
fn eval_decay_vec3(
    x0: Vec3,
    v0: Vec3,
    elapsed: f32,
    duration: f32,
    curve: InertialDecayCurve,
) -> Vec3 {
    if duration <= 1e-6 || elapsed >= duration {
        return Vec3::ZERO;
    }
    if elapsed <= 0.0 {
        return x0;
    }

    let u = (elapsed / duration).clamp(0.0, 1.0);
    let om = 1.0 - u;
    let om3 = om * om * om;

    match curve {
        InertialDecayCurve::QuinticHermite => {
            let h00 = om3 * (1.0 + 3.0 * u + 6.0 * u * u);
            let h10 = om3 * u * (1.0 + 3.0 * u);
            x0 * h00 + v0 * (duration * h10)
        }
        InertialDecayCurve::CriticallyDampedSpringHermite { omega_scale } => {
            let omega = omega_scale.clamp(0.25, 10.0) / duration;
            let spring = (-omega * elapsed).exp() * (x0 + (v0 + x0 * omega) * elapsed);
            spring * quintic_fade_out(u)
        }
    }
}

#[inline]
fn eval_joint_motor(
    state: &PgaJointInertialState,
    target_motor: PgaMotor3D,
    elapsed: f32,
    curve: InertialDecayCurve,
) -> PgaMotor3D {
    let tgt = target_motor.normalized();
    if state.duration <= 1e-6 || elapsed >= state.duration {
        return tgt;
    }

    let pos_off = eval_decay_vec3(
        state.pos_offset,
        state.vel_offset,
        elapsed,
        state.duration,
        curve,
    );
    let rot_vec = eval_decay_vec3(
        state.rot_vec_offset,
        state.ang_vel_vec,
        elapsed,
        state.duration,
        curve,
    );

    let (p_tgt, q_tgt) = tgt.to_pos_quat();
    let (_, q_off) = rot_vec3_to_pga_motor(rot_vec).to_pos_quat();
    PgaMotor3D::from_pos_quat(p_tgt + pos_off, (q_off * q_tgt).normalize())
}

// ============================================================================
// 2. AirborneJumpLandController — Jump, Mid-Air Balance & Landing Absorption
// ============================================================================

/// Kinematic/biomechanical phase tracked by [`AirborneJumpLandController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AirbornePhase {
    #[default]
    Grounded,
    LaunchCrouch,
    Ascending,
    ApexHang,
    Descending,
    LandingAbsorb,
    TuckAndRoll,
}

/// Tuning parameters for [`AirborneJumpLandController`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AirborneConfig {
    pub gravity_mps2: f32,
    pub launch_crouch_duration_s: f32,
    pub apex_vel_threshold_mps: f32,
    pub max_pelvis_drop_m: f32,
    pub max_knee_flex_rad: f32,
    pub max_spine_pitch_rad: f32,
    pub absorb_peak_time_s: f32,
    pub absorb_base_recover_s: f32,
    pub foot_plant_friction_coeff: f32,
    pub roll_impact_threshold_mps: f32,
    pub roll_duration_s: f32,
    pub arm_windmill_gain: f32,
}

impl Default for AirborneConfig {
    fn default() -> Self {
        Self {
            gravity_mps2: STANDARD_GRAVITY_MPS2,
            launch_crouch_duration_s: 0.09,
            apex_vel_threshold_mps: 1.15,
            max_pelvis_drop_m: 0.44,
            max_knee_flex_rad: 1.48,
            max_spine_pitch_rad: 0.56,
            absorb_peak_time_s: 0.06,
            absorb_base_recover_s: 0.18,
            foot_plant_friction_coeff: 0.78,
            roll_impact_threshold_mps: 6.5,
            roll_duration_s: 0.58,
            arm_windmill_gain: 1.25,
        }
    }
}

/// Per-frame sensory inputs fed into [`AirborneJumpLandController::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AirborneStateInput {
    pub is_grounded: bool,
    pub jump_requested: bool,
    pub velocity: Vec3,
    pub ground_distance_m: f32,
    pub surface_friction_scale: f32,
    pub ground_normal: Vec3,
    pub body_pitch_rad: f32,
    pub body_pitch_vel_rad_s: f32,
}

impl Default for AirborneStateInput {
    fn default() -> Self {
        Self {
            is_grounded: true,
            jump_requested: false,
            velocity: Vec3::ZERO,
            ground_distance_m: 0.0,
            surface_friction_scale: 1.0,
            ground_normal: Vec3::Y,
            body_pitch_rad: 0.0,
            body_pitch_vel_rad_s: 0.0,
        }
    }
}

/// Procedural airborne stabilization and landing absorption output.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AirbornePoseOutput {
    pub phase: AirbornePhase,
    pub time_to_impact_s: Option<f32>,
    pub impact_speed_m_s: f32,
    pub pelvis_drop_m: f32,
    pub knee_flex_rad: f32,
    pub spine_pitch_rad: f32,
    pub left_arm_windmill_rad: f32,
    pub right_arm_windmill_rad: f32,
    pub air_pitch_correction_rad: f32,
    pub roll_angle_rad: f32,
    pub tuck_factor: f32,
    pub joint_deltas_humanoid16: [PgaMotor3D; HUMANOID_RIG_BONE_COUNT],
}

impl Default for AirbornePoseOutput {
    fn default() -> Self {
        Self {
            phase: AirbornePhase::Grounded,
            time_to_impact_s: None,
            impact_speed_m_s: 0.0,
            pelvis_drop_m: 0.0,
            knee_flex_rad: 0.0,
            spine_pitch_rad: 0.0,
            left_arm_windmill_rad: 0.0,
            right_arm_windmill_rad: 0.0,
            air_pitch_correction_rad: 0.0,
            roll_angle_rad: 0.0,
            tuck_factor: 0.0,
            joint_deltas_humanoid16: [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT],
        }
    }
}

/// Natural jump launch, mid-air balance, predictive landing lookahead, and parkour roll controller.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AirborneJumpLandController {
    pub config: AirborneConfig,
    pub phase: AirbornePhase,
    pub phase_timer_s: f32,
    pub air_elapsed_s: f32,
    pub impact_speed_m_s: f32,
    pub absorb_duration_s: f32,
    peak_air_down_speed_mps: f32,
}

impl Default for AirborneJumpLandController {
    fn default() -> Self {
        Self::new(AirborneConfig::default())
    }
}

impl AirborneJumpLandController {
    /// Creates a grounded [`AirborneJumpLandController`].
    #[must_use]
    pub const fn new(config: AirborneConfig) -> Self {
        Self {
            config,
            phase: AirbornePhase::Grounded,
            phase_timer_s: 0.0,
            air_elapsed_s: 0.0,
            impact_speed_m_s: 0.0,
            absorb_duration_s: 0.24,
            peak_air_down_speed_mps: 0.0,
        }
    }

    /// Computes exact ballistic time-to-impact `t = (v_y + sqrt(v_y^2 + 2*g*h)) / g` in seconds.
    #[must_use]
    pub fn predict_time_to_impact(
        ground_distance_m: f32,
        vertical_vel_mps: f32,
        gravity: f32,
    ) -> f32 {
        let g = if gravity.is_finite() && gravity > 0.1 {
            gravity
        } else {
            STANDARD_GRAVITY_MPS2
        };
        let h = if ground_distance_m.is_finite() {
            ground_distance_m.max(0.0)
        } else {
            0.0
        };
        let vy = if vertical_vel_mps.is_finite() {
            vertical_vel_mps
        } else {
            0.0
        };
        let disc = (vy * vy + 2.0 * g * h).max(0.0);
        ((vy + disc.sqrt()) / g).max(0.0)
    }

    /// Steps the jump/air/landing state machine by `dt` seconds.
    pub fn step(&mut self, input: AirborneStateInput, dt: f32) -> AirbornePoseOutput {
        let safe_dt = sanitize_dt(dt);
        let vel = sanitize_vec3(input.velocity);
        let g = self.config.gravity_mps2.max(0.5);
        let ground_dist = if input.ground_distance_m.is_finite() {
            input.ground_distance_m.max(0.0)
        } else {
            0.0
        };
        let pitch = if input.body_pitch_rad.is_finite() {
            input.body_pitch_rad
        } else {
            0.0
        };
        let pitch_vel = if input.body_pitch_vel_rad_s.is_finite() {
            input.body_pitch_vel_rad_s
        } else {
            0.0
        };

        self.phase_timer_s += safe_dt;

        match self.phase {
            AirbornePhase::Grounded => {
                if input.jump_requested {
                    self.phase = AirbornePhase::LaunchCrouch;
                    self.phase_timer_s = 0.0;
                    self.impact_speed_m_s = 0.0;
                    self.peak_air_down_speed_mps = 0.0;
                } else if !input.is_grounded {
                    self.enter_airborne_from_velocity(vel.y);
                } else if vel.y < -1.5 {
                    self.begin_landing_from_touchdown(vel, input.surface_friction_scale);
                }
            }
            AirbornePhase::LaunchCrouch => {
                if !input.is_grounded {
                    self.enter_airborne_from_velocity(vel.y);
                } else if !input.jump_requested
                    && self.phase_timer_s >= self.config.launch_crouch_duration_s
                {
                    self.phase = AirbornePhase::Grounded;
                    self.phase_timer_s = 0.0;
                }
            }
            AirbornePhase::Ascending | AirbornePhase::ApexHang | AirbornePhase::Descending => {
                self.air_elapsed_s += safe_dt;
                let down_speed = (-vel.y).max(0.0);
                self.peak_air_down_speed_mps = self.peak_air_down_speed_mps.max(down_speed);

                if input.is_grounded {
                    self.begin_landing_from_touchdown(vel, input.surface_friction_scale);
                } else {
                    self.update_airborne_subphase(vel.y);
                }
            }
            AirbornePhase::LandingAbsorb => {
                if !input.is_grounded && vel.y > self.config.apex_vel_threshold_mps {
                    self.enter_airborne_from_velocity(vel.y);
                } else if self.phase_timer_s >= self.absorb_duration_s {
                    self.phase = AirbornePhase::Grounded;
                    self.phase_timer_s = 0.0;
                }
            }
            AirbornePhase::TuckAndRoll => {
                if self.phase_timer_s >= self.config.roll_duration_s.max(0.1) {
                    self.phase = AirbornePhase::Grounded;
                    self.phase_timer_s = 0.0;
                }
            }
        }

        let is_airborne = matches!(
            self.phase,
            AirbornePhase::Ascending | AirbornePhase::ApexHang | AirbornePhase::Descending
        );
        let time_to_impact_s = if is_airborne {
            Some(Self::predict_time_to_impact(ground_dist, vel.y, g))
        } else {
            None
        };

        let mut out = AirbornePoseOutput {
            phase: self.phase,
            time_to_impact_s,
            impact_speed_m_s: self.impact_speed_m_s,
            ..AirbornePoseOutput::default()
        };

        match self.phase {
            AirbornePhase::Grounded => {}
            AirbornePhase::LaunchCrouch => {
                let u = (self.phase_timer_s / self.config.launch_crouch_duration_s.max(0.02))
                    .clamp(0.0, 1.0);
                let env = smoothstep01(u);
                out.pelvis_drop_m = 0.16 * env;
                out.knee_flex_rad = 0.68 * env;
                out.spine_pitch_rad = 0.24 * env;
                out.left_arm_windmill_rad = -0.45 * env;
                out.right_arm_windmill_rad = -0.45 * env;
            }
            AirbornePhase::Ascending | AirbornePhase::ApexHang | AirbornePhase::Descending => {
                let tti = time_to_impact_s.unwrap_or(1.0);
                let pred_impact = (vel.y * vel.y + 2.0 * g * ground_dist).sqrt();
                out.impact_speed_m_s = pred_impact;
                out.air_pitch_correction_rad =
                    (-0.55 * pitch - 0.18 * pitch_vel).clamp(-0.65, 0.65);

                let instability = (pitch.abs() * 1.4 + pitch_vel.abs() * 0.25).clamp(0.25, 1.25);
                let omega = 6.5 + 0.35 * vel.y.abs();
                let amp = instability * self.config.arm_windmill_gain;
                out.left_arm_windmill_rad = amp * (omega * self.air_elapsed_s).sin();
                out.right_arm_windmill_rad = amp * (omega * self.air_elapsed_s + PI).sin();

                match self.phase {
                    AirbornePhase::Ascending => {
                        out.knee_flex_rad = 0.42;
                        out.spine_pitch_rad = 0.10 + 0.25 * out.air_pitch_correction_rad;
                    }
                    AirbornePhase::ApexHang => {
                        out.knee_flex_rad = 0.28;
                        out.spine_pitch_rad = 0.05 + 0.30 * out.air_pitch_correction_rad;
                    }
                    AirbornePhase::Descending => {
                        let landing_prep = ((0.38 - tti) / 0.38).clamp(0.0, 1.0);
                        out.knee_flex_rad = 0.20 + 0.28 * landing_prep;
                        out.spine_pitch_rad =
                            0.18 * landing_prep + 0.30 * out.air_pitch_correction_rad;
                    }
                    _ => {}
                }
            }
            AirbornePhase::LandingAbsorb => {
                let t_peak = self.config.absorb_peak_time_s.max(0.02);
                let env = if self.phase_timer_s <= t_peak {
                    let s = (self.phase_timer_s / t_peak).clamp(0.0, 1.0);
                    s * (2.0 - s)
                } else {
                    let rec_dur = (self.absorb_duration_s - t_peak).max(0.04);
                    let r = ((self.phase_timer_s - t_peak) / rec_dur).clamp(0.0, 1.0);
                    1.0 - smoothstep01(r)
                };
                // Strictly monotonically increasing intensity across all non-negative impact speeds.
                let v = self.impact_speed_m_s.max(0.0);
                let intensity = v / (v + 4.5);
                out.pelvis_drop_m = self.config.max_pelvis_drop_m * intensity * env;
                out.knee_flex_rad = self.config.max_knee_flex_rad * intensity * env;
                out.spine_pitch_rad = self.config.max_spine_pitch_rad * intensity * env;
                out.left_arm_windmill_rad = 0.45 * intensity * env;
                out.right_arm_windmill_rad = 0.45 * intensity * env;
            }
            AirbornePhase::TuckAndRoll => {
                let u = (self.phase_timer_s / self.config.roll_duration_s.max(0.1)).clamp(0.0, 1.0);
                let tuck = (PI * u).sin().clamp(0.0, 1.0);
                out.roll_angle_rad = TAU * smoothstep01(u);
                out.tuck_factor = tuck;
                out.pelvis_drop_m = 0.48 * tuck;
                out.knee_flex_rad = 1.95 * tuck;
                out.spine_pitch_rad = 1.10 * tuck;
                out.left_arm_windmill_rad = 1.25 * tuck;
                out.right_arm_windmill_rad = 1.25 * tuck;
            }
        }

        let thigh_counter = -0.55 * out.knee_flex_rad - 0.35 * out.spine_pitch_rad;
        let ankle_comp = -0.42 * out.knee_flex_rad;
        out.joint_deltas_humanoid16 = build_humanoid16_motors(Humanoid16DeltaParams {
            pelvis_offset: Vec3::new(0.0, -out.pelvis_drop_m, 0.0),
            pelvis_rot: Vec3::new(out.roll_angle_rad + out.air_pitch_correction_rad, 0.0, 0.0),
            spine_pitch: 0.55 * out.spine_pitch_rad,
            chest_pitch: 0.45 * out.spine_pitch_rad,
            head_pitch: -0.35 * out.spine_pitch_rad,
            left_upper_arm_euler: Vec3::new(
                out.left_arm_windmill_rad,
                0.0,
                -0.35 * out.tuck_factor,
            ),
            left_forearm_flex: -0.5 - 1.1 * out.tuck_factor,
            right_upper_arm_euler: Vec3::new(
                out.right_arm_windmill_rad,
                0.0,
                0.35 * out.tuck_factor,
            ),
            right_forearm_flex: -0.5 - 1.1 * out.tuck_factor,
            left_thigh_pitch: thigh_counter,
            left_knee_flex: out.knee_flex_rad,
            left_ankle_pitch: ankle_comp,
            right_thigh_pitch: thigh_counter,
            right_knee_flex: out.knee_flex_rad,
            right_ankle_pitch: ankle_comp,
        });

        out
    }

    fn enter_airborne_from_velocity(&mut self, vy: f32) {
        self.phase_timer_s = 0.0;
        self.air_elapsed_s = 0.0;
        self.peak_air_down_speed_mps = (-vy).max(0.0);
        self.update_airborne_subphase(vy);
    }

    fn update_airborne_subphase(&mut self, vy: f32) {
        let apex = self.config.apex_vel_threshold_mps.max(0.05);
        self.phase = if vy > apex {
            AirbornePhase::Ascending
        } else if vy.abs() <= apex {
            AirbornePhase::ApexHang
        } else {
            AirbornePhase::Descending
        };
    }

    fn begin_landing_from_touchdown(&mut self, vel: Vec3, surface_friction_scale: f32) {
        let impact_v = (-vel.y).max(self.peak_air_down_speed_mps).max(0.0);
        let horiz_speed = Vec2::new(vel.x, vel.z).length();
        let mu_scale = if surface_friction_scale.is_finite() {
            surface_friction_scale.max(0.05)
        } else {
            1.0
        };

        let friction_capacity = self.config.roll_impact_threshold_mps
            * self.config.foot_plant_friction_coeff
            * mu_scale;
        let combined_load = 0.70 * horiz_speed + 0.85 * impact_v;

        self.impact_speed_m_s = impact_v;
        self.phase_timer_s = 0.0;
        self.peak_air_down_speed_mps = 0.0;

        if impact_v >= 1.2 && combined_load > friction_capacity {
            self.phase = AirbornePhase::TuckAndRoll;
        } else {
            self.phase = AirbornePhase::LandingAbsorb;
            self.absorb_duration_s = self.config.absorb_peak_time_s.max(0.02)
                + self.config.absorb_base_recover_s
                + 0.025 * impact_v;
        }
    }
}

// ============================================================================
// 3. VehicleImpactReflex — RAGE Euphoria Car-Hit, Brace & Adaptive Stand-Up
// ============================================================================

/// Contact telemetry for a vehicle striking the character.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleImpactInput {
    pub bumper_height_m: f32,
    pub vehicle_velocity: Vec3,
    pub vehicle_mass_kg: f32,
    pub hit_point_world: Vec3,
    pub hit_normal: Vec3,
}

impl Default for VehicleImpactInput {
    fn default() -> Self {
        Self {
            bumper_height_m: 0.45,
            vehicle_velocity: Vec3::new(0.0, 0.0, 12.0),
            vehicle_mass_kg: 1450.0,
            hit_point_world: Vec3::new(0.0, 0.45, 0.0),
            hit_normal: Vec3::new(0.0, 0.0, -1.0),
        }
    }
}

/// Pre-impact threat detection sensor driving `anticipation_tense` stiffening.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IncomingVehicleSensor {
    pub detected: bool,
    pub time_to_collision_s: f32,
    pub approach_speed_mps: f32,
    pub incoming_direction: Vec3,
}

impl Default for IncomingVehicleSensor {
    fn default() -> Self {
        Self {
            detected: false,
            time_to_collision_s: 10.0,
            approach_speed_mps: 0.0,
            incoming_direction: Vec3::Z,
        }
    }
}

/// Detected grounded orientation used by `AdaptiveStandUp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GroundedBodyOrientation {
    #[default]
    Prone,
    Supine,
}

/// Progressive stages of Euphoria `AdaptiveStandUp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AdaptiveStandUpPhase {
    #[default]
    Inactive,
    Settling,
    PushUp,
    Kneel,
    CapturePointRise,
    Complete,
}

/// High-level state of [`VehicleImpactReflex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum VehicleReflexPhase {
    #[default]
    Normal,
    Anticipating,
    BraceForImpact,
    HoodSlide,
    AirborneTumble,
    AdaptiveStandUp(AdaptiveStandUpPhase),
}

/// Tuning parameters for [`VehicleImpactReflex`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleReflexConfig {
    pub pedestrian_mass_kg: f32,
    pub com_height_m: f32,
    pub pelvis_height_m: f32,
    pub hood_friction_mu: f32,
    pub anticipation_horizon_s: f32,
    pub leg_sweep_gain: f32,
    pub hip_whip_gain: f32,
    pub settle_speed_threshold_mps: f32,
    pub settle_duration_s: f32,
    pub standup_duration_s: f32,
}

impl Default for VehicleReflexConfig {
    fn default() -> Self {
        Self {
            pedestrian_mass_kg: 80.0,
            com_height_m: 0.98,
            pelvis_height_m: 0.95,
            hood_friction_mu: 0.52,
            anticipation_horizon_s: 0.75,
            leg_sweep_gain: 42.0,
            hip_whip_gain: 55.0,
            settle_speed_threshold_mps: 0.45,
            settle_duration_s: 0.25,
            standup_duration_s: 1.05,
        }
    }
}

/// Per-frame state update inputs for [`VehicleImpactReflex::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleReflexStepInput {
    pub character_vel: Vec3,
    pub vehicle_vel: Vec3,
    pub hood_normal: Vec3,
    pub in_hood_contact: bool,
    pub is_grounded: bool,
    pub torso_forward: Vec3,
    pub com_pos: Vec3,
    pub com_vel: Vec3,
    pub ground_y: f32,
}

impl Default for VehicleReflexStepInput {
    fn default() -> Self {
        Self {
            character_vel: Vec3::ZERO,
            vehicle_vel: Vec3::ZERO,
            hood_normal: Vec3::new(0.0, 0.96, -0.28).normalize(),
            in_hood_contact: false,
            is_grounded: true,
            torso_forward: Vec3::Z,
            com_pos: Vec3::new(0.0, 0.95, 0.0),
            com_vel: Vec3::ZERO,
            ground_y: 0.0,
        }
    }
}

/// Full reflex telemetry and pose targets emitted by [`VehicleImpactReflex`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleImpactOutput {
    pub phase: VehicleReflexPhase,
    /// Pre-impact muscle stiffening `[0.0, 1.0]` when an incoming vehicle is detected.
    pub anticipation_tense: f32,
    /// Multiplier applied to active-ragdoll muscle stiffness.
    pub muscle_stiffness_scale: f32,
    /// Torque sweeping legs out from under the character on low bumper impact (`N·m`).
    pub leg_sweep_torque: Vec3,
    /// Angular whip torque pitching upper torso onto the vehicle hood (`N·m`).
    pub hip_whip_torque: Vec3,
    /// Positive when torso pitches back/onto the hood toward impact source (`rad`).
    pub torso_pitch_toward_hood_rad: f32,
    /// Protective neck/chin tuck toward chest during `BraceForImpact` (`rad`).
    pub chin_tuck_rad: f32,
    /// Strength `[0.0, 1.0]` of `BraceForImpact` shielding reflex.
    pub brace_alpha: f32,
    /// Left arm shielding pose motor protecting head & chest.
    pub left_arm_shield_motor: PgaMotor3D,
    /// Right arm shielding pose motor protecting head & chest.
    pub right_arm_shield_motor: PgaMotor3D,
    /// Tangential Coulomb friction force (`N`) applied along the vehicle hood surface.
    pub hood_slide_friction_force: Vec3,
    /// Relative sliding velocity along the hood tangent plane (`m/s`).
    pub hood_relative_slide_vel: Vec3,
    /// Detected `Prone` vs `Supine` orientation on the ground.
    pub body_orientation: GroundedBodyOrientation,
    /// Normalized `[0.0, 1.0]` progression through `AdaptiveStandUp`.
    pub standup_progress: f32,
    /// Capture-point recovery foot placement target during `CapturePointRise`.
    pub standup_capture_target_xz: Vec2,
    /// Full 16-bone [`PgaMotor3D`] reflex pose deltas/targets.
    pub humanoid16_reflex_motors: [PgaMotor3D; HUMANOID_RIG_BONE_COUNT],
}

impl Default for VehicleImpactOutput {
    fn default() -> Self {
        Self {
            phase: VehicleReflexPhase::Normal,
            anticipation_tense: 0.0,
            muscle_stiffness_scale: 1.0,
            leg_sweep_torque: Vec3::ZERO,
            hip_whip_torque: Vec3::ZERO,
            torso_pitch_toward_hood_rad: 0.0,
            chin_tuck_rad: 0.0,
            brace_alpha: 0.0,
            left_arm_shield_motor: PgaMotor3D::IDENTITY,
            right_arm_shield_motor: PgaMotor3D::IDENTITY,
            hood_slide_friction_force: Vec3::ZERO,
            hood_relative_slide_vel: Vec3::ZERO,
            body_orientation: GroundedBodyOrientation::Prone,
            standup_progress: 0.0,
            standup_capture_target_xz: Vec2::ZERO,
            humanoid16_reflex_motors: [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT],
        }
    }
}

/// RAGE Euphoria-grade vehicle collision, brace, hood-slide, and adaptive stand-up controller.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleImpactReflex {
    pub config: VehicleReflexConfig,
    pub phase: VehicleReflexPhase,
    pub anticipation_tense: f32,
    pub brace_alpha: f32,
    pub torso_pitch_toward_hood_rad: f32,
    pub leg_sweep_torque: Vec3,
    pub hip_whip_torque: Vec3,
    pub body_orientation: GroundedBodyOrientation,
    phase_timer_s: f32,
    settled_timer_s: f32,
    standup_elapsed_s: f32,
    last_impact_dir: Vec3,
}

impl Default for VehicleImpactReflex {
    fn default() -> Self {
        Self::new(VehicleReflexConfig::default())
    }
}

impl VehicleImpactReflex {
    /// Creates a new [`VehicleImpactReflex`] controller.
    #[must_use]
    pub const fn new(config: VehicleReflexConfig) -> Self {
        Self {
            config,
            phase: VehicleReflexPhase::Normal,
            anticipation_tense: 0.0,
            brace_alpha: 0.0,
            torso_pitch_toward_hood_rad: 0.0,
            leg_sweep_torque: Vec3::ZERO,
            hip_whip_torque: Vec3::ZERO,
            body_orientation: GroundedBodyOrientation::Prone,
            phase_timer_s: 0.0,
            settled_timer_s: 0.0,
            standup_elapsed_s: 0.0,
            last_impact_dir: Vec3::Z,
        }
    }

    /// Detects `Prone` (chest down) vs `Supine` (chest up) from the world-space `torso_forward` vector.
    #[must_use]
    pub fn classify_body_orientation(torso_forward: Vec3) -> GroundedBodyOrientation {
        let fwd = sanitize_vec3(torso_forward);
        if fwd.dot(Vec3::Y) > 0.0 {
            GroundedBodyOrientation::Supine
        } else {
            GroundedBodyOrientation::Prone
        }
    }

    /// Updates pre-impact anticipation stiffening (`anticipation_tense`) from an incoming vehicle sensor.
    pub fn update_anticipation(
        &mut self,
        sensor: IncomingVehicleSensor,
        dt: f32,
    ) -> VehicleImpactOutput {
        let safe_dt = sanitize_dt(dt);
        if !matches!(
            self.phase,
            VehicleReflexPhase::Normal | VehicleReflexPhase::Anticipating
        ) {
            return self.build_output(Vec3::ZERO, Vec3::ZERO, Vec2::ZERO);
        }

        let target_tense = if sensor.detected
            && sensor.time_to_collision_s.is_finite()
            && sensor.approach_speed_mps.is_finite()
            && sensor.approach_speed_mps > 1.0
            && sensor.time_to_collision_s <= self.config.anticipation_horizon_s
        {
            let horizon = self.config.anticipation_horizon_s.max(0.1);
            let proximity =
                ((horizon - sensor.time_to_collision_s.max(0.0)) / horizon).clamp(0.0, 1.0);
            let speed_scale = (sensor.approach_speed_mps / 10.0).clamp(0.35, 1.0);
            (proximity * speed_scale).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let rate = if target_tense > self.anticipation_tense {
            10.0
        } else {
            4.0
        };
        let alpha = (rate * safe_dt).clamp(0.0, 1.0);
        self.anticipation_tense += (target_tense - self.anticipation_tense) * alpha;

        if self.anticipation_tense > 0.05 {
            self.phase = VehicleReflexPhase::Anticipating;
            self.brace_alpha = (0.45 * self.anticipation_tense).clamp(0.0, 1.0);
            self.last_impact_dir = sanitize_dir(sensor.incoming_direction, Vec3::Z);
        } else {
            self.phase = VehicleReflexPhase::Normal;
            self.brace_alpha = 0.0;
        }

        self.build_output(Vec3::ZERO, Vec3::ZERO, Vec2::ZERO)
    }

    /// Processes a vehicle collision impulse, computing height-banded leg-sweep torque,
    /// hip/torso angular whip onto the hood, and immediate `BraceForImpact` arm shielding.
    pub fn trigger_impact(&mut self, impact: VehicleImpactInput) -> VehicleImpactOutput {
        let veh_vel = sanitize_vec3(impact.vehicle_velocity);
        let speed = veh_vel.length();
        let impact_dir = if speed > 1e-4 {
            veh_vel / speed
        } else {
            sanitize_dir(-impact.hit_normal, Vec3::Z)
        };
        self.last_impact_dir = impact_dir;

        let ped_mass = self.config.pedestrian_mass_kg.max(10.0);
        let veh_mass = if impact.vehicle_mass_kg.is_finite() {
            impact.vehicle_mass_kg.max(1.0)
        } else {
            1400.0
        };
        let mass_ratio = (veh_mass / (veh_mass + ped_mass)).clamp(0.15, 1.0);

        let bumper_h = if impact.bumper_height_m.is_finite() {
            impact.bumper_height_m.clamp(0.05, 2.2)
        } else {
            0.45
        };

        // Moment arm relative to pedestrian COM: r_y < 0 means bumper hits BELOW COM,
        // sweeping legs forward along impact_dir and whipping torso backward onto hood!
        let r_rel = Vec3::new(0.0, bumper_h - self.config.com_height_m, 0.0);
        let whip_axis_torque = r_rel.cross(impact_dir);

        let low_band = ((self.config.pelvis_height_m - bumper_h)
            / self.config.pelvis_height_m.max(0.2))
        .clamp(0.0, 1.0);
        let impulse_scale = speed.clamp(0.5, 45.0) * mass_ratio;

        self.leg_sweep_torque = Vec3::new(0.0, -low_band, 0.0).cross(impact_dir)
            * (impulse_scale * self.config.leg_sweep_gain);
        self.hip_whip_torque = whip_axis_torque * (impulse_scale * self.config.hip_whip_gain);

        // Positive torso_pitch_toward_hood_rad indicates wrapping back onto the hood/windshield.
        let sign_toward_hood = if r_rel.y < 0.0 { 1.0 } else { -0.5 };
        let speed_wrap = (speed / 12.0).clamp(0.25, 1.4);
        self.torso_pitch_toward_hood_rad = sign_toward_hood * (0.35 + 0.85 * low_band) * speed_wrap;

        self.phase = VehicleReflexPhase::BraceForImpact;
        self.phase_timer_s = 0.0;
        self.settled_timer_s = 0.0;
        self.standup_elapsed_s = 0.0;
        self.brace_alpha = 1.0;

        self.build_output(Vec3::ZERO, Vec3::ZERO, Vec2::ZERO)
    }

    /// Explicitly initiates `AdaptiveStandUp` from a grounded `Prone` or `Supine` orientation.
    pub fn begin_adaptive_standup(&mut self, torso_forward: Vec3) {
        self.body_orientation = Self::classify_body_orientation(torso_forward);
        self.phase = VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp);
        self.phase_timer_s = 0.0;
        self.standup_elapsed_s = 0.0;
        self.brace_alpha = 0.0;
    }

    /// Advances hood-slide friction, airborne tumble settling, and progressive `AdaptiveStandUp`.
    pub fn step(&mut self, input: VehicleReflexStepInput, dt: f32) -> VehicleImpactOutput {
        let safe_dt = sanitize_dt(dt);
        self.phase_timer_s += safe_dt;
        self.body_orientation = Self::classify_body_orientation(input.torso_forward);

        let mut hood_fric = Vec3::ZERO;
        let mut hood_rel_vel = Vec3::ZERO;

        let height_above_ground = (input.com_pos.y - input.ground_y).max(0.25);
        let omega0 = (STANDARD_GRAVITY_MPS2 / height_above_ground).sqrt();
        let capture_xz = Vec2::new(input.com_pos.x, input.com_pos.z)
            + Vec2::new(input.com_vel.x, input.com_vel.z) / omega0;

        match self.phase {
            VehicleReflexPhase::Normal | VehicleReflexPhase::Anticipating => {}
            VehicleReflexPhase::BraceForImpact => {
                if input.in_hood_contact {
                    self.phase = VehicleReflexPhase::HoodSlide;
                    self.phase_timer_s = 0.0;
                } else if self.phase_timer_s >= 0.14 {
                    self.phase = if input.is_grounded {
                        VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Settling)
                    } else {
                        VehicleReflexPhase::AirborneTumble
                    };
                    self.phase_timer_s = 0.0;
                }
            }
            VehicleReflexPhase::HoodSlide => {
                if !input.in_hood_contact {
                    self.phase = if input.is_grounded {
                        VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Settling)
                    } else {
                        VehicleReflexPhase::AirborneTumble
                    };
                    self.phase_timer_s = 0.0;
                }
            }
            VehicleReflexPhase::AirborneTumble => {
                if input.in_hood_contact {
                    self.phase = VehicleReflexPhase::HoodSlide;
                    self.phase_timer_s = 0.0;
                } else if input.is_grounded {
                    self.phase =
                        VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Settling);
                    self.phase_timer_s = 0.0;
                    self.settled_timer_s = 0.0;
                }
            }
            VehicleReflexPhase::AdaptiveStandUp(sub) => match sub {
                AdaptiveStandUpPhase::Inactive => {
                    self.phase = VehicleReflexPhase::Normal;
                }
                AdaptiveStandUpPhase::Settling => {
                    let speed = sanitize_vec3(input.character_vel).length();
                    if speed <= self.config.settle_speed_threshold_mps {
                        self.settled_timer_s += safe_dt;
                    } else {
                        self.settled_timer_s = 0.0;
                    }
                    self.brace_alpha = (self.brace_alpha - 2.5 * safe_dt).max(0.0);
                    if self.settled_timer_s >= self.config.settle_duration_s {
                        self.phase =
                            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp);
                        self.standup_elapsed_s = 0.0;
                        self.brace_alpha = 0.0;
                    }
                }
                AdaptiveStandUpPhase::PushUp
                | AdaptiveStandUpPhase::Kneel
                | AdaptiveStandUpPhase::CapturePointRise => {
                    self.standup_elapsed_s += safe_dt;
                    let u = (self.standup_elapsed_s / self.config.standup_duration_s.max(0.1))
                        .clamp(0.0, 1.0);
                    let next_sub = if u < 0.36 {
                        AdaptiveStandUpPhase::PushUp
                    } else if u < 0.72 {
                        AdaptiveStandUpPhase::Kneel
                    } else if u < 1.0 {
                        AdaptiveStandUpPhase::CapturePointRise
                    } else {
                        AdaptiveStandUpPhase::Complete
                    };
                    self.phase = VehicleReflexPhase::AdaptiveStandUp(next_sub);
                }
                AdaptiveStandUpPhase::Complete => {
                    self.phase = VehicleReflexPhase::Normal;
                    self.anticipation_tense = 0.0;
                }
            },
        }

        if self.phase == VehicleReflexPhase::HoodSlide {
            (hood_fric, hood_rel_vel) = self.compute_hood_slide_friction(input, safe_dt);
            self.brace_alpha = (self.brace_alpha - 0.65 * safe_dt).max(0.65);
        }

        self.build_output(hood_fric, hood_rel_vel, capture_xz)
    }

    fn compute_hood_slide_friction(
        &self,
        input: VehicleReflexStepInput,
        safe_dt: f32,
    ) -> (Vec3, Vec3) {
        let n = sanitize_dir(input.hood_normal, Vec3::Y);
        let rel = sanitize_vec3(input.character_vel) - sanitize_vec3(input.vehicle_vel);
        let rel_tan = rel - n * rel.dot(n);
        let slip_speed = rel_tan.length();
        if slip_speed <= 1e-4 {
            return (Vec3::ZERO, rel_tan);
        }

        let mass = self.config.pedestrian_mass_kg.max(10.0);
        let normal_load = mass * STANDARD_GRAVITY_MPS2 * n.y.max(0.15);
        let max_friction_mag = self.config.hood_friction_mu.max(0.05) * normal_load;
        // Prevent Coulomb chatter near zero relative velocity.
        let stop_force_mag = mass * slip_speed / safe_dt.max(1e-3);
        let mag = max_friction_mag.min(stop_force_mag);
        (-(rel_tan / slip_speed) * mag, rel_tan)
    }

    fn build_output(
        &self,
        hood_slide_friction_force: Vec3,
        hood_relative_slide_vel: Vec3,
        standup_capture_target_xz: Vec2,
    ) -> VehicleImpactOutput {
        let chin_tuck_rad = 0.58 * self.brace_alpha;
        let left_arm_shield_motor = PgaMotor3D::from_pos_quat(
            Vec3::ZERO,
            Quat::from_euler(
                bevy_math::EulerRot::XYZ,
                1.25 * self.brace_alpha,
                0.75 * self.brace_alpha,
                0.30 * self.brace_alpha,
            ),
        );
        let right_arm_shield_motor = PgaMotor3D::from_pos_quat(
            Vec3::ZERO,
            Quat::from_euler(
                bevy_math::EulerRot::XYZ,
                1.25 * self.brace_alpha,
                -0.75 * self.brace_alpha,
                -0.30 * self.brace_alpha,
            ),
        );

        let standup_progress = match self.phase {
            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Complete) => 1.0,
            VehicleReflexPhase::AdaptiveStandUp(
                AdaptiveStandUpPhase::PushUp
                | AdaptiveStandUpPhase::Kneel
                | AdaptiveStandUpPhase::CapturePointRise,
            ) => (self.standup_elapsed_s / self.config.standup_duration_s.max(0.1)).clamp(0.0, 1.0),
            _ => 0.0,
        };

        let muscle_stiffness_scale = match self.phase {
            VehicleReflexPhase::Normal => 1.0,
            VehicleReflexPhase::Anticipating => 1.0 + 0.85 * self.anticipation_tense,
            VehicleReflexPhase::BraceForImpact | VehicleReflexPhase::HoodSlide => 0.55,
            VehicleReflexPhase::AirborneTumble => 0.25,
            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Settling) => 0.20,
            VehicleReflexPhase::AdaptiveStandUp(_) => 0.45 + 0.65 * standup_progress,
        };

        let humanoid16_reflex_motors = match self.phase {
            VehicleReflexPhase::AdaptiveStandUp(
                AdaptiveStandUpPhase::PushUp
                | AdaptiveStandUpPhase::Kneel
                | AdaptiveStandUpPhase::CapturePointRise
                | AdaptiveStandUpPhase::Complete,
            ) => {
                let u = standup_progress;
                let orientation_sign = match self.body_orientation {
                    GroundedBodyOrientation::Prone => 1.0,
                    GroundedBodyOrientation::Supine => -1.0,
                };
                // Progressive PushUp -> Kneel -> CapturePointRise articulation
                let torso_lean = match self.phase {
                    VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp) => {
                        orientation_sign * (0.95 - 0.35 * (u / 0.36))
                    }
                    VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Kneel) => {
                        0.48 * (1.0 - ((u - 0.36) / 0.36) * 0.4)
                    }
                    _ => 0.25 * (1.0 - ((u - 0.72) / 0.28).clamp(0.0, 1.0)),
                };
                let (l_knee, r_knee) = match self.phase {
                    VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp) => {
                        (0.45, 0.35)
                    }
                    VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Kneel) => {
                        (1.55, 0.85)
                    }
                    _ => {
                        let rise = ((u - 0.72) / 0.28).clamp(0.0, 1.0);
                        let k = (1.0 - smoothstep01(rise)) * 0.85;
                        (k, k)
                    }
                };
                let pelvis_drop = (1.0 - smoothstep01(u)) * 0.62;
                let arm_push = match self.phase {
                    VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp) => {
                        orientation_sign * 1.05
                    }
                    VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Kneel) => 0.45,
                    _ => 0.10 * (1.0 - u),
                };

                build_humanoid16_motors(Humanoid16DeltaParams {
                    pelvis_offset: Vec3::new(0.0, -pelvis_drop, 0.0),
                    pelvis_rot: Vec3::new(
                        if matches!(
                            self.phase,
                            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp)
                        ) {
                            orientation_sign * 0.45 * (1.0 - u)
                        } else {
                            0.0
                        },
                        0.0,
                        0.0,
                    ),
                    spine_pitch: 0.5 * torso_lean,
                    chest_pitch: 0.5 * torso_lean,
                    head_pitch: -0.3 * torso_lean,
                    left_upper_arm_euler: Vec3::new(arm_push, 0.0, -0.25),
                    left_forearm_flex: -0.8 * (1.0 - u),
                    right_upper_arm_euler: Vec3::new(arm_push, 0.0, 0.25),
                    right_forearm_flex: -0.8 * (1.0 - u),
                    left_thigh_pitch: -0.6 * l_knee,
                    left_knee_flex: l_knee,
                    left_ankle_pitch: -0.3 * l_knee,
                    right_thigh_pitch: -0.6 * r_knee,
                    right_knee_flex: r_knee,
                    right_ankle_pitch: -0.3 * r_knee,
                })
            }
            _ => {
                let hood_wrap = self.torso_pitch_toward_hood_rad;
                build_humanoid16_motors(Humanoid16DeltaParams {
                    pelvis_offset: Vec3::ZERO,
                    pelvis_rot: Vec3::new(-0.35 * hood_wrap, 0.0, 0.0),
                    spine_pitch: -0.35 * hood_wrap,
                    chest_pitch: -0.35 * hood_wrap,
                    head_pitch: chin_tuck_rad,
                    left_upper_arm_euler: Vec3::new(
                        1.25 * self.brace_alpha,
                        0.75 * self.brace_alpha,
                        0.30 * self.brace_alpha,
                    ),
                    left_forearm_flex: -1.65 * self.brace_alpha,
                    right_upper_arm_euler: Vec3::new(
                        1.25 * self.brace_alpha,
                        -0.75 * self.brace_alpha,
                        -0.30 * self.brace_alpha,
                    ),
                    right_forearm_flex: -1.65 * self.brace_alpha,
                    left_thigh_pitch: 0.45 * hood_wrap.max(0.0),
                    left_knee_flex: 0.35 * self.brace_alpha,
                    left_ankle_pitch: 0.0,
                    right_thigh_pitch: 0.45 * hood_wrap.max(0.0),
                    right_knee_flex: 0.35 * self.brace_alpha,
                    right_ankle_pitch: 0.0,
                })
            }
        };

        VehicleImpactOutput {
            phase: self.phase,
            anticipation_tense: self.anticipation_tense,
            muscle_stiffness_scale,
            leg_sweep_torque: self.leg_sweep_torque,
            hip_whip_torque: self.hip_whip_torque,
            torso_pitch_toward_hood_rad: self.torso_pitch_toward_hood_rad,
            chin_tuck_rad,
            brace_alpha: self.brace_alpha,
            left_arm_shield_motor,
            right_arm_shield_motor,
            hood_slide_friction_force,
            hood_relative_slide_vel,
            body_orientation: self.body_orientation,
            standup_progress,
            standup_capture_target_xz,
            humanoid16_reflex_motors,
        }
    }
}

// ============================================================================
// 4. CombatPartialPhysicsBlender — Per-Limb Kinematic/PD Physics Blending
// ============================================================================

/// Anatomical limb group for selective partial-ragdoll compliance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(usize)]
pub enum LimbGroup {
    Pelvis = 0,
    SpineChest = 1,
    Head = 2,
    LeftArm = 3,
    RightArmWeapon = 4,
    LeftLeg = 5,
    RightLeg = 6,
}

impl LimbGroup {
    pub const COUNT: usize = 7;

    /// Canonical [`LimbGroup`] mapping for each of the `16` bones in `persona_anim_rig`.
    #[must_use]
    pub const fn humanoid16_map() -> [Self; HUMANOID_RIG_BONE_COUNT] {
        [
            Self::Pelvis,         // 0: Pelvis
            Self::SpineChest,     // 1: Spine
            Self::SpineChest,     // 2: Chest
            Self::Head,           // 3: Head
            Self::LeftArm,        // 4: LeftUpperArm
            Self::LeftArm,        // 5: LeftForearm
            Self::LeftArm,        // 6: LeftHand
            Self::RightArmWeapon, // 7: RightUpperArm
            Self::RightArmWeapon, // 8: RightForearm
            Self::RightArmWeapon, // 9: RightHand
            Self::LeftLeg,        // 10: LeftThigh
            Self::LeftLeg,        // 11: LeftShin
            Self::LeftLeg,        // 12: LeftFoot
            Self::RightLeg,       // 13: RightThigh
            Self::RightLeg,       // 14: RightShin
            Self::RightLeg,       // 15: RightFoot
        ]
    }
}

/// Per-limb physics compliance (`0.0` = pure kinematic, `1.0` = full PD/Euphoria physics)
/// and rotational PD recoil parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LimbPhysicsCompliance {
    /// Blend weight in `[0.0, 1.0]` (`0.0` pure kinematic, `1.0` full PD/Euphoria physics).
    pub compliance: f32,
    /// PD rotational spring stiffness returning flinch offsets back toward reference (`1/s^2`).
    pub pd_stiffness: f32,
    /// PD rotational velocity damping (`1/s`).
    pub pd_damping: f32,
    /// Rate (`1/s`) at which transient combat hit compliance boost decays toward baseline `compliance`.
    pub recovery_rate: f32,
    /// Maximum anatomical angular recoil magnitude (`rad`).
    pub max_flinch_angle_rad: f32,
}

impl Default for LimbPhysicsCompliance {
    fn default() -> Self {
        Self {
            compliance: 0.0,
            pd_stiffness: 135.0,
            pd_damping: 20.0,
            recovery_rate: 2.5,
            max_flinch_angle_rad: 1.15,
        }
    }
}

/// Directional sword/bullet/punch hit impulse applied to [`CombatPartialPhysicsBlender`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectionalCombatImpulse {
    pub hit_limb: LimbGroup,
    pub impulse_world: Vec3,
    pub hit_offset_from_joint: Vec3,
    pub hit_compliance_boost: f32,
}

impl Default for DirectionalCombatImpulse {
    fn default() -> Self {
        Self {
            hit_limb: LimbGroup::SpineChest,
            impulse_world: Vec3::Z * 18.0,
            hit_offset_from_joint: Vec3::new(0.0, 0.22, 0.0),
            hit_compliance_boost: 0.75,
        }
    }
}

/// Per-limb partial physics blender allowing directional upper-body/weapon flinch while lower-body
/// `PoseSearch` locomotion continues stepping kinematically (`blend_kinematic_and_physics`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatPartialPhysicsBlender {
    pub limb_compliance: [LimbPhysicsCompliance; LimbGroup::COUNT],
    pub transient_compliance_boost: [f32; LimbGroup::COUNT],
    pub joint_groups: Vec<LimbGroup>,
    pub joint_flinch_rot: Vec<Vec3>,
    pub joint_flinch_vel: Vec<Vec3>,
}

impl Default for CombatPartialPhysicsBlender {
    fn default() -> Self {
        Self::humanoid16()
    }
}

impl CombatPartialPhysicsBlender {
    /// Creates a blender for `joint_groups`, locking legs/pelvis at `0.0` kinematic compliance
    /// and giving upper-body limbs responsive active-PD flinch compliance.
    #[must_use]
    pub fn from_joint_groups(joint_groups: Vec<LimbGroup>) -> Self {
        let count = joint_groups.len();
        let mut limb_compliance = [LimbPhysicsCompliance::default(); LimbGroup::COUNT];
        for g in [
            LimbGroup::SpineChest,
            LimbGroup::Head,
            LimbGroup::LeftArm,
            LimbGroup::RightArmWeapon,
        ] {
            limb_compliance[g as usize] = LimbPhysicsCompliance {
                compliance: 0.35,
                pd_stiffness: 130.0,
                pd_damping: 19.0,
                recovery_rate: 2.8,
                max_flinch_angle_rad: 1.15,
            };
        }
        Self {
            limb_compliance,
            transient_compliance_boost: [0.0; LimbGroup::COUNT],
            joint_groups,
            joint_flinch_rot: vec![Vec3::ZERO; count],
            joint_flinch_vel: vec![Vec3::ZERO; count],
        }
    }

    /// Canonical 16-bone humanoid combat blender (`LeftLeg`/`RightLeg` locked to `0.0` kinematic).
    #[must_use]
    pub fn humanoid16() -> Self {
        Self::from_joint_groups(LimbGroup::humanoid16_map().to_vec())
    }

    /// Sets the [`LimbPhysicsCompliance`] profile for `group`.
    pub fn set_limb_compliance(&mut self, group: LimbGroup, mut profile: LimbPhysicsCompliance) {
        profile.compliance = if profile.compliance.is_finite() {
            profile.compliance.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.limb_compliance[group as usize] = profile;
    }

    /// Effective blend weight `[0.0, 1.0]` for `group` including decaying hit compliance boost.
    #[must_use]
    pub fn effective_compliance(&self, group: LimbGroup) -> f32 {
        let base = self.limb_compliance[group as usize]
            .compliance
            .clamp(0.0, 1.0);
        let boost = self.transient_compliance_boost[group as usize].clamp(0.0, 1.0);
        (base + boost).clamp(0.0, 1.0)
    }

    /// Injects a directional combat impulse (sword/bullet/punch) into the targeted limb group
    /// and sympathetic upper-body joints without disturbing zero-compliance lower-body locomotion.
    pub fn apply_directional_hit(&mut self, hit: DirectionalCombatImpulse) {
        let impulse = sanitize_vec3(hit.impulse_world);
        if impulse.length_squared() < 1e-8 {
            return;
        }
        let lever = if hit.hit_offset_from_joint.is_finite()
            && hit.hit_offset_from_joint.length_squared() > 1e-6
        {
            hit.hit_offset_from_joint
        } else {
            Vec3::new(0.0, 0.24, 0.0)
        };
        let ang_impulse = lever.cross(impulse);
        let boost = if hit.hit_compliance_boost.is_finite() {
            hit.hit_compliance_boost.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let hit_idx = hit.hit_limb as usize;
        self.transient_compliance_boost[hit_idx] =
            (self.transient_compliance_boost[hit_idx] + boost).clamp(0.0, 1.0);

        // Sympathetic upper-body spill when torso/arms/head are struck.
        if matches!(
            hit.hit_limb,
            LimbGroup::SpineChest
                | LimbGroup::Head
                | LimbGroup::LeftArm
                | LimbGroup::RightArmWeapon
        ) {
            let spine_idx = LimbGroup::SpineChest as usize;
            let head_idx = LimbGroup::Head as usize;
            self.transient_compliance_boost[spine_idx] =
                (self.transient_compliance_boost[spine_idx] + 0.45 * boost).clamp(0.0, 1.0);
            self.transient_compliance_boost[head_idx] =
                (self.transient_compliance_boost[head_idx] + 0.35 * boost).clamp(0.0, 1.0);
        }

        for (j, &group) in self.joint_groups.iter().enumerate() {
            let weight = if group == hit.hit_limb {
                1.0
            } else if matches!(
                hit.hit_limb,
                LimbGroup::SpineChest
                    | LimbGroup::Head
                    | LimbGroup::LeftArm
                    | LimbGroup::RightArmWeapon
            ) && matches!(group, LimbGroup::SpineChest | LimbGroup::Head)
            {
                0.55
            } else {
                0.0
            };

            if weight > 0.0 && self.effective_compliance(group) > 1e-4 {
                self.joint_flinch_vel[j] += ang_impulse * (0.95 * weight);
            }
        }
    }

    /// Steps PD flinch springs & transient compliance decay and blends `kinematic_pose` with
    /// `physics_pose` into `out_pose` via [`PgaMotor3D::sclerp`] with **zero heap allocations**.
    pub fn blend_kinematic_and_physics(
        &mut self,
        kinematic_pose: &[PgaMotor3D],
        physics_pose: &[PgaMotor3D],
        dt: f32,
        out_pose: &mut [PgaMotor3D],
    ) {
        let safe_dt = sanitize_dt(dt);

        // Advance transient compliance boost decay per limb group.
        for g in 0..LimbGroup::COUNT {
            let rec = self.limb_compliance[g].recovery_rate.max(0.0);
            self.transient_compliance_boost[g] =
                (self.transient_compliance_boost[g] - rec * safe_dt).max(0.0);
        }

        let n = self
            .joint_groups
            .len()
            .min(kinematic_pose.len())
            .min(physics_pose.len())
            .min(out_pose.len());

        for i in 0..n {
            let group = self.joint_groups[i];
            let cfg = self.limb_compliance[group as usize];
            let alpha = self.effective_compliance(group);

            if safe_dt > 0.0 {
                let kp = cfg.pd_stiffness.max(0.0);
                let kd = cfg.pd_damping.max(0.0);
                let accel = -kp * self.joint_flinch_rot[i] - kd * self.joint_flinch_vel[i];
                self.joint_flinch_vel[i] += accel * safe_dt;
                self.joint_flinch_rot[i] = (self.joint_flinch_rot[i]
                    + self.joint_flinch_vel[i] * safe_dt)
                    .clamp_length_max(cfg.max_flinch_angle_rad.max(0.05));
            }

            if alpha <= 1e-6 {
                out_pose[i] = kinematic_pose[i].normalized();
                self.joint_flinch_rot[i] = Vec3::ZERO;
                self.joint_flinch_vel[i] = Vec3::ZERO;
                continue;
            }

            let base_motor = if alpha >= 1.0 - 1e-6 {
                physics_pose[i].normalized()
            } else {
                kinematic_pose[i].sclerp(&physics_pose[i], alpha)
            };

            let flinch = self.joint_flinch_rot[i] * alpha;
            if flinch.length_squared() > 1e-10 {
                let (pos, rot) = base_motor.to_pos_quat();
                let (_, flinch_q) = rot_vec3_to_pga_motor(flinch).to_pos_quat();
                out_pose[i] = PgaMotor3D::from_pos_quat(pos, (flinch_q * rot).normalize());
            } else {
                out_pose[i] = base_motor;
            }
        }
    }
}

// ============================================================================
// 5. AnticipatoryZmpStepper — Capture-Point Stumble Stepping & Fatigue/Adrenaline
// ============================================================================

/// Which leg swings to execute the anticipatory stumble recovery step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RecoveryStepFoot {
    #[default]
    None,
    Left,
    Right,
}

/// Tuning thresholds for [`AnticipatoryZmpStepper`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZmpConfig {
    pub gravity_mps2: f32,
    pub support_margin_m: f32,
    pub step_trigger_overflow_m: f32,
    pub step_overshoot_m: f32,
    pub max_stride_radius_m: f32,
    pub fatigue_buildup_rate: f32,
    pub fatigue_recovery_rate: f32,
    pub adrenaline_decay_rate: f32,
}

impl Default for ZmpConfig {
    fn default() -> Self {
        Self {
            gravity_mps2: STANDARD_GRAVITY_MPS2,
            support_margin_m: 0.16,
            step_trigger_overflow_m: 0.10,
            step_overshoot_m: 0.14,
            max_stride_radius_m: 0.90,
            fatigue_buildup_rate: 0.12,
            fatigue_recovery_rate: 0.04,
            adrenaline_decay_rate: 0.35,
        }
    }
}

/// Per-frame state passed to [`AnticipatoryZmpStepper::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZmpSupportInput {
    pub com_world: Vec3,
    pub com_velocity: Vec3,
    pub com_acceleration: Vec3,
    pub left_foot_world: Vec3,
    pub right_foot_world: Vec3,
    pub left_planted: bool,
    pub right_planted: bool,
    pub ground_y: f32,
    pub character_right_dir: Vec3,
}

impl Default for ZmpSupportInput {
    fn default() -> Self {
        Self {
            com_world: Vec3::new(0.0, 0.95, 0.0),
            com_velocity: Vec3::ZERO,
            com_acceleration: Vec3::ZERO,
            left_foot_world: Vec3::new(-0.14, 0.0, 0.0),
            right_foot_world: Vec3::new(0.14, 0.0, 0.0),
            left_planted: true,
            right_planted: true,
            ground_y: 0.0,
            character_right_dir: Vec3::X,
        }
    }
}

/// Predictive ZMP / Capture-Point stumble stepping and muscle scaling telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZmpStepperOutput {
    /// Instantaneous Capture Point `x_ic = com_xz + v_xz * sqrt(h / g)`.
    pub capture_point_xz: Vec2,
    /// Linear inverted pendulum Zero-Moment Point `x_zmp = com_xz - (h / g) * a_xz`.
    pub zmp_xz: Vec2,
    /// Overflow (`m`) of `capture_point_xz` beyond the planted-foot support polygon.
    pub support_overflow_m: f32,
    /// Predicted recovery foot placement in world space when stumbling.
    pub recovery_step_target: Option<Vec3>,
    /// Selected swing foot for recovery stepping.
    pub recovery_foot: RecoveryStepFoot,
    /// Current accumulated muscle fatigue `[0.0, 1.0]`.
    pub fatigue: f32,
    /// Current acute adrenaline surge `[0.0, 1.0]`.
    pub adrenaline: f32,
    /// Combined muscle stiffness scaling `(1 + 0.55 * adrenaline) * (1 - 0.45 * fatigue)`.
    pub muscle_stiffness_scale: f32,
}

/// Moonshot Predictive Balance controller computing Capture-Point stumble targets
/// and dynamic muscle fatigue/adrenaline stiffness scaling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnticipatoryZmpStepper {
    pub config: ZmpConfig,
    pub fatigue: f32,
    pub adrenaline: f32,
}

impl Default for AnticipatoryZmpStepper {
    fn default() -> Self {
        Self::new(ZmpConfig::default())
    }
}

impl AnticipatoryZmpStepper {
    /// Creates a rested [`AnticipatoryZmpStepper`].
    #[must_use]
    pub const fn new(config: ZmpConfig) -> Self {
        Self {
            config,
            fatigue: 0.0,
            adrenaline: 0.0,
        }
    }

    /// Computes exact Instantaneous Capture Point `x_ic = com_xz + v_xz * sqrt(h / g)`.
    #[must_use]
    pub fn compute_capture_point_xz(
        com_world: Vec3,
        com_velocity: Vec3,
        ground_y: f32,
        gravity: f32,
    ) -> Vec2 {
        let g = if gravity.is_finite() && gravity > 0.1 {
            gravity
        } else {
            STANDARD_GRAVITY_MPS2
        };
        let com = sanitize_vec3(com_world);
        let vel = sanitize_vec3(com_velocity);
        let h = if ground_y.is_finite() {
            (com.y - ground_y).max(0.20)
        } else {
            0.95
        };
        let time_const = (h / g).sqrt();
        Vec2::new(com.x, com.z) + Vec2::new(vel.x, vel.z) * time_const
    }

    /// Triggers an acute adrenaline spike (e.g. incoming hit, gunfire, sudden shove).
    pub fn trigger_adrenaline_spike(&mut self, intensity: f32) {
        if intensity.is_finite() {
            self.adrenaline = (self.adrenaline + intensity.max(0.0)).clamp(0.0, 1.0);
        }
    }

    /// Computes current muscle stiffness scaling factor from adrenaline and fatigue.
    #[must_use]
    pub fn stiffness_scale(&self) -> f32 {
        ((1.0 + 0.55 * self.adrenaline.clamp(0.0, 1.0))
            * (1.0 - 0.45 * self.fatigue.clamp(0.0, 1.0)))
        .clamp(0.35, 1.65)
    }

    /// Steps ZMP/Capture-Point prediction, stumble-step targeting, and fatigue/adrenaline dynamics.
    pub fn step(&mut self, input: ZmpSupportInput, dt: f32) -> ZmpStepperOutput {
        let safe_dt = sanitize_dt(dt);
        let g = self.config.gravity_mps2.max(0.5);
        let com = sanitize_vec3(input.com_world);
        let vel = sanitize_vec3(input.com_velocity);
        let acc = sanitize_vec3(input.com_acceleration);
        let ground_y = if input.ground_y.is_finite() {
            input.ground_y
        } else {
            0.0
        };
        let h = (com.y - ground_y).max(0.20);

        let capture_point_xz = Self::compute_capture_point_xz(com, vel, ground_y, g);
        let zmp_xz = Vec2::new(com.x, com.z) - Vec2::new(acc.x, acc.z) * (h / g);

        let l_xz = Vec2::new(input.left_foot_world.x, input.left_foot_world.z);
        let r_xz = Vec2::new(input.right_foot_world.x, input.right_foot_world.z);
        let support_center_xz = match (input.left_planted, input.right_planted) {
            (true, false) => l_xz,
            (false, true) => r_xz,
            _ => 0.5 * (l_xz + r_xz),
        };

        let dist_to_support = match (input.left_planted, input.right_planted) {
            (true, true) => point_to_segment_distance_2d(capture_point_xz, l_xz, r_xz),
            (true, false) => capture_point_xz.distance(l_xz),
            (false, true) => capture_point_xz.distance(r_xz),
            (false, false) => capture_point_xz.distance(support_center_xz) + 0.30,
        };
        let support_overflow_m =
            (dist_to_support - self.config.support_margin_m.max(0.02)).max(0.0);

        // Update adrenaline on sudden destabilization & fatigue under sustained corrective load.
        let vel_xz_mag = Vec2::new(vel.x, vel.z).length();
        let acc_xz_mag = Vec2::new(acc.x, acc.z).length();
        if support_overflow_m > self.config.step_trigger_overflow_m || acc_xz_mag > 6.0 {
            let shock = ((support_overflow_m * 1.5) + (acc_xz_mag / 20.0)).clamp(0.0, 1.0);
            self.adrenaline = self.adrenaline.max(shock).clamp(0.0, 1.0);
        } else {
            self.adrenaline =
                (self.adrenaline - self.config.adrenaline_decay_rate * safe_dt).max(0.0);
        }

        let exertion = (vel_xz_mag / 4.5 + support_overflow_m * 2.0).clamp(0.0, 1.5);
        if exertion > 0.35 {
            self.fatigue = (self.fatigue
                + self.config.fatigue_buildup_rate * (exertion - 0.35) * safe_dt)
                .clamp(0.0, 1.0);
        } else {
            self.fatigue = (self.fatigue - self.config.fatigue_recovery_rate * safe_dt).max(0.0);
        }

        let (recovery_step_target, recovery_foot) =
            if support_overflow_m > self.config.step_trigger_overflow_m {
                let cp_vec = capture_point_xz - support_center_xz;
                let cp_dist = cp_vec.length();
                let cp_dir = if cp_dist > 1e-5 {
                    cp_vec / cp_dist
                } else {
                    Vec2::new(vel.x, vel.z).normalize_or_zero()
                };

                let desired_dist = (cp_dist + self.config.step_overshoot_m)
                    .min(self.config.max_stride_radius_m.max(0.25));
                let target_xz = support_center_xz + cp_dir * desired_dist;

                let foot = match (input.left_planted, input.right_planted) {
                    (true, false) => RecoveryStepFoot::Right,
                    (false, true) => RecoveryStepFoot::Left,
                    _ => {
                        let right2 =
                            Vec2::new(input.character_right_dir.x, input.character_right_dir.z)
                                .normalize_or_zero();
                        if cp_dir.dot(right2) >= 0.0 {
                            RecoveryStepFoot::Right
                        } else {
                            RecoveryStepFoot::Left
                        }
                    }
                };

                (Some(Vec3::new(target_xz.x, ground_y, target_xz.y)), foot)
            } else {
                (None, RecoveryStepFoot::None)
            };

        ZmpStepperOutput {
            capture_point_xz,
            zmp_xz,
            support_overflow_m,
            recovery_step_target,
            recovery_foot,
            fatigue: self.fatigue,
            adrenaline: self.adrenaline,
            muscle_stiffness_scale: self.stiffness_scale(),
        }
    }
}

// ============================================================================
// 6. SdfAffordanceGrasper — Probe-Free Environmental SDF Hand/Foot Grasping
// ============================================================================

/// World signed-distance-field query interface for probe-free environmental limb grasping.
pub trait SdfWorldSample {
    /// Returns `(signed_distance_m, outward_surface_normal)` at `world_pos`.
    /// Negative distance indicates penetration inside solid geometry.
    fn sample_sdf_and_normal(&self, world_pos: Vec3) -> (f32, Vec3);
}

/// Projected world-space surface grasp/brace target for a single anatomical limb.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SdfGrabTarget {
    /// Target anatomical limb (`LeftArm`, `RightArmWeapon`, `LeftLeg`, or `RightLeg`).
    pub limb: LimbGroup,
    /// Projected contact point on the zero-isosurface (`p - d * n`).
    pub contact_point: Vec3,
    /// Unit outward surface normal at `contact_point`.
    pub surface_normal: Vec3,
    /// Urgency/blend weight in `[0.0, 1.0]` for IK / active-ragdoll reach.
    pub reach_weight: f32,
    /// Surface grasp purchase/quality in `[0.0, 1.0]`.
    pub grip_strength: f32,
}

/// Four-limb environmental SDF affordance solution returned by [`SdfAffordanceGrasper`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SdfGrabSolution {
    /// Left-hand grab/brace target (`LimbGroup::LeftArm`), if a reachable hold exists.
    pub left_hand: Option<SdfGrabTarget>,
    /// Right-hand grab/brace target (`LimbGroup::RightArmWeapon`), if a reachable hold exists.
    pub right_hand: Option<SdfGrabTarget>,
    /// Left-foot brace/plant target (`LimbGroup::LeftLeg`), if a reachable surface exists.
    pub left_foot: Option<SdfGrabTarget>,
    /// Right-foot brace/plant target (`LimbGroup::RightLeg`), if a reachable surface exists.
    pub right_foot: Option<SdfGrabTarget>,
    /// `true` only when no valid hand or foot surface affordances are within reach (open air).
    pub fallback_air_brace: bool,
}

/// Probe-free SDF hand/foot affordance grasper (`Wildbet Moonshot #3`).
///
/// Samples velocity-biased and torso-relative reach anchors directly against [`SdfWorldSample`]
/// and projects onto the nearest surface via `p - d * n` without raycasts or capsule probes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SdfAffordanceGrasper {
    /// Maximum reachable distance (metres) from `com_pos` to a projected surface contact.
    pub max_reach_m: f32,
    /// Minimum allowed upward component `normal.y` for a graspable/braceable surface.
    pub min_grip_normal_y: f32,
    /// Sampling envelope radius (metres) for candidate anchors and SDF projection trust range.
    pub search_radius_m: f32,
}

impl Default for SdfAffordanceGrasper {
    fn default() -> Self {
        Self {
            max_reach_m: 1.10,
            min_grip_normal_y: -0.25,
            search_radius_m: 1.05,
        }
    }
}

struct SdfGrabSolveContext {
    com: Vec3,
    vel: Vec3,
    speed: f32,
    vel_dir: Vec3,
    vel_alpha: f32,
    vel_side: Vec3,
    torso_right: Vec3,
    torso_up: Vec3,
    torso_fwd: Vec3,
    max_reach: f32,
    search_radius: f32,
    min_ny: f32,
    r_eff: f32,
    vel_lead: f32,
    anat_scale: f32,
}

impl SdfAffordanceGrasper {
    /// Creates an [`SdfAffordanceGrasper`] with explicit reach, normal, and search thresholds.
    #[must_use]
    pub const fn new(max_reach_m: f32, min_grip_normal_y: f32, search_radius_m: f32) -> Self {
        Self {
            max_reach_m,
            min_grip_normal_y,
            search_radius_m,
        }
    }

    /// Samples velocity-biased and lateral/vertical reach anchors against `sdf` and projects
    /// onto graspable surfaces within `max_reach_m` without raycast probes.
    #[must_use]
    pub fn solve_affordance_grabs(
        &self,
        com_pos: Vec3,
        com_vel: Vec3,
        torso_rot: Quat,
        sdf: &dyn SdfWorldSample,
    ) -> SdfGrabSolution {
        if !self.max_reach_m.is_finite()
            || self.max_reach_m <= 0.0
            || !self.search_radius_m.is_finite()
            || self.search_radius_m <= 0.0
        {
            return SdfGrabSolution {
                fallback_air_brace: true,
                ..SdfGrabSolution::default()
            };
        }

        let com = sanitize_vec3(com_pos);
        let vel = sanitize_vec3(com_vel);
        let rot = if torso_rot.is_finite() && torso_rot.length_squared() > 1e-8 {
            torso_rot.normalize()
        } else {
            Quat::IDENTITY
        };

        let torso_right = rot * Vec3::X;
        let torso_up = rot * Vec3::Y;
        let torso_fwd = rot * Vec3::Z;

        let speed = vel.length();
        let vel_dir = if speed > 1e-3 { vel / speed } else { torso_fwd };
        let vel_alpha = (speed / 4.0).clamp(0.0, 1.0);
        let vel_side = {
            let proj = torso_right - vel_dir * torso_right.dot(vel_dir);
            if proj.length_squared() > 1e-4 {
                proj.normalize()
            } else {
                // Purely lateral motion along torso_right: separate left/right hands along torso_fwd.
                torso_fwd
            }
        };

        let max_reach = self.max_reach_m.max(0.05);
        let search_radius = self.search_radius_m.max(0.05);
        let min_ny = if self.min_grip_normal_y.is_finite() {
            self.min_grip_normal_y.clamp(-1.0, 1.0)
        } else {
            -0.25
        };

        let ctx = SdfGrabSolveContext {
            com,
            vel,
            speed,
            vel_dir,
            vel_alpha,
            vel_side,
            torso_right,
            torso_up,
            torso_fwd,
            max_reach,
            search_radius,
            min_ny,
            r_eff: search_radius.min(max_reach),
            vel_lead: 0.45 + 0.38 * vel_alpha,
            anat_scale: (max_reach / 1.0).clamp(0.3, 1.2),
        };

        let left_hand = self.solve_hand(&ctx, LimbGroup::LeftArm, -1.0, sdf);
        let right_hand = self.solve_hand(&ctx, LimbGroup::RightArmWeapon, 1.0, sdf);
        let left_foot = self.solve_foot(&ctx, LimbGroup::LeftLeg, -1.0, sdf);
        let right_foot = self.solve_foot(&ctx, LimbGroup::RightLeg, 1.0, sdf);

        let fallback_air_brace = left_hand.is_none()
            && right_hand.is_none()
            && left_foot.is_none()
            && right_foot.is_none();

        SdfGrabSolution {
            left_hand,
            right_hand,
            left_foot,
            right_foot,
            fallback_air_brace,
        }
    }

    fn solve_hand(
        &self,
        ctx: &SdfGrabSolveContext,
        limb: LimbGroup,
        side: f32,
        sdf: &dyn SdfWorldSample,
    ) -> Option<SdfGrabTarget> {
        let r_eff = ctx.r_eff;
        let shoulder = ctx.com
            + ctx.torso_right * (side * 0.19 * ctx.anat_scale)
            + ctx.torso_up * (0.38 * ctx.anat_scale);
        let candidates = [
            // Forward chest & close wall/rail reach
            ctx.com
                + ctx.torso_right * (side * 0.28 * r_eff)
                + ctx.torso_up * (0.22 * r_eff)
                + ctx.torso_fwd * (0.68 * r_eff),
            ctx.com
                + ctx.torso_right * (side * 0.24 * r_eff)
                + ctx.torso_up * (0.16 * r_eff)
                + ctx.torso_fwd * (0.40 * r_eff),
            // High forward rail/ledge catch
            ctx.com
                + ctx.torso_right * (side * 0.25 * r_eff)
                + ctx.torso_up * (0.50 * r_eff)
                + ctx.torso_fwd * (0.58 * r_eff),
            // Forward-down car hood / waist-rail brace
            ctx.com + ctx.torso_right * (side * 0.28 * r_eff) - ctx.torso_up * (0.14 * r_eff)
                + ctx.torso_fwd * (0.64 * r_eff),
            // Lateral wall catches (far & close)
            ctx.com
                + ctx.torso_right * (side * 0.72 * r_eff)
                + ctx.torso_up * (0.24 * r_eff)
                + ctx.torso_fwd * (0.18 * r_eff),
            ctx.com
                + ctx.torso_right * (side * 0.38 * r_eff)
                + ctx.torso_up * (0.18 * r_eff)
                + ctx.torso_fwd * (0.10 * r_eff),
            // Lateral low rail/hood brace
            ctx.com + ctx.torso_right * (side * 0.62 * r_eff) - ctx.torso_up * (0.18 * r_eff)
                + ctx.torso_fwd * (0.30 * r_eff),
            // Velocity-biased catches & downward hood dive brace
            ctx.com
                + ctx.vel_dir * (ctx.vel_lead * r_eff)
                + ctx.vel_side * (side * 0.24 * r_eff)
                + ctx.torso_up * (0.20 * r_eff),
            ctx.com + ctx.vel_dir * (0.72 * r_eff) + ctx.vel_side * (side * 0.22 * r_eff),
            ctx.com + ctx.vel_dir * (0.62 * r_eff) + ctx.vel_side * (side * 0.26 * r_eff)
                - ctx.torso_up * (0.22 * r_eff),
        ];

        Self::select_best_candidate(ctx, limb, side, true, shoulder, &candidates, sdf)
    }

    fn solve_foot(
        &self,
        ctx: &SdfGrabSolveContext,
        limb: LimbGroup,
        side: f32,
        sdf: &dyn SdfWorldSample,
    ) -> Option<SdfGrabTarget> {
        let r_eff = ctx.r_eff;
        let hip = ctx.com + ctx.torso_right * (side * 0.12 * ctx.anat_scale)
            - ctx.torso_up * (0.06 * ctx.anat_scale);
        let candidates = [
            // Direct ground stance plant
            ctx.com + ctx.torso_right * (side * 0.15 * r_eff) - ctx.torso_up * (0.82 * r_eff),
            // Forward stride / hood plant
            ctx.com + ctx.torso_right * (side * 0.16 * r_eff) - ctx.torso_up * (0.68 * r_eff)
                + ctx.torso_fwd * (0.42 * r_eff),
            // Tucked forward wall / bumper / hood brace
            ctx.com + ctx.torso_right * (side * 0.18 * r_eff) - ctx.torso_up * (0.36 * r_eff)
                + ctx.torso_fwd * (0.60 * r_eff),
            // Close wall/bumper brace
            ctx.com + ctx.torso_right * (side * 0.15 * r_eff) - ctx.torso_up * (0.30 * r_eff)
                + ctx.torso_fwd * (0.32 * r_eff),
            // Lateral stumble / side-wall foot brace
            ctx.com + ctx.torso_right * (side * 0.52 * r_eff) - ctx.torso_up * (0.55 * r_eff)
                + ctx.torso_fwd * (0.14 * r_eff),
            // Velocity-biased landing / hood brace
            ctx.com + ctx.vel_dir * (0.55 * r_eff) + ctx.vel_side * (side * 0.16 * r_eff)
                - ctx.torso_up * (0.64 * r_eff),
            ctx.com + ctx.vel_dir * (0.65 * r_eff) + ctx.vel_side * (side * 0.18 * r_eff)
                - ctx.torso_up * (0.28 * r_eff),
            // Backward recovery plant
            ctx.com + ctx.torso_right * (side * 0.16 * r_eff)
                - ctx.torso_up * (0.72 * r_eff)
                - ctx.torso_fwd * (0.38 * r_eff),
        ];

        Self::select_best_candidate(ctx, limb, side, false, hip, &candidates, sdf)
    }

    fn select_best_candidate(
        ctx: &SdfGrabSolveContext,
        limb: LimbGroup,
        side: f32,
        is_hand: bool,
        limb_root: Vec3,
        candidates: &[Vec3],
        sdf: &dyn SdfWorldSample,
    ) -> Option<SdfGrabTarget> {
        let mut best_score = f32::NEG_INFINITY;
        let mut best_target: Option<SdfGrabTarget> = None;

        for &sample_pos in candidates {
            let (d_raw, n_raw) = sdf.sample_sdf_and_normal(sample_pos);
            if !d_raw.is_finite() || !n_raw.is_finite() || d_raw.abs() > ctx.search_radius {
                continue;
            }
            let n_len2 = n_raw.length_squared();
            if n_len2 <= 1e-10 {
                continue;
            }
            let n = n_raw / n_len2.sqrt();

            // Verify valid graspable normal upwardness.
            if n.y + 1e-5 < ctx.min_ny {
                continue;
            }

            let contact_point = sample_pos - d_raw * n;
            if !contact_point.is_finite() {
                continue;
            }

            let rel = contact_point - ctx.com;
            let dist = rel.length();
            if dist > ctx.max_reach {
                continue;
            }

            // Prevent grabbing the occluded far face of thin walls/railings while still permitting
            // downward-facing grabs on tops of waist/chest railings and car hoods.
            let root_clearance = n.dot(limb_root - contact_point);
            let com_clearance = n.dot(ctx.com - contact_point);
            let min_root_clearance = if n.y > 0.35 { -0.18 } else { -0.02 };
            if com_clearance < -0.05 && root_clearance < min_root_clearance {
                continue;
            }

            let local_x = rel.dot(ctx.torso_right);
            let local_y = rel.dot(ctx.torso_up);
            let dir = if dist > 1e-5 { rel / dist } else { n };

            // Keep feet at or below pelvis/COM height so legs do not grab chest-level handrails.
            if !is_hand && local_y > 0.02 * ctx.max_reach {
                continue;
            }

            // Prevent awkward stationary cross-body reaches through the torso; permit cross-chest
            // braces only when momentum carries the body into that surface.
            let side_signed = local_x * side;
            let cross_limit = if ctx.speed >= 0.4 && ctx.vel_dir.dot(dir) > 0.35 {
                -0.80 * ctx.max_reach
            } else {
                -0.28 * ctx.max_reach
            };
            if side_signed < cross_limit {
                continue;
            }

            let dist_ratio = (dist / ctx.max_reach).clamp(0.0, 1.0);
            let proximity = 1.0 - 0.35 * dist_ratio;
            let vel_align = ctx.vel_alpha
                * (0.45 * dir.dot(ctx.vel_dir).max(0.0) + 0.35 * (-n).dot(ctx.vel_dir).max(0.0));
            let side_norm = (side_signed / ctx.max_reach).clamp(-1.0, 1.0);
            let side_score = 0.30 * side_norm.max(0.0) - 0.45 * (-side_norm).max(0.0);

            let band_score = if is_hand {
                if (-0.30 * ctx.max_reach..=0.68 * ctx.max_reach).contains(&local_y) {
                    0.35
                } else {
                    0.0
                }
            } else if local_y <= -0.15 * ctx.max_reach {
                0.35
            } else {
                0.0
            };

            let ny_span = (1.0 - ctx.min_ny).max(0.1);
            let normal_quality = ((n.y - ctx.min_ny) / ny_span).clamp(0.0, 1.0);
            let score = proximity + vel_align + side_score + band_score + 0.25 * normal_quality;

            if score > best_score {
                best_score = score;
                let approach_speed = ctx.vel.dot(dir).max(0.0);
                let vel_urgency = (approach_speed / 5.0).clamp(0.0, 1.0);
                let reach_weight = (0.55 * (1.0 - 0.55 * dist_ratio)
                    + 0.45 * (0.35 + 0.65 * vel_urgency))
                    .clamp(0.15, 1.0);
                let normal_factor = 0.45 + 0.55 * normal_quality;
                let reach_margin = (1.0 - 0.50 * dist_ratio).clamp(0.35, 1.0);
                let grip_strength = (normal_factor * reach_margin).clamp(0.15, 1.0);

                best_target = Some(SdfGrabTarget {
                    limb,
                    contact_point,
                    surface_normal: n,
                    reach_weight,
                    grip_strength,
                });
            }
        }

        best_target
    }
}

// ============================================================================
// 7. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona_anim_rig::{AnimLodTier, UnifiedAnimRigPipeline};

    #[test]
    fn full_body_pga_inertializer_c1_velocity_continuity_and_zero_pop() {
        let joint_count = HUMANOID_RIG_BONE_COUNT;
        let dt = 1.0 / 60.0;
        let duration = 0.30;

        let v_lin = Vec3::new(2.4, -0.6, 1.5);
        let w_ang = Vec3::new(0.4, 3.2, -0.9);
        let q_base = Quat::from_euler(bevy_math::EulerRot::XYZ, 0.7, -0.4, 0.25).normalize();
        let dq_step = Quat::from_scaled_axis(w_ang * dt);

        let mut prev_prev = Vec::with_capacity(joint_count);
        let mut prev = Vec::with_capacity(joint_count);
        let mut target = Vec::with_capacity(joint_count);

        for j in 0..joint_count {
            let scale = 1.0 + 0.05 * (j as f32);
            let p_pp = Vec3::new(0.1 * (j as f32), 0.9, -0.2);
            let p_p = p_pp + v_lin * scale * dt;
            let q_pp = q_base;
            let q_p = (dq_step * q_pp).normalize();

            prev_prev.push(PgaMotor3D::from_pos_quat(p_pp, q_pp));
            prev.push(PgaMotor3D::from_pos_quat(p_p, q_p));

            // Abruptly distant target pose (combat cancel / hit switch) > 1.2 m & > 90 deg away!
            let p_tgt = p_p + Vec3::new(-1.3, 0.8, 1.1);
            let q_tgt = Quat::from_axis_angle(Vec3::new(0.2, 0.9, -0.4).normalize(), 1.85);
            target.push(PgaMotor3D::from_pos_quat(p_tgt, q_tgt));
        }

        let mut inert = FullBodyPgaInertializer::new(joint_count);
        inert.trigger_transition(&prev, &prev_prev, &target, dt, duration);

        // t = 0 probe matches prev_pose identically (zero instantaneous jump).
        let mut out_t0 = vec![PgaMotor3D::IDENTITY; joint_count];
        inert.evaluate_into(&target, 0.0, &mut out_t0);
        for j in 0..joint_count {
            let (p0, q0) = out_t0[j].to_pos_quat();
            let (pp, qp) = prev[j].to_pos_quat();
            assert!(p0.distance(pp) < 1e-5, "joint {j} jumped at t=0");
            assert!(q0.dot(qp).abs() > 1.0 - 1e-5, "joint {j} rot jumped at t=0");
        }

        // Frame 0 step (`t = dt`): verify exact C1 linear & angular velocity continuity across boundary!
        let mut out_f0 = vec![PgaMotor3D::IDENTITY; joint_count];
        inert.evaluate_into(&target, dt, &mut out_f0);
        for j in 0..joint_count {
            let (p0, q0) = out_f0[j].to_pos_quat();
            let (pp, qp) = prev[j].to_pos_quat();
            let (ppp, qpp) = prev_prev[j].to_pos_quat();

            let v_before = (pp - ppp) / dt;
            let v_after = (p0 - pp) / dt;
            assert!(
                v_after.distance(v_before) < 0.25,
                "joint {j} C1 linear velocity jump: before={v_before:?}, after={v_after:?}"
            );

            let w_before = pga_rotation_delta_vec3(qp, qpp) / dt;
            let w_after = pga_rotation_delta_vec3(q0, qp) / dt;
            assert!(
                w_after.distance(w_before) < 0.35,
                "joint {j} C1 angular velocity jump: before={w_before:?}, after={w_after:?}"
            );
        }

        // Advance past duration: converges cleanly to exact target pose on the Study manifold.
        let mut out_final = vec![PgaMotor3D::IDENTITY; joint_count];
        for _ in 0..24 {
            inert.evaluate_into(&target, dt, &mut out_final);
        }
        assert!(!inert.is_active());
        for j in 0..joint_count {
            let (pf, qf) = out_final[j].to_pos_quat();
            let (pt, qt) = target[j].to_pos_quat();
            assert!(pf.distance(pt) < 1e-5);
            assert!(qf.dot(qt).abs() > 1.0 - 1e-5);
            assert!(out_final[j].study_residual().abs() < 1e-5);
        }
    }

    #[test]
    fn airborne_jump_land_compression_scales_and_triggers_tuck_and_roll() {
        let dt = 1.0 / 60.0;

        // 1. Measure landing compression across increasing impact speeds (2.0, 3.5, 5.0 m/s).
        let mut peak_drops = Vec::new();
        let mut peak_knees = Vec::new();
        let mut peak_spines = Vec::new();

        for &impact_v in &[2.0_f32, 3.5, 5.0] {
            let mut ctrl = AirborneJumpLandController::default();
            // Airborne descending frame -> time_to_impact lookahead active
            let air = ctrl.step(
                AirborneStateInput {
                    is_grounded: false,
                    jump_requested: false,
                    velocity: Vec3::new(0.0, -impact_v, 0.0),
                    ground_distance_m: 1.2,
                    ..AirborneStateInput::default()
                },
                dt,
            );
            assert_eq!(air.phase, AirbornePhase::Descending);
            assert!(air.time_to_impact_s.is_some_and(|t| t > 0.0 && t < 1.0));

            // Touchdown!
            let mut max_drop = 0.0_f32;
            let mut max_knee = 0.0_f32;
            let mut max_spine = 0.0_f32;
            for _ in 0..10 {
                let land = ctrl.step(
                    AirborneStateInput {
                        is_grounded: true,
                        velocity: Vec3::new(0.0, -impact_v, 0.0),
                        ground_distance_m: 0.0,
                        ..AirborneStateInput::default()
                    },
                    dt,
                );
                assert_eq!(land.phase, AirbornePhase::LandingAbsorb);
                max_drop = max_drop.max(land.pelvis_drop_m);
                max_knee = max_knee.max(land.knee_flex_rad);
                max_spine = max_spine.max(land.spine_pitch_rad);
            }
            peak_drops.push(max_drop);
            peak_knees.push(max_knee);
            peak_spines.push(max_spine);
        }

        assert!(peak_drops[0] < peak_drops[1] && peak_drops[1] < peak_drops[2]);
        assert!(peak_knees[0] < peak_knees[1] && peak_knees[1] < peak_knees[2]);
        assert!(peak_spines[0] < peak_spines[1] && peak_spines[1] < peak_spines[2]);

        // 2. High horizontal + vertical impact exceeds foot-plant friction -> automatic TuckAndRoll!
        let mut roll_ctrl = AirborneJumpLandController::default();
        let _ = roll_ctrl.step(
            AirborneStateInput {
                is_grounded: false,
                velocity: Vec3::new(0.0, -6.2, 5.8),
                ground_distance_m: 0.5,
                ..AirborneStateInput::default()
            },
            dt,
        );
        let rolled = roll_ctrl.step(
            AirborneStateInput {
                is_grounded: true,
                velocity: Vec3::new(0.0, -6.2, 5.8),
                ground_distance_m: 0.0,
                surface_friction_scale: 1.0,
                ..AirborneStateInput::default()
            },
            dt,
        );
        assert_eq!(rolled.phase, AirbornePhase::TuckAndRoll);
        let mid_roll = roll_ctrl.step(AirborneStateInput::default(), 0.25);
        assert_eq!(mid_roll.phase, AirbornePhase::TuckAndRoll);
        assert!(mid_roll.roll_angle_rad > 1.0 && mid_roll.tuck_factor > 0.5);
    }

    #[test]
    fn vehicle_impact_reflex_bumper_hit_hood_slide_brace_and_adaptive_standup() {
        let mut reflex = VehicleImpactReflex::default();
        let dt = 1.0 / 60.0;

        // 1. Pre-impact anticipation stiffening when incoming vehicle is detected.
        let mut ant = VehicleImpactOutput::default();
        for _ in 0..20 {
            ant = reflex.update_anticipation(
                IncomingVehicleSensor {
                    detected: true,
                    time_to_collision_s: 0.20,
                    approach_speed_mps: 14.0,
                    incoming_direction: Vec3::Z,
                },
                dt,
            );
        }
        assert_eq!(ant.phase, VehicleReflexPhase::Anticipating);
        assert!(ant.anticipation_tense > 0.5);
        assert!(ant.muscle_stiffness_scale > 1.3);

        // 2. Low bumper hit (0.45 m) sweeps legs out + pitches torso toward hood + triggers BraceForImpact.
        let impact_out = reflex.trigger_impact(VehicleImpactInput {
            bumper_height_m: 0.45,
            vehicle_velocity: Vec3::new(0.0, 0.0, 15.0),
            vehicle_mass_kg: 1500.0,
            hit_point_world: Vec3::new(0.0, 0.45, 0.0),
            hit_normal: Vec3::new(0.0, 0.0, -1.0),
        });
        assert_eq!(impact_out.phase, VehicleReflexPhase::BraceForImpact);
        assert!(impact_out.leg_sweep_torque.length() > 50.0);
        assert!(impact_out.hip_whip_torque.length() > 50.0);
        assert!(impact_out.torso_pitch_toward_hood_rad > 0.4);
        assert!(impact_out.brace_alpha > 0.9);
        assert!(impact_out.chin_tuck_rad > 0.3);
        let (_, l_arm_rot) = impact_out.left_arm_shield_motor.to_pos_quat();
        assert!(l_arm_rot.angle_between(Quat::IDENTITY) > 0.8);

        // 3. Hood contact engages Coulomb hood-slide friction opposing relative velocity.
        let hood_out = reflex.step(
            VehicleReflexStepInput {
                character_vel: Vec3::new(0.0, 0.0, 2.0),
                vehicle_vel: Vec3::new(0.0, 0.0, 14.0),
                hood_normal: Vec3::new(0.0, 0.95, -0.31).normalize(),
                in_hood_contact: true,
                is_grounded: false,
                torso_forward: Vec3::new(0.0, 0.7, 0.7).normalize(),
                ..VehicleReflexStepInput::default()
            },
            dt,
        );
        assert_eq!(hood_out.phase, VehicleReflexPhase::HoodSlide);
        assert!(hood_out.hood_slide_friction_force.z > 10.0);

        // 4. AdaptiveStandUp detects Supine vs Prone and drives progressive recovery.
        reflex.begin_adaptive_standup(Vec3::new(0.0, 0.8, 0.6).normalize()); // Chest facing up -> Supine
        let supine_push = reflex.step(
            VehicleReflexStepInput {
                is_grounded: true,
                torso_forward: Vec3::new(0.0, 0.8, 0.6).normalize(),
                com_pos: Vec3::new(0.0, 0.45, 0.0),
                com_vel: Vec3::new(0.2, 0.0, 0.3),
                ..VehicleReflexStepInput::default()
            },
            0.10,
        );
        assert_eq!(
            supine_push.body_orientation,
            GroundedBodyOrientation::Supine
        );
        assert_eq!(
            supine_push.phase,
            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::PushUp)
        );

        let kneel_out = reflex.step(
            VehicleReflexStepInput {
                is_grounded: true,
                torso_forward: Vec3::new(0.0, -0.5, 0.86).normalize(),
                com_pos: Vec3::new(0.0, 0.65, 0.0),
                com_vel: Vec3::new(0.1, 0.0, 0.4),
                ..VehicleReflexStepInput::default()
            },
            0.45,
        );
        assert_eq!(kneel_out.body_orientation, GroundedBodyOrientation::Prone);
        assert_eq!(
            kneel_out.phase,
            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::Kneel)
        );

        let rise_out = reflex.step(
            VehicleReflexStepInput {
                is_grounded: true,
                torso_forward: Vec3::Z,
                com_pos: Vec3::new(0.0, 0.90, 0.0),
                com_vel: Vec3::new(0.0, 0.0, 0.5),
                ..VehicleReflexStepInput::default()
            },
            0.35,
        );
        assert_eq!(
            rise_out.phase,
            VehicleReflexPhase::AdaptiveStandUp(AdaptiveStandUpPhase::CapturePointRise)
        );
        assert!(rise_out.standup_capture_target_xz.y > 0.05);

        // 5. High SUV bumper (1.20 m) produces far less leg sweep and reverses hip whip sign vs low sedan bumper.
        let mut high_reflex = VehicleImpactReflex::default();
        let high_hit = high_reflex.trigger_impact(VehicleImpactInput {
            bumper_height_m: 1.20,
            vehicle_velocity: Vec3::new(0.0, 0.0, 15.0),
            vehicle_mass_kg: 2200.0,
            hit_point_world: Vec3::new(0.0, 1.20, 0.0),
            hit_normal: Vec3::new(0.0, 0.0, -1.0),
        });
        assert!(high_hit.leg_sweep_torque.length() < impact_out.leg_sweep_torque.length() * 0.1);
        assert!(high_hit.torso_pitch_toward_hood_rad < 0.0);
    }

    #[test]
    fn spring_hermite_curve_and_airborne_windmill_stabilization() {
        let mut inert = FullBodyPgaInertializer::with_curve(
            2,
            InertialDecayCurve::CriticallyDampedSpringHermite { omega_scale: 4.0 },
        );
        let dt = 1.0 / 60.0;
        let prev_prev = [
            PgaMotor3D::IDENTITY,
            PgaMotor3D::from_translation(Vec3::X * 0.2),
        ];
        let prev = [
            PgaMotor3D::from_translation(Vec3::Z * 0.04),
            PgaMotor3D::from_translation(Vec3::X * 0.24),
        ];
        let target = [PgaMotor3D::IDENTITY; 2];

        inert.trigger_transition(&prev, &prev_prev, &target, dt, 0.25);
        let mut out = [PgaMotor3D::IDENTITY; 2];
        for _ in 0..20 {
            inert.evaluate_into(&target, dt, &mut out);
        }
        assert!(!inert.is_active());
        assert!(out[0].transform_point(Vec3::ZERO).length() < 1e-5);

        let mut air = AirborneJumpLandController::default();
        let up = air.step(
            AirborneStateInput {
                is_grounded: false,
                velocity: Vec3::new(0.0, 4.5, 0.0),
                ground_distance_m: 1.0,
                body_pitch_rad: 0.4,
                ..AirborneStateInput::default()
            },
            dt,
        );
        assert_eq!(up.phase, AirbornePhase::Ascending);
        assert!(up.air_pitch_correction_rad < -0.1);

        let apex = air.step(
            AirborneStateInput {
                is_grounded: false,
                velocity: Vec3::new(0.0, 0.2, 0.0),
                ground_distance_m: 2.0,
                body_pitch_rad: 0.4,
                ..AirborneStateInput::default()
            },
            dt,
        );
        assert_eq!(apex.phase, AirbornePhase::ApexHang);
        assert!((apex.left_arm_windmill_rad + apex.right_arm_windmill_rad).abs() < 1e-4);
    }

    #[test]
    fn combat_partial_physics_blender_preserves_lower_stride_while_upper_flinches() {
        let mut blender = CombatPartialPhysicsBlender::humanoid16();
        let dt = 1.0 / 60.0;

        // Distinct PoseSearch kinematic locomotion stride on lower body + ready stance on upper body.
        let mut kinematic = [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT];
        kinematic[10] = PgaMotor3D::from_axis_angle(Vec3::X, 0.62); // LeftThigh
        kinematic[11] = PgaMotor3D::from_axis_angle(Vec3::X, 0.78); // LeftShin
        kinematic[13] = PgaMotor3D::from_axis_angle(Vec3::X, -0.44); // RightThigh
        kinematic[14] = PgaMotor3D::from_axis_angle(Vec3::X, 0.25); // RightShin

        let mut physics = [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT];
        physics[10] = PgaMotor3D::from_axis_angle(Vec3::X, -0.9);
        physics[13] = PgaMotor3D::from_axis_angle(Vec3::X, 0.9);

        // Directional bullet/sword hit on RightArmWeapon!
        blender.apply_directional_hit(DirectionalCombatImpulse {
            hit_limb: LimbGroup::RightArmWeapon,
            impulse_world: Vec3::new(-18.0, 2.0, 28.0),
            hit_offset_from_joint: Vec3::new(0.0, 0.22, 0.0),
            hit_compliance_boost: 0.65,
        });

        let mut out = [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT];
        for _ in 0..3 {
            blender.blend_kinematic_and_physics(&kinematic, &physics, dt, &mut out);
        }

        // Lower-body PoseSearch stride (LeftThigh..RightFoot: 10..=15) is 100% preserved!
        for j in 10..HUMANOID_RIG_BONE_COUNT {
            let (_, q_out) = out[j].to_pos_quat();
            let (_, q_kin) = kinematic[j].to_pos_quat();
            assert!(
                q_out.dot(q_kin).abs() > 1.0 - 1e-5,
                "lower body bone {j} deviated from PoseSearch stride"
            );
        }

        // Upper-body RightUpperArm (7) & Spine/Chest (1..=2) flinched away from kinematic!
        let (_, q_arm_out) = out[7].to_pos_quat();
        let (_, q_arm_kin) = kinematic[7].to_pos_quat();
        assert!(q_arm_out.angle_between(q_arm_kin) > 0.12);

        let (_, q_chest_out) = out[2].to_pos_quat();
        let (_, q_chest_kin) = kinematic[2].to_pos_quat();
        assert!(q_chest_out.angle_between(q_chest_kin) > 0.03);
    }

    #[test]
    fn anticipatory_zmp_stepper_places_recovery_foot_along_capture_point_vector() {
        let mut stepper = AnticipatoryZmpStepper::default();
        let dt = 1.0 / 60.0;

        // Character shoved diagonally forward-right (+X, +Z).
        let input = ZmpSupportInput {
            com_world: Vec3::new(0.0, 0.95, 0.0),
            com_velocity: Vec3::new(1.8, 0.0, 1.2),
            com_acceleration: Vec3::new(8.5, 0.0, 5.0),
            left_foot_world: Vec3::new(-0.14, 0.0, 0.0),
            right_foot_world: Vec3::new(0.14, 0.0, 0.0),
            left_planted: true,
            right_planted: true,
            ground_y: 0.0,
            character_right_dir: Vec3::X,
        };

        let out = stepper.step(input, dt);
        let expected_cp = Vec2::new(1.8, 1.2) * (0.95_f32 / STANDARD_GRAVITY_MPS2).sqrt();
        assert!(out.capture_point_xz.distance(expected_cp) < 1e-4);

        let target = out
            .recovery_step_target
            .expect("push beyond support polygon must trigger stumble-step target");
        assert_eq!(out.recovery_foot, RecoveryStepFoot::Right);

        let step_dir = Vec2::new(target.x, target.z).normalize();
        let cp_dir = out.capture_point_xz.normalize();
        assert!(
            step_dir.dot(cp_dir) > 0.99,
            "recovery foot must lie along capture-point vector: step={step_dir:?}, cp={cp_dir:?}"
        );
        assert!(out.adrenaline > 0.5);
        assert!(out.muscle_stiffness_scale > 1.2);

        // Sustained exertion accumulates fatigue while calming down drops adrenaline.
        for _ in 0..180 {
            let _ = stepper.step(
                ZmpSupportInput {
                    com_velocity: Vec3::new(4.2, 0.0, 0.0),
                    ..ZmpSupportInput::default()
                },
                dt,
            );
        }
        assert!(stepper.fatigue > 0.1);
    }

    #[test]
    fn unified_anim_rig_pipeline_integrates_inertializer_and_partial_combat_blend() {
        let mut pipe = UnifiedAnimRigPipeline::new();
        let hero =
            pipe.add_humanoid_actor(1, AnimLodTier::HeroLod0, Vec3::ZERO, Quat::IDENTITY, false);
        pipe.set_actor_motion(
            hero,
            Vec3::new(0.0, 0.0, 2.5),
            Vec3::new(0.0, 0.0, 2.5),
            0.0,
        );

        let dt = 1.0 / 60.0;
        let _ = pipe.step(dt);
        let _ = pipe.step(dt);

        let mut inert = FullBodyPgaInertializer::new(HUMANOID_RIG_BONE_COUNT);
        let mut blender = CombatPartialPhysicsBlender::humanoid16();
        blender.apply_directional_hit(DirectionalCombatImpulse::default());

        let target = [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT];
        pipe.trigger_actor_inertial_transition(hero, &mut inert, &target, dt, 0.25);
        pipe.apply_actor_inertializer(hero, &mut inert, &target, dt);

        let physics_pose = [PgaMotor3D::from_axis_angle(Vec3::X, 0.5); HUMANOID_RIG_BONE_COUNT];
        pipe.apply_actor_partial_physics_blend(hero, &mut blender, &physics_pose, dt);

        for m in pipe.actor_world_joints(hero) {
            assert!(m.study_residual().abs() < 1e-4);
        }
    }

    struct MockWallSdf {
        axis: Vec3,
        offset: f32,
        outward_normal: Vec3,
    }

    impl SdfWorldSample for MockWallSdf {
        fn sample_sdf_and_normal(&self, world_pos: Vec3) -> (f32, Vec3) {
            // Half-space where wall surface lies at dot(p, axis) == offset; outward_normal = -axis.
            let signed_dist = self.offset - world_pos.dot(self.axis);
            (signed_dist, self.outward_normal)
        }
    }

    struct MockRailingSdf {
        y: f32,
        z: f32,
        half_len_x: f32,
        radius: f32,
        include_floor: bool,
    }

    impl SdfWorldSample for MockRailingSdf {
        fn sample_sdf_and_normal(&self, world_pos: Vec3) -> (f32, Vec3) {
            let clamped_x = world_pos.x.clamp(-self.half_len_x, self.half_len_x);
            let center = Vec3::new(clamped_x, self.y, self.z);
            let delta = world_pos - center;
            let len = delta.length();
            let rail_d = len - self.radius;
            let rail_n = if len > 1e-6 { delta / len } else { Vec3::Y };

            if self.include_floor && world_pos.y < rail_d {
                (world_pos.y, Vec3::Y)
            } else {
                (rail_d, rail_n)
            }
        }
    }

    struct MockCarHoodSdf {
        min_x: f32,
        max_x: f32,
        min_z: f32,
        max_z: f32,
        base_y: f32,
        slope_z: f32,
    }

    impl SdfWorldSample for MockCarHoodSdf {
        fn sample_sdf_and_normal(&self, world_pos: Vec3) -> (f32, Vec3) {
            let n = Vec3::new(0.0, 1.0, self.slope_z).normalize();
            let hood_y_at_z = self.base_y - self.slope_z * (world_pos.z - self.min_z);
            let qx = world_pos.x.clamp(self.min_x, self.max_x);
            let qz = world_pos.z.clamp(self.min_z, self.max_z);
            if world_pos.x >= self.min_x
                && world_pos.x <= self.max_x
                && world_pos.z >= self.min_z
                && world_pos.z <= self.max_z
            {
                let d = (world_pos.y - hood_y_at_z) * n.y;
                (d, n)
            } else {
                let edge_y = self.base_y - self.slope_z * (qz - self.min_z);
                let edge_pt = Vec3::new(qx, edge_y, qz);
                let delta = world_pos - edge_pt;
                let dist = delta.length();
                let edge_n = if dist > 1e-6 { delta / dist } else { n };
                (dist, edge_n)
            }
        }
    }

    struct MockOpenAirSdf {
        distance_m: f32,
    }

    impl SdfWorldSample for MockOpenAirSdf {
        fn sample_sdf_and_normal(&self, _world_pos: Vec3) -> (f32, Vec3) {
            (self.distance_m, Vec3::Y)
        }
    }

    #[test]
    fn sdf_affordance_grasper_wall_catch_projects_within_max_reach() {
        let grasper = SdfAffordanceGrasper::default();
        let com_pos = Vec3::new(0.0, 1.0, 0.0);
        let front_wall = MockWallSdf {
            axis: Vec3::Z,
            offset: 0.72,
            outward_normal: -Vec3::Z,
        };

        let sol = grasper.solve_affordance_grabs(
            com_pos,
            Vec3::new(0.0, -0.4, 3.2),
            Quat::IDENTITY,
            &front_wall,
        );
        assert!(!sol.fallback_air_brace);
        let lh = sol.left_hand.expect("left hand should catch front wall");
        let rh = sol.right_hand.expect("right hand should catch front wall");
        assert_eq!(lh.limb, LimbGroup::LeftArm);
        assert_eq!(rh.limb, LimbGroup::RightArmWeapon);

        for target in [lh, rh] {
            assert!((target.contact_point.z - 0.72).abs() < 1e-4);
            assert!(target.surface_normal.distance(-Vec3::Z) < 1e-4);
            assert!(target.contact_point.distance(com_pos) <= grasper.max_reach_m + 1e-4);
            assert!(target.reach_weight > 0.5 && target.grip_strength > 0.3);
        }
        assert!(lh.contact_point.x < 0.0 && rh.contact_point.x > 0.0);

        // Tucked feet also brace onto the wall within max_reach_m.
        let lf = sol.left_foot.expect("left foot should brace against wall");
        let rf = sol
            .right_foot
            .expect("right foot should brace against wall");
        assert_eq!(lf.limb, LimbGroup::LeftLeg);
        assert_eq!(rf.limb, LimbGroup::RightLeg);
        assert!(lf.contact_point.distance(com_pos) <= grasper.max_reach_m + 1e-4);
        assert!(rf.contact_point.distance(com_pos) <= grasper.max_reach_m + 1e-4);

        // Side wall beyond max_reach_m triggers fallback_air_brace.
        let far_wall = MockWallSdf {
            axis: Vec3::X,
            offset: 2.1,
            outward_normal: -Vec3::X,
        };
        let far_sol =
            grasper.solve_affordance_grabs(com_pos, Vec3::ZERO, Quat::IDENTITY, &far_wall);
        assert!(far_sol.fallback_air_brace);
        assert!(far_sol.left_hand.is_none() && far_sol.right_hand.is_none());
    }

    #[test]
    fn sdf_affordance_grasper_railing_grab_and_floor_plant() {
        let grasper = SdfAffordanceGrasper::default();
        let com_pos = Vec3::new(0.0, 0.98, 0.0);
        let com_vel = Vec3::new(0.0, -0.8, 2.2);

        let railing_only = MockRailingSdf {
            y: 1.06,
            z: 0.62,
            half_len_x: 2.0,
            radius: 0.04,
            include_floor: false,
        };
        let rail_sol =
            grasper.solve_affordance_grabs(com_pos, com_vel, Quat::IDENTITY, &railing_only);
        assert!(!rail_sol.fallback_air_brace);
        let lh = rail_sol.left_hand.expect("left hand should grab railing");
        let rh = rail_sol.right_hand.expect("right hand should grab railing");
        assert!(lh.contact_point.x < 0.0 && rh.contact_point.x > 0.0);
        for hand in [lh, rh] {
            let radial_dist = Vec2::new(
                hand.contact_point.y - railing_only.y,
                hand.contact_point.z - railing_only.z,
            )
            .length();
            assert!((radial_dist - railing_only.radius).abs() < 1e-3);
            assert!(hand.surface_normal.y >= grasper.min_grip_normal_y - 1e-4);
            assert!(hand.contact_point.distance(com_pos) <= grasper.max_reach_m + 1e-4);
        }
        assert!(rail_sol.left_foot.is_none() && rail_sol.right_foot.is_none());

        // With floor present, hands still catch the railing while feet plant on the floor.
        let railing_with_floor = MockRailingSdf {
            include_floor: true,
            ..railing_only
        };
        let combined =
            grasper.solve_affordance_grabs(com_pos, com_vel, Quat::IDENTITY, &railing_with_floor);
        assert!(!combined.fallback_air_brace);
        assert!(combined.left_hand.is_some_and(|h| h.contact_point.y > 0.9));
        let lf = combined.left_foot.expect("left foot should plant on floor");
        let rf = combined
            .right_foot
            .expect("right foot should plant on floor");
        assert!(lf.contact_point.y.abs() < 1e-3 && rf.contact_point.y.abs() < 1e-3);
        assert!(lf.contact_point.distance(com_pos) <= grasper.max_reach_m + 1e-4);
    }

    #[test]
    fn sdf_affordance_grasper_car_hood_brace_and_rotated_torso() {
        let grasper = SdfAffordanceGrasper::default();
        let com_pos = Vec3::new(0.0, 1.18, 0.0);
        let com_vel = Vec3::new(0.0, -2.4, 3.6);
        let hood = MockCarHoodSdf {
            min_x: -0.9,
            max_x: 0.9,
            min_z: 0.25,
            max_z: 1.55,
            base_y: 0.86,
            slope_z: 0.14,
        };

        let sol = grasper.solve_affordance_grabs(com_pos, com_vel, Quat::IDENTITY, &hood);
        assert!(!sol.fallback_air_brace);
        let lh = sol.left_hand.expect("left hand should brace on car hood");
        let rh = sol.right_hand.expect("right hand should brace on car hood");
        let lf = sol.left_foot.expect("left foot should brace on car hood");
        let rf = sol.right_foot.expect("right foot should brace on car hood");

        for target in [lh, rh, lf, rf] {
            let (d, _) = hood.sample_sdf_and_normal(target.contact_point);
            assert!(
                d.abs() < 1e-3,
                "projected point must lie on hood surface, d={d}"
            );
            assert!(target.surface_normal.y > 0.85);
            assert!(target.contact_point.distance(com_pos) <= grasper.max_reach_m + 1e-4);
            assert!(target.grip_strength > 0.5);
        }

        // Rotated torso (+90 deg yaw -> facing +X, left is +Z, right is -Z) catching a wall at x = 0.70.
        let rotated_rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let x_wall = MockWallSdf {
            axis: Vec3::X,
            offset: 0.70,
            outward_normal: -Vec3::X,
        };
        let rot_sol = grasper.solve_affordance_grabs(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            rotated_rot,
            &x_wall,
        );
        assert!(!rot_sol.fallback_air_brace);
        let rlh = rot_sol
            .left_hand
            .expect("rotated left hand catches +X wall");
        let rrh = rot_sol
            .right_hand
            .expect("rotated right hand catches +X wall");
        assert!((rlh.contact_point.x - 0.70).abs() < 1e-4);
        assert!((rrh.contact_point.x - 0.70).abs() < 1e-4);
        assert!(rlh.contact_point.z > rrh.contact_point.z);

        // Stationary next to a right-side wall: right hand catches without unnatural cross-body left arm.
        let side_rest = grasper.solve_affordance_grabs(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::ZERO,
            Quat::IDENTITY,
            &x_wall,
        );
        assert!(!side_rest.fallback_air_brace);
        assert!(side_rest.right_hand.is_some());
        assert!(side_rest.left_hand.is_none());

        // Strict upward normal threshold rejects vertical walls while keeping upward-sloped car hoods.
        let strict_grasper = SdfAffordanceGrasper::new(1.10, 0.50, 1.05);
        assert!(
            strict_grasper
                .solve_affordance_grabs(
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    &x_wall
                )
                .fallback_air_brace
        );
        assert!(
            !strict_grasper
                .solve_affordance_grabs(com_pos, com_vel, Quat::IDENTITY, &hood)
                .fallback_air_brace
        );
    }

    #[test]
    fn sdf_affordance_grasper_open_air_and_ceiling_only_trigger_fallback_air_brace() {
        let grasper = SdfAffordanceGrasper::default();
        let com_pos = Vec3::new(0.0, 5.0, 0.0);

        let open_air = MockOpenAirSdf { distance_m: 18.0 };
        let air_sol = grasper.solve_affordance_grabs(
            com_pos,
            Vec3::new(0.0, -7.5, 2.0),
            Quat::IDENTITY,
            &open_air,
        );
        assert!(air_sol.fallback_air_brace);
        assert!(air_sol.left_hand.is_none());
        assert!(air_sol.right_hand.is_none());
        assert!(air_sol.left_foot.is_none());
        assert!(air_sol.right_foot.is_none());

        // Downward-facing ceiling normal (0, -1, 0) fails min_grip_normal_y -> air brace fallback.
        let ceiling = MockWallSdf {
            axis: Vec3::Y,
            offset: 5.55,
            outward_normal: -Vec3::Y,
        };
        let ceil_sol =
            grasper.solve_affordance_grabs(com_pos, Vec3::Y * 2.0, Quat::IDENTITY, &ceiling);
        assert!(ceil_sol.fallback_air_brace);
        assert!(ceil_sol.left_hand.is_none() && ceil_sol.right_hand.is_none());
    }
}
