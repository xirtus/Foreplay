// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! RAGE-Class Physics-First Active Ragdoll, Capture-Point Balance,
//! Motion-Matching Pose Selection & SDF Contact Foot IK (`active_ragdoll_locomotion`).
//!
//! Deterministic 120 Hz articulated humanoid active ragdoll (`MPL-2.0`, zero `unsafe`):
//! - **14-Segment PD-Torque Active Ragdoll Skeleton** (`ActiveRagdollRig`,
//!   `RagdollJointState`, `PdDriveGains`): Pelvis, Spine, Chest, Head, Left/Right
//!   UpperArm, Forearm, Thigh, Shin, and Foot driven by torque-clamped damped PD
//!   actuators (`tau = kp * angle_err - kd * ang_vel`).
//! - **Capture-Point Balance & Stumble Recovery** (`BalanceController`,
//!   `LocomotionBalanceState`): evaluates Center-of-Mass (CoM) and Capture Point
//!   (`x_cp = x_com + v_com / sqrt(g / h)`) against the support polygon of planted
//!   feet, triggering protective recovery steps, stumble reflexes, full ragdoll
//!   collapse on overwhelming impulses, and physics-driven get-up recovery once settled.
//! - **SDF Contact Foot IK** (`SdfContactQuery`, `solve_foot_contact_ik`): projects
//!   feet onto uneven terrain, slopes, and stairs via SDF queries with ankle pitch
//!   alignment and knee-bend clamping (zero foot-floating or knee-popping).
//! - **Motion-Matching Pose Target Selector** (`MotionTargetClip`,
//!   `select_best_pose_target`): selects lowest-cost target pose from velocity,
//!   facing, and cyclic foot-phase features with smooth inertial blending into PD targets.

use bevy_math::{Quat, Vec2, Vec3};

/// Fixed simulation timestep for 120 Hz deterministic stepping.
pub const FIXED_DT_120HZ: f32 = 1.0 / 120.0;

/// Standard Earth gravity magnitude (`m/s²`).
pub const GRAVITY_MPS2: f32 = 9.81;

/// Number of articulated segments in the humanoid active ragdoll skeleton.
pub const SEGMENT_COUNT: usize = 14;

/// Hard angular velocity clamp (`rad/s`) preventing numerical blow-up.
const MAX_ANGULAR_VELOCITY_RAD_S: f32 = 24.0;

/// Hard linear velocity clamp (`m/s`) preventing numerical blow-up.
const MAX_LINEAR_VELOCITY_MPS: f32 = 30.0;

/// Articulated humanoid skeleton segment identifier in topological parent-before-child order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HumanoidSegment {
    Pelvis = 0,
    Spine = 1,
    Chest = 2,
    Head = 3,
    LeftUpperArm = 4,
    LeftForearm = 5,
    RightUpperArm = 6,
    RightForearm = 7,
    LeftThigh = 8,
    LeftShin = 9,
    LeftFoot = 10,
    RightThigh = 11,
    RightShin = 12,
    RightFoot = 13,
}

impl HumanoidSegment {
    /// All 14 segments in strict parent-before-child topological order.
    pub const ALL: [Self; SEGMENT_COUNT] = [
        Self::Pelvis,
        Self::Spine,
        Self::Chest,
        Self::Head,
        Self::LeftUpperArm,
        Self::LeftForearm,
        Self::RightUpperArm,
        Self::RightForearm,
        Self::LeftThigh,
        Self::LeftShin,
        Self::LeftFoot,
        Self::RightThigh,
        Self::RightShin,
        Self::RightFoot,
    ];

    /// Dense index in `0..SEGMENT_COUNT`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Parent segment in the articulated tree, or `None` for root [`Self::Pelvis`].
    #[must_use]
    pub const fn parent(self) -> Option<Self> {
        match self {
            Self::Pelvis => None,
            Self::Spine | Self::LeftThigh | Self::RightThigh => Some(Self::Pelvis),
            Self::Chest => Some(Self::Spine),
            Self::Head | Self::LeftUpperArm | Self::RightUpperArm => Some(Self::Chest),
            Self::LeftForearm => Some(Self::LeftUpperArm),
            Self::RightForearm => Some(Self::RightUpperArm),
            Self::LeftShin => Some(Self::LeftThigh),
            Self::LeftFoot => Some(Self::LeftShin),
            Self::RightShin => Some(Self::RightThigh),
            Self::RightFoot => Some(Self::RightShin),
        }
    }

    /// Rest offset from parent joint in parent-local meters (Pelvis is `Vec3::ZERO`).
    #[must_use]
    pub const fn rest_local_offset(self) -> Vec3 {
        match self {
            Self::Pelvis => Vec3::ZERO,
            Self::Spine => Vec3::new(0.0, 0.22, 0.0),
            Self::Chest => Vec3::new(0.0, 0.24, 0.0),
            Self::Head => Vec3::new(0.0, 0.26, 0.0),
            Self::LeftUpperArm => Vec3::new(-0.20, 0.14, 0.0),
            Self::LeftForearm => Vec3::new(0.0, -0.28, 0.0),
            Self::RightUpperArm => Vec3::new(0.20, 0.14, 0.0),
            Self::RightForearm => Vec3::new(0.0, -0.28, 0.0),
            Self::LeftThigh => Vec3::new(-0.11, -0.04, 0.0),
            Self::LeftShin => Vec3::new(0.0, -0.44, 0.0),
            Self::LeftFoot => Vec3::new(0.0, -0.43, 0.0),
            Self::RightThigh => Vec3::new(0.11, -0.04, 0.0),
            Self::RightShin => Vec3::new(0.0, -0.44, 0.0),
            Self::RightFoot => Vec3::new(0.0, -0.43, 0.0),
        }
    }

    /// Anatomical segment mass in kilograms (sums to `78.0 kg`).
    #[must_use]
    pub const fn mass_kg(self) -> f32 {
        match self {
            Self::Pelvis => 13.0,
            Self::Spine => 11.0,
            Self::Chest => 15.0,
            Self::Head => 5.0,
            Self::LeftUpperArm | Self::RightUpperArm => 2.6,
            Self::LeftForearm | Self::RightForearm => 1.8,
            Self::LeftThigh | Self::RightThigh => 7.8,
            Self::LeftShin | Self::RightShin => 3.7,
            Self::LeftFoot | Self::RightFoot => 1.1,
        }
    }

    /// Effective rotational inertia (`kg·m²`) for joint PD integration.
    #[must_use]
    pub const fn inertia(self) -> f32 {
        match self {
            Self::Pelvis => 0.90,
            Self::Spine => 0.70,
            Self::Chest => 0.85,
            Self::Head => 0.22,
            Self::LeftUpperArm | Self::RightUpperArm => 0.25,
            Self::LeftForearm | Self::RightForearm => 0.16,
            Self::LeftThigh | Self::RightThigh => 0.55,
            Self::LeftShin | Self::RightShin => 0.32,
            Self::LeftFoot | Self::RightFoot => 0.12,
        }
    }

    /// Minimum ground clearance radius (`m`) for floor contact when collapsed.
    #[must_use]
    pub const fn floor_clearance(self) -> f32 {
        match self {
            Self::Pelvis => 0.18,
            Self::Spine => 0.17,
            Self::Chest => 0.19,
            Self::Head => 0.12,
            Self::LeftUpperArm | Self::RightUpperArm => 0.08,
            Self::LeftForearm | Self::RightForearm => 0.07,
            Self::LeftThigh | Self::RightThigh => 0.10,
            Self::LeftShin | Self::RightShin => 0.08,
            Self::LeftFoot | Self::RightFoot => 0.04,
        }
    }

    /// Default critically-damped PD drive gains for this segment.
    #[must_use]
    pub const fn default_pd_gains(self) -> PdDriveGains {
        match self {
            Self::Pelvis => PdDriveGains {
                kp: 260.0,
                kd: 31.0,
                max_torque: 240.0,
                strength_scale: 1.0,
            },
            Self::Spine => PdDriveGains {
                kp: 220.0,
                kd: 25.0,
                max_torque: 190.0,
                strength_scale: 1.0,
            },
            Self::Chest => PdDriveGains {
                kp: 200.0,
                kd: 26.0,
                max_torque: 170.0,
                strength_scale: 1.0,
            },
            Self::Head => PdDriveGains {
                kp: 80.0,
                kd: 8.5,
                max_torque: 45.0,
                strength_scale: 1.0,
            },
            Self::LeftUpperArm | Self::RightUpperArm => PdDriveGains {
                kp: 95.0,
                kd: 9.8,
                max_torque: 75.0,
                strength_scale: 1.0,
            },
            Self::LeftForearm | Self::RightForearm => PdDriveGains {
                kp: 65.0,
                kd: 6.5,
                max_torque: 45.0,
                strength_scale: 1.0,
            },
            Self::LeftThigh | Self::RightThigh => PdDriveGains {
                kp: 240.0,
                kd: 23.0,
                max_torque: 210.0,
                strength_scale: 1.0,
            },
            Self::LeftShin | Self::RightShin => PdDriveGains {
                kp: 165.0,
                kd: 14.5,
                max_torque: 150.0,
                strength_scale: 1.0,
            },
            Self::LeftFoot | Self::RightFoot => PdDriveGains {
                kp: 85.0,
                kd: 6.4,
                max_torque: 65.0,
                strength_scale: 1.0,
            },
        }
    }
}

/// Proportional-Derivative (PD) spring-torque actuator gains for a ragdoll joint.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PdDriveGains {
    /// Proportional angular stiffness (`N·m/rad`).
    pub kp: f32,
    /// Derivative angular damping (`N·m·s/rad`).
    pub kd: f32,
    /// Maximum actuator torque magnitude (`N·m`) preventing unphysical explosions.
    pub max_torque: f32,
    /// Dynamic muscle strength multiplier in `[0.0, 1.0]` modulated by balance state.
    pub strength_scale: f32,
}

impl PdDriveGains {
    /// Compute torque-clamped PD drive torque `tau = kp * angle_err - kd * ang_vel`.
    #[must_use]
    pub fn compute_clamped_torque(
        self,
        current_rotation: Quat,
        target_rotation: Quat,
        angular_velocity: Vec3,
        global_strength_scale: f32,
    ) -> Vec3 {
        let scale = (self.strength_scale * global_strength_scale).clamp(0.0, 1.5);
        if scale <= 0.0 || !self.kp.is_finite() || !self.kd.is_finite() {
            return Vec3::ZERO;
        }

        let current = current_rotation.normalize();
        let target = target_rotation.normalize();
        let mut q_err = target * current.conjugate();
        if q_err.w < 0.0 {
            q_err = -q_err;
        }
        let (axis, angle) = q_err.to_axis_angle();
        let angle_err = if angle.is_finite() && angle > 1e-6 && axis.is_finite() {
            axis * angle
        } else {
            Vec3::ZERO
        };

        let safe_ang_vel = if angular_velocity.is_finite() {
            angular_velocity
        } else {
            Vec3::ZERO
        };

        let raw_torque = angle_err * (self.kp * scale) - safe_ang_vel * (self.kd * scale);
        let max_tau = (self.max_torque * scale).max(0.0);
        if max_tau <= 0.0 || !raw_torque.is_finite() {
            return Vec3::ZERO;
        }

        let mag_sq = raw_torque.length_squared();
        if mag_sq > max_tau * max_tau {
            raw_torque * (max_tau / mag_sq.sqrt())
        } else {
            raw_torque
        }
    }
}

/// Physical joint state for one articulated segment of [`ActiveRagdollRig`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RagdollJointState {
    pub segment: HumanoidSegment,
    /// Local joint orientation relative to parent (world orientation for Pelvis).
    pub local_rotation: Quat,
    /// Joint angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Computed world-space position of the segment joint.
    pub world_position: Vec3,
    /// Computed world-space orientation of the segment.
    pub world_rotation: Quat,
    /// World-space linear velocity (`m/s`).
    pub linear_velocity: Vec3,
    /// Last torque vector (`N·m`) applied by the PD actuator (always bounded).
    pub last_applied_torque: Vec3,
    /// Actuator PD gains.
    pub gains: PdDriveGains,
}

impl RagdollJointState {
    /// Create a neutral standing joint state for the given segment.
    #[must_use]
    pub fn neutral(segment: HumanoidSegment, world_position: Vec3) -> Self {
        Self {
            segment,
            local_rotation: Quat::IDENTITY,
            angular_velocity: Vec3::ZERO,
            world_position,
            world_rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            last_applied_torque: Vec3::ZERO,
            gains: segment.default_pd_gains(),
        }
    }

    /// Integrate one deterministic fixed step toward `target_local_rotation`.
    pub fn step_pd_torque(
        &mut self,
        target_local_rotation: Quat,
        global_strength_scale: f32,
        dt: f32,
    ) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }

        let inertia = self.segment.inertia().max(0.05);
        // Clamp effective damping gain for numerical stability at the step size.
        let mut stable_gains = self.gains;
        let max_stable_kd = (inertia / dt) * 0.85;
        if stable_gains.kd > max_stable_kd {
            stable_gains.kd = max_stable_kd;
        }

        let torque = stable_gains.compute_clamped_torque(
            self.local_rotation,
            target_local_rotation,
            self.angular_velocity,
            global_strength_scale,
        );
        self.last_applied_torque = torque;

        let ang_accel = torque / inertia;
        let next_vel = self.angular_velocity + ang_accel * dt;
        self.angular_velocity = if next_vel.is_finite() {
            clamp_vec3_length(next_vel, MAX_ANGULAR_VELOCITY_RAD_S)
        } else {
            Vec3::ZERO
        };

        let speed = self.angular_velocity.length();
        let delta_angle = speed * dt;
        if delta_angle > 1e-7 {
            let axis = self.angular_velocity / speed;
            let dq = Quat::from_axis_angle(axis, delta_angle);
            self.local_rotation = (dq * self.local_rotation).normalize();
        }
    }
}

/// Euphoria/RAGE-style dynamic balance and stumble recovery state machine.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LocomotionBalanceState {
    /// Capture point is safely inside the planted-foot support polygon.
    Balanced,
    /// Capture point left the support polygon; rig is actively stepping to catch itself.
    SteppingToRecover,
    /// Repeated or strong destabilization; wider recovery steps and arm counter-balance.
    Stumbling,
    /// Overwhelming impulse defeated balance; limbs go near-limp until settled on terrain.
    RagdollCollapse,
    /// Settled ragdoll smoothly powers muscles back up to stand upright.
    GettingUp,
}

/// Configuration thresholds for [`BalanceController`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BalanceConfig {
    /// Capture-point overflow beyond support polygon (`m`) that triggers `SteppingToRecover`.
    pub step_recovery_overflow_m: f32,
    /// Capture-point overflow (`m`) below which `SteppingToRecover` can return to `Balanced`.
    pub balanced_hysteresis_m: f32,
    /// Capture-point overflow (`m`) that escalates to `Stumbling`.
    pub stumble_overflow_m: f32,
    /// Capture-point overflow (`m`) that triggers immediate `RagdollCollapse`.
    pub collapse_overflow_m: f32,
    /// Linear impact speed (`m/s`) that triggers immediate `RagdollCollapse`.
    pub collapse_speed_mps: f32,
    /// Support polygon foot-sole expansion radius (`m`).
    pub support_foot_margin_m: f32,
    /// Maximum horizontal speed (`m/s`) considered settled while collapsed.
    pub settle_speed_mps: f32,
    /// Continuous settled duration (`s`) required before `RagdollCollapse -> GettingUp`.
    pub settle_duration_s: f32,
    /// Duration (`s`) of the physics-powered `GettingUp` recovery phase.
    pub getup_duration_s: f32,
    /// Maximum duration (`s`) allowed in `SteppingToRecover` before escalating if still off-balance.
    pub max_step_recovery_s: f32,
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self {
            step_recovery_overflow_m: 0.14,
            balanced_hysteresis_m: 0.08,
            stumble_overflow_m: 0.78,
            collapse_overflow_m: 1.20,
            collapse_speed_mps: 5.5,
            support_foot_margin_m: 0.14,
            settle_speed_mps: 0.28,
            settle_duration_s: 0.30,
            getup_duration_s: 0.80,
            max_step_recovery_s: 1.50,
        }
    }
}

/// Euphoria/RAGE-style Capture-Point balance, stumble recovery, and get-up controller.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BalanceController {
    pub state: LocomotionBalanceState,
    pub config: BalanceConfig,
    /// Last computed Center of Mass in world space (`m`).
    pub com_position: Vec3,
    /// Last computed Center of Mass linear velocity (`m/s`).
    pub com_velocity: Vec3,
    /// Last computed horizontal Capture Point (`x_cp = x_com + v_com / sqrt(g / h)`).
    pub capture_point_xz: Vec2,
    /// Distance (`m`) the capture point lies outside the planted-foot support polygon (`0.0` inside).
    pub support_overflow_m: f32,
    /// Target XZ coordinate for the protective recovery foot step.
    pub recovery_step_target_xz: Vec2,
    /// Which foot is currently swinging for recovery (`true` = left, `false` = right).
    pub recovery_swing_left: bool,
    /// Elapsed time (`s`) in the current balance state.
    pub state_timer_s: f32,
    /// Continuous time (`s`) spent below the settle speed while in `RagdollCollapse`.
    pub settled_timer_s: f32,
    /// Normalized `[0.0, 1.0]` progress through `GettingUp`.
    pub getup_progress: f32,
}

impl Default for BalanceController {
    fn default() -> Self {
        Self::new(BalanceConfig::default())
    }
}

impl BalanceController {
    /// Create a fresh balanced controller with the supplied thresholds.
    #[must_use]
    pub const fn new(config: BalanceConfig) -> Self {
        Self {
            state: LocomotionBalanceState::Balanced,
            config,
            com_position: Vec3::ZERO,
            com_velocity: Vec3::ZERO,
            capture_point_xz: Vec2::ZERO,
            support_overflow_m: 0.0,
            recovery_step_target_xz: Vec2::ZERO,
            recovery_swing_left: true,
            state_timer_s: 0.0,
            settled_timer_s: 0.0,
            getup_progress: 0.0,
        }
    }

    /// Compute the Instantaneous Capture Point `x_cp = x_com + v_com / sqrt(g / h)` in XZ.
    #[must_use]
    pub fn compute_capture_point_xz(com_pos: Vec3, com_vel: Vec3, ground_y: f32) -> Vec2 {
        let height = (com_pos.y - ground_y).max(0.30);
        let omega_0 = (GRAVITY_MPS2 / height).sqrt();
        Vec2::new(com_pos.x, com_pos.z) + Vec2::new(com_vel.x, com_vel.z) / omega_0
    }

    /// Distance from `point_xz` to the support capsule formed by the planted feet.
    /// Returns `0.0` if `point_xz` lies inside the support polygon.
    #[must_use]
    pub fn support_polygon_overflow(
        point_xz: Vec2,
        left_foot: Vec3,
        right_foot: Vec3,
        left_planted: bool,
        right_planted: bool,
        foot_margin_m: f32,
    ) -> f32 {
        let l = Vec2::new(left_foot.x, left_foot.z);
        let r = Vec2::new(right_foot.x, right_foot.z);
        let dist = match (left_planted, right_planted) {
            (true, true) => point_to_segment_distance_2d(point_xz, l, r),
            (true, false) => point_xz.distance(l),
            (false, true) => point_xz.distance(r),
            (false, false) => point_xz.distance((l + r) * 0.5) + 0.35,
        };
        (dist - foot_margin_m.max(0.02)).max(0.0)
    }

    /// Muscle strength multiplier in `[0.0, 1.0]` for the current balance state.
    #[must_use]
    pub fn muscle_strength_scale(&self) -> f32 {
        match self.state {
            LocomotionBalanceState::Balanced => 1.0,
            LocomotionBalanceState::SteppingToRecover => 0.90,
            LocomotionBalanceState::Stumbling => 0.58,
            LocomotionBalanceState::RagdollCollapse => 0.08,
            LocomotionBalanceState::GettingUp => 0.25 + 0.75 * self.getup_progress.clamp(0.0, 1.0),
        }
    }

    /// Advance the balance state machine by `dt` seconds.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        com_pos: Vec3,
        com_vel: Vec3,
        desired_velocity: Vec3,
        left_foot: Vec3,
        right_foot: Vec3,
        left_planted: bool,
        right_planted: bool,
        ground_y: f32,
        pelvis_upright_dot: f32,
        dt: f32,
    ) {
        self.com_position = com_pos;
        self.com_velocity = com_vel;

        // Evaluate capture point on disturbance velocity (deviation from intentional velocity).
        let disturbance_vel = com_vel - Vec3::new(desired_velocity.x, 0.0, desired_velocity.z);
        self.capture_point_xz = Self::compute_capture_point_xz(com_pos, disturbance_vel, ground_y);
        self.support_overflow_m = Self::support_polygon_overflow(
            self.capture_point_xz,
            left_foot,
            right_foot,
            left_planted,
            right_planted,
            self.config.support_foot_margin_m,
        );

        let disturbance_speed_xz = Vec2::new(disturbance_vel.x, disturbance_vel.z).length();
        let total_speed = com_vel.length();
        self.state_timer_s += dt;

        match self.state {
            LocomotionBalanceState::Balanced => {
                if self.support_overflow_m >= self.config.collapse_overflow_m
                    || disturbance_speed_xz >= self.config.collapse_speed_mps
                    || pelvis_upright_dot < 0.35
                {
                    self.enter_state(LocomotionBalanceState::RagdollCollapse);
                } else if self.support_overflow_m >= self.config.step_recovery_overflow_m {
                    self.choose_recovery_step(left_foot, right_foot);
                    self.enter_state(LocomotionBalanceState::SteppingToRecover);
                }
            }
            LocomotionBalanceState::SteppingToRecover => {
                self.recovery_step_target_xz = self.capture_point_xz;
                if self.support_overflow_m >= self.config.collapse_overflow_m
                    || disturbance_speed_xz >= self.config.collapse_speed_mps
                    || pelvis_upright_dot < 0.30
                {
                    self.enter_state(LocomotionBalanceState::RagdollCollapse);
                } else if self.support_overflow_m >= self.config.stumble_overflow_m
                    || (self.state_timer_s >= self.config.max_step_recovery_s
                        && self.support_overflow_m > self.config.step_recovery_overflow_m)
                {
                    self.enter_state(LocomotionBalanceState::Stumbling);
                } else if self.support_overflow_m <= self.config.balanced_hysteresis_m
                    && disturbance_speed_xz <= 0.45
                    && self.state_timer_s >= 0.12
                {
                    self.enter_state(LocomotionBalanceState::Balanced);
                }
            }
            LocomotionBalanceState::Stumbling => {
                self.recovery_step_target_xz = self.capture_point_xz;
                if self.support_overflow_m >= self.config.collapse_overflow_m
                    || pelvis_upright_dot < 0.25
                    || self.state_timer_s >= 1.25
                {
                    self.enter_state(LocomotionBalanceState::RagdollCollapse);
                } else if self.support_overflow_m <= self.config.step_recovery_overflow_m
                    && disturbance_speed_xz <= 0.85
                {
                    self.enter_state(LocomotionBalanceState::SteppingToRecover);
                }
            }
            LocomotionBalanceState::RagdollCollapse => {
                let near_ground = (com_pos.y - ground_y) <= 0.55;
                if near_ground && total_speed <= self.config.settle_speed_mps {
                    self.settled_timer_s += dt;
                    if self.settled_timer_s >= self.config.settle_duration_s {
                        self.getup_progress = 0.0;
                        self.enter_state(LocomotionBalanceState::GettingUp);
                    }
                } else {
                    self.settled_timer_s = 0.0;
                }
            }
            LocomotionBalanceState::GettingUp => {
                if disturbance_speed_xz >= self.config.collapse_speed_mps {
                    self.enter_state(LocomotionBalanceState::RagdollCollapse);
                } else {
                    let dur = self.config.getup_duration_s.max(0.1);
                    self.getup_progress = (self.getup_progress + dt / dur).clamp(0.0, 1.0);
                    if self.getup_progress >= 1.0 && pelvis_upright_dot >= 0.85 {
                        self.enter_state(LocomotionBalanceState::Balanced);
                    }
                }
            }
        }
    }

    fn choose_recovery_step(&mut self, left_foot: Vec3, right_foot: Vec3) {
        let l = Vec2::new(left_foot.x, left_foot.z);
        let r = Vec2::new(right_foot.x, right_foot.z);
        // Swing whichever foot is closer to the capture point (or lead foot in fall direction).
        self.recovery_swing_left =
            self.capture_point_xz.distance_squared(l) <= self.capture_point_xz.distance_squared(r);
        self.recovery_step_target_xz = self.capture_point_xz;
    }

    fn enter_state(&mut self, next: LocomotionBalanceState) {
        self.state = next;
        self.state_timer_s = 0.0;
        if next != LocomotionBalanceState::RagdollCollapse {
            self.settled_timer_s = 0.0;
        }
        if next != LocomotionBalanceState::GettingUp {
            self.getup_progress = 0.0;
        }
    }
}

/// Signed distance and outward unit surface normal returned by [`SdfContactQuery`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SdfContactSample {
    /// Signed distance to surface in meters (`> 0` above/outside, `< 0` penetrating).
    pub signed_distance: f32,
    /// Outward unit surface normal at the closest point.
    pub normal: Vec3,
}

/// Signed Distance Field terrain/stair/slope query interface for contact foot IK and ragdoll floor contact.
pub trait SdfContactQuery {
    /// Sample signed distance and outward unit normal at `point` in world space.
    fn sample(&self, point: Vec3) -> SdfContactSample;
}

/// Flat horizontal ground plane SDF at `y = plane_y`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FlatPlaneSdf {
    pub plane_y: f32,
}

impl SdfContactQuery for FlatPlaneSdf {
    fn sample(&self, point: Vec3) -> SdfContactSample {
        SdfContactSample {
            signed_distance: point.y - self.plane_y,
            normal: Vec3::Y,
        }
    }
}

/// Sloped plane SDF passing through `origin` with upward unit `normal`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SlopedPlaneSdf {
    pub origin: Vec3,
    pub normal: Vec3,
}

impl SlopedPlaneSdf {
    /// Construct a sloped plane from a base height and pitch angle (`rad`) rising along `+Z`.
    #[must_use]
    pub fn from_pitch_along_z(base_y: f32, pitch_rad: f32) -> Self {
        let normal = Vec3::new(0.0, pitch_rad.cos(), -pitch_rad.sin()).normalize();
        Self {
            origin: Vec3::new(0.0, base_y, 0.0),
            normal,
        }
    }

    /// Exact analytical terrain height `y` at horizontal coordinate `(x, z)`.
    #[must_use]
    pub fn surface_y_at(&self, x: f32, z: f32) -> f32 {
        let n = self.normal.normalize();
        let ny = n.y.max(1e-4);
        self.origin.y - (n.x * (x - self.origin.x) + n.z * (z - self.origin.z)) / ny
    }
}

impl SdfContactQuery for SlopedPlaneSdf {
    fn sample(&self, point: Vec3) -> SdfContactSample {
        let n = self.normal.normalize();
        SdfContactSample {
            signed_distance: (point - self.origin).dot(n),
            normal: n,
        }
    }
}

/// Analytical staircase SDF ascending along `+Z` starting at `start_z`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StaircaseSdf {
    pub base_y: f32,
    pub start_z: f32,
    pub tread_depth: f32,
    pub riser_height: f32,
    pub step_count: u32,
}

impl StaircaseSdf {
    /// Exact top surface height `y` of the staircase at world `z`.
    #[must_use]
    pub fn surface_y_at(&self, z: f32) -> f32 {
        if z < self.start_z || self.tread_depth <= 1e-4 {
            return self.base_y;
        }
        let raw_step = ((z - self.start_z) / self.tread_depth).floor() as i32 + 1;
        let clamped_step = raw_step.clamp(0, self.step_count as i32) as f32;
        self.base_y + clamped_step * self.riser_height
    }
}

impl SdfContactQuery for StaircaseSdf {
    fn sample(&self, point: Vec3) -> SdfContactSample {
        let tread_y = self.surface_y_at(point.z);
        SdfContactSample {
            signed_distance: point.y - tread_y,
            normal: Vec3::Y,
        }
    }
}

/// Input parameters for two-bone analytical SDF Contact Foot IK.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FootIkInput {
    pub hip_world_pos: Vec3,
    pub desired_foot_world_pos: Vec3,
    pub character_forward: Vec3,
    pub thigh_length: f32,
    pub shin_length: f32,
    /// Minimum knee flexion angle (`rad`) preventing straight-leg knee popping.
    pub min_knee_bend_rad: f32,
    /// Maximum knee flexion angle (`rad`) preventing unphysical hyper-crouch.
    pub max_knee_bend_rad: f32,
    /// Maximum ankle pitch/roll alignment angle (`rad`).
    pub max_ankle_align_rad: f32,
}

impl Default for FootIkInput {
    fn default() -> Self {
        Self {
            hip_world_pos: Vec3::new(0.0, 0.91, 0.0),
            desired_foot_world_pos: Vec3::ZERO,
            character_forward: Vec3::Z,
            thigh_length: 0.44,
            shin_length: 0.43,
            min_knee_bend_rad: 0.08,
            max_knee_bend_rad: 2.25,
            max_ankle_align_rad: 0.65,
        }
    }
}

/// Solved foot contact IK targets ready to feed directly into the PD active ragdoll.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FootIkSolution {
    /// Foot sole position snapped accurately onto the SDF terrain surface.
    pub planted_foot_pos: Vec3,
    /// World-space surface normal at the contact point.
    pub surface_normal: Vec3,
    /// Computed knee world position bent cleanly along character forward.
    pub knee_world_pos: Vec3,
    /// Clamped knee flexion angle in `[min_knee_bend_rad, max_knee_bend_rad]`.
    pub knee_bend_rad: f32,
    /// Ankle pitch (`rad`) aligning sole to terrain slope along forward axis.
    pub ankle_pitch_rad: f32,
    /// Ankle roll (`rad`) aligning sole to terrain slope along lateral axis.
    pub ankle_roll_rad: f32,
    /// Additional downward pelvis offset (`m`, `>= 0`) required if the foot steps down beyond reach.
    pub pelvis_drop_needed: f32,
    /// Solved local target rotation for the thigh segment.
    pub thigh_local_rotation: Quat,
    /// Solved local target rotation for the shin segment.
    pub shin_local_rotation: Quat,
    /// Solved local target rotation for the foot segment.
    pub foot_local_rotation: Quat,
}

/// Query terrain SDF and solve two-bone contact foot IK with ankle pitch alignment and knee-bend clamp.
#[must_use]
pub fn solve_foot_contact_ik(input: &FootIkInput, sdf: &dyn SdfContactQuery) -> FootIkSolution {
    // Project desired foot vertically onto the SDF surface (handles slopes & stairs accurately).
    let mut foot_pos = Vec3::new(
        input.desired_foot_world_pos.x,
        input.desired_foot_world_pos.y + 0.35,
        input.desired_foot_world_pos.z,
    );
    let mut surface_normal = Vec3::Y;

    for _ in 0..8 {
        let sample = sdf.sample(foot_pos);
        surface_normal = if sample.normal.length_squared() > 1e-6 && sample.normal.is_finite() {
            sample.normal.normalize()
        } else {
            Vec3::Y
        };
        let ny = surface_normal.y.abs().max(0.25);
        let dy = (sample.signed_distance / ny).clamp(-0.75, 0.75);
        foot_pos.y -= dy;
        if sample.signed_distance.abs() < 1e-4 {
            break;
        }
    }

    let l1 = input.thigh_length.max(0.10);
    let l2 = input.shin_length.max(0.10);
    let min_bend = input.min_knee_bend_rad.clamp(0.02, 1.2);
    let max_bend = input.max_knee_bend_rad.clamp(min_bend + 0.05, 2.7);

    // Distance bounds corresponding to clamped knee flexion angles (interior knee angle = pi - bend).
    let max_reach = (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * min_bend.cos()).sqrt();
    let min_reach = (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * max_bend.cos())
        .max(0.04)
        .sqrt();

    let raw_hip_to_foot = foot_pos - input.hip_world_pos;
    let raw_dist = raw_hip_to_foot.length();
    let pelvis_drop_needed = (raw_dist - max_reach).max(0.0);

    // Effective hip position lowered if terrain drops below maximum leg reach.
    let effective_hip = input.hip_world_pos - Vec3::Y * pelvis_drop_needed;
    let hip_to_foot = foot_pos - effective_hip;
    let dist = hip_to_foot.length().clamp(min_reach, max_reach);
    let dir = if hip_to_foot.length_squared() > 1e-8 {
        hip_to_foot.normalize()
    } else {
        Vec3::NEG_Y
    };

    // Law of cosines for exact knee flexion angle.
    let cos_interior = ((l1 * l1 + l2 * l2 - dist * dist) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let interior_angle = cos_interior.acos();
    let knee_bend_rad = (std::f32::consts::PI - interior_angle).clamp(min_bend, max_bend);

    // Hip angle offset from hip-to-foot line toward knee bend direction.
    let cos_hip_offset = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let hip_offset_rad = cos_hip_offset.acos();

    let fwd =
        Vec3::new(input.character_forward.x, 0.0, input.character_forward.z).normalize_or_zero();
    let fwd = if fwd.length_squared() > 1e-6 {
        fwd
    } else {
        Vec3::Z
    };
    let right = Vec3::Y.cross(fwd).normalize_or_zero();

    // Bend plane normal perpendicular to leg axis and forward direction.
    let bend_dir = (fwd - dir * fwd.dot(dir)).normalize_or_zero();
    let bend_dir = if bend_dir.length_squared() > 1e-6 {
        bend_dir
    } else {
        fwd
    };

    let knee_world_pos =
        effective_hip + dir * (l1 * hip_offset_rad.cos()) + bend_dir * (l1 * hip_offset_rad.sin());

    // Ankle pitch and roll aligned to terrain normal in character basis.
    let slope_fwd = surface_normal.dot(fwd);
    let slope_right = surface_normal.dot(right);
    let slope_up = surface_normal.y.max(0.15);
    let ankle_pitch_rad =
        (-slope_fwd.atan2(slope_up)).clamp(-input.max_ankle_align_rad, input.max_ankle_align_rad);
    let ankle_roll_rad =
        (slope_right.atan2(slope_up)).clamp(-input.max_ankle_align_rad, input.max_ankle_align_rad);

    // Convert leg joint angles into local rotations around character lateral axis (+X in local frame).
    let leg_pitch_from_down = (-dir.dot(fwd)).atan2((-dir.y).max(1e-4));
    let thigh_pitch = leg_pitch_from_down - hip_offset_rad;
    let thigh_local_rotation = Quat::from_rotation_x(thigh_pitch);
    let shin_local_rotation = Quat::from_rotation_x(knee_bend_rad);
    let foot_local_rotation = Quat::from_rotation_x(ankle_pitch_rad - thigh_pitch - knee_bend_rad)
        * Quat::from_rotation_z(ankle_roll_rad);

    FootIkSolution {
        planted_foot_pos: foot_pos,
        surface_normal,
        knee_world_pos,
        knee_bend_rad,
        ankle_pitch_rad,
        ankle_roll_rad,
        pelvis_drop_needed,
        thigh_local_rotation,
        shin_local_rotation,
        foot_local_rotation,
    }
}

/// High-level locomotion gait category for motion-matching clips.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GaitKind {
    Idle,
    Walk,
    Run,
    RecoveryStep,
    GetUp,
}

/// Runtime feature query for motion-matching pose selection.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MotionFeatureQuery {
    /// Desired or actual horizontal character velocity (`m/s`).
    pub velocity: Vec3,
    /// Unit horizontal facing direction.
    pub facing: Vec3,
    /// Cyclic gait foot-phase in `[0.0, 1.0)`.
    pub foot_phase: f32,
}

/// Feature cost weights for [`select_best_pose_target`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MotionFeatureWeights {
    pub velocity_weight: f32,
    pub facing_weight: f32,
    pub foot_phase_weight: f32,
}

impl Default for MotionFeatureWeights {
    fn default() -> Self {
        Self {
            velocity_weight: 2.5,
            facing_weight: 1.5,
            foot_phase_weight: 1.2,
        }
    }
}

/// Indexed motion-matching pose clip with feature descriptor and 14-segment target pose.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MotionTargetClip {
    pub id: u32,
    pub gait: GaitKind,
    pub feature_velocity: Vec3,
    pub feature_facing: Vec3,
    pub feature_foot_phase: f32,
    pub target_rotations: [Quat; SEGMENT_COUNT],
    pub target_pelvis_height: f32,
}

/// Result of [`select_best_pose_target`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MotionMatchResult {
    pub clip_index: usize,
    pub clip_id: u32,
    pub gait: GaitKind,
    pub cost: f32,
    pub target_rotations: [Quat; SEGMENT_COUNT],
    pub target_pelvis_height: f32,
}

/// Select the lowest-cost [`MotionTargetClip`] from velocity, facing, and cyclic foot-phase features.
#[must_use]
pub fn select_best_pose_target(
    query: &MotionFeatureQuery,
    clips: &[MotionTargetClip],
    weights: &MotionFeatureWeights,
) -> Option<MotionMatchResult> {
    if clips.is_empty() {
        return None;
    }

    let q_facing = Vec3::new(query.facing.x, 0.0, query.facing.z).normalize_or_zero();
    let q_phase = query.foot_phase.rem_euclid(1.0);

    let mut best_idx = 0usize;
    let mut best_cost = f32::INFINITY;

    for (idx, clip) in clips.iter().enumerate() {
        let vel_diff = query.velocity - clip.feature_velocity;
        let vel_cost = vel_diff.length_squared() * weights.velocity_weight;

        let c_facing =
            Vec3::new(clip.feature_facing.x, 0.0, clip.feature_facing.z).normalize_or_zero();
        let facing_dot = if q_facing.length_squared() > 1e-6 && c_facing.length_squared() > 1e-6 {
            q_facing.dot(c_facing).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let facing_cost = (1.0 - facing_dot) * weights.facing_weight;

        let phase_dist = cyclic_phase_distance(q_phase, clip.feature_foot_phase.rem_euclid(1.0));
        let phase_cost = (phase_dist * phase_dist) * weights.foot_phase_weight;

        let total_cost = vel_cost + facing_cost + phase_cost;
        if total_cost < best_cost {
            best_cost = total_cost;
            best_idx = idx;
        }
    }

    let chosen = clips[best_idx];
    Some(MotionMatchResult {
        clip_index: best_idx,
        clip_id: chosen.id,
        gait: chosen.gait,
        cost: best_cost,
        target_rotations: chosen.target_rotations,
        target_pelvis_height: chosen.target_pelvis_height,
    })
}

/// Build a ready-to-use default motion-matching clip library covering Idle, Walk, and Run gaits.
#[must_use]
pub fn default_locomotion_clip_library() -> Vec<MotionTargetClip> {
    let mut clips = Vec::with_capacity(5);

    // 0: Idle standing pose
    let mut idle_rots = [Quat::IDENTITY; SEGMENT_COUNT];
    idle_rots[HumanoidSegment::LeftThigh.index()] = Quat::from_rotation_x(-0.04);
    idle_rots[HumanoidSegment::LeftShin.index()] = Quat::from_rotation_x(0.08);
    idle_rots[HumanoidSegment::RightThigh.index()] = Quat::from_rotation_x(-0.04);
    idle_rots[HumanoidSegment::RightShin.index()] = Quat::from_rotation_x(0.08);
    clips.push(MotionTargetClip {
        id: 1,
        gait: GaitKind::Idle,
        feature_velocity: Vec3::ZERO,
        feature_facing: Vec3::Z,
        feature_foot_phase: 0.0,
        target_rotations: idle_rots,
        target_pelvis_height: 0.91,
    });

    // 1: Walk (left stride forward, phase 0.25)
    let mut walk_a = [Quat::IDENTITY; SEGMENT_COUNT];
    walk_a[HumanoidSegment::Spine.index()] = Quat::from_rotation_x(0.06);
    walk_a[HumanoidSegment::LeftThigh.index()] = Quat::from_rotation_x(-0.34);
    walk_a[HumanoidSegment::LeftShin.index()] = Quat::from_rotation_x(0.24);
    walk_a[HumanoidSegment::RightThigh.index()] = Quat::from_rotation_x(0.24);
    walk_a[HumanoidSegment::RightShin.index()] = Quat::from_rotation_x(0.32);
    walk_a[HumanoidSegment::LeftUpperArm.index()] = Quat::from_rotation_x(0.22);
    walk_a[HumanoidSegment::RightUpperArm.index()] = Quat::from_rotation_x(-0.24);
    clips.push(MotionTargetClip {
        id: 2,
        gait: GaitKind::Walk,
        feature_velocity: Vec3::new(0.0, 0.0, 1.5),
        feature_facing: Vec3::Z,
        feature_foot_phase: 0.25,
        target_rotations: walk_a,
        target_pelvis_height: 0.90,
    });

    // 2: Walk (right stride forward, phase 0.75)
    let mut walk_b = [Quat::IDENTITY; SEGMENT_COUNT];
    walk_b[HumanoidSegment::Spine.index()] = Quat::from_rotation_x(0.06);
    walk_b[HumanoidSegment::LeftThigh.index()] = Quat::from_rotation_x(0.24);
    walk_b[HumanoidSegment::LeftShin.index()] = Quat::from_rotation_x(0.32);
    walk_b[HumanoidSegment::RightThigh.index()] = Quat::from_rotation_x(-0.34);
    walk_b[HumanoidSegment::RightShin.index()] = Quat::from_rotation_x(0.24);
    walk_b[HumanoidSegment::LeftUpperArm.index()] = Quat::from_rotation_x(-0.24);
    walk_b[HumanoidSegment::RightUpperArm.index()] = Quat::from_rotation_x(0.22);
    clips.push(MotionTargetClip {
        id: 3,
        gait: GaitKind::Walk,
        feature_velocity: Vec3::new(0.0, 0.0, 1.5),
        feature_facing: Vec3::Z,
        feature_foot_phase: 0.75,
        target_rotations: walk_b,
        target_pelvis_height: 0.90,
    });

    // 3: Run (left drive, phase 0.25)
    let mut run_a = [Quat::IDENTITY; SEGMENT_COUNT];
    run_a[HumanoidSegment::Spine.index()] = Quat::from_rotation_x(0.18);
    run_a[HumanoidSegment::Chest.index()] = Quat::from_rotation_x(0.10);
    run_a[HumanoidSegment::LeftThigh.index()] = Quat::from_rotation_x(-0.68);
    run_a[HumanoidSegment::LeftShin.index()] = Quat::from_rotation_x(0.55);
    run_a[HumanoidSegment::RightThigh.index()] = Quat::from_rotation_x(0.46);
    run_a[HumanoidSegment::RightShin.index()] = Quat::from_rotation_x(0.85);
    run_a[HumanoidSegment::LeftUpperArm.index()] = Quat::from_rotation_x(0.55);
    run_a[HumanoidSegment::LeftForearm.index()] = Quat::from_rotation_x(-0.95);
    run_a[HumanoidSegment::RightUpperArm.index()] = Quat::from_rotation_x(-0.55);
    run_a[HumanoidSegment::RightForearm.index()] = Quat::from_rotation_x(-0.95);
    clips.push(MotionTargetClip {
        id: 4,
        gait: GaitKind::Run,
        feature_velocity: Vec3::new(0.0, 0.0, 4.8),
        feature_facing: Vec3::Z,
        feature_foot_phase: 0.25,
        target_rotations: run_a,
        target_pelvis_height: 0.86,
    });

    // 4: Run (right drive, phase 0.75)
    let mut run_b = [Quat::IDENTITY; SEGMENT_COUNT];
    run_b[HumanoidSegment::Spine.index()] = Quat::from_rotation_x(0.18);
    run_b[HumanoidSegment::Chest.index()] = Quat::from_rotation_x(0.10);
    run_b[HumanoidSegment::LeftThigh.index()] = Quat::from_rotation_x(0.46);
    run_b[HumanoidSegment::LeftShin.index()] = Quat::from_rotation_x(0.85);
    run_b[HumanoidSegment::RightThigh.index()] = Quat::from_rotation_x(-0.68);
    run_b[HumanoidSegment::RightShin.index()] = Quat::from_rotation_x(0.55);
    run_b[HumanoidSegment::LeftUpperArm.index()] = Quat::from_rotation_x(-0.55);
    run_b[HumanoidSegment::LeftForearm.index()] = Quat::from_rotation_x(-0.95);
    run_b[HumanoidSegment::RightUpperArm.index()] = Quat::from_rotation_x(0.55);
    run_b[HumanoidSegment::RightForearm.index()] = Quat::from_rotation_x(-0.95);
    clips.push(MotionTargetClip {
        id: 5,
        gait: GaitKind::Run,
        feature_velocity: Vec3::new(0.0, 0.0, 4.8),
        feature_facing: Vec3::Z,
        feature_foot_phase: 0.75,
        target_rotations: run_b,
        target_pelvis_height: 0.86,
    });

    clips
}

/// Complete RAGE-class 14-segment physics-first active ragdoll & locomotion rig.
#[derive(Clone, Debug)]
pub struct ActiveRagdollRig {
    /// Articulated joint states in topological parent-before-child order.
    pub joints: [RagdollJointState; SEGMENT_COUNT],
    /// Root Pelvis world position (`m`).
    pub root_position: Vec3,
    /// Root Pelvis linear velocity (`m/s`).
    pub root_velocity: Vec3,
    /// Character horizontal yaw (`rad`, `0` = `+Z`).
    pub facing_yaw: f32,
    /// Current left foot contact world position (`m`).
    pub left_foot_world: Vec3,
    /// Current right foot contact world position (`m`).
    pub right_foot_world: Vec3,
    /// Whether the left foot is currently planted on terrain.
    pub left_foot_planted: bool,
    /// Whether the right foot is currently planted on terrain.
    pub right_foot_planted: bool,
    /// Cyclic locomotion gait phase in `[0.0, 1.0)`.
    pub gait_phase: f32,
    /// Dynamic Capture-Point balance & stumble recovery controller.
    pub balance: BalanceController,
    /// Motion-matching feature weights.
    pub motion_weights: MotionFeatureWeights,
    /// Inertially blended target rotations fed into the 14 PD actuators.
    pub blended_target_rotations: [Quat; SEGMENT_COUNT],
    /// Inertially blended target pelvis height above terrain (`m`).
    pub blended_target_pelvis_height: f32,
    /// Inertial blend time constant (`s`) smoothing pose transitions.
    pub inertial_blend_tau_s: f32,
    /// Last selected motion-matching gait.
    pub active_gait: GaitKind,
    /// Deterministic tick counter.
    pub tick: u64,
}

impl ActiveRagdollRig {
    /// Total anatomical mass of the 14-segment humanoid rig (`78.0 kg`).
    #[must_use]
    pub fn total_mass_kg() -> f32 {
        let mut sum = 0.0_f32;
        for seg in HumanoidSegment::ALL {
            sum += seg.mass_kg();
        }
        sum
    }

    /// Spawn a balanced upright active ragdoll standing at `ground_position`.
    #[must_use]
    pub fn new(ground_position: Vec3) -> Self {
        let root_position = ground_position + Vec3::new(0.0, 0.91, 0.0);
        let joints = std::array::from_fn(|i| {
            RagdollJointState::neutral(HumanoidSegment::ALL[i], root_position)
        });

        let mut rig = Self {
            joints,
            root_position,
            root_velocity: Vec3::ZERO,
            facing_yaw: 0.0,
            left_foot_world: ground_position + Vec3::new(-0.11, 0.0, 0.0),
            right_foot_world: ground_position + Vec3::new(0.11, 0.0, 0.0),
            left_foot_planted: true,
            right_foot_planted: true,
            gait_phase: 0.0,
            balance: BalanceController::default(),
            motion_weights: MotionFeatureWeights::default(),
            blended_target_rotations: [Quat::IDENTITY; SEGMENT_COUNT],
            blended_target_pelvis_height: 0.91,
            inertial_blend_tau_s: 0.075,
            active_gait: GaitKind::Idle,
            tick: 0,
        };
        rig.recompute_forward_kinematics();
        rig
    }

    /// Apply an external world-space linear impulse (`N·s`) to a specific segment.
    pub fn apply_external_impulse(&mut self, impulse: Vec3, struck_segment: HumanoidSegment) {
        if !impulse.is_finite() {
            return;
        }
        let total_mass = Self::total_mass_kg();
        let delta_v = impulse / total_mass;
        self.root_velocity =
            clamp_vec3_length(self.root_velocity + delta_v, MAX_LINEAR_VELOCITY_MPS);

        // Induce rotational kick on the struck segment and Pelvis from lever arm.
        let idx = struck_segment.index();
        let lever = self.joints[idx].world_position - self.root_position;
        let torque_impulse = lever.cross(impulse) * 0.18;
        let seg_inertia = struck_segment.inertia().max(0.1);
        self.joints[idx].angular_velocity = clamp_vec3_length(
            self.joints[idx].angular_velocity + torque_impulse / seg_inertia,
            MAX_ANGULAR_VELOCITY_RAD_S,
        );

        let pelvis_idx = HumanoidSegment::Pelvis.index();
        let pelvis_kick = Vec3::new(impulse.z, 0.0, -impulse.x) / (total_mass * 1.8);
        self.joints[pelvis_idx].angular_velocity = clamp_vec3_length(
            self.joints[pelvis_idx].angular_velocity + pelvis_kick,
            MAX_ANGULAR_VELOCITY_RAD_S,
        );
    }

    /// Compute mass-weighted Center of Mass position and linear velocity across all 14 segments.
    #[must_use]
    pub fn compute_com(&self) -> (Vec3, Vec3) {
        let mut weighted_pos = Vec3::ZERO;
        let mut weighted_vel = Vec3::ZERO;
        let mut total_mass = 0.0_f32;
        for joint in &self.joints {
            let m = joint.segment.mass_kg();
            weighted_pos += joint.world_position * m;
            weighted_vel += joint.linear_velocity * m;
            total_mass += m;
        }
        if total_mass > 1e-6 {
            (weighted_pos / total_mass, weighted_vel / total_mass)
        } else {
            (self.root_position, self.root_velocity)
        }
    }

    /// Advance the active ragdoll by one deterministic 120 Hz fixed step.
    pub fn step_120hz(
        &mut self,
        desired_velocity: Vec3,
        desired_facing_yaw: f32,
        clips: &[MotionTargetClip],
        sdf: &dyn SdfContactQuery,
    ) {
        self.step(
            FIXED_DT_120HZ,
            desired_velocity,
            desired_facing_yaw,
            clips,
            sdf,
        );
    }

    /// Advance the active ragdoll by `dt` seconds.
    pub fn step(
        &mut self,
        dt: f32,
        desired_velocity: Vec3,
        desired_facing_yaw: f32,
        clips: &[MotionTargetClip],
        sdf: &dyn SdfContactQuery,
    ) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }

        self.facing_yaw = desired_facing_yaw;
        let forward = Vec3::new(self.facing_yaw.sin(), 0.0, self.facing_yaw.cos()).normalize();
        let right = Vec3::Y.cross(forward).normalize();

        // Advance cyclic gait phase based on horizontal speed.
        let horiz_speed = Vec2::new(self.root_velocity.x, self.root_velocity.z).length();
        let phase_rate = (horiz_speed * 0.45).clamp(0.0, 2.5);
        self.gait_phase = (self.gait_phase + phase_rate * dt).rem_euclid(1.0);

        // Sample ground height directly under the pelvis.
        let ground_y = sample_surface_y(
            self.root_position.x,
            self.root_position.z,
            self.root_position.y,
            sdf,
        );

        // 1. Update Capture-Point balance & stumble state machine.
        let (com_pos, com_vel) = self.compute_com();
        let pelvis_up = self.joints[HumanoidSegment::Pelvis.index()].world_rotation * Vec3::Y;
        let pelvis_upright_dot = pelvis_up.dot(Vec3::Y).clamp(-1.0, 1.0);
        self.balance.update(
            com_pos,
            com_vel,
            desired_velocity,
            self.left_foot_world,
            self.right_foot_world,
            self.left_foot_planted,
            self.right_foot_planted,
            ground_y,
            pelvis_upright_dot,
            dt,
        );

        // 2. Select motion-matched target pose and inertially blend into PD targets.
        let query = MotionFeatureQuery {
            velocity: desired_velocity,
            facing: forward,
            foot_phase: self.gait_phase,
        };
        let mut raw_targets = [Quat::IDENTITY; SEGMENT_COUNT];
        let mut target_pelvis_height = 0.91_f32;
        if let Some(matched) = select_best_pose_target(&query, clips, &self.motion_weights) {
            raw_targets = matched.target_rotations;
            target_pelvis_height = matched.target_pelvis_height;
            self.active_gait = matched.gait;
        }

        // Apply state-specific reflexes to target pose.
        match self.balance.state {
            LocomotionBalanceState::Balanced => {}
            LocomotionBalanceState::SteppingToRecover => {
                // Lean slightly into the recovery step and raise arms for angular momentum counter-balance.
                raw_targets[HumanoidSegment::LeftUpperArm.index()] = Quat::from_rotation_z(-0.45);
                raw_targets[HumanoidSegment::RightUpperArm.index()] = Quat::from_rotation_z(0.45);
            }
            LocomotionBalanceState::Stumbling => {
                raw_targets[HumanoidSegment::Spine.index()] = Quat::from_rotation_x(0.28);
                raw_targets[HumanoidSegment::LeftUpperArm.index()] = Quat::from_rotation_z(-0.85);
                raw_targets[HumanoidSegment::RightUpperArm.index()] = Quat::from_rotation_z(0.85);
                target_pelvis_height = 0.80;
            }
            LocomotionBalanceState::RagdollCollapse => {
                target_pelvis_height = HumanoidSegment::Pelvis.floor_clearance();
            }
            LocomotionBalanceState::GettingUp => {
                let p = self.balance.getup_progress.clamp(0.0, 1.0);
                let floor_h = HumanoidSegment::Pelvis.floor_clearance();
                target_pelvis_height = floor_h + (0.91 - floor_h) * smoothstep(p);
            }
        }

        // Smooth inertial blend into active PD targets.
        let blend_alpha = 1.0 - (-dt / self.inertial_blend_tau_s.max(1e-3)).exp();
        for (blended, &raw) in self
            .blended_target_rotations
            .iter_mut()
            .zip(raw_targets.iter())
        {
            *blended = blended.slerp(raw, blend_alpha).normalize();
        }
        self.blended_target_pelvis_height +=
            (target_pelvis_height - self.blended_target_pelvis_height) * blend_alpha;

        // 3. Root translational dynamics & protective stepping / ragdoll floor settling.
        self.step_root_and_feet(dt, desired_velocity, forward, right, ground_y, sdf);

        // 4. Solve SDF Contact Foot IK when upright or getting up, feeding exact leg targets into PD.
        if self.balance.state != LocomotionBalanceState::RagdollCollapse {
            let left_hip = self.root_position
                + self.joints[HumanoidSegment::Pelvis.index()].world_rotation
                    * HumanoidSegment::LeftThigh.rest_local_offset();
            let right_hip = self.root_position
                + self.joints[HumanoidSegment::Pelvis.index()].world_rotation
                    * HumanoidSegment::RightThigh.rest_local_offset();

            let left_ik = solve_foot_contact_ik(
                &FootIkInput {
                    hip_world_pos: left_hip,
                    desired_foot_world_pos: self.left_foot_world,
                    character_forward: forward,
                    ..FootIkInput::default()
                },
                sdf,
            );
            let right_ik = solve_foot_contact_ik(
                &FootIkInput {
                    hip_world_pos: right_hip,
                    desired_foot_world_pos: self.right_foot_world,
                    character_forward: forward,
                    ..FootIkInput::default()
                },
                sdf,
            );

            self.left_foot_world = left_ik.planted_foot_pos;
            self.right_foot_world = right_ik.planted_foot_pos;

            let ik_weight = if self.balance.state == LocomotionBalanceState::GettingUp {
                self.balance.getup_progress.clamp(0.0, 1.0)
            } else {
                0.75
            };
            self.blended_target_rotations[HumanoidSegment::LeftThigh.index()] = self
                .blended_target_rotations[HumanoidSegment::LeftThigh.index()]
            .slerp(left_ik.thigh_local_rotation, ik_weight);
            self.blended_target_rotations[HumanoidSegment::LeftShin.index()] = self
                .blended_target_rotations[HumanoidSegment::LeftShin.index()]
            .slerp(left_ik.shin_local_rotation, ik_weight);
            self.blended_target_rotations[HumanoidSegment::LeftFoot.index()] = self
                .blended_target_rotations[HumanoidSegment::LeftFoot.index()]
            .slerp(left_ik.foot_local_rotation, ik_weight);

            self.blended_target_rotations[HumanoidSegment::RightThigh.index()] = self
                .blended_target_rotations[HumanoidSegment::RightThigh.index()]
            .slerp(right_ik.thigh_local_rotation, ik_weight);
            self.blended_target_rotations[HumanoidSegment::RightShin.index()] = self
                .blended_target_rotations[HumanoidSegment::RightShin.index()]
            .slerp(right_ik.shin_local_rotation, ik_weight);
            self.blended_target_rotations[HumanoidSegment::RightFoot.index()] = self
                .blended_target_rotations[HumanoidSegment::RightFoot.index()]
            .slerp(right_ik.foot_local_rotation, ik_weight);
        }

        // 5. Step all 14 PD-torque joint actuators deterministically.
        let global_strength = self.balance.muscle_strength_scale();
        for i in 0..SEGMENT_COUNT {
            let mut target_rot = self.blended_target_rotations[i];
            if i == HumanoidSegment::Pelvis.index() {
                // Pelvis target includes character facing yaw.
                target_rot = (Quat::from_rotation_y(self.facing_yaw) * target_rot).normalize();
            }
            self.joints[i].step_pd_torque(target_rot, global_strength, dt);
        }

        // 6. Recompute forward kinematics for all 14 world transforms.
        self.recompute_forward_kinematics();
        self.tick = self.tick.wrapping_add(1);
    }

    fn step_root_and_feet(
        &mut self,
        dt: f32,
        desired_velocity: Vec3,
        _forward: Vec3,
        right: Vec3,
        ground_y: f32,
        sdf: &dyn SdfContactQuery,
    ) {
        let desired_xz = Vec3::new(desired_velocity.x, 0.0, desired_velocity.z);
        let floor_clearance = HumanoidSegment::Pelvis.floor_clearance();

        match self.balance.state {
            LocomotionBalanceState::Balanced => {
                // Smooth PD horizontal velocity tracking + vertical height spring.
                let accel_xz =
                    (desired_xz - Vec3::new(self.root_velocity.x, 0.0, self.root_velocity.z)) * 9.0;
                self.root_velocity.x += accel_xz.x * dt;
                self.root_velocity.z += accel_xz.z * dt;

                let target_y = ground_y + self.blended_target_pelvis_height;
                let y_err = target_y - self.root_position.y;
                let accel_y = y_err * 95.0 - self.root_velocity.y * 16.0;
                self.root_velocity.y += accel_y * dt;

                self.root_position += self.root_velocity * dt;

                // Keep feet tracking under hips during normal locomotion.
                let left_nominal = self.root_position - right * 0.11;
                let right_nominal = self.root_position + right * 0.11;
                self.left_foot_world.x +=
                    (left_nominal.x - self.left_foot_world.x) * (12.0 * dt).min(1.0);
                self.left_foot_world.z +=
                    (left_nominal.z - self.left_foot_world.z) * (12.0 * dt).min(1.0);
                self.right_foot_world.x +=
                    (right_nominal.x - self.right_foot_world.x) * (12.0 * dt).min(1.0);
                self.right_foot_world.z +=
                    (right_nominal.z - self.right_foot_world.z) * (12.0 * dt).min(1.0);
                self.left_foot_planted = true;
                self.right_foot_planted = true;
            }
            LocomotionBalanceState::SteppingToRecover | LocomotionBalanceState::Stumbling => {
                // Actively swing recovery foot toward Capture Point and apply stabilizing braking force.
                let target_xz = self.balance.recovery_step_target_xz;
                let step_rate = if self.balance.state == LocomotionBalanceState::SteppingToRecover {
                    14.0
                } else {
                    10.0
                };
                let step_alpha = (step_rate * dt).min(1.0);
                if self.balance.recovery_swing_left {
                    self.left_foot_world.x += (target_xz.x - self.left_foot_world.x) * step_alpha;
                    self.left_foot_world.z += (target_xz.y - self.left_foot_world.z) * step_alpha;
                    self.left_foot_planted = true;
                    self.right_foot_planted = true;
                } else {
                    self.right_foot_world.x += (target_xz.x - self.right_foot_world.x) * step_alpha;
                    self.right_foot_world.z += (target_xz.y - self.right_foot_world.z) * step_alpha;
                    self.left_foot_planted = true;
                    self.right_foot_planted = true;
                }

                // Planted recovery foot brakes disturbance velocity back toward desired velocity.
                let brake = if self.balance.state == LocomotionBalanceState::SteppingToRecover {
                    6.5
                } else {
                    3.2
                };
                let vel_err_xz =
                    desired_xz - Vec3::new(self.root_velocity.x, 0.0, self.root_velocity.z);
                self.root_velocity.x += vel_err_xz.x * brake * dt;
                self.root_velocity.z += vel_err_xz.z * brake * dt;

                // Maintain crouched pelvis height during recovery.
                let target_y = ground_y + self.blended_target_pelvis_height - 0.04;
                let y_err = target_y - self.root_position.y;
                self.root_velocity.y += (y_err * 80.0 - self.root_velocity.y * 14.0) * dt;
                self.root_position += self.root_velocity * dt;
            }
            LocomotionBalanceState::RagdollCollapse => {
                // Free-fall under gravity + SDF ground contact friction until settled.
                self.left_foot_planted = false;
                self.right_foot_planted = false;
                self.root_velocity.y -= GRAVITY_MPS2 * dt;
                self.root_position += self.root_velocity * dt;

                let sample = sdf.sample(self.root_position);
                let penetration = floor_clearance - sample.signed_distance;
                if penetration > 0.0 {
                    let n = if sample.normal.length_squared() > 1e-6 {
                        sample.normal.normalize()
                    } else {
                        Vec3::Y
                    };
                    self.root_position += n * penetration;
                    let vn = self.root_velocity.dot(n);
                    if vn < 0.0 {
                        // Low-restitution impact absorption.
                        self.root_velocity -= n * (1.08 * vn);
                    }
                    // Coulomb-style ground friction brings sliding ragdoll smoothly to rest.
                    let tangent_vel = self.root_velocity - n * self.root_velocity.dot(n);
                    let friction_decay = (-7.5 * dt).exp();
                    self.root_velocity =
                        n * self.root_velocity.dot(n) + tangent_vel * friction_decay;
                }

                // Keep feet trailing pelvis on ground.
                self.left_foot_world = Vec3::new(
                    self.root_position.x - right.x * 0.20,
                    ground_y,
                    self.root_position.z - right.z * 0.20,
                );
                self.right_foot_world = Vec3::new(
                    self.root_position.x + right.x * 0.20,
                    ground_y,
                    self.root_position.z + right.z * 0.20,
                );
            }
            LocomotionBalanceState::GettingUp => {
                // Smoothly lift pelvis back to standing height and damp residual drift.
                self.left_foot_planted = true;
                self.right_foot_planted = true;
                let damp = (-8.0 * dt).exp();
                self.root_velocity.x *= damp;
                self.root_velocity.z *= damp;

                let target_y = ground_y + self.blended_target_pelvis_height;
                let y_err = target_y - self.root_position.y;
                self.root_velocity.y += (y_err * 70.0 - self.root_velocity.y * 15.0) * dt;
                self.root_position += self.root_velocity * dt;

                // Plant feet neatly beneath pelvis as character rises.
                let left_nominal = self.root_position - right * 0.11;
                let right_nominal = self.root_position + right * 0.11;
                self.left_foot_world.x +=
                    (left_nominal.x - self.left_foot_world.x) * (8.0 * dt).min(1.0);
                self.left_foot_world.z +=
                    (left_nominal.z - self.left_foot_world.z) * (8.0 * dt).min(1.0);
                self.right_foot_world.x +=
                    (right_nominal.x - self.right_foot_world.x) * (8.0 * dt).min(1.0);
                self.right_foot_world.z +=
                    (right_nominal.z - self.right_foot_world.z) * (8.0 * dt).min(1.0);
            }
        }

        // Clamp velocities and ensure root never sinks below floor clearance.
        self.root_velocity = clamp_vec3_length(self.root_velocity, MAX_LINEAR_VELOCITY_MPS);
        let min_y = ground_y + floor_clearance;
        if self.root_position.y < min_y {
            self.root_position.y = min_y;
            if self.root_velocity.y < 0.0 {
                self.root_velocity.y = 0.0;
            }
        }
    }

    fn recompute_forward_kinematics(&mut self) {
        let pelvis_idx = HumanoidSegment::Pelvis.index();
        self.joints[pelvis_idx].world_position = self.root_position;
        self.joints[pelvis_idx].world_rotation = self.joints[pelvis_idx].local_rotation.normalize();
        self.joints[pelvis_idx].linear_velocity = self.root_velocity;

        for i in 1..SEGMENT_COUNT {
            let seg = HumanoidSegment::ALL[i];
            if let Some(parent) = seg.parent() {
                let p_idx = parent.index();
                let parent_pos = self.joints[p_idx].world_position;
                let parent_rot = self.joints[p_idx].world_rotation;
                let parent_vel = self.joints[p_idx].linear_velocity;
                let parent_ang_vel = self.joints[p_idx].angular_velocity;

                let world_offset = parent_rot * seg.rest_local_offset();
                self.joints[i].world_position = parent_pos + world_offset;
                self.joints[i].world_rotation =
                    (parent_rot * self.joints[i].local_rotation).normalize();
                self.joints[i].linear_velocity = parent_vel + parent_ang_vel.cross(world_offset);
            }
        }
    }

    /// Compute a bit-exact deterministic FNV-1a 64-bit digest of the entire rig state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u32 = |h: &mut u64, v: u32| {
            for b in v.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_f32 = |h: &mut u64, f: f32| {
            let canonical = if f == 0.0 { 0.0_f32 } else { f };
            mix_u32(h, canonical.to_bits());
        };
        let mix_vec3 = |h: &mut u64, v: Vec3| {
            mix_f32(h, v.x);
            mix_f32(h, v.y);
            mix_f32(h, v.z);
        };
        let mix_quat = |h: &mut u64, q: Quat| {
            mix_f32(h, q.x);
            mix_f32(h, q.y);
            mix_f32(h, q.z);
            mix_f32(h, q.w);
        };

        mix_vec3(&mut hash, self.root_position);
        mix_vec3(&mut hash, self.root_velocity);
        mix_vec3(&mut hash, self.left_foot_world);
        mix_vec3(&mut hash, self.right_foot_world);
        mix_u32(&mut hash, self.balance.state as u32);
        mix_u32(&mut hash, (self.tick & 0xffff_ffff) as u32);
        for joint in &self.joints {
            mix_quat(&mut hash, joint.local_rotation);
            mix_vec3(&mut hash, joint.angular_velocity);
            mix_vec3(&mut hash, joint.world_position);
            mix_vec3(&mut hash, joint.last_applied_torque);
        }
        hash
    }
}

fn clamp_vec3_length(v: Vec3, max_len: f32) -> Vec3 {
    let len_sq = v.length_squared();
    if len_sq > max_len * max_len {
        v * (max_len / len_sq.sqrt())
    } else {
        v
    }
}

fn cyclic_phase_distance(a: f32, b: f32) -> f32 {
    let diff = (a - b).abs();
    diff.min(1.0 - diff)
}

fn smoothstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn point_to_segment_distance_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let ab_len_sq = ab.length_squared();
    if ab_len_sq <= 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    p.distance(closest)
}

fn sample_surface_y(x: f32, z: f32, start_y: f32, sdf: &dyn SdfContactQuery) -> f32 {
    let mut probe = Vec3::new(x, start_y, z);
    for _ in 0..6 {
        let s = sdf.sample(probe);
        let ny = s.normal.y.abs().max(0.25);
        probe.y -= (s.signed_distance / ny).clamp(-1.0, 1.0);
        if s.signed_distance.abs() < 1e-4 {
            break;
        }
    }
    probe.y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pd_torque_tracking_converges_smoothly_with_bounded_torque_and_no_nan() {
        let mut joint = RagdollJointState::neutral(HumanoidSegment::LeftThigh, Vec3::ZERO);
        let target = Quat::from_rotation_x(-0.75) * Quat::from_rotation_z(0.25);
        let max_torque = joint.gains.max_torque;

        let initial_err = joint.local_rotation.angle_between(target);
        assert!(initial_err > 0.6);

        let mut peak_torque = 0.0_f32;
        for _ in 0..180 {
            joint.step_pd_torque(target, 1.0, FIXED_DT_120HZ);
            assert!(joint.local_rotation.is_finite());
            assert!(joint.angular_velocity.is_finite());
            assert!(joint.last_applied_torque.is_finite());

            let tau_mag = joint.last_applied_torque.length();
            assert!(
                tau_mag <= max_torque + 1e-3,
                "PD torque exceeded clamp: {tau_mag} > {max_torque}"
            );
            peak_torque = peak_torque.max(tau_mag);
        }

        let final_err = joint.local_rotation.angle_between(target);
        assert!(peak_torque > 10.0, "expected active PD drive torque");
        assert!(
            final_err < 0.02,
            "expected smooth convergence to target pose, got residual error {final_err:.4} rad"
        );
    }

    #[test]
    fn capture_point_balance_recovers_from_lateral_impulse() {
        let flat = FlatPlaneSdf { plane_y: 0.0 };
        let clips = default_locomotion_clip_library();
        let mut rig = ActiveRagdollRig::new(Vec3::ZERO);

        assert_eq!(rig.balance.state, LocomotionBalanceState::Balanced);

        // Apply a moderate lateral push (~2.3 m/s on 78 kg rig -> capture point ~0.71 m outside).
        rig.apply_external_impulse(Vec3::new(180.0, 0.0, 0.0), HumanoidSegment::Chest);

        let mut entered_stepping = false;
        let mut recovered_balanced = false;

        for _ in 0..360 {
            rig.step_120hz(Vec3::ZERO, 0.0, &clips, &flat);
            if rig.balance.state == LocomotionBalanceState::SteppingToRecover {
                entered_stepping = true;
            }
            if entered_stepping && rig.balance.state == LocomotionBalanceState::Balanced {
                recovered_balanced = true;
                break;
            }
            assert_ne!(
                rig.balance.state,
                LocomotionBalanceState::RagdollCollapse,
                "moderate lateral impulse should trigger recovery step, not full collapse"
            );
        }

        assert!(
            entered_stepping,
            "expected lateral impulse to trigger SteppingToRecover"
        );
        assert!(
            recovered_balanced,
            "expected rig to recover back to Balanced after stepping (final state: {:?})",
            rig.balance.state
        );
    }

    #[test]
    fn overwhelming_impulse_triggers_collapse_then_getup_once_settled() {
        let flat = FlatPlaneSdf { plane_y: 0.0 };
        let clips = default_locomotion_clip_library();
        let mut rig = ActiveRagdollRig::new(Vec3::ZERO);

        // Overwhelming lateral/rear impulse (~8.5 m/s) defeats balance immediately.
        rig.apply_external_impulse(Vec3::new(660.0, 30.0, 0.0), HumanoidSegment::Chest);

        let mut saw_collapse = false;
        let mut saw_getting_up = false;

        for _ in 0..720 {
            rig.step_120hz(Vec3::ZERO, 0.0, &clips, &flat);
            if rig.balance.state == LocomotionBalanceState::RagdollCollapse {
                saw_collapse = true;
            }
            if saw_collapse && rig.balance.state == LocomotionBalanceState::GettingUp {
                saw_getting_up = true;
                break;
            }
        }

        assert!(
            saw_collapse,
            "expected overwhelming impulse to trigger RagdollCollapse"
        );
        assert!(
            saw_getting_up,
            "expected collapsed rig to transition to GettingUp once linear velocity settles (state: {:?}, speed: {:.3})",
            rig.balance.state,
            rig.root_velocity.length()
        );
    }

    #[test]
    fn sdf_foot_contact_ik_plants_feet_on_sloped_and_stepped_terrain() {
        // 1. Sloped terrain (18 degrees upward along +Z).
        let slope = SlopedPlaneSdf::from_pitch_along_z(0.0, 0.314);
        let slope_z = 1.25;
        let expected_slope_y = slope.surface_y_at(0.11, slope_z);
        let slope_input = FootIkInput {
            hip_world_pos: Vec3::new(0.11, expected_slope_y + 0.85, slope_z),
            desired_foot_world_pos: Vec3::new(0.11, expected_slope_y + 0.12, slope_z),
            character_forward: Vec3::Z,
            ..FootIkInput::default()
        };
        let slope_sol = solve_foot_contact_ik(&slope_input, &slope);
        let slope_err = (slope_sol.planted_foot_pos.y - expected_slope_y).abs();
        assert!(
            slope_err < 0.01,
            "sloped foot height error {slope_err:.5} m exceeded 0.01 m"
        );
        assert!(
            slope_sol.ankle_pitch_rad > 0.20,
            "expected ankle pitch to align with uphill slope, got {:.4} rad",
            slope_sol.ankle_pitch_rad
        );
        assert!(
            slope_sol.knee_bend_rad >= slope_input.min_knee_bend_rad
                && slope_sol.knee_bend_rad <= slope_input.max_knee_bend_rad,
            "knee bend {:.4} rad escaped clamp",
            slope_sol.knee_bend_rad
        );

        // 2. Stepped staircase terrain (0.18 m risers every 0.32 m along +Z).
        let stairs = StaircaseSdf {
            base_y: 0.0,
            start_z: 0.50,
            tread_depth: 0.32,
            riser_height: 0.18,
            step_count: 8,
        };
        let stair_z = 1.30; // Step 3 -> 0.54 m high
        let expected_stair_y = stairs.surface_y_at(stair_z);
        let stair_input = FootIkInput {
            hip_world_pos: Vec3::new(-0.11, expected_stair_y + 0.82, stair_z),
            desired_foot_world_pos: Vec3::new(-0.11, expected_stair_y - 0.15, stair_z),
            character_forward: Vec3::Z,
            ..FootIkInput::default()
        };
        let stair_sol = solve_foot_contact_ik(&stair_input, &stairs);
        let stair_err = (stair_sol.planted_foot_pos.y - expected_stair_y).abs();
        assert!(
            stair_err < 0.01,
            "stair foot height error {stair_err:.5} m exceeded 0.01 m"
        );
        assert!(
            stair_sol.knee_bend_rad >= stair_input.min_knee_bend_rad
                && stair_sol.knee_bend_rad <= stair_input.max_knee_bend_rad,
            "stair knee bend {:.4} rad escaped clamp",
            stair_sol.knee_bend_rad
        );
    }

    #[test]
    fn motion_matching_selects_matching_gait_from_velocity_and_phase() {
        let clips = default_locomotion_clip_library();
        let weights = MotionFeatureWeights::default();

        let idle = select_best_pose_target(
            &MotionFeatureQuery {
                velocity: Vec3::new(0.0, 0.0, 0.05),
                facing: Vec3::Z,
                foot_phase: 0.0,
            },
            &clips,
            &weights,
        )
        .expect("idle match");
        assert_eq!(idle.gait, GaitKind::Idle);

        let walk = select_best_pose_target(
            &MotionFeatureQuery {
                velocity: Vec3::new(0.0, 0.0, 1.45),
                facing: Vec3::Z,
                foot_phase: 0.24,
            },
            &clips,
            &weights,
        )
        .expect("walk match");
        assert_eq!(walk.gait, GaitKind::Walk);
        assert_eq!(walk.clip_id, 2);

        let run = select_best_pose_target(
            &MotionFeatureQuery {
                velocity: Vec3::new(0.0, 0.0, 4.9),
                facing: Vec3::Z,
                foot_phase: 0.76,
            },
            &clips,
            &weights,
        )
        .expect("run match");
        assert_eq!(run.gait, GaitKind::Run);
        assert_eq!(run.clip_id, 5);
    }

    #[test]
    fn deterministic_120hz_bit_exact_across_identical_rigs_and_impulses() {
        let slope = SlopedPlaneSdf::from_pitch_along_z(0.0, 0.14);
        let clips = default_locomotion_clip_library();

        let mut rig_a = ActiveRagdollRig::new(Vec3::new(0.0, 0.0, 0.0));
        let mut rig_b = ActiveRagdollRig::new(Vec3::new(0.0, 0.0, 0.0));

        for tick in 0..360u32 {
            if tick == 45 {
                let push = Vec3::new(175.0, 10.0, -35.0);
                rig_a.apply_external_impulse(push, HumanoidSegment::Chest);
                rig_b.apply_external_impulse(push, HumanoidSegment::Chest);
            }
            if tick == 220 {
                let hit = Vec3::new(-620.0, 25.0, 40.0);
                rig_a.apply_external_impulse(hit, HumanoidSegment::Head);
                rig_b.apply_external_impulse(hit, HumanoidSegment::Head);
            }

            let desired_vel = if tick < 180 {
                Vec3::new(0.0, 0.0, 1.6)
            } else {
                Vec3::ZERO
            };
            rig_a.step_120hz(desired_vel, 0.0, &clips, &slope);
            rig_b.step_120hz(desired_vel, 0.0, &clips, &slope);
        }

        assert_eq!(
            rig_a.state_digest(),
            rig_b.state_digest(),
            "bit-exact 120 Hz determinism violated across identical rigs"
        );
        assert_eq!(
            rig_a.root_position.to_array().map(f32::to_bits),
            rig_b.root_position.to_array().map(f32::to_bits)
        );
        assert_eq!(rig_a.balance.state, rig_b.balance.state);
    }
}
