//! Euphoria-Style Active-Balance Ragdoll & Muscle-Driven Physics (`euphoria_ragdoll`).
//!
//! Deterministic, zero-allocation-per-step active ragdoll simulation (`MPL-2.0`) featuring
//! proportional-derivative (PD) muscle torque actuators, center-of-mass balance tracking,
//! automatic stumble recovery stepping, wall-brace arm reflexes, floor settling, and smooth
//! `GettingUp` blend handoff back to `MotionWarpingController`.
//!
//! **Consolidation Note:** For new unified RAGE/SDF reflexes, prefer
//! `foreplay_core::ragdoll_reflex_motion::{VehicleImpactReflex, CombatPartialPhysicsBlender, AnticipatoryZmpStepper}`
//! together with the live `rapier3d` SDF/contextual break adapters in this module.

use bevy_math::{Quat, Vec3};
use foreplay_core::metahuman_contextual::{
    ContextualAnimScene, ContextualSceneEval, ContextualTransform,
};
use foreplay_core::ragdoll_reflex_motion::{
    LimbGroup, SdfAffordanceGrasper, SdfGrabSolution, SdfGrabTarget, SdfWorldSample,
    VehicleImpactInput, VehicleImpactOutput, VehicleImpactReflex, VehicleReflexStepInput,
};
use rapier3d::parry::shape::{Ball, Capsule, Cuboid, HalfSpace, TypedShape};
use rapier3d::prelude as r3d;

/// Number of articulated limbs in the active ragdoll rig.
pub const LIMB_COUNT: usize = 7;

/// Identifier for each articulated limb in the 7-part active ragdoll hierarchy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RagdollLimbId {
    Pelvis = 0,
    Torso = 1,
    Head = 2,
    LeftArm = 3,
    RightArm = 4,
    LeftLeg = 5,
    RightLeg = 6,
}

impl RagdollLimbId {
    /// All 7 limbs in topological parent-before-child order.
    pub const ALL: [Self; LIMB_COUNT] = [
        Self::Pelvis,
        Self::Torso,
        Self::Head,
        Self::LeftArm,
        Self::RightArm,
        Self::LeftLeg,
        Self::RightLeg,
    ];

    /// Dense array index in `0..LIMB_COUNT`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Parent limb in the skeletal tree, or `None` for the root [`Self::Pelvis`].
    #[must_use]
    pub const fn parent(self) -> Option<Self> {
        match self {
            Self::Pelvis => None,
            Self::Torso | Self::LeftLeg | Self::RightLeg => Some(Self::Pelvis),
            Self::Head | Self::LeftArm | Self::RightArm => Some(Self::Torso),
        }
    }

    /// Standing rest offset of this limb relative to the floor support origin `(x, floor_y, z)`.
    #[must_use]
    pub const fn standing_offset_from_floor(self) -> Vec3 {
        match self {
            Self::Pelvis => Vec3::new(0.0, 0.95, 0.0),
            Self::Torso => Vec3::new(0.0, 1.35, 0.0),
            Self::Head => Vec3::new(0.0, 1.72, 0.0),
            Self::LeftArm => Vec3::new(-0.34, 1.30, 0.0),
            Self::RightArm => Vec3::new(0.34, 1.30, 0.0),
            Self::LeftLeg => Vec3::new(-0.14, 0.48, 0.0),
            Self::RightLeg => Vec3::new(0.14, 0.48, 0.0),
        }
    }

    /// Rest vector from this limb's parent to this limb in the standing pose.
    #[must_use]
    pub const fn rest_offset_from_parent(self) -> Vec3 {
        match self {
            Self::Pelvis => Vec3::ZERO,
            Self::Torso => Vec3::new(0.0, 0.40, 0.0),
            Self::Head => Vec3::new(0.0, 0.37, 0.0),
            Self::LeftArm => Vec3::new(-0.34, -0.05, 0.0),
            Self::RightArm => Vec3::new(0.34, -0.05, 0.0),
            Self::LeftLeg => Vec3::new(-0.14, -0.47, 0.0),
            Self::RightLeg => Vec3::new(0.14, -0.47, 0.0),
        }
    }

    /// Default anatomical mass in kilograms (sums to `80.0 kg`).
    #[must_use]
    pub const fn default_mass_kg(self) -> f32 {
        match self {
            Self::Pelvis => 16.0,
            Self::Torso => 26.0,
            Self::Head => 5.0,
            Self::LeftArm | Self::RightArm => 4.5,
            Self::LeftLeg | Self::RightLeg => 12.0,
        }
    }

    /// Approximate rotational inertia scalar (`kg·m²`) for PD muscle integration.
    #[must_use]
    pub const fn rotational_inertia(self) -> f32 {
        match self {
            Self::Pelvis => 0.85,
            Self::Torso => 1.20,
            Self::Head => 0.25,
            Self::LeftArm | Self::RightArm => 0.35,
            Self::LeftLeg | Self::RightLeg => 0.75,
        }
    }

    /// Collision clearance radius from the floor in meters.
    #[must_use]
    pub const fn floor_clearance(self) -> f32 {
        match self {
            Self::Pelvis => 0.22,
            Self::Torso => 0.24,
            Self::Head => 0.14,
            Self::LeftArm | Self::RightArm => 0.10,
            Self::LeftLeg | Self::RightLeg => 0.12,
        }
    }
}

/// Physical state of a single ragdoll limb.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RagdollLimbState {
    pub id: RagdollLimbId,
    pub position: Vec3,
    pub velocity: Vec3,
    pub angle_rad: Vec3,
    pub angular_vel: Vec3,
    pub mass_kg: f32,
}

impl RagdollLimbState {
    /// Construct a limb at rest in its standing pose above `floor_origin`.
    #[must_use]
    pub fn standing(id: RagdollLimbId, floor_origin: Vec3) -> Self {
        Self {
            id,
            position: floor_origin + id.standing_offset_from_floor(),
            velocity: Vec3::ZERO,
            angle_rad: Vec3::ZERO,
            angular_vel: Vec3::ZERO,
            mass_kg: id.default_mass_kg(),
        }
    }
}

/// Proportional-derivative (PD) joint muscle actuator parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PdMuscleConfig {
    pub stiffness_kp: f32,
    pub damping_kd: f32,
    pub max_torque: f32,
    pub muscle_strength_scale: f32,
}

impl Default for PdMuscleConfig {
    fn default() -> Self {
        Self {
            stiffness_kp: 120.0,
            damping_kd: 24.0,
            max_torque: 180.0,
            muscle_strength_scale: 1.0,
        }
    }
}

impl PdMuscleConfig {
    /// Compute clamped, NaN-safe PD muscle torque driving `current_angle` toward `target_angle`.
    #[must_use]
    pub fn compute_torque(
        &self,
        current_angle: Vec3,
        target_angle: Vec3,
        angular_vel: Vec3,
    ) -> Vec3 {
        if !current_angle.is_finite()
            || !target_angle.is_finite()
            || !angular_vel.is_finite()
            || !self.stiffness_kp.is_finite()
            || !self.damping_kd.is_finite()
            || !self.max_torque.is_finite()
            || !self.muscle_strength_scale.is_finite()
        {
            return Vec3::ZERO;
        }

        let kp = self.stiffness_kp.max(0.0);
        let kd = self.damping_kd.max(0.0);
        let torque_limit = self.max_torque.max(0.0) * self.muscle_strength_scale.max(0.0);
        if torque_limit <= 0.0 || !torque_limit.is_finite() {
            return Vec3::ZERO;
        }

        let angle_error = target_angle - current_angle;
        let raw_torque = angle_error * kp - angular_vel * kd;
        if !raw_torque.is_finite() {
            return Vec3::ZERO;
        }

        let clamped = raw_torque.clamp_length_max(torque_limit);
        if clamped.is_finite() {
            clamped
        } else {
            Vec3::ZERO
        }
    }
}

/// High-level balance and recovery state of the active ragdoll.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum BalanceState {
    Balanced,
    Stumbling,
    BracingAgainstWall,
    Fallen,
    GettingUp { blend_alpha: f32 },
}

/// Zero-allocation per-step telemetry and handoff receipt emitted by [`ActiveRagdollController::step`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ActiveRagdollReceipt {
    pub balance_state: BalanceState,
    pub center_of_mass: Vec3,
    pub com_horizontal_offset: f32,
    pub support_center: Vec3,
    pub recovery_step_target: Option<Vec3>,
    pub brace_hand_target: Option<Vec3>,
    pub bracing_arm: Option<RagdollLimbId>,
    pub pelvis_speed: f32,
    pub getup_blend_alpha: f32,
    pub ready_for_motion_warping_handoff: bool,
    pub applied_muscle_torques: [Vec3; LIMB_COUNT],
}

/// Euphoria-style active-balance ragdoll controller with PD muscle torques,
/// stumble recovery stepping, wall-brace reflexes, and `GettingUp` blend handoff.
#[deprecated(
    since = "1.1.0",
    note = "Prefer foreplay_core::ragdoll_reflex_motion::{VehicleImpactReflex, CombatPartialPhysicsBlender, AnticipatoryZmpStepper} + foreplay_physics::euphoria_ragdoll for unified RAGE/SDF reflexes"
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ActiveRagdollController {
    pub limbs: [RagdollLimbState; LIMB_COUNT],
    pub muscle_config: PdMuscleConfig,
    pub balance_state: BalanceState,
    pub support_center: Vec3,
    pub brace_hand_target: Option<Vec3>,
    pub support_radius: f32,
    pub fall_com_offset_threshold: f32,
    pub wall_reach_distance: f32,
    pub settle_speed_threshold: f32,
    pub getup_duration_secs: f32,
    pub gravity: Vec3,
    bracing_arm: Option<RagdollLimbId>,
    recovery_step_target: Option<Vec3>,
    settled_elapsed_secs: f32,
}

#[allow(deprecated)]
impl Default for ActiveRagdollController {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

#[allow(deprecated)]
impl ActiveRagdollController {
    /// Construct a balanced standing active ragdoll at `floor_origin`.
    #[must_use]
    pub fn new(floor_origin: Vec3) -> Self {
        let origin = if floor_origin.is_finite() {
            floor_origin
        } else {
            Vec3::ZERO
        };

        let limbs = [
            RagdollLimbState::standing(RagdollLimbId::Pelvis, origin),
            RagdollLimbState::standing(RagdollLimbId::Torso, origin),
            RagdollLimbState::standing(RagdollLimbId::Head, origin),
            RagdollLimbState::standing(RagdollLimbId::LeftArm, origin),
            RagdollLimbState::standing(RagdollLimbId::RightArm, origin),
            RagdollLimbState::standing(RagdollLimbId::LeftLeg, origin),
            RagdollLimbState::standing(RagdollLimbId::RightLeg, origin),
        ];

        Self {
            limbs,
            muscle_config: PdMuscleConfig::default(),
            balance_state: BalanceState::Balanced,
            support_center: origin,
            brace_hand_target: None,
            support_radius: 0.25,
            fall_com_offset_threshold: 0.85,
            wall_reach_distance: 1.1,
            settle_speed_threshold: 0.35,
            getup_duration_secs: 0.85,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            bracing_arm: None,
            recovery_step_target: None,
            settled_elapsed_secs: 0.0,
        }
    }

    /// Borrow a limb by [`RagdollLimbId`].
    #[must_use]
    pub const fn limb(&self, id: RagdollLimbId) -> &RagdollLimbState {
        &self.limbs[id.index()]
    }

    /// Compute mass-weighted world-space center of mass across all 7 limbs.
    #[must_use]
    pub fn center_of_mass(&self) -> Vec3 {
        let mut weighted_pos = Vec3::ZERO;
        let mut total_mass = 0.0_f32;
        for limb in &self.limbs {
            let m = limb.mass_kg.max(0.0);
            weighted_pos += limb.position * m;
            total_mass += m;
        }
        if total_mass > 1e-6 {
            weighted_pos / total_mass
        } else {
            self.limbs[RagdollLimbId::Pelvis.index()].position
        }
    }

    /// Compute mass-weighted linear velocity of the center of mass.
    #[must_use]
    pub fn center_of_mass_velocity(&self) -> Vec3 {
        let mut weighted_vel = Vec3::ZERO;
        let mut total_mass = 0.0_f32;
        for limb in &self.limbs {
            let m = limb.mass_kg.max(0.0);
            weighted_vel += limb.velocity * m;
            total_mass += m;
        }
        if total_mass > 1e-6 {
            weighted_vel / total_mass
        } else {
            self.limbs[RagdollLimbId::Pelvis.index()].velocity
        }
    }

    /// Complete handoff back to `MotionWarpingController` once `GettingUp` reaches `blend_alpha == 1.0`.
    pub fn complete_handoff(&mut self) {
        if let BalanceState::GettingUp { blend_alpha } = self.balance_state
            && blend_alpha >= 1.0 - 1e-4
        {
            self.balance_state = BalanceState::Balanced;
            self.brace_hand_target = None;
            self.bracing_arm = None;
            self.recovery_step_target = None;
            self.settled_elapsed_secs = 0.0;
        }
    }

    /// Apply a localized world-space hit impulse (`N·s`) to `limb` with realistic momentum
    /// coupling and anatomical torque reaction (e.g., shoulder hits twist the torso, leg hits
    /// sweep the support base and trigger a stumble).
    pub fn apply_hit_impulse(&mut self, limb: RagdollLimbId, world_impulse: Vec3) {
        if !world_impulse.is_finite() {
            return;
        }
        let impulse_mag = world_impulse.length();
        if impulse_mag <= 1e-6 {
            return;
        }

        let com = self.center_of_mass();
        let idx = limb.index();
        let limb_mass = self.limbs[idx].mass_kg.max(0.1);
        let limb_pos = self.limbs[idx].position;

        // Direct linear momentum on the struck limb (capped slightly for extreme light-limb impacts)
        let direct_dv = world_impulse / limb_mass;
        self.limbs[idx].velocity += direct_dv;

        // Lever-arm torque reaction around the center of mass
        let lever_arm = limb_pos - com;
        let torque_impulse = lever_arm.cross(world_impulse);
        let limb_inertia = limb.rotational_inertia();
        self.limbs[idx].angular_vel += torque_impulse / limb_inertia;

        // Anatomical coupling across the rig
        let torso_idx = RagdollLimbId::Torso.index();
        let pelvis_idx = RagdollLimbId::Pelvis.index();

        match limb {
            RagdollLimbId::LeftArm | RagdollLimbId::RightArm => {
                // Shoulder/arm hit twists the torso around Y and pushes upper body laterally
                let torso_mass = self.limbs[torso_idx].mass_kg.max(1.0);
                let pelvis_mass = self.limbs[pelvis_idx].mass_kg.max(1.0);
                let torso_inertia = RagdollLimbId::Torso.rotational_inertia();

                self.limbs[torso_idx].velocity += (world_impulse * 0.65) / torso_mass;
                self.limbs[pelvis_idx].velocity += (world_impulse * 0.45) / pelvis_mass;

                // Ensure pronounced yaw twist even if hit is purely lateral
                let side_sign = if limb == RagdollLimbId::RightArm {
                    1.0
                } else {
                    -1.0
                };
                let extra_yaw = Vec3::new(0.0, side_sign * impulse_mag * 0.035, 0.0);
                self.limbs[torso_idx].angular_vel +=
                    (torque_impulse * 0.55 + extra_yaw) / torso_inertia;

                if impulse_mag >= 35.0 && self.balance_state == BalanceState::Balanced {
                    self.balance_state = BalanceState::Stumbling;
                }
            }
            RagdollLimbId::LeftLeg | RagdollLimbId::RightLeg => {
                // Leg sweep destabilizes the stance and pitches the torso
                let pelvis_mass = self.limbs[pelvis_idx].mass_kg.max(1.0);
                let torso_inertia = RagdollLimbId::Torso.rotational_inertia();
                self.limbs[pelvis_idx].velocity += (world_impulse * 0.50) / pelvis_mass;
                self.limbs[torso_idx].angular_vel += (torque_impulse * 0.45) / torso_inertia;

                if impulse_mag >= 25.0 && self.balance_state == BalanceState::Balanced {
                    self.balance_state = BalanceState::Stumbling;
                }
            }
            RagdollLimbId::Head => {
                let torso_mass = self.limbs[torso_idx].mass_kg.max(1.0);
                let torso_inertia = RagdollLimbId::Torso.rotational_inertia();
                self.limbs[torso_idx].velocity += (world_impulse * 0.55) / torso_mass;
                self.limbs[torso_idx].angular_vel += (torque_impulse * 0.40) / torso_inertia;

                if impulse_mag >= 40.0 && self.balance_state == BalanceState::Balanced {
                    self.balance_state = BalanceState::Stumbling;
                }
            }
            RagdollLimbId::Torso | RagdollLimbId::Pelvis => {
                // Core impact transfers broadly across the body
                let total_core_mass =
                    (self.limbs[pelvis_idx].mass_kg + self.limbs[torso_idx].mass_kg).max(1.0);
                let shared_dv = (world_impulse * 0.65) / total_core_mass;
                for other in &mut self.limbs {
                    if other.id != limb {
                        other.velocity += shared_dv;
                    }
                }
                let torso_inertia = RagdollLimbId::Torso.rotational_inertia();
                let tilt_axis = Vec3::Y.cross(world_impulse).normalize_or_zero();
                self.limbs[torso_idx].angular_vel +=
                    (torque_impulse * 0.35 + tilt_axis * (impulse_mag * 0.025)) / torso_inertia;

                if impulse_mag >= 220.0 {
                    // Heavy knockdown impulse immediately overwhelms stance
                    self.balance_state = BalanceState::Fallen;
                    self.brace_hand_target = None;
                    self.bracing_arm = None;
                    self.recovery_step_target = None;
                    self.settled_elapsed_secs = 0.0;
                } else if impulse_mag >= 45.0 && self.balance_state == BalanceState::Balanced {
                    self.balance_state = BalanceState::Stumbling;
                }
            }
        }
    }

    /// Advance the active ragdoll by `dt_secs` against a horizontal floor at `floor_y`
    /// and an optional nearby wall `(wall_point, wall_normal)`.
    ///
    /// Performs zero heap allocations.
    pub fn step(
        &mut self,
        dt_secs: f32,
        floor_y: f32,
        nearby_wall: Option<(Vec3, Vec3)>,
    ) -> ActiveRagdollReceipt {
        let floor_y = if floor_y.is_finite() { floor_y } else { 0.0 };
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return self.build_receipt([Vec3::ZERO; LIMB_COUNT]);
        }
        let dt = dt_secs.min(0.05);

        // 1. Evaluate balance state transitions from COM vs support_center and wall proximity
        let pre_com = self.center_of_mass();
        let pre_com_vel = self.center_of_mass_velocity();
        let pre_horiz_offset = Vec3::new(
            pre_com.x - self.support_center.x,
            0.0,
            pre_com.z - self.support_center.z,
        );
        let pre_horiz_dist = pre_horiz_offset.length();

        match self.balance_state {
            BalanceState::Balanced => {
                self.brace_hand_target = None;
                self.bracing_arm = None;
                self.recovery_step_target = None;

                if pre_horiz_dist > self.support_radius {
                    self.balance_state = BalanceState::Stumbling;
                }
            }
            BalanceState::Stumbling => {
                // Compute automatic recovery step foot target in the direction of COM drift
                let lead_pos = Vec3::new(
                    pre_com.x + pre_com_vel.x * 0.25,
                    floor_y,
                    pre_com.z + pre_com_vel.z * 0.25,
                );
                self.recovery_step_target = Some(lead_pos);

                // Check for wall-brace reflex within arm reach (< 1.1 m)
                if let Some((arm_id, target)) = self.find_wall_brace_target(nearby_wall) {
                    self.balance_state = BalanceState::BracingAgainstWall;
                    self.brace_hand_target = Some(target);
                    self.bracing_arm = Some(arm_id);
                } else {
                    self.brace_hand_target = None;
                    self.bracing_arm = None;

                    let pelvis_y = self.limbs[RagdollLimbId::Pelvis.index()].position.y;
                    let torso_tilt = self.limbs[RagdollLimbId::Torso.index()].angle_rad.length();
                    let com_horiz_speed = Vec3::new(pre_com_vel.x, 0.0, pre_com_vel.z).length();

                    if pelvis_y <= floor_y + 0.50
                        || pre_horiz_dist > self.fall_com_offset_threshold
                        || (torso_tilt > 1.05 && com_horiz_speed > 2.2)
                    {
                        self.balance_state = BalanceState::Fallen;
                        self.recovery_step_target = None;
                        self.settled_elapsed_secs = 0.0;
                    } else if pre_horiz_dist <= self.support_radius * 0.75 && com_horiz_speed < 0.35
                    {
                        self.balance_state = BalanceState::Balanced;
                        self.recovery_step_target = None;
                    }
                }
            }
            BalanceState::BracingAgainstWall => {
                if let Some((arm_id, target)) = self.find_wall_brace_target(nearby_wall) {
                    self.brace_hand_target = Some(target);
                    self.bracing_arm = Some(arm_id);
                } else {
                    self.balance_state = BalanceState::Stumbling;
                    self.brace_hand_target = None;
                    self.bracing_arm = None;
                }
            }
            BalanceState::Fallen => {
                self.brace_hand_target = None;
                self.bracing_arm = None;
                self.recovery_step_target = None;
            }
            BalanceState::GettingUp { .. } => {
                self.brace_hand_target = None;
                self.bracing_arm = None;
                self.recovery_step_target = None;
            }
        }

        // 2. Compute PD muscle torques and integrate limb angular dynamics
        let target_angles = self.compute_target_angles();
        let strength_mult = match self.balance_state {
            BalanceState::Balanced => 1.0,
            BalanceState::Stumbling => 0.75,
            BalanceState::BracingAgainstWall => 0.85,
            BalanceState::Fallen => 0.15,
            BalanceState::GettingUp { blend_alpha } => 0.35 + 0.65 * blend_alpha.clamp(0.0, 1.0),
        };
        let scaled_muscle = PdMuscleConfig {
            muscle_strength_scale: self.muscle_config.muscle_strength_scale * strength_mult,
            ..self.muscle_config
        };

        let mut applied_torques = [Vec3::ZERO; LIMB_COUNT];
        for i in 0..LIMB_COUNT {
            let limb = &mut self.limbs[i];
            let torque =
                scaled_muscle.compute_torque(limb.angle_rad, target_angles[i], limb.angular_vel);
            applied_torques[i] = torque;

            let inertia = limb.id.rotational_inertia();
            let angular_acc = torque / inertia;
            let passive_damping = (-1.5 * dt).exp();
            limb.angular_vel = (limb.angular_vel + angular_acc * dt) * passive_damping;
            limb.angle_rad =
                (limb.angle_rad + limb.angular_vel * dt).clamp(Vec3::splat(-1.8), Vec3::splat(1.8));
        }

        // 3. Integrate linear dynamics according to current BalanceState
        match self.balance_state {
            BalanceState::Balanced => {
                self.integrate_upright_dynamics(dt, floor_y, 1.0, 6.0);
            }
            BalanceState::Stumbling => {
                self.integrate_upright_dynamics(dt, floor_y, 0.55, 2.2);
                // Gently shift support center toward recovery step target
                if let Some(step_target) = self.recovery_step_target {
                    let step_rate = (2.5 * dt).min(1.0);
                    self.support_center = self.support_center.lerp(step_target, step_rate);
                }
            }
            BalanceState::BracingAgainstWall => {
                self.integrate_upright_dynamics(dt, floor_y, 0.80, 4.5);
                if let (Some(arm_id), Some(wall_target)) =
                    (self.bracing_arm, self.brace_hand_target)
                {
                    // Pull bracing arm toward wall contact point
                    let arm_idx = arm_id.index();
                    let to_wall = wall_target - self.limbs[arm_idx].position;
                    let arm_accel = to_wall * 45.0 - self.limbs[arm_idx].velocity * 9.0;
                    self.limbs[arm_idx].velocity += arm_accel * dt;
                    self.limbs[arm_idx].position += self.limbs[arm_idx].velocity * dt * 0.25;

                    // Apply wall-normal reaction arresting velocity into the wall
                    if let Some((_, raw_normal)) = nearby_wall {
                        let normal = raw_normal.normalize_or_zero();
                        if normal.length_squared() > 0.5 {
                            for limb in &mut self.limbs {
                                let into_wall = limb.velocity.dot(normal);
                                if into_wall < 0.0 {
                                    limb.velocity -= normal * into_wall * (10.0 * dt).min(1.0);
                                }
                            }
                        }
                    }
                }
            }
            BalanceState::Fallen => {
                self.integrate_fallen_dynamics(dt, floor_y);
            }
            BalanceState::GettingUp { blend_alpha } => {
                let duration = self.getup_duration_secs.max(0.05);
                let next_alpha = (blend_alpha + dt / duration).clamp(0.0, 1.0);
                self.balance_state = BalanceState::GettingUp {
                    blend_alpha: next_alpha,
                };
                self.integrate_getup_blend(dt, floor_y, next_alpha);
            }
        }

        // 4. Enforce skeletal parent-child distance constraints (zero allocation, single pass)
        self.enforce_skeletal_cohesion(dt);

        // 5. Enforce floor contact constraint across all limbs
        self.enforce_floor_contacts(dt, floor_y);

        // 6. Check Fallen -> GettingUp transition once pelvis hits floor_y and settles
        if self.balance_state == BalanceState::Fallen {
            let pelvis = self.limbs[RagdollLimbId::Pelvis.index()];
            let pelvis_clearance = RagdollLimbId::Pelvis.floor_clearance();
            let pelvis_on_floor = pelvis.position.y <= floor_y + pelvis_clearance + 0.08;
            let pelvis_speed = pelvis.velocity.length();

            if pelvis_on_floor && pelvis_speed < self.settle_speed_threshold {
                self.settled_elapsed_secs += dt;
                if self.settled_elapsed_secs >= 0.05 {
                    self.support_center = Vec3::new(pelvis.position.x, floor_y, pelvis.position.z);
                    self.balance_state = BalanceState::GettingUp { blend_alpha: 0.0 };
                    self.settled_elapsed_secs = 0.0;
                }
            } else {
                self.settled_elapsed_secs = 0.0;
            }
        }

        self.build_receipt(applied_torques)
    }

    /// Determine whether a nearby wall is within arm reach (`< wall_reach_distance`) and return
    /// the closest arm and world-space brace target.
    #[must_use]
    fn find_wall_brace_target(
        &self,
        nearby_wall: Option<(Vec3, Vec3)>,
    ) -> Option<(RagdollLimbId, Vec3)> {
        let (wall_point, wall_normal) = nearby_wall?;
        if !wall_point.is_finite() || !wall_normal.is_finite() {
            return None;
        }

        let left_pos = self.limbs[RagdollLimbId::LeftArm.index()].position;
        let right_pos = self.limbs[RagdollLimbId::RightArm.index()].position;
        let torso_pos = self.limbs[RagdollLimbId::Torso.index()].position;

        let left_dist = left_pos.distance(wall_point);
        let right_dist = right_pos.distance(wall_point);
        let torso_dist = torso_pos.distance(wall_point);

        let (nearest_arm, arm_dist) = if left_dist <= right_dist {
            (RagdollLimbId::LeftArm, left_dist)
        } else {
            (RagdollLimbId::RightArm, right_dist)
        };

        if arm_dist < self.wall_reach_distance || torso_dist < self.wall_reach_distance {
            Some((nearest_arm, wall_point))
        } else {
            None
        }
    }

    /// Compute target joint angles for the current balance state.
    #[must_use]
    fn compute_target_angles(&self) -> [Vec3; LIMB_COUNT] {
        let mut targets = [Vec3::ZERO; LIMB_COUNT];

        match self.balance_state {
            BalanceState::Balanced | BalanceState::Fallen | BalanceState::GettingUp { .. } => {}
            BalanceState::Stumbling => {
                // Counter-lean torso slightly opposite to horizontal velocity
                let vel = self.center_of_mass_velocity();
                let lean = Vec3::new(
                    (vel.z * 0.08).clamp(-0.35, 0.35),
                    0.0,
                    (-vel.x * 0.08).clamp(-0.35, 0.35),
                );
                targets[RagdollLimbId::Torso.index()] = lean;
            }
            BalanceState::BracingAgainstWall => {
                if let (Some(arm), Some(target)) = (self.bracing_arm, self.brace_hand_target) {
                    let torso_pos = self.limbs[RagdollLimbId::Torso.index()].position;
                    let dir = (target - torso_pos).normalize_or_zero();
                    targets[arm.index()] = Vec3::new(dir.y * 0.8, dir.x * 0.9, dir.z * 0.8);
                }
            }
        }

        targets
    }

    /// Integrate active-stance linear dynamics (ground support + horizontal damping).
    fn integrate_upright_dynamics(
        &mut self,
        dt: f32,
        floor_y: f32,
        support_strength: f32,
        horizontal_drag: f32,
    ) {
        let pelvis_idx = RagdollLimbId::Pelvis.index();
        let target_pelvis_y = floor_y + RagdollLimbId::Pelvis.standing_offset_from_floor().y;

        // Upward stance support spring on pelvis countering gravity
        let pelvis_y_err = target_pelvis_y - self.limbs[pelvis_idx].position.y;
        let support_acc_y =
            (pelvis_y_err * 95.0 - self.limbs[pelvis_idx].velocity.y * 14.0 - self.gravity.y)
                * support_strength;

        let drag = (-horizontal_drag * dt).exp();

        for i in 0..LIMB_COUNT {
            let limb = &mut self.limbs[i];
            let mut acc = self.gravity;
            if i == pelvis_idx {
                acc.y += support_acc_y;
            } else {
                // Partial anti-gravity support transmitted through active stance muscles
                acc.y -= self.gravity.y * (0.85 * support_strength);
            }

            limb.velocity += acc * dt;
            limb.velocity.x *= drag;
            limb.velocity.z *= drag;
            limb.position += limb.velocity * dt;
        }
    }

    /// Integrate passive ragdoll fall under full gravity.
    fn integrate_fallen_dynamics(&mut self, dt: f32, floor_y: f32) {
        let air_drag = (-0.35 * dt).exp();
        for limb in &mut self.limbs {
            limb.velocity += self.gravity * dt;
            limb.velocity *= air_drag;
            limb.position += limb.velocity * dt;

            // Floor friction when touching the ground
            let clearance = limb.id.floor_clearance();
            if limb.position.y <= floor_y + clearance + 0.04 {
                let floor_friction = (-8.5 * dt).exp();
                limb.velocity.x *= floor_friction;
                limb.velocity.z *= floor_friction;
            }
        }
    }

    /// Smoothly blend limb poses toward a balanced standing stance over `support_center`.
    fn integrate_getup_blend(&mut self, dt: f32, floor_y: f32, blend_alpha: f32) {
        let anchor = Vec3::new(self.support_center.x, floor_y, self.support_center.z);
        // Smoothstep-weighted blend factor so handoff accelerates gently and locks cleanly at 1.0
        let smooth_alpha = blend_alpha * blend_alpha * (3.0 - 2.0 * blend_alpha);
        let pos_rate = (4.0 + 16.0 * smooth_alpha) * dt;
        let alpha_step = pos_rate.clamp(0.0, 1.0);
        let vel_damping = (-(6.0 + 10.0 * smooth_alpha) * dt).exp();

        for limb in &mut self.limbs {
            let standing_target = anchor + limb.id.standing_offset_from_floor();
            if blend_alpha >= 1.0 - 1e-4 {
                limb.position = standing_target;
                limb.velocity = Vec3::ZERO;
                limb.angle_rad = Vec3::ZERO;
                limb.angular_vel = Vec3::ZERO;
            } else {
                limb.position = limb.position.lerp(standing_target, alpha_step);
                limb.velocity *= vel_damping;
                limb.angle_rad = limb.angle_rad.lerp(Vec3::ZERO, alpha_step);
                limb.angular_vel *= vel_damping;
            }
        }
    }

    /// Maintain parent-child skeletal attachment without heap allocations.
    fn enforce_skeletal_cohesion(&mut self, dt: f32) {
        let stiffness = match self.balance_state {
            BalanceState::Fallen => 14.0,
            BalanceState::GettingUp { .. } => 24.0,
            _ => 32.0,
        };
        let blend = (stiffness * dt).clamp(0.0, 0.85);

        for i in 1..LIMB_COUNT {
            let id = RagdollLimbId::ALL[i];
            let Some(parent_id) = id.parent() else {
                continue;
            };
            let parent_pos = self.limbs[parent_id.index()].position;
            let parent_vel = self.limbs[parent_id.index()].velocity;
            let rest_offset = id.rest_offset_from_parent();
            let rest_len = rest_offset.length().max(0.05);

            // In Fallen mode, keep distance within anatomical bone length; in upright modes,
            // pull softly toward the standing offset relative to parent.
            if self.balance_state == BalanceState::Fallen {
                let delta = self.limbs[i].position - parent_pos;
                let dist = delta.length();
                if dist > rest_len * 1.15 {
                    let dir = delta / dist;
                    let clamped_pos = parent_pos + dir * (rest_len * 1.15);
                    self.limbs[i].position = self.limbs[i].position.lerp(clamped_pos, blend);
                    self.limbs[i].velocity = self.limbs[i].velocity.lerp(parent_vel, blend * 0.5);
                }
            } else {
                // Skipping bracing arm pull-back so it can reach the wall freely
                if self.balance_state == BalanceState::BracingAgainstWall
                    && self.bracing_arm == Some(id)
                {
                    let delta = self.limbs[i].position - parent_pos;
                    let dist = delta.length();
                    if dist > self.wall_reach_distance {
                        let dir = delta / dist;
                        self.limbs[i].position = parent_pos + dir * self.wall_reach_distance;
                    }
                    continue;
                }

                let desired_pos = parent_pos + rest_offset;
                self.limbs[i].position = self.limbs[i].position.lerp(desired_pos, blend);
                self.limbs[i].velocity = self.limbs[i].velocity.lerp(parent_vel, blend * 0.35);
            }
        }
    }

    /// Prevent any limb from penetrating below `floor_y + floor_clearance`.
    fn enforce_floor_contacts(&mut self, dt: f32, floor_y: f32) {
        let floor_damping = (-9.0 * dt).exp();
        for limb in &mut self.limbs {
            let min_y = floor_y + limb.id.floor_clearance();
            if limb.position.y < min_y {
                limb.position.y = min_y;
                if limb.velocity.y < 0.0 {
                    limb.velocity.y = -limb.velocity.y * 0.05;
                }
                if self.balance_state == BalanceState::Fallen {
                    limb.velocity.x *= floor_damping;
                    limb.velocity.z *= floor_damping;
                }
            }
        }
    }

    /// Assemble the zero-allocation step receipt.
    #[must_use]
    fn build_receipt(&self, applied_muscle_torques: [Vec3; LIMB_COUNT]) -> ActiveRagdollReceipt {
        let center_of_mass = self.center_of_mass();
        let com_horizontal_offset = Vec3::new(
            center_of_mass.x - self.support_center.x,
            0.0,
            center_of_mass.z - self.support_center.z,
        )
        .length();
        let pelvis_speed = self.limbs[RagdollLimbId::Pelvis.index()].velocity.length();
        let getup_blend_alpha = match self.balance_state {
            BalanceState::GettingUp { blend_alpha } => blend_alpha,
            _ => 0.0,
        };
        let ready_for_motion_warping_handoff = matches!(
            self.balance_state,
            BalanceState::GettingUp { blend_alpha } if blend_alpha >= 1.0 - 1e-4
        );

        ActiveRagdollReceipt {
            balance_state: self.balance_state,
            center_of_mass,
            com_horizontal_offset,
            support_center: self.support_center,
            recovery_step_target: self.recovery_step_target,
            brace_hand_target: self.brace_hand_target,
            bracing_arm: self.bracing_arm,
            pelvis_speed,
            getup_blend_alpha,
            ready_for_motion_warping_handoff,
            applied_muscle_torques,
        }
    }
}

// ============================================================================
// Shared Math & Rapier Transform Helpers
// ============================================================================

#[inline]
fn from_rvec3(v: r3d::Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline]
fn to_rvec3(v: Vec3) -> r3d::Vector {
    r3d::Vector::new(v.x, v.y, v.z)
}

#[inline]
fn safe_normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn from_rrot3(r: r3d::Rotation) -> Quat {
    safe_normalize_quat(Quat::from_xyzw(r.x, r.y, r.z, r.w))
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn safe_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    let s = sanitize_vec3(v);
    let len_sq = s.length_squared();
    if len_sq > 1e-12 {
        s / len_sq.sqrt()
    } else {
        fallback
    }
}

#[inline]
fn sanitize_dt(dt: f32) -> f32 {
    if dt.is_finite() { dt.max(0.0) } else { 0.0 }
}

#[inline]
fn collider_world_pose(bodies: &r3d::RigidBodySet, collider: &r3d::Collider) -> (Vec3, Quat) {
    if let (Some(parent_handle), Some(local_pose)) =
        (collider.parent(), collider.position_wrt_parent())
        && let Some(parent_body) = bodies.get(parent_handle)
    {
        let p_pos = from_rvec3(parent_body.translation());
        let p_rot = from_rrot3(*parent_body.rotation());
        let l_pos = from_rvec3(local_pose.translation);
        let l_rot = from_rrot3(local_pose.rotation);
        return (p_pos + p_rot * l_pos, safe_normalize_quat(p_rot * l_rot));
    }
    (
        from_rvec3(collider.translation()),
        from_rrot3(collider.rotation()),
    )
}

#[inline]
fn sdf_ball_local(p_local: Vec3, ball: &Ball) -> (f32, Vec3) {
    let r = if ball.radius.is_finite() {
        ball.radius.max(0.0)
    } else {
        0.0
    };
    let len = p_local.length();
    if len > 1e-6 {
        (len - r, p_local / len)
    } else {
        (-r, Vec3::Y)
    }
}

#[inline]
fn sdf_cuboid_local(p_local: Vec3, cuboid: &Cuboid) -> (f32, Vec3) {
    let he_raw = from_rvec3(cuboid.half_extents);
    let he = Vec3::new(he_raw.x.max(0.0), he_raw.y.max(0.0), he_raw.z.max(0.0));
    let q = p_local.abs() - he;

    if q.x > 0.0 || q.y > 0.0 || q.z > 0.0 {
        let outside = q.max(Vec3::ZERO);
        let dist = outside.length();
        let grad = Vec3::new(
            if q.x > 0.0 {
                outside.x * if p_local.x >= 0.0 { 1.0 } else { -1.0 }
            } else {
                0.0
            },
            if q.y > 0.0 {
                outside.y * if p_local.y >= 0.0 { 1.0 } else { -1.0 }
            } else {
                0.0
            },
            if q.z > 0.0 {
                outside.z * if p_local.z >= 0.0 { 1.0 } else { -1.0 }
            } else {
                0.0
            },
        );
        (dist, safe_unit(grad, Vec3::Y))
    } else if q.x >= q.y && q.x >= q.z {
        let sign = if p_local.x >= 0.0 { 1.0 } else { -1.0 };
        (q.x, Vec3::new(sign, 0.0, 0.0))
    } else if q.y >= q.z {
        let sign = if p_local.y >= 0.0 { 1.0 } else { -1.0 };
        (q.y, Vec3::new(0.0, sign, 0.0))
    } else {
        let sign = if p_local.z >= 0.0 { 1.0 } else { -1.0 };
        (q.z, Vec3::new(0.0, 0.0, sign))
    }
}

#[inline]
fn sdf_capsule_local(p_local: Vec3, capsule: &Capsule) -> (f32, Vec3) {
    let a = from_rvec3(capsule.segment.a);
    let b = from_rvec3(capsule.segment.b);
    let r = if capsule.radius.is_finite() {
        capsule.radius.max(0.0)
    } else {
        0.0
    };
    let ab = b - a;
    let ab_len_sq = ab.length_squared();
    let t = if ab_len_sq > 1e-12 {
        ((p_local - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = a + ab * t;
    let delta = p_local - closest;
    let len = delta.length();
    if len > 1e-6 {
        (len - r, delta / len)
    } else if ab_len_sq > 1e-12 {
        let axis = ab / ab_len_sq.sqrt();
        let ref_v = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        (-r, safe_unit(axis.cross(ref_v), Vec3::Y))
    } else {
        (-r, Vec3::Y)
    }
}

#[inline]
fn sdf_halfspace_local(p_local: Vec3, halfspace: &HalfSpace) -> (f32, Vec3) {
    let n = safe_unit(from_rvec3(halfspace.normal), Vec3::Y);
    (p_local.dot(n), n)
}

fn sdf_typed_shape_world(
    shape: TypedShape<'_>,
    pos: Vec3,
    rot: Quat,
    world_pos: Vec3,
) -> Option<(f32, Vec3)> {
    let p_local = rot.inverse() * (world_pos - pos);
    let (dist, n_local) = match shape {
        TypedShape::Ball(ball) => sdf_ball_local(p_local, ball),
        TypedShape::Cuboid(cuboid) => sdf_cuboid_local(p_local, cuboid),
        TypedShape::Capsule(capsule) => sdf_capsule_local(p_local, capsule),
        TypedShape::HalfSpace(halfspace) => sdf_halfspace_local(p_local, halfspace),
        TypedShape::Compound(compound) => {
            let mut best: Option<(f32, Vec3)> = None;
            for (sub_pose, sub_shape) in compound.shapes() {
                let sub_pos = pos + rot * from_rvec3(sub_pose.translation);
                let sub_rot = safe_normalize_quat(rot * from_rrot3(sub_pose.rotation));
                if let Some(candidate) =
                    sdf_typed_shape_world(sub_shape.as_typed_shape(), sub_pos, sub_rot, world_pos)
                    && best.is_none_or(|b| candidate.0 < b.0)
                {
                    best = Some(candidate);
                }
            }
            return best;
        }
        _ => return None,
    };

    if !dist.is_finite() || !n_local.is_finite() {
        return None;
    }
    let n_world = safe_unit(rot * n_local, Vec3::Y);
    Some((dist, n_world))
}

fn sample_collider_sdf(
    bodies: &r3d::RigidBodySet,
    collider: &r3d::Collider,
    world_pos: Vec3,
) -> Option<(f32, Vec3)> {
    let (pos, rot) = collider_world_pose(bodies, collider);
    sdf_typed_shape_world(collider.shape().as_typed_shape(), pos, rot, world_pos)
}

// ============================================================================
// 1. RapierSdfWorldAdapter — Live SDF Queries Over Rapier3D RigidBody/Collider Sets
// ============================================================================

/// Closest SDF hit resolved against a live `rapier3d` collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RapierSdfHit {
    /// Winning `rapier3d` collider handle.
    pub collider: r3d::ColliderHandle,
    /// Parent rigid-body handle, if the collider is attached to a body.
    pub body: Option<r3d::RigidBodyHandle>,
    /// Signed distance in metres (`< 0.0` indicates penetration inside solid geometry).
    pub signed_distance: f32,
    /// Unit outward surface normal in world space.
    pub normal: Vec3,
    /// Projected point on the collider's zero-isosurface (`world_pos - d * n`).
    pub contact_point: Vec3,
}

/// Live signed-distance-field adapter implementing [`SdfWorldSample`] over a
/// `rapier3d::prelude::RigidBodySet` and `ColliderSet`.
///
/// Supports `Cuboid`, `Ball`, `Capsule`, and `HalfSpace` shapes (including
/// `Compound` colliders built from those primitives) for walls, railings, floors,
/// vehicles, and other NPC bodies.
#[derive(Debug)]
pub struct RapierSdfWorldAdapter<'a> {
    pub bodies: &'a r3d::RigidBodySet,
    pub colliders: &'a r3d::ColliderSet,
    /// Optional rigid body excluded from queries (typically the querying NPC itself).
    pub excluded_body: Option<r3d::RigidBodyHandle>,
    /// Specific collider handles excluded from queries.
    pub excluded_colliders: Vec<r3d::ColliderHandle>,
    /// Ignore sensor colliders during SDF sampling (default: `true`).
    pub ignore_sensors: bool,
}

impl<'a> RapierSdfWorldAdapter<'a> {
    /// Creates a new adapter querying all enabled non-sensor supported colliders.
    #[must_use]
    pub fn new(bodies: &'a r3d::RigidBodySet, colliders: &'a r3d::ColliderSet) -> Self {
        Self {
            bodies,
            colliders,
            excluded_body: None,
            excluded_colliders: Vec::new(),
            ignore_sensors: true,
        }
    }

    /// Excludes all colliders attached to `body` (e.g., preventing self-grabs).
    #[must_use]
    pub fn with_excluded_body(mut self, body: r3d::RigidBodyHandle) -> Self {
        self.excluded_body = Some(body);
        self
    }

    /// Excludes a specific collider handle from SDF queries.
    #[must_use]
    pub fn with_excluded_collider(mut self, collider: r3d::ColliderHandle) -> Self {
        self.excluded_colliders.push(collider);
        self
    }

    /// Configures whether sensor colliders are skipped.
    #[must_use]
    pub fn with_ignore_sensors(mut self, ignore_sensors: bool) -> Self {
        self.ignore_sensors = ignore_sensors;
        self
    }

    /// Returns the closest supported `rapier3d` collider hit at `world_pos`.
    #[must_use]
    pub fn sample_closest_hit(&self, world_pos: Vec3) -> Option<RapierSdfHit> {
        if !world_pos.is_finite() {
            return None;
        }

        let mut best: Option<RapierSdfHit> = None;
        for (handle, collider) in self.colliders.iter() {
            if !collider.is_enabled() {
                continue;
            }
            if self.ignore_sensors && collider.is_sensor() {
                continue;
            }
            if self.excluded_body.is_some() && collider.parent() == self.excluded_body {
                continue;
            }
            if self.excluded_colliders.contains(&handle) {
                continue;
            }

            if let Some((signed_distance, normal)) =
                sample_collider_sdf(self.bodies, collider, world_pos)
                && best.is_none_or(|b| signed_distance < b.signed_distance)
            {
                let contact_point = world_pos - signed_distance * normal;
                if contact_point.is_finite() {
                    best = Some(RapierSdfHit {
                        collider: handle,
                        body: collider.parent(),
                        signed_distance,
                        normal,
                        contact_point,
                    });
                }
            }
        }
        best
    }
}

impl SdfWorldSample for RapierSdfWorldAdapter<'_> {
    fn sample_sdf_and_normal(&self, world_pos: Vec3) -> (f32, Vec3) {
        self.sample_closest_hit(world_pos)
            .map_or((f32::INFINITY, Vec3::Y), |hit| {
                (hit.signed_distance, hit.normal)
            })
    }
}

// ============================================================================
// 2. ContextualPhysicsBreakController — Live Impulse-Driven Scene Interruption
// ============================================================================

/// Per-tick inputs passed to [`ContextualPhysicsBreakController::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContextualPhysicsStepInput {
    pub dt: f32,
    pub initiator_entry: ContextualTransform,
    pub initiator_entry_vel: Vec3,
    pub target_live_world: ContextualTransform,
    pub target_live_vel: Vec3,
    pub prop_override_world: Option<ContextualTransform>,
    /// External `rapier3d` contact impulse in Newton-seconds (`N·s`).
    pub external_contact_impulse_ns: Vec3,
    /// World-space contact point where the external impulse struck.
    pub contact_point_world: Vec3,
    /// Unit outward contact normal at `contact_point_world`.
    pub contact_normal_world: Vec3,
    /// Mass of the striking body in kilograms (used to parameterize `VehicleImpactInput`).
    pub striker_mass_kg: f32,
    /// Character center-of-mass world position (`m`).
    pub character_com_pos: Vec3,
    /// Character center-of-mass world velocity (`m/s`).
    pub character_com_vel: Vec3,
    /// Character torso world orientation.
    pub character_torso_rot: Quat,
    /// Per-frame telemetry forwarded to [`VehicleImpactReflex::step`] once broken.
    pub reflex_step_input: VehicleReflexStepInput,
}

impl Default for ContextualPhysicsStepInput {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            initiator_entry: ContextualTransform::IDENTITY,
            initiator_entry_vel: Vec3::ZERO,
            target_live_world: ContextualTransform::IDENTITY,
            target_live_vel: Vec3::ZERO,
            prop_override_world: None,
            external_contact_impulse_ns: Vec3::ZERO,
            contact_point_world: Vec3::ZERO,
            contact_normal_world: Vec3::NEG_Z,
            striker_mass_kg: 1450.0,
            character_com_pos: Vec3::new(0.0, 0.98, 0.0),
            character_com_vel: Vec3::ZERO,
            character_torso_rot: Quat::IDENTITY,
            reflex_step_input: VehicleReflexStepInput::default(),
        }
    }
}

/// Output produced by [`ContextualPhysicsBreakController::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContextualPhysicsStepOutcome {
    /// `true` once the paired contextual animation has broken due to physics impulse.
    pub is_broken: bool,
    /// `true` only on the tick when the break transition occurred.
    pub broke_this_tick: bool,
    /// Active synchronized scene evaluation while unbroken (`None` once broken).
    pub scene_eval: Option<ContextualSceneEval>,
    /// Active Euphoria reflex output once broken (`None` while unbroken).
    pub reflex_output: Option<VehicleImpactOutput>,
    /// Environmental SDF affordance grab targets once broken (`None` while unbroken).
    pub grab_solution: Option<SdfGrabSolution>,
}

/// Wraps a paired [`ContextualAnimScene`] and [`VehicleImpactReflex`].
///
/// When an external `rapier3d` contact impulse exceeds
/// [`Self::break_impulse_threshold_ns`], this controller cleanly breaks the paired
/// contextual animation (`is_broken = true`), triggers [`VehicleImpactReflex`],
/// and queries [`SdfAffordanceGrasper::solve_affordance_grabs`] against
/// [`RapierSdfWorldAdapter`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContextualPhysicsBreakController {
    pub scene: ContextualAnimScene,
    pub reflex: VehicleImpactReflex,
    pub grasper: SdfAffordanceGrasper,
    /// External impulse magnitude threshold in Newton-seconds (`N·s`).
    pub break_impulse_threshold_ns: f32,
    /// `true` once the paired contextual animation has been interrupted.
    pub is_broken: bool,
    /// Playback timestamp (seconds) inside [`Self::scene`].
    pub scene_time_s: f32,
    /// Impulse vector (`N·s`) that broke the scene, if broken.
    pub last_break_impulse_ns: Option<Vec3>,
    /// Most recent SDF grab solution computed on or after breaking.
    pub last_grab_solution: Option<SdfGrabSolution>,
}

impl ContextualPhysicsBreakController {
    /// Creates a new unbroken controller.
    #[must_use]
    pub fn new(
        scene: ContextualAnimScene,
        reflex: VehicleImpactReflex,
        grasper: SdfAffordanceGrasper,
        break_impulse_threshold_ns: f32,
    ) -> Self {
        let threshold = if break_impulse_threshold_ns.is_finite() {
            break_impulse_threshold_ns.max(0.0)
        } else {
            120.0
        };
        Self {
            scene,
            reflex,
            grasper,
            break_impulse_threshold_ns: threshold,
            is_broken: false,
            scene_time_s: 0.0,
            last_break_impulse_ns: None,
            last_grab_solution: None,
        }
    }

    /// Resets the controller back into an unbroken contextual animation state.
    pub fn reset(&mut self) {
        self.is_broken = false;
        self.scene_time_s = 0.0;
        self.last_break_impulse_ns = None;
        self.last_grab_solution = None;
        self.reflex = VehicleImpactReflex::new(self.reflex.config);
    }

    /// Checks a `rapier3d` contact impulse against [`Self::break_impulse_threshold_ns`].
    ///
    /// On break, sets `is_broken = true`, triggers [`VehicleImpactReflex::trigger_impact`],
    /// and solves environmental hand/foot affordances against `sdf`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_external_impulse(
        &mut self,
        impulse_world_ns: Vec3,
        hit_point_world: Vec3,
        hit_normal: Vec3,
        striker_mass_kg: f32,
        com_pos: Vec3,
        com_vel: Vec3,
        torso_rot: Quat,
        sdf: &RapierSdfWorldAdapter<'_>,
    ) -> Option<(VehicleImpactOutput, SdfGrabSolution)> {
        let impulse = sanitize_vec3(impulse_world_ns);
        let impulse_mag = impulse.length();
        if self.is_broken
            || !impulse_mag.is_finite()
            || impulse_mag <= self.break_impulse_threshold_ns
        {
            return None;
        }

        let ped_mass = self.reflex.config.pedestrian_mass_kg.max(10.0);
        let striker_mass = if striker_mass_kg.is_finite() && striker_mass_kg > 1.0 {
            striker_mass_kg
        } else {
            1450.0
        };
        // Choose effective striker speed so `speed * (striker / (striker + ped)) == impulse / ped`.
        let reduced_mass = (ped_mass * striker_mass) / (ped_mass + striker_mass);
        let effective_vel = impulse / reduced_mass.max(1.0);
        let ground_y = sanitize_vec3(com_pos).y - self.reflex.config.com_height_m;
        let bumper_height_m = (sanitize_vec3(hit_point_world).y - ground_y).clamp(0.05, 2.2);
        let fallback_normal = safe_unit(-impulse, Vec3::NEG_Z);

        let impact = VehicleImpactInput {
            bumper_height_m,
            vehicle_velocity: effective_vel,
            vehicle_mass_kg: striker_mass,
            hit_point_world: sanitize_vec3(hit_point_world),
            hit_normal: safe_unit(hit_normal, fallback_normal),
        };

        self.is_broken = true;
        self.last_break_impulse_ns = Some(impulse);
        let reflex_out = self.reflex.trigger_impact(impact);

        let post_hit_vel = sanitize_vec3(com_vel) + impulse / ped_mass;
        let grab_solution =
            self.grasper
                .solve_affordance_grabs(com_pos, post_hit_vel, torso_rot, sdf);
        self.last_grab_solution = Some(grab_solution);

        Some((reflex_out, grab_solution))
    }

    /// Advances either the unbroken contextual scene or the active post-break reflex & SDF grabber.
    pub fn step(
        &mut self,
        input: ContextualPhysicsStepInput,
        sdf: &RapierSdfWorldAdapter<'_>,
    ) -> ContextualPhysicsStepOutcome {
        let safe_dt = sanitize_dt(input.dt);

        if !self.is_broken {
            if let Some((reflex_out, grab_solution)) = self.apply_external_impulse(
                input.external_contact_impulse_ns,
                input.contact_point_world,
                input.contact_normal_world,
                input.striker_mass_kg,
                input.character_com_pos,
                input.character_com_vel,
                input.character_torso_rot,
                sdf,
            ) {
                return ContextualPhysicsStepOutcome {
                    is_broken: true,
                    broke_this_tick: true,
                    scene_eval: None,
                    reflex_output: Some(reflex_out),
                    grab_solution: Some(grab_solution),
                };
            }

            let dur = self.scene.duration.max(1e-4);
            self.scene_time_s = (self.scene_time_s + safe_dt).clamp(0.0, dur);
            let scene_eval = self.scene.evaluate_at_time(
                self.scene_time_s,
                input.initiator_entry,
                input.initiator_entry_vel,
                input.target_live_world,
                input.target_live_vel,
                input.prop_override_world,
            );
            ContextualPhysicsStepOutcome {
                is_broken: false,
                broke_this_tick: false,
                scene_eval: Some(scene_eval),
                reflex_output: None,
                grab_solution: None,
            }
        } else {
            let reflex_out = self.reflex.step(input.reflex_step_input, safe_dt);
            let grab_solution = self.grasper.solve_affordance_grabs(
                input.character_com_pos,
                input.character_com_vel,
                input.character_torso_rot,
                sdf,
            );
            self.last_grab_solution = Some(grab_solution);
            ContextualPhysicsStepOutcome {
                is_broken: true,
                broke_this_tick: false,
                scene_eval: None,
                reflex_output: Some(reflex_out),
                grab_solution: Some(grab_solution),
            }
        }
    }
}

// ============================================================================
// 3. MultiNpcEntanglementGrab — Reciprocal Newton-3rd-Law Jacket/Torso Tug
// ============================================================================

/// Links a `rapier3d` collider representing an NPC's torso or jacket to its owning body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpcTorsoCollider {
    pub body: r3d::RigidBodyHandle,
    pub collider: r3d::ColliderHandle,
}

/// Telemetry emitted when a hand grab catches another NPC's torso/jacket collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntanglementContact {
    /// Grabbing hand limb (`LimbGroup::LeftArm` or `LimbGroup::RightArmWeapon`).
    pub limb: LimbGroup,
    /// Rigid-body handle of the stumbling/grabbing NPC.
    pub grabber_body: r3d::RigidBodyHandle,
    /// Rigid-body handle of the grabbed NPC.
    pub target_body: r3d::RigidBodyHandle,
    /// Collider handle of the grabbed torso/jacket surface.
    pub target_collider: r3d::ColliderHandle,
    /// World-space contact point on the grabbed torso/jacket.
    pub contact_point: Vec3,
    /// Reciprocal impulse (`N·s`) applied to `grabber_body` (`-target_impulse_ns`).
    pub grabber_impulse_ns: Vec3,
    /// Reciprocal impulse (`N·s`) applied to `target_body` (`-grabber_impulse_ns`).
    pub target_impulse_ns: Vec3,
    /// Effective tug force (`N`) scaled by `grip_strength * reach_weight`.
    pub applied_pull_force_n: f32,
}

/// Detects when a stumbling/falling NPC's [`SdfGrabSolution`] lands on another NPC's
/// `rapier3d` torso/jacket collider and applies equal-and-opposite Newton-3rd-law tug
/// impulses (`pull_force_n * dt`) to both rigid bodies.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiNpcEntanglementGrab {
    /// Nominal maximum tug force in Newtons (`N`) per active hand grab.
    pub pull_force_n: f32,
    /// Maximum allowed distance (metres) between a grab contact point and a torso collider surface.
    pub match_tolerance_m: f32,
    /// Minimum [`SdfGrabTarget::grip_strength`] required to catch fabric/torso.
    pub min_grip_strength: f32,
    /// Minimum [`SdfGrabTarget::reach_weight`] required to catch fabric/torso.
    pub min_reach_weight: f32,
    /// Contacts produced by the most recent [`Self::resolve_and_apply`] invocation.
    pub active_contacts: Vec<EntanglementContact>,
}

impl Default for MultiNpcEntanglementGrab {
    fn default() -> Self {
        Self::new(180.0)
    }
}

impl MultiNpcEntanglementGrab {
    /// Creates a new entanglement resolver with the specified nominal `pull_force_n`.
    #[must_use]
    pub fn new(pull_force_n: f32) -> Self {
        let force = if pull_force_n.is_finite() {
            pull_force_n.max(0.0)
        } else {
            0.0
        };
        Self {
            pull_force_n: force,
            match_tolerance_m: 0.14,
            min_grip_strength: 0.15,
            min_reach_weight: 0.15,
            active_contacts: Vec::new(),
        }
    }

    /// Inspects `grab_solution` for hand grabs landing on any other NPC's registered
    /// torso/jacket collider and applies reciprocal impulses (`+J` / `-J`) to both dynamic bodies.
    pub fn resolve_and_apply(
        &mut self,
        grabber_body: r3d::RigidBodyHandle,
        grab_solution: &SdfGrabSolution,
        npc_torso_colliders: &[NpcTorsoCollider],
        bodies: &mut r3d::RigidBodySet,
        colliders: &r3d::ColliderSet,
        dt: f32,
    ) -> &[EntanglementContact] {
        self.active_contacts.clear();
        let safe_dt = sanitize_dt(dt);
        if safe_dt <= 1e-6 || self.pull_force_n <= 0.0 {
            return &self.active_contacts;
        }

        let Some(grabber_pos) = bodies
            .get(grabber_body)
            .filter(|rb| rb.is_dynamic())
            .map(|rb| from_rvec3(rb.translation()))
        else {
            return &self.active_contacts;
        };

        let tol = if self.match_tolerance_m.is_finite() {
            self.match_tolerance_m.max(0.0)
        } else {
            0.0
        };

        let hand_targets: [Option<SdfGrabTarget>; 2] =
            [grab_solution.left_hand, grab_solution.right_hand];

        for target_opt in hand_targets {
            let Some(grab) = target_opt else {
                continue;
            };
            if !grab.contact_point.is_finite()
                || grab.grip_strength < self.min_grip_strength
                || grab.reach_weight < self.min_reach_weight
            {
                continue;
            }

            let Some((matched, _)) = self.find_matching_torso(
                grabber_body,
                grab.contact_point,
                tol,
                npc_torso_colliders,
                bodies,
                colliders,
            ) else {
                continue;
            };

            let Some(target_pos) = bodies
                .get(matched.body)
                .filter(|rb| rb.is_dynamic())
                .map(|rb| from_rvec3(rb.translation()))
            else {
                continue;
            };

            let pull_scale = grab.grip_strength.clamp(0.0, 1.0) * grab.reach_weight.clamp(0.0, 1.0);
            let applied_pull_force_n = self.pull_force_n * pull_scale;
            let impulse_mag = applied_pull_force_n * safe_dt;
            if !impulse_mag.is_finite() || impulse_mag <= 1e-6 {
                continue;
            }

            let fallback_dir = safe_unit(
                target_pos - grabber_pos,
                safe_unit(-grab.surface_normal, Vec3::Z),
            );
            let dir_grabber_to_target = safe_unit(grab.contact_point - grabber_pos, fallback_dir);

            // Newton's 3rd law: target is tugged toward grabber (-dir), grabber feels equal opposite pull (+dir).
            let grabber_impulse_ns = dir_grabber_to_target * impulse_mag;
            let target_impulse_ns = -grabber_impulse_ns;
            let contact_rvec = to_rvec3(grab.contact_point);

            if let Some(grabber_rb) = bodies.get_mut(grabber_body) {
                if grabber_rb.mass() <= 0.0 {
                    grabber_rb.recompute_mass_properties_from_colliders(colliders);
                }
                grabber_rb.apply_impulse_at_point(to_rvec3(grabber_impulse_ns), contact_rvec, true);
            }
            if let Some(target_rb) = bodies.get_mut(matched.body) {
                if target_rb.mass() <= 0.0 {
                    target_rb.recompute_mass_properties_from_colliders(colliders);
                }
                target_rb.apply_impulse_at_point(to_rvec3(target_impulse_ns), contact_rvec, true);
            }

            self.active_contacts.push(EntanglementContact {
                limb: grab.limb,
                grabber_body,
                target_body: matched.body,
                target_collider: matched.collider,
                contact_point: grab.contact_point,
                grabber_impulse_ns,
                target_impulse_ns,
                applied_pull_force_n,
            });
        }

        &self.active_contacts
    }

    fn find_matching_torso(
        &self,
        grabber_body: r3d::RigidBodyHandle,
        contact_point: Vec3,
        match_tolerance_m: f32,
        npc_torso_colliders: &[NpcTorsoCollider],
        bodies: &r3d::RigidBodySet,
        colliders: &r3d::ColliderSet,
    ) -> Option<(NpcTorsoCollider, f32)> {
        let mut best: Option<(NpcTorsoCollider, f32)> = None;
        for &entry in npc_torso_colliders {
            if entry.body == grabber_body {
                continue;
            }
            let Some(collider) = colliders.get(entry.collider) else {
                continue;
            };
            if !collider.is_enabled() || collider.is_sensor() {
                continue;
            }
            let Some((signed_dist, _)) = sample_collider_sdf(bodies, collider, contact_point)
            else {
                continue;
            };
            let abs_dist = signed_dist.abs();
            if abs_dist <= match_tolerance_m && best.is_none_or(|b| abs_dist < b.1) {
                best = Some((entry, abs_dist));
            }
        }
        best
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;

    #[test]
    fn shoulder_hit_triggers_stumble_and_wall_brace_reflex() {
        let mut ragdoll = ActiveRagdollController::new(Vec3::ZERO);
        assert_eq!(ragdoll.balance_state, BalanceState::Balanced);

        // Strike the right arm/shoulder, pushing the character toward a nearby wall on the left (-X).
        ragdoll.apply_hit_impulse(RagdollLimbId::RightArm, Vec3::new(-95.0, 0.0, 20.0));

        // Shoulder hit must induce a measurable yaw/twist reaction on the torso.
        assert!(
            ragdoll.limb(RagdollLimbId::Torso).angular_vel.y.abs() > 0.1,
            "expected shoulder hit to twist torso, got {:?}",
            ragdoll.limb(RagdollLimbId::Torso).angular_vel
        );

        // First step in open space: verify stumble state and automatic recovery step foot target.
        let stumble_receipt = ragdoll.step(1.0 / 60.0, 0.0, None);
        assert_eq!(stumble_receipt.balance_state, BalanceState::Stumbling);
        assert!(
            stumble_receipt.recovery_step_target.is_some(),
            "expected recovery step target while stumbling"
        );

        // Now place a wall within arm reach (< 1.1 m) on the -X side and step forward.
        let wall = Some((Vec3::new(-0.85, 1.30, 0.05), Vec3::X));
        let mut braced = false;
        let mut last_receipt = stumble_receipt;
        for _ in 0..30 {
            last_receipt = ragdoll.step(1.0 / 60.0, 0.0, wall);
            if last_receipt.balance_state == BalanceState::BracingAgainstWall {
                braced = true;
                break;
            }
        }

        assert!(
            braced,
            "expected ragdoll to engage wall-brace reflex, ended in {:?}",
            last_receipt.balance_state
        );
        assert_eq!(
            last_receipt.brace_hand_target,
            Some(Vec3::new(-0.85, 1.30, 0.05))
        );
        assert_eq!(last_receipt.bracing_arm, Some(RagdollLimbId::LeftArm));

        // All limb states and muscle torques must remain finite.
        for limb in &ragdoll.limbs {
            assert!(limb.position.is_finite());
            assert!(limb.velocity.is_finite());
            assert!(limb.angle_rad.is_finite());
            assert!(limb.angular_vel.is_finite());
        }
        for torque in &last_receipt.applied_muscle_torques {
            assert!(torque.is_finite());
        }
    }

    #[test]
    fn heavy_hit_falls_and_blends_smoothly_into_getup_handoff() {
        let mut ragdoll = ActiveRagdollController::new(Vec3::ZERO);

        // Heavy knockdown impulse to torso with no nearby wall to brace against.
        ragdoll.apply_hit_impulse(RagdollLimbId::Torso, Vec3::new(260.0, -35.0, 90.0));

        let mut saw_fallen = false;
        let mut saw_getting_up = false;
        let mut prev_blend_alpha = -1.0_f32;
        let mut last_receipt = ragdoll.step(1.0 / 60.0, 0.0, None);

        for _ in 0..360 {
            last_receipt = ragdoll.step(1.0 / 60.0, 0.0, None);
            match last_receipt.balance_state {
                BalanceState::Fallen => {
                    saw_fallen = true;
                }
                BalanceState::GettingUp { blend_alpha } => {
                    saw_getting_up = true;
                    assert!(
                        (0.0..=1.0).contains(&blend_alpha),
                        "blend_alpha out of [0, 1]: {blend_alpha}"
                    );
                    assert!(
                        blend_alpha >= prev_blend_alpha,
                        "blend_alpha must advance monotonically: prev={prev_blend_alpha}, cur={blend_alpha}"
                    );
                    prev_blend_alpha = blend_alpha;
                }
                _ => {}
            }
        }

        assert!(saw_fallen, "heavy hit must transition ragdoll into Fallen");
        assert!(
            saw_getting_up,
            "settled fallen ragdoll must transition into GettingUp"
        );
        assert!(
            last_receipt.ready_for_motion_warping_handoff,
            "expected GettingUp to reach 1.0 for MotionWarpingController handoff, got {:?}",
            last_receipt.balance_state
        );
        assert!((last_receipt.getup_blend_alpha - 1.0).abs() < 1e-4);
        assert!(
            ragdoll.limb(RagdollLimbId::Pelvis).position.y > 0.90,
            "pelvis should recover to standing height, got {}",
            ragdoll.limb(RagdollLimbId::Pelvis).position.y
        );

        // Handoff returns controller cleanly to Balanced.
        ragdoll.complete_handoff();
        assert_eq!(ragdoll.balance_state, BalanceState::Balanced);
    }

    #[test]
    fn pd_muscle_torque_converges_without_nan_or_overshoot() {
        let cfg = PdMuscleConfig::default();

        // NaN / Inf safety checks
        assert_eq!(
            cfg.compute_torque(Vec3::NAN, Vec3::ZERO, Vec3::ZERO),
            Vec3::ZERO
        );
        assert_eq!(
            cfg.compute_torque(Vec3::ZERO, Vec3::INFINITY, Vec3::ZERO),
            Vec3::ZERO
        );
        assert_eq!(
            cfg.compute_torque(Vec3::ZERO, Vec3::ZERO, Vec3::NEG_INFINITY),
            Vec3::ZERO
        );

        // Torque clamp check
        let huge_torque = cfg.compute_torque(Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0), Vec3::ZERO);
        let max_allowed = cfg.max_torque * cfg.muscle_strength_scale;
        assert!(
            huge_torque.length() <= max_allowed + 1e-4,
            "torque {} exceeded limit {}",
            huge_torque.length(),
            max_allowed
        );

        // Overdamped convergence from an initial displacement without overshoot or NaN
        let target = Vec3::ZERO;
        let mut angle = Vec3::new(0.85, -0.60, 0.40);
        let mut angular_vel = Vec3::ZERO;
        let dt = 1.0 / 120.0;
        let inertia = 1.0_f32;

        for _ in 0..360 {
            let torque = cfg.compute_torque(angle, target, angular_vel);
            assert!(torque.is_finite());

            angular_vel += (torque / inertia) * dt;
            angle += angular_vel * dt;

            assert!(angle.is_finite());
            assert!(angular_vel.is_finite());

            // Must not overshoot across zero on any axis
            assert!(angle.x >= -1e-4, "overshoot on X: {}", angle.x);
            assert!(angle.y <= 1e-4, "overshoot on Y: {}", angle.y);
            assert!(angle.z >= -1e-4, "overshoot on Z: {}", angle.z);
        }

        assert!(
            angle.length() < 1e-3,
            "PD muscle failed to converge to target, remaining error: {angle:?}"
        );
        assert!(
            angular_vel.length() < 1e-3,
            "PD muscle angular velocity did not settle: {angular_vel:?}"
        );
    }

    use foreplay_core::metahuman_contextual::{
        ContextualRole, ContextualSelectionCriterion, ContextualWarpTrack,
    };
    use foreplay_core::ragdoll_reflex_motion::VehicleReflexPhase;
    fn sample_contextual_scene() -> ContextualAnimScene {
        ContextualAnimScene {
            name: "paired_alley_shove".to_string(),
            interaction_tag: "shove".to_string(),
            duration: 1.5,
            roles: vec![ContextualRole::Initiator, ContextualRole::Target],
            criterion: ContextualSelectionCriterion::default(),
            warp_track: ContextualWarpTrack {
                warp_start_time: 0.0,
                sync_time: 0.4,
                sync_offset_in_target_space: ContextualTransform::from_pos_yaw(
                    Vec3::new(0.0, 0.0, -0.8),
                    0.0,
                ),
                entry_tangent_scale: 1.0,
                sync_approach_velocity_local: Vec3::ZERO,
            },
            prop_sync_local: None,
            ik_contacts: Vec::new(),
        }
    }

    #[test]
    fn rapier_sdf_adapter_projects_onto_wall_and_vehicle_colliders() {
        let mut bodies = r3d::RigidBodySet::new();
        let mut colliders = r3d::ColliderSet::new();

        // Floor half-space at y = 0.0
        let floor_col =
            r3d::ColliderBuilder::new(r3d::SharedShape::halfspace(r3d::Vector::Y)).build();
        let floor_handle = colliders.insert(floor_col);

        // Static wall cuboid facing -Z at z = 2.0 (front face at z = 1.8)
        let wall_body = bodies.insert(
            r3d::RigidBodyBuilder::fixed()
                .translation(r3d::Vector::new(0.0, 1.5, 2.0))
                .build(),
        );
        let wall_handle = colliders.insert_with_parent(
            r3d::ColliderBuilder::cuboid(3.0, 1.5, 0.2).build(),
            wall_body,
            &mut bodies,
        );

        // Vehicle cuboid centered at (3.5, 0.8, 0.0), half-extents (0.9, 0.6, 2.0) -> -X face at x = 2.6
        let veh_body = bodies.insert(
            r3d::RigidBodyBuilder::dynamic()
                .translation(r3d::Vector::new(3.5, 0.8, 0.0))
                .build(),
        );
        let veh_handle = colliders.insert_with_parent(
            r3d::ColliderBuilder::cuboid(0.9, 0.6, 2.0).build(),
            veh_body,
            &mut bodies,
        );

        // NPC capsule torso centered at (-2.0, 1.0, 0.0), half_height = 0.4, radius = 0.25
        let npc_body = bodies.insert(
            r3d::RigidBodyBuilder::dynamic()
                .translation(r3d::Vector::new(-2.0, 1.0, 0.0))
                .build(),
        );
        let npc_handle = colliders.insert_with_parent(
            r3d::ColliderBuilder::capsule_y(0.4, 0.25).build(),
            npc_body,
            &mut bodies,
        );

        // Ball bumper/bollard at (0.0, 0.8, -3.0), radius = 0.4
        let ball_handle = colliders.insert(
            r3d::ColliderBuilder::ball(0.4)
                .translation(r3d::Vector::new(0.0, 0.8, -3.0))
                .build(),
        );

        let adapter = RapierSdfWorldAdapter::new(&bodies, &colliders);

        // Query near wall face -> projects onto z = 1.8 with normal -Z
        let wall_hit = adapter
            .sample_closest_hit(Vec3::new(0.0, 1.4, 1.3))
            .expect("wall hit");
        assert_eq!(wall_hit.collider, wall_handle);
        assert_eq!(wall_hit.body, Some(wall_body));
        assert!((wall_hit.signed_distance - 0.5).abs() < 1e-4);
        assert!(wall_hit.normal.distance(Vec3::NEG_Z) < 1e-4);
        assert!(wall_hit.contact_point.distance(Vec3::new(0.0, 1.4, 1.8)) < 1e-4);

        // Query near vehicle side face -> projects onto x = 2.6 with normal -X
        let veh_hit = adapter
            .sample_closest_hit(Vec3::new(2.2, 0.8, 0.0))
            .expect("vehicle hit");
        assert_eq!(veh_hit.collider, veh_handle);
        assert_eq!(veh_hit.body, Some(veh_body));
        assert!((veh_hit.signed_distance - 0.4).abs() < 1e-4);
        assert!(veh_hit.normal.distance(Vec3::NEG_X) < 1e-4);
        assert!(veh_hit.contact_point.distance(Vec3::new(2.6, 0.8, 0.0)) < 1e-4);

        // Query near floor -> projects onto y = 0 with normal +Y
        let floor_hit = adapter
            .sample_closest_hit(Vec3::new(0.0, 0.25, 0.0))
            .expect("floor hit");
        assert_eq!(floor_hit.collider, floor_handle);
        assert!((floor_hit.signed_distance - 0.25).abs() < 1e-4);
        assert!(floor_hit.normal.distance(Vec3::Y) < 1e-4);

        // Query near NPC capsule -> projects radially onto radius = 0.25
        let npc_hit = adapter
            .sample_closest_hit(Vec3::new(-1.45, 1.0, 0.0))
            .expect("npc capsule hit");
        assert_eq!(npc_hit.collider, npc_handle);
        assert!((npc_hit.signed_distance - 0.3).abs() < 1e-4);
        assert!(npc_hit.normal.distance(Vec3::X) < 1e-4);

        // Query near ball -> projects onto sphere surface at z = -2.6
        let ball_hit = adapter
            .sample_closest_hit(Vec3::new(0.0, 0.8, -2.3))
            .expect("ball hit");
        assert_eq!(ball_hit.collider, ball_handle);
        assert!((ball_hit.signed_distance - 0.3).abs() < 1e-4);
        assert!(ball_hit.normal.distance(Vec3::Z) < 1e-4);

        // Excluding the NPC body skips its capsule and hits the next nearest collider instead.
        let excluded_adapter = adapter.with_excluded_body(npc_body);
        let after_exclude = excluded_adapter
            .sample_closest_hit(Vec3::new(-1.45, 1.0, 0.0))
            .expect("fallback hit after exclusion");
        assert_ne!(after_exclude.collider, npc_handle);
    }

    #[test]
    fn contextual_anim_breaks_cleanly_on_high_impulse_into_reflex_and_sdf_grab() {
        let mut bodies = r3d::RigidBodySet::new();
        let mut colliders = r3d::ColliderSet::new();

        // Floor + reachable wall directly ahead (+Z) for post-break hand catch
        colliders
            .insert(r3d::ColliderBuilder::new(r3d::SharedShape::halfspace(r3d::Vector::Y)).build());
        let wall_body = bodies.insert(
            r3d::RigidBodyBuilder::fixed()
                .translation(r3d::Vector::new(0.0, 1.2, 0.72))
                .build(),
        );
        colliders.insert_with_parent(
            r3d::ColliderBuilder::cuboid(2.5, 1.2, 0.15).build(),
            wall_body,
            &mut bodies,
        );

        let sdf = RapierSdfWorldAdapter::new(&bodies, &colliders);
        let mut controller = ContextualPhysicsBreakController::new(
            sample_contextual_scene(),
            VehicleImpactReflex::default(),
            SdfAffordanceGrasper::default(),
            120.0,
        );

        // Low impulse below threshold keeps contextual animation unbroken and active.
        let low_outcome = controller.step(
            ContextualPhysicsStepInput {
                external_contact_impulse_ns: Vec3::new(0.0, 0.0, 45.0),
                contact_point_world: Vec3::new(0.0, 0.45, 0.0),
                contact_normal_world: Vec3::NEG_Z,
                character_com_pos: Vec3::new(0.0, 0.98, 0.0),
                ..ContextualPhysicsStepInput::default()
            },
            &sdf,
        );
        assert!(!low_outcome.is_broken);
        assert!(!low_outcome.broke_this_tick);
        assert!(low_outcome.scene_eval.is_some());
        assert!(low_outcome.reflex_output.is_none());
        assert!(low_outcome.grab_solution.is_none());

        // High impulse exceeds threshold -> breaks cleanly into VehicleImpactReflex + SDF grab.
        let high_outcome = controller.step(
            ContextualPhysicsStepInput {
                external_contact_impulse_ns: Vec3::new(0.0, 0.0, 420.0),
                contact_point_world: Vec3::new(0.0, 0.45, -0.1),
                contact_normal_world: Vec3::NEG_Z,
                striker_mass_kg: 1450.0,
                character_com_pos: Vec3::new(0.0, 0.98, 0.0),
                character_com_vel: Vec3::ZERO,
                character_torso_rot: Quat::IDENTITY,
                ..ContextualPhysicsStepInput::default()
            },
            &sdf,
        );
        assert!(controller.is_broken);
        assert!(high_outcome.is_broken);
        assert!(high_outcome.broke_this_tick);
        assert!(high_outcome.scene_eval.is_none());

        let reflex = high_outcome.reflex_output.expect("reflex output");
        assert_eq!(reflex.phase, VehicleReflexPhase::BraceForImpact);
        assert!(reflex.brace_alpha > 0.9);
        assert!(reflex.leg_sweep_torque.length() > 1.0);
        assert!(reflex.hip_whip_torque.length() > 1.0);

        let grab = high_outcome.grab_solution.expect("sdf grab solution");
        assert!(!grab.fallback_air_brace);
        assert!(
            grab.left_hand.is_some() || grab.right_hand.is_some(),
            "expected at least one hand catch on wall ahead"
        );
        if let Some(hand) = grab.left_hand.or(grab.right_hand) {
            assert!((hand.contact_point.z - 0.57).abs() < 0.05);
            assert!(hand.surface_normal.distance(Vec3::NEG_Z) < 0.05);
        }

        // Subsequent ticks remain broken and do not re-flag `broke_this_tick`.
        let next_outcome = controller.step(
            ContextualPhysicsStepInput {
                dt: 1.0 / 60.0,
                character_com_pos: Vec3::new(0.0, 0.98, 0.05),
                character_com_vel: Vec3::new(0.0, 0.0, 2.0),
                ..ContextualPhysicsStepInput::default()
            },
            &sdf,
        );
        assert!(next_outcome.is_broken);
        assert!(!next_outcome.broke_this_tick);
        assert!(next_outcome.scene_eval.is_none());
        assert!(next_outcome.reflex_output.is_some());
        assert!(next_outcome.grab_solution.is_some());
    }

    #[test]
    fn multi_npc_entanglement_applies_reciprocal_tug_impulse() {
        let mut bodies = r3d::RigidBodySet::new();
        let mut colliders = r3d::ColliderSet::new();

        // Grabber NPC (80 kg) stumbling forward (+Z) toward target NPC
        let grabber_body = bodies.insert(
            r3d::RigidBodyBuilder::dynamic()
                .translation(r3d::Vector::new(0.0, 1.0, 0.0))
                .linvel(r3d::Vector::new(0.0, 0.0, 2.8))
                .additional_mass(80.0)
                .build(),
        );
        colliders.insert_with_parent(
            r3d::ColliderBuilder::capsule_y(0.45, 0.22)
                .density(0.0)
                .build(),
            grabber_body,
            &mut bodies,
        );

        // Target NPC (65 kg) standing in front at z = 0.78 (jacket capsule surface at z ≈ 0.52)
        let target_body = bodies.insert(
            r3d::RigidBodyBuilder::dynamic()
                .translation(r3d::Vector::new(0.0, 1.0, 0.78))
                .additional_mass(65.0)
                .build(),
        );
        let target_torso_col = colliders.insert_with_parent(
            r3d::ColliderBuilder::capsule_y(0.45, 0.26)
                .density(0.0)
                .build(),
            target_body,
            &mut bodies,
        );
        bodies
            .get_mut(grabber_body)
            .unwrap()
            .recompute_mass_properties_from_colliders(&colliders);
        bodies
            .get_mut(target_body)
            .unwrap()
            .recompute_mass_properties_from_colliders(&colliders);

        let registry = [NpcTorsoCollider {
            body: target_body,
            collider: target_torso_col,
        }];

        // Solve affordance grabs from grabber's perspective (excluding self body).
        let grab_solution = {
            let adapter =
                RapierSdfWorldAdapter::new(&bodies, &colliders).with_excluded_body(grabber_body);
            SdfAffordanceGrasper::default().solve_affordance_grabs(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 2.8),
                Quat::IDENTITY,
                &adapter,
            )
        };
        assert!(
            grab_solution.left_hand.is_some() || grab_solution.right_hand.is_some(),
            "expected stumbling NPC hands to catch target torso collider"
        );

        let grabber_mass = bodies.get(grabber_body).unwrap().mass();
        let target_mass = bodies.get(target_body).unwrap().mass();
        assert!(grabber_mass > 0.0 && target_mass > 0.0);
        let v_g_before = from_rvec3(bodies.get(grabber_body).unwrap().linvel());
        let v_t_before = from_rvec3(bodies.get(target_body).unwrap().linvel());
        let momentum_before = v_g_before * grabber_mass + v_t_before * target_mass;

        let mut entanglement = MultiNpcEntanglementGrab::new(240.0);
        let dt = 1.0 / 60.0;
        let contacts = entanglement.resolve_and_apply(
            grabber_body,
            &grab_solution,
            &registry,
            &mut bodies,
            &colliders,
            dt,
        );
        assert!(
            !contacts.is_empty(),
            "expected entanglement contact on target jacket"
        );

        let mut net_impulse = Vec3::ZERO;
        for contact in contacts {
            assert_eq!(contact.grabber_body, grabber_body);
            assert_eq!(contact.target_body, target_body);
            assert_eq!(contact.target_collider, target_torso_col);
            assert!(contact.applied_pull_force_n > 0.0);
            assert!(
                (contact.grabber_impulse_ns + contact.target_impulse_ns).length() < 1e-5,
                "each contact must obey Newton's 3rd law"
            );
            // Target must be tugged backward (-Z) toward the grabber.
            assert!(contact.target_impulse_ns.z < 0.0);
            assert!(contact.grabber_impulse_ns.z > 0.0);
            net_impulse += contact.grabber_impulse_ns + contact.target_impulse_ns;
        }
        assert!(net_impulse.length() < 1e-5);

        let v_g_after = from_rvec3(bodies.get(grabber_body).unwrap().linvel());
        let v_t_after = from_rvec3(bodies.get(target_body).unwrap().linvel());
        let momentum_after = v_g_after * grabber_mass + v_t_after * target_mass;

        assert!(
            (momentum_after - momentum_before).length() < 1e-3,
            "total two-NPC linear momentum must be conserved: before={momentum_before:?} after={momentum_after:?}"
        );
        assert!(
            v_t_after.z < -1e-3,
            "target NPC must be tugged toward grabber (-Z), got {v_t_after:?}"
        );
        assert!(
            v_g_after.z > v_g_before.z + 1e-3,
            "grabber NPC must receive equal-and-opposite pull toward target (+Z)"
        );
    }
}
