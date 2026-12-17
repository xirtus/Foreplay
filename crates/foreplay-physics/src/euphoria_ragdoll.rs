//! Euphoria-Style Active-Balance Ragdoll & Muscle-Driven Physics (`euphoria_ragdoll`).
//!
//! Deterministic, zero-allocation-per-step active ragdoll simulation (`MPL-2.0`) featuring
//! proportional-derivative (PD) muscle torque actuators, center-of-mass balance tracking,
//! automatic stumble recovery stepping, wall-brace arm reflexes, floor settling, and smooth
//! `GettingUp` blend handoff back to `MotionWarpingController`.

use bevy_math::Vec3;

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

impl Default for ActiveRagdollController {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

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
                let side_sign = if limb == RagdollLimbId::RightArm { 1.0 } else { -1.0 };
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
            let torque = scaled_muscle.compute_torque(
                limb.angle_rad,
                target_angles[i],
                limb.angular_vel,
            );
            applied_torques[i] = torque;

            let inertia = limb.id.rotational_inertia();
            let angular_acc = torque / inertia;
            let passive_damping = (-1.5 * dt).exp();
            limb.angular_vel = (limb.angular_vel + angular_acc * dt) * passive_damping;
            limb.angle_rad = (limb.angle_rad + limb.angular_vel * dt).clamp(
                Vec3::splat(-1.8),
                Vec3::splat(1.8),
            );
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
                if let (Some(arm_id), Some(wall_target)) = (self.bracing_arm, self.brace_hand_target)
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

#[cfg(test)]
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
        assert_eq!(last_receipt.brace_hand_target, Some(Vec3::new(-0.85, 1.30, 0.05)));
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
}
