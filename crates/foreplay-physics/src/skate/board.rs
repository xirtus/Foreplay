//! Clean-room `MPL-2.0` 120 Hz skateboard dynamics, surface friction/powerslide,
//! manual balance PID, grind spline lock-in/pop-out, and 24-bone ragdoll state toggle.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use super::flickit::{MAX_TRICK_CANDIDATES, Stance, TrickIntent, TrickKind, fnv1a_u32, fnv1a_u64};

/// Fixed physics simulation rate (`120 Hz`).
pub const FIXED_STEP_HZ: f32 = 120.0;

/// Fixed physics timestep in seconds (`1 / 120 s`).
pub const FIXED_DT: f32 = 1.0 / FIXED_STEP_HZ;

/// Canonical pad input poll rate (`60 Hz`).
pub const INPUT_POLL_HZ: f32 = 60.0;

/// Fixed physics ticks executed per 60 Hz input poll (`2`).
pub const FIXED_TICKS_PER_INPUT_POLL: u32 = 2;

/// Resting deck center-of-mass height above the ground plane (`m`).
pub const DECK_GROUND_HEIGHT: f32 = 0.095;

/// Number of Mixamo joints in the Andreas hero rig / ragdoll body.
pub const SKATER_BONE_COUNT: usize = 24;

/// 24 Mixamo joint names matching the debranded Andreas hero `.glb`.
pub const MIXAMO_BONE_NAMES: [&str; SKATER_BONE_COUNT] = [
    "mixamorig:Hips",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Spine2",
    "mixamorig:Neck",
    "mixamorig:Head",
    "mixamorig:HeadTop_End",
    "mixamorig:LeftShoulder",
    "mixamorig:LeftArm",
    "mixamorig:LeftForeArm",
    "mixamorig:LeftHand",
    "mixamorig:RightShoulder",
    "mixamorig:RightArm",
    "mixamorig:RightForeArm",
    "mixamorig:RightHand",
    "mixamorig:LeftUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:LeftFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg",
    "mixamorig:RightLeg",
    "mixamorig:RightFoot",
    "mixamorig:RightToeBase",
    "mixamorig:HeadFront",
];

/// Surface material taxonomy shared across all 5 skate city districts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum SurfaceMaterial {
    /// Fresh paved street / skatepark flatground (fast, predictable).
    #[default]
    AsphaltSmooth,
    /// Porous coastal limestone (Havana Malecón seawall & plazas).
    CoralStone,
    /// Polished northern embankment granite (Saint Petersburg / Minnesota).
    Granite,
    /// Mirror-smooth civic plaza marble (Singapore Marina / Saint Petersburg).
    Marble,
    /// Interlocking heritage plaza brick (London Southbank / Havana).
    Brick,
    /// Galvanized/painted steel rail or bench coping.
    MetalRail,
}

/// Physical friction and response profile for a `SurfaceMaterial`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SurfaceProfile {
    /// Linear rolling deceleration (`m/s^2`).
    pub rolling_resistance: f32,
    /// Lateral wheel grip factor while carving (`1/s`).
    pub lateral_grip: f32,
    /// Longitudinal deceleration during a powerslide (`m/s^2`).
    pub powerslide_friction: f32,
    /// Longitudinal deceleration while grinding (`m/s^2`).
    pub grind_friction: f32,
    /// Multiplier on tail/nose pop impulse (`0.8..=1.05`).
    pub pop_efficiency: f32,
}

impl SurfaceMaterial {
    /// Look up the clean-room physical profile for this surface.
    #[must_use]
    pub const fn profile(self) -> SurfaceProfile {
        match self {
            Self::AsphaltSmooth => SurfaceProfile {
                rolling_resistance: 0.42,
                lateral_grip: 9.5,
                powerslide_friction: 5.8,
                grind_friction: 2.2,
                pop_efficiency: 1.0,
            },
            Self::CoralStone => SurfaceProfile {
                rolling_resistance: 0.78,
                lateral_grip: 7.8,
                powerslide_friction: 6.6,
                grind_friction: 2.6,
                pop_efficiency: 0.94,
            },
            Self::Granite => SurfaceProfile {
                rolling_resistance: 0.32,
                lateral_grip: 8.6,
                powerslide_friction: 4.9,
                grind_friction: 1.15,
                pop_efficiency: 1.03,
            },
            Self::Marble => SurfaceProfile {
                rolling_resistance: 0.24,
                lateral_grip: 7.4,
                powerslide_friction: 4.1,
                grind_friction: 0.90,
                pop_efficiency: 1.04,
            },
            Self::Brick => SurfaceProfile {
                rolling_resistance: 0.85,
                lateral_grip: 8.9,
                powerslide_friction: 7.1,
                grind_friction: 2.8,
                pop_efficiency: 0.92,
            },
            Self::MetalRail => SurfaceProfile {
                rolling_resistance: 0.30,
                lateral_grip: 6.0,
                powerslide_friction: 3.5,
                grind_friction: 0.65,
                pop_efficiency: 0.98,
            },
        }
    }
}

/// Tail vs. Nose manual classification.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ManualKind {
    TailManual,
    NoseManual,
}

/// Pitch balance PID controller used during Tail and Nose manuals.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ManualBalancePid {
    pub kp: f32,
    pub ki: f32,
    pub kd: f32,
    pub target_pitch_rad: f32,
    pub max_pitch_rad: f32,
    pub instability_torque: f32,
    pub integral: f32,
    pub prev_error: f32,
}

impl Default for ManualBalancePid {
    fn default() -> Self {
        Self::new(14.0, 1.5, 3.2)
    }
}

impl ManualBalancePid {
    /// Construct a manual balance PID controller.
    #[must_use]
    pub const fn new(kp: f32, ki: f32, kd: f32) -> Self {
        Self {
            kp,
            ki,
            kd,
            target_pitch_rad: 0.26,
            max_pitch_rad: 0.58,
            instability_torque: 0.65,
            integral: 0.0,
            prev_error: 0.0,
        }
    }

    /// Reset accumulated integral and derivative state.
    pub fn reset(&mut self) {
        self.integral = 0.0;
        self.prev_error = 0.0;
    }

    /// Compute pitch angular acceleration (`rad/s^2`) given current board pitch,
    /// player stick deflection (`stick_y`), manual kind, and fixed timestep `dt`.
    pub fn step(&mut self, pitch_rad: f32, stick_y: f32, kind: ManualKind, dt: f32) -> f32 {
        self.step_with_drift_scale(pitch_rad, stick_y, kind, dt, 1.0)
    }

    /// Compute pitch angular acceleration (`rad/s^2`) with repeat-scaled instability drift.
    pub fn step_with_drift_scale(
        &mut self,
        pitch_rad: f32,
        stick_y: f32,
        kind: ManualKind,
        dt: f32,
        drift_scale: f32,
    ) -> f32 {
        let sign = match kind {
            ManualKind::TailManual => 1.0,
            ManualKind::NoseManual => -1.0,
        };
        let desired_pitch = sign * self.target_pitch_rad - stick_y * 0.14;
        let error = desired_pitch - pitch_rad;
        self.integral = (self.integral + error * dt).clamp(-0.5, 0.5);
        let derivative = if dt > 0.0 {
            (error - self.prev_error) / dt
        } else {
            0.0
        };
        self.prev_error = error;

        // Inverted-pendulum drift away from target scaled by repeat-count tightness.
        let scale = drift_scale.max(1.0);
        let drift = (pitch_rad - sign * self.target_pitch_rad) * self.instability_torque * scale;
        self.kp * error + self.ki * self.integral + self.kd * derivative + drift
    }

    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u32(hash, self.kp.to_bits());
        fnv1a_u32(hash, self.ki.to_bits());
        fnv1a_u32(hash, self.kd.to_bits());
        fnv1a_u32(hash, self.target_pitch_rad.to_bits());
        fnv1a_u32(hash, self.max_pitch_rad.to_bits());
        fnv1a_u32(hash, self.instability_torque.to_bits());
        fnv1a_u32(hash, self.integral.to_bits());
        fnv1a_u32(hash, self.prev_error.to_bits());
    }
}

/// Supported rail and ledge grind classifications.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum GrindKind {
    FiftyFifty,
    FiveO,
    Nosegrind,
    Boardslide,
    Lipslide,
    Crooked,
}

impl GrindKind {
    /// Base points awarded for locking into this grind.
    #[must_use]
    pub const fn base_points(self) -> u32 {
        match self {
            Self::FiftyFifty => 150,
            Self::FiveO | Self::Nosegrind | Self::Boardslide => 220,
            Self::Lipslide | Self::Crooked => 300,
        }
    }

    /// Canonical display name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FiftyFifty => "50-50",
            Self::FiveO => "5-0",
            Self::Nosegrind => "Nosegrind",
            Self::Boardslide => "Boardslide",
            Self::Lipslide => "Lipslide",
            Self::Crooked => "Crooked",
        }
    }
}

/// Parametric linear rail/ledge spline segment in world space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrindSpline {
    pub id: u32,
    pub start: Vec3,
    pub end: Vec3,
    pub radius: f32,
    pub surface: SurfaceMaterial,
}

impl GrindSpline {
    /// Construct a new grindable rail or ledge segment.
    #[must_use]
    pub const fn new(
        id: u32,
        start: Vec3,
        end: Vec3,
        radius: f32,
        surface: SurfaceMaterial,
    ) -> Self {
        Self {
            id,
            start,
            end,
            radius,
            surface,
        }
    }

    /// Segment length in meters.
    #[must_use]
    pub fn length(&self) -> f32 {
        (self.end - self.start).length()
    }

    /// Unit tangent direction from `start` to `end`.
    #[must_use]
    pub fn tangent(&self) -> Vec3 {
        (self.end - self.start).normalize_or_zero()
    }

    /// Evaluate point on the spline at normalized parameter `t in [0.0, 1.0]`.
    #[must_use]
    pub fn point_at(&self, t: f32) -> Vec3 {
        self.start.lerp(self.end, t.clamp(0.0, 1.0))
    }

    /// Closest point on the spline segment to `pos`.
    /// Returns `(param_t, closest_point, distance)`.
    #[must_use]
    pub fn closest_point(&self, pos: Vec3) -> (f32, Vec3, f32) {
        let ab = self.end - self.start;
        let len_sq = ab.length_squared();
        if len_sq <= 1e-8 {
            let d = (pos - self.start).length();
            return (0.0, self.start, d);
        }
        let t = ((pos - self.start).dot(ab) / len_sq).clamp(0.0, 1.0);
        let pt = self.start + ab * t;
        (t, pt, (pos - pt).length())
    }
}

/// Current motion state of the skateboard.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum BoardMotionState {
    /// All four wheels rolling on ground.
    #[default]
    Grounded,
    /// Balancing on tail or nose wheels.
    Manual {
        kind: ManualKind,
        duration_secs: f32,
    },
    /// Free-flight after pop, launch, or rail exit.
    Airborne,
    /// Parabolic wallride along a near-vertical wall surface.
    WallRiding { wall_id: u32, duration_secs: f32 },
    /// Locked onto a `GrindSpline`.
    Grinding {
        rail_id: u32,
        kind: GrindKind,
        param_t: f32,
        direction_sign: f32,
        balance: f32,
        duration_secs: f32,
    },
    /// Detached from skater during ragdoll wipeout.
    WipedOut,
}

/// 24-bone animation vs. ragdoll simulation mode.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum RagdollMode {
    #[default]
    Animated,
    Ragdoll,
    Recovering,
}

/// Precomputed 24-bone animated vs. ragdoll inverse-mass / inverse-inertia cache switch.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SkaterRagdollState {
    pub mode: RagdollMode,
    pub animated_inv_mass: [f32; SKATER_BONE_COUNT],
    pub ragdoll_inv_mass: [f32; SKATER_BONE_COUNT],
    pub animated_inv_inertia: [f32; SKATER_BONE_COUNT],
    pub ragdoll_inv_inertia: [f32; SKATER_BONE_COUNT],
    pub active_inv_mass: [f32; SKATER_BONE_COUNT],
    pub active_inv_inertia: [f32; SKATER_BONE_COUNT],
    pub board_detached: bool,
    pub recovery_timer: f32,
    pub bail_impulse: f32,
}

impl Default for SkaterRagdollState {
    fn default() -> Self {
        Self::new()
    }
}

impl SkaterRagdollState {
    /// Precompute anatomical 24-bone inverse masses and inverse inertias
    /// matching the Mixamo skeleton, starting in `RagdollMode::Animated`.
    #[must_use]
    pub fn new() -> Self {
        // Approximate anatomical segment masses (kg) for a 72 kg skater across 24 Mixamo joints.
        const SEGMENT_MASSES: [f32; SKATER_BONE_COUNT] = [
            11.0, // Hips
            8.0,  // Spine
            7.5,  // Spine1
            6.5,  // Spine2
            1.6,  // Neck
            4.2,  // Head
            0.5,  // HeadTop_End
            1.4,  // LeftShoulder
            2.2,  // LeftArm
            1.6,  // LeftForeArm
            0.6,  // LeftHand
            1.4,  // RightShoulder
            2.2,  // RightArm
            1.6,  // RightForeArm
            0.6,  // RightHand
            7.2,  // LeftUpLeg
            3.4,  // LeftLeg
            1.1,  // LeftFoot
            0.35, // LeftToeBase
            7.2,  // RightUpLeg
            3.4,  // RightLeg
            1.1,  // RightFoot
            0.35, // RightToeBase
            0.3,  // HeadFront
        ];

        let animated_inv_mass = [0.0; SKATER_BONE_COUNT];
        let animated_inv_inertia = [0.0; SKATER_BONE_COUNT];
        let mut ragdoll_inv_mass = [0.0; SKATER_BONE_COUNT];
        let mut ragdoll_inv_inertia = [0.0; SKATER_BONE_COUNT];

        for i in 0..SKATER_BONE_COUNT {
            let m = SEGMENT_MASSES[i];
            ragdoll_inv_mass[i] = 1.0 / m;
            // Approximate thin-rod/capsule rotational inertia I ≈ 0.04 * m
            ragdoll_inv_inertia[i] = 1.0 / (0.04 * m);
        }

        Self {
            mode: RagdollMode::Animated,
            animated_inv_mass,
            ragdoll_inv_mass,
            animated_inv_inertia,
            ragdoll_inv_inertia,
            active_inv_mass: animated_inv_mass,
            active_inv_inertia: animated_inv_inertia,
            board_detached: false,
            recovery_timer: 0.0,
            bail_impulse: 0.0,
        }
    }

    /// Atomically switch all 24 bones to ragdoll inverse-mass/inertia caches and detach board.
    pub fn trigger_wipeout(&mut self, impact_impulse: f32, recovery_secs: f32) {
        self.mode = RagdollMode::Ragdoll;
        self.active_inv_mass = self.ragdoll_inv_mass;
        self.active_inv_inertia = self.ragdoll_inv_inertia;
        self.board_detached = true;
        self.recovery_timer = recovery_secs.max(0.25);
        self.bail_impulse = impact_impulse;
    }

    /// Advance wipeout recovery timer; returns `true` on the tick when full animated control resumes.
    pub fn step_recovery(&mut self, dt: f32) -> bool {
        if self.mode == RagdollMode::Animated {
            return false;
        }
        self.recovery_timer = (self.recovery_timer - dt).max(0.0);
        if self.recovery_timer <= 0.35 && self.mode == RagdollMode::Ragdoll {
            self.mode = RagdollMode::Recovering;
        }
        if self.recovery_timer <= 0.0 {
            self.restore_animated();
            return true;
        }
        false
    }

    /// Atomically switch all 24 bones back to kinematic animated caches and reattach board.
    pub fn restore_animated(&mut self) {
        self.mode = RagdollMode::Animated;
        self.active_inv_mass = self.animated_inv_mass;
        self.active_inv_inertia = self.animated_inv_inertia;
        self.board_detached = false;
        self.recovery_timer = 0.0;
        self.bail_impulse = 0.0;
    }

    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u32(hash, self.mode as u32);
        fnv1a_u32(hash, u32::from(self.board_detached));
        fnv1a_u32(hash, self.recovery_timer.to_bits());
        fnv1a_u32(hash, self.bail_impulse.to_bits());
        for i in 0..SKATER_BONE_COUNT {
            fnv1a_u32(hash, self.active_inv_mass[i].to_bits());
            fnv1a_u32(hash, self.active_inv_inertia[i].to_bits());
        }
    }
}

/// Complete kinematic/dynamic state of the skateboard at 120 Hz.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SkateboardState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub roll_rad: f32,
    pub angular_velocity: Vec3,
    pub stance: Stance,
    pub motion: BoardMotionState,
    pub powersliding: bool,
    pub manual_pid: ManualBalancePid,
    pub surface: SurfaceMaterial,
    pub accumulated_roll: f32,
    pub accumulated_yaw: f32,
    pub grind_cooldown_secs: f32,
    /// Remaining pitch-leveling duration (`s`) for an active mid-air spine transfer.
    pub spine_transfer_secs: f32,
    /// Board pitch captured at the moment `trigger_spine_transfer` fired.
    pub spine_start_pitch_rad: f32,
    /// Total duration (`s`) of the current spine transfer pitch slerp.
    pub spine_total_secs: f32,
    /// Whether the active manual was entered via a THPS revert chain.
    pub manual_entered_via_revert: bool,
    /// Whether the player has engaged the balance stick during a revert-chained manual.
    pub manual_stick_engaged: bool,
}

impl Default for SkateboardState {
    fn default() -> Self {
        Self::new()
    }
}

impl SkateboardState {
    /// Spawn a grounded skateboard at the origin facing `+Z`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            position: Vec3::new(0.0, DECK_GROUND_HEIGHT, 0.0),
            velocity: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            angular_velocity: Vec3::ZERO,
            stance: Stance::Regular,
            motion: BoardMotionState::Grounded,
            powersliding: false,
            manual_pid: ManualBalancePid::default(),
            surface: SurfaceMaterial::AsphaltSmooth,
            accumulated_roll: 0.0,
            accumulated_yaw: 0.0,
            grind_cooldown_secs: 0.0,
            spine_transfer_secs: 0.0,
            spine_start_pitch_rad: 0.0,
            spine_total_secs: 0.12,
            manual_entered_via_revert: false,
            manual_stick_engaged: false,
        }
    }

    /// Horizontal forward unit vector derived from `yaw_rad` (`0.0` => `+Z`).
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw_rad.sin(), 0.0, self.yaw_rad.cos())
    }

    /// Horizontal right unit vector derived from `yaw_rad` (`0.0` => `+X`).
    #[must_use]
    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw_rad.cos(), 0.0, -self.yaw_rad.sin())
    }

    /// Horizontal ground speed (`m/s`).
    #[must_use]
    pub fn speed_xz(&self) -> f32 {
        (self.velocity.x * self.velocity.x + self.velocity.z * self.velocity.z).sqrt()
    }

    /// Apply pop vertical impulse and trick-specific flip/shuvit angular velocity.
    pub fn apply_pop_and_flip(
        &mut self,
        intent: TrickIntent,
        base_pop_impulse: f32,
        flip_angular_speed: f32,
        shuv_angular_speed: f32,
    ) {
        let profile = self.surface.profile();
        let velocity_scale = (0.85 + 0.15 * intent.flick_velocity).clamp(0.85, 1.15);
        let pop = base_pop_impulse * profile.pop_efficiency * velocity_scale;

        self.velocity.y = pop;
        self.motion = BoardMotionState::Airborne;
        self.powersliding = false;
        self.manual_pid.reset();
        self.accumulated_roll = 0.0;
        self.accumulated_yaw = 0.0;
        self.grind_cooldown_secs = 0.12;
        self.spine_transfer_secs = 0.0;
        self.manual_entered_via_revert = false;
        self.manual_stick_engaged = false;

        // Flip direction mirrors laterally in Goofy/Switch stances.
        let mirror_x = if intent.stance.mirror_state().flip_x {
            -1.0
        } else {
            1.0
        };

        let (pitch_rate, yaw_rate, roll_rate) = match intent.trick {
            TrickKind::Ollie => (1.8, 0.0, 0.0),
            TrickKind::Nollie => (-1.8, 0.0, 0.0),
            TrickKind::Kickflip => (1.2, 0.0, -flip_angular_speed * mirror_x),
            TrickKind::Heelflip => (1.2, 0.0, flip_angular_speed * mirror_x),
            TrickKind::PopShuvit => (0.8, -shuv_angular_speed * mirror_x, 0.0),
            TrickKind::FrontsideShuvit => (0.8, shuv_angular_speed * mirror_x, 0.0),
            TrickKind::TreFlip => (
                1.0,
                -shuv_angular_speed * 2.0 * mirror_x,
                -flip_angular_speed * mirror_x,
            ),
            TrickKind::LaserFlip => (
                1.0,
                shuv_angular_speed * 2.0 * mirror_x,
                flip_angular_speed * mirror_x,
            ),
            TrickKind::Hardflip => (
                1.4,
                shuv_angular_speed * mirror_x,
                -flip_angular_speed * mirror_x,
            ),
            TrickKind::InwardHeelflip => (
                1.4,
                -shuv_angular_speed * mirror_x,
                flip_angular_speed * mirror_x,
            ),
        };

        self.angular_velocity = Vec3::new(pitch_rate, yaw_rate, roll_rate);
    }

    /// Classify the grind type from board orientation relative to rail tangent and pitch.
    #[must_use]
    pub fn classify_grind(&self, rail_tangent: Vec3, stick_y: f32) -> GrindKind {
        let board_fwd = self.forward();
        let alignment = board_fwd.dot(rail_tangent).abs().clamp(0.0, 1.0);

        if alignment < 0.55 {
            // Board perpendicular to rail: Boardslide vs Lipslide depending on cross sign.
            let cross_y = board_fwd.x * rail_tangent.z - board_fwd.z * rail_tangent.x;
            if cross_y >= 0.0 {
                GrindKind::Boardslide
            } else {
                GrindKind::Lipslide
            }
        } else if alignment < 0.85 && (self.pitch_rad < -0.10 || stick_y > 0.35) {
            GrindKind::Crooked
        } else if self.pitch_rad > 0.14 || stick_y < -0.35 {
            GrindKind::FiveO
        } else if self.pitch_rad < -0.14 || stick_y > 0.35 {
            GrindKind::Nosegrind
        } else {
            GrindKind::FiftyFifty
        }
    }

    /// Check whether the deck landed upright within safe roll/pitch tolerances.
    #[must_use]
    pub fn is_landing_upright(&self) -> bool {
        let wrapped_roll = wrap_angle_pi(self.roll_rad).abs();
        let wrapped_pitch = wrap_angle_pi(self.pitch_rad).abs();
        wrapped_roll <= 0.65 && wrapped_pitch <= 0.75
    }

    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        for v in [
            self.position.x,
            self.position.y,
            self.position.z,
            self.velocity.x,
            self.velocity.y,
            self.velocity.z,
            self.yaw_rad,
            self.pitch_rad,
            self.roll_rad,
            self.angular_velocity.x,
            self.angular_velocity.y,
            self.angular_velocity.z,
            self.accumulated_roll,
            self.accumulated_yaw,
            self.grind_cooldown_secs,
            self.spine_transfer_secs,
            self.spine_start_pitch_rad,
            self.spine_total_secs,
        ] {
            fnv1a_u32(hash, v.to_bits());
        }
        fnv1a_u32(hash, u32::from(self.manual_entered_via_revert));
        fnv1a_u32(hash, u32::from(self.manual_stick_engaged));
        fnv1a_u32(hash, self.stance as u32);
        fnv1a_u32(hash, u32::from(self.powersliding));
        fnv1a_u32(hash, self.surface as u32);
        self.manual_pid.hash_bits(hash);
        match self.motion {
            BoardMotionState::Grounded => fnv1a_u64(hash, 0),
            BoardMotionState::Manual {
                kind,
                duration_secs,
            } => {
                fnv1a_u64(hash, 1);
                fnv1a_u32(hash, kind as u32);
                fnv1a_u32(hash, duration_secs.to_bits());
            }
            BoardMotionState::Airborne => fnv1a_u64(hash, 2),
            BoardMotionState::WallRiding {
                wall_id,
                duration_secs,
            } => {
                fnv1a_u64(hash, 5);
                fnv1a_u32(hash, wall_id);
                fnv1a_u32(hash, duration_secs.to_bits());
            }
            BoardMotionState::Grinding {
                rail_id,
                kind,
                param_t,
                direction_sign,
                balance,
                duration_secs,
            } => {
                fnv1a_u64(hash, 3);
                fnv1a_u32(hash, rail_id);
                fnv1a_u32(hash, kind as u32);
                fnv1a_u32(hash, param_t.to_bits());
                fnv1a_u32(hash, direction_sign.to_bits());
                fnv1a_u32(hash, balance.to_bits());
                fnv1a_u32(hash, duration_secs.to_bits());
            }
            BoardMotionState::WipedOut => fnv1a_u64(hash, 4),
        }
    }
}

/// Wrap an angle in radians into `[-PI, PI]`.
#[must_use]
pub fn wrap_angle_pi(angle: f32) -> f32 {
    let mut a =
        (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    if a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

/// Unified gameplay physics & combo-chaining mode synthesizing `Skate 2/3`, `THPS`, and `SSX Tricky`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum SkateHybridMode {
    /// Faithful `Skate 2/3` simulation: Flick-It gestures, zero revert grace, zero repeat balance drift.
    #[default]
    PureSim,
    /// Balanced hybrid: Flick-It + THPS revert-to-manual, spine transfer, acid drop, wallplant, and SSX Flow.
    HybridPro,
    /// Full arcade combo flow: maximum acid-drop conversion, tighter repeat-balance drift, and faster spins.
    ArcadeCombo,
}

impl SkateHybridMode {
    /// Base revert grace window (`s`) upon landing from air/vert (`0.0` in `PureSim`, `0.55` otherwise).
    #[must_use]
    pub const fn revert_base_secs(self) -> f32 {
        match self {
            Self::PureSim => 0.0,
            Self::HybridPro | Self::ArcadeCombo => 0.55,
        }
    }

    /// Mode-specific repeat-scaling alpha for `(1.0 + alpha * repeat_count)^1.35`.
    #[must_use]
    pub const fn balance_repeat_alpha(self) -> f32 {
        match self {
            Self::PureSim => 0.0,
            Self::HybridPro => 0.28,
            Self::ArcadeCombo => 0.40,
        }
    }

    /// Acid-drop vertical-to-horizontal kinetic energy conversion efficiency.
    #[must_use]
    pub const fn acid_drop_efficiency(self) -> f32 {
        match self {
            Self::PureSim => 0.35,
            Self::HybridPro => 0.75,
            Self::ArcadeCombo => 0.95,
        }
    }

    /// Horizontal air-spin angular velocity multiplier.
    #[must_use]
    pub const fn air_spin_multiplier(self) -> f32 {
        match self {
            Self::PureSim => 1.0,
            Self::HybridPro => 1.25,
            Self::ArcadeCombo => 1.65,
        }
    }

    /// Numeric index (`0`, `1`, `2`) for `FeelSpecKnob` serialization.
    #[must_use]
    pub const fn to_knob_index(self) -> f64 {
        match self {
            Self::PureSim => 0.0,
            Self::HybridPro => 1.0,
            Self::ArcadeCombo => 2.0,
        }
    }

    /// Decode from a `FeelSpecKnob` numeric value.
    #[must_use]
    pub fn from_knob_index(val: f64) -> Self {
        match val.round() as i32 {
            1 => Self::HybridPro,
            2.. => Self::ArcadeCombo,
            _ => Self::PureSim,
        }
    }
}

/// Compute THPS-style repeat-scaled balance drift multiplier: `(1.0 + alpha * repeat_count)^exponent`.
#[must_use]
pub fn balance_drift_scale(alpha: f32, repeat_count: u32, exponent: f32) -> f32 {
    if alpha <= 0.0 || repeat_count == 0 {
        return 1.0;
    }
    (1.0 + alpha * repeat_count as f32).powf(exponent.max(0.1))
}

/// THPS-style post-landing revert grace window (`0.55 s * 0.85^revert_count`)
/// that chains air tricks seamlessly into a `Manual` instead of banking the combo.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct RevertWindow {
    /// Remaining time (`s`) during which triggering revert chains into a manual.
    pub remaining_secs: f32,
    /// Full computed window duration for the current landing.
    pub total_secs: f32,
    /// Number of reverts chained within the current unbanked combo.
    pub revert_count: u32,
    /// Whether the current landing already triggered a revert.
    pub reverted: bool,
}

impl RevertWindow {
    /// Compute decayed revert window duration: `base_secs * 0.85^revert_count`.
    #[must_use]
    pub fn window_duration(base_secs: f32, revert_count: u32) -> f32 {
        if base_secs <= 0.0 {
            return 0.0;
        }
        base_secs * 0.85_f32.powi(revert_count.min(32) as i32)
    }

    /// Open a new revert window on landing from air/vert.
    pub fn open(&mut self, base_secs: f32) {
        let dur = Self::window_duration(base_secs, self.revert_count);
        self.total_secs = dur;
        self.remaining_secs = dur;
        self.reverted = false;
    }

    /// Returns `true` while the player can still trigger a revert to chain into a manual.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.remaining_secs > 0.0 && !self.reverted
    }

    /// Advance the window timer by `dt`; returns `true` on the tick when the window expires un-reverted.
    pub fn step(&mut self, dt: f32) -> bool {
        if !self.is_open() {
            return false;
        }
        self.remaining_secs = (self.remaining_secs - dt).max(0.0);
        self.remaining_secs <= 0.0
    }

    /// Record a successful revert into manual and increment `revert_count`.
    pub fn consume_revert(&mut self) {
        self.reverted = true;
        self.remaining_secs = 0.0;
        self.revert_count = self.revert_count.saturating_add(1);
    }

    /// Reset window and per-combo revert counter once a combo banks or wipes out.
    pub fn reset_combo(&mut self) {
        self.remaining_secs = 0.0;
        self.total_secs = 0.0;
        self.revert_count = 0;
        self.reverted = false;
    }

    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u32(hash, self.remaining_secs.to_bits());
        fnv1a_u32(hash, self.total_secs.to_bits());
        fnv1a_u32(hash, self.revert_count);
        fnv1a_u32(hash, u32::from(self.reverted));
    }
}

/// Rideable vertical or near-vertical wall plane segment in world space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WallSurface {
    pub id: u32,
    pub start: Vec3,
    pub end: Vec3,
    pub height: f32,
    pub normal: Vec3,
}

impl WallSurface {
    /// Construct a vertical wall segment from horizontal endpoints, height, and outward normal.
    #[must_use]
    pub fn new(id: u32, start: Vec3, end: Vec3, height: f32, normal: Vec3) -> Self {
        let horiz_n = Vec3::new(normal.x, 0.0, normal.z).normalize_or_zero();
        let fallback_n = if horiz_n.length_squared() > 1e-6 {
            horiz_n
        } else {
            let d = Vec3::new(end.x - start.x, 0.0, end.z - start.z).normalize_or_zero();
            Vec3::new(-d.z, 0.0, d.x)
        };
        Self {
            id,
            start,
            end,
            height: height.max(0.5),
            normal: fallback_n,
        }
    }

    /// Unit horizontal tangent vector from `start` to `end`.
    #[must_use]
    pub fn tangent(&self) -> Vec3 {
        Vec3::new(self.end.x - self.start.x, 0.0, self.end.z - self.start.z).normalize_or_zero()
    }

    /// Closest point on the wall's horizontal footprint segment (`(param_t, closest_pt, dist_xz)`).
    #[must_use]
    pub fn closest_horizontal_point(&self, pos: Vec3) -> (f32, Vec3, f32) {
        let a = Vec3::new(self.start.x, 0.0, self.start.z);
        let b = Vec3::new(self.end.x, 0.0, self.end.z);
        let p = Vec3::new(pos.x, 0.0, pos.z);
        let ab = b - a;
        let len_sq = ab.length_squared();
        if len_sq <= 1e-8 {
            return (0.0, self.start, (p - a).length());
        }
        let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        let base_y = self.start.y + (self.end.y - self.start.y) * t;
        let pt = Vec3::new(a.x + ab.x * t, base_y, a.z + ab.z * t);
        let dist = Vec3::new(pos.x - pt.x, 0.0, pos.z - pt.z).length();
        (t, pt, dist)
    }

    /// Returns `true` if `y` is within the rideable vertical span of this wall.
    #[must_use]
    pub fn contains_height(&self, y: f32, param_t: f32) -> bool {
        let base_y = self.start.y + (self.end.y - self.start.y) * param_t.clamp(0.0, 1.0);
        y >= base_y + 0.15 && y <= base_y + self.height
    }
}

/// Active wallride & wallplant state tracked across airborne wall contact.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WallRideState {
    pub active: bool,
    pub wall_id: u32,
    pub wall_normal: Vec3,
    pub wall_tangent: Vec3,
    pub duration_secs: f32,
    pub cooldown_secs: f32,
    pub last_wall_id: u32,
}

impl WallRideState {
    /// Start riding a wall with outward `wall_normal` and travel `velocity`.
    pub fn begin(&mut self, wall_id: u32, wall_normal: Vec3, velocity: Vec3) {
        let n = Vec3::new(wall_normal.x, 0.0, wall_normal.z).normalize_or_zero();
        let n = if n.length_squared() > 1e-6 {
            n
        } else {
            Vec3::Z
        };
        // Project horizontal velocity onto the wall plane tangent.
        let v_xz = Vec3::new(velocity.x, 0.0, velocity.z);
        let along = v_xz - n * v_xz.dot(n);
        let tangent = if along.length_squared() > 1e-5 {
            along.normalize()
        } else {
            Vec3::new(-n.z, 0.0, n.x)
        };
        self.active = true;
        self.wall_id = wall_id;
        self.wall_normal = n;
        self.wall_tangent = tangent;
        self.duration_secs = 0.0;
    }

    /// End the active wallride and start re-attach cooldown for `wall_id`.
    pub fn end_ride(&mut self, cooldown_secs: f32) {
        self.last_wall_id = self.wall_id;
        self.active = false;
        self.duration_secs = 0.0;
        self.cooldown_secs = cooldown_secs.max(0.0);
    }

    /// Tick wall-attach cooldown while airborne/grounded.
    pub fn step_cooldown(&mut self, dt: f32) {
        self.cooldown_secs = (self.cooldown_secs - dt).max(0.0);
    }

    /// Returns `true` if `wall_id` is eligible for attaching (blocking instant re-latch exploits).
    #[must_use]
    pub fn can_attach(&self, wall_id: u32) -> bool {
        !self.active && (self.cooldown_secs <= 0.0 || wall_id != self.last_wall_id)
    }

    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u32(hash, u32::from(self.active));
        fnv1a_u32(hash, self.wall_id);
        for v in [
            self.wall_normal.x,
            self.wall_normal.y,
            self.wall_normal.z,
            self.wall_tangent.x,
            self.wall_tangent.y,
            self.wall_tangent.z,
            self.duration_secs,
            self.cooldown_secs,
        ] {
            fnv1a_u32(hash, v.to_bits());
        }
        fnv1a_u32(hash, self.last_wall_id);
    }
}

/// SSX Tricky-inspired Flow meter (`0.0..=100.0`) unlocking Uber Tricky pop/spin multipliers at `100.0`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FlowMeter {
    /// Current fill level in `0.0..=100.0`.
    pub value: f32,
    /// Whether Uber Tricky mode is currently active (`value` reached `100.0`).
    pub uber_tricky_active: bool,
    /// Remaining Uber Tricky active duration (`s`).
    pub uber_remaining_secs: f32,
    /// Per-trick repeat count used for diversity scaling `1 / (1 + 0.5 * repeats)`.
    pub trick_counts: [u16; MAX_TRICK_CANDIDATES],
}

impl Default for FlowMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl FlowMeter {
    /// Construct an empty Flow meter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            value: 0.0,
            uber_tricky_active: false,
            uber_remaining_secs: 0.0,
            trick_counts: [0; MAX_TRICK_CANDIDATES],
        }
    }

    /// Credit a cleanly landed trick into the Flow meter; returns `true` if Uber Tricky just activated.
    pub fn record_clean_trick(
        &mut self,
        trick: TrickKind,
        base_gain: f32,
        uber_duration_secs: f32,
    ) -> bool {
        let idx = (trick as usize).min(MAX_TRICK_CANDIDATES - 1);
        let repeats = self.trick_counts[idx];
        let diversity = 1.0 / (1.0 + 0.5 * f32::from(repeats));
        let tier_scale = ((trick.base_points() as f32) / 250.0).clamp(0.6, 2.0);
        self.trick_counts[idx] = repeats.saturating_add(1);

        let gained = base_gain.max(0.0) * tier_scale * diversity;
        self.value = (self.value + gained).clamp(0.0, 100.0);

        if self.value >= 100.0 - 1e-4 {
            self.value = 100.0;
            let newly_activated = !self.uber_tricky_active;
            self.uber_tricky_active = true;
            self.uber_remaining_secs = self.uber_remaining_secs.max(uber_duration_secs.max(0.5));
            return newly_activated;
        }
        false
    }

    /// Advance active Uber Tricky drain by `dt`.
    pub fn step(&mut self, dt: f32, uber_duration_secs: f32) {
        if !self.uber_tricky_active {
            return;
        }
        self.uber_remaining_secs = (self.uber_remaining_secs - dt).max(0.0);
        let denom = uber_duration_secs.max(0.1);
        self.value = ((self.uber_remaining_secs / denom) * 100.0).clamp(0.0, 100.0);
        if self.uber_remaining_secs <= 0.0 {
            self.uber_tricky_active = false;
            self.value = 0.0;
            self.trick_counts = [0; MAX_TRICK_CANDIDATES];
        }
    }

    /// Reset Flow & Uber state on wipeout.
    pub fn reset(&mut self) {
        self.value = 0.0;
        self.uber_tricky_active = false;
        self.uber_remaining_secs = 0.0;
        self.trick_counts = [0; MAX_TRICK_CANDIDATES];
    }

    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u32(hash, self.value.to_bits());
        fnv1a_u32(hash, u32::from(self.uber_tricky_active));
        fnv1a_u32(hash, self.uber_remaining_secs.to_bits());
        for c in self.trick_counts {
            fnv1a_u32(hash, u32::from(c));
        }
    }
}
