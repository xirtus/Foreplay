//! Convergence Phase 4 — Unified Player Controller (`Hyper 3P` <-> `Voyager FPS` <-> `Heroic Flight`).
//!
//! Decouples mode-agnostic [`GameplayAction`]s from [`CameraMode`] and hot-swaps
//! camera rig parameters, input routing, [`HyperFpsArmSolver`] true-body-awareness IK,
//! and [`HeroicFlightDynamics`] aerodynamic flight smoothly with zero momentum discontinuity.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::PI;

use bevy_ecs::prelude::Component;
use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::hyper_fps_rig::{
    HYPER_FPS_DT, HYPER_FPS_SIM_HZ, HyperFpsArmSolver, HyperFpsInputState, HyperFpsPoseOutput,
    ShoulderSide,
};
use crate::weapon::{ActivePerspective, PerspectiveMode, PerspectiveRig};

/// Canonical fixed simulation rate in Hz for [`UnifiedPlayerController`].
pub const UNIFIED_SIM_HZ: u32 = HYPER_FPS_SIM_HZ;

/// Canonical fixed step duration in seconds (`1.0 / 120.0`).
pub const UNIFIED_DT: f32 = HYPER_FPS_DT;

/// Default cubic-Hermite mode transition duration in seconds (`30 ticks` at 120 Hz).
pub const DEFAULT_MODE_BLEND_DURATION_S: f32 = 0.25;

/// Serde adapter for `bevy_math::Quat` (workspace `bevy_math` omits `serialize` feature).
mod serde_quat {
    use bevy_math::Quat;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(q: &Quat, s: S) -> Result<S::Ok, S::Error> {
        [q.x, q.y, q.z, q.w].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Quat, D::Error> {
        let [x, y, z, w] = <[f32; 4]>::deserialize(d)?;
        Ok(Quat::from_xyzw(x, y, z, w))
    }
}

/// Active camera and locomotion presentation mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CameraMode {
    /// Over-the-shoulder third-person action/survival camera.
    #[default]
    Hyper3P,
    /// True-body-awareness first-person shooter camera driven by [`HyperFpsArmSolver`].
    VoyagerFPS,
    /// Aerodynamic heroic flight camera with dynamic boom and banking.
    HeroicFlight,
}

impl CameraMode {
    /// Returns the canonical target camera and IK parameters for this mode.
    #[must_use]
    pub const fn camera_params(self) -> ModeCameraParams {
        match self {
            Self::Hyper3P => ModeCameraParams {
                fov_deg: 78.0,
                arm_length_m: 3.2,
                shoulder_offset_m: 0.45,
                pitch_min_deg: -70.0,
                pitch_max_deg: 75.0,
                fps_ik_weight: 0.0,
            },
            Self::VoyagerFPS => ModeCameraParams {
                fov_deg: 90.0,
                arm_length_m: 0.0,
                shoulder_offset_m: 0.0,
                pitch_min_deg: -88.0,
                pitch_max_deg: 88.0,
                fps_ik_weight: 1.0,
            },
            Self::HeroicFlight => ModeCameraParams {
                fov_deg: 102.0,
                arm_length_m: 5.0,
                shoulder_offset_m: 0.0,
                pitch_min_deg: -82.0,
                pitch_max_deg: 82.0,
                fps_ik_weight: 0.0,
            },
        }
    }

    /// Maps this camera mode to the corresponding [`ActivePerspective`].
    #[must_use]
    pub const fn active_perspective(self) -> ActivePerspective {
        match self {
            Self::VoyagerFPS => ActivePerspective::Fpp,
            Self::Hyper3P | Self::HeroicFlight => ActivePerspective::Tpp,
        }
    }
}

/// Mode-agnostic gameplay actions decoupled from [`CameraMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameplayAction {
    PrimaryFire,
    SecondaryFire,
    Interact,
    Dash,
    Jump,
    Crouch,
    Reload,
    TogglePerspective,
    ToggleFlight,
    SwapShoulder,
}

/// Camera and IK parameters smoothly interpolated during a [`ModeTransitionBlend`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModeCameraParams {
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
    /// Boom / spring-arm length behind character eye pivot in meters.
    pub arm_length_m: f32,
    /// Lateral shoulder offset magnitude in meters (signed by [`ShoulderSide`] at evaluation).
    pub shoulder_offset_m: f32,
    /// Minimum camera pitch angle in degrees.
    pub pitch_min_deg: f32,
    /// Maximum camera pitch angle in degrees.
    pub pitch_max_deg: f32,
    /// First-person arm IK presentation weight in `[0.0, 1.0]`.
    pub fps_ik_weight: f32,
}

impl ModeCameraParams {
    /// Linearly interpolates all fields between `self` and `other` using factor `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let s = t.clamp(0.0, 1.0);
        Self {
            fov_deg: lerp_f32(self.fov_deg, other.fov_deg, s),
            arm_length_m: lerp_f32(self.arm_length_m, other.arm_length_m, s),
            shoulder_offset_m: lerp_f32(self.shoulder_offset_m, other.shoulder_offset_m, s),
            pitch_min_deg: lerp_f32(self.pitch_min_deg, other.pitch_min_deg, s),
            pitch_max_deg: lerp_f32(self.pitch_max_deg, other.pitch_max_deg, s),
            fps_ik_weight: lerp_f32(self.fps_ik_weight, other.fps_ik_weight, s),
        }
    }
}

/// Smooth cubic-Hermite (`3t^2 - 2t^3`) transition between [`CameraMode`] rigs.
///
/// Re-targeting mid-transition snapshots the current blended pose as the new start
/// state so switching `Hyper3P <-> VoyagerFPS <-> HeroicFlight` never snaps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModeTransitionBlend {
    /// Mode from which the current transition started.
    pub from_mode: CameraMode,
    /// Target mode of the current transition.
    pub to_mode: CameraMode,
    /// Captured starting camera parameters (continuous even on mid-blend retargets).
    pub from_params: ModeCameraParams,
    /// Target camera parameters.
    pub to_params: ModeCameraParams,
    /// Total transition duration in seconds (default `0.25 s` = `30 ticks` at 120 Hz).
    pub duration_s: f32,
    /// Elapsed time in seconds along the active transition.
    pub elapsed_s: f32,
}

impl ModeTransitionBlend {
    /// Creates a settled transition already converged on `initial_mode`.
    #[must_use]
    pub fn settled(initial_mode: CameraMode) -> Self {
        let params = initial_mode.camera_params();
        Self {
            from_mode: initial_mode,
            to_mode: initial_mode,
            from_params: params,
            to_params: params,
            duration_s: DEFAULT_MODE_BLEND_DURATION_S,
            elapsed_s: DEFAULT_MODE_BLEND_DURATION_S,
        }
    }

    /// Starts a smooth cubic-Hermite transition to `target_mode` from the current blended state.
    pub fn start(&mut self, target_mode: CameraMode) {
        if self.to_mode == target_mode && self.is_complete() {
            return;
        }
        let current = self.sample();
        self.from_mode = self.to_mode;
        self.to_mode = target_mode;
        self.from_params = current;
        self.to_params = target_mode.camera_params();
        self.elapsed_s = 0.0;
    }

    /// Advances the transition timer by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let dur = self.duration_s.max(1e-4);
        self.elapsed_s = (self.elapsed_s + dt).min(dur);
        // Snap within float-accumulation epsilon so 30 ticks at 120 Hz hits exact 1.0.
        if self.elapsed_s + 1e-5 >= dur {
            self.elapsed_s = dur;
        }
    }

    /// Returns the raw linear progress `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn raw_alpha(&self) -> f32 {
        let dur = self.duration_s.max(1e-4);
        (self.elapsed_s / dur).clamp(0.0, 1.0)
    }

    /// Returns the cubic-Hermite smoothstep weight `3t^2 - 2t^3` in `[0.0, 1.0]`.
    #[must_use]
    pub fn hermite_alpha(&self) -> f32 {
        let t = self.raw_alpha();
        t * t * (3.0 - 2.0 * t)
    }

    /// Returns `true` when the transition has fully converged on `to_mode`.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.raw_alpha() >= 1.0
    }

    /// Evaluates the smoothly blended [`ModeCameraParams`].
    #[must_use]
    pub fn sample(&self) -> ModeCameraParams {
        self.from_params.lerp(self.to_params, self.hermite_alpha())
    }
}

/// Configuration and runtime state for aerodynamic heroic flight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeroicFlightDynamics {
    /// Gravitational acceleration in `m/s^2`.
    pub gravity_mps2: f32,
    /// Character flight mass in `kg`.
    pub mass_kg: f32,
    /// Sea-level air density in `kg/m^3`.
    pub sea_level_air_density: f32,
    /// Effective aerodynamic lifting/drag reference area in `m^2`.
    pub wing_area_m2: f32,
    /// Base lift coefficient at zero angle of attack.
    pub base_lift_coeff: f32,
    /// Lift slope per radian of angle of attack.
    pub aoa_lift_slope: f32,
    /// Quadratic aerodynamic drag coefficient.
    pub drag_coeff: f32,
    /// Base forward cruise thrust in Newtons.
    pub cruise_thrust_n: f32,
    /// Additional boost thrust in Newtons when boosting with energy available.
    pub boost_thrust_n: f32,
    /// Maximum flight stamina/energy pool.
    pub max_energy: f32,
    /// Current flight stamina/energy pool.
    pub energy: f32,
    /// Energy drained per second while boosting.
    pub boost_energy_cost_per_s: f32,
    /// Energy regenerated per second while not boosting.
    pub energy_regen_per_s: f32,
    /// Airspeed threshold (`m/s`) below which aerodynamic stall begins.
    pub stall_speed_mps: f32,
    /// Airspeed threshold (`m/s`) required to exit stall recovery.
    pub stall_recovery_speed_mps: f32,
    /// Maximum roll bank angle in radians.
    pub max_bank_angle_rad: f32,
    /// Roll bank response rate in `1/s`.
    pub bank_response_rate: f32,
    /// Coordinated yaw turn rate gain (`rad/s` per `sin(roll)`).
    pub bank_turn_gain: f32,
    /// Lower altitude bound (`m`) of the turbulent cloud layer.
    pub cloud_layer_min_y: f32,
    /// Upper altitude bound (`m`) of the turbulent cloud layer.
    pub cloud_layer_max_y: f32,
    /// Peak cloud-layer wind perturbation acceleration in `m/s^2`.
    pub cloud_wind_strength_mps2: f32,
    /// True while currently in aerodynamic stall recovery.
    pub stalling: bool,
    /// Elapsed flight time in seconds for deterministic wind oscillation.
    pub elapsed_time_s: f32,
}

impl Default for HeroicFlightDynamics {
    fn default() -> Self {
        Self {
            gravity_mps2: 9.81,
            mass_kg: 80.0,
            sea_level_air_density: 1.225,
            wing_area_m2: 2.2,
            base_lift_coeff: 0.65,
            aoa_lift_slope: 2.4,
            drag_coeff: 0.18,
            cruise_thrust_n: 1400.0,
            boost_thrust_n: 2400.0,
            max_energy: 100.0,
            energy: 100.0,
            boost_energy_cost_per_s: 28.0,
            energy_regen_per_s: 14.0,
            stall_speed_mps: 10.0,
            stall_recovery_speed_mps: 14.0,
            max_bank_angle_rad: 1.05,
            bank_response_rate: 5.0,
            bank_turn_gain: 1.6,
            cloud_layer_min_y: 80.0,
            cloud_layer_max_y: 220.0,
            cloud_wind_strength_mps2: 3.5,
            stalling: false,
            elapsed_time_s: 0.0,
        }
    }
}

/// Per-tick aerodynamic telemetry produced by [`HeroicFlightDynamics::step`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FlightTelemetry {
    /// Scalar airspeed in `m/s`.
    pub airspeed_mps: f32,
    /// Aerodynamic lift acceleration vector in `m/s^2`.
    #[serde(with = "crate::serde_vec3")]
    pub lift_accel: Vec3,
    /// Aerodynamic drag acceleration vector in `m/s^2`.
    #[serde(with = "crate::serde_vec3")]
    pub drag_accel: Vec3,
    /// Cloud-layer wind perturbation acceleration in `m/s^2`.
    #[serde(with = "crate::serde_vec3")]
    pub wind_perturbation: Vec3,
    /// Coordinated banking yaw rate applied this tick in `rad/s`.
    pub bank_yaw_rate_rad_s: f32,
    /// Remaining stamina/energy in `[0.0, max_energy]`.
    pub energy: f32,
    /// True if aerodynamic stall recovery is active.
    pub stalling: bool,
}

impl HeroicFlightDynamics {
    /// Computes deterministic cloud-layer wind perturbation at `position` and `time_s`.
    #[must_use]
    pub fn sample_cloud_wind(&self, position: Vec3, time_s: f32) -> Vec3 {
        let span = self.cloud_layer_max_y - self.cloud_layer_min_y;
        if span <= 1e-3
            || position.y <= self.cloud_layer_min_y
            || position.y >= self.cloud_layer_max_y
        {
            return Vec3::ZERO;
        }
        let u = ((position.y - self.cloud_layer_min_y) / span).clamp(0.0, 1.0);
        let envelope = (u * PI).sin();
        Vec3::new(
            (position.z * 0.03 + time_s * 0.7).sin(),
            (position.x * 0.04 + time_s * 1.1).cos() * 0.35,
            (position.y * 0.05 - time_s * 0.5).sin(),
        ) * (self.cloud_wind_strength_mps2 * envelope)
    }

    /// Advances aerodynamic flight dynamics by `dt` seconds.
    ///
    /// Modifies `position`, `velocity`, `yaw_rad`, `pitch_rad`, and `roll_rad` smoothly
    /// while preserving momentum continuity.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f32,
        throttle: f32,
        bank_input: f32,
        vertical_input: f32,
        boost_held: bool,
        position: &mut Vec3,
        velocity: &mut Vec3,
        yaw_rad: &mut f32,
        pitch_rad: &mut f32,
        roll_rad: &mut f32,
    ) -> FlightTelemetry {
        if dt <= 0.0 || !dt.is_finite() {
            return FlightTelemetry {
                airspeed_mps: velocity.length(),
                energy: self.energy,
                stalling: self.stalling,
                ..FlightTelemetry::default()
            };
        }

        self.elapsed_time_s += dt;
        let mass = self.mass_kg.max(1.0);
        let air_density =
            self.sea_level_air_density * (1.0 - (position.y.max(0.0) / 10_000.0)).clamp(0.35, 1.0);

        // 1. Roll banking and coordinated yaw turn torque.
        let target_roll = bank_input.clamp(-1.0, 1.0) * self.max_bank_angle_rad;
        let roll_blend = (self.bank_response_rate * dt).min(1.0);
        *roll_rad += (target_roll - *roll_rad) * roll_blend;

        let airspeed = velocity.length();
        let turn_authority = (airspeed / self.stall_speed_mps.max(1.0)).clamp(0.25, 1.5);
        let bank_yaw_rate_rad_s = self.bank_turn_gain * roll_rad.sin() * turn_authority;
        *yaw_rad += bank_yaw_rate_rad_s * dt;

        // 2. Stall state machine and automatic nose-down recovery.
        if airspeed < self.stall_speed_mps {
            self.stalling = true;
        } else if airspeed >= self.stall_recovery_speed_mps {
            self.stalling = false;
        }

        if self.stalling {
            let recovery_pitch = -0.35_f32;
            *pitch_rad += (recovery_pitch - *pitch_rad) * (2.5 * dt).min(1.0);
        }

        // 3. Orientation basis from yaw, pitch (positive = nose up), roll.
        let orient = camera_orientation(*yaw_rad, *pitch_rad, *roll_rad);
        let forward = orient * Vec3::Z;
        let up = orient * Vec3::Y;

        // 4. Thrust & boost with stamina/energy cost.
        let boost_active = boost_held && self.energy > 0.0;
        if boost_active {
            self.energy = (self.energy - self.boost_energy_cost_per_s * dt).max(0.0);
        } else {
            self.energy = (self.energy + self.energy_regen_per_s * dt).min(self.max_energy);
        }

        let thrust_n = throttle.clamp(-0.35, 1.0) * self.cruise_thrust_n
            + if boost_active {
                self.boost_thrust_n
            } else {
                0.0
            };
        let thrust_accel =
            forward * (thrust_n / mass) + Vec3::Y * (vertical_input.clamp(-1.0, 1.0) * 6.0);

        // 5. Aerodynamic lift and quadratic drag.
        let dynamic_pressure = 0.5 * air_density * airspeed * airspeed;
        let aoa_rad = if airspeed > 0.5 {
            let vel_dir = *velocity / airspeed;
            (-vel_dir.dot(up)).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let stall_lift_scale = if self.stalling { 0.25 } else { 1.0 };
        let cl =
            ((self.base_lift_coeff + self.aoa_lift_slope * aoa_rad).max(0.1)) * stall_lift_scale;
        let lift_mag = (dynamic_pressure * self.wing_area_m2 * cl) / mass;
        let lift_accel = up * lift_mag;

        let drag_mag = (dynamic_pressure * self.wing_area_m2 * self.drag_coeff) / mass;
        let drag_accel = if airspeed > 1e-4 {
            -(*velocity / airspeed) * drag_mag
        } else {
            Vec3::ZERO
        };

        // 6. Cloud-layer wind perturbation and gravity.
        let wind_perturbation = self.sample_cloud_wind(*position, self.elapsed_time_s);
        let gravity_accel = Vec3::new(0.0, -self.gravity_mps2, 0.0);

        let total_accel =
            thrust_accel + lift_accel + drag_accel + wind_perturbation + gravity_accel;
        *velocity += total_accel * dt;
        *position += *velocity * dt;

        FlightTelemetry {
            airspeed_mps: velocity.length(),
            lift_accel,
            drag_accel,
            wind_perturbation,
            bank_yaw_rate_rad_s,
            energy: self.energy,
            stalling: self.stalling,
        }
    }
}

/// Mode-agnostic action queue dispatching [`GameplayAction`] identically across all camera modes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionQueue {
    pending: Vec<GameplayAction>,
}

impl ActionQueue {
    /// Enqueues a [`GameplayAction`] for deterministic processing.
    pub fn push(&mut self, action: GameplayAction) {
        self.pending.push(action);
    }

    /// Returns the currently queued actions without draining them.
    #[must_use]
    pub fn as_slice(&self) -> &[GameplayAction] {
        &self.pending
    }

    /// Drains all queued actions in FIFO order.
    pub fn drain_all(&mut self) -> Vec<GameplayAction> {
        std::mem::take(&mut self.pending)
    }

    /// Returns `true` when no actions are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Per-tick input packet consumed by [`UnifiedPlayerController::step_120hz`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedInput {
    /// Local planar movement input `(strafe_x, forward_z)` in `[-1.0, 1.0]`.
    #[serde(with = "crate::serde_vec2")]
    pub move_axis: Vec2,
    /// Vertical flight assist axis in `[-1.0, 1.0]` (used in `HeroicFlight`).
    pub vertical_axis: f32,
    /// Per-tick look delta `(yaw_delta_rad, pitch_delta_rad)`.
    #[serde(with = "crate::serde_vec2")]
    pub look_delta: Vec2,
    /// Held aim-down-sights state.
    pub aiming: bool,
    /// Held sprint / flight-boost state.
    pub sprinting_or_boosting: bool,
    /// Held crouch state.
    pub crouching: bool,
    /// Lateral lean in `[-1.0, 1.0]`.
    pub lean: f32,
    /// Whether the third-person camera boom has obstruction clearance.
    pub tpp_clearance_ok: bool,
    /// Edge-triggered gameplay actions pressed on this tick.
    pub actions: Vec<GameplayAction>,
}

impl Default for UnifiedInput {
    fn default() -> Self {
        Self {
            move_axis: Vec2::ZERO,
            vertical_axis: 0.0,
            look_delta: Vec2::ZERO,
            aiming: false,
            sprinting_or_boosting: false,
            crouching: false,
            lean: 0.0,
            tpp_clearance_ok: true,
            actions: Vec::new(),
        }
    }
}

/// World-space camera transform emitted each tick.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraTransform {
    /// World-space camera position in meters.
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    /// World-space camera orientation quaternion.
    #[serde(with = "serde_quat")]
    pub rotation: Quat,
    /// Unit forward direction vector.
    #[serde(with = "crate::serde_vec3")]
    pub forward: Vec3,
    /// Unit right direction vector.
    #[serde(with = "crate::serde_vec3")]
    pub right: Vec3,
    /// Unit up direction vector.
    #[serde(with = "crate::serde_vec3")]
    pub up: Vec3,
}

/// Character mesh and shadow visibility flags for true-body-awareness rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BodyVisibilityFlags {
    /// True when the local player's head mesh is hidden from the camera (FPS view).
    pub hide_head_mesh: bool,
    /// True when the full character body (torso/legs/arms) is rendered.
    pub render_full_body: bool,
    /// True when the character head still casts shadows even if hidden from camera.
    pub cast_head_shadow: bool,
    /// True when the full character body casts shadows.
    pub cast_full_body_shadow: bool,
    /// True when [`HyperFpsArmSolver`] true-body-awareness arm IK is active (`fps_ik_weight > 0`).
    pub render_fps_arm_ik: bool,
}

/// Complete deterministic output of a single 120 Hz [`UnifiedPlayerController`] tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedFrameOutput {
    /// Monotonic 120 Hz tick index.
    pub tick: u64,
    /// Active target camera mode.
    pub mode: CameraMode,
    /// Blended world-space camera transform.
    pub camera: CameraTransform,
    /// Blended vertical FOV in degrees.
    pub fov_deg: f32,
    /// Blended camera boom length in meters.
    pub arm_length_m: f32,
    /// Blended signed lateral shoulder offset in meters.
    pub shoulder_offset_m: f32,
    /// Blended first-person arm IK weight in `[0.0, 1.0]`.
    pub fps_ik_weight: f32,
    /// Weighted [`HyperFpsArmSolver`] pose output.
    pub arm_pose: HyperFpsPoseOutput,
    /// True-body-awareness mesh and shadow visibility flags.
    pub body_visibility: BodyVisibilityFlags,
    /// Mode-agnostic gameplay actions emitted on this tick.
    pub emitted_actions: Vec<GameplayAction>,
    /// Flight telemetry (active in `HeroicFlight`; zeroed aerodynamic forces otherwise).
    pub flight_telemetry: FlightTelemetry,
}

/// Unified player controller seamlessly hot-swapping between
/// `Hyper3P`, `VoyagerFPS`, and `HeroicFlight` at a deterministic 120 Hz.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedPlayerController {
    /// Active camera/locomotion mode.
    pub mode: CameraMode,
    /// Last non-flight mode (`Hyper3P` or `VoyagerFPS`) restored when exiting `HeroicFlight`.
    pub previous_ground_mode: CameraMode,
    /// Smooth cubic-Hermite mode transition interpolator.
    pub transition: ModeTransitionBlend,
    /// Perspective rig enforcing FPP/TPP lock policy and eye height.
    pub perspective_rig: PerspectiveRig,
    /// Procedural first-person arm IK and weapon motion solver.
    pub arm_solver: HyperFpsArmSolver,
    /// Aerodynamic flight dynamics state.
    pub flight: HeroicFlightDynamics,
    /// Mode-agnostic gameplay action queue.
    pub action_queue: ActionQueue,
    /// Character world-space position in meters.
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    /// Character world-space linear velocity in `m/s` (continuous across all mode swaps).
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    /// Camera/character yaw angle in radians.
    pub yaw_rad: f32,
    /// Camera/character pitch angle in radians (positive = nose/look up).
    pub pitch_rad: f32,
    /// Camera/character roll angle in radians (banking in flight, settles to 0 on ground).
    pub roll_rad: f32,
    /// Whether the character is currently grounded.
    pub grounded: bool,
    /// Active shoulder side for over-the-shoulder and FPS symmetry.
    pub shoulder_side: ShoulderSide,
    /// Ground walk speed in `m/s`.
    pub walk_speed_mps: f32,
    /// Ground sprint speed in `m/s`.
    pub sprint_speed_mps: f32,
    /// Ground acceleration in `m/s^2`.
    pub ground_accel_mps2: f32,
    /// Ground deceleration/friction in `m/s^2` when no movement input is pressed.
    pub ground_friction_mps2: f32,
    /// Jump impulse speed in `m/s`.
    pub jump_speed_mps: f32,
    /// Monotonic count of fixed 120 Hz ticks stepped.
    pub tick_count: u64,
}

impl Default for UnifiedPlayerController {
    fn default() -> Self {
        Self::new(CameraMode::Hyper3P, PerspectiveMode::TppToFppSwitch)
    }
}

impl UnifiedPlayerController {
    /// Creates a new unified controller initialized to `initial_mode` and `perspective_mode`.
    #[must_use]
    pub fn new(initial_mode: CameraMode, perspective_mode: PerspectiveMode) -> Self {
        let ground_mode = match initial_mode {
            CameraMode::VoyagerFPS => CameraMode::VoyagerFPS,
            CameraMode::Hyper3P | CameraMode::HeroicFlight => CameraMode::Hyper3P,
        };
        let mut perspective_rig = PerspectiveRig::new(perspective_mode);
        let _ = perspective_rig.request_switch(initial_mode.active_perspective(), true);

        Self {
            mode: initial_mode,
            previous_ground_mode: ground_mode,
            transition: ModeTransitionBlend::settled(initial_mode),
            perspective_rig,
            arm_solver: HyperFpsArmSolver::default(),
            flight: HeroicFlightDynamics::default(),
            action_queue: ActionQueue::default(),
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            grounded: initial_mode != CameraMode::HeroicFlight,
            shoulder_side: ShoulderSide::Right,
            walk_speed_mps: 5.5,
            sprint_speed_mps: 8.5,
            ground_accel_mps2: 28.0,
            ground_friction_mps2: 12.0,
            jump_speed_mps: 6.2,
            tick_count: 0,
        }
    }

    /// Requests a smooth mode transition to `target_mode` without disturbing linear velocity.
    ///
    /// Respects [`PerspectiveRig`] lock policy and `tpp_clearance_ok` when switching
    /// between `Hyper3P` and `VoyagerFPS`. Returns `true` if the mode changed.
    pub fn set_mode(&mut self, target_mode: CameraMode, tpp_clearance_ok: bool) -> bool {
        if self.mode == target_mode {
            return false;
        }
        if self
            .perspective_rig
            .request_switch(target_mode.active_perspective(), tpp_clearance_ok)
            .is_err()
        {
            return false;
        }

        if target_mode == CameraMode::HeroicFlight {
            if self.mode != CameraMode::HeroicFlight {
                self.previous_ground_mode = self.mode;
            }
            self.grounded = false;
        } else {
            self.previous_ground_mode = target_mode;
        }

        self.mode = target_mode;
        self.transition.start(target_mode);
        true
    }

    /// Advances the unified controller by one deterministic 120 Hz fixed tick.
    pub fn step_120hz(&mut self, input: UnifiedInput) -> UnifiedFrameOutput {
        self.tick_count = self.tick_count.saturating_add(1);

        // 1. Enqueue all mode-agnostic gameplay actions identically across all 3 modes.
        for action in input.actions {
            self.action_queue.push(action);
        }
        let emitted_actions = self.action_queue.drain_all();

        // 2. Dispatch controller-owned actions while keeping emitted_actions intact.
        for &action in &emitted_actions {
            match action {
                GameplayAction::PrimaryFire => {
                    self.arm_solver.notify_shot(1.0);
                }
                GameplayAction::SwapShoulder => {
                    self.shoulder_side = self.arm_solver.toggle_shoulder();
                }
                GameplayAction::TogglePerspective => {
                    let target = match self.mode {
                        CameraMode::Hyper3P => CameraMode::VoyagerFPS,
                        CameraMode::VoyagerFPS => CameraMode::Hyper3P,
                        CameraMode::HeroicFlight => match self.previous_ground_mode {
                            CameraMode::Hyper3P => CameraMode::VoyagerFPS,
                            CameraMode::VoyagerFPS | CameraMode::HeroicFlight => {
                                CameraMode::Hyper3P
                            }
                        },
                    };
                    self.set_mode(target, input.tpp_clearance_ok);
                }
                GameplayAction::ToggleFlight => {
                    let target = if self.mode == CameraMode::HeroicFlight {
                        self.previous_ground_mode
                    } else {
                        CameraMode::HeroicFlight
                    };
                    self.set_mode(target, input.tpp_clearance_ok);
                }
                GameplayAction::Jump => {
                    if self.mode != CameraMode::HeroicFlight && self.grounded {
                        self.velocity.y = self.jump_speed_mps;
                        self.grounded = false;
                    }
                }
                GameplayAction::SecondaryFire
                | GameplayAction::Interact
                | GameplayAction::Dash
                | GameplayAction::Crouch
                | GameplayAction::Reload => {}
            }
        }

        // 3. Advance mode transition blend and perspective rig.
        self.transition.step(UNIFIED_DT);
        let blended = self.transition.sample();
        self.perspective_rig.tick(UNIFIED_DT, input.crouching);

        // 4. Update look orientation using smoothly blended pitch clamp.
        let look_yaw = if input.look_delta.x.is_finite() {
            input.look_delta.x
        } else {
            0.0
        };
        let look_pitch = if input.look_delta.y.is_finite() {
            input.look_delta.y
        } else {
            0.0
        };
        self.yaw_rad += look_yaw;
        let min_pitch = blended.pitch_min_deg.to_radians();
        let max_pitch = blended.pitch_max_deg.to_radians();
        self.pitch_rad = (self.pitch_rad + look_pitch).clamp(min_pitch, max_pitch);

        // 5. Step locomotion or aerodynamic flight without momentum discontinuity.
        let flight_telemetry = if self.mode == CameraMode::HeroicFlight {
            let mut yaw = self.yaw_rad;
            let mut pitch = self.pitch_rad;
            let mut roll = self.roll_rad;
            let mut pos = self.position;
            let mut vel = self.velocity;
            let telemetry = self.flight.step(
                UNIFIED_DT,
                input.move_axis.y,
                input.move_axis.x,
                input.vertical_axis,
                input.sprinting_or_boosting,
                &mut pos,
                &mut vel,
                &mut yaw,
                &mut pitch,
                &mut roll,
            );
            self.position = pos;
            self.velocity = vel;
            self.yaw_rad = yaw;
            self.pitch_rad = pitch.clamp(min_pitch, max_pitch);
            self.roll_rad = roll;
            self.grounded = false;
            telemetry
        } else {
            // Smoothly relax flight roll back to level when on foot.
            self.roll_rad += (0.0 - self.roll_rad) * (10.0 * UNIFIED_DT).min(1.0);
            if self.roll_rad.abs() < 1e-4 {
                self.roll_rad = 0.0;
            }
            self.step_ground_locomotion(
                input.move_axis,
                input.sprinting_or_boosting,
                input.crouching,
            );
            FlightTelemetry {
                airspeed_mps: self.velocity.length(),
                energy: self.flight.energy,
                stalling: false,
                ..FlightTelemetry::default()
            }
        };

        // 6. Step HyperFpsArmSolver weighted by smoothly blended fps_ik_weight.
        let fps_weight = blended.fps_ik_weight;
        let fps_input = HyperFpsInputState {
            velocity: self.velocity,
            look_delta: input.look_delta,
            grounded: self.grounded,
            aiming: input.aiming,
            sprinting: input.sprinting_or_boosting && self.mode != CameraMode::HeroicFlight,
            crouching: input.crouching,
            lean: input.lean,
            presentation_weight: fps_weight,
            external_pose_weight: 0.0,
            primary_hand_weight: fps_weight,
            support_hand_weight: fps_weight,
        };
        let arm_pose = self.arm_solver.step_fixed_120hz(&fps_input);

        // 7. Assemble world-space camera transform from blended boom & shoulder offset.
        let rotation = camera_orientation(self.yaw_rad, self.pitch_rad, self.roll_rad);
        let forward = rotation * Vec3::Z;
        let right = rotation * Vec3::X;
        let up = rotation * Vec3::Y;

        let signed_shoulder_offset = blended.shoulder_offset_m * self.arm_solver.shoulder_alpha;
        let eye_pivot = self.position + Vec3::new(0.0, self.perspective_rig.eye_height_z, 0.0);
        let fps_cam_local = arm_pose.camera_offset * fps_weight;
        let fps_cam_world =
            right * fps_cam_local.x + up * fps_cam_local.y + forward * fps_cam_local.z;
        let camera_position = eye_pivot - forward * blended.arm_length_m
            + right * signed_shoulder_offset
            + fps_cam_world;

        let camera = CameraTransform {
            position: camera_position,
            rotation,
            forward,
            right,
            up,
        };

        // 8. Body visibility flags: head hidden in FPS (shadow preserved), full body + shadow in 3P/Flight.
        let hide_head = self.mode == CameraMode::VoyagerFPS && fps_weight >= 0.5;
        let body_visibility = BodyVisibilityFlags {
            hide_head_mesh: hide_head,
            render_full_body: true,
            cast_head_shadow: true,
            cast_full_body_shadow: true,
            render_fps_arm_ik: fps_weight > 1e-4,
        };

        UnifiedFrameOutput {
            tick: self.tick_count,
            mode: self.mode,
            camera,
            fov_deg: blended.fov_deg,
            arm_length_m: blended.arm_length_m,
            shoulder_offset_m: signed_shoulder_offset,
            fps_ik_weight: fps_weight,
            arm_pose,
            body_visibility,
            emitted_actions,
            flight_telemetry,
        }
    }

    fn step_ground_locomotion(&mut self, move_axis: Vec2, sprinting: bool, crouching: bool) {
        let yaw_rot = Quat::from_rotation_y(self.yaw_rad);
        let flat_forward = yaw_rot * Vec3::Z;
        let flat_right = yaw_rot * Vec3::X;

        let wish_raw = flat_right * move_axis.x + flat_forward * move_axis.y;
        let wish_len = wish_raw.length();
        let wish_dir = if wish_len > 1e-4 {
            wish_raw / wish_len.max(1.0)
        } else {
            Vec3::ZERO
        };

        let target_speed = if crouching {
            self.walk_speed_mps * 0.55
        } else if sprinting {
            self.sprint_speed_mps
        } else {
            self.walk_speed_mps
        };

        let mut planar = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        if wish_dir.length_squared() > 1e-6 {
            let desired = wish_dir * target_speed;
            let delta = desired - planar;
            let accel = if self.grounded {
                self.ground_accel_mps2
            } else {
                self.ground_accel_mps2 * 0.35
            };
            let max_step = accel * UNIFIED_DT;
            let delta_len = delta.length();
            if delta_len <= max_step {
                planar = desired;
            } else {
                planar += (delta / delta_len) * max_step;
            }
        } else if self.grounded {
            // Smooth friction deceleration (never snaps velocity on mode swap).
            let speed = planar.length();
            let drop = self.ground_friction_mps2 * UNIFIED_DT;
            if speed <= drop {
                planar = Vec3::ZERO;
            } else {
                planar *= (speed - drop) / speed;
            }
        }

        self.velocity.x = planar.x;
        self.velocity.z = planar.z;

        if !self.grounded {
            self.velocity.y -= self.flight.gravity_mps2 * UNIFIED_DT;
        }

        self.position += self.velocity * UNIFIED_DT;

        // Simple ground plane at y = 0.0 for headless locomotion stability.
        if self.position.y <= 0.0 {
            if !self.grounded && self.velocity.y < -2.0 {
                self.arm_solver.notify_landing(-self.velocity.y);
            }
            self.position.y = 0.0;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
            self.grounded = true;
        }
    }
}

#[inline]
fn camera_orientation(yaw_rad: f32, pitch_rad: f32, roll_rad: f32) -> Quat {
    Quat::from_euler(EulerRot::YXZ, yaw_rad, -pitch_rad, roll_rad)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_agnostic_actions_emit_identically_across_all_three_modes() {
        let actions = vec![
            GameplayAction::PrimaryFire,
            GameplayAction::Interact,
            GameplayAction::Dash,
        ];

        for mode in [
            CameraMode::Hyper3P,
            CameraMode::VoyagerFPS,
            CameraMode::HeroicFlight,
        ] {
            let mut ctrl = UnifiedPlayerController::new(mode, PerspectiveMode::TppToFppSwitch);
            let out = ctrl.step_120hz(UnifiedInput {
                actions: actions.clone(),
                ..UnifiedInput::default()
            });
            assert_eq!(
                out.emitted_actions, actions,
                "actions must emit identically in {mode:?}"
            );
            assert!(
                ctrl.action_queue.is_empty(),
                "action queue should be drained after dispatch"
            );
        }
    }

    #[test]
    fn hot_swapping_all_modes_preserves_linear_momentum_without_nan_or_snap() {
        let mut ctrl =
            UnifiedPlayerController::new(CameraMode::Hyper3P, PerspectiveMode::TppToFppSwitch);
        // Start elevated with forward momentum so ground plane doesn't clamp Y during the swap chain.
        ctrl.position = Vec3::new(0.0, 40.0, 0.0);
        ctrl.velocity = Vec3::new(3.0, 1.5, 18.0);
        ctrl.grounded = false;

        let mut prev_vel = ctrl.velocity;
        let swap_ticks = [
            (
                5_u32,
                GameplayAction::TogglePerspective,
                CameraMode::VoyagerFPS,
            ),
            (
                15_u32,
                GameplayAction::ToggleFlight,
                CameraMode::HeroicFlight,
            ),
            (30_u32, GameplayAction::ToggleFlight, CameraMode::VoyagerFPS),
            (
                40_u32,
                GameplayAction::TogglePerspective,
                CameraMode::Hyper3P,
            ),
        ];

        for tick in 0..50_u32 {
            let mut input = UnifiedInput {
                move_axis: Vec2::new(0.0, 0.5),
                ..UnifiedInput::default()
            };
            let mut expected_mode = None;
            for &(swap_tick, action, target_mode) in &swap_ticks {
                if tick == swap_tick {
                    input.actions.push(action);
                    expected_mode = Some(target_mode);
                }
            }

            let out = ctrl.step_120hz(input);
            if let Some(target) = expected_mode {
                assert_eq!(out.mode, target, "expected mode {target:?} at tick {tick}");
            }

            assert!(ctrl.velocity.is_finite(), "velocity NaN/Inf at tick {tick}");
            assert!(ctrl.position.is_finite(), "position NaN/Inf at tick {tick}");
            assert!(
                out.camera.position.is_finite() && out.camera.rotation.is_finite(),
                "camera NaN/Inf at tick {tick}"
            );

            // Per-tick velocity delta at 120 Hz must remain physically continuous (no snap/reset).
            let dv = (ctrl.velocity - prev_vel).length();
            assert!(
                dv < 1.0,
                "momentum discontinuity at tick {tick} (mode={:?}): dv={dv}, prev={prev_vel:?}, cur={:?}",
                out.mode,
                ctrl.velocity
            );
            prev_vel = ctrl.velocity;
        }
    }

    #[test]
    fn mode_transition_blend_converges_smoothly_within_30_ticks_at_120hz() {
        let mut blend = ModeTransitionBlend::settled(CameraMode::Hyper3P);
        assert!(blend.is_complete());

        blend.start(CameraMode::HeroicFlight);
        assert!(!blend.is_complete());

        let mut prev_fov = blend.sample().fov_deg;
        let mut prev_arm = blend.sample().arm_length_m;
        for tick in 1..=30 {
            blend.step(UNIFIED_DT);
            let sample = blend.sample();
            assert!(
                sample.fov_deg >= prev_fov - 1e-5,
                "FOV must transition monotonically at tick {tick}"
            );
            assert!(
                sample.arm_length_m >= prev_arm - 1e-5,
                "boom arm length must transition monotonically at tick {tick}"
            );
            prev_fov = sample.fov_deg;
            prev_arm = sample.arm_length_m;
        }

        assert!(
            blend.is_complete(),
            "blend must converge in <= 0.25 s (30 ticks at 120 Hz)"
        );
        assert_eq!(blend.sample(), CameraMode::HeroicFlight.camera_params());
    }

    #[test]
    fn heroic_flight_produces_positive_lift_banking_turn_torque_and_terminal_speed() {
        let mut flight = HeroicFlightDynamics::default();
        let mut pos = Vec3::new(0.0, 140.0, 0.0); // Inside cloud layer [80, 220].
        let mut vel = Vec3::new(0.0, 0.0, 32.0);
        let mut yaw = 0.0_f32;
        let mut pitch = 0.0_f32;
        let mut roll = 0.0_f32;

        // 1. Positive aerodynamic lift & cloud-layer wind perturbation at airspeed.
        let t0 = flight.step(
            UNIFIED_DT, 1.0, 1.0, // Right bank
            0.0, true, // Boost
            &mut pos, &mut vel, &mut yaw, &mut pitch, &mut roll,
        );
        assert!(
            t0.lift_accel.y > 5.0,
            "expected positive lift, got {:?}",
            t0.lift_accel
        );
        assert!(
            t0.wind_perturbation.length() > 0.0,
            "expected cloud-layer wind perturbation"
        );
        assert!(t0.energy < flight.max_energy, "boost must consume energy");

        // 2. Sustained banking produces positive coordinated yaw turn torque.
        for _ in 0..60 {
            flight.step(
                UNIFIED_DT, 1.0, 1.0, 0.0, false, &mut pos, &mut vel, &mut yaw, &mut pitch,
                &mut roll,
            );
        }
        assert!(roll > 0.5, "expected sustained bank roll, got {roll}");
        assert!(
            yaw > 0.2,
            "expected banking turn torque to rotate yaw, got {yaw}"
        );

        // 3. Long cruise run converges to a finite drag-limited terminal speed.
        let mut level_flight = HeroicFlightDynamics::default();
        let mut lpos = Vec3::new(0.0, 300.0, 0.0);
        let mut lvel = Vec3::new(0.0, 0.0, 20.0);
        let mut lyaw = 0.0_f32;
        let mut lpitch = 0.0_f32;
        let mut lroll = 0.0_f32;

        for _ in 0..2400 {
            level_flight.step(
                UNIFIED_DT,
                1.0,
                0.0,
                0.0,
                false,
                &mut lpos,
                &mut lvel,
                &mut lyaw,
                &mut lpitch,
                &mut lroll,
            );
        }
        let speed_a = lvel.length();
        for _ in 0..600 {
            level_flight.step(
                UNIFIED_DT,
                1.0,
                0.0,
                0.0,
                false,
                &mut lpos,
                &mut lvel,
                &mut lyaw,
                &mut lpitch,
                &mut lroll,
            );
        }
        let speed_b = lvel.length();
        assert!(
            speed_a > 40.0 && speed_a < 120.0,
            "unexpected terminal speed {speed_a}"
        );
        assert!(
            (speed_b - speed_a).abs() < 2.0,
            "drag must bound terminal speed (a={speed_a}, b={speed_b})"
        );
    }

    #[test]
    fn bit_exact_determinism_across_600_tick_multi_mode_sequence() {
        let mut a = UnifiedPlayerController::default();
        let mut b = UnifiedPlayerController::default();

        for tick in 0..600_u32 {
            let mut actions = Vec::new();
            match tick {
                60 => actions.push(GameplayAction::TogglePerspective), // Hyper3P -> VoyagerFPS
                120 => actions.push(GameplayAction::PrimaryFire),
                180 => actions.push(GameplayAction::SwapShoulder),
                210 => actions.push(GameplayAction::ToggleFlight), // VoyagerFPS -> HeroicFlight
                390 => actions.push(GameplayAction::ToggleFlight), // HeroicFlight -> VoyagerFPS
                480 => actions.push(GameplayAction::TogglePerspective), // VoyagerFPS -> Hyper3P
                520 => {
                    actions.push(GameplayAction::Interact);
                    actions.push(GameplayAction::Dash);
                }
                _ => {}
            }

            let input = UnifiedInput {
                move_axis: Vec2::new(
                    if (240..330).contains(&tick) {
                        0.7
                    } else {
                        -0.2
                    },
                    1.0,
                ),
                vertical_axis: if (210..270).contains(&tick) { 0.6 } else { 0.0 },
                look_delta: Vec2::new(0.008, if tick % 120 < 60 { 0.004 } else { -0.003 }),
                aiming: (90..170).contains(&tick),
                sprinting_or_boosting: (220..300).contains(&tick) || (500..560).contains(&tick),
                crouching: (490..510).contains(&tick),
                lean: if (100..150).contains(&tick) { 0.6 } else { 0.0 },
                tpp_clearance_ok: true,
                actions,
            };

            let out_a = a.step_120hz(input.clone());
            let out_b = b.step_120hz(input);
            assert_eq!(out_a, out_b, "frame output diverged at tick {tick}");
        }

        assert_eq!(a, b, "controller state diverged after 600 ticks");
        assert_eq!(a.tick_count, 600);
    }

    #[test]
    fn hyper_fps_arm_solver_active_in_voyager_fps_and_blends_out_in_3p_and_flight() {
        let mut ctrl =
            UnifiedPlayerController::new(CameraMode::VoyagerFPS, PerspectiveMode::FppToTpp);

        // Active in VoyagerFPS: full IK weight, head hidden, shadow preserved.
        let fps_out = ctrl.step_120hz(UnifiedInput {
            move_axis: Vec2::new(0.2, 1.0),
            look_delta: Vec2::new(0.1, -0.05),
            actions: vec![GameplayAction::PrimaryFire],
            ..UnifiedInput::default()
        });
        assert!((fps_out.fps_ik_weight - 1.0).abs() < 1e-5);
        assert!(fps_out.body_visibility.hide_head_mesh);
        assert!(fps_out.body_visibility.cast_head_shadow);
        assert!(fps_out.body_visibility.render_full_body);
        assert!(fps_out.body_visibility.render_fps_arm_ik);
        assert!(fps_out.arm_pose.camera_offset.length() > 0.0);

        // Switch to Hyper3P and step 30 ticks: IK weight blends smoothly to 0, head visible.
        let mut last_3p = fps_out;
        for tick in 0..30 {
            let mut input = UnifiedInput::default();
            if tick == 0 {
                input.actions.push(GameplayAction::TogglePerspective);
            }
            last_3p = ctrl.step_120hz(input);
        }
        assert_eq!(last_3p.mode, CameraMode::Hyper3P);
        assert!(last_3p.fps_ik_weight.abs() < 1e-5);
        assert!(!last_3p.body_visibility.hide_head_mesh);
        assert!(last_3p.body_visibility.render_full_body);
        assert!(last_3p.body_visibility.cast_full_body_shadow);
        assert!(!last_3p.body_visibility.render_fps_arm_ik);
        assert!(last_3p.arm_pose.camera_offset.length() < 1e-5);

        // Switch to HeroicFlight and step 30 ticks: IK stays at 0, full body + shadow visible.
        let mut last_flight = last_3p;
        for tick in 0..30 {
            let mut input = UnifiedInput::default();
            if tick == 0 {
                input.actions.push(GameplayAction::ToggleFlight);
            }
            last_flight = ctrl.step_120hz(input);
        }
        assert_eq!(last_flight.mode, CameraMode::HeroicFlight);
        assert!(last_flight.fps_ik_weight.abs() < 1e-5);
        assert!(!last_flight.body_visibility.hide_head_mesh);
        assert!(last_flight.body_visibility.render_full_body);
        assert!(last_flight.body_visibility.cast_full_body_shadow);
        assert!(!last_flight.body_visibility.render_fps_arm_ik);
    }
}
