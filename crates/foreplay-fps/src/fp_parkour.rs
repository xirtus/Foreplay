//! Mirror's Edge-style (`faith-runner`) First-Person Parkour & Full-Body Momentum controller.
//!
//! Clean-room, zero-`unsafe`, rollback-deterministic 1P parkour simulation implementing:
//! - **Flow Momentum Curve**: Smooth sprint speed buildup (`6.0 -> 9.8 m/s`) that is preserved
//!   across chained speed vaults, wallruns, wallkicks, and timed roll-landings instead of
//!   resetting velocity.
//! - **Wallrun & Wallkick**: Lateral wall detection via [`ParkourSurfaceProbe`], `±14°` camera
//!   bank roll, reduced wall-arc gravity, and directional wall-kick chaining across alleys.
//! - **Ledge Vault, Coil-Jump & Roll-Landing**: Zero-flow-loss speed vault, airborne leg-tuck
//!   coil jump (`+0.35 m` foot clearance), low-clearance slide-under with friction decay, and
//!   timed crouch-on-impact roll landing (absorbs high fall impact without damage, preserves
//!   forward momentum, and drives a full `360°` camera pitch roll curve).
//! - **Full-Body 1P Camera & Audio Cues**: Emits [`ParkourCameraCue`] (dynamic FOV speed kick,
//!   camera roll/bank, 360° roll pitch, landing/stride bob, hand-plant cues) and
//!   [`ParkourAudioCue`] (footstep cadence, wind-rush gain, slide scrape, and one-shot foley).
//! - **Canonical FNV-1a `state_digest()`**: Bit-exact determinism verification for 120 Hz
//!   simulation and rollback.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Discrete 1P parkour locomotion state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParkourState {
    /// Standing, walking, or decelerating on solid ground.
    Grounded,
    /// Sprinting forward and building along the flow momentum curve (`6.0 -> 9.8 m/s`).
    SprintBuild,
    /// Running along a vertical wall on the runner's left side.
    WallRunLeft,
    /// Running along a vertical wall on the runner's right side.
    WallRunRight,
    /// Running vertically up a front-facing wall.
    WallClimb,
    /// Speed-vaulting over a mid-height obstacle with zero flow loss.
    LedgeVault,
    /// Low-profile crouch slide beneath overhead clearance obstacles.
    SlideUnder,
    /// Airborne leg-tuck coil jump granting `+0.35 m` bottom foot clearance.
    CoilJump,
    /// Timed crouch-on-impact forward shoulder roll absorbing high fall impact.
    RollLanding,
    /// Unconstrained ballistic flight.
    Airborne,
}

impl ParkourState {
    /// Stable numeric discriminant for canonical hashing.
    const fn discriminant(self) -> u8 {
        match self {
            Self::Grounded => 0,
            Self::SprintBuild => 1,
            Self::WallRunLeft => 2,
            Self::WallRunRight => 3,
            Self::WallClimb => 4,
            Self::LedgeVault => 5,
            Self::SlideUnder => 6,
            Self::CoilJump => 7,
            Self::RollLanding => 8,
            Self::Airborne => 9,
        }
    }
}

/// Which limb/side is involved in a wallrun, footstep, or hand-plant cue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParkourSide {
    Left,
    Right,
    Both,
}

impl ParkourSide {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Left => 0,
            Self::Right => 1,
            Self::Both => 2,
        }
    }
}

/// Lateral or frontal wall contact sampled by the host physics/world query.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallSurface {
    /// Stable wall identifier so a runner does not immediately re-attach to the same wall face
    /// on the frame of a wall-kick.
    pub surface_id: u64,
    /// Outward unit normal pointing away from the wall into playable space.
    #[serde(with = "crate::serde_vec3")]
    pub normal: Vec3,
    /// Perpendicular distance from the runner's capsule center to the wall plane (meters).
    pub distance_m: f32,
    /// World-space contact point on the wall surface (for hand-plant and audio placement).
    #[serde(with = "crate::serde_vec3")]
    pub contact_point: Vec3,
}

/// Mid-height ledge / railing obstacle detected ahead of the runner.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LedgeSurface {
    /// Height of the obstacle top above the runner's current feet (meters).
    pub height_m: f32,
    /// Horizontal depth of the obstacle to clear during the speed vault (meters).
    pub depth_m: f32,
    /// World-space point on the top lip of the obstacle (hand-plant anchor).
    #[serde(with = "crate::serde_vec3")]
    pub lip_point: Vec3,
    /// Whether there is unobstructed space on top/beyond the obstacle to complete the vault.
    pub has_top_clearance: bool,
}

/// Environmental geometry probe fed into [`FpParkourController::tick`] each step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParkourSurfaceProbe {
    /// True when the runner's feet are supported by walkable ground.
    pub grounded: bool,
    /// Ground elevation beneath the runner (meters).
    pub ground_y: f32,
    /// Unit surface normal of the ground beneath the runner.
    #[serde(with = "crate::serde_vec3")]
    pub ground_normal: Vec3,
    /// Optional vertical wall detected on the runner's left side.
    pub left_wall: Option<WallSurface>,
    /// Optional vertical wall detected on the runner's right side.
    pub right_wall: Option<WallSurface>,
    /// Optional vertical wall directly ahead of the runner (for [`ParkourState::WallClimb`]).
    pub front_wall: Option<WallSurface>,
    /// Optional vaultable mid-height obstacle ahead of the runner.
    pub ledge: Option<LedgeSurface>,
    /// Optional overhead ceiling/beam height above the ground (meters). When `< standing_height`,
    /// forces the runner to stay in [`ParkourState::SlideUnder`] until clear.
    pub low_clearance_height_m: Option<f32>,
}

impl ParkourSurfaceProbe {
    /// Flat unobstructed ground at `y = 0.0`.
    pub fn flat_ground() -> Self {
        Self {
            grounded: true,
            ground_y: 0.0,
            ground_normal: Vec3::Y,
            left_wall: None,
            right_wall: None,
            front_wall: None,
            ledge: None,
            low_clearance_height_m: None,
        }
    }

    /// Open air with no nearby walls or ground.
    pub fn open_air() -> Self {
        Self {
            grounded: false,
            ground_y: -1000.0,
            ground_normal: Vec3::Y,
            left_wall: None,
            right_wall: None,
            front_wall: None,
            ledge: None,
            low_clearance_height_m: None,
        }
    }
}

/// Per-tick player intent fed into [`FpParkourController::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParkourInput {
    /// Horizontal camera forward direction (projected onto XZ and normalized internally).
    #[serde(with = "crate::serde_vec3")]
    pub look_forward: Vec3,
    /// Forward/backward movement axis in `[-1.0, 1.0]`.
    pub move_forward: f32,
    /// Right/left strafe axis in `[-1.0, 1.0]`.
    pub move_right: f32,
    /// Sprint intent held (engages [`ParkourState::SprintBuild`] flow curve).
    pub sprint_held: bool,
    /// Rising edge of jump/vault/wallkick button on this tick.
    pub jump_pressed: bool,
    /// Jump button currently held (enables wall-climb continuation).
    pub jump_held: bool,
    /// Rising edge of crouch/slide/roll button on this tick.
    pub crouch_pressed: bool,
    /// Crouch button currently held (enables [`ParkourState::CoilJump`] in midair and slide hold).
    pub crouch_held: bool,
}

impl Default for ParkourInput {
    fn default() -> Self {
        Self {
            look_forward: Vec3::Z,
            move_forward: 0.0,
            move_right: 0.0,
            sprint_held: false,
            jump_pressed: false,
            jump_held: false,
            crouch_pressed: false,
            crouch_held: false,
        }
    }
}

/// Hand-plant contact cue for 1P viewmodel / full-body IK placement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandPlantCue {
    /// Which hand(s) are planted.
    pub side: ParkourSide,
    /// World-space contact anchor.
    #[serde(with = "crate::serde_vec3")]
    pub world_point: Vec3,
    /// Normalized plant weight in `[0.0, 1.0]`.
    pub weight: f32,
}

/// Full-body 1P camera procedural offsets and feel cues emitted every tick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParkourCameraCue {
    /// Dynamic FOV kick added on top of base FOV (degrees, scales with flow momentum).
    pub fov_kick_deg: f32,
    /// Camera bank/roll angle (degrees; `+14°` on left wallrun, `-14°` on right wallrun).
    pub roll_deg: f32,
    /// Camera procedural pitch offset (degrees; traverses `0° -> 360°` during `RollLanding`).
    pub pitch_offset_deg: f32,
    /// Current first-person eye height above the runner's feet (meters).
    pub eye_height_m: f32,
    /// Vertical spring-damped landing compression offset (meters, negative on impact).
    pub landing_bob_m: f32,
    /// Procedural footstep stride vertical bob (meters).
    pub stride_bob_m: f32,
    /// Active hand-plant anchor for vaulting, wallrunning, climbing, or rolling.
    pub hand_plant: Option<HandPlantCue>,
    /// Extra bottom foot clearance granted by [`ParkourState::CoilJump`] (`+0.35 m` when active).
    pub foot_clearance_boost_m: f32,
}

impl Default for ParkourCameraCue {
    fn default() -> Self {
        Self {
            fov_kick_deg: 0.0,
            roll_deg: 0.0,
            pitch_offset_deg: 0.0,
            eye_height_m: 1.68,
            landing_bob_m: 0.0,
            stride_bob_m: 0.0,
            hand_plant: None,
            foot_clearance_boost_m: 0.0,
        }
    }
}

/// Discrete one-shot foley / audio cue emitted by the parkour state machine.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ParkourAudioEvent {
    /// Rhythmic footstep on ground or wall surface.
    Footstep {
        side: ParkourSide,
        speed_ratio: f32,
        on_wall: bool,
    },
    /// Palm/hand contact on a vault ledge or wall.
    HandPlant { side: ParkourSide },
    /// Explosive kick-off from a lateral wall.
    WallKick { side: ParkourSide },
    /// Speed-vault wind whoosh.
    VaultWhoosh,
    /// Airborne leg-tuck coil jump rustle.
    CoilTuck,
    /// Slide initiation burst.
    SlideStart,
    /// Clean momentum-preserving shoulder roll on impact.
    RollImpact,
    /// Heavy unrolled landing impact with momentum stall.
    HardLanding { impact_speed_mps: f32 },
    /// Grounded jump launch.
    JumpLaunch,
}

/// Continuous + one-shot audio cues emitted every tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParkourAudioCue {
    /// Discrete one-shot audio events triggered on this tick.
    pub events: Vec<ParkourAudioEvent>,
    /// Normalized high-speed wind rush gain in `[0.0, 1.0]`.
    pub wind_rush_gain: f32,
    /// Normalized slide surface scrape gain in `[0.0, 1.0]`.
    pub slide_scrape_gain: f32,
    /// Instantaneous footstep cadence (steps per second; `0.0` when airborne/sliding).
    pub footstep_cadence_hz: f32,
}

impl Default for ParkourAudioCue {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            wind_rush_gain: 0.0,
            slide_scrape_gain: 0.0,
            footstep_cadence_hz: 0.0,
        }
    }
}

/// Tuning parameters for [`FpParkourController`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpParkourConfig {
    /// Gravity acceleration (m/s^2, positive magnitude).
    pub gravity_mps2: f32,
    /// Base grounded run speed at the bottom of the flow curve (m/s).
    pub base_run_speed_mps: f32,
    /// Peak flow momentum speed at full sprint buildup (m/s).
    pub max_flow_speed_mps: f32,
    /// Walk speed when sprint is not held (m/s).
    pub walk_speed_mps: f32,
    /// Acceleration rate along the sprint flow buildup curve (m/s^2).
    pub flow_build_rate_mps2: f32,
    /// Ground deceleration when stopping (m/s^2).
    pub ground_decel_mps2: f32,
    /// Air directional steering acceleration (m/s^2).
    pub air_control_accel_mps2: f32,
    /// Standard upward jump impulse (m/s).
    pub jump_speed_mps: f32,

    /// Maximum lateral distance to attach to a wallrun surface (meters).
    pub wallrun_detect_dist_m: f32,
    /// Minimum horizontal speed required to initiate or sustain a wallrun (m/s).
    pub wallrun_min_speed_mps: f32,
    /// Maximum duration of a single wallrun segment (seconds).
    pub wallrun_max_duration_sec: f32,
    /// Gravity multiplier while wallrunning (e.g., `0.28` for a long shallow arc).
    pub wallrun_gravity_scale: f32,
    /// Initial upward arc velocity imparted when latching onto a wallrun (m/s).
    pub wallrun_entry_up_vel_mps: f32,
    /// Camera bank angle magnitude during wallrun (degrees, `±14°`).
    pub wallrun_camera_roll_deg: f32,
    /// Outward speed away from the wall normal on wall-kick (m/s).
    pub wallkick_away_speed_mps: f32,
    /// Upward launch speed on wall-kick (m/s).
    pub wallkick_up_speed_mps: f32,
    /// Forward flow bonus on a clean wall-kick (m/s, clamped to `max_flow_speed_mps`).
    pub wallkick_flow_bonus_mps: f32,
    /// Cooldown preventing immediate re-attachment to the exact same wall surface (seconds).
    pub wallkick_same_surface_cooldown_sec: f32,

    /// Initial vertical velocity when starting a front wall climb (m/s).
    pub wallclimb_up_speed_mps: f32,
    /// Maximum wall climb duration (seconds).
    pub wallclimb_max_duration_sec: f32,

    /// Minimum obstacle height eligible for a speed vault (meters).
    pub vault_min_height_m: f32,
    /// Maximum obstacle height eligible for a speed vault (meters).
    pub vault_max_height_m: f32,
    /// Duration of a speed vault traversal (seconds).
    pub vault_duration_sec: f32,

    /// Minimum speed required to initiate a slide-under (m/s).
    pub slide_min_speed_mps: f32,
    /// Horizontal friction decay rate during a flat slide (m/s^2).
    pub slide_friction_mps2: f32,
    /// Speed threshold below which an unobstructed slide ends (m/s).
    pub slide_exit_speed_mps: f32,
    /// Standing capsule height (meters).
    pub standing_height_m: f32,
    /// Sliding capsule height (meters).
    pub slide_height_m: f32,

    /// Additional bottom foot clearance during [`ParkourState::CoilJump`] (meters).
    pub coil_clearance_boost_m: f32,

    /// Downward impact speed threshold that requires a timed roll to avoid a hard landing (m/s).
    pub roll_required_impact_speed_mps: f32,
    /// Pre-impact crouch buffer window that triggers [`ParkourState::RollLanding`] (seconds).
    pub roll_input_window_sec: f32,
    /// Duration of the 360° camera roll landing animation (seconds).
    pub roll_duration_sec: f32,
    /// Horizontal speed after an unrolled hard-landing stall (m/s).
    pub hard_landing_stall_speed_mps: f32,
    /// Movement recovery stun duration after an unrolled hard landing (seconds).
    pub hard_landing_stun_sec: f32,
    /// Damage multiplier per m/s above `roll_required_impact_speed_mps` on an unrolled fall.
    pub hard_landing_damage_per_mps: f32,

    /// Standing eye height above feet (meters).
    pub standing_eye_height_m: f32,
    /// Sliding eye height above feet (meters).
    pub slide_eye_height_m: f32,
    /// Maximum dynamic FOV kick at peak flow speed (degrees).
    pub max_fov_kick_deg: f32,
    /// Camera roll smoothing speed (1/s).
    pub camera_roll_smoothing: f32,
}

impl Default for FpParkourConfig {
    fn default() -> Self {
        Self {
            gravity_mps2: 20.0,
            base_run_speed_mps: 6.0,
            max_flow_speed_mps: 9.8,
            walk_speed_mps: 4.2,
            flow_build_rate_mps2: 2.1,
            ground_decel_mps2: 18.0,
            air_control_accel_mps2: 10.0,
            jump_speed_mps: 7.4,

            wallrun_detect_dist_m: 0.75,
            wallrun_min_speed_mps: 5.2,
            wallrun_max_duration_sec: 1.45,
            wallrun_gravity_scale: 0.28,
            wallrun_entry_up_vel_mps: 2.2,
            wallrun_camera_roll_deg: 14.0,
            wallkick_away_speed_mps: 6.5,
            wallkick_up_speed_mps: 7.2,
            wallkick_flow_bonus_mps: 0.55,
            wallkick_same_surface_cooldown_sec: 0.35,

            wallclimb_up_speed_mps: 6.4,
            wallclimb_max_duration_sec: 0.75,

            vault_min_height_m: 0.55,
            vault_max_height_m: 1.55,
            vault_duration_sec: 0.32,

            slide_min_speed_mps: 5.0,
            slide_friction_mps2: 5.2,
            slide_exit_speed_mps: 2.4,
            standing_height_m: 1.80,
            slide_height_m: 0.85,

            coil_clearance_boost_m: 0.35,

            roll_required_impact_speed_mps: 8.5,
            roll_input_window_sec: 0.28,
            roll_duration_sec: 0.48,
            hard_landing_stall_speed_mps: 1.2,
            hard_landing_stun_sec: 0.45,
            hard_landing_damage_per_mps: 6.0,

            standing_eye_height_m: 1.68,
            slide_eye_height_m: 0.68,
            max_fov_kick_deg: 12.0,
            camera_roll_smoothing: 14.0,
        }
    }
}

/// Output bundle returned by [`FpParkourController::tick`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParkourTickOutput {
    /// Active parkour state after this tick.
    pub state: ParkourState,
    /// Runner world position (feet).
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    /// Runner world velocity (m/s).
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    /// Current horizontal speed (m/s).
    pub horizontal_speed_mps: f32,
    /// Normalized flow momentum ratio in `[0.0, 1.0]`.
    pub flow_ratio: f32,
    /// Effective capsule height (meters).
    pub capsule_height_m: f32,
    /// Effective bottom foot clearance boost (meters; `+0.35 m` during `CoilJump`).
    pub foot_clearance_boost_m: f32,
    /// Fall damage incurred on this tick (`0.0` on clean or rolled landings).
    pub fall_damage: f32,
    /// Full-body 1P camera procedural cues.
    pub camera: ParkourCameraCue,
    /// Full-body 1P audio cues.
    pub audio: ParkourAudioCue,
}

/// Internal vault trajectory state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct ActiveVault {
    #[serde(with = "crate::serde_vec3")]
    start_pos: Vec3,
    #[serde(with = "crate::serde_vec3")]
    end_pos: Vec3,
    #[serde(with = "crate::serde_vec3")]
    lip_point: Vec3,
    #[serde(with = "crate::serde_vec3")]
    exit_dir: Vec3,
    preserved_speed_mps: f32,
    elapsed_sec: f32,
    duration_sec: f32,
    hand_side: ParkourSide,
}

/// Mirror's Edge-style momentum-preserving 1P parkour controller.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpParkourController {
    /// Tuning configuration.
    pub config: FpParkourConfig,
    /// Current state machine phase.
    pub state: ParkourState,
    /// Simulation tick counter.
    pub tick_count: u64,
    /// Runner feet position in world space (Y-up).
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    /// Runner velocity in world space (m/s).
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    /// Preserved horizontal flow speed scalar (m/s).
    pub flow_speed_mps: f32,
    /// Consecutive chained parkour maneuvers (vaults, wallkicks, roll-landings).
    pub flow_chain_count: u32,
    /// Time spent in the current state (seconds).
    pub state_timer_sec: f32,
    /// Remaining hard-landing recovery stun (seconds).
    pub hard_landing_stun_remaining_sec: f32,
    /// Fall damage taken on the most recent landing tick (`0.0` if rolled or safe).
    pub last_fall_damage: f32,
    /// Active capsule height (meters).
    pub capsule_height_m: f32,
    /// Buffered crouch-for-roll countdown timer (seconds).
    roll_buffer_remaining_sec: f32,
    /// Active wall surface being run along.
    active_wall: Option<WallSurface>,
    /// Surface id of the last wall kicked off (prevents same-frame reattach).
    last_kicked_wall_id: Option<u64>,
    /// Remaining cooldown before reattaching to `last_kicked_wall_id`.
    same_wall_cooldown_sec: f32,
    /// Active vault trajectory while in [`ParkourState::LedgeVault`].
    active_vault: Option<ActiveVault>,
    /// Active roll direction and preserved speed while in [`ParkourState::RollLanding`].
    #[serde(with = "crate::serde_vec3")]
    roll_forward_dir: Vec3,
    roll_preserved_speed_mps: f32,
    /// Active slide direction while in [`ParkourState::SlideUnder`].
    #[serde(with = "crate::serde_vec3")]
    slide_dir: Vec3,
    /// Smoothed camera roll (degrees).
    camera_roll_deg: f32,
    /// Smoothed camera eye height (meters).
    camera_eye_height_m: f32,
    /// Smoothed FOV kick (degrees).
    camera_fov_kick_deg: f32,
    /// Spring-damped landing bob displacement (meters) and velocity (m/s).
    landing_bob_m: f32,
    landing_bob_vel_mps: f32,
    /// Footstep cycle phase in `[0.0, 1.0)`.
    footstep_phase: f32,
    /// Alternates left/right footstep and vault hand side.
    next_foot_right: bool,
}

impl Default for FpParkourController {
    fn default() -> Self {
        Self::new(FpParkourConfig::default())
    }
}

impl FpParkourController {
    /// Creates a new parkour controller at the origin in [`ParkourState::Grounded`].
    pub fn new(config: FpParkourConfig) -> Self {
        Self {
            state: ParkourState::Grounded,
            tick_count: 0,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            flow_speed_mps: 0.0,
            flow_chain_count: 0,
            state_timer_sec: 0.0,
            hard_landing_stun_remaining_sec: 0.0,
            last_fall_damage: 0.0,
            capsule_height_m: config.standing_height_m,
            roll_buffer_remaining_sec: 0.0,
            active_wall: None,
            last_kicked_wall_id: None,
            same_wall_cooldown_sec: 0.0,
            active_vault: None,
            roll_forward_dir: Vec3::Z,
            roll_preserved_speed_mps: 0.0,
            slide_dir: Vec3::Z,
            camera_roll_deg: 0.0,
            camera_eye_height_m: config.standing_eye_height_m,
            camera_fov_kick_deg: 0.0,
            landing_bob_m: 0.0,
            landing_bob_vel_mps: 0.0,
            footstep_phase: 0.0,
            next_foot_right: false,
            config,
        }
    }

    /// Normalized flow momentum ratio in `[0.0, 1.0]` over `[base_run_speed, max_flow_speed]`.
    pub fn flow_ratio(&self) -> f32 {
        let span = (self.config.max_flow_speed_mps - self.config.base_run_speed_mps).max(1e-4);
        ((self.horizontal_speed() - self.config.base_run_speed_mps) / span).clamp(0.0, 1.0)
    }

    /// Current horizontal speed magnitude (m/s).
    pub fn horizontal_speed(&self) -> f32 {
        Vec3::new(self.velocity.x, 0.0, self.velocity.z).length()
    }

    /// Advances the 1P parkour simulation by `dt` seconds (designed for 60–120 Hz fixed steps).
    pub fn tick(
        &mut self,
        dt: f32,
        input: ParkourInput,
        probe: ParkourSurfaceProbe,
    ) -> ParkourTickOutput {
        let dt = dt.clamp(1.0 / 1000.0, 0.1);
        self.tick_count = self.tick_count.wrapping_add(1);
        self.last_fall_damage = 0.0;

        let mut events = Vec::new();
        let mut hand_plant: Option<HandPlantCue> = None;

        // Tick down auxiliary timers.
        self.same_wall_cooldown_sec = (self.same_wall_cooldown_sec - dt).max(0.0);
        if self.same_wall_cooldown_sec == 0.0 {
            self.last_kicked_wall_id = None;
        }
        self.hard_landing_stun_remaining_sec = (self.hard_landing_stun_remaining_sec - dt).max(0.0);

        if input.crouch_pressed {
            self.roll_buffer_remaining_sec = self.config.roll_input_window_sec;
        } else {
            self.roll_buffer_remaining_sec = (self.roll_buffer_remaining_sec - dt).max(0.0);
        }

        // Compute horizontal look basis (Y-up).
        let forward = normalize_xz(input.look_forward, Vec3::Z);
        let right = Vec3::Y.cross(forward).normalize_or_zero();
        let wish_raw = forward * input.move_forward + right * input.move_right;
        let wish_dir = normalize_xz(wish_raw, Vec3::ZERO);
        let moving_forward = input.move_forward > 0.25;

        // Dispatch current state.
        match self.state {
            ParkourState::Grounded | ParkourState::SprintBuild => {
                self.step_grounded(
                    dt,
                    input,
                    probe,
                    forward,
                    wish_dir,
                    moving_forward,
                    &mut events,
                    &mut hand_plant,
                );
            }
            ParkourState::WallRunLeft | ParkourState::WallRunRight => {
                self.step_wallrun(dt, input, probe, forward, &mut events, &mut hand_plant);
            }
            ParkourState::WallClimb => {
                self.step_wallclimb(dt, input, probe, forward, &mut events, &mut hand_plant);
            }
            ParkourState::LedgeVault => {
                self.step_ledge_vault(dt, &mut events, &mut hand_plant);
            }
            ParkourState::SlideUnder => {
                self.step_slide_under(dt, input, probe, &mut events);
            }
            ParkourState::CoilJump | ParkourState::Airborne => {
                self.step_airborne(
                    dt,
                    input,
                    probe,
                    forward,
                    wish_dir,
                    &mut events,
                    &mut hand_plant,
                );
            }
            ParkourState::RollLanding => {
                self.step_roll_landing(dt, probe, &mut hand_plant);
            }
        }

        // Update flow_speed_mps mirror from horizontal velocity.
        let horiz_speed = self.horizontal_speed();
        if !matches!(self.state, ParkourState::LedgeVault) {
            self.flow_speed_mps = horiz_speed;
        }

        // Update camera & audio procedural cues.
        let camera = self.update_camera_cues(dt, hand_plant);
        let audio = self.update_audio_cues(dt, events);

        ParkourTickOutput {
            state: self.state,
            position: self.position,
            velocity: self.velocity,
            horizontal_speed_mps: self.horizontal_speed(),
            flow_ratio: self.flow_ratio(),
            capsule_height_m: self.capsule_height_m,
            foot_clearance_boost_m: camera.foot_clearance_boost_m,
            fall_damage: self.last_fall_damage,
            camera,
            audio,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_grounded(
        &mut self,
        dt: f32,
        input: ParkourInput,
        probe: ParkourSurfaceProbe,
        forward: Vec3,
        wish_dir: Vec3,
        moving_forward: bool,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.standing_height_m;

        // Lost ground support -> Airborne.
        if !probe.grounded {
            self.transition_to(ParkourState::Airborne);
            return;
        }

        self.position.y = probe.ground_y;
        self.velocity.y = 0.0;

        // Check for immediate speed-vault on jump/approach when a valid ledge is ahead.
        if (input.jump_pressed || (input.sprint_held && moving_forward))
            && let Some(ledge) = probe.ledge
            && self.can_start_vault(ledge, input.jump_pressed)
        {
            self.start_ledge_vault(ledge, forward, events, hand_plant);
            return;
        }

        // Check for slide-under initiation.
        let cur_horiz = self.horizontal_speed();
        if input.crouch_pressed
            && cur_horiz >= self.config.slide_min_speed_mps
            && self.hard_landing_stun_remaining_sec == 0.0
        {
            let dir = normalize_xz(self.velocity, forward);
            self.slide_dir = dir;
            let boost_speed = cur_horiz.min(self.config.max_flow_speed_mps);
            self.velocity.x = dir.x * boost_speed;
            self.velocity.z = dir.z * boost_speed;
            self.capsule_height_m = self.config.slide_height_m;
            self.transition_to(ParkourState::SlideUnder);
            events.push(ParkourAudioEvent::SlideStart);
            return;
        }

        // Check for jump or front wall-climb initiation.
        if input.jump_pressed && self.hard_landing_stun_remaining_sec == 0.0 {
            if let Some(front) = probe.front_wall
                && front.distance_m <= self.config.wallrun_detect_dist_m
                && moving_forward
            {
                self.start_wallclimb(front, events, hand_plant);
                return;
            }
            self.velocity.y = self.config.jump_speed_mps;
            self.transition_to(ParkourState::Airborne);
            events.push(ParkourAudioEvent::JumpLaunch);
            self.position += self.velocity * dt;
            return;
        }

        // Grounded acceleration / flow momentum curve.
        if self.hard_landing_stun_remaining_sec > 0.0 {
            let speed = (cur_horiz - self.config.ground_decel_mps2 * dt).max(0.0);
            let dir = normalize_xz(self.velocity, forward);
            self.velocity.x = dir.x * speed;
            self.velocity.z = dir.z * speed;
            self.state = ParkourState::Grounded;
        } else if wish_dir.length_squared() > 1e-4 {
            if input.sprint_held && moving_forward {
                self.state = ParkourState::SprintBuild;
                // Smooth flow curve: snap smoothly up to base_run_speed, then build smoothly
                // along [base_run_speed -> max_flow_speed].
                let target_speed = if cur_horiz < self.config.base_run_speed_mps {
                    (cur_horiz + self.config.ground_decel_mps2 * dt)
                        .min(self.config.base_run_speed_mps)
                } else {
                    let progress = ((cur_horiz - self.config.base_run_speed_mps)
                        / (self.config.max_flow_speed_mps - self.config.base_run_speed_mps)
                            .max(1e-4))
                    .clamp(0.0, 1.0);
                    // Smooth ease-out curve: fast initial kick, asymptotic top-out at 9.8 m/s.
                    let curve_factor = 1.0 - 0.55 * progress;
                    (cur_horiz + self.config.flow_build_rate_mps2 * curve_factor * dt)
                        .min(self.config.max_flow_speed_mps)
                };
                self.velocity.x = wish_dir.x * target_speed;
                self.velocity.z = wish_dir.z * target_speed;
            } else {
                self.state = ParkourState::Grounded;
                let target = self.config.walk_speed_mps;
                let next_speed = if cur_horiz > target {
                    (cur_horiz - self.config.ground_decel_mps2 * 0.6 * dt).max(target)
                } else {
                    (cur_horiz + self.config.ground_decel_mps2 * dt).min(target)
                };
                self.velocity.x = wish_dir.x * next_speed;
                self.velocity.z = wish_dir.z * next_speed;
            }
        } else {
            self.state = ParkourState::Grounded;
            let next_speed = (cur_horiz - self.config.ground_decel_mps2 * dt).max(0.0);
            if next_speed > 1e-4 {
                let dir = normalize_xz(self.velocity, forward);
                self.velocity.x = dir.x * next_speed;
                self.velocity.z = dir.z * next_speed;
            } else {
                self.velocity.x = 0.0;
                self.velocity.z = 0.0;
                self.flow_chain_count = 0;
            }
        }

        self.position.x += self.velocity.x * dt;
        self.position.z += self.velocity.z * dt;
    }

    fn step_wallrun(
        &mut self,
        dt: f32,
        input: ParkourInput,
        probe: ParkourSurfaceProbe,
        forward: Vec3,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.standing_height_m;

        let is_left = self.state == ParkourState::WallRunLeft;
        let side = if is_left {
            ParkourSide::Left
        } else {
            ParkourSide::Right
        };
        let probed_wall = if is_left {
            probe.left_wall
        } else {
            probe.right_wall
        };

        let Some(wall) = probed_wall.filter(|w| w.distance_m <= self.config.wallrun_detect_dist_m)
        else {
            self.active_wall = None;
            self.transition_to(ParkourState::Airborne);
            return;
        };
        self.active_wall = Some(wall);

        // Emit wall hand-plant cue.
        *hand_plant = Some(HandPlantCue {
            side,
            world_point: wall.contact_point,
            weight: 0.85,
        });

        // Wall-kick on jump press!
        if input.jump_pressed {
            let wall_normal = normalize_xz(wall.normal, Vec3::X);
            let tangent = wall_tangent(wall_normal, forward, self.velocity);
            let preserved_forward = (self.horizontal_speed() + self.config.wallkick_flow_bonus_mps)
                .clamp(
                    self.config.base_run_speed_mps,
                    self.config.max_flow_speed_mps,
                );
            let launch_horiz =
                tangent * preserved_forward + wall_normal * self.config.wallkick_away_speed_mps;
            self.velocity.x = launch_horiz.x;
            self.velocity.z = launch_horiz.z;
            self.velocity.y = self.config.wallkick_up_speed_mps;
            self.last_kicked_wall_id = Some(wall.surface_id);
            self.same_wall_cooldown_sec = self.config.wallkick_same_surface_cooldown_sec;
            self.active_wall = None;
            self.flow_chain_count = self.flow_chain_count.saturating_add(1);
            self.transition_to(ParkourState::Airborne);
            events.push(ParkourAudioEvent::WallKick { side });
            self.position += self.velocity * dt;
            return;
        }

        // Detach if wallrun duration exceeded, crouch pressed, or ground reached.
        if self.state_timer_sec >= self.config.wallrun_max_duration_sec || input.crouch_pressed {
            self.active_wall = None;
            self.transition_to(ParkourState::Airborne);
            return;
        }

        // Reduced gravity arc along the wall tangent, preserving flow speed.
        let wall_normal = normalize_xz(wall.normal, Vec3::X);
        let tangent = wall_tangent(wall_normal, forward, self.velocity);
        let speed = self.horizontal_speed().clamp(
            self.config.wallrun_min_speed_mps,
            self.config.max_flow_speed_mps,
        );
        self.velocity.x = tangent.x * speed;
        self.velocity.z = tangent.z * speed;
        self.velocity.y -= self.config.gravity_mps2 * self.config.wallrun_gravity_scale * dt;

        self.position += self.velocity * dt;

        if probe.grounded && self.position.y <= probe.ground_y && self.velocity.y <= 0.0 {
            self.position.y = probe.ground_y;
            self.velocity.y = 0.0;
            self.active_wall = None;
            self.transition_to(ParkourState::SprintBuild);
        }
    }

    fn step_wallclimb(
        &mut self,
        dt: f32,
        input: ParkourInput,
        probe: ParkourSurfaceProbe,
        forward: Vec3,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.standing_height_m;

        // If a ledge appears at the top of the climb, seamlessly vault it.
        if let Some(ledge) = probe.ledge
            && ledge.has_top_clearance
            && ledge.height_m <= self.config.vault_max_height_m
        {
            self.start_ledge_vault(ledge, forward, events, hand_plant);
            return;
        }

        let Some(front) = probe
            .front_wall
            .filter(|w| w.distance_m <= self.config.wallrun_detect_dist_m)
        else {
            self.transition_to(ParkourState::Airborne);
            return;
        };

        *hand_plant = Some(HandPlantCue {
            side: ParkourSide::Both,
            world_point: front.contact_point,
            weight: 1.0,
        });

        // Kick off backwards on fresh jump press after initial climb frame.
        if input.jump_pressed && self.state_timer_sec > 0.08 {
            let away = normalize_xz(front.normal, -forward);
            self.velocity.x = away.x * self.config.wallkick_away_speed_mps;
            self.velocity.z = away.z * self.config.wallkick_away_speed_mps;
            self.velocity.y = self.config.wallkick_up_speed_mps * 0.85;
            self.transition_to(ParkourState::Airborne);
            events.push(ParkourAudioEvent::WallKick {
                side: ParkourSide::Both,
            });
            self.position += self.velocity * dt;
            return;
        }

        self.velocity.y -= self.config.gravity_mps2 * 0.65 * dt;
        self.position.y += self.velocity.y * dt;

        if self.state_timer_sec >= self.config.wallclimb_max_duration_sec
            || self.velocity.y <= 0.0
            || !input.jump_held
        {
            self.transition_to(ParkourState::Airborne);
        }
    }

    fn step_ledge_vault(
        &mut self,
        dt: f32,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.standing_height_m * 0.78;

        let Some(mut vault) = self.active_vault else {
            self.transition_to(ParkourState::SprintBuild);
            return;
        };

        vault.elapsed_sec += dt;
        let t = (vault.elapsed_sec / vault.duration_sec.max(1e-4)).clamp(0.0, 1.0);
        // Smoothstep horizontal interpolation + parabolic vault clearance arc.
        let smooth_t = t * t * (3.0 - 2.0 * t);
        let mut pos = vault.start_pos.lerp(vault.end_pos, smooth_t);
        pos.y += (t * std::f32::consts::PI).sin() * 0.28;
        self.position = pos;

        // Maintain velocity vector reflecting preserved flow speed throughout the vault.
        self.velocity = Vec3::new(
            vault.exit_dir.x * vault.preserved_speed_mps,
            0.0,
            vault.exit_dir.z * vault.preserved_speed_mps,
        );
        self.flow_speed_mps = vault.preserved_speed_mps;

        // Hand plant is active during the middle 65% of the speed vault.
        if (0.10..=0.75).contains(&t) {
            *hand_plant = Some(HandPlantCue {
                side: vault.hand_side,
                world_point: vault.lip_point,
                weight: 1.0,
            });
        }

        if t >= 1.0 {
            self.position = vault.end_pos;
            self.velocity = Vec3::new(
                vault.exit_dir.x * vault.preserved_speed_mps,
                0.0,
                vault.exit_dir.z * vault.preserved_speed_mps,
            );
            self.active_vault = None;
            self.capsule_height_m = self.config.standing_height_m;
            self.transition_to(ParkourState::SprintBuild);
            events.push(ParkourAudioEvent::Footstep {
                side: if vault.hand_side == ParkourSide::Left {
                    ParkourSide::Right
                } else {
                    ParkourSide::Left
                },
                speed_ratio: self.flow_ratio(),
                on_wall: false,
            });
        } else {
            self.active_vault = Some(vault);
        }
    }

    fn step_slide_under(
        &mut self,
        dt: f32,
        input: ParkourInput,
        probe: ParkourSurfaceProbe,
        events: &mut Vec<ParkourAudioEvent>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.slide_height_m;

        if !probe.grounded {
            self.transition_to(ParkourState::Airborne);
            return;
        }

        self.position.y = probe.ground_y;
        self.velocity.y = 0.0;

        // Friction decay along slide direction.
        let cur_speed = self.horizontal_speed();
        let next_speed = (cur_speed - self.config.slide_friction_mps2 * dt).max(0.0);
        self.velocity.x = self.slide_dir.x * next_speed;
        self.velocity.z = self.slide_dir.z * next_speed;
        self.position.x += self.velocity.x * dt;
        self.position.z += self.velocity.z * dt;

        // Check overhead clearance constraint.
        let trapped_under_low_ceiling = probe
            .low_clearance_height_m
            .is_some_and(|h| h < self.config.standing_height_m);

        // Allow jump-cancel out of slide if overhead clearance is open.
        if input.jump_pressed && !trapped_under_low_ceiling {
            self.capsule_height_m = self.config.standing_height_m;
            self.velocity.y = self.config.jump_speed_mps;
            self.transition_to(ParkourState::Airborne);
            events.push(ParkourAudioEvent::JumpLaunch);
            return;
        }

        if !trapped_under_low_ceiling
            && (!input.crouch_held || next_speed <= self.config.slide_exit_speed_mps)
        {
            self.capsule_height_m = self.config.standing_height_m;
            if next_speed >= self.config.base_run_speed_mps * 0.8 && input.sprint_held {
                self.transition_to(ParkourState::SprintBuild);
            } else {
                self.transition_to(ParkourState::Grounded);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_airborne(
        &mut self,
        dt: f32,
        input: ParkourInput,
        probe: ParkourSurfaceProbe,
        forward: Vec3,
        wish_dir: Vec3,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.standing_height_m;

        // Midair ledge vault catch if approaching a ledge.
        if let Some(ledge) = probe.ledge
            && self.can_start_vault(ledge, input.jump_pressed)
        {
            self.start_ledge_vault(ledge, forward, events, hand_plant);
            return;
        }

        // Lateral wallrun attach check.
        let cur_horiz = self.horizontal_speed();
        if cur_horiz >= self.config.wallrun_min_speed_mps {
            if let Some(left) = probe.left_wall
                && self.can_attach_wall(left)
            {
                self.start_wallrun(ParkourState::WallRunLeft, left, forward, events, hand_plant);
                return;
            }
            if let Some(right) = probe.right_wall
                && self.can_attach_wall(right)
            {
                self.start_wallrun(
                    ParkourState::WallRunRight,
                    right,
                    forward,
                    events,
                    hand_plant,
                );
                return;
            }
        }

        // Coil-jump leg-tuck toggle while airborne.
        if input.crouch_held && self.velocity.y > -4.0 {
            if self.state != ParkourState::CoilJump {
                self.state = ParkourState::CoilJump;
                events.push(ParkourAudioEvent::CoilTuck);
            }
        } else if self.state == ParkourState::CoilJump && !input.crouch_held {
            self.state = ParkourState::Airborne;
        }

        // Gentle air steering that preserves horizontal flow speed.
        if wish_dir.length_squared() > 1e-4 {
            let max_air_speed = cur_horiz.max(self.config.base_run_speed_mps);
            let next_x = self.velocity.x + wish_dir.x * self.config.air_control_accel_mps2 * dt;
            let next_z = self.velocity.z + wish_dir.z * self.config.air_control_accel_mps2 * dt;
            let next_horiz = Vec3::new(next_x, 0.0, next_z);
            let clamped = if next_horiz.length() > max_air_speed {
                next_horiz.normalize() * max_air_speed
            } else {
                next_horiz
            };
            self.velocity.x = clamped.x;
            self.velocity.z = clamped.z;
        }

        // Ballistic gravity integration.
        self.velocity.y -= self.config.gravity_mps2 * dt;
        let impact_speed = (-self.velocity.y).max(0.0);
        self.position += self.velocity * dt;

        // Ground impact resolution.
        if probe.grounded && self.position.y <= probe.ground_y && self.velocity.y <= 0.0 {
            self.position.y = probe.ground_y;
            self.velocity.y = 0.0;
            self.resolve_landing(impact_speed, forward, input.sprint_held, events, hand_plant);
        }
    }

    fn step_roll_landing(
        &mut self,
        dt: f32,
        probe: ParkourSurfaceProbe,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.state_timer_sec += dt;
        self.capsule_height_m = self.config.slide_height_m;

        if probe.grounded {
            self.position.y = probe.ground_y;
            self.velocity.y = 0.0;
        } else {
            self.velocity.y -= self.config.gravity_mps2 * dt;
            self.position.y += self.velocity.y * dt;
        }

        // Preserve forward flow momentum cleanly across the roll.
        self.velocity.x = self.roll_forward_dir.x * self.roll_preserved_speed_mps;
        self.velocity.z = self.roll_forward_dir.z * self.roll_preserved_speed_mps;
        self.position.x += self.velocity.x * dt;
        self.position.z += self.velocity.z * dt;

        let t = (self.state_timer_sec / self.config.roll_duration_sec.max(1e-4)).clamp(0.0, 1.0);
        if (0.15..=0.65).contains(&t) {
            *hand_plant = Some(HandPlantCue {
                side: ParkourSide::Both,
                world_point: self.position + self.roll_forward_dir * 0.45,
                weight: 1.0 - (t - 0.15) / 0.50,
            });
        }

        if t >= 1.0 {
            self.capsule_height_m = self.config.standing_height_m;
            self.transition_to(ParkourState::SprintBuild);
        }
    }

    fn resolve_landing(
        &mut self,
        impact_speed: f32,
        forward: Vec3,
        sprint_held: bool,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        let cur_horiz = self.horizontal_speed();

        if impact_speed >= self.config.roll_required_impact_speed_mps {
            if self.roll_buffer_remaining_sec > 0.0 {
                // Timed roll landing: zero damage, preserve forward flow, trigger 360° roll!
                self.roll_buffer_remaining_sec = 0.0;
                self.last_fall_damage = 0.0;
                self.roll_forward_dir = normalize_xz(self.velocity, forward);
                self.roll_preserved_speed_mps = cur_horiz.clamp(
                    self.config.base_run_speed_mps,
                    self.config.max_flow_speed_mps,
                );
                self.velocity.x = self.roll_forward_dir.x * self.roll_preserved_speed_mps;
                self.velocity.z = self.roll_forward_dir.z * self.roll_preserved_speed_mps;
                self.flow_chain_count = self.flow_chain_count.saturating_add(1);
                self.landing_bob_vel_mps -= 2.2;
                self.transition_to(ParkourState::RollLanding);
                events.push(ParkourAudioEvent::RollImpact);
                *hand_plant = Some(HandPlantCue {
                    side: ParkourSide::Both,
                    world_point: self.position + self.roll_forward_dir * 0.4,
                    weight: 1.0,
                });
            } else {
                // Unrolled hard landing: stall momentum, apply fall damage & stun.
                let excess = (impact_speed - self.config.roll_required_impact_speed_mps).max(0.0);
                self.last_fall_damage = (excess + 1.0) * self.config.hard_landing_damage_per_mps;
                let dir = normalize_xz(self.velocity, forward);
                let stall_speed = cur_horiz.min(self.config.hard_landing_stall_speed_mps);
                self.velocity.x = dir.x * stall_speed;
                self.velocity.z = dir.z * stall_speed;
                self.flow_chain_count = 0;
                self.hard_landing_stun_remaining_sec = self.config.hard_landing_stun_sec;
                self.landing_bob_vel_mps -= 5.8;
                self.transition_to(ParkourState::Grounded);
                events.push(ParkourAudioEvent::HardLanding {
                    impact_speed_mps: impact_speed,
                });
            }
        } else {
            // Normal safe landing: preserve horizontal flow.
            self.last_fall_damage = 0.0;
            self.landing_bob_vel_mps -= (impact_speed * 0.25).min(2.4);
            if sprint_held && cur_horiz >= self.config.base_run_speed_mps * 0.75 {
                self.transition_to(ParkourState::SprintBuild);
            } else {
                self.transition_to(ParkourState::Grounded);
            }
            let side = self.consume_next_foot();
            events.push(ParkourAudioEvent::Footstep {
                side,
                speed_ratio: self.flow_ratio(),
                on_wall: false,
            });
        }
    }

    fn can_attach_wall(&self, wall: WallSurface) -> bool {
        if wall.distance_m > self.config.wallrun_detect_dist_m {
            return false;
        }
        if self.same_wall_cooldown_sec > 0.0 && self.last_kicked_wall_id == Some(wall.surface_id) {
            return false;
        }
        true
    }

    fn start_wallrun(
        &mut self,
        wall_state: ParkourState,
        wall: WallSurface,
        forward: Vec3,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        let wall_normal = normalize_xz(wall.normal, Vec3::X);
        let tangent = wall_tangent(wall_normal, forward, self.velocity);
        let speed = self.horizontal_speed().clamp(
            self.config.wallrun_min_speed_mps,
            self.config.max_flow_speed_mps,
        );
        self.velocity.x = tangent.x * speed;
        self.velocity.z = tangent.z * speed;
        self.velocity.y = self.velocity.y.max(self.config.wallrun_entry_up_vel_mps);
        self.active_wall = Some(wall);
        self.transition_to(wall_state);

        let side = if wall_state == ParkourState::WallRunLeft {
            ParkourSide::Left
        } else {
            ParkourSide::Right
        };
        events.push(ParkourAudioEvent::HandPlant { side });
        *hand_plant = Some(HandPlantCue {
            side,
            world_point: wall.contact_point,
            weight: 0.9,
        });
    }

    fn start_wallclimb(
        &mut self,
        front: WallSurface,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        self.velocity.x *= 0.2;
        self.velocity.z *= 0.2;
        self.velocity.y = self.config.wallclimb_up_speed_mps;
        self.transition_to(ParkourState::WallClimb);
        events.push(ParkourAudioEvent::HandPlant {
            side: ParkourSide::Both,
        });
        *hand_plant = Some(HandPlantCue {
            side: ParkourSide::Both,
            world_point: front.contact_point,
            weight: 1.0,
        });
    }

    fn can_start_vault(&self, ledge: LedgeSurface, jump_pressed: bool) -> bool {
        if !ledge.has_top_clearance {
            return false;
        }
        let in_height = ledge.height_m >= self.config.vault_min_height_m
            && ledge.height_m <= self.config.vault_max_height_m;
        if !in_height {
            return false;
        }
        jump_pressed || self.horizontal_speed() >= self.config.base_run_speed_mps
    }

    fn start_ledge_vault(
        &mut self,
        ledge: LedgeSurface,
        forward: Vec3,
        events: &mut Vec<ParkourAudioEvent>,
        hand_plant: &mut Option<HandPlantCue>,
    ) {
        let exit_dir = normalize_xz(self.velocity, forward);
        // Zero flow loss: preserve full entry horizontal speed (at least base_run_speed).
        let preserved_speed = self.horizontal_speed().clamp(
            self.config.base_run_speed_mps,
            self.config.max_flow_speed_mps,
        );
        let start_pos = self.position;
        let horizontal_clear = (ledge.depth_m + 0.65).max(1.0);
        let end_pos = Vec3::new(
            start_pos.x + exit_dir.x * horizontal_clear,
            start_pos.y + ledge.height_m,
            start_pos.z + exit_dir.z * horizontal_clear,
        );
        let hand_side = if self.next_foot_right {
            ParkourSide::Right
        } else {
            ParkourSide::Left
        };
        self.active_vault = Some(ActiveVault {
            start_pos,
            end_pos,
            lip_point: ledge.lip_point,
            exit_dir,
            preserved_speed_mps: preserved_speed,
            elapsed_sec: 0.0,
            duration_sec: self.config.vault_duration_sec,
            hand_side,
        });
        self.flow_speed_mps = preserved_speed;
        self.flow_chain_count = self.flow_chain_count.saturating_add(1);
        self.transition_to(ParkourState::LedgeVault);
        events.push(ParkourAudioEvent::HandPlant { side: hand_side });
        events.push(ParkourAudioEvent::VaultWhoosh);
        *hand_plant = Some(HandPlantCue {
            side: hand_side,
            world_point: ledge.lip_point,
            weight: 1.0,
        });
    }

    fn transition_to(&mut self, next: ParkourState) {
        self.state = next;
        self.state_timer_sec = 0.0;
    }

    fn consume_next_foot(&mut self) -> ParkourSide {
        let side = if self.next_foot_right {
            ParkourSide::Right
        } else {
            ParkourSide::Left
        };
        self.next_foot_right = !self.next_foot_right;
        side
    }

    fn update_camera_cues(
        &mut self,
        dt: f32,
        hand_plant: Option<HandPlantCue>,
    ) -> ParkourCameraCue {
        // Target camera roll (degrees): +14° on Left wallrun, -14° on Right wallrun.
        let target_roll_deg = match self.state {
            ParkourState::WallRunLeft => self.config.wallrun_camera_roll_deg,
            ParkourState::WallRunRight => -self.config.wallrun_camera_roll_deg,
            ParkourState::SlideUnder => -6.5,
            ParkourState::LedgeVault => {
                if let Some(v) = self.active_vault {
                    if v.hand_side == ParkourSide::Left {
                        5.5
                    } else {
                        -5.5
                    }
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        let roll_alpha = (self.config.camera_roll_smoothing * dt).clamp(0.0, 1.0);
        self.camera_roll_deg += (target_roll_deg - self.camera_roll_deg) * roll_alpha;

        // Target eye height.
        let target_eye_h = match self.state {
            ParkourState::SlideUnder => self.config.slide_eye_height_m,
            ParkourState::RollLanding => {
                let t = (self.state_timer_sec / self.config.roll_duration_sec.max(1e-4))
                    .clamp(0.0, 1.0);
                let dip = (t * std::f32::consts::PI).sin();
                self.config.standing_eye_height_m - 0.95 * dip
            }
            ParkourState::CoilJump => self.config.standing_eye_height_m - 0.14,
            _ => self.config.standing_eye_height_m,
        };
        let eye_alpha = (16.0 * dt).clamp(0.0, 1.0);
        self.camera_eye_height_m += (target_eye_h - self.camera_eye_height_m) * eye_alpha;

        // Full 360° camera pitch roll curve during RollLanding.
        let pitch_offset_deg = match self.state {
            ParkourState::RollLanding => {
                let t = (self.state_timer_sec / self.config.roll_duration_sec.max(1e-4))
                    .clamp(0.0, 1.0);
                // Cubic smoothstep 0° -> 360° (snappy whip through 180°, clean level-out at 360°).
                let smooth = t * t * (3.0 - 2.0 * t);
                smooth * 360.0
            }
            ParkourState::LedgeVault => {
                let t = (self.state_timer_sec / self.config.vault_duration_sec.max(1e-4))
                    .clamp(0.0, 1.0);
                -8.0 * (t * std::f32::consts::PI).sin()
            }
            ParkourState::CoilJump => -5.0,
            _ => 0.0,
        };

        // Dynamic FOV speed kick.
        let target_fov_kick = self.flow_ratio() * self.config.max_fov_kick_deg
            + if matches!(
                self.state,
                ParkourState::WallRunLeft | ParkourState::WallRunRight | ParkourState::LedgeVault
            ) {
                2.5
            } else {
                0.0
            };
        let fov_alpha = (10.0 * dt).clamp(0.0, 1.0);
        self.camera_fov_kick_deg += (target_fov_kick - self.camera_fov_kick_deg) * fov_alpha;

        // Critically-damped spring for landing bob.
        let k = 120.0_f32;
        let c = 18.0_f32;
        let acc = -k * self.landing_bob_m - c * self.landing_bob_vel_mps;
        self.landing_bob_vel_mps += acc * dt;
        self.landing_bob_m = (self.landing_bob_m + self.landing_bob_vel_mps * dt).clamp(-0.45, 0.2);

        // Stride head-bob when running on ground or walls.
        let stride_bob_m = match self.state {
            ParkourState::Grounded
            | ParkourState::SprintBuild
            | ParkourState::WallRunLeft
            | ParkourState::WallRunRight => {
                let amp = (self.horizontal_speed() / self.config.max_flow_speed_mps)
                    .clamp(0.0, 1.0)
                    * 0.055;
                (self.footstep_phase * std::f32::consts::TAU).sin() * amp
            }
            _ => 0.0,
        };

        let foot_clearance_boost_m = if self.state == ParkourState::CoilJump {
            self.config.coil_clearance_boost_m
        } else {
            0.0
        };

        ParkourCameraCue {
            fov_kick_deg: self.camera_fov_kick_deg,
            roll_deg: self.camera_roll_deg,
            pitch_offset_deg,
            eye_height_m: self.camera_eye_height_m,
            landing_bob_m: self.landing_bob_m,
            stride_bob_m,
            hand_plant,
            foot_clearance_boost_m,
        }
    }

    fn update_audio_cues(
        &mut self,
        dt: f32,
        mut events: Vec<ParkourAudioEvent>,
    ) -> ParkourAudioCue {
        let speed = self.horizontal_speed();
        let on_wall = matches!(
            self.state,
            ParkourState::WallRunLeft | ParkourState::WallRunRight | ParkourState::WallClimb
        );
        let footstep_cadence_hz = match self.state {
            ParkourState::Grounded | ParkourState::SprintBuild if speed > 0.5 => {
                1.6 + (speed / self.config.max_flow_speed_mps).clamp(0.0, 1.0) * 2.1
            }
            ParkourState::WallRunLeft | ParkourState::WallRunRight => 3.6,
            ParkourState::WallClimb => 4.0,
            _ => 0.0,
        };

        if footstep_cadence_hz > 0.0 {
            self.footstep_phase += footstep_cadence_hz * dt;
            if self.footstep_phase >= 1.0 {
                self.footstep_phase -= self.footstep_phase.floor();
                let side = self.consume_next_foot();
                events.push(ParkourAudioEvent::Footstep {
                    side,
                    speed_ratio: self.flow_ratio(),
                    on_wall,
                });
            }
        }

        let total_speed = self.velocity.length();
        let wind_rush_gain = ((total_speed - self.config.base_run_speed_mps)
            / (self.config.max_flow_speed_mps - self.config.base_run_speed_mps + 4.0).max(1e-4))
        .clamp(0.0, 1.0);

        let slide_scrape_gain = if self.state == ParkourState::SlideUnder {
            (speed / self.config.max_flow_speed_mps).clamp(0.0, 1.0)
        } else {
            0.0
        };

        ParkourAudioCue {
            events,
            wind_rush_gain,
            slide_scrape_gain,
            footstep_cadence_hz,
        }
    }

    /// Computes a canonical FNV-1a 64-bit state digest over all simulation state fields
    /// for 120 Hz bit-exact determinism and rollback verification.
    pub fn state_digest(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix_bytes = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let mix_u8 = |h: &mut u64, v: u8| mix_bytes(h, &[v]);
        let mix_u32 = |h: &mut u64, v: u32| mix_bytes(h, &v.to_le_bytes());
        let mix_u64 = |h: &mut u64, v: u64| mix_bytes(h, &v.to_le_bytes());
        let mix_f32 = |h: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else {
                v.to_bits()
            };
            mix_u32(h, bits);
        };
        let mix_vec3 = |h: &mut u64, v: Vec3| {
            mix_f32(h, v.x);
            mix_f32(h, v.y);
            mix_f32(h, v.z);
        };

        mix_u8(&mut h, self.state.discriminant());
        mix_u64(&mut h, self.tick_count);
        mix_vec3(&mut h, self.position);
        mix_vec3(&mut h, self.velocity);
        mix_f32(&mut h, self.flow_speed_mps);
        mix_u32(&mut h, self.flow_chain_count);
        mix_f32(&mut h, self.state_timer_sec);
        mix_f32(&mut h, self.hard_landing_stun_remaining_sec);
        mix_f32(&mut h, self.last_fall_damage);
        mix_f32(&mut h, self.capsule_height_m);
        mix_f32(&mut h, self.roll_buffer_remaining_sec);
        mix_u8(&mut h, u8::from(self.active_wall.is_some()));
        if let Some(w) = self.active_wall {
            mix_u64(&mut h, w.surface_id);
            mix_vec3(&mut h, w.normal);
            mix_f32(&mut h, w.distance_m);
            mix_vec3(&mut h, w.contact_point);
        }
        mix_u8(&mut h, u8::from(self.last_kicked_wall_id.is_some()));
        if let Some(id) = self.last_kicked_wall_id {
            mix_u64(&mut h, id);
        }
        mix_f32(&mut h, self.same_wall_cooldown_sec);
        mix_u8(&mut h, u8::from(self.active_vault.is_some()));
        if let Some(v) = self.active_vault {
            mix_vec3(&mut h, v.start_pos);
            mix_vec3(&mut h, v.end_pos);
            mix_vec3(&mut h, v.lip_point);
            mix_vec3(&mut h, v.exit_dir);
            mix_f32(&mut h, v.preserved_speed_mps);
            mix_f32(&mut h, v.elapsed_sec);
            mix_f32(&mut h, v.duration_sec);
            mix_u8(&mut h, v.hand_side.discriminant());
        }
        mix_vec3(&mut h, self.roll_forward_dir);
        mix_f32(&mut h, self.roll_preserved_speed_mps);
        mix_vec3(&mut h, self.slide_dir);
        mix_f32(&mut h, self.camera_roll_deg);
        mix_f32(&mut h, self.camera_eye_height_m);
        mix_f32(&mut h, self.camera_fov_kick_deg);
        mix_f32(&mut h, self.landing_bob_m);
        mix_f32(&mut h, self.landing_bob_vel_mps);
        mix_f32(&mut h, self.footstep_phase);
        mix_u8(&mut h, u8::from(self.next_foot_right));
        h
    }
}

fn normalize_xz(v: Vec3, fallback: Vec3) -> Vec3 {
    let flat = Vec3::new(v.x, 0.0, v.z);
    if flat.length_squared() > 1e-8 {
        flat.normalize()
    } else {
        fallback
    }
}

fn wall_tangent(wall_normal: Vec3, forward: Vec3, velocity: Vec3) -> Vec3 {
    let ref_dir = normalize_xz(velocity, forward);
    let projected = ref_dir - wall_normal * ref_dir.dot(wall_normal);
    if projected.length_squared() > 1e-6 {
        projected.normalize()
    } else {
        let fallback = forward - wall_normal * forward.dot(wall_normal);
        if fallback.length_squared() > 1e-6 {
            fallback.normalize()
        } else {
            Vec3::Y.cross(wall_normal).normalize_or_zero()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT_120: f32 = 1.0 / 120.0;

    fn sprint_input() -> ParkourInput {
        ParkourInput {
            look_forward: Vec3::Z,
            move_forward: 1.0,
            move_right: 0.0,
            sprint_held: true,
            ..ParkourInput::default()
        }
    }

    #[test]
    fn flow_momentum_builds_smoothly_and_preserves_across_speed_vault() {
        let mut ctrl = FpParkourController::default();

        // Sprint for 3.0 seconds at 120 Hz: speed should build smoothly from 6.0 -> ~9.8 m/s.
        let mut mid_speed = 0.0;
        let mut last_out = None;
        for step in 0..360 {
            let out = ctrl.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
            if step == 60 {
                mid_speed = out.horizontal_speed_mps;
            }
            last_out = Some(out);
        }
        let pre_vault_out = last_out.expect("at least one tick");
        assert_eq!(ctrl.state, ParkourState::SprintBuild);
        assert!(
            mid_speed >= 6.0 && mid_speed < pre_vault_out.horizontal_speed_mps,
            "expected smooth flow buildup, mid={mid_speed}, final={}",
            pre_vault_out.horizontal_speed_mps
        );
        assert!(
            pre_vault_out.horizontal_speed_mps > 9.4 && pre_vault_out.horizontal_speed_mps <= 9.81,
            "expected near-peak flow speed ~9.8 m/s, got {}",
            pre_vault_out.horizontal_speed_mps
        );
        assert!(pre_vault_out.camera.fov_kick_deg > 9.0);
        assert!(pre_vault_out.audio.wind_rush_gain > 0.3);

        // Encounter a mid-height 1.1 m obstacle and speed-vault it.
        let entry_speed = ctrl.horizontal_speed();
        let mut vault_probe = ParkourSurfaceProbe::flat_ground();
        vault_probe.ledge = Some(LedgeSurface {
            height_m: 1.1,
            depth_m: 0.6,
            lip_point: ctrl.position + Vec3::new(0.0, 1.1, 0.5),
            has_top_clearance: true,
        });
        let mut jump_in = sprint_input();
        jump_in.jump_pressed = true;
        let start_out = ctrl.tick(DT_120, jump_in, vault_probe);
        assert_eq!(start_out.state, ParkourState::LedgeVault);
        assert!(start_out.camera.hand_plant.is_some());
        assert!(
            start_out
                .audio
                .events
                .iter()
                .any(|e| matches!(e, ParkourAudioEvent::VaultWhoosh))
        );

        // Step through the vault until completion.
        let mut completed = false;
        for _ in 0..60 {
            let mut elevated_ground = ParkourSurfaceProbe::flat_ground();
            elevated_ground.ground_y = 1.1;
            let out = ctrl.tick(DT_120, sprint_input(), elevated_ground);
            if out.state == ParkourState::SprintBuild {
                completed = true;
                assert!(
                    (out.horizontal_speed_mps - entry_speed).abs() < 0.05,
                    "speed vault must preserve flow with zero loss: entry={entry_speed}, exit={}",
                    out.horizontal_speed_mps
                );
                assert!(ctrl.position.y >= 1.09);
                break;
            }
        }
        assert!(completed, "vault should complete cleanly into SprintBuild");
        assert_eq!(ctrl.flow_chain_count, 1);
    }

    #[test]
    fn left_right_wallrun_and_alley_wallkick_chain() {
        let mut ctrl = FpParkourController::default();
        // Build up flow speed first.
        for _ in 0..180 {
            ctrl.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
        }
        // Jump into the alley.
        let mut jump_in = sprint_input();
        jump_in.jump_pressed = true;
        ctrl.tick(DT_120, jump_in, ParkourSurfaceProbe::flat_ground());
        assert_eq!(ctrl.state, ParkourState::Airborne);

        // Attach to left wall (normal pointing +X into alley).
        let mut left_probe = ParkourSurfaceProbe::open_air();
        left_probe.left_wall = Some(WallSurface {
            surface_id: 101,
            normal: Vec3::X,
            distance_m: 0.45,
            contact_point: ctrl.position + Vec3::new(-0.45, 1.2, 0.0),
        });
        let mut max_left_roll = 0.0_f32;
        for _ in 0..35 {
            let out = ctrl.tick(DT_120, sprint_input(), left_probe);
            assert_eq!(out.state, ParkourState::WallRunLeft);
            max_left_roll = max_left_roll.max(out.camera.roll_deg);
            assert!(out.camera.hand_plant.is_some());
        }
        assert!(
            max_left_roll > 12.5 && max_left_roll <= 14.05,
            "left wallrun must bank camera toward +14°, got {max_left_roll}"
        );

        // Wall-kick off left wall across the alley.
        let mut kick_in = sprint_input();
        kick_in.jump_pressed = true;
        let kick_out = ctrl.tick(DT_120, kick_in, left_probe);
        assert_eq!(kick_out.state, ParkourState::Airborne);
        assert!(
            kick_out.velocity.x > 5.0,
            "wall-kick must push away along +X"
        );
        assert!(
            kick_out.velocity.y > 6.5,
            "wall-kick must impart upward boost"
        );
        assert!(kick_out.audio.events.iter().any(|e| matches!(
            e,
            ParkourAudioEvent::WallKick {
                side: ParkourSide::Left
            }
        )));

        // Fly a few ticks and catch the opposite right wall (normal pointing -X).
        for _ in 0..8 {
            ctrl.tick(DT_120, sprint_input(), ParkourSurfaceProbe::open_air());
        }
        let mut right_probe = ParkourSurfaceProbe::open_air();
        right_probe.right_wall = Some(WallSurface {
            surface_id: 202,
            normal: Vec3::NEG_X,
            distance_m: 0.45,
            contact_point: ctrl.position + Vec3::new(0.45, 1.2, 0.0),
        });
        let mut min_right_roll = 0.0_f32;
        for _ in 0..45 {
            let out = ctrl.tick(DT_120, sprint_input(), right_probe);
            assert_eq!(out.state, ParkourState::WallRunRight);
            min_right_roll = min_right_roll.min(out.camera.roll_deg);
        }
        assert!(
            (-14.05..-12.5).contains(&min_right_roll),
            "right wallrun must bank camera toward -14°, got {min_right_roll}"
        );

        // Second wall-kick to confirm chaining.
        let kick2 = ctrl.tick(DT_120, kick_in, right_probe);
        assert_eq!(kick2.state, ParkourState::Airborne);
        assert!(kick2.velocity.x < -5.0);
        assert_eq!(ctrl.flow_chain_count, 2);
    }

    #[test]
    fn slide_under_respects_low_clearance_and_decays_momentum() {
        let mut ctrl = FpParkourController::default();
        for _ in 0..240 {
            ctrl.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
        }
        let pre_slide_speed = ctrl.horizontal_speed();

        // Press crouch to initiate slide under a 1.1 m overhead duct.
        let mut low_probe = ParkourSurfaceProbe::flat_ground();
        low_probe.low_clearance_height_m = Some(1.1);
        let mut slide_in = sprint_input();
        slide_in.crouch_pressed = true;
        slide_in.crouch_held = true;
        let start_out = ctrl.tick(DT_120, slide_in, low_probe);
        assert_eq!(start_out.state, ParkourState::SlideUnder);
        assert!(start_out.capsule_height_m < 1.0);
        assert!(start_out.audio.slide_scrape_gain > 0.5);

        // Release crouch while still under the 1.1 m duct: runner MUST remain in SlideUnder.
        let mut released_in = sprint_input();
        released_in.crouch_held = false;
        let mut mid_out = start_out;
        for _ in 0..60 {
            mid_out = ctrl.tick(DT_120, released_in, low_probe);
            assert_eq!(
                mid_out.state,
                ParkourState::SlideUnder,
                "cannot stand up while overhead clearance < standing height"
            );
        }
        assert!(
            mid_out.horizontal_speed_mps < pre_slide_speed - 1.5,
            "slide friction must decay horizontal momentum"
        );

        // Exit duct into open clearance: runner stands up cleanly.
        let clear_out = ctrl.tick(DT_120, released_in, ParkourSurfaceProbe::flat_ground());
        assert_ne!(clear_out.state, ParkourState::SlideUnder);
        assert!((clear_out.capsule_height_m - ctrl.config.standing_height_m).abs() < 1e-4);
    }

    #[test]
    fn timed_roll_landing_absorbs_high_fall_vs_hard_landing_stall() {
        // Scenario A: Timed crouch before high fall impact -> RollLanding, 0 damage, 360° pitch, flow preserved.
        let mut roller = FpParkourController {
            position: Vec3::new(0.0, 5.0, 0.0),
            velocity: Vec3::new(0.0, -11.5, 8.6),
            state: ParkourState::Airborne,
            ..Default::default()
        };

        // Buffer crouch just before impact.
        let mut roll_in = sprint_input();
        roll_in.crouch_pressed = true;
        roll_in.crouch_held = true;
        roller.tick(DT_120, roll_in, ParkourSurfaceProbe::open_air());

        // Touch down at y = 0.0.
        roller.position.y = 0.02;
        let impact_out = roller.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
        assert_eq!(impact_out.state, ParkourState::RollLanding);
        assert_eq!(impact_out.fall_damage, 0.0);
        assert!(
            impact_out.horizontal_speed_mps >= 8.5,
            "roll landing must preserve forward momentum, got {}",
            impact_out.horizontal_speed_mps
        );
        assert!(
            impact_out
                .audio
                .events
                .iter()
                .any(|e| matches!(e, ParkourAudioEvent::RollImpact))
        );

        // Verify full 360° camera pitch roll curve across the roll duration.
        let mut saw_mid_inversion = false;
        let mut peak_pitch = 0.0_f32;
        for _ in 0..80 {
            let out = roller.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
            if out.state == ParkourState::RollLanding {
                if out.camera.pitch_offset_deg > 150.0 && out.camera.pitch_offset_deg < 210.0 {
                    saw_mid_inversion = true;
                }
                peak_pitch = peak_pitch.max(out.camera.pitch_offset_deg);
            } else {
                break;
            }
        }
        assert!(saw_mid_inversion, "roll pitch must pass through ~180°");
        assert!(
            peak_pitch > 330.0,
            "roll pitch must sweep near full 360°, peak={peak_pitch}"
        );
        assert_eq!(roller.state, ParkourState::SprintBuild);
        assert!(roller.horizontal_speed() >= 8.5);

        // Scenario B: Same high fall WITHOUT crouch -> hard-landing stall + fall damage.
        let mut hard = FpParkourController {
            position: Vec3::new(0.0, 0.02, 0.0),
            velocity: Vec3::new(0.0, -11.5, 8.6),
            state: ParkourState::Airborne,
            ..Default::default()
        };
        let hard_out = hard.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
        assert_eq!(hard_out.state, ParkourState::Grounded);
        assert!(
            hard_out.fall_damage > 10.0,
            "unrolled high fall must deal damage"
        );
        assert!(
            hard_out.horizontal_speed_mps <= hard.config.hard_landing_stall_speed_mps + 1e-4,
            "unrolled high fall must stall horizontal speed, got {}",
            hard_out.horizontal_speed_mps
        );
        assert!(hard.hard_landing_stun_remaining_sec > 0.3);
        assert!(
            hard_out
                .audio
                .events
                .iter()
                .any(|e| matches!(e, ParkourAudioEvent::HardLanding { .. }))
        );
    }

    #[test]
    fn coil_jump_grants_leg_tuck_clearance_boost_in_midair() {
        let mut ctrl = FpParkourController::default();
        for _ in 0..120 {
            ctrl.tick(DT_120, sprint_input(), ParkourSurfaceProbe::flat_ground());
        }
        let pre_jump_speed = ctrl.horizontal_speed();

        // Jump upward.
        let mut jump_in = sprint_input();
        jump_in.jump_pressed = true;
        ctrl.tick(DT_120, jump_in, ParkourSurfaceProbe::flat_ground());
        assert_eq!(ctrl.state, ParkourState::Airborne);

        // Hold crouch midair to tuck legs into CoilJump.
        let mut coil_in = sprint_input();
        coil_in.crouch_held = true;
        let coil_out = ctrl.tick(DT_120, coil_in, ParkourSurfaceProbe::open_air());
        assert_eq!(coil_out.state, ParkourState::CoilJump);
        assert!(
            (coil_out.foot_clearance_boost_m - 0.35).abs() < 1e-5,
            "coil jump must grant +0.35 m clearance, got {}",
            coil_out.foot_clearance_boost_m
        );
        assert!(
            (coil_out.horizontal_speed_mps - pre_jump_speed).abs() < 0.2,
            "coil jump must preserve horizontal momentum"
        );
        assert!(
            coil_out
                .audio
                .events
                .iter()
                .any(|e| matches!(e, ParkourAudioEvent::CoilTuck))
        );

        // Releasing crouch untucks legs back to Airborne with 0.0 extra clearance.
        let untuck_out = ctrl.tick(DT_120, sprint_input(), ParkourSurfaceProbe::open_air());
        assert_eq!(untuck_out.state, ParkourState::Airborne);
        assert_eq!(untuck_out.foot_clearance_boost_m, 0.0);
    }

    #[test]
    fn determinism_at_120hz_produces_bit_exact_state_digest() {
        let run_course = || {
            let mut ctrl = FpParkourController::default();
            let mut digests = Vec::with_capacity(240);

            for tick in 0..240_u32 {
                let mut input = sprint_input();
                let mut probe = ParkourSurfaceProbe::flat_ground();

                match tick {
                    0..=79 => {}
                    80 => {
                        input.jump_pressed = true;
                    }
                    81..=115 => {
                        probe = ParkourSurfaceProbe::open_air();
                        probe.left_wall = Some(WallSurface {
                            surface_id: 77,
                            normal: Vec3::X,
                            distance_m: 0.4,
                            contact_point: ctrl.position + Vec3::new(-0.4, 1.1, 0.0),
                        });
                        if tick == 115 {
                            input.jump_pressed = true;
                        }
                    }
                    116..=150 => {
                        probe = ParkourSurfaceProbe::open_air();
                        input.crouch_held = tick < 135;
                        if tick == 145 {
                            input.crouch_pressed = true;
                        }
                    }
                    _ => {
                        probe = ParkourSurfaceProbe::flat_ground();
                    }
                }

                ctrl.tick(DT_120, input, probe);
                digests.push(ctrl.state_digest());
            }
            (ctrl.state_digest(), digests)
        };

        let (final_a, trace_a) = run_course();
        let (final_b, trace_b) = run_course();
        assert_eq!(final_a, final_b);
        assert_eq!(trace_a, trace_b);
        // Ensure digest actually evolves across ticks.
        assert_ne!(trace_a[0], final_a);
    }
}
