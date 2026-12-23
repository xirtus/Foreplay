//! `openkumite`-Class 3D Fighting Engine (`Fighter3dState`, `MoveFrameSpec`,
//! `AttackHeight`, `SidestepDirection8`, `ThrowBreakKind`, `ArenaBounds3d`,
//! `resolve_exchange`).
//!
//! Clean-room `MPL-2.0` Rust implementation running deterministic `60 Hz`
//! 3D fighting mechanics with:
//! - Full 6-height attack/guard matrix (`High`, `Mid`, `Low`, `SpecialMid`,
//!   `Unblockable`, `Throw`) with `StandingGuard`, `CrouchingGuard`, and
//!   `Sidestep3d` lateral evasion + 3D facing-axis realignment.
//! - Exact frame-data advantage calculation (`defender_stun - attacker_remaining_recovery`)
//!   including meaty active-frame offsets, `-15` block launch-punish math, and
//!   counter-hit `+4` stun bonus + crumple launch.
//! - Throw & throw-tech windows (`One`, `Two`, `OnePlusTwo`) over `14..=20` frames.
//! - Multi-hit aerial juggle proration (`100% -> 70% -> 50% -> ... -> min 15%`) and
//!   arena wall-carry transitioning into `WallSplat` bonus combo state.
//! - Bit-exact rollback snapshots and `FeelSpecKnob` exports.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_ecs::prelude::Component;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical simulation rate for 3D fighter frame data (`60 Hz`).
pub const FIGHTER3D_TICK_HZ: u16 = 60;
/// Minimum valid throw-tech break window (`14` frames at `60 Hz`).
pub const MIN_THROW_BREAK_WINDOW_FRAMES: u16 = 14;
/// Maximum valid throw-tech break window (`20` frames at `60 Hz`).
pub const MAX_THROW_BREAK_WINDOW_FRAMES: u16 = 20;
/// Default throw-tech break window (`18` frames at `60 Hz`).
pub const DEFAULT_THROW_BREAK_WINDOW_FRAMES: u16 = 18;
/// Default counter-hit bonus stun frames (`+4`).
pub const DEFAULT_COUNTER_HIT_BONUS_FRAMES: u16 = 4;
/// Minimum aerial juggle damage scaling floor (`15%`).
pub const MIN_JUGGLE_DAMAGE_SCALE: f64 = 0.15;

/// Errors returned by 3D fighter state operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Fighter3dError {
    #[error("fighter `{0}` is not in an active throw-tech window")]
    NotInThrowTechWindow(u64),
    #[error("throw-tech input already locked out after an incorrect break attempt")]
    ThrowTechLockedOut,
    #[error("fighter `{0}` cannot start an action while in `{1}`")]
    ActionUnavailable(u64, &'static str),
}

/// 3D fighter attack height / defense interaction class.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AttackHeight {
    /// Blocked by `StandingGuard`; ducked/crushed by `CrouchingGuard`.
    #[default]
    High,
    /// Blocked by `StandingGuard`; beats/hits `CrouchingGuard`.
    Mid,
    /// Beats/hits `StandingGuard`; blocked by `CrouchingGuard`.
    Low,
    /// Blocked by both `StandingGuard` and `CrouchingGuard`.
    SpecialMid,
    /// Ignores both `StandingGuard` and `CrouchingGuard` (evadable via lateral `Sidestep3d` if non-homing).
    Unblockable,
    /// Beats `StandingGuard`; ducked/crushed by `CrouchingGuard`; enters throw-tech window on connect.
    Throw,
}

/// Throw-break input type (`1`, `2`, or `1+2` command throw break).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ThrowBreakKind {
    #[default]
    One,
    Two,
    OnePlusTwo,
}

/// Lateral 3D plane relative to the attacker-defender line (`forward × up`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SidestepPlane {
    /// Step toward the screen foreground (`forward × +Y`).
    #[default]
    Foreground,
    /// Step toward the screen background (`-(forward × +Y)`).
    Background,
}

/// 8-way 3D sidestep / sidewalk / micro-step direction relative to current facing axis.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SidestepDirection8 {
    #[default]
    Foreground,
    Background,
    Forward,
    Backward,
    ForwardForeground,
    ForwardBackground,
    BackwardForeground,
    BackwardBackground,
}

impl SidestepDirection8 {
    /// Maps a [`SidestepPlane`] to a pure lateral step direction.
    pub const fn from_plane(plane: SidestepPlane) -> Self {
        match plane {
            SidestepPlane::Foreground => Self::Foreground,
            SidestepPlane::Background => Self::Background,
        }
    }

    /// Returns `true` if this direction has lateral foreground/background movement capable of
    /// evading linear (`!is_homing`) attacks.
    pub const fn is_lateral(self) -> bool {
        !matches!(self, Self::Forward | Self::Backward)
    }

    /// Returns normalized local `(forward_component, foreground_component)` axes.
    pub fn local_axes(self) -> (f32, f32) {
        const DIAG: f32 = std::f32::consts::FRAC_1_SQRT_2;
        match self {
            Self::Foreground => (0.0, 1.0),
            Self::Background => (0.0, -1.0),
            Self::Forward => (1.0, 0.0),
            Self::Backward => (-1.0, 0.0),
            Self::ForwardForeground => (DIAG, DIAG),
            Self::ForwardBackground => (DIAG, -DIAG),
            Self::BackwardForeground => (-DIAG, DIAG),
            Self::BackwardBackground => (-DIAG, -DIAG),
        }
    }
}

/// Guard posture active when blocking an incoming strike.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum GuardPosture {
    #[default]
    Standing,
    Crouching,
}

/// Configuration for `Sidestep3d` timing and speed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SidestepConfig {
    pub duration_frames: u16,
    pub evade_start_frame: u16,
    pub evade_end_frame: u16,
    pub step_speed_mps: f32,
}

impl Default for SidestepConfig {
    fn default() -> Self {
        Self {
            duration_frames: 18,
            evade_start_frame: 2,
            evade_end_frame: 13,
            step_speed_mps: 4.8,
        }
    }
}

/// Multi-hit aerial juggle proration schedule (`100% -> 70% -> 50% -> ... -> min 15%`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JuggleScalingConfig {
    /// Per-hit scaling multipliers indexed by combo hit count (`0` = initial launch/hit).
    pub hit_scales: Vec<f64>,
    /// Minimum damage floor applied once `hit_scales` is exhausted.
    pub min_scale: f64,
}

impl Default for JuggleScalingConfig {
    fn default() -> Self {
        Self {
            hit_scales: vec![1.0, 0.70, 0.50, 0.40, 0.30, 0.20],
            min_scale: MIN_JUGGLE_DAMAGE_SCALE,
        }
    }
}

impl JuggleScalingConfig {
    /// Returns the damage multiplier for `juggle_hit_index` (`0` = 100%, `1` = 70%, `2` = 50%, ..., min `15%`).
    pub fn scale_for_hit(&self, juggle_hit_index: u16) -> f64 {
        let floor = if self.min_scale.is_finite() {
            self.min_scale.clamp(0.01, 1.0)
        } else {
            MIN_JUGGLE_DAMAGE_SCALE
        };
        let raw = self
            .hit_scales
            .get(usize::from(juggle_hit_index))
            .copied()
            .unwrap_or(floor);
        if raw.is_finite() {
            raw.clamp(floor, 1.0)
        } else {
            floor
        }
    }
}

/// Computes canonical aerial juggle proration (`100% -> 70% -> 50% -> 40% -> 30% -> 20% -> min 15%`).
pub fn juggle_damage_scale(juggle_hit_index: u16) -> f64 {
    JuggleScalingConfig::default().scale_for_hit(juggle_hit_index)
}

/// 3D stage boundary geometry for pushback clamping and `WallSplat` detection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ArenaBounds3d {
    /// Axis-aligned rectangular stage bounded by `[-half_x, half_x] × [-half_z, half_z]`.
    Rectangle { half_x: f32, half_z: f32 },
    /// Radial / octagonal stage bounded by `radius` in XZ meters.
    Octagon { radius: f32 },
}

impl Default for ArenaBounds3d {
    fn default() -> Self {
        Self::Octagon { radius: 8.5 }
    }
}

/// Outcome of clamping a position against [`ArenaBounds3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallContact {
    pub contacted: bool,
    /// Inward unit normal `(nx, nz)` pointing back into the stage from the wall.
    pub inward_normal_xz: [f32; 2],
}

impl ArenaBounds3d {
    /// Clamps `position` inside the stage walls and returns whether a wall impact occurred,
    /// together with the inward wall normal `(nx, nz)`.
    pub fn clamp_and_detect_wall(&self, position: &mut [f32; 3]) -> WallContact {
        match *self {
            Self::Rectangle { half_x, half_z } => {
                let hx = half_x.max(0.5);
                let hz = half_z.max(0.5);
                let mut nx = 0.0_f32;
                let mut nz = 0.0_f32;
                let mut hit = false;

                if position[0] >= hx {
                    position[0] = hx;
                    nx -= 1.0;
                    hit = true;
                } else if position[0] <= -hx {
                    position[0] = -hx;
                    nx += 1.0;
                    hit = true;
                }

                if position[2] >= hz {
                    position[2] = hz;
                    nz -= 1.0;
                    hit = true;
                } else if position[2] <= -hz {
                    position[2] = -hz;
                    nz += 1.0;
                    hit = true;
                }

                let norm = normalize_xz_or([nx, nz], [1.0, 0.0]);
                WallContact {
                    contacted: hit,
                    inward_normal_xz: if hit { norm } else { [0.0, 0.0] },
                }
            }
            Self::Octagon { radius } => {
                let r = radius.max(0.5);
                // Exact 8-plane regular octagon boundary: |x|<=r, |z|<=r, |x+z|<=r*sqrt(2), |x-z|<=r*sqrt(2).
                let diag_limit = r * std::f32::consts::SQRT_2;
                let mut x = position[0];
                let mut z = position[2];
                let mut hit = false;
                let mut norm_accum = [0.0_f32, 0.0_f32];

                if x > r {
                    x = r;
                    hit = true;
                    norm_accum[0] -= 1.0;
                } else if x < -r {
                    x = -r;
                    hit = true;
                    norm_accum[0] += 1.0;
                }

                if z > r {
                    z = r;
                    hit = true;
                    norm_accum[1] -= 1.0;
                } else if z < -r {
                    z = -r;
                    hit = true;
                    norm_accum[1] += 1.0;
                }

                let sum = x + z;
                if sum > diag_limit {
                    let excess = (sum - diag_limit) * 0.5;
                    x -= excess;
                    z -= excess;
                    hit = true;
                    norm_accum[0] -= std::f32::consts::FRAC_1_SQRT_2;
                    norm_accum[1] -= std::f32::consts::FRAC_1_SQRT_2;
                } else if sum < -diag_limit {
                    let excess = (sum + diag_limit) * 0.5;
                    x -= excess;
                    z -= excess;
                    hit = true;
                    norm_accum[0] += std::f32::consts::FRAC_1_SQRT_2;
                    norm_accum[1] += std::f32::consts::FRAC_1_SQRT_2;
                }

                let diff = x - z;
                if diff > diag_limit {
                    let excess = (diff - diag_limit) * 0.5;
                    x -= excess;
                    z += excess;
                    hit = true;
                    norm_accum[0] -= std::f32::consts::FRAC_1_SQRT_2;
                    norm_accum[1] += std::f32::consts::FRAC_1_SQRT_2;
                } else if diff < -diag_limit {
                    let excess = (diff + diag_limit) * 0.5;
                    x -= excess;
                    z += excess;
                    hit = true;
                    norm_accum[0] += std::f32::consts::FRAC_1_SQRT_2;
                    norm_accum[1] -= std::f32::consts::FRAC_1_SQRT_2;
                }

                position[0] = x;
                position[2] = z;
                let inward = if hit {
                    normalize_xz_or(norm_accum, normalize_xz_or([-x, -z], [1.0, 0.0]))
                } else {
                    [0.0, 0.0]
                };
                WallContact {
                    contacted: hit,
                    inward_normal_xz: inward,
                }
            }
        }
    }
}

fn default_counter_hit_bonus() -> u16 {
    DEFAULT_COUNTER_HIT_BONUS_FRAMES
}

fn default_break_window() -> u16 {
    DEFAULT_THROW_BREAK_WINDOW_FRAMES
}

fn default_reach_m() -> f32 {
    2.5
}

/// Complete `60 Hz` frame-data specification for a 3D fighter move.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoveFrameSpec {
    pub id: String,
    #[serde(default)]
    pub input_notation: String,
    pub height: AttackHeight,
    pub startup_frames: u16,
    pub active_frames: u16,
    pub recovery_frames: u16,
    pub hitstun_frames: u16,
    pub blockstun_frames: u16,
    #[serde(default = "default_counter_hit_bonus")]
    pub counter_hit_bonus_frames: u16,
    #[serde(default)]
    pub counter_hit_crumple_launch: bool,
    #[serde(default)]
    pub launches_on_normal_hit: bool,
    pub damage: f64,
    #[serde(default)]
    pub chip_damage: f64,
    #[serde(default)]
    pub is_homing: bool,
    #[serde(default = "default_reach_m")]
    pub reach_m: f32,
    #[serde(default)]
    pub pushback_distance: f32,
    #[serde(default)]
    pub block_pushback_distance: f32,
    #[serde(default)]
    pub wall_carry_distance: f32,
    #[serde(default)]
    pub causes_wall_splat: bool,
    #[serde(default)]
    pub wall_splat_frames: u16,
    #[serde(default)]
    pub launch_vertical_velocity: f32,
    #[serde(default)]
    pub throw_break: Option<ThrowBreakKind>,
    #[serde(default = "default_break_window")]
    pub break_window_frames: u16,
    #[serde(default)]
    pub hitstop_frames: u16,
}

impl Default for MoveFrameSpec {
    fn default() -> Self {
        Self {
            id: "jab_1".to_string(),
            input_notation: "1".to_string(),
            height: AttackHeight::High,
            startup_frames: 10,
            active_frames: 2,
            recovery_frames: 12,
            hitstun_frames: 21,
            blockstun_frames: 14,
            counter_hit_bonus_frames: DEFAULT_COUNTER_HIT_BONUS_FRAMES,
            counter_hit_crumple_launch: false,
            launches_on_normal_hit: false,
            damage: 5.0,
            chip_damage: 0.0,
            is_homing: false,
            reach_m: default_reach_m(),
            pushback_distance: 0.35,
            block_pushback_distance: 0.25,
            wall_carry_distance: 0.0,
            causes_wall_splat: false,
            wall_splat_frames: 26,
            launch_vertical_velocity: 0.0,
            throw_break: None,
            break_window_frames: DEFAULT_THROW_BREAK_WINDOW_FRAMES,
            hitstop_frames: 4,
        }
    }
}

impl MoveFrameSpec {
    /// Total frames from startup through recovery.
    pub fn total_frames(&self) -> u16 {
        self.startup_frames
            .saturating_add(self.active_frames)
            .saturating_add(self.recovery_frames)
    }

    /// Attacker frames remaining after connecting at `active_hit_offset` (`0` = first active frame).
    pub fn attacker_remaining_recovery(&self, active_hit_offset: u16) -> u16 {
        let clamped_offset = if self.active_frames == 0 {
            0
        } else {
            active_hit_offset.min(self.active_frames - 1)
        };
        let remaining_active = self
            .active_frames
            .saturating_sub(1)
            .saturating_sub(clamped_offset);
        remaining_active.saturating_add(self.recovery_frames)
    }

    /// Exact block frame advantage (`blockstun_frames - attacker_remaining_recovery`).
    pub fn block_advantage(&self, active_hit_offset: u16) -> i32 {
        i32::from(self.blockstun_frames)
            - i32::from(self.attacker_remaining_recovery(active_hit_offset))
    }

    /// Exact hit frame advantage (`effective_hitstun - attacker_remaining_recovery`).
    pub fn hit_advantage(&self, active_hit_offset: u16, counter_hit: bool) -> i32 {
        let bonus = if counter_hit {
            self.counter_hit_bonus_frames
        } else {
            0
        };
        let stun = self.hitstun_frames.saturating_add(bonus);
        i32::from(stun) - i32::from(self.attacker_remaining_recovery(active_hit_offset))
    }

    /// Clamps the throw-tech break window to the canonical `14..=20` frames at `60 Hz`.
    pub fn effective_break_window_frames(&self) -> u16 {
        let raw = if self.break_window_frames == 0 {
            DEFAULT_THROW_BREAK_WINDOW_FRAMES
        } else {
            self.break_window_frames
        };
        raw.clamp(MIN_THROW_BREAK_WINDOW_FRAMES, MAX_THROW_BREAK_WINDOW_FRAMES)
    }
}

/// Active state machine posture/action of a [`Fighter3dState`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Fighter3dAction {
    #[default]
    Idle,
    StandingGuard,
    CrouchingGuard,
    Sidestep3d {
        direction: SidestepDirection8,
        elapsed_frames: u16,
        duration_frames: u16,
        evade_start_frame: u16,
        evade_end_frame: u16,
        step_speed_mps: f32,
    },
    Attacking {
        spec: MoveFrameSpec,
        elapsed_frames: u16,
        hit_resolved: bool,
    },
    Hitstun {
        remaining_frames: u16,
        counter_hit: bool,
        crumple_launch: bool,
    },
    Blockstun {
        remaining_frames: u16,
    },
    AirborneJuggle {
        hits_taken: u16,
        remaining_frames: u16,
    },
    WallSplat {
        remaining_frames: u16,
        wall_normal_xz: [f32; 2],
        bonus_hits_remaining: u16,
    },
    ThrowTechWindow {
        attacker_id: u64,
        expected_break: ThrowBreakKind,
        elapsed_frames: u16,
        break_window_frames: u16,
        throw_damage: f64,
        pushback_distance: f32,
        tech_locked_out: bool,
    },
    ThrowLock {
        remaining_frames: u16,
    },
    Knockdown {
        remaining_frames: u16,
    },
}

impl Fighter3dAction {
    /// Human-readable variant tag used in error messages.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::StandingGuard => "StandingGuard",
            Self::CrouchingGuard => "CrouchingGuard",
            Self::Sidestep3d { .. } => "Sidestep3d",
            Self::Attacking { .. } => "Attacking",
            Self::Hitstun { .. } => "Hitstun",
            Self::Blockstun { .. } => "Blockstun",
            Self::AirborneJuggle { .. } => "AirborneJuggle",
            Self::WallSplat { .. } => "WallSplat",
            Self::ThrowTechWindow { .. } => "ThrowTechWindow",
            Self::ThrowLock { .. } => "ThrowLock",
            Self::Knockdown { .. } => "Knockdown",
        }
    }

    /// Returns `true` when the fighter is in a lateral `Sidestep3d` evasion window.
    pub fn is_evading_linear_attack(&self) -> bool {
        match self {
            Self::Sidestep3d {
                direction,
                elapsed_frames,
                evade_start_frame,
                evade_end_frame,
                ..
            } => {
                direction.is_lateral()
                    && *elapsed_frames >= *evade_start_frame
                    && *elapsed_frames < *evade_end_frame
            }
            _ => false,
        }
    }
}

/// Tunable 3D fighting engine configuration with `FeelSpecKnob` export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fighter3dConfig {
    pub gravity_mps2: f32,
    pub sidestep: SidestepConfig,
    pub juggle_scaling: JuggleScalingConfig,
    pub default_wall_splat_frames: u16,
    pub wall_combo_bonus_multiplier: f64,
    pub wall_combo_max_hits: u16,
    pub default_knockdown_frames: u16,
    pub chip_can_ko: bool,
}

impl Default for Fighter3dConfig {
    fn default() -> Self {
        Self {
            gravity_mps2: -22.0,
            sidestep: SidestepConfig::default(),
            juggle_scaling: JuggleScalingConfig::default(),
            default_wall_splat_frames: 26,
            wall_combo_bonus_multiplier: 1.0,
            wall_combo_max_hits: 3,
            default_knockdown_frames: 36,
            chip_can_ko: false,
        }
    }
}

impl Fighter3dConfig {
    /// Exports key 3D fighter feel parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.sidestep_duration_frames"),
                intent: "Total 60Hz frames for an 8-way 3D sidestep".to_string(),
                unit: "frames".to_string(),
                min: 8.0,
                max: 36.0,
                default_value: f64::from(self.sidestep.duration_frames),
            },
            FeelSpecKnob {
                key: format!("{prefix}.sidestep_speed_mps"),
                intent: "Lateral speed during a 3D sidestep".to_string(),
                unit: "m/s".to_string(),
                min: 1.5,
                max: 10.0,
                default_value: f64::from(self.sidestep.step_speed_mps),
            },
            FeelSpecKnob {
                key: format!("{prefix}.min_juggle_scale"),
                intent: "Minimum damage scaling floor in long aerial juggles".to_string(),
                unit: "ratio".to_string(),
                min: 0.05,
                max: 0.50,
                default_value: self.juggle_scaling.min_scale,
            },
            FeelSpecKnob {
                key: format!("{prefix}.wall_splat_frames"),
                intent: "Wall-splat stun window duration before knockdown".to_string(),
                unit: "frames".to_string(),
                min: 12.0,
                max: 45.0,
                default_value: f64::from(self.default_wall_splat_frames),
            },
        ]
    }
}

/// Bit-exact serializable snapshot for deterministic `openkumite` rollback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fighter3dSnapshot {
    pub fighter_id: u64,
    pub frame: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub facing_xz: [f32; 2],
    pub health: f64,
    pub max_health: f64,
    pub combo_hits: u16,
    pub hitstop_remaining: u16,
    pub action: Fighter3dAction,
}

/// Per-fighter deterministic `60 Hz` 3D fighting state component.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fighter3dState {
    pub fighter_id: u64,
    pub frame: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    /// Unit horizontal facing direction `(fx, fz)` on the XZ plane toward the opponent.
    pub facing_xz: [f32; 2],
    pub health: f64,
    pub max_health: f64,
    /// Number of hits taken in the current active combo/juggle/wall-splat chain.
    pub combo_hits: u16,
    pub hitstop_remaining: u16,
    pub action: Fighter3dAction,
    pub config: Fighter3dConfig,
}

impl Default for Fighter3dState {
    fn default() -> Self {
        Self::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0)
    }
}

impl Fighter3dState {
    /// Creates a new fighter at `position` facing `facing_xz` with `max_health`.
    pub fn new(fighter_id: u64, position: [f32; 3], facing_xz: [f32; 2], max_health: f64) -> Self {
        let clamped_max = if max_health.is_finite() && max_health > 0.0 {
            max_health
        } else {
            175.0
        };
        Self {
            fighter_id,
            frame: 0,
            position,
            velocity: [0.0, 0.0, 0.0],
            facing_xz: normalize_xz_or(facing_xz, [1.0, 0.0]),
            health: clamped_max,
            max_health: clamped_max,
            combo_hits: 0,
            hitstop_remaining: 0,
            action: Fighter3dAction::Idle,
            config: Fighter3dConfig::default(),
        }
    }

    /// Realigns `facing_xz` directly toward `opponent_pos` on the XZ plane.
    pub fn realign_facing_toward(&mut self, opponent_pos: [f32; 3]) {
        let dx = opponent_pos[0] - self.position[0];
        let dz = opponent_pos[2] - self.position[2];
        self.facing_xz = normalize_xz_or([dx, dz], self.facing_xz);
    }

    /// Sets a neutral/guard posture (`Idle`, `StandingGuard`, `CrouchingGuard`) when free.
    pub fn set_guard(&mut self, guard: Option<GuardPosture>) -> Result<(), Fighter3dError> {
        match self.action {
            Fighter3dAction::Idle
            | Fighter3dAction::StandingGuard
            | Fighter3dAction::CrouchingGuard => {
                self.action = match guard {
                    None => Fighter3dAction::Idle,
                    Some(GuardPosture::Standing) => Fighter3dAction::StandingGuard,
                    Some(GuardPosture::Crouching) => Fighter3dAction::CrouchingGuard,
                };
                self.combo_hits = 0;
                Ok(())
            }
            _ => Err(Fighter3dError::ActionUnavailable(
                self.fighter_id,
                self.action.label(),
            )),
        }
    }

    /// Starts an 8-way [`SidestepDirection8`] 3D lateral step / sidewalk.
    pub fn start_sidestep(&mut self, direction: SidestepDirection8) -> Result<(), Fighter3dError> {
        match self.action {
            Fighter3dAction::Idle
            | Fighter3dAction::StandingGuard
            | Fighter3dAction::CrouchingGuard => {
                let cfg = self.config.sidestep;
                self.action = Fighter3dAction::Sidestep3d {
                    direction,
                    elapsed_frames: 0,
                    duration_frames: cfg.duration_frames.max(1),
                    evade_start_frame: cfg.evade_start_frame,
                    evade_end_frame: cfg.evade_end_frame,
                    step_speed_mps: cfg.step_speed_mps,
                };
                self.combo_hits = 0;
                Ok(())
            }
            _ => Err(Fighter3dError::ActionUnavailable(
                self.fighter_id,
                self.action.label(),
            )),
        }
    }

    /// Begins executing `spec` from neutral or guard states.
    pub fn start_attack(&mut self, spec: MoveFrameSpec) -> Result<(), Fighter3dError> {
        match self.action {
            Fighter3dAction::Idle
            | Fighter3dAction::StandingGuard
            | Fighter3dAction::CrouchingGuard => {
                self.action = Fighter3dAction::Attacking {
                    spec,
                    elapsed_frames: 0,
                    hit_resolved: false,
                };
                self.combo_hits = 0;
                Ok(())
            }
            _ => Err(Fighter3dError::ActionUnavailable(
                self.fighter_id,
                self.action.label(),
            )),
        }
    }

    /// Attempts to tech/break an active throw during `ThrowTechWindow`.
    ///
    /// Returns `Ok(true)` if the break matches (`One`, `Two`, or `OnePlusTwo`) and resets the
    /// defender cleanly to `Idle`, or `Ok(false)` on a wrong button (locking out further tech attempts).
    pub fn try_throw_tech(&mut self, break_input: ThrowBreakKind) -> Result<bool, Fighter3dError> {
        match &mut self.action {
            Fighter3dAction::ThrowTechWindow {
                expected_break,
                elapsed_frames,
                break_window_frames,
                pushback_distance,
                tech_locked_out,
                ..
            } => {
                if *tech_locked_out {
                    return Err(Fighter3dError::ThrowTechLockedOut);
                }
                if *elapsed_frames <= *break_window_frames && break_input == *expected_break {
                    let push = (*pushback_distance).max(0.6);
                    self.position[0] -= self.facing_xz[0] * push;
                    self.position[2] -= self.facing_xz[1] * push;
                    self.action = Fighter3dAction::Idle;
                    self.combo_hits = 0;
                    Ok(true)
                } else {
                    *tech_locked_out = true;
                    Ok(false)
                }
            }
            _ => Err(Fighter3dError::NotInThrowTechWindow(self.fighter_id)),
        }
    }

    /// Advances this fighter by one deterministic `60 Hz` frame (`1/60 s`).
    ///
    /// When `opponent_pos` is provided, neutral postures and completed `Sidestep3d` actions
    /// automatically realign the 3D facing axis toward the opponent.
    pub fn step_frame(&mut self, opponent_pos: Option<[f32; 3]>, arena: Option<&ArenaBounds3d>) {
        self.frame = self.frame.saturating_add(1);
        if self.hitstop_remaining > 0 {
            self.hitstop_remaining -= 1;
            return;
        }

        const DT: f32 = 1.0 / (FIGHTER3D_TICK_HZ as f32);

        // Snapshot action update cleanly.
        let mut next_action: Option<Fighter3dAction> = None;
        let mut realign_now = false;

        match &mut self.action {
            Fighter3dAction::Idle
            | Fighter3dAction::StandingGuard
            | Fighter3dAction::CrouchingGuard => {
                self.combo_hits = 0;
                realign_now = true;
            }
            Fighter3dAction::Sidestep3d {
                direction,
                elapsed_frames,
                duration_frames,
                step_speed_mps,
                ..
            } => {
                let (fwd_axis, fg_axis) = direction.local_axes();
                let fx = self.facing_xz[0];
                let fz = self.facing_xz[1];
                // Right-handed Y-up foreground tangent: forward × +Y = (-fz, fx).
                let rx = -fz;
                let rz = fx;
                let dir_x = fx * fwd_axis + rx * fg_axis;
                let dir_z = fz * fwd_axis + rz * fg_axis;
                let step = (*step_speed_mps).max(0.0) * DT;
                self.position[0] += dir_x * step;
                self.position[2] += dir_z * step;
                if let Some(bounds) = arena {
                    bounds.clamp_and_detect_wall(&mut self.position);
                }

                *elapsed_frames = elapsed_frames.saturating_add(1);
                if *elapsed_frames >= *duration_frames {
                    next_action = Some(Fighter3dAction::Idle);
                    realign_now = true;
                }
            }
            Fighter3dAction::Attacking {
                spec,
                elapsed_frames,
                ..
            } => {
                *elapsed_frames = elapsed_frames.saturating_add(1);
                if spec.is_homing {
                    realign_now = true;
                }
                if *elapsed_frames >= spec.total_frames() {
                    next_action = Some(Fighter3dAction::Idle);
                    realign_now = true;
                }
            }
            Fighter3dAction::Hitstun {
                remaining_frames, ..
            }
            | Fighter3dAction::Blockstun { remaining_frames }
            | Fighter3dAction::ThrowLock { remaining_frames } => {
                if *remaining_frames <= 1 {
                    next_action = Some(Fighter3dAction::Idle);
                    self.combo_hits = 0;
                } else {
                    *remaining_frames -= 1;
                }
            }
            Fighter3dAction::AirborneJuggle {
                remaining_frames, ..
            } => {
                self.velocity[1] += self.config.gravity_mps2 * DT;
                self.position[1] += self.velocity[1] * DT;

                if self.position[1] <= 0.0 || *remaining_frames <= 1 {
                    self.position[1] = 0.0;
                    self.velocity = [0.0, 0.0, 0.0];
                    next_action = Some(Fighter3dAction::Knockdown {
                        remaining_frames: self.config.default_knockdown_frames,
                    });
                } else {
                    *remaining_frames -= 1;
                }
            }
            Fighter3dAction::WallSplat {
                remaining_frames, ..
            } => {
                if *remaining_frames <= 1 {
                    self.position[1] = 0.0;
                    self.velocity = [0.0, 0.0, 0.0];
                    next_action = Some(Fighter3dAction::Knockdown {
                        remaining_frames: self.config.default_knockdown_frames,
                    });
                } else {
                    *remaining_frames -= 1;
                }
            }
            Fighter3dAction::ThrowTechWindow {
                elapsed_frames,
                break_window_frames,
                throw_damage,
                pushback_distance,
                ..
            } => {
                *elapsed_frames = elapsed_frames.saturating_add(1);
                if *elapsed_frames > *break_window_frames {
                    // Break window missed -> throw completes with full damage & knockdown.
                    let dmg = if throw_damage.is_finite() && *throw_damage > 0.0 {
                        *throw_damage
                    } else {
                        0.0
                    };
                    self.health = (self.health - dmg).max(0.0);
                    let push = (*pushback_distance).max(0.8);
                    self.position[0] -= self.facing_xz[0] * push;
                    self.position[2] -= self.facing_xz[1] * push;
                    if let Some(bounds) = arena {
                        bounds.clamp_and_detect_wall(&mut self.position);
                    }
                    next_action = Some(Fighter3dAction::Knockdown {
                        remaining_frames: self.config.default_knockdown_frames,
                    });
                }
            }
            Fighter3dAction::Knockdown { remaining_frames } => {
                if *remaining_frames <= 1 {
                    next_action = Some(Fighter3dAction::Idle);
                    self.combo_hits = 0;
                } else {
                    *remaining_frames -= 1;
                }
            }
        }

        if let Some(updated) = next_action {
            self.action = updated;
        }
        if realign_now && let Some(pos) = opponent_pos {
            self.realign_facing_toward(pos);
        }
    }

    /// Captures a bit-exact rollback snapshot.
    pub fn snapshot(&self) -> Fighter3dSnapshot {
        Fighter3dSnapshot {
            fighter_id: self.fighter_id,
            frame: self.frame,
            position: self.position,
            velocity: self.velocity,
            facing_xz: self.facing_xz,
            health: self.health,
            max_health: self.max_health,
            combo_hits: self.combo_hits,
            hitstop_remaining: self.hitstop_remaining,
            action: self.action.clone(),
        }
    }

    /// Restores a bit-exact rollback snapshot.
    pub fn restore(&mut self, snap: Fighter3dSnapshot) {
        self.fighter_id = snap.fighter_id;
        self.frame = snap.frame;
        self.position = snap.position;
        self.velocity = snap.velocity;
        self.facing_xz = snap.facing_xz;
        self.health = snap.health;
        self.max_health = snap.max_health;
        self.combo_hits = snap.combo_hits;
        self.hitstop_remaining = snap.hitstop_remaining;
        self.action = snap.action;
    }

    /// Deterministic 64-bit FNV-1a checksum for rollback synctest parity verification.
    pub fn checksum(&self) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        let mix_u64 = |h: &mut u64, v: u64| {
            for b in v.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix_u64(&mut hash, self.fighter_id);
        mix_u64(&mut hash, self.frame);
        for &c in &self.position {
            mix_u64(&mut hash, u64::from(c.to_bits()));
        }
        for &c in &self.velocity {
            mix_u64(&mut hash, u64::from(c.to_bits()));
        }
        for &c in &self.facing_xz {
            mix_u64(&mut hash, u64::from(c.to_bits()));
        }
        mix_u64(&mut hash, self.health.to_bits());
        mix_u64(&mut hash, u64::from(self.combo_hits));
        mix_u64(&mut hash, u64::from(self.hitstop_remaining));
        let action_tag: u64 = match &self.action {
            Fighter3dAction::Idle => 1,
            Fighter3dAction::StandingGuard => 2,
            Fighter3dAction::CrouchingGuard => 3,
            Fighter3dAction::Sidestep3d { .. } => 4,
            Fighter3dAction::Attacking { .. } => 5,
            Fighter3dAction::Hitstun { .. } => 6,
            Fighter3dAction::Blockstun { .. } => 7,
            Fighter3dAction::AirborneJuggle { .. } => 8,
            Fighter3dAction::WallSplat { .. } => 9,
            Fighter3dAction::ThrowTechWindow { .. } => 10,
            Fighter3dAction::ThrowLock { .. } => 11,
            Fighter3dAction::Knockdown { .. } => 12,
        };
        mix_u64(&mut hash, action_tag);
        hash
    }
}

/// Specific outcome classification returned by [`resolve_exchange`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExchangeResultKind {
    /// Target is outside `move_spec.reach_m`.
    OutOfRange,
    /// Defender's lateral `Sidestep3d` evaded a linear (`!is_homing`) attack.
    EvadedBySidestep,
    /// `CrouchingGuard` ducked/crushed an incoming `High` or `Throw`.
    DuckedHighOrThrow,
    /// Defender blocked the attack cleanly.
    Blocked {
        guard_used: GuardPosture,
        chip_damage: f64,
    },
    /// Attack connected cleanly (including counter-hit, juggle, and wall-splat transitions).
    Hit {
        counter_hit: bool,
        launched: bool,
        crumple_launch: bool,
        wall_splatted: bool,
        juggle_hit_index: Option<u16>,
        damage_scale: f64,
        damage_dealt: f64,
    },
    /// Throw connected and opened the `ThrowTechWindow` (`14..=20` frames).
    ThrowConnected {
        expected_break: ThrowBreakKind,
        break_window_frames: u16,
    },
}

/// Complete frame-accurate combat exchange summary produced by [`resolve_exchange`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExchangeResolution {
    pub kind: ExchangeResultKind,
    /// Exact frame advantage (`defender_stun - attacker_remaining_recovery`).
    pub frame_advantage: i32,
    pub attacker_remaining_recovery: u16,
    pub defender_stun_frames: u16,
    pub hitstop_frames: u16,
    pub pushback_applied: f32,
}

/// Resolves an attack or throw exchange between `attacker` and `defender` at `active_hit_offset`,
/// enforcing 3D guard/duck/sidestep evasion, exact frame advantage, counter-hit crumple,
/// throw-tech windows, aerial juggle proration, and arena wall-splat transitions.
pub fn resolve_exchange(
    attacker: &mut Fighter3dState,
    defender: &mut Fighter3dState,
    move_spec: &MoveFrameSpec,
    active_hit_offset: u16,
    arena: Option<&ArenaBounds3d>,
) -> ExchangeResolution {
    let attacker_remaining_recovery = move_spec.attacker_remaining_recovery(active_hit_offset);

    if move_spec.is_homing {
        attacker.realign_facing_toward(defender.position);
    }

    // 1. Horizontal reach check (when positive reach is configured).
    let dx = defender.position[0] - attacker.position[0];
    let dz = defender.position[2] - attacker.position[2];
    let dist_xz = (dx * dx + dz * dz).sqrt();
    if move_spec.reach_m > 0.0 && dist_xz > move_spec.reach_m {
        return ExchangeResolution {
            kind: ExchangeResultKind::OutOfRange,
            frame_advantage: -i32::from(attacker_remaining_recovery),
            attacker_remaining_recovery,
            defender_stun_frames: 0,
            hitstop_frames: 0,
            pushback_applied: 0.0,
        };
    }

    // 2. 3D lateral sidestep evasion against linear attacks (`!is_homing`).
    if !move_spec.is_homing && defender.action.is_evading_linear_attack() {
        return ExchangeResolution {
            kind: ExchangeResultKind::EvadedBySidestep,
            frame_advantage: -i32::from(attacker_remaining_recovery),
            attacker_remaining_recovery,
            defender_stun_frames: 0,
            hitstop_frames: 0,
            pushback_applied: 0.0,
        };
    }

    // 3. Crouching high-crush / throw-duck rule.
    if matches!(defender.action, Fighter3dAction::CrouchingGuard)
        && matches!(move_spec.height, AttackHeight::High | AttackHeight::Throw)
    {
        return ExchangeResolution {
            kind: ExchangeResultKind::DuckedHighOrThrow,
            frame_advantage: -i32::from(attacker_remaining_recovery),
            attacker_remaining_recovery,
            defender_stun_frames: 0,
            hitstop_frames: 0,
            pushback_applied: 0.0,
        };
    }

    // 4. Throw connection -> ThrowTechWindow (14..=20 frames).
    if move_spec.height == AttackHeight::Throw {
        let expected_break = move_spec.throw_break.unwrap_or(ThrowBreakKind::One);
        let break_window_frames = move_spec.effective_break_window_frames();
        defender.action = Fighter3dAction::ThrowTechWindow {
            attacker_id: attacker.fighter_id,
            expected_break,
            elapsed_frames: 0,
            break_window_frames,
            throw_damage: move_spec.damage.max(0.0),
            pushback_distance: move_spec.pushback_distance,
            tech_locked_out: false,
        };
        attacker.action = Fighter3dAction::ThrowLock {
            remaining_frames: break_window_frames,
        };
        return ExchangeResolution {
            kind: ExchangeResultKind::ThrowConnected {
                expected_break,
                break_window_frames,
            },
            frame_advantage: 0,
            attacker_remaining_recovery,
            defender_stun_frames: break_window_frames,
            hitstop_frames: 0,
            pushback_applied: 0.0,
        };
    }

    let push_dir = normalize_xz_or([dx, dz], attacker.facing_xz);

    // 5. Guard rules (`StandingGuard` blocks `High`/`Mid`/`SpecialMid`; `CrouchingGuard` blocks `Low`/`SpecialMid`).
    let blocked_guard = match defender.action {
        Fighter3dAction::StandingGuard
            if matches!(
                move_spec.height,
                AttackHeight::High | AttackHeight::Mid | AttackHeight::SpecialMid
            ) =>
        {
            Some(GuardPosture::Standing)
        }
        Fighter3dAction::CrouchingGuard
            if matches!(
                move_spec.height,
                AttackHeight::Low | AttackHeight::SpecialMid
            ) =>
        {
            Some(GuardPosture::Crouching)
        }
        _ => None,
    };

    if let Some(guard_used) = blocked_guard {
        let chip = if move_spec.chip_damage.is_finite() && move_spec.chip_damage > 0.0 {
            move_spec.chip_damage
        } else {
            0.0
        };
        if chip > 0.0 {
            let min_hp = if defender.config.chip_can_ko || defender.health <= 0.0 {
                0.0
            } else {
                1.0
            };
            defender.health = (defender.health - chip).max(min_hp);
        }

        let push = move_spec.block_pushback_distance.max(0.0);
        defender.position[0] += push_dir[0] * push;
        defender.position[2] += push_dir[1] * push;
        if let Some(bounds) = arena {
            bounds.clamp_and_detect_wall(&mut defender.position);
        }

        let stun = move_spec.blockstun_frames;
        defender.action = Fighter3dAction::Blockstun {
            remaining_frames: stun,
        };
        attacker.hitstop_remaining = move_spec.hitstop_frames;
        defender.hitstop_remaining = move_spec.hitstop_frames;

        let frame_advantage = i32::from(stun) - i32::from(attacker_remaining_recovery);
        return ExchangeResolution {
            kind: ExchangeResultKind::Blocked {
                guard_used,
                chip_damage: chip,
            },
            frame_advantage,
            attacker_remaining_recovery,
            defender_stun_frames: stun,
            hitstop_frames: move_spec.hitstop_frames,
            pushback_applied: push,
        };
    }

    // 6. Direct hit / Counter-hit / Juggle / WallSplat.
    let was_airborne = matches!(defender.action, Fighter3dAction::AirborneJuggle { .. });
    let was_wall_splat = matches!(defender.action, Fighter3dAction::WallSplat { .. });

    // Interrupting an opponent's startup or active frames triggers Counter-Hit!
    let counter_hit = !was_airborne
        && !was_wall_splat
        && matches!(
            &defender.action,
            Fighter3dAction::Attacking {
                spec,
                elapsed_frames,
                ..
            } if *elapsed_frames < spec.startup_frames.saturating_add(spec.active_frames)
        );

    let (juggle_hit_index, damage_scale) = if was_airborne || was_wall_splat {
        let hit_idx = defender.combo_hits.max(1);
        let base_scale = defender.config.juggle_scaling.scale_for_hit(hit_idx);
        let wall_mult = if was_wall_splat {
            defender.config.wall_combo_bonus_multiplier.max(0.1)
        } else {
            1.0
        };
        defender.combo_hits = hit_idx.saturating_add(1);
        (Some(hit_idx), base_scale * wall_mult)
    } else {
        defender.combo_hits = 1;
        (None, defender.config.juggle_scaling.scale_for_hit(0))
    };

    let raw_damage = if move_spec.damage.is_finite() && move_spec.damage > 0.0 {
        move_spec.damage
    } else {
        0.0
    };
    let damage_dealt = raw_damage * damage_scale;
    defender.health = (defender.health - damage_dealt).max(0.0);

    let ch_bonus = if counter_hit {
        move_spec.counter_hit_bonus_frames
    } else {
        0
    };
    let stun = move_spec.hitstun_frames.saturating_add(ch_bonus);
    let crumple_launch = counter_hit && move_spec.counter_hit_crumple_launch;
    let launched = move_spec.launches_on_normal_hit || crumple_launch || was_airborne;

    let carry = move_spec.pushback_distance.max(0.0)
        + if launched || was_wall_splat {
            move_spec.wall_carry_distance.max(0.0)
        } else {
            0.0
        };
    defender.position[0] += push_dir[0] * carry;
    defender.position[2] += push_dir[1] * carry;

    let wall_contact = arena
        .map(|bounds| bounds.clamp_and_detect_wall(&mut defender.position))
        .unwrap_or(WallContact {
            contacted: false,
            inward_normal_xz: [0.0, 0.0],
        });

    let mut wall_splatted = false;
    if was_wall_splat {
        if let Fighter3dAction::WallSplat {
            wall_normal_xz,
            bonus_hits_remaining,
            ..
        } = defender.action
        {
            if bonus_hits_remaining <= 1 {
                defender.position[1] = 0.0;
                defender.velocity = [0.0, 0.0, 0.0];
                defender.action = Fighter3dAction::Knockdown {
                    remaining_frames: defender.config.default_knockdown_frames,
                };
            } else {
                defender.action = Fighter3dAction::WallSplat {
                    remaining_frames: move_spec
                        .wall_splat_frames
                        .max(defender.config.default_wall_splat_frames),
                    wall_normal_xz,
                    bonus_hits_remaining: bonus_hits_remaining - 1,
                };
            }
        }
    } else if wall_contact.contacted
        && (launched || move_spec.causes_wall_splat || move_spec.wall_carry_distance > 0.0)
    {
        let splat_frames = if move_spec.wall_splat_frames > 0 {
            move_spec.wall_splat_frames
        } else {
            defender.config.default_wall_splat_frames
        };
        defender.position[1] = 0.8;
        defender.velocity = [0.0, 0.0, 0.0];
        defender.action = Fighter3dAction::WallSplat {
            remaining_frames: splat_frames,
            wall_normal_xz: wall_contact.inward_normal_xz,
            bonus_hits_remaining: defender.config.wall_combo_max_hits.max(1),
        };
        wall_splatted = true;
    } else if launched {
        let next_air_hits = match defender.action {
            Fighter3dAction::AirborneJuggle { hits_taken, .. } => hits_taken.saturating_add(1),
            _ => 0,
        };
        let launch_vel_y = if move_spec.launch_vertical_velocity > 0.0 {
            move_spec.launch_vertical_velocity
        } else {
            6.5
        };
        defender.position[1] = defender.position[1].max(0.25);
        defender.velocity = [0.0, launch_vel_y, 0.0];
        defender.action = Fighter3dAction::AirborneJuggle {
            hits_taken: next_air_hits,
            remaining_frames: stun.max(40),
        };
    } else {
        defender.action = Fighter3dAction::Hitstun {
            remaining_frames: stun,
            counter_hit,
            crumple_launch: false,
        };
    }

    attacker.hitstop_remaining = move_spec.hitstop_frames;
    defender.hitstop_remaining = move_spec.hitstop_frames;

    let frame_advantage = i32::from(stun) - i32::from(attacker_remaining_recovery);
    ExchangeResolution {
        kind: ExchangeResultKind::Hit {
            counter_hit,
            launched,
            crumple_launch,
            wall_splatted,
            juggle_hit_index,
            damage_scale,
            damage_dealt,
        },
        frame_advantage,
        attacker_remaining_recovery,
        defender_stun_frames: stun,
        hitstop_frames: move_spec.hitstop_frames,
        pushback_applied: carry,
    }
}

/// Resolves an exchange directly from an attacker currently in [`Fighter3dAction::Attacking`],
/// checking whether the active window is open and marking `hit_resolved = true`.
pub fn resolve_active_attack(
    attacker: &mut Fighter3dState,
    defender: &mut Fighter3dState,
    arena: Option<&ArenaBounds3d>,
) -> Option<ExchangeResolution> {
    let (spec, active_offset) = match &mut attacker.action {
        Fighter3dAction::Attacking {
            spec,
            elapsed_frames,
            hit_resolved,
        } => {
            if *hit_resolved {
                return None;
            }
            let active_end = spec.startup_frames.saturating_add(spec.active_frames);
            if *elapsed_frames < spec.startup_frames || *elapsed_frames >= active_end {
                return None;
            }
            *hit_resolved = true;
            (spec.clone(), *elapsed_frames - spec.startup_frames)
        }
        _ => return None,
    };
    Some(resolve_exchange(
        attacker,
        defender,
        &spec,
        active_offset,
        arena,
    ))
}

fn normalize_xz_or(v: [f32; 2], fallback: [f32; 2]) -> [f32; 2] {
    let len_sq = v[0] * v[0] + v[1] * v[1];
    if len_sq.is_finite() && len_sq > 1e-10 {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv]
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launcher_df2() -> MoveFrameSpec {
        // i15 launcher: 15 startup, 2 active, 25 recovery -> remaining_recovery(0) = 26.
        // On block: 11 - 26 = -15 (launch punishable).
        // On hit: 41 - 26 = +15 launch.
        MoveFrameSpec {
            id: "df2_launcher".to_string(),
            input_notation: "df+2".to_string(),
            height: AttackHeight::Mid,
            startup_frames: 15,
            active_frames: 2,
            recovery_frames: 25,
            hitstun_frames: 41,
            blockstun_frames: 11,
            counter_hit_bonus_frames: 4,
            counter_hit_crumple_launch: true,
            launches_on_normal_hit: true,
            damage: 20.0,
            pushback_distance: 0.6,
            block_pushback_distance: 0.4,
            wall_carry_distance: 1.5,
            launch_vertical_velocity: 7.5,
            ..MoveFrameSpec::default()
        }
    }

    #[test]
    fn guard_height_matrix_standing_crouching_and_special_mid() {
        let arena = ArenaBounds3d::default();

        // 1. StandingGuard blocks High, Mid, SpecialMid; beaten by Low and Unblockable.
        for (height, should_block) in [
            (AttackHeight::High, true),
            (AttackHeight::Mid, true),
            (AttackHeight::SpecialMid, true),
            (AttackHeight::Low, false),
            (AttackHeight::Unblockable, false),
        ] {
            let mut p1 = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
            let mut p2 = Fighter3dState::new(2, [1.5, 0.0, 0.0], [-1.0, 0.0], 175.0);
            p2.set_guard(Some(GuardPosture::Standing)).unwrap();

            let mv = MoveFrameSpec {
                height,
                damage: 18.0,
                ..MoveFrameSpec::default()
            };
            let res = resolve_exchange(&mut p1, &mut p2, &mv, 0, Some(&arena));
            assert_eq!(
                matches!(res.kind, ExchangeResultKind::Blocked { .. }),
                should_block,
                "StandingGuard vs {height:?}"
            );
        }

        // 2. CrouchingGuard ducks High & Throw, blocks Low & SpecialMid, beaten by Mid & Unblockable.
        let mut p1 = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
        let mut p2 = Fighter3dState::new(2, [1.5, 0.0, 0.0], [-1.0, 0.0], 175.0);

        for height in [AttackHeight::High, AttackHeight::Throw] {
            p2.action = Fighter3dAction::CrouchingGuard;
            let mv = MoveFrameSpec {
                height,
                ..MoveFrameSpec::default()
            };
            let res = resolve_exchange(&mut p1, &mut p2, &mv, 0, Some(&arena));
            assert_eq!(
                res.kind,
                ExchangeResultKind::DuckedHighOrThrow,
                "CrouchingGuard should duck {height:?}"
            );
        }

        for height in [AttackHeight::Low, AttackHeight::SpecialMid] {
            p2.action = Fighter3dAction::CrouchingGuard;
            let mv = MoveFrameSpec {
                height,
                ..MoveFrameSpec::default()
            };
            let res = resolve_exchange(&mut p1, &mut p2, &mv, 0, Some(&arena));
            assert!(
                matches!(
                    res.kind,
                    ExchangeResultKind::Blocked {
                        guard_used: GuardPosture::Crouching,
                        ..
                    }
                ),
                "CrouchingGuard should block {height:?}"
            );
        }

        // Mid launcher beats CrouchingGuard!
        p2.action = Fighter3dAction::CrouchingGuard;
        let mid_launcher = launcher_df2();
        let res = resolve_exchange(&mut p1, &mut p2, &mid_launcher, 0, Some(&arena));
        assert!(matches!(
            res.kind,
            ExchangeResultKind::Hit { launched: true, .. }
        ));
    }

    #[test]
    fn sidestep_3d_evades_linear_caught_by_homing_and_realigns_axis() {
        let arena = ArenaBounds3d::default();
        let mut p1 = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
        let mut p2 = Fighter3dState::new(2, [1.6, 0.0, 0.0], [-1.0, 0.0], 175.0);

        p2.start_sidestep(SidestepDirection8::Foreground).unwrap();
        // Step into active evasion window (`evade_start_frame = 2`).
        for _ in 0..3 {
            p2.step_frame(Some(p1.position), Some(&arena));
        }
        assert!(p2.action.is_evading_linear_attack());
        assert!(
            p2.position[2].abs() > 0.1,
            "lateral Z displacement expected"
        );

        // Linear mid whiffs against Sidestep3d.
        let linear = launcher_df2();
        let evaded = resolve_exchange(&mut p1, &mut p2, &linear, 0, Some(&arena));
        assert_eq!(evaded.kind, ExchangeResultKind::EvadedBySidestep);

        // Homing attack catches Sidestep3d.
        let homing = MoveFrameSpec {
            id: "homing_hook".to_string(),
            height: AttackHeight::High,
            is_homing: true,
            damage: 22.0,
            ..MoveFrameSpec::default()
        };
        let caught = resolve_exchange(&mut p1, &mut p2, &homing, 0, Some(&arena));
        assert!(matches!(caught.kind, ExchangeResultKind::Hit { .. }));

        // Finish a fresh Background sidestep and verify 3D facing axis realigns toward opponent.
        let mut p3 = Fighter3dState::new(3, [2.0, 0.0, 0.0], [-1.0, 0.0], 175.0);
        p3.start_sidestep(SidestepDirection8::Background).unwrap();
        for _ in 0..p3.config.sidestep.duration_frames {
            p3.step_frame(Some(p1.position), Some(&arena));
        }
        assert_eq!(p3.action, Fighter3dAction::Idle);
        let to_p1 = normalize_xz_or(
            [
                p1.position[0] - p3.position[0],
                p1.position[2] - p3.position[2],
            ],
            [0.0, 0.0],
        );
        assert!((p3.facing_xz[0] - to_p1[0]).abs() < 1e-4);
        assert!((p3.facing_xz[1] - to_p1[1]).abs() < 1e-4);
        assert!(p3.facing_xz[1].abs() > 0.1, "facing axis pivoted in 3D");
    }

    #[test]
    fn exact_frame_advantage_and_counter_hit_plus_4_crumple_launch() {
        let arena = ArenaBounds3d::default();
        let launcher = launcher_df2();

        // Block: -15 launch punishable.
        let mut p1 = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
        let mut p2 = Fighter3dState::new(2, [1.5, 0.0, 0.0], [-1.0, 0.0], 175.0);
        p2.set_guard(Some(GuardPosture::Standing)).unwrap();
        let on_block = resolve_exchange(&mut p1, &mut p2, &launcher, 0, Some(&arena));
        assert_eq!(on_block.attacker_remaining_recovery, 26);
        assert_eq!(on_block.defender_stun_frames, 11);
        assert_eq!(on_block.frame_advantage, -15);

        // Normal hit: +15 launch.
        let mut p2_idle = Fighter3dState::new(2, [1.5, 0.0, 0.0], [-1.0, 0.0], 175.0);
        let on_hit = resolve_exchange(&mut p1, &mut p2_idle, &launcher, 0, Some(&arena));
        assert_eq!(on_hit.frame_advantage, 15);

        // Counter-hit magic 4: +11 normal -> +15 (+4 bonus) & crumple launch.
        let magic_4 = MoveFrameSpec {
            id: "magic_4".to_string(),
            height: AttackHeight::High,
            startup_frames: 11,
            active_frames: 2,
            recovery_frames: 17,
            hitstun_frames: 29,
            blockstun_frames: 10,
            counter_hit_bonus_frames: 4,
            counter_hit_crumple_launch: true,
            launches_on_normal_hit: false,
            damage: 17.0,
            ..MoveFrameSpec::default()
        };
        let mut p2_startup = Fighter3dState::new(2, [1.5, 0.0, 0.0], [-1.0, 0.0], 175.0);
        p2_startup.start_attack(MoveFrameSpec::default()).unwrap();
        p2_startup.step_frame(None, Some(&arena)); // inside startup frames

        let ch = resolve_exchange(&mut p1, &mut p2_startup, &magic_4, 0, Some(&arena));
        assert_eq!(ch.attacker_remaining_recovery, 18);
        assert_eq!(ch.defender_stun_frames, 33); // 29 + 4 CH bonus
        assert_eq!(ch.frame_advantage, 15);
        assert!(matches!(
            ch.kind,
            ExchangeResultKind::Hit {
                counter_hit: true,
                launched: true,
                crumple_launch: true,
                ..
            }
        ));
    }

    #[test]
    fn throw_tech_windows_one_two_one_plus_two_and_timeout_damage() {
        let arena = ArenaBounds3d::default();

        for break_kind in [
            ThrowBreakKind::One,
            ThrowBreakKind::Two,
            ThrowBreakKind::OnePlusTwo,
        ] {
            let mut p1 = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
            let mut p2 = Fighter3dState::new(2, [1.2, 0.0, 0.0], [-1.0, 0.0], 175.0);
            p2.set_guard(Some(GuardPosture::Standing)).unwrap();

            let throw_mv = MoveFrameSpec {
                id: "command_throw".to_string(),
                height: AttackHeight::Throw,
                damage: 40.0,
                throw_break: Some(break_kind),
                break_window_frames: 18,
                ..MoveFrameSpec::default()
            };

            let res = resolve_exchange(&mut p1, &mut p2, &throw_mv, 0, Some(&arena));
            assert_eq!(
                res.kind,
                ExchangeResultKind::ThrowConnected {
                    expected_break: break_kind,
                    break_window_frames: 18,
                }
            );

            // Tech at frame 10 (inside 14..=20 window) succeeds with zero damage.
            for _ in 0..10 {
                p2.step_frame(Some(p1.position), Some(&arena));
            }
            assert!(p2.try_throw_tech(break_kind).unwrap());
            assert_eq!(p2.action, Fighter3dAction::Idle);
            assert_eq!(p2.health, 175.0);
        }

        // Wrong break locks out tech and deals full damage on window expiry.
        let mut p1 = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
        let mut p2 = Fighter3dState::new(2, [1.2, 0.0, 0.0], [-1.0, 0.0], 175.0);
        let throw_mv = MoveFrameSpec {
            id: "throw_1_2".to_string(),
            height: AttackHeight::Throw,
            damage: 45.0,
            throw_break: Some(ThrowBreakKind::OnePlusTwo),
            break_window_frames: 16,
            ..MoveFrameSpec::default()
        };
        resolve_exchange(&mut p1, &mut p2, &throw_mv, 0, Some(&arena));
        assert!(!p2.try_throw_tech(ThrowBreakKind::One).unwrap());
        assert_eq!(
            p2.try_throw_tech(ThrowBreakKind::OnePlusTwo),
            Err(Fighter3dError::ThrowTechLockedOut)
        );
        for _ in 0..20 {
            p2.step_frame(Some(p1.position), Some(&arena));
        }
        assert!((p2.health - 130.0).abs() < 1e-9);
        assert!(matches!(p2.action, Fighter3dAction::Knockdown { .. }));
    }

    #[test]
    fn juggle_proration_and_arena_wall_splat_bonus_combo() {
        let arena = ArenaBounds3d::Rectangle {
            half_x: 6.0,
            half_z: 6.0,
        };
        let mut p1 = Fighter3dState::new(1, [2.0, 0.0, 0.0], [1.0, 0.0], 200.0);
        let mut p2 = Fighter3dState::new(2, [3.2, 0.0, 0.0], [-1.0, 0.0], 200.0);

        // Hit 0: Launcher -> 100% scale (20 dmg).
        let launcher = launcher_df2();
        let h0 = resolve_exchange(&mut p1, &mut p2, &launcher, 0, Some(&arena));
        assert!(matches!(
            h0.kind,
            ExchangeResultKind::Hit {
                damage_scale,
                damage_dealt,
                ..
            } if (damage_scale - 1.0).abs() < 1e-9 && (damage_dealt - 20.0).abs() < 1e-9
        ));

        // Follow-up juggle hits: 70%, 50%, 40%, 30%, 20%, 15% (min floor).
        let jab = MoveFrameSpec {
            id: "juggle_jab".to_string(),
            damage: 10.0,
            reach_m: 10.0,
            pushback_distance: 0.1,
            wall_carry_distance: 0.0,
            ..MoveFrameSpec::default()
        };
        let expected_scales = [0.70, 0.50, 0.40, 0.30, 0.20, 0.15, 0.15];
        for expected in expected_scales {
            let res = resolve_exchange(&mut p1, &mut p2, &jab, 0, Some(&arena));
            if let ExchangeResultKind::Hit {
                damage_scale,
                damage_dealt,
                ..
            } = res.kind
            {
                assert!((damage_scale - expected).abs() < 1e-9);
                assert!((damage_dealt - 10.0 * expected).abs() < 1e-9);
            } else {
                panic!("expected juggle hit, got {:?}", res.kind);
            }
        }

        // Wall-carry into arena boundary transitions to WallSplat bonus combo state.
        let mut w1 = Fighter3dState::new(1, [3.5, 0.0, 0.0], [1.0, 0.0], 200.0);
        let mut w2 = Fighter3dState::new(2, [4.8, 0.0, 0.0], [-1.0, 0.0], 200.0);
        let wall_carry_kick = MoveFrameSpec {
            id: "wall_carry_kick".to_string(),
            height: AttackHeight::Mid,
            damage: 25.0,
            reach_m: 4.0,
            launches_on_normal_hit: true,
            pushback_distance: 0.8,
            wall_carry_distance: 1.5,
            causes_wall_splat: true,
            wall_splat_frames: 26,
            ..MoveFrameSpec::default()
        };
        let splat = resolve_exchange(&mut w1, &mut w2, &wall_carry_kick, 0, Some(&arena));
        assert!(matches!(
            splat.kind,
            ExchangeResultKind::Hit {
                wall_splatted: true,
                ..
            }
        ));
        assert!((w2.position[0] - 6.0).abs() < 1e-5);
        assert!(matches!(
            w2.action,
            Fighter3dAction::WallSplat {
                wall_normal_xz,
                ..
            } if (wall_normal_xz[0] + 1.0).abs() < 1e-5
        ));

        // Rollback snapshot/restore bit-exact parity.
        let snap = w2.snapshot();
        let chk_before = w2.checksum();
        for _ in 0..5 {
            w2.step_frame(Some(w1.position), Some(&arena));
        }
        assert_ne!(w2.checksum(), chk_before);
        w2.restore(snap);
        assert_eq!(w2.checksum(), chk_before);

        // Octagonal stage wall-splat + active-frame attack resolution + FeelSpecKnob export.
        let octagon = ArenaBounds3d::Octagon { radius: 8.5 };
        let mut o1 = Fighter3dState::new(1, [6.2, 0.0, 0.0], [1.0, 0.0], 200.0);
        let mut o2 = Fighter3dState::new(2, [7.6, 0.0, 0.0], [-1.0, 0.0], 200.0);
        o1.start_attack(wall_carry_kick.clone()).unwrap();
        for _ in 0..wall_carry_kick.startup_frames {
            o1.step_frame(Some(o2.position), Some(&octagon));
        }
        let active_res = resolve_active_attack(&mut o1, &mut o2, Some(&octagon)).unwrap();
        assert!(matches!(
            active_res.kind,
            ExchangeResultKind::Hit {
                wall_splatted: true,
                ..
            }
        ));
        assert!((o2.position[0] - 8.5).abs() < 1e-4);
        assert_eq!(o1.config.to_feel_spec_knobs("fighter3d").len(), 4);
    }
}
