//! Clean-room `libsm64` 4-Quarter-Step & `Celeste` Precision Platformer Controller
//! (`foreplay-core::platformer_precision`).
//!
//! Synthesizes responsive 2D/3D platformer feel primitives under `MPL-2.0`:
//! - **`libsm64` Expressive Jump & Acrobatics FSM (`AcrobaticJumpState`)**:
//!   - `SingleJump -> DoubleJump -> TripleJump` chained within an `8`-tick landing grace
//!     window when horizontal speed meets `triple_jump_min_speed`, escalating vertical
//!     impulse and triggering a forward flip on `TripleJump`.
//!   - `LongJump` (crouch/slide while moving + jump -> low high-speed forward arc with
//!     `1.5x` horizontal boost).
//!   - `Sideflip` (sharp `>135 deg` stick reversal skid + jump -> high vertical back-somersault
//!     with clean horizontal velocity reversal).
//!   - `WallKick` (`5`-tick wall-contact reflection window reflecting horizontal speed away from
//!     the wall while preserving vertical gain).
//!   - `Dive -> DiveRollout` (mid-air forward dive seamlessly converting into a ground tumbling
//!     rollout on touchdown).
//! - **`libsm64` 4-Quarter-Step Swept Substepper (`step_quarter_sweeps`)**:
//!   Splits each frame into `4` quarter-steps resolving wall push-out -> horizontal sweep/slide
//!   -> vertical sweep & ceiling corner nudge -> floor height/slope snap -> post-wall relief
//!   without single-step corner snagging or thin-wall tunneling.
//! - **`Celeste` Player-Forgiveness Primitives**:
//!   - Ceiling head-bonk corner correction (`try_ceiling_corner_nudge`) nudging laterally up to
//!     `0.22 m` around overhead edges without killing upward `vel.y`.
//!   - Ledge-clip upward step nudge on horizontal air/dash approach.
//!   - Apex hang gravity halving (`0.5x` gravity and `1.25x` air horizontal acceleration when
//!     jump is held inside `|vel.y| <= apex_speed_band`).
//!   - Coyote time (`coyote_ticks`), jump buffer (`jump_buffer_ticks`), and variable jump-cut
//!     (`release_gravity_mult`).
//! - **Live Tuning & Rollback**: `PlatformerFeelSpec::to_feel_spec_knobs()` and bit-exact
//!   `PlatformerSnapshot` capture/restore + FNV-1a state hashing.

use crate::rollback::DeterministicStateHasher;
use bevy_ecs::prelude::Resource;
use bevy_math::Vec3;
use bevy_reflect::Reflect;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

const SKIN_EPS: f32 = 1e-4;
const QUARTER_STEPS: usize = 4;

// ============================================================================
// Jump & Acrobatics FSM + Feel Specification
// ============================================================================

/// Expressive platformer locomotion & jump acrobatics state machine (`libsm64`-inspired).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum AcrobaticJumpState {
    /// Standing or running on solid ground.
    #[default]
    Grounded,
    /// First jump in the 3-jump chain (`step = 0`).
    SingleJump,
    /// Second chained jump (`step = 1`, escalated impulse).
    DoubleJump,
    /// Third chained jump (`step = 2`, maximum impulse + forward flip).
    TripleJump,
    /// Low, high-speed forward crouch-jump (`1.5x` horizontal boost).
    LongJump,
    /// High-vertical back-somersault triggered from a sharp `>135 deg` stick reversal skid.
    Sideflip,
    /// Reflection jump off a wall within the `5`-tick wall-contact window.
    WallKick,
    /// Mid-air horizontal belly/forward dive.
    Dive,
    /// Ground tumbling rollout triggered when a `Dive` touches down.
    DiveRollout,
    /// Airborne without an active jump impulse (e.g. walked off a ledge).
    AirborneFall,
}

/// Surface classification partitioned by outward surface normal `Y` component.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum SurfaceCategory {
    /// Walkable floor (`normal.y >= floor_min_normal_y`).
    Floor,
    /// Vertical or steep wall (`-ceiling_min_normal_y < normal.y < floor_min_normal_y`).
    Wall,
    /// Overhead ceiling (`normal.y <= -ceiling_min_normal_y`).
    Ceiling,
}

/// All-time platformer feel & acrobatics tuning specification.
#[derive(Resource, Reflect, Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PlatformerFeelSpec {
    /// Downward gravitational acceleration (`m/s^2`).
    pub gravity: f32,
    /// Terminal downward fall speed (`m/s`).
    pub max_fall_speed: f32,
    /// Maximum standard horizontal running speed (`m/s`).
    pub max_run_speed: f32,
    /// Horizontal acceleration on solid ground (`m/s^2`).
    pub ground_accel: f32,
    /// Horizontal deceleration when releasing input on ground (`m/s^2`).
    pub ground_decel: f32,
    /// Horizontal deceleration during a `>135 deg` reversal skid (`m/s^2`).
    pub ground_skid_decel: f32,
    /// Horizontal deceleration while crouch-sliding on ground (`m/s^2`).
    pub crouch_slide_decel: f32,
    /// Baseline horizontal air acceleration (`m/s^2`).
    pub air_accel: f32,
    /// Baseline horizontal air deceleration when stick is neutral (`m/s^2`).
    pub air_decel: f32,

    /// Base vertical impulse for `SingleJump` (`m/s`).
    pub single_jump_impulse: f32,
    /// Vertical impulse multiplier for `DoubleJump`.
    pub double_jump_scale: f32,
    /// Vertical impulse multiplier for `TripleJump`.
    pub triple_jump_scale: f32,
    /// Minimum horizontal speed required on takeoff to chain into `TripleJump` (`m/s`).
    pub triple_jump_min_speed: f32,
    /// Landing grace window in ticks for chaining `SingleJump -> DoubleJump -> TripleJump`.
    pub chain_grace_ticks: u8,

    /// Minimum horizontal speed to initiate a `LongJump` from crouch/slide (`m/s`).
    pub long_jump_min_speed: f32,
    /// Horizontal speed multiplier applied on `LongJump` takeoff (`1.5x` default).
    pub long_jump_horizontal_boost: f32,
    /// Maximum horizontal speed cap for `LongJump` (`m/s`).
    pub long_jump_max_horizontal_speed: f32,
    /// Vertical impulse for `LongJump`'s low forward arc (`m/s`).
    pub long_jump_vertical_impulse: f32,

    /// Minimum pre-reversal horizontal speed to trigger a `Sideflip` (`m/s`).
    pub sideflip_min_speed: f32,
    /// Vertical impulse multiplier for `Sideflip` relative to `single_jump_impulse`.
    pub sideflip_vertical_scale: f32,
    /// Reversed horizontal launch speed upon executing `Sideflip` (`m/s`).
    pub sideflip_horizontal_speed: f32,
    /// Maximum dot product between stick and velocity to count as `>135 deg` reversal (`cos(135 deg)`).
    pub sideflip_reversal_dot_max: f32,
    /// Number of ticks the skid-reversal state stays valid for triggering `Sideflip`.
    pub sideflip_skid_window_ticks: u8,

    /// Wall-contact reflection window in ticks after touching a wall (`5` ticks default).
    pub wall_kick_window_ticks: u8,
    /// Minimum upward vertical impulse for `WallKick` (`m/s`).
    pub wall_kick_vertical_impulse: f32,
    /// Minimum horizontal push-away speed from the wall on `WallKick` (`m/s`).
    pub wall_kick_horizontal_speed: f32,
    /// Fraction of existing positive `vel.y` added on top of `wall_kick_vertical_impulse`.
    pub wall_kick_upward_carry: f32,

    /// Minimum forward horizontal burst speed for mid-air `Dive` (`m/s`).
    pub dive_horizontal_speed: f32,
    /// Minimum upward vertical pop when initiating a mid-air `Dive` (`m/s`).
    pub dive_vertical_pop: f32,
    /// Duration of `DiveRollout` in ticks upon landing from a `Dive`.
    pub dive_rollout_duration_ticks: u8,
    /// Minimum horizontal speed maintained at the start of `DiveRollout` (`m/s`).
    pub dive_rollout_min_speed: f32,
    /// Ground deceleration during `DiveRollout` (`m/s^2`).
    pub dive_rollout_decel: f32,

    /// Vertical speed band `|vel.y| <= apex_speed_band` triggering `Celeste` apex hang (`m/s`).
    pub apex_speed_band: f32,
    /// Gravity multiplier while `jump_held` and inside `apex_speed_band` (`0.5x` default).
    pub apex_gravity_scale: f32,
    /// Air horizontal acceleration multiplier inside `apex_speed_band` (`1.25x` default).
    pub apex_air_accel_scale: f32,
    /// Gravity multiplier when rising (`vel.y > 0`) after releasing jump (`variable jump-cut`).
    pub release_gravity_mult: f32,
    /// Coyote time forgiveness window in ticks after stepping off a ledge.
    pub coyote_ticks: u8,
    /// Jump input buffer window in ticks before touching ground.
    pub jump_buffer_ticks: u8,

    /// Maximum lateral shift (`m`) for `Celeste` ceiling head-bonk corner correction (`0.22 m` 3D).
    pub ceiling_corner_nudge_m: f32,
    /// Maximum upward shift (`m`) for `Celeste` airborne ledge-clip corner correction.
    pub ledge_clip_nudge_m: f32,
    /// Maximum grounded stair/curb step-up height (`m`).
    pub step_height: f32,
    /// Maximum downward floor snap distance while grounded (`m`).
    pub floor_snap_length: f32,

    /// Player collider horizontal half-extent / radius (`m`).
    pub capsule_radius: f32,
    /// Player collider vertical height (`m`).
    pub capsule_height: f32,
    /// Maximum slope angle from horizontal (`deg`) still categorized as walkable `Floor`.
    pub floor_max_angle_deg: f32,
    /// Minimum ceiling angle from downward vertical (`deg`) categorized as `Ceiling`.
    pub ceiling_min_angle_deg: f32,
    /// Constrain movement and corner correction nudges to the 2D `XY` plane (`Z` locked).
    pub mode_2d: bool,
}

impl Default for PlatformerFeelSpec {
    fn default() -> Self {
        Self::preset_3d()
    }
}

impl PlatformerFeelSpec {
    /// Standard 3D `libsm64` + `Celeste` precision platformer preset (`0.22 m` corner correction).
    #[must_use]
    pub const fn preset_3d() -> Self {
        Self {
            gravity: 28.0,
            max_fall_speed: 24.0,
            max_run_speed: 8.0,
            ground_accel: 65.0,
            ground_decel: 55.0,
            ground_skid_decel: 32.0,
            crouch_slide_decel: 12.0,
            air_accel: 32.0,
            air_decel: 8.0,

            single_jump_impulse: 10.5,
            double_jump_scale: 1.25,
            triple_jump_scale: 1.60,
            triple_jump_min_speed: 4.0,
            chain_grace_ticks: 8,

            long_jump_min_speed: 2.0,
            long_jump_horizontal_boost: 1.5,
            long_jump_max_horizontal_speed: 16.0,
            long_jump_vertical_impulse: 7.2,

            sideflip_min_speed: 3.5,
            sideflip_vertical_scale: 1.38,
            sideflip_horizontal_speed: 5.5,
            sideflip_reversal_dot_max: -0.707_106_77,
            sideflip_skid_window_ticks: 10,

            wall_kick_window_ticks: 5,
            wall_kick_vertical_impulse: 10.5,
            wall_kick_horizontal_speed: 7.5,
            wall_kick_upward_carry: 0.25,

            dive_horizontal_speed: 11.5,
            dive_vertical_pop: 3.5,
            dive_rollout_duration_ticks: 18,
            dive_rollout_min_speed: 9.0,
            dive_rollout_decel: 10.0,

            apex_speed_band: 2.0,
            apex_gravity_scale: 0.50,
            apex_air_accel_scale: 1.25,
            release_gravity_mult: 2.25,
            coyote_ticks: 6,
            jump_buffer_ticks: 7,

            ceiling_corner_nudge_m: 0.22,
            ledge_clip_nudge_m: 0.22,
            step_height: 0.35,
            floor_snap_length: 0.25,

            capsule_radius: 0.35,
            capsule_height: 1.70,
            floor_max_angle_deg: 46.0,
            ceiling_min_angle_deg: 45.0,
            mode_2d: false,
        }
    }

    /// Side-scrolling 2D `Celeste`-tuned preset (`XY` plane, `0.15 m` corner correction).
    #[must_use]
    pub const fn preset_2d() -> Self {
        let mut spec = Self::preset_3d();
        spec.mode_2d = true;
        spec.ceiling_corner_nudge_m = 0.15;
        spec.ledge_clip_nudge_m = 0.15;
        spec
    }

    /// Cosine threshold for walkable floor normals (`normal.y >= floor_min_normal_y()`).
    #[must_use]
    pub fn floor_min_normal_y(&self) -> f32 {
        self.floor_max_angle_deg.clamp(0.0, 89.0).to_radians().cos()
    }

    /// Cosine magnitude threshold for ceiling normals (`normal.y <= -ceiling_min_normal_y()`).
    #[must_use]
    pub fn ceiling_min_normal_y(&self) -> f32 {
        self.ceiling_min_angle_deg
            .clamp(0.0, 89.0)
            .to_radians()
            .cos()
    }

    /// Categorizes an outward unit surface normal into [`SurfaceCategory`].
    #[must_use]
    pub fn categorize_normal(&self, normal: Vec3) -> SurfaceCategory {
        if normal.y >= self.floor_min_normal_y() {
            SurfaceCategory::Floor
        } else if normal.y <= -self.ceiling_min_normal_y() {
            SurfaceCategory::Ceiling
        } else {
            SurfaceCategory::Wall
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] definitions for Foreplay's Inspector and AI harness.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "platformer.gravity".into(),
                intent: "Downward gravitational acceleration applied while airborne".into(),
                unit: "m/s^2".into(),
                min: 1.0,
                max: 100.0,
                default_value: f64::from(self.gravity),
            },
            FeelSpecKnob {
                key: "platformer.max_fall_speed".into(),
                intent: "Terminal downward fall velocity clamp".into(),
                unit: "m/s".into(),
                min: 4.0,
                max: 60.0,
                default_value: f64::from(self.max_fall_speed),
            },
            FeelSpecKnob {
                key: "platformer.max_run_speed".into(),
                intent: "Maximum standard grounded horizontal running speed".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 40.0,
                default_value: f64::from(self.max_run_speed),
            },
            FeelSpecKnob {
                key: "platformer.ground_accel".into(),
                intent: "Horizontal acceleration rate while running on ground".into(),
                unit: "m/s^2".into(),
                min: 5.0,
                max: 250.0,
                default_value: f64::from(self.ground_accel),
            },
            FeelSpecKnob {
                key: "platformer.ground_decel".into(),
                intent: "Horizontal braking rate on ground when stick returns to neutral".into(),
                unit: "m/s^2".into(),
                min: 5.0,
                max: 250.0,
                default_value: f64::from(self.ground_decel),
            },
            FeelSpecKnob {
                key: "platformer.air_accel".into(),
                intent: "Baseline horizontal steering acceleration while airborne".into(),
                unit: "m/s^2".into(),
                min: 2.0,
                max: 150.0,
                default_value: f64::from(self.air_accel),
            },
            FeelSpecKnob {
                key: "platformer.air_decel".into(),
                intent: "Passive horizontal drag in mid-air when directional input is released"
                    .into(),
                unit: "m/s^2".into(),
                min: 0.0,
                max: 100.0,
                default_value: f64::from(self.air_decel),
            },
            FeelSpecKnob {
                key: "platformer.single_jump_impulse".into(),
                intent: "Initial vertical takeoff velocity of a SingleJump".into(),
                unit: "m/s".into(),
                min: 2.0,
                max: 40.0,
                default_value: f64::from(self.single_jump_impulse),
            },
            FeelSpecKnob {
                key: "platformer.double_jump_scale".into(),
                intent: "Vertical impulse multiplier for the chained DoubleJump".into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 2.5,
                default_value: f64::from(self.double_jump_scale),
            },
            FeelSpecKnob {
                key: "platformer.triple_jump_scale".into(),
                intent: "Vertical impulse multiplier for the chained TripleJump forward flip"
                    .into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 3.0,
                default_value: f64::from(self.triple_jump_scale),
            },
            FeelSpecKnob {
                key: "platformer.triple_jump_min_speed".into(),
                intent: "Minimum horizontal run speed required to chain into a TripleJump".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 20.0,
                default_value: f64::from(self.triple_jump_min_speed),
            },
            FeelSpecKnob {
                key: "platformer.chain_grace_ticks".into(),
                intent: "Landing grace window in ticks before the 3-jump chain resets".into(),
                unit: "ticks".into(),
                min: 0.0,
                max: 30.0,
                default_value: f64::from(self.chain_grace_ticks),
            },
            FeelSpecKnob {
                key: "platformer.long_jump_horizontal_boost".into(),
                intent: "Horizontal velocity multiplier applied when initiating a LongJump".into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 3.0,
                default_value: f64::from(self.long_jump_horizontal_boost),
            },
            FeelSpecKnob {
                key: "platformer.long_jump_vertical_impulse".into(),
                intent: "Low vertical arc impulse for LongJump".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 30.0,
                default_value: f64::from(self.long_jump_vertical_impulse),
            },
            FeelSpecKnob {
                key: "platformer.sideflip_vertical_scale".into(),
                intent: "Vertical jump multiplier for sharp stick-reversal Sideflip".into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 2.5,
                default_value: f64::from(self.sideflip_vertical_scale),
            },
            FeelSpecKnob {
                key: "platformer.sideflip_min_speed".into(),
                intent: "Minimum pre-reversal horizontal speed required to skid into a Sideflip"
                    .into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 20.0,
                default_value: f64::from(self.sideflip_min_speed),
            },
            FeelSpecKnob {
                key: "platformer.wall_kick_window_ticks".into(),
                intent: "Wall-contact grace window in ticks permitting a WallKick reflection"
                    .into(),
                unit: "ticks".into(),
                min: 0.0,
                max: 20.0,
                default_value: f64::from(self.wall_kick_window_ticks),
            },
            FeelSpecKnob {
                key: "platformer.wall_kick_vertical_impulse".into(),
                intent: "Minimum upward vertical velocity granted by WallKick".into(),
                unit: "m/s".into(),
                min: 2.0,
                max: 40.0,
                default_value: f64::from(self.wall_kick_vertical_impulse),
            },
            FeelSpecKnob {
                key: "platformer.wall_kick_horizontal_speed".into(),
                intent: "Minimum horizontal kick-away speed reflected from wall normal".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 30.0,
                default_value: f64::from(self.wall_kick_horizontal_speed),
            },
            FeelSpecKnob {
                key: "platformer.dive_horizontal_speed".into(),
                intent: "Forward burst horizontal speed for mid-air Dive".into(),
                unit: "m/s".into(),
                min: 2.0,
                max: 40.0,
                default_value: f64::from(self.dive_horizontal_speed),
            },
            FeelSpecKnob {
                key: "platformer.dive_vertical_pop".into(),
                intent: "Minimum upward hop on mid-air Dive initiation".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 20.0,
                default_value: f64::from(self.dive_vertical_pop),
            },
            FeelSpecKnob {
                key: "platformer.apex_speed_band".into(),
                intent: "Vertical speed band |vel.y| <= threshold activating Celeste apex hang"
                    .into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 10.0,
                default_value: f64::from(self.apex_speed_band),
            },
            FeelSpecKnob {
                key: "platformer.apex_gravity_scale".into(),
                intent: "Gravity multiplier during apex hang while jump is held".into(),
                unit: "ratio".into(),
                min: 0.1,
                max: 1.0,
                default_value: f64::from(self.apex_gravity_scale),
            },
            FeelSpecKnob {
                key: "platformer.apex_air_accel_scale".into(),
                intent: "Air horizontal acceleration boost inside apex hang band".into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 3.0,
                default_value: f64::from(self.apex_air_accel_scale),
            },
            FeelSpecKnob {
                key: "platformer.release_gravity_mult".into(),
                intent: "Gravity multiplier when rising after releasing jump for short-hop control"
                    .into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 5.0,
                default_value: f64::from(self.release_gravity_mult),
            },
            FeelSpecKnob {
                key: "platformer.coyote_ticks".into(),
                intent: "Late jump forgiveness window in ticks after walking off a ledge".into(),
                unit: "ticks".into(),
                min: 0.0,
                max: 20.0,
                default_value: f64::from(self.coyote_ticks),
            },
            FeelSpecKnob {
                key: "platformer.jump_buffer_ticks".into(),
                intent: "Early jump input buffer window in ticks prior to touchdown".into(),
                unit: "ticks".into(),
                min: 0.0,
                max: 20.0,
                default_value: f64::from(self.jump_buffer_ticks),
            },
            FeelSpecKnob {
                key: "platformer.ceiling_corner_nudge_m".into(),
                intent: "Maximum lateral clearance nudge distance on overhead corner clip".into(),
                unit: "m".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.ceiling_corner_nudge_m),
            },
            FeelSpecKnob {
                key: "platformer.ledge_clip_nudge_m".into(),
                intent:
                    "Maximum upward clearance nudge distance when grazing a ledge lip in mid-air"
                        .into(),
                unit: "m".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.ledge_clip_nudge_m),
            },
            FeelSpecKnob {
                key: "platformer.step_height".into(),
                intent: "Maximum stair or curb height stepped up automatically when grounded"
                    .into(),
                unit: "m".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.step_height),
            },
            FeelSpecKnob {
                key: "platformer.floor_snap_length".into(),
                intent: "Downward floor snap distance keeping feet glued on descending slopes"
                    .into(),
                unit: "m".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.floor_snap_length),
            },
        ]
    }
}

// ============================================================================
// Collision World Queries & Built-In Deterministic AABB/Ramp World
// ============================================================================

/// Swept contact result along a quarter-step displacement vector.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SweepHit {
    /// Normalized time of impact in `0.0..=1.0`.
    pub toi: f32,
    /// Outward unit surface normal at impact.
    pub normal: Vec3,
    /// Top Y coordinate of the struck obstacle if applicable (for step-up / ledge nudges).
    pub obstacle_top_y: Option<f32>,
}

/// Overlapping wall push-out resolution vector.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WallPushout {
    /// Horizontal push-out displacement `(dx, 0, dz)` to resolve penetration.
    pub offset: Vec3,
    /// Outward unit wall normal.
    pub normal: Vec3,
}

/// Ground probe result beneath the player's footprint.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FloorHit {
    /// Supporting surface Y coordinate.
    pub floor_y: f32,
    /// Outward unit floor normal.
    pub normal: Vec3,
}

/// Pluggable world collision query interface used by [`PlatformerPrecisionController`].
///
/// The player collider is anchored at bottom-center `pos` spanning `y in [pos.y, pos.y + height]`
/// with horizontal half-extent `radius`.
pub trait PlatformerWorldQuery {
    /// Returns `true` if placing the player collider at `pos` produces zero solid penetration.
    fn check_clearance(&self, pos: Vec3, radius: f32, height: f32) -> bool;

    /// Sweeps the player collider from `start` by `delta`, returning the earliest boundary hit.
    fn sweep_collider(
        &self,
        start: Vec3,
        delta: Vec3,
        radius: f32,
        height: f32,
        spec: &PlatformerFeelSpec,
    ) -> Option<SweepHit>;

    /// Resolves any preexisting wall overlap at `pos`, returning a horizontal push-out vector.
    fn find_wall_pushout(
        &self,
        pos: Vec3,
        radius: f32,
        height: f32,
        spec: &PlatformerFeelSpec,
    ) -> Option<WallPushout>;

    /// Probes for the highest valid floor beneath `pos` within `[pos.y - snap_down, pos.y + step_up]`.
    fn probe_floor(
        &self,
        pos: Vec3,
        radius: f32,
        height: f32,
        step_up: f32,
        snap_down: f32,
        spec: &PlatformerFeelSpec,
    ) -> Option<FloorHit>;
}

/// Solid axis-aligned box obstacle in [`PlatformerAabbWorld`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AabbObstacle {
    /// Minimum corner `(min_x, min_y, min_z)`.
    pub min: Vec3,
    /// Maximum corner `(max_x, max_y, max_z)`.
    pub max: Vec3,
}

impl AabbObstacle {
    /// Creates an axis-aligned solid obstacle box, normalizing min/max bounds.
    #[must_use]
    pub fn new(a: Vec3, b: Vec3) -> Self {
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }
}

/// Slope axis along which a [`RampBox`] linearly interpolates height.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum RampAxis {
    /// Top height interpolates from `start_y` at `min_xz[0]` to `end_y` at `max_xz[0]`.
    PosX,
    /// Top height interpolates from `start_y` at `min_xz[1]` to `end_y` at `max_xz[1]`.
    PosZ,
}

/// Sloped ramp prism for testing walkable slopes vs steep walls and floor snapping.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct RampBox {
    /// Horizontal minimum `[min_x, min_z]`.
    pub min_xz: [f32; 2],
    /// Horizontal maximum `[max_x, max_z]`.
    pub max_xz: [f32; 2],
    /// Base bottom Y coordinate of the ramp block.
    pub base_y: f32,
    /// Top surface Y coordinate at the minimum end of `axis`.
    pub start_y: f32,
    /// Top surface Y coordinate at the maximum end of `axis`.
    pub end_y: f32,
    /// Slope axis.
    pub axis: RampAxis,
}

impl RampBox {
    /// Outward unit normal of the sloped top surface.
    #[must_use]
    pub fn slope_normal(&self) -> Vec3 {
        match self.axis {
            RampAxis::PosX => {
                let dx = (self.max_xz[0] - self.min_xz[0]).max(1e-4);
                let dy = self.end_y - self.start_y;
                Vec3::new(-dy, dx, 0.0).normalize()
            }
            RampAxis::PosZ => {
                let dz = (self.max_xz[1] - self.min_xz[1]).max(1e-4);
                let dy = self.end_y - self.start_y;
                Vec3::new(0.0, dz, -dy).normalize()
            }
        }
    }

    /// Evaluates the highest ramp top Y under the player footprint `[px - r, px + r] x [pz - r, pz + r]`.
    #[must_use]
    pub fn top_y_under_footprint(&self, pos: Vec3, radius: f32) -> Option<f32> {
        let p_min_x = pos.x - radius;
        let p_max_x = pos.x + radius;
        let p_min_z = pos.z - radius;
        let p_max_z = pos.z + radius;
        if p_max_x <= self.min_xz[0] + SKIN_EPS
            || p_min_x >= self.max_xz[0] - SKIN_EPS
            || p_max_z <= self.min_xz[1] + SKIN_EPS
            || p_min_z >= self.max_xz[1] - SKIN_EPS
        {
            return None;
        }
        let (lo, hi, ax_min, ax_max) = match self.axis {
            RampAxis::PosX => (
                p_min_x.max(self.min_xz[0]),
                p_max_x.min(self.max_xz[0]),
                self.min_xz[0],
                self.max_xz[0],
            ),
            RampAxis::PosZ => (
                p_min_z.max(self.min_xz[1]),
                p_max_z.min(self.max_xz[1]),
                self.min_xz[1],
                self.max_xz[1],
            ),
        };
        let span = (ax_max - ax_min).max(1e-4);
        let y_lo =
            self.start_y + (self.end_y - self.start_y) * ((lo - ax_min) / span).clamp(0.0, 1.0);
        let y_hi =
            self.start_y + (self.end_y - self.start_y) * ((hi - ax_min) / span).clamp(0.0, 1.0);
        Some(y_lo.max(y_hi))
    }
}

/// Lightweight deterministic AABB + Ramp world implementing [`PlatformerWorldQuery`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct PlatformerAabbWorld {
    /// Solid axis-aligned boxes (floors, walls, ceilings, overhangs).
    pub boxes: Vec<AabbObstacle>,
    /// Sloped ramps/wedges.
    pub ramps: Vec<RampBox>,
}

impl PlatformerAabbWorld {
    /// Creates an empty collision world.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an axis-aligned solid box.
    pub fn add_box(&mut self, min: Vec3, max: Vec3) {
        self.boxes.push(AabbObstacle::new(min, max));
    }

    /// Appends a sloped ramp prism.
    pub fn add_ramp(&mut self, ramp: RampBox) {
        self.ramps.push(ramp);
    }
}

fn sweep_expanded_aabb(
    start: Vec3,
    delta: Vec3,
    e_min: Vec3,
    e_max: Vec3,
    obstacle_top_y: Option<f32>,
) -> Option<SweepHit> {
    let mut t_enter = f32::NEG_INFINITY;
    let mut t_exit = f32::INFINITY;
    let mut enter_normal = Vec3::ZERO;

    let axes = [
        (start.x, delta.x, e_min.x, e_max.x, Vec3::X),
        (start.y, delta.y, e_min.y, e_max.y, Vec3::Y),
        (start.z, delta.z, e_min.z, e_max.z, Vec3::Z),
    ];

    for (s, d, mn, mx, axis_vec) in axes {
        if d.abs() < 1e-9 {
            if s <= mn + SKIN_EPS || s >= mx - SKIN_EPS {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (mn - s) * inv;
            let mut t1 = (mx - s) * inv;
            let mut n = -axis_vec;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
                n = axis_vec;
            }
            if t0 > t_enter {
                t_enter = t0;
                enter_normal = n;
            }
            if t1 < t_exit {
                t_exit = t1;
            }
            if t_enter > t_exit {
                return None;
            }
        }
    }

    if t_enter <= 1.0
        && t_exit > SKIN_EPS
        && t_enter >= -SKIN_EPS
        && delta.dot(enter_normal) < -1e-7
    {
        Some(SweepHit {
            toi: t_enter.clamp(0.0, 1.0),
            normal: enter_normal,
            obstacle_top_y,
        })
    } else {
        None
    }
}

impl PlatformerWorldQuery for PlatformerAabbWorld {
    fn check_clearance(&self, pos: Vec3, radius: f32, height: f32) -> bool {
        let p_min = Vec3::new(pos.x - radius, pos.y, pos.z - radius);
        let p_max = Vec3::new(pos.x + radius, pos.y + height, pos.z + radius);

        for b in &self.boxes {
            if p_max.x > b.min.x + SKIN_EPS
                && p_min.x < b.max.x - SKIN_EPS
                && p_max.y > b.min.y + SKIN_EPS
                && p_min.y < b.max.y - SKIN_EPS
                && p_max.z > b.min.z + SKIN_EPS
                && p_min.z < b.max.z - SKIN_EPS
            {
                return false;
            }
        }

        for r in &self.ramps {
            if let Some(top_y) = r.top_y_under_footprint(pos, radius)
                && pos.y < top_y - SKIN_EPS
                && pos.y + height > r.base_y + SKIN_EPS
            {
                return false;
            }
        }

        true
    }

    fn sweep_collider(
        &self,
        start: Vec3,
        delta: Vec3,
        radius: f32,
        height: f32,
        spec: &PlatformerFeelSpec,
    ) -> Option<SweepHit> {
        let mut best: Option<SweepHit> = None;

        for b in &self.boxes {
            let e_min = Vec3::new(b.min.x - radius, b.min.y - height, b.min.z - radius);
            let e_max = Vec3::new(b.max.x + radius, b.max.y, b.max.z + radius);
            if let Some(hit) = sweep_expanded_aabb(start, delta, e_min, e_max, Some(b.max.y))
                && best.is_none_or(|cur| hit.toi < cur.toi)
            {
                best = Some(hit);
            }
        }

        for r in &self.ramps {
            let max_top = r.start_y.max(r.end_y);
            let e_min = Vec3::new(
                r.min_xz[0] - radius,
                r.base_y - height,
                r.min_xz[1] - radius,
            );
            let e_max = Vec3::new(r.max_xz[0] + radius, max_top, r.max_xz[1] + radius);
            if let Some(mut hit) = sweep_expanded_aabb(start, delta, e_min, e_max, Some(max_top)) {
                let hit_pos = start + delta * hit.toi;
                let ramp_normal = r.slope_normal();
                let is_walkable = ramp_normal.y >= spec.floor_min_normal_y();

                if let Some(local_top) = r.top_y_under_footprint(hit_pos, radius) {
                    hit.obstacle_top_y = Some(local_top);
                    if delta.y < -1e-6 && hit.normal.y > 0.5 {
                        // Landing on top of the sloped surface rather than bounding-box top.
                        if start.y >= local_top - SKIN_EPS
                            && start.y + delta.y <= local_top + SKIN_EPS
                        {
                            let y_toi = if (start.y - local_top).abs() < SKIN_EPS {
                                0.0
                            } else {
                                ((local_top - start.y) / delta.y).clamp(0.0, 1.0)
                            };
                            hit.toi = y_toi;
                            hit.normal = ramp_normal;
                        } else {
                            continue;
                        }
                    } else if delta.y.abs() <= 1e-6
                        && is_walkable
                        && local_top <= start.y + spec.step_height
                    {
                        // Gentle walkable ramp: let floor probe climb it smoothly instead of blocking XZ.
                        continue;
                    } else if !is_walkable && hit.normal.y > 0.5 {
                        hit.normal = ramp_normal;
                    }
                } else if is_walkable
                    && delta.y.abs() <= 1e-6
                    && r.start_y.min(r.end_y) <= start.y + spec.step_height
                {
                    // Approaching low edge of a walkable ramp horizontally.
                    continue;
                }

                if best.is_none_or(|cur| hit.toi < cur.toi) {
                    best = Some(hit);
                }
            }
        }

        best
    }

    fn find_wall_pushout(
        &self,
        pos: Vec3,
        radius: f32,
        height: f32,
        spec: &PlatformerFeelSpec,
    ) -> Option<WallPushout> {
        let p_min = Vec3::new(pos.x - radius, pos.y, pos.z - radius);
        let p_max = Vec3::new(pos.x + radius, pos.y + height, pos.z + radius);
        let mut best: Option<(f32, WallPushout)> = None;

        for b in &self.boxes {
            let pen_neg_x = p_max.x - b.min.x;
            let pen_pos_x = b.max.x - p_min.x;
            let pen_neg_y = p_max.y - b.min.y;
            let pen_pos_y = b.max.y - p_min.y;
            let pen_neg_z = p_max.z - b.min.z;
            let pen_pos_z = b.max.z - p_min.z;

            if pen_neg_x <= SKIN_EPS
                || pen_pos_x <= SKIN_EPS
                || pen_neg_y <= SKIN_EPS
                || pen_pos_y <= SKIN_EPS
                || pen_neg_z <= SKIN_EPS
                || pen_pos_z <= SKIN_EPS
            {
                continue;
            }

            let (min_pen, min_normal) = if spec.mode_2d {
                [
                    (pen_neg_x, Vec3::NEG_X),
                    (pen_pos_x, Vec3::X),
                    (pen_neg_y, Vec3::NEG_Y),
                    (pen_pos_y, Vec3::Y),
                ]
                .into_iter()
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or((0.0, Vec3::ZERO))
            } else {
                [
                    (pen_neg_x, Vec3::NEG_X),
                    (pen_pos_x, Vec3::X),
                    (pen_neg_y, Vec3::NEG_Y),
                    (pen_pos_y, Vec3::Y),
                    (pen_neg_z, Vec3::NEG_Z),
                    (pen_pos_z, Vec3::Z),
                ]
                .into_iter()
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or((0.0, Vec3::ZERO))
            };

            if spec.categorize_normal(min_normal) == SurfaceCategory::Wall
                && best.is_none_or(|(bp, _)| min_pen > bp)
            {
                best = Some((
                    min_pen,
                    WallPushout {
                        offset: min_normal * (min_pen + 1e-5),
                        normal: min_normal,
                    },
                ));
            }
        }

        for r in &self.ramps {
            if let Some(top_y) = r.top_y_under_footprint(pos, radius)
                && pos.y < top_y - SKIN_EPS
                && pos.y + height > r.base_y + SKIN_EPS
            {
                let ramp_normal = r.slope_normal();
                if spec.categorize_normal(ramp_normal) == SurfaceCategory::Wall {
                    let horiz_n = Vec3::new(ramp_normal.x, 0.0, ramp_normal.z).normalize_or_zero();
                    if horiz_n.length_squared() > 1e-6 {
                        let push = (top_y - pos.y).min(0.05) + 1e-4;
                        if best.is_none_or(|(bp, _)| push > bp) {
                            best = Some((
                                push,
                                WallPushout {
                                    offset: horiz_n * push,
                                    normal: ramp_normal,
                                },
                            ));
                        }
                    }
                }
            }
        }

        best.map(|(_, w)| w)
    }

    fn probe_floor(
        &self,
        pos: Vec3,
        radius: f32,
        height: f32,
        step_up: f32,
        snap_down: f32,
        spec: &PlatformerFeelSpec,
    ) -> Option<FloorHit> {
        let p_min_x = pos.x - radius;
        let p_max_x = pos.x + radius;
        let p_min_z = pos.z - radius;
        let p_max_z = pos.z + radius;
        let min_y = pos.y - snap_down;
        let max_y = pos.y + step_up;

        let mut best: Option<FloorHit> = None;

        for b in &self.boxes {
            if p_max_x <= b.min.x + SKIN_EPS
                || p_min_x >= b.max.x - SKIN_EPS
                || p_max_z <= b.min.z + SKIN_EPS
                || p_min_z >= b.max.z - SKIN_EPS
            {
                continue;
            }
            let top = b.max.y;
            if top >= min_y && top <= max_y && pos.y + height > b.min.y + SKIN_EPS {
                let candidate = Vec3::new(pos.x, top, pos.z);
                if self.check_clearance(candidate, radius, height)
                    && best.is_none_or(|cur| top > cur.floor_y)
                {
                    best = Some(FloorHit {
                        floor_y: top,
                        normal: Vec3::Y,
                    });
                }
            }
        }

        for r in &self.ramps {
            let ramp_normal = r.slope_normal();
            if spec.categorize_normal(ramp_normal) != SurfaceCategory::Floor {
                continue;
            }
            if let Some(top) = r.top_y_under_footprint(pos, radius)
                && top >= min_y
                && top <= max_y
                && pos.y + height * 0.5 >= r.base_y
            {
                let candidate = Vec3::new(pos.x, top + SKIN_EPS, pos.z);
                if self.check_clearance(candidate, radius, height)
                    && best.is_none_or(|cur| top > cur.floor_y)
                {
                    best = Some(FloorHit {
                        floor_y: top,
                        normal: ramp_normal,
                    });
                }
            }
        }

        best
    }
}

// ============================================================================
// Input, Reports & Snapshots
// ============================================================================

/// Per-tick player input snapshot consumed by [`PlatformerPrecisionController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct PlatformerInput {
    /// Desired world-space horizontal movement vector (`x`, `z`; `z` ignored when `mode_2d = true`).
    pub move_dir: Vec3,
    /// Rising edge (`true` on the single tick jump is newly pressed).
    pub jump_pressed: bool,
    /// Held state (`true` while jump button remains held for apex hang & full jump height).
    pub jump_held: bool,
    /// Crouch / ground-slide button (`true` while held for `LongJump`).
    pub crouch: bool,
    /// Rising edge (`true` on the tick mid-air `Dive` is triggered).
    pub dive_pressed: bool,
}

impl PlatformerInput {
    /// Constructs a 3D platformer input sample from `(x, z)` stick vector.
    #[must_use]
    pub const fn new_3d(
        move_x: f32,
        move_z: f32,
        jump_pressed: bool,
        jump_held: bool,
        crouch: bool,
        dive_pressed: bool,
    ) -> Self {
        Self {
            move_dir: Vec3::new(move_x, 0.0, move_z),
            jump_pressed,
            jump_held,
            crouch,
            dive_pressed,
        }
    }

    /// Constructs a 2D platformer input sample along `X`.
    #[must_use]
    pub const fn new_2d(
        move_x: f32,
        jump_pressed: bool,
        jump_held: bool,
        crouch: bool,
        dive_pressed: bool,
    ) -> Self {
        Self {
            move_dir: Vec3::new(move_x, 0.0, 0.0),
            jump_pressed,
            jump_held,
            crouch,
            dive_pressed,
        }
    }
}

/// Diagnostic report emitted by [`PlatformerPrecisionController::step_quarter_sweeps`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct QuarterStepReport {
    /// Number of quarter-steps executed (`4`).
    pub quarter_steps_executed: u8,
    /// Whether any wall surface was contacted during this step.
    pub wall_hit_this_tick: bool,
    /// Whether `Celeste` ceiling head-bonk corner nudge salvaged upward velocity.
    pub ceiling_nudged: bool,
    /// Whether an unrecoverable ceiling bonk zeroed upward velocity.
    pub ceiling_bonked: bool,
    /// Whether `Celeste` ledge-clip upward step nudge cleared a platform lip in mid-air.
    pub ledge_nudged: bool,
    /// Whether grounded stair/curb step-up lifted the player.
    pub stepped_up: bool,
    /// Whether player landed on a floor surface during this step.
    pub landed_this_tick: bool,
}

/// Full frame-step telemetry returned by [`PlatformerPrecisionController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct PlatformerStepResult {
    /// Resulting feet world position after 4 quarter-steps.
    pub pos: Vec3,
    /// Resulting linear velocity after frame resolution.
    pub vel: Vec3,
    /// Active acrobatic jump state at end of tick.
    pub jump_state: AcrobaticJumpState,
    /// Whether player is currently grounded.
    pub grounded: bool,
    /// Whether `Apex Hang` (`0.5x` gravity, `1.25x` air accel) was active this tick.
    pub apex_hang_active: bool,
    /// Effective gravity multiplier applied this tick (`0.5` apex, `release_gravity_mult` cut, or `1.0`).
    pub effective_gravity_scale: f32,
    /// Quarter-step collision report.
    pub sweep_report: QuarterStepReport,
}

/// Bit-exact serializable snapshot of [`PlatformerPrecisionController`] for rollback & replay.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PlatformerSnapshot {
    /// Feel tuning specification active at snapshot time.
    pub spec: PlatformerFeelSpec,
    /// Feet world position.
    pub pos: Vec3,
    /// Linear velocity (`m/s`).
    pub vel: Vec3,
    /// Current horizontal facing unit vector.
    pub facing_dir: Vec3,
    /// Active acrobatic jump state.
    pub jump_state: AcrobaticJumpState,
    /// Next jump index in the `Single -> Double -> Triple` chain (`0..=2`).
    pub next_chain_step: u8,
    /// Remaining landing grace ticks for chaining jumps.
    pub chain_grace_ticks: u8,
    /// Remaining wall-contact reflection ticks for `WallKick`.
    pub wall_kick_grace_ticks: u8,
    /// Most recent contacted horizontal wall normal.
    pub last_wall_normal: Vec3,
    /// Horizontal velocity captured at wall impact for reflection calculation.
    pub wall_impact_horiz_vel: Vec3,
    /// Remaining coyote time ticks after walking off a ledge.
    pub coyote_ticks_remaining: u8,
    /// Remaining early jump buffer ticks.
    pub jump_buffer_ticks_remaining: u8,
    /// Remaining ticks in the sharp stick-reversal skid window.
    pub skid_reversal_ticks: u8,
    /// Pre-reversal velocity direction recorded when skid began.
    pub skid_from_dir: Vec3,
    /// Remaining ticks in ground `DiveRollout`.
    pub dive_rollout_ticks: u8,
    /// Grounded state flag.
    pub grounded: bool,
    /// Supporting surface unit normal when grounded.
    pub floor_normal: Vec3,
    /// Whether crouch/slide is active.
    pub is_crouching: bool,
    /// Whether forward somersault flip animation flag is active (`TripleJump`).
    pub is_forward_flipping: bool,
    /// Monotonic simulation tick counter.
    pub tick_count: u64,
    /// Most recent quarter-step collision report.
    pub last_report: QuarterStepReport,
}

impl PlatformerSnapshot {
    /// Verifies bit-for-bit equality across every floating-point and state field.
    #[must_use]
    pub fn bit_exact_eq(&self, other: &Self) -> bool {
        fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
            a.x.to_bits() == b.x.to_bits()
                && a.y.to_bits() == b.y.to_bits()
                && a.z.to_bits() == b.z.to_bits()
        }

        self.spec == other.spec
            && vec3_bits_eq(self.pos, other.pos)
            && vec3_bits_eq(self.vel, other.vel)
            && vec3_bits_eq(self.facing_dir, other.facing_dir)
            && self.jump_state == other.jump_state
            && self.next_chain_step == other.next_chain_step
            && self.chain_grace_ticks == other.chain_grace_ticks
            && self.wall_kick_grace_ticks == other.wall_kick_grace_ticks
            && vec3_bits_eq(self.last_wall_normal, other.last_wall_normal)
            && vec3_bits_eq(self.wall_impact_horiz_vel, other.wall_impact_horiz_vel)
            && self.coyote_ticks_remaining == other.coyote_ticks_remaining
            && self.jump_buffer_ticks_remaining == other.jump_buffer_ticks_remaining
            && self.skid_reversal_ticks == other.skid_reversal_ticks
            && vec3_bits_eq(self.skid_from_dir, other.skid_from_dir)
            && self.dive_rollout_ticks == other.dive_rollout_ticks
            && self.grounded == other.grounded
            && vec3_bits_eq(self.floor_normal, other.floor_normal)
            && self.is_crouching == other.is_crouching
            && self.is_forward_flipping == other.is_forward_flipping
            && self.tick_count == other.tick_count
            && self.last_report == other.last_report
    }

    /// Computes a deterministic 64-bit FNV-1a state hash compatible with `foreplay_core::rollback`.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        fn write_v3(hasher: &mut DeterministicStateHasher, v: Vec3) {
            hasher.write_u64(u64::from(v.x.to_bits()));
            hasher.write_u64(u64::from(v.y.to_bits()));
            hasher.write_u64(u64::from(v.z.to_bits()));
        }

        let mut hasher = DeterministicStateHasher::new();
        write_v3(&mut hasher, self.pos);
        write_v3(&mut hasher, self.vel);
        write_v3(&mut hasher, self.facing_dir);
        hasher.write_u64(self.jump_state as u64);
        hasher.write_u64(u64::from(self.next_chain_step));
        hasher.write_u64(u64::from(self.chain_grace_ticks));
        hasher.write_u64(u64::from(self.wall_kick_grace_ticks));
        write_v3(&mut hasher, self.last_wall_normal);
        write_v3(&mut hasher, self.wall_impact_horiz_vel);
        hasher.write_u64(u64::from(self.coyote_ticks_remaining));
        hasher.write_u64(u64::from(self.jump_buffer_ticks_remaining));
        hasher.write_u64(u64::from(self.skid_reversal_ticks));
        write_v3(&mut hasher, self.skid_from_dir);
        hasher.write_u64(u64::from(self.dive_rollout_ticks));
        hasher.write_bytes(&[u8::from(self.grounded)]);
        write_v3(&mut hasher, self.floor_normal);
        hasher.write_bytes(&[
            u8::from(self.is_crouching),
            u8::from(self.is_forward_flipping),
        ]);
        hasher.write_u64(self.tick_count);
        hasher.finish()
    }
}

// ============================================================================
// Celeste Ceiling Head-Bonk Corner Correction Helper
// ============================================================================

/// Parameters for [`try_ceiling_corner_nudge`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CeilingCornerNudgeQuery {
    /// Player feet world position right below the struck ceiling.
    pub pos: Vec3,
    /// Remaining upward vertical displacement to complete after nudging (`> 0.0`).
    pub upward_dy: f32,
    /// Collider horizontal half-extent / radius (`m`).
    pub radius: f32,
    /// Collider height (`m`).
    pub height: f32,
    /// Maximum lateral nudge radius (`m`, e.g. `0.22 m` in 3D, `0.15 m` in 2D).
    pub max_nudge_m: f32,
    /// Restrict lateral probes to `+-X` (2 directions) when `true`, or 16 radial directions when `false`.
    pub mode_2d: bool,
    /// Optional preferred steering direction used as tie-breaker at equal radii.
    pub preferred_dir: Vec3,
}

/// Tests lateral corner-correction shifts up to `query.max_nudge_m` to clear an overhead edge
/// without killing upward jump velocity (`Celeste` head-bonk forgiveness).
///
/// Returns the smallest clear lateral offset `Vec3(dx, 0.0, dz)` if one exists.
#[must_use]
pub fn try_ceiling_corner_nudge(
    world: &dyn PlatformerWorldQuery,
    query: CeilingCornerNudgeQuery,
    spec: &PlatformerFeelSpec,
) -> Option<Vec3> {
    if query.max_nudge_m <= 0.0 {
        return None;
    }

    const DIRS_3D: [[f32; 2]; 16] = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        [
            -std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        [
            -std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ],
        [
            std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ],
        [0.923_879_5, 0.382_683_43],
        [0.382_683_43, 0.923_879_5],
        [-0.382_683_43, 0.923_879_5],
        [-0.923_879_5, 0.382_683_43],
        [-0.923_879_5, -0.382_683_43],
        [-0.382_683_43, -0.923_879_5],
        [0.382_683_43, -0.923_879_5],
        [0.923_879_5, -0.382_683_43],
    ];
    const DIRS_2D: [[f32; 2]; 2] = [[1.0, 0.0], [-1.0, 0.0]];

    let mut dirs_buf = [Vec3::ZERO; 16];
    let dir_count = if query.mode_2d {
        for (idx, d) in DIRS_2D.iter().enumerate() {
            dirs_buf[idx] = Vec3::new(d[0], 0.0, 0.0);
        }
        DIRS_2D.len()
    } else {
        for (idx, d) in DIRS_3D.iter().enumerate() {
            dirs_buf[idx] = Vec3::new(d[0], 0.0, d[1]);
        }
        DIRS_3D.len()
    };
    let dirs = &mut dirs_buf[..dir_count];

    let pref = Vec3::new(
        query.preferred_dir.x,
        0.0,
        if query.mode_2d {
            0.0
        } else {
            query.preferred_dir.z
        },
    )
    .normalize_or_zero();
    if pref.length_squared() > 1e-6 {
        dirs.sort_by(|a, b| b.dot(pref).total_cmp(&a.dot(pref)));
    }

    let up_delta = Vec3::new(0.0, query.upward_dy.max(1e-3), 0.0);
    let rings: usize = 22;

    for ring in 1..=rings {
        let dist = query.max_nudge_m * (ring as f32 / rings as f32);
        for &dir in &*dirs {
            let lateral = dir * dist;
            let shifted = query.pos + lateral;
            if world.check_clearance(shifted, query.radius, query.height)
                && world
                    .sweep_collider(query.pos, lateral, query.radius, query.height, spec)
                    .is_none()
                && world.check_clearance(shifted + up_delta, query.radius, query.height)
                && world
                    .sweep_collider(shifted, up_delta, query.radius, query.height, spec)
                    .is_none()
            {
                return Some(lateral);
            }
        }
    }

    None
}

// ============================================================================
// PlatformerPrecisionController
// ============================================================================

/// Precision 2D/3D platformer controller combining `libsm64` 4-quarter-step swept collision &
/// expressive acrobatics FSM with `Celeste` forgiveness mechanics.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PlatformerPrecisionController {
    /// Active tuning specification.
    pub spec: PlatformerFeelSpec,
    /// Current feet world position.
    pub pos: Vec3,
    /// Current linear velocity (`m/s`).
    pub vel: Vec3,
    /// Current horizontal facing direction unit vector.
    pub facing_dir: Vec3,
    /// Active acrobatic jump state.
    pub jump_state: AcrobaticJumpState,
    /// Next jump step index (`0 = Single`, `1 = Double`, `2 = Triple`).
    pub next_chain_step: u8,
    /// Remaining landing grace ticks (`8` default) before `next_chain_step` resets.
    pub chain_grace_ticks: u8,
    /// Remaining wall-contact window ticks (`5` default) for `WallKick`.
    pub wall_kick_grace_ticks: u8,
    /// Outward horizontal normal of the last contacted wall.
    pub last_wall_normal: Vec3,
    /// Pre-pushout horizontal velocity captured upon wall impact.
    pub wall_impact_horiz_vel: Vec3,
    /// Remaining coyote time ticks after walking off a ledge.
    pub coyote_ticks_remaining: u8,
    /// Remaining jump input buffer ticks before landing.
    pub jump_buffer_ticks_remaining: u8,
    /// Remaining ticks in sharp reversal skid window for `Sideflip`.
    pub skid_reversal_ticks: u8,
    /// Pre-reversal movement direction for `Sideflip` skid validation.
    pub skid_from_dir: Vec3,
    /// Remaining ticks in ground `DiveRollout`.
    pub dive_rollout_ticks: u8,
    /// Whether the controller is currently standing on a walkable floor.
    pub grounded: bool,
    /// Supporting surface normal when grounded.
    pub floor_normal: Vec3,
    /// Whether crouch/slide is currently held on ground.
    pub is_crouching: bool,
    /// Whether forward somersault flip animation state is active (`TripleJump`).
    pub is_forward_flipping: bool,
    /// Total ticks simulated.
    pub tick_count: u64,
    /// Most recent quarter-step collision report.
    pub last_report: QuarterStepReport,
}

impl Default for PlatformerPrecisionController {
    fn default() -> Self {
        Self::new(PlatformerFeelSpec::default(), Vec3::ZERO)
    }
}

impl PlatformerPrecisionController {
    /// Creates a new controller initialized at `start_pos` with `spec`.
    #[must_use]
    pub fn new(spec: PlatformerFeelSpec, start_pos: Vec3) -> Self {
        Self {
            spec,
            pos: start_pos,
            vel: Vec3::ZERO,
            facing_dir: Vec3::X,
            jump_state: AcrobaticJumpState::Grounded,
            next_chain_step: 0,
            chain_grace_ticks: 0,
            wall_kick_grace_ticks: 0,
            last_wall_normal: Vec3::ZERO,
            wall_impact_horiz_vel: Vec3::ZERO,
            coyote_ticks_remaining: 0,
            jump_buffer_ticks_remaining: 0,
            skid_reversal_ticks: 0,
            skid_from_dir: Vec3::ZERO,
            dive_rollout_ticks: 0,
            grounded: true,
            floor_normal: Vec3::Y,
            is_crouching: false,
            is_forward_flipping: false,
            tick_count: 0,
            last_report: QuarterStepReport::default(),
        }
    }

    /// Captures a bit-exact rollback snapshot of the entire controller state.
    #[must_use]
    pub const fn capture_snapshot(&self) -> PlatformerSnapshot {
        PlatformerSnapshot {
            spec: self.spec,
            pos: self.pos,
            vel: self.vel,
            facing_dir: self.facing_dir,
            jump_state: self.jump_state,
            next_chain_step: self.next_chain_step,
            chain_grace_ticks: self.chain_grace_ticks,
            wall_kick_grace_ticks: self.wall_kick_grace_ticks,
            last_wall_normal: self.last_wall_normal,
            wall_impact_horiz_vel: self.wall_impact_horiz_vel,
            coyote_ticks_remaining: self.coyote_ticks_remaining,
            jump_buffer_ticks_remaining: self.jump_buffer_ticks_remaining,
            skid_reversal_ticks: self.skid_reversal_ticks,
            skid_from_dir: self.skid_from_dir,
            dive_rollout_ticks: self.dive_rollout_ticks,
            grounded: self.grounded,
            floor_normal: self.floor_normal,
            is_crouching: self.is_crouching,
            is_forward_flipping: self.is_forward_flipping,
            tick_count: self.tick_count,
            last_report: self.last_report,
        }
    }

    /// Restores controller state from a bit-exact [`PlatformerSnapshot`].
    pub fn restore_snapshot(&mut self, snapshot: PlatformerSnapshot) {
        self.spec = snapshot.spec;
        self.pos = snapshot.pos;
        self.vel = snapshot.vel;
        self.facing_dir = snapshot.facing_dir;
        self.jump_state = snapshot.jump_state;
        self.next_chain_step = snapshot.next_chain_step;
        self.chain_grace_ticks = snapshot.chain_grace_ticks;
        self.wall_kick_grace_ticks = snapshot.wall_kick_grace_ticks;
        self.last_wall_normal = snapshot.last_wall_normal;
        self.wall_impact_horiz_vel = snapshot.wall_impact_horiz_vel;
        self.coyote_ticks_remaining = snapshot.coyote_ticks_remaining;
        self.jump_buffer_ticks_remaining = snapshot.jump_buffer_ticks_remaining;
        self.skid_reversal_ticks = snapshot.skid_reversal_ticks;
        self.skid_from_dir = snapshot.skid_from_dir;
        self.dive_rollout_ticks = snapshot.dive_rollout_ticks;
        self.grounded = snapshot.grounded;
        self.floor_normal = snapshot.floor_normal;
        self.is_crouching = snapshot.is_crouching;
        self.is_forward_flipping = snapshot.is_forward_flipping;
        self.tick_count = snapshot.tick_count;
        self.last_report = snapshot.last_report;
    }

    /// Exports live-tunable [`FeelSpecKnob`] definitions for this controller's specification.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        self.spec.to_feel_spec_knobs()
    }

    /// Convenience wrapper around [`try_ceiling_corner_nudge`] using this controller's geometry.
    #[must_use]
    pub fn try_ceiling_corner_nudge(
        &self,
        world: &dyn PlatformerWorldQuery,
        upward_dy: f32,
        preferred_dir: Vec3,
    ) -> Option<Vec3> {
        try_ceiling_corner_nudge(
            world,
            CeilingCornerNudgeQuery {
                pos: self.pos,
                upward_dy,
                radius: self.spec.capsule_radius,
                height: self.spec.capsule_height,
                max_nudge_m: self.spec.ceiling_corner_nudge_m,
                mode_2d: self.spec.mode_2d,
                preferred_dir,
            },
            &self.spec,
        )
    }

    /// Advances one full simulation tick `dt`, updating input FSM, gravity/apex scaling,
    /// 4-quarter-step swept physics (`step_quarter_sweeps`), and forgiveness timers.
    pub fn step(
        &mut self,
        world: &dyn PlatformerWorldQuery,
        input: &PlatformerInput,
        dt: f32,
    ) -> PlatformerStepResult {
        let dt = dt.max(0.0);
        let wish_dir = self.sanitize_horizontal_dir(input.move_dir);
        let was_grounded = self.grounded;

        // 1. Track crouch and sharp >135 deg reversal skid state on ground.
        self.is_crouching = self.grounded && input.crouch;
        let horiz_vel = self.horizontal_vel();
        let horiz_speed = horiz_vel.length();

        let immediate_reversal = self.grounded
            && horiz_speed >= self.spec.sideflip_min_speed
            && wish_dir.length_squared() > 1e-6
            && wish_dir.dot(horiz_vel / horiz_speed) < self.spec.sideflip_reversal_dot_max;

        if immediate_reversal {
            self.skid_reversal_ticks = self.spec.sideflip_skid_window_ticks;
            self.skid_from_dir = horiz_vel / horiz_speed;
        } else if self.skid_reversal_ticks > 0 {
            if self.grounded
                && wish_dir.length_squared() > 1e-6
                && wish_dir.dot(self.skid_from_dir) < self.spec.sideflip_reversal_dot_max
            {
                self.skid_reversal_ticks = self.skid_reversal_ticks.saturating_sub(1);
            } else {
                self.skid_reversal_ticks = 0;
            }
        }

        if wish_dir.length_squared() > 1e-6 && self.skid_reversal_ticks == 0 {
            self.facing_dir = wish_dir;
        }

        // 2. Buffer or execute jump triggers before ground friction erodes takeoff speed.
        let mut just_buffered_jump = false;
        if input.jump_pressed {
            self.jump_buffer_ticks_remaining = self.spec.jump_buffer_ticks;
            just_buffered_jump = true;
        }

        let mut jumped_this_tick = false;
        if self.jump_buffer_ticks_remaining > 0 {
            if self.grounded || self.coyote_ticks_remaining > 0 {
                self.execute_ground_or_coyote_jump(wish_dir, input.crouch);
                self.jump_buffer_ticks_remaining = 0;
                jumped_this_tick = true;
            } else if self.wall_kick_grace_ticks > 0 {
                self.execute_wall_kick();
                self.jump_buffer_ticks_remaining = 0;
                jumped_this_tick = true;
            }
        }

        // 3. Mid-air forward Dive trigger.
        if !self.grounded && input.dive_pressed && self.jump_state != AcrobaticJumpState::Dive {
            self.execute_air_dive(wish_dir);
        }

        // 4. Compute Celeste Apex Hang & Variable Jump-Cut scales before integrating.
        let apex_hang_active =
            !self.grounded && input.jump_held && self.vel.y.abs() <= self.spec.apex_speed_band;
        let effective_gravity_scale = if apex_hang_active {
            self.spec.apex_gravity_scale
        } else if !self.grounded
            && self.vel.y > 0.0
            && !input.jump_held
            && self.jump_state != AcrobaticJumpState::Dive
        {
            self.spec.release_gravity_mult
        } else {
            1.0
        };
        let air_accel_scale = if apex_hang_active {
            self.spec.apex_air_accel_scale
        } else {
            1.0
        };

        // 5. Update horizontal acceleration/deceleration.
        if !jumped_this_tick {
            self.update_horizontal_velocity(wish_dir, air_accel_scale, dt);
        }

        // 6. Execute libsm64 4-quarter-step swept collision & Celeste corner correction.
        let sweep_report = self.step_quarter_sweeps(world, dt, effective_gravity_scale, wish_dir);

        // 7. Post-sweep landing, coyote, rollout, and timer updates.
        let just_walked_off_ledge = was_grounded && !self.grounded && self.vel.y <= 0.0;
        if just_walked_off_ledge {
            self.coyote_ticks_remaining = self.spec.coyote_ticks;
            if matches!(
                self.jump_state,
                AcrobaticJumpState::Grounded | AcrobaticJumpState::DiveRollout
            ) {
                self.jump_state = AcrobaticJumpState::AirborneFall;
            }
        } else if self.grounded {
            self.coyote_ticks_remaining = 0;
            if !was_grounded {
                // Touchdown transition.
                self.wall_kick_grace_ticks = 0;
                self.is_forward_flipping = false;
                if self.jump_state == AcrobaticJumpState::Dive {
                    self.jump_state = AcrobaticJumpState::DiveRollout;
                    self.dive_rollout_ticks = self.spec.dive_rollout_duration_ticks;
                    let h = self.horizontal_vel();
                    let spd = h.length();
                    let dir = if spd > 1e-4 { h / spd } else { self.facing_dir };
                    let rollout_spd = spd.max(self.spec.dive_rollout_min_speed);
                    self.vel.x = dir.x * rollout_spd;
                    self.vel.z = if self.spec.mode_2d {
                        0.0
                    } else {
                        dir.z * rollout_spd
                    };
                } else {
                    self.jump_state = AcrobaticJumpState::Grounded;
                    self.chain_grace_ticks = self.spec.chain_grace_ticks;
                }

                // Consume buffered jump immediately on touchdown (`Celeste` zero-frame bounce).
                if self.jump_buffer_ticks_remaining > 0 {
                    self.execute_ground_or_coyote_jump(wish_dir, input.crouch);
                    self.jump_buffer_ticks_remaining = 0;
                }
            } else {
                // Continued grounded ticks: advance chain grace & dive rollout timers.
                if self.chain_grace_ticks > 0 {
                    self.chain_grace_ticks -= 1;
                    if self.chain_grace_ticks == 0 {
                        self.next_chain_step = 0;
                    }
                }
                if self.jump_state == AcrobaticJumpState::DiveRollout {
                    self.dive_rollout_ticks = self.dive_rollout_ticks.saturating_sub(1);
                    if self.dive_rollout_ticks == 0 {
                        self.jump_state = AcrobaticJumpState::Grounded;
                    }
                }
            }
        } else {
            // Airborne tick: count down grace/buffer windows (skipping the tick a window was armed).
            if !just_walked_off_ledge {
                self.coyote_ticks_remaining = self.coyote_ticks_remaining.saturating_sub(1);
            }
            if !sweep_report.wall_hit_this_tick {
                self.wall_kick_grace_ticks = self.wall_kick_grace_ticks.saturating_sub(1);
            }
            if !just_buffered_jump {
                self.jump_buffer_ticks_remaining =
                    self.jump_buffer_ticks_remaining.saturating_sub(1);
            }
        }

        if self.spec.mode_2d {
            self.vel.z = 0.0;
        }

        self.tick_count += 1;
        self.last_report = sweep_report;

        PlatformerStepResult {
            pos: self.pos,
            vel: self.vel,
            jump_state: self.jump_state,
            grounded: self.grounded,
            apex_hang_active,
            effective_gravity_scale,
            sweep_report,
        }
    }

    /// Executes `libsm64`-style 4-quarter-step swept movement & collision resolution:
    /// `wall push-out -> horizontal sweep/ledge nudge -> vertical sweep/ceiling corner nudge -> floor snap`.
    pub fn step_quarter_sweeps(
        &mut self,
        world: &dyn PlatformerWorldQuery,
        dt: f32,
        gravity_scale: f32,
        preferred_horiz_dir: Vec3,
    ) -> QuarterStepReport {
        let mut report = QuarterStepReport {
            quarter_steps_executed: QUARTER_STEPS as u8,
            ..QuarterStepReport::default()
        };
        if dt <= 0.0 {
            return report;
        }

        let q_dt = dt / (QUARTER_STEPS as f32);
        let was_grounded_start = self.grounded;

        for _ in 0..QUARTER_STEPS {
            // 0. Semi-implicit vertical gravity per quarter step while airborne.
            if !self.grounded {
                self.vel.y = (self.vel.y - self.spec.gravity * gravity_scale * q_dt)
                    .max(-self.spec.max_fall_speed);
            }

            // 1. Pre-move wall push-out (`libsm64` wall separation).
            self.resolve_wall_overlaps(world, &mut report);

            // 2. Horizontal quarter-step sweep + slide + step-up / Celeste ledge-clip nudge.
            let q_dx = self.vel.x * q_dt;
            let q_dz = if self.spec.mode_2d {
                0.0
            } else {
                self.vel.z * q_dt
            };
            self.sweep_horizontal_quarter(world, Vec3::new(q_dx, 0.0, q_dz), &mut report);

            // 3. Vertical quarter-step sweep + Celeste ceiling head-bonk corner nudge.
            let q_dy = self.vel.y * q_dt;
            self.sweep_vertical_quarter(world, q_dy, preferred_horiz_dir, &mut report);

            // 4. Floor snap & landing detection.
            let step_up = if self.grounded {
                self.spec.step_height
            } else {
                0.02
            };
            let snap_down = if self.grounded && self.vel.y <= 0.0 {
                self.spec.floor_snap_length
            } else {
                0.0
            };

            if self.vel.y <= 0.0 {
                if let Some(floor_hit) = world.probe_floor(
                    self.pos,
                    self.spec.capsule_radius,
                    self.spec.capsule_height,
                    step_up,
                    snap_down,
                    &self.spec,
                ) {
                    let allow_snap = self.grounded || floor_hit.floor_y >= self.pos.y - SKIN_EPS;
                    if allow_snap {
                        if !was_grounded_start && !self.grounded {
                            report.landed_this_tick = true;
                        }
                        self.pos.y = floor_hit.floor_y;
                        self.grounded = true;
                        self.floor_normal = floor_hit.normal;
                        self.vel.y = 0.0;
                    }
                } else {
                    self.grounded = false;
                }
            } else {
                self.grounded = false;
            }

            // 5. Post-move wall push-out cleanup for acute corners.
            self.resolve_wall_overlaps(world, &mut report);
        }

        report
    }

    fn sanitize_horizontal_dir(&self, dir: Vec3) -> Vec3 {
        let flat = Vec3::new(dir.x, 0.0, if self.spec.mode_2d { 0.0 } else { dir.z });
        flat.normalize_or_zero()
    }

    fn horizontal_vel(&self) -> Vec3 {
        Vec3::new(
            self.vel.x,
            0.0,
            if self.spec.mode_2d { 0.0 } else { self.vel.z },
        )
    }

    fn record_wall_contact(
        &mut self,
        normal: Vec3,
        pre_clip_horiz_vel: Vec3,
        report: &mut QuarterStepReport,
    ) {
        let horiz_n = Vec3::new(
            normal.x,
            0.0,
            if self.spec.mode_2d { 0.0 } else { normal.z },
        )
        .normalize_or_zero();
        if horiz_n.length_squared() > 1e-6 {
            report.wall_hit_this_tick = true;
            self.last_wall_normal = horiz_n;
            if self.wall_kick_grace_ticks < self.spec.wall_kick_window_ticks
                || pre_clip_horiz_vel.length_squared() > self.wall_impact_horiz_vel.length_squared()
            {
                self.wall_impact_horiz_vel = pre_clip_horiz_vel;
            }
            self.wall_kick_grace_ticks = self.spec.wall_kick_window_ticks;
        }
    }

    fn resolve_wall_overlaps(
        &mut self,
        world: &dyn PlatformerWorldQuery,
        report: &mut QuarterStepReport,
    ) {
        for _ in 0..4 {
            let Some(push) = world.find_wall_pushout(
                self.pos,
                self.spec.capsule_radius,
                self.spec.capsule_height,
                &self.spec,
            ) else {
                break;
            };
            let pre_horiz = self.horizontal_vel();
            self.pos += push.offset;
            self.record_wall_contact(push.normal, pre_horiz, report);

            let horiz_n = Vec3::new(
                push.normal.x,
                0.0,
                if self.spec.mode_2d {
                    0.0
                } else {
                    push.normal.z
                },
            )
            .normalize_or_zero();
            if horiz_n.length_squared() > 1e-6 {
                let inward = pre_horiz.dot(horiz_n);
                if inward < 0.0 {
                    let clipped = pre_horiz - horiz_n * inward;
                    self.vel.x = clipped.x;
                    self.vel.z = if self.spec.mode_2d { 0.0 } else { clipped.z };
                }
            }
        }
    }

    fn sweep_horizontal_quarter(
        &mut self,
        world: &dyn PlatformerWorldQuery,
        mut rem_delta: Vec3,
        report: &mut QuarterStepReport,
    ) {
        for _ in 0..3 {
            if rem_delta.length_squared() <= 1e-12 {
                break;
            }
            let Some(hit) = world.sweep_collider(
                self.pos,
                rem_delta,
                self.spec.capsule_radius,
                self.spec.capsule_height,
                &self.spec,
            ) else {
                self.pos += rem_delta;
                break;
            };

            let advance = rem_delta * hit.toi;
            self.pos += advance;
            let mut leftover = rem_delta * (1.0 - hit.toi);

            match self.spec.categorize_normal(hit.normal) {
                SurfaceCategory::Wall => {
                    // Check step-up (grounded) or Celeste ledge-clip upward nudge (airborne).
                    if let Some(top_y) = hit.obstacle_top_y {
                        let lip_height = top_y - self.pos.y;
                        let max_lift = if self.grounded {
                            self.spec.step_height
                        } else {
                            self.spec.ledge_clip_nudge_m
                        };
                        if lip_height > 0.0 && lip_height <= max_lift {
                            let lift_y = top_y + SKIN_EPS;
                            let dir = rem_delta.normalize_or_zero();
                            let probe_advance = if leftover.length_squared() > 1e-8 {
                                leftover
                            } else {
                                dir * 0.002
                            };
                            let lifted_origin = Vec3::new(self.pos.x, lift_y, self.pos.z);
                            let lifted_target = lifted_origin + probe_advance;
                            if world.check_clearance(
                                lifted_origin,
                                self.spec.capsule_radius,
                                self.spec.capsule_height,
                            ) && world.check_clearance(
                                lifted_target,
                                self.spec.capsule_radius,
                                self.spec.capsule_height,
                            ) {
                                self.pos = lifted_target;
                                if self.grounded {
                                    report.stepped_up = true;
                                } else {
                                    report.ledge_nudged = true;
                                    self.vel.y = self.vel.y.max(0.0);
                                }
                                break;
                            }
                        }
                    }

                    // Standard wall collision: record wall contact & slide remaining motion.
                    let pre_horiz = self.horizontal_vel();
                    self.record_wall_contact(hit.normal, pre_horiz, report);

                    let horiz_n = Vec3::new(
                        hit.normal.x,
                        0.0,
                        if self.spec.mode_2d { 0.0 } else { hit.normal.z },
                    )
                    .normalize_or_zero();
                    if horiz_n.length_squared() > 1e-6 {
                        let inward_vel = pre_horiz.dot(horiz_n);
                        if inward_vel < 0.0 {
                            let slid = pre_horiz - horiz_n * inward_vel;
                            self.vel.x = slid.x;
                            self.vel.z = if self.spec.mode_2d { 0.0 } else { slid.z };
                        }
                        let inward_disp = leftover.dot(horiz_n);
                        if inward_disp < 0.0 {
                            leftover -= horiz_n * inward_disp;
                        }
                        // Tiny standoff from wall face so next slide doesn't immediately re-hit at toi=0.
                        self.pos += horiz_n * 1e-5;
                    }
                    rem_delta = leftover;
                }
                SurfaceCategory::Floor => {
                    // Walkable ramp face contacted horizontally: lift cleanly along slope.
                    let lift = (leftover.length() * (1.0 - hit.normal.y).max(0.1))
                        .min(self.spec.step_height);
                    let candidate = self.pos + leftover + Vec3::new(0.0, lift, 0.0);
                    if world.check_clearance(
                        candidate,
                        self.spec.capsule_radius,
                        self.spec.capsule_height,
                    ) {
                        self.pos = candidate;
                    }
                    break;
                }
                SurfaceCategory::Ceiling => {
                    rem_delta = leftover;
                }
            }
        }
    }

    fn sweep_vertical_quarter(
        &mut self,
        world: &dyn PlatformerWorldQuery,
        dy: f32,
        preferred_horiz_dir: Vec3,
        report: &mut QuarterStepReport,
    ) {
        if dy.abs() <= 1e-9 {
            return;
        }
        let v_delta = Vec3::new(0.0, dy, 0.0);
        let Some(hit) = world.sweep_collider(
            self.pos,
            v_delta,
            self.spec.capsule_radius,
            self.spec.capsule_height,
            &self.spec,
        ) else {
            self.pos.y += dy;
            return;
        };

        self.pos.y += dy * hit.toi;
        let rem_dy = dy * (1.0 - hit.toi);

        match self.spec.categorize_normal(hit.normal) {
            SurfaceCategory::Ceiling if dy > 0.0 => {
                if let Some(nudge) =
                    self.try_ceiling_corner_nudge(world, rem_dy.max(1e-3), preferred_horiz_dir)
                {
                    // Celeste corner correction: shift laterally and preserve upward `vel.y`.
                    self.pos += nudge;
                    self.pos.y += rem_dy;
                    report.ceiling_nudged = true;
                } else {
                    // True head-bonk: halt upward velocity below ceiling.
                    self.vel.y = 0.0;
                    report.ceiling_bonked = true;
                }
            }
            SurfaceCategory::Floor if dy <= 0.0 => {
                if !self.grounded {
                    report.landed_this_tick = true;
                }
                self.grounded = true;
                self.floor_normal = hit.normal;
                self.vel.y = 0.0;
            }
            _ => {
                if dy < 0.0 && hit.normal.y > 0.0 {
                    if !self.grounded {
                        report.landed_this_tick = true;
                    }
                    self.grounded = true;
                    self.floor_normal = hit.normal;
                    self.vel.y = 0.0;
                }
            }
        }
    }

    fn execute_ground_or_coyote_jump(&mut self, wish_dir: Vec3, crouch_input: bool) {
        let horiz_vel = self.horizontal_vel();
        let horiz_speed = horiz_vel.length();

        // Priority 1: LongJump (crouch/slide while moving + jump).
        if (self.is_crouching || crouch_input) && horiz_speed >= self.spec.long_jump_min_speed {
            let dir = if wish_dir.length_squared() > 1e-6 {
                wish_dir
            } else {
                (horiz_vel / horiz_speed).normalize_or_zero()
            };
            let boosted = (horiz_speed * self.spec.long_jump_horizontal_boost)
                .min(self.spec.long_jump_max_horizontal_speed);
            self.vel.x = dir.x * boosted;
            self.vel.z = if self.spec.mode_2d {
                0.0
            } else {
                dir.z * boosted
            };
            self.vel.y = self.spec.long_jump_vertical_impulse;
            self.facing_dir = dir;
            self.jump_state = AcrobaticJumpState::LongJump;
            self.next_chain_step = 0;
            self.chain_grace_ticks = 0;
            self.is_forward_flipping = false;
            self.is_crouching = false;
            self.grounded = false;
            self.coyote_ticks_remaining = 0;
            return;
        }

        // Priority 2: Sideflip (sharp >135 deg stick reversal skid + jump).
        let active_skid_flip = self.skid_reversal_ticks > 0
            && wish_dir.length_squared() > 1e-6
            && wish_dir.dot(self.skid_from_dir) < self.spec.sideflip_reversal_dot_max;
        let instant_flip = horiz_speed >= self.spec.sideflip_min_speed
            && wish_dir.length_squared() > 1e-6
            && wish_dir.dot(horiz_vel / horiz_speed) < self.spec.sideflip_reversal_dot_max;

        if active_skid_flip || instant_flip {
            let launch_dir = wish_dir;
            self.vel.x = launch_dir.x * self.spec.sideflip_horizontal_speed;
            self.vel.z = if self.spec.mode_2d {
                0.0
            } else {
                launch_dir.z * self.spec.sideflip_horizontal_speed
            };
            self.vel.y = self.spec.single_jump_impulse * self.spec.sideflip_vertical_scale;
            self.facing_dir = launch_dir;
            self.jump_state = AcrobaticJumpState::Sideflip;
            self.skid_reversal_ticks = 0;
            self.next_chain_step = 0;
            self.chain_grace_ticks = 0;
            self.is_forward_flipping = false;
            self.grounded = false;
            self.coyote_ticks_remaining = 0;
            return;
        }

        // Priority 3: SingleJump -> DoubleJump -> TripleJump chain.
        let within_grace = self.chain_grace_ticks > 0;
        let step = if within_grace {
            self.next_chain_step
        } else {
            0
        };

        match step {
            1 => {
                self.vel.y = self.spec.single_jump_impulse * self.spec.double_jump_scale;
                self.jump_state = AcrobaticJumpState::DoubleJump;
                self.next_chain_step = 2;
                self.is_forward_flipping = false;
            }
            2 if horiz_speed >= self.spec.triple_jump_min_speed => {
                self.vel.y = self.spec.single_jump_impulse * self.spec.triple_jump_scale;
                self.jump_state = AcrobaticJumpState::TripleJump;
                self.next_chain_step = 0;
                self.is_forward_flipping = true;
            }
            _ => {
                self.vel.y = self.spec.single_jump_impulse;
                self.jump_state = AcrobaticJumpState::SingleJump;
                self.next_chain_step = 1;
                self.is_forward_flipping = false;
            }
        }

        self.chain_grace_ticks = 0;
        self.skid_reversal_ticks = 0;
        self.grounded = false;
        self.coyote_ticks_remaining = 0;
    }

    fn execute_wall_kick(&mut self) {
        let n = Vec3::new(
            self.last_wall_normal.x,
            0.0,
            if self.spec.mode_2d {
                0.0
            } else {
                self.last_wall_normal.z
            },
        )
        .normalize_or_zero();
        let n = if n.length_squared() > 1e-6 {
            n
        } else {
            -self.facing_dir
        };

        let incoming = if self.wall_impact_horiz_vel.length_squared() > 1e-4 {
            self.wall_impact_horiz_vel
        } else {
            self.horizontal_vel()
        };

        let mut reflected = if incoming.dot(n) < 0.0 {
            incoming - 2.0 * incoming.dot(n) * n
        } else {
            incoming
        };

        let away_speed = reflected.dot(n);
        if away_speed < self.spec.wall_kick_horizontal_speed {
            reflected += n * (self.spec.wall_kick_horizontal_speed - away_speed);
        }

        self.vel.x = reflected.x;
        self.vel.z = if self.spec.mode_2d { 0.0 } else { reflected.z };
        self.vel.y = (self.vel.y.max(0.0) * self.spec.wall_kick_upward_carry
            + self.spec.wall_kick_vertical_impulse)
            .max(self.vel.y);
        if reflected.length_squared() > 1e-6 {
            self.facing_dir = reflected.normalize();
        } else {
            self.facing_dir = n;
        }
        self.jump_state = AcrobaticJumpState::WallKick;
        self.wall_kick_grace_ticks = 0;
        self.is_forward_flipping = false;
        self.grounded = false;
    }

    fn execute_air_dive(&mut self, wish_dir: Vec3) {
        let horiz_vel = self.horizontal_vel();
        let horiz_speed = horiz_vel.length();
        let dir = if wish_dir.length_squared() > 1e-6 {
            wish_dir
        } else if horiz_speed > 1e-3 {
            horiz_vel / horiz_speed
        } else {
            self.facing_dir
        };
        let speed = horiz_speed.max(self.spec.dive_horizontal_speed);
        self.vel.x = dir.x * speed;
        self.vel.z = if self.spec.mode_2d {
            0.0
        } else {
            dir.z * speed
        };
        self.vel.y = self.vel.y.max(self.spec.dive_vertical_pop);
        self.facing_dir = dir;
        self.jump_state = AcrobaticJumpState::Dive;
        self.is_forward_flipping = false;
    }

    fn update_horizontal_velocity(&mut self, wish_dir: Vec3, air_accel_scale: f32, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let current = self.horizontal_vel();
        let next = if self.grounded {
            if self.jump_state == AcrobaticJumpState::DiveRollout {
                move_toward_vec3(current, Vec3::ZERO, self.spec.dive_rollout_decel * dt)
            } else if self.is_crouching {
                move_toward_vec3(current, Vec3::ZERO, self.spec.crouch_slide_decel * dt)
            } else if wish_dir.length_squared() > 1e-6 {
                let target = wish_dir * self.spec.max_run_speed;
                let rate = if self.skid_reversal_ticks > 0 {
                    self.spec.ground_skid_decel
                } else {
                    self.spec.ground_accel
                };
                move_toward_vec3(current, target, rate * dt)
            } else {
                move_toward_vec3(current, Vec3::ZERO, self.spec.ground_decel * dt)
            }
        } else {
            let current_speed = current.length();
            let preserve_high_momentum = matches!(
                self.jump_state,
                AcrobaticJumpState::LongJump | AcrobaticJumpState::Dive
            ) && current_speed > self.spec.max_run_speed;

            if preserve_high_momentum {
                if wish_dir.length_squared() > 1e-6 {
                    // Gently steer momentum without stripping `LongJump` / `Dive` speed boost.
                    let target = wish_dir * current_speed;
                    move_toward_vec3(
                        current,
                        target,
                        self.spec.air_accel * 0.35 * air_accel_scale * dt,
                    )
                } else {
                    move_toward_vec3(current, Vec3::ZERO, self.spec.air_decel * 0.15 * dt)
                }
            } else if wish_dir.length_squared() > 1e-6 {
                let target = wish_dir * self.spec.max_run_speed;
                move_toward_vec3(current, target, self.spec.air_accel * air_accel_scale * dt)
            } else {
                move_toward_vec3(current, Vec3::ZERO, self.spec.air_decel * dt)
            }
        };

        self.vel.x = next.x;
        self.vel.z = if self.spec.mode_2d { 0.0 } else { next.z };
    }
}

#[inline]
fn move_toward_vec3(current: Vec3, target: Vec3, max_delta: f32) -> Vec3 {
    let diff = target - current;
    let dist_sq = diff.length_squared();
    if dist_sq <= max_delta * max_delta {
        target
    } else {
        current + diff / dist_sq.sqrt() * max_delta
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const DT: f32 = 1.0 / 60.0;

    fn flat_ground_world() -> PlatformerAabbWorld {
        let mut world = PlatformerAabbWorld::new();
        world.add_box(
            Vec3::new(-100.0, -2.0, -100.0),
            Vec3::new(100.0, 0.0, 100.0),
        );
        world
    }

    fn run_jump_arc_and_measure_peak(
        ctrl: &mut PlatformerPrecisionController,
        world: &PlatformerAabbWorld,
        move_dir: Vec3,
        hold_jump: bool,
        crouch: bool,
    ) -> (AcrobaticJumpState, f32, f32) {
        let start_x = ctrl.pos.x;
        let first = ctrl.step(
            world,
            &PlatformerInput {
                move_dir,
                jump_pressed: true,
                jump_held: hold_jump,
                crouch,
                dive_pressed: false,
            },
            DT,
        );
        let launched_state = first.jump_state;
        let mut peak_y = first.pos.y;

        for _ in 0..180 {
            let res = ctrl.step(
                world,
                &PlatformerInput {
                    move_dir,
                    jump_pressed: false,
                    jump_held: hold_jump,
                    crouch: false,
                    dive_pressed: false,
                },
                DT,
            );
            peak_y = peak_y.max(res.pos.y);
            if res.grounded {
                break;
            }
        }

        (launched_state, peak_y, ctrl.pos.x - start_x)
    }

    #[test]
    fn single_double_triple_jump_escalation_and_8_tick_grace_expiry() {
        let world = flat_ground_world();
        let mut ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);

        // Build horizontal speed above `triple_jump_min_speed` (4.0 m/s).
        for _ in 0..15 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        assert!(ctrl.vel.x >= ctrl.spec.triple_jump_min_speed);

        // 1. SingleJump -> land.
        let (state1, peak1, _) =
            run_jump_arc_and_measure_peak(&mut ctrl, &world, Vec3::X, true, false);
        assert_eq!(state1, AcrobaticJumpState::SingleJump);
        assert!(ctrl.grounded);
        assert_eq!(ctrl.chain_grace_ticks, 8);

        // 2. Chain within 8-tick grace (wait 4 grounded ticks) -> DoubleJump.
        for _ in 0..4 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        let (state2, peak2, _) =
            run_jump_arc_and_measure_peak(&mut ctrl, &world, Vec3::X, true, false);
        assert_eq!(state2, AcrobaticJumpState::DoubleJump);
        assert!(
            peak2 > peak1,
            "DoubleJump peak ({peak2}) must exceed SingleJump peak ({peak1})"
        );

        // 3. Chain within 8-tick grace while running fast -> TripleJump + forward flip!
        let first_triple = ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(first_triple.jump_state, AcrobaticJumpState::TripleJump);
        assert!(ctrl.is_forward_flipping);
        let mut peak3 = first_triple.pos.y;
        for _ in 0..180 {
            let res = ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
                DT,
            );
            peak3 = peak3.max(res.pos.y);
            if res.grounded {
                break;
            }
        }
        assert!(
            peak3 > peak2,
            "TripleJump peak ({peak3}) must exceed DoubleJump peak ({peak2})"
        );
        assert!(!ctrl.is_forward_flipping);

        // 4. Verify 8-tick grace window expires cleanly on tick 9 after landing.
        let (s_a, _, _) = run_jump_arc_and_measure_peak(&mut ctrl, &world, Vec3::X, true, false);
        assert_eq!(s_a, AcrobaticJumpState::SingleJump);
        for _ in 0..8 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        assert_eq!(ctrl.chain_grace_ticks, 0);
        let after_expiry = ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(after_expiry.jump_state, AcrobaticJumpState::SingleJump);

        // 5. Verify TripleJump requires horizontal speed >= `triple_jump_min_speed`.
        let mut slow_ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);
        run_jump_arc_and_measure_peak(&mut slow_ctrl, &world, Vec3::ZERO, true, false);
        let (slow_double, _, _) =
            run_jump_arc_and_measure_peak(&mut slow_ctrl, &world, Vec3::ZERO, true, false);
        assert_eq!(slow_double, AcrobaticJumpState::DoubleJump);
        let slow_third = slow_ctrl.step(
            &world,
            &PlatformerInput::new_3d(0.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(slow_third.jump_state, AcrobaticJumpState::SingleJump);
    }

    #[test]
    fn long_jump_crouch_slide_boosts_horizontal_speed_over_single_jump() {
        let world = flat_ground_world();
        let mut single_ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);
        let mut long_ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);

        for _ in 0..20 {
            let inp = PlatformerInput::new_3d(1.0, 0.0, false, false, false, false);
            single_ctrl.step(&world, &inp, DT);
            long_ctrl.step(&world, &inp, DT);
        }

        let (single_state, single_peak, single_dist) =
            run_jump_arc_and_measure_peak(&mut single_ctrl, &world, Vec3::X, true, false);
        assert_eq!(single_state, AcrobaticJumpState::SingleJump);

        let long_takeoff = long_ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, true, false),
            DT,
        );
        assert_eq!(long_takeoff.jump_state, AcrobaticJumpState::LongJump);
        assert!(
            long_takeoff.vel.x > single_ctrl.spec.max_run_speed * 1.4,
            "LongJump horizontal speed ({}) should reflect ~1.5x boost over run speed ({})",
            long_takeoff.vel.x,
            single_ctrl.spec.max_run_speed
        );

        let mut long_peak = long_takeoff.pos.y;
        for _ in 0..180 {
            let res = long_ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
                DT,
            );
            long_peak = long_peak.max(res.pos.y);
            if res.grounded {
                break;
            }
        }
        let long_dist = long_ctrl.pos.x;

        assert!(long_peak < single_peak);
        assert!(
            long_dist > single_dist * 1.25,
            "LongJump distance ({long_dist}) should noticeably outpace SingleJump distance ({single_dist})"
        );
    }

    #[test]
    fn sideflip_triggers_on_sharp_reversal_skid_and_reverses_velocity() {
        let world = flat_ground_world();
        let mut ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);

        // Accelerate along +X above sideflip_min_speed.
        for _ in 0..20 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        assert!(ctrl.vel.x > ctrl.spec.sideflip_min_speed);

        // Skid with >135 deg stick reversal (-X) for 2 ticks, then jump!
        for _ in 0..2 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(-1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        assert!(ctrl.skid_reversal_ticks > 0);

        let sideflip = ctrl.step(
            &world,
            &PlatformerInput::new_3d(-1.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(sideflip.jump_state, AcrobaticJumpState::Sideflip);
        assert!(
            sideflip.vel.x < -4.0,
            "Sideflip should reverse horizontal velocity"
        );
        assert!(
            sideflip.vel.y > ctrl.spec.single_jump_impulse * 1.25,
            "Sideflip vertical impulse ({}) should exceed SingleJump ({})",
            sideflip.vel.y,
            ctrl.spec.single_jump_impulse
        );

        // Verify a 90 deg turn (+Z) does NOT falsely trigger Sideflip.
        let mut turn90_ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);
        for _ in 0..20 {
            turn90_ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        let jump90 = turn90_ctrl.step(
            &world,
            &PlatformerInput::new_3d(0.0, 1.0, true, true, false, false),
            DT,
        );
        assert_eq!(jump90.jump_state, AcrobaticJumpState::SingleJump);
    }

    #[test]
    fn wall_kick_5_tick_window_reflects_and_preserves_vertical_gain() {
        let mut world = flat_ground_world();
        // Vertical wall at x = 2.0
        world.add_box(Vec3::new(2.0, 0.0, -5.0), Vec3::new(3.0, 8.0, 5.0));

        let mut ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(0.8, 0.0, 0.0),
        );

        // Run toward wall, jump, and contact wall while rising.
        for _ in 0..8 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, false, false),
            DT,
        );

        let mut hit_wall = false;
        for _ in 0..20 {
            let res = ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
                DT,
            );
            if res.sweep_report.wall_hit_this_tick {
                hit_wall = true;
                break;
            }
        }
        assert!(hit_wall, "Player must hit wall while airborne");
        assert_eq!(ctrl.wall_kick_grace_ticks, 5);

        // Release stick for 3 ticks (still inside the 5-tick wall-kick reflection window).
        for _ in 0..3 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(0.0, 0.0, false, true, false, false),
                DT,
            );
        }
        assert_eq!(ctrl.wall_kick_grace_ticks, 2);
        let pre_kick_vy = ctrl.vel.y;

        let kick = ctrl.step(
            &world,
            &PlatformerInput::new_3d(0.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(kick.jump_state, AcrobaticJumpState::WallKick);
        assert!(
            kick.vel.x <= -ctrl.spec.wall_kick_horizontal_speed + 0.1,
            "WallKick must reflect away from +X wall (got vel.x = {})",
            kick.vel.x
        );
        assert!(
            kick.vel.y >= pre_kick_vy.max(ctrl.spec.wall_kick_vertical_impulse),
            "WallKick must preserve/build vertical gain (pre={pre_kick_vy}, post={})",
            kick.vel.y
        );

        // Verify 5-tick window expires after 5 airborne ticks without wall contact.
        for _ in 0..6 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(0.0, 0.0, false, true, false, false),
                DT,
            );
        }
        assert_eq!(ctrl.wall_kick_grace_ticks, 0);
    }

    #[test]
    fn dive_converts_into_dive_rollout_on_touchdown() {
        let world = flat_ground_world();
        let mut ctrl =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);

        ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, false, false),
            DT,
        );
        for _ in 0..5 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
                DT,
            );
        }

        let dive = ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, false, false, false, true),
            DT,
        );
        assert_eq!(dive.jump_state, AcrobaticJumpState::Dive);
        assert!(dive.vel.x >= ctrl.spec.dive_horizontal_speed - 0.1);

        let mut entered_rollout = false;
        for _ in 0..120 {
            let res = ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
            if res.jump_state == AcrobaticJumpState::DiveRollout {
                entered_rollout = true;
                assert!(res.grounded);
                assert!(res.vel.x >= ctrl.spec.dive_rollout_min_speed - 0.5);
                break;
            }
        }
        assert!(
            entered_rollout,
            "Dive must convert to DiveRollout on landing"
        );

        // Rollout completes back to Grounded after `dive_rollout_duration_ticks`.
        for _ in 0..(ctrl.spec.dive_rollout_duration_ticks as usize + 2) {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(0.0, 0.0, false, false, false, false),
                DT,
            );
        }
        assert_eq!(ctrl.jump_state, AcrobaticJumpState::Grounded);
    }

    #[test]
    fn quarter_step_sweeps_prevent_thin_wall_tunneling_at_high_speed() {
        let mut world = flat_ground_world();
        // Paper-thin 4 cm wall at x in [2.00, 2.04].
        world.add_box(Vec3::new(2.00, 0.0, -5.0), Vec3::new(2.04, 6.0, 5.0));

        let mut ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(0.0, 0.0, 0.0),
        );
        ctrl.vel = Vec3::new(45.0, 0.0, 0.0);

        for _ in 0..30 {
            let report = ctrl.step_quarter_sweeps(&world, DT, 1.0, Vec3::X);
            assert_eq!(report.quarter_steps_executed, 4);
            assert!(
                ctrl.pos.x + ctrl.spec.capsule_radius <= 2.00 + 1e-3,
                "Player tunneled past thin wall! pos.x = {}",
                ctrl.pos.x
            );
        }
    }

    #[test]
    fn ceiling_corner_nudge_preserves_upward_velocity_while_center_bonks() {
        // Overhead ceiling block starting at x = 0.0, y = 3.0.
        let mut world = flat_ground_world();
        world.add_box(Vec3::new(0.0, 3.0, -2.0), Vec3::new(2.0, 4.0, 2.0));

        // Case A: 3D edge clip of 0.10 m (<= 0.22 m) on outer left edge x = 0.0.
        // Player at x = -0.25 has right edge at -0.25 + 0.35 = +0.10 m inside block.
        let mut edge_ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(-0.25, 1.25, 0.0),
        );
        edge_ctrl.grounded = false;
        edge_ctrl.vel = Vec3::new(0.0, 8.0, 0.0);

        let report = edge_ctrl.step_quarter_sweeps(&world, DT, 1.0, Vec3::ZERO);
        assert!(
            report.ceiling_nudged,
            "Expected Celeste ceiling corner nudge"
        );
        assert!(!report.ceiling_bonked);
        assert!(
            edge_ctrl.vel.y > 7.0,
            "Upward velocity must be preserved after corner nudge (got {})",
            edge_ctrl.vel.y
        );
        assert!(
            edge_ctrl.pos.x + edge_ctrl.spec.capsule_radius <= 0.0 + 1e-3,
            "Player must be nudged clear of overhead edge"
        );

        // Case B: 2D corner nudge check.
        let mut ctrl_2d = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_2d(),
            Vec3::new(-0.27, 1.25, 0.0), // 0.08 m clip <= 0.15 m 2D nudge
        );
        ctrl_2d.grounded = false;
        ctrl_2d.vel = Vec3::new(0.0, 8.0, 0.0);
        let rep_2d = ctrl_2d.step_quarter_sweeps(&world, DT, 1.0, Vec3::ZERO);
        assert!(rep_2d.ceiling_nudged);
        assert!(ctrl_2d.vel.y > 7.0);
        assert_eq!(ctrl_2d.pos.z, 0.0);

        // Case C: Deep center hit (0.80 m from either edge > 0.22 m) must bonk cleanly.
        let mut center_ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(1.0, 1.25, 0.0),
        );
        center_ctrl.grounded = false;
        center_ctrl.vel = Vec3::new(0.0, 8.0, 0.0);
        let bonk_rep = center_ctrl.step_quarter_sweeps(&world, DT, 0.0, Vec3::ZERO);
        assert!(bonk_rep.ceiling_bonked);
        assert!(!bonk_rep.ceiling_nudged);
        assert_eq!(center_ctrl.vel.y, 0.0);

        let mut center_grav_ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(1.0, 1.25, 0.0),
        );
        center_grav_ctrl.grounded = false;
        center_grav_ctrl.vel = Vec3::new(0.0, 8.0, 0.0);
        let bonk_grav_rep = center_grav_ctrl.step_quarter_sweeps(&world, DT, 1.0, Vec3::ZERO);
        assert!(bonk_grav_rep.ceiling_bonked);
        assert!(!bonk_grav_rep.ceiling_nudged);
        assert!(center_grav_ctrl.vel.y <= 0.0);
    }

    #[test]
    fn ledge_clip_upward_step_nudge_clears_platform_lip_in_air() {
        let mut world = flat_ground_world();
        // Elevated platform at x in [2.0, 6.0], top at y = 1.50.
        world.add_box(Vec3::new(2.0, 0.0, -3.0), Vec3::new(6.0, 1.50, 3.0));

        // Airborne player approaching at y = 1.36 (0.14 m below lip <= 0.22 m) at 10 m/s.
        let mut ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(1.55, 1.36, 0.0),
        );
        ctrl.grounded = false;
        ctrl.vel = Vec3::new(10.0, 0.0, 0.0);

        let mut nudged = false;
        for _ in 0..6 {
            let rep = ctrl.step_quarter_sweeps(&world, DT, 0.0, Vec3::X);
            if rep.ledge_nudged {
                nudged = true;
            }
        }
        assert!(nudged, "Airborne ledge-clip upward nudge should trigger");
        assert!(ctrl.pos.y >= 1.50 - 1e-4);
        assert!(
            ctrl.vel.x >= 9.5,
            "Ledge nudge must preserve horizontal speed (got {})",
            ctrl.vel.x
        );
    }

    #[test]
    fn apex_hang_gravity_halving_extends_hang_time_and_boosts_air_accel() {
        let world = flat_ground_world();

        // Compare apex hang enabled (0.5x gravity, 1.25x air accel) vs disabled (1.0x / 1.0x).
        let mut apex_spec = PlatformerFeelSpec::preset_3d();
        let mut plain_spec = PlatformerFeelSpec::preset_3d();
        plain_spec.apex_gravity_scale = 1.0;
        plain_spec.apex_air_accel_scale = 1.0;

        let mut apex_ctrl = PlatformerPrecisionController::new(apex_spec, Vec3::ZERO);
        let mut plain_ctrl = PlatformerPrecisionController::new(plain_spec, Vec3::ZERO);

        apex_ctrl.step(
            &world,
            &PlatformerInput::new_3d(0.0, 0.0, true, true, false, false),
            DT,
        );
        plain_ctrl.step(
            &world,
            &PlatformerInput::new_3d(0.0, 0.0, true, true, false, false),
            DT,
        );

        let mut apex_hang_ticks = 0u32;
        let mut plain_band_ticks = 0u32;
        let mut apex_peak = 0.0_f32;
        let mut plain_peak = 0.0_f32;

        for _ in 0..120 {
            let a = apex_ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
                DT,
            );
            let p = plain_ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
                DT,
            );
            if a.apex_hang_active {
                apex_hang_ticks += 1;
                assert!((a.effective_gravity_scale - 0.5).abs() < 1e-5);
            }
            if !p.grounded && p.vel.y.abs() <= plain_spec.apex_speed_band {
                plain_band_ticks += 1;
            }
            apex_peak = apex_peak.max(a.pos.y);
            plain_peak = plain_peak.max(p.pos.y);
            if a.grounded && p.grounded {
                break;
            }
        }

        assert!(
            apex_hang_ticks >= plain_band_ticks + 5,
            "0.5x apex gravity should roughly double apex hang ticks (apex={apex_hang_ticks}, plain={plain_band_ticks})"
        );
        assert!(apex_peak > plain_peak);

        // Directly verify 1.25x horizontal air accel boost while in apex band.
        apex_spec.gravity = 0.0;
        let mut in_band = PlatformerPrecisionController::new(apex_spec, Vec3::new(0.0, 2.0, 0.0));
        in_band.grounded = false;
        in_band.vel = Vec3::new(0.0, 0.5, 0.0); // inside apex_speed_band (2.0)

        let mut out_band = PlatformerPrecisionController::new(apex_spec, Vec3::new(0.0, 2.0, 0.0));
        out_band.grounded = false;
        out_band.vel = Vec3::new(0.0, 6.0, 0.0); // outside apex_speed_band (2.0)

        let res_in = in_band.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
            DT,
        );
        let res_out = out_band.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, false, true, false, false),
            DT,
        );
        assert!(res_in.apex_hang_active);
        assert!(!res_out.apex_hang_active);
        assert!((res_in.vel.x / res_out.vel.x - 1.25).abs() < 1e-4);

        // Verify variable jump-cut (`release_gravity_mult`).
        let mut short_hop =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);
        let mut full_hop =
            PlatformerPrecisionController::new(PlatformerFeelSpec::preset_3d(), Vec3::ZERO);
        let (_, short_peak, _) =
            run_jump_arc_and_measure_peak(&mut short_hop, &world, Vec3::ZERO, false, false);
        let (_, full_peak, _) =
            run_jump_arc_and_measure_peak(&mut full_hop, &world, Vec3::ZERO, true, false);
        assert!(short_peak < full_peak * 0.75);
    }

    #[test]
    fn coyote_time_and_jump_buffer_activation_and_expiry() {
        let mut world = PlatformerAabbWorld::new();
        // Ledge ending at x = 1.0, plus lower floor at y = -5.0.
        world.add_box(Vec3::new(-5.0, -1.0, -5.0), Vec3::new(1.0, 0.0, 5.0));
        world.add_box(Vec3::new(-10.0, -6.0, -10.0), Vec3::new(20.0, -5.0, 10.0));

        // 1. Coyote Time: walk off ledge, wait 4 ticks (<= coyote_ticks = 6), then jump.
        let mut coyote_ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(1.25, 0.0, 0.0),
        );
        coyote_ctrl.vel = Vec3::new(6.0, 0.0, 0.0);
        // Step off edge.
        let off = coyote_ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
            DT,
        );
        assert!(!off.grounded);
        assert_eq!(coyote_ctrl.coyote_ticks_remaining, 6);

        for _ in 0..4 {
            coyote_ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        let coyote_jump = coyote_ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(coyote_jump.jump_state, AcrobaticJumpState::SingleJump);
        assert!(coyote_jump.vel.y > 9.0);

        // Coyote expiry: wait 7 ticks (> 6) -> jump does NOT fire.
        let mut expired_ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(1.4, 0.0, 0.0),
        );
        for _ in 0..8 {
            expired_ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
        }
        assert_eq!(expired_ctrl.coyote_ticks_remaining, 0);
        let late_jump = expired_ctrl.step(
            &world,
            &PlatformerInput::new_3d(1.0, 0.0, true, true, false, false),
            DT,
        );
        assert_eq!(late_jump.jump_state, AcrobaticJumpState::AirborneFall);
        assert!(late_jump.vel.y < 0.0);

        // 2. Jump Buffer: falling toward flat ground, press jump 3 ticks early -> fires on touchdown!
        let flat = flat_ground_world();
        let mut buf_ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(0.0, 0.35, 0.0),
        );
        buf_ctrl.grounded = false;
        buf_ctrl.jump_state = AcrobaticJumpState::AirborneFall;
        buf_ctrl.vel = Vec3::new(0.0, -6.0, 0.0);

        let pressed = buf_ctrl.step(
            &flat,
            &PlatformerInput::new_3d(0.0, 0.0, true, true, false, false),
            DT,
        );
        assert!(!pressed.grounded);
        assert_eq!(buf_ctrl.jump_buffer_ticks_remaining, 7);

        let mut bounced = false;
        for _ in 0..7 {
            let res = buf_ctrl.step(
                &flat,
                &PlatformerInput::new_3d(0.0, 0.0, false, true, false, false),
                DT,
            );
            if res.jump_state == AcrobaticJumpState::SingleJump && res.vel.y > 8.0 {
                bounced = true;
                break;
            }
        }
        assert!(
            bounced,
            "Buffered jump must fire automatically upon landing"
        );
    }

    #[test]
    fn surface_categorization_walks_ramps_and_blocks_steep_cliffs() {
        let mut world = flat_ground_world();
        // Gentle 26.5 deg ramp (+X from 1..5, y 0..2) leading onto an upper deck (5..10, y=2).
        world.add_ramp(RampBox {
            min_xz: [1.0, -2.0],
            max_xz: [5.0, 2.0],
            base_y: 0.0,
            start_y: 0.0,
            end_y: 2.0,
            axis: RampAxis::PosX,
        });
        world.add_box(Vec3::new(5.0, 0.0, -2.0), Vec3::new(10.0, 2.0, 2.0));

        let mut ctrl = PlatformerPrecisionController::new(
            PlatformerFeelSpec::preset_3d(),
            Vec3::new(0.0, 0.0, 0.0),
        );
        // Walk uphill onto the upper deck.
        for _ in 0..45 {
            let res = ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.0, false, false, false, false),
                DT,
            );
            assert!(
                res.grounded,
                "Player should stay grounded walking up gentle ramp"
            );
        }
        assert!(
            (ctrl.pos.y - 2.0).abs() < 1e-3,
            "Player should reach upper deck y=2.0 (got {})",
            ctrl.pos.y
        );

        // Walk back downhill using floor_snap_length without losing ground contact.
        for _ in 0..50 {
            let res = ctrl.step(
                &world,
                &PlatformerInput::new_3d(-1.0, 0.0, false, false, false, false),
                DT,
            );
            assert!(
                res.grounded,
                "Player should snap smoothly walking down gentle ramp"
            );
        }
        assert!(ctrl.pos.y < 1.0);

        // Verify steep 70 deg normal categorizes as Wall, gentle 25 deg as Floor, overhead as Ceiling.
        let spec = PlatformerFeelSpec::preset_3d();
        let gentle_n = Vec3::new(-0.422_618, 0.906_308, 0.0).normalize();
        let steep_n = Vec3::new(-0.939_693, 0.342_020, 0.0).normalize();
        let ceil_n = Vec3::new(0.0, -0.95, 0.0).normalize();
        assert_eq!(spec.categorize_normal(gentle_n), SurfaceCategory::Floor);
        assert_eq!(spec.categorize_normal(steep_n), SurfaceCategory::Wall);
        assert_eq!(spec.categorize_normal(ceil_n), SurfaceCategory::Ceiling);
    }

    #[test]
    fn feel_spec_knobs_and_bit_exact_rollback_snapshot() {
        let spec = PlatformerFeelSpec::default();
        let knobs = spec.to_feel_spec_knobs();
        assert!(knobs.len() >= 25);

        let mut seen_keys = BTreeSet::new();
        for knob in &knobs {
            assert!(
                seen_keys.insert(knob.key.clone()),
                "Duplicate key: {}",
                knob.key
            );
            assert!(knob.key.starts_with("platformer."));
            assert!(knob.min <= knob.default_value && knob.default_value <= knob.max);
        }

        // Bit-exact rollback determinism test across jumps, dives, and wall kicks.
        let mut world = flat_ground_world();
        world.add_box(Vec3::new(3.0, 0.0, -4.0), Vec3::new(4.0, 6.0, 4.0));

        let mut ctrl = PlatformerPrecisionController::new(spec, Vec3::ZERO);
        for tick in 0..25 {
            let jump_pressed = tick == 5;
            let dive_pressed = tick == 18;
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(1.0, 0.25, jump_pressed, tick < 18, false, dive_pressed),
                DT,
            );
        }

        let snap = ctrl.capture_snapshot();
        let snap_hash = snap.state_hash();

        // Simulate 40 forward ticks (reference branch).
        for tick in 25..65 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(
                    if tick % 12 < 6 { 1.0 } else { -0.5 },
                    0.0,
                    tick % 10 == 0,
                    true,
                    false,
                    false,
                ),
                DT,
            );
        }
        let end_snap_a = ctrl.capture_snapshot();

        // Rollback and verify bit-exact restoration + identical re-simulation hash.
        ctrl.restore_snapshot(snap);
        let restored = ctrl.capture_snapshot();
        assert!(snap.bit_exact_eq(&restored));
        assert_eq!(snap_hash, restored.state_hash());

        for tick in 25..65 {
            ctrl.step(
                &world,
                &PlatformerInput::new_3d(
                    if tick % 12 < 6 { 1.0 } else { -0.5 },
                    0.0,
                    tick % 10 == 0,
                    true,
                    false,
                    false,
                ),
                DT,
            );
        }
        let end_snap_b = ctrl.capture_snapshot();
        assert!(end_snap_a.bit_exact_eq(&end_snap_b));
        assert_eq!(end_snap_a.state_hash(), end_snap_b.state_hash());
    }
}
