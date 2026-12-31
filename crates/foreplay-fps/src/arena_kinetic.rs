//! All-Time FPS Movement & Gunfeel Perfection Toolkit (`foreplay-fps::arena_kinetic`).
//!
//! Clean-room `MPL-2.0` synthesis combining the strongest movement, gunfeel, input-parity,
//! and combat-loop mechanics from `Quake III`, `Valve Source`, `Titanfall 2`,
//! `CoD Modern Warfare` (and `_refs/Claude-of-Duty`), `Halo`, and `DOOM Eternal`:
//!
//! - [`accelerate_wishdir`] & [`KineticAirController`]: Canonical dot-product projection
//!   clamping (`add_speed = wish_speed - current_proj`) enabling emergent speed gain via
//!   ~90° air-strafing, paired with a bunnyhop / slide-hop ground-friction bypass window
//!   (`bhop_grace_ticks`) and double-jump charge management.
//! - [`WallRunState`]: Titanfall-style planar & curved side-wall latch in mid-air,
//!   duration-dependent gravity reduction curve, `±15°` camera bank tilt, look-away +
//!   outward-normal jump-off speed boost, same-wall re-latch cooldown, and double-jump reset.
//! - [`DualRecoilRig`]: CoD Modern Warfare dual-layer recoil strictly decoupling
//!   `gun_kick` / `view_kick` (deterministic sustained-fire aim-ray climb + auto-centering
//!   spring) from `visual_weapon_kick` (high-frequency optic/receiver bounce that feels punchy
//!   without blinding aim).
//! - [`TacSprintState`]: Double-tap super-sprint stamina pool (`tac_sprint_stamina`) with
//!   distinct `sprint_to_fire_ms` vs. `tac_sprint_to_fire_ms` weapon-raise gates, cancelable
//!   by slide.
//! - [`AimAssistEnvelope`]: Precision input-parity assist gated on [`InputDeviceKind`] —
//!   guaranteed exact `0.0` modification on [`InputDeviceKind::MouseKeyboard`], while offering
//!   `FeelSpecKnob`-tunable reticle adhesion friction, rotational assist, and bounded
//!   bullet-magnetism cone within optimal range for [`InputDeviceKind::Gamepad`].
//! - [`GloryStaggerState`]: DOOM Eternal push-forward stagger meter with weakpoint break
//!   bonus and close-range execution window rewarding armor, health, and ammo drops.

use bevy_ecs::prelude::Component;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::FpsError;
use crate::ballistics::{BallisticTarget, HitZone};
use crate::finite_math::{safe_clamp_f32, safe_dt, sanitize_vec2, sanitize_vec3};

const MAX_SPRING_SUB_DT: f32 = 1.0 / 360.0;
const EPS_ZERO: f32 = 1e-6;

// ============================================================================
// 1. Quake III / Valve Source / Titanfall 2 Kinetic Integrator
// ============================================================================

/// Canonical Quake III / Valve Source `PM_Accelerate` wish-direction integrator.
///
/// Computes `current_proj = vel.dot(wish_dir)` and clamps additive speed by
/// `add_speed = wish_speed - current_proj`. When `wish_dir` is ~90° to `vel`,
/// `current_proj ≈ 0`, allowing authentic emergent horizontal speed gain without
/// straight-line mid-air acceleration above `wish_speed`.
#[must_use]
pub fn accelerate_wishdir(vel: Vec3, wish_dir: Vec3, wish_speed: f32, accel: f32, dt: f32) -> Vec3 {
    let vel = sanitize_vec3(vel, Vec3::ZERO);
    let dt = safe_dt(dt, 10.0);
    if !wish_dir.is_finite() || !wish_speed.is_finite() || !accel.is_finite() {
        return vel;
    }
    let wish = wish_dir.normalize_or_zero();
    if wish.length_squared() < EPS_ZERO || wish_speed <= 0.0 || accel <= 0.0 || dt <= 0.0 {
        return vel;
    }
    let current_proj = vel.dot(wish);
    let add_speed = wish_speed - current_proj;
    if add_speed <= 0.0 {
        return vel;
    }
    let accel_speed = (accel * wish_speed * dt).min(add_speed);
    vel + wish * accel_speed
}

/// Applies Quake/Source ground friction exclusively to the horizontal XZ velocity.
fn apply_ground_friction_xz(vel: Vec3, friction: f32, stop_speed: f32, dt: f32) -> Vec3 {
    let vel = sanitize_vec3(vel, Vec3::ZERO);
    let dt = safe_dt(dt, 10.0);
    if !friction.is_finite() || !stop_speed.is_finite() {
        return vel;
    }
    let horiz = Vec3::new(vel.x, 0.0, vel.z);
    let speed = horiz.length();
    if speed <= 1e-4 || friction <= 0.0 || dt <= 0.0 {
        return Vec3::new(0.0, vel.y, 0.0);
    }
    let control = speed.max(stop_speed.max(0.0));
    let drop = control * friction * dt;
    let new_speed = (speed - drop).max(0.0);
    let scale = new_speed / speed;
    Vec3::new(vel.x * scale, vel.y, vel.z * scale)
}

/// Tunable configuration for [`KineticAirController`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineticAirConfig {
    /// Maximum ground run speed (m/s).
    pub ground_wish_speed: f32,
    /// Ground acceleration factor used with `accelerate_wishdir`.
    pub ground_accel: f32,
    /// Ground friction deceleration rate (1/s).
    pub ground_friction: f32,
    /// Minimum control speed floor for ground friction (m/s).
    pub stop_speed: f32,
    /// Air wish speed passed to `accelerate_wishdir` before `air_wish_speed_cap` (m/s).
    pub air_wish_speed: f32,
    /// Optional Source-style cap on `air_wish_speed` (`0.0` = uncapped). Keeps W-key straight
    /// mid-air speed capped while allowing ~90° air-strafing gain.
    pub air_wish_speed_cap: f32,
    /// Air acceleration multiplier (`sv_airaccelerate` equivalent).
    pub air_accel: f32,
    /// Upward jump impulse velocity (m/s).
    pub jump_speed: f32,
    /// Upward double-jump impulse velocity (m/s).
    pub double_jump_speed: f32,
    /// Number of mid-air double jumps allowed before touching ground or latching a wall.
    pub max_double_jumps: u8,
    /// Downward gravitational acceleration magnitude (m/s^2). Set `0.0` if external physics applies gravity.
    pub gravity: f32,
    /// Number of grounded landing ticks where ground friction is bypassed for bunnyhops & slide-hops.
    pub bhop_grace_ticks: u32,
    /// Jump input buffer window in ticks before landing.
    pub jump_buffer_ticks: u32,
    /// Extra horizontal speed burst granted when jumping out of a crouch slide-hop (m/s).
    pub slide_hop_boost: f32,
    /// Hard horizontal speed ceiling (m/s) preventing unbounded physics overflow.
    pub max_horizontal_speed: f32,
}

impl Default for KineticAirConfig {
    fn default() -> Self {
        Self {
            ground_wish_speed: 7.0,
            ground_accel: 10.0,
            ground_friction: 6.0,
            stop_speed: 2.5,
            air_wish_speed: 7.0,
            air_wish_speed_cap: 3.0,
            air_accel: 24.0,
            jump_speed: 6.4,
            double_jump_speed: 6.8,
            max_double_jumps: 1,
            gravity: 20.0,
            bhop_grace_ticks: 3,
            jump_buffer_ticks: 4,
            slide_hop_boost: 0.45,
            max_horizontal_speed: 28.0,
        }
    }
}

/// Per-tick input for [`KineticAirController::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KineticAirInput {
    /// Desired horizontal movement direction in world XZ (normalized or zero).
    #[serde(with = "crate::serde_vec3")]
    pub wish_dir: Vec3,
    pub grounded: bool,
    pub jump_pressed: bool,
    pub crouch_held: bool,
    /// When true (e.g., during an active wall-run), mid-air double-jump consumption is suppressed.
    pub suppress_double_jump: bool,
}

/// Per-tick diagnostics returned by [`KineticAirController::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineticAirTickResult {
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    pub horizontal_speed: f32,
    pub jumped: bool,
    pub double_jumped: bool,
    pub slide_hopped: bool,
    pub friction_bypassed: bool,
    pub airborne_after_step: bool,
}

/// Deterministic Quake III / Valve Source / Titanfall 2 kinetic movement integrator.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineticAirController {
    pub config: KineticAirConfig,
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    pub was_grounded: bool,
    pub bhop_grace_remaining: u32,
    pub jump_buffer_remaining: u32,
    pub double_jumps_remaining: u8,
    pub last_friction_bypassed: bool,
}

impl Default for KineticAirController {
    fn default() -> Self {
        Self::new(KineticAirConfig::default())
    }
}

impl KineticAirController {
    /// Creates a new [`KineticAirController`] at rest.
    #[must_use]
    pub fn new(config: KineticAirConfig) -> Self {
        let dj = config.max_double_jumps;
        Self {
            config,
            velocity: Vec3::ZERO,
            was_grounded: true,
            bhop_grace_remaining: 0,
            jump_buffer_remaining: 0,
            double_jumps_remaining: dj,
            last_friction_bypassed: false,
        }
    }

    /// Resets mid-air double-jump charges (called automatically when attaching to a wall-run).
    pub fn on_wall_run_attach(&mut self) {
        self.double_jumps_remaining = self.config.max_double_jumps;
    }

    /// Current horizontal speed in the XZ plane (m/s).
    #[must_use]
    pub fn horizontal_speed(&self) -> f32 {
        Vec2::new(self.velocity.x, self.velocity.z).length()
    }

    /// Advances kinetic ground/air integration by `dt` seconds.
    pub fn step(&mut self, dt: f32, input: KineticAirInput) -> KineticAirTickResult {
        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return KineticAirTickResult {
                velocity: self.velocity,
                horizontal_speed: self.horizontal_speed(),
                jumped: false,
                double_jumped: false,
                slide_hopped: false,
                friction_bypassed: false,
                airborne_after_step: !input.grounded,
            };
        }

        let wish_xz = Vec3::new(input.wish_dir.x, 0.0, input.wish_dir.z).normalize_or_zero();
        let just_landed = !self.was_grounded && input.grounded;

        if just_landed {
            self.bhop_grace_remaining = self.config.bhop_grace_ticks;
            self.double_jumps_remaining = self.config.max_double_jumps;
        }

        if input.jump_pressed {
            self.jump_buffer_remaining = self.config.jump_buffer_ticks.max(1);
        } else {
            self.jump_buffer_remaining = self.jump_buffer_remaining.saturating_sub(1);
        }

        let mut jumped = false;
        let mut double_jumped = false;
        let mut slide_hopped = false;
        let mut friction_bypassed = false;
        let mut airborne_after_step = !input.grounded;

        if input.grounded {
            let wants_jump = input.jump_pressed || self.jump_buffer_remaining > 0;
            let in_grace = self.bhop_grace_remaining > 0;

            if wants_jump {
                // Frame-perfect landing jumps OR jumps within `bhop_grace_ticks` bypass ground friction.
                friction_bypassed = in_grace || input.jump_pressed;
                if !friction_bypassed {
                    self.velocity = apply_ground_friction_xz(
                        self.velocity,
                        self.config.ground_friction,
                        self.config.stop_speed,
                        dt,
                    );
                }
                self.velocity.y = self.config.jump_speed;
                self.jump_buffer_remaining = 0;
                self.bhop_grace_remaining = 0;
                jumped = true;
                airborne_after_step = true;

                // Titanfall slide-hop: jumping while crouched preserves overspeed and adds subtle burst.
                if input.crouch_held {
                    let horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
                    let speed = horiz.length();
                    if speed >= self.config.ground_wish_speed * 0.9
                        && self.config.slide_hop_boost > 0.0
                    {
                        let dir = horiz / speed;
                        let new_speed = (speed + self.config.slide_hop_boost)
                            .min(self.config.max_horizontal_speed);
                        self.velocity.x = dir.x * new_speed;
                        self.velocity.z = dir.z * new_speed;
                        slide_hopped = true;
                    }
                }

                // Air-accelerate on the launch frame (Quake `PM_AirMove` after `PM_Jump`).
                let air_wish = self.effective_air_wish_speed();
                self.velocity =
                    accelerate_wishdir(self.velocity, wish_xz, air_wish, self.config.air_accel, dt);
                self.velocity.y -= self.config.gravity * dt;
            } else {
                if in_grace {
                    friction_bypassed = true;
                    self.bhop_grace_remaining -= 1;
                } else {
                    self.velocity = apply_ground_friction_xz(
                        self.velocity,
                        self.config.ground_friction,
                        self.config.stop_speed,
                        dt,
                    );
                }
                self.velocity = accelerate_wishdir(
                    self.velocity,
                    wish_xz,
                    self.config.ground_wish_speed,
                    self.config.ground_accel,
                    dt,
                );
                if self.velocity.y < 0.0 {
                    self.velocity.y = 0.0;
                }
            }
        } else {
            self.bhop_grace_remaining = 0;

            if input.jump_pressed && !input.suppress_double_jump && self.double_jumps_remaining > 0
            {
                self.double_jumps_remaining -= 1;
                self.jump_buffer_remaining = 0;
                self.velocity.y = self.config.double_jump_speed.max(self.velocity.y);
                double_jumped = true;
            }

            let air_wish = self.effective_air_wish_speed();
            self.velocity =
                accelerate_wishdir(self.velocity, wish_xz, air_wish, self.config.air_accel, dt);
            self.velocity.y -= self.config.gravity * dt;
        }

        // Enforce hard horizontal ceiling without touching vertical velocity.
        let horiz_speed = self.horizontal_speed();
        if horiz_speed > self.config.max_horizontal_speed.max(1.0) {
            let s = self.config.max_horizontal_speed.max(1.0) / horiz_speed;
            self.velocity.x *= s;
            self.velocity.z *= s;
        }

        self.was_grounded = input.grounded && !jumped;
        self.last_friction_bypassed = friction_bypassed;

        KineticAirTickResult {
            velocity: self.velocity,
            horizontal_speed: self.horizontal_speed(),
            jumped,
            double_jumped,
            slide_hopped,
            friction_bypassed,
            airborne_after_step,
        }
    }

    fn effective_air_wish_speed(&self) -> f32 {
        if self.config.air_wish_speed_cap > 0.0 {
            self.config
                .air_wish_speed
                .min(self.config.air_wish_speed_cap)
        } else {
            self.config.air_wish_speed
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "arena.air_accel".into(),
                intent: "Quake/Source air acceleration multiplier during air-strafing".into(),
                unit: "1/s".into(),
                min: 1.0,
                max: 100.0,
                default_value: f64::from(self.config.air_accel),
            },
            FeelSpecKnob {
                key: "arena.air_wish_speed_cap".into(),
                intent: "Source-style wish-speed cap for mid-air projection clamping".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 15.0,
                default_value: f64::from(self.config.air_wish_speed_cap),
            },
            FeelSpecKnob {
                key: "arena.bhop_grace_ticks".into(),
                intent: "Grounded landing ticks where friction is bypassed for bhop/slide-hop"
                    .into(),
                unit: "ticks".into(),
                min: 0.0,
                max: 12.0,
                default_value: f64::from(self.config.bhop_grace_ticks),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        let v = value as f32;
        match key {
            "arena.air_accel" => self.config.air_accel = v.clamp(1.0, 100.0),
            "arena.air_wish_speed_cap" => self.config.air_wish_speed_cap = v.clamp(0.0, 15.0),
            "arena.bhop_grace_ticks" => {
                self.config.bhop_grace_ticks = value.round().clamp(0.0, 12.0) as u32;
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

// ============================================================================
// 2. Titanfall 2 Planar / Curved Wall-Run
// ============================================================================

/// Which side of the player a latched wall sits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WallSide {
    Left,
    Right,
}

/// Probe report describing an adjacent vertical/curved wall surface.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallContactProbe {
    /// Logical wall collider or spline segment identifier.
    pub wall_id: u64,
    /// Unit outward normal pointing from the wall surface toward the player.
    #[serde(with = "crate::serde_vec3")]
    pub wall_normal: Vec3,
    /// Clearance distance from the player's capsule surface to the wall (meters).
    pub distance: f32,
}

/// Tunable configuration for [`WallRunState`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallRunConfig {
    /// Maximum wall-run duration before automatic gravity drop-off (seconds).
    pub max_duration_sec: f32,
    /// Minimum horizontal speed required to latch onto a wall (m/s).
    pub min_attach_speed: f32,
    /// Minimum cruise speed maintained while wall-running (m/s).
    pub min_cruise_speed: f32,
    /// Maximum absolute `normal.y` component allowed for a runnable wall.
    pub max_wall_slope_y: f32,
    /// Maximum distance from capsule to wall to initiate/maintain wall-run (m).
    pub max_wall_distance: f32,
    /// Gravity multiplier at the start of a wall-run (`0.0..=1.0`).
    pub min_gravity_scale: f32,
    /// Gravity multiplier near `max_duration_sec` (`0.0..=1.0`).
    pub max_gravity_scale: f32,
    /// Exponent shaping the gravity reduction curve over duration.
    pub gravity_curve_exponent: f32,
    /// Camera bank tilt magnitude in degrees (`±15°`).
    pub camera_bank_deg: f32,
    /// Camera bank interpolation speed (deg/s scale factor).
    pub bank_blend_speed: f32,
    /// Downward vertical velocity damping rate at wall-run entry (1/s).
    pub initial_fall_damp: f32,
    /// Upward velocity granted on wall jump-off (m/s).
    pub jump_off_up_speed: f32,
    /// Speed impulse along the wall's outward normal away from the wall face (m/s).
    pub jump_off_normal_speed: f32,
    /// Additional speed boost granted when looking away from the wall during jump-off (m/s).
    pub jump_off_look_boost_speed: f32,
    /// Cooldown preventing immediate re-latch to the same wall after detaching (seconds).
    pub same_wall_cooldown_sec: f32,
    /// Minimum dot product between successive wall normals to follow a curved wall seamlessly.
    pub curved_continuity_cos: f32,
    /// Inward wall-adhesion bias speed reported to the character controller (m/s).
    pub wall_adhesion_speed: f32,
    /// Base downward gravity magnitude (m/s^2).
    pub gravity: f32,
}

impl Default for WallRunConfig {
    fn default() -> Self {
        Self {
            max_duration_sec: 2.2,
            min_attach_speed: 3.5,
            min_cruise_speed: 8.5,
            max_wall_slope_y: 0.25,
            max_wall_distance: 0.95,
            min_gravity_scale: 0.12,
            max_gravity_scale: 0.68,
            gravity_curve_exponent: 1.6,
            camera_bank_deg: 15.0,
            bank_blend_speed: 12.0,
            initial_fall_damp: 10.0,
            jump_off_up_speed: 7.4,
            jump_off_normal_speed: 5.5,
            jump_off_look_boost_speed: 4.5,
            same_wall_cooldown_sec: 0.45,
            curved_continuity_cos: 0.75,
            wall_adhesion_speed: 2.0,
            gravity: 20.0,
        }
    }
}

/// Per-tick input for [`WallRunState::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WallRunInput {
    pub grounded: bool,
    pub jump_pressed: bool,
    /// Normalized forward look direction of the player camera.
    #[serde(with = "crate::serde_vec3")]
    pub look_dir: Vec3,
    /// Nearest wall candidate detected by physics sweep, if any.
    pub wall_contact: Option<WallContactProbe>,
}

/// Discrete wall-run state transition produced by [`WallRunState::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WallRunAction {
    None,
    Attached,
    Continuing,
    JumpedOff,
    Detached,
}

/// Per-tick result returned by [`WallRunState::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallRunTickOutput {
    pub action: WallRunAction,
    pub active: bool,
    pub side: Option<WallSide>,
    /// Smoothly blended camera roll tilt in degrees (`±15°` by default).
    pub camera_bank_deg: f32,
    /// Active gravity multiplier from the duration reduction curve.
    pub gravity_scale: f32,
    /// True on the tick wall-run attaches, signaling double-jump reset.
    pub reset_double_jump: bool,
    /// Desired inward adhesion velocity toward the wall for character collision sweeps.
    #[serde(with = "crate::serde_vec3")]
    pub adhesion_velocity: Vec3,
}

/// Titanfall-style planar & curved wall-run state machine.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallRunState {
    pub config: WallRunConfig,
    pub active: bool,
    pub side: Option<WallSide>,
    pub wall_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub wall_normal: Vec3,
    pub elapsed: f32,
    pub camera_bank_deg: f32,
    pub last_wall_id: Option<u64>,
    #[serde(with = "crate::serde_vec3")]
    pub last_wall_normal: Vec3,
    pub relatch_cooldown_remaining: f32,
}

impl Default for WallRunState {
    fn default() -> Self {
        Self::new(WallRunConfig::default())
    }
}

impl WallRunState {
    /// Creates an inactive [`WallRunState`].
    #[must_use]
    pub fn new(config: WallRunConfig) -> Self {
        Self {
            config,
            active: false,
            side: None,
            wall_id: 0,
            wall_normal: Vec3::ZERO,
            elapsed: 0.0,
            camera_bank_deg: 0.0,
            last_wall_id: None,
            last_wall_normal: Vec3::ZERO,
            relatch_cooldown_remaining: 0.0,
        }
    }

    /// Evaluates the wall-run gravity reduction curve at the current `elapsed` duration.
    #[must_use]
    pub fn current_gravity_scale(&self) -> f32 {
        if !self.active {
            return 1.0;
        }
        let max_d = self.config.max_duration_sec.max(0.05);
        let u = (self.elapsed / max_d).clamp(0.0, 1.0);
        let shaped = u.powf(self.config.gravity_curve_exponent.max(0.2));
        let lo = self.config.min_gravity_scale.clamp(0.0, 1.0);
        let hi = self.config.max_gravity_scale.clamp(lo, 1.0);
        lo + (hi - lo) * shaped
    }

    /// Advances the wall-run state machine and mutates `velocity` during active wall-run / jump-off.
    pub fn step(&mut self, dt: f32, input: WallRunInput, velocity: &mut Vec3) -> WallRunTickOutput {
        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return WallRunTickOutput {
                action: WallRunAction::None,
                active: self.active,
                side: self.side,
                camera_bank_deg: self.camera_bank_deg,
                gravity_scale: self.current_gravity_scale(),
                reset_double_jump: false,
                adhesion_velocity: Vec3::ZERO,
            };
        }

        if input.grounded {
            let was_active = self.active;
            self.active = false;
            self.side = None;
            self.elapsed = 0.0;
            self.last_wall_id = None;
            self.relatch_cooldown_remaining = 0.0;
            self.blend_bank(0.0, dt);
            return WallRunTickOutput {
                action: if was_active {
                    WallRunAction::Detached
                } else {
                    WallRunAction::None
                },
                active: false,
                side: None,
                camera_bank_deg: self.camera_bank_deg,
                gravity_scale: 1.0,
                reset_double_jump: false,
                adhesion_velocity: Vec3::ZERO,
            };
        }

        self.relatch_cooldown_remaining = (self.relatch_cooldown_remaining - dt).max(0.0);

        if self.active {
            if input.jump_pressed {
                return self.perform_jump_off(input.look_dir, velocity, dt);
            }

            let can_continue = input.wall_contact.and_then(|c| {
                let n = Vec3::new(c.wall_normal.x, 0.0, c.wall_normal.z).normalize_or_zero();
                if n.length_squared() < 0.5
                    || c.wall_normal.y.abs() > self.config.max_wall_slope_y
                    || c.distance > self.config.max_wall_distance
                {
                    return None;
                }
                let continuous = c.wall_id == self.wall_id
                    || n.dot(self.wall_normal) >= self.config.curved_continuity_cos;
                continuous.then_some((c, n))
            });

            if let Some((contact, normal_xz)) = can_continue
                && self.elapsed + dt < self.config.max_duration_sec
            {
                self.wall_id = contact.wall_id;
                self.wall_normal = normal_xz;
                self.elapsed += dt;

                let horiz = Vec3::new(velocity.x, 0.0, velocity.z);
                let tangent = wall_tangent_aligned(normal_xz, horiz, input.look_dir);
                let speed = horiz.length().max(self.config.min_cruise_speed);
                velocity.x = tangent.x * speed;
                velocity.z = tangent.z * speed;

                // Gravity reduction curve + gentle early fall damping.
                let g_scale = self.current_gravity_scale();
                if velocity.y < 0.0 && self.elapsed < self.config.max_duration_sec * 0.35 {
                    let damp = (-self.config.initial_fall_damp * dt).exp();
                    velocity.y *= damp;
                }
                velocity.y -= self.config.gravity * g_scale * dt;

                let target_bank = self.target_bank_deg();
                self.blend_bank(target_bank, dt);

                return WallRunTickOutput {
                    action: WallRunAction::Continuing,
                    active: true,
                    side: self.side,
                    camera_bank_deg: self.camera_bank_deg,
                    gravity_scale: g_scale,
                    reset_double_jump: false,
                    adhesion_velocity: -normal_xz * self.config.wall_adhesion_speed,
                };
            }

            // Duration expired or wall ended.
            self.begin_same_wall_cooldown();
            self.active = false;
            self.side = None;
            self.elapsed = 0.0;
            self.blend_bank(0.0, dt);
            return WallRunTickOutput {
                action: WallRunAction::Detached,
                active: false,
                side: None,
                camera_bank_deg: self.camera_bank_deg,
                gravity_scale: 1.0,
                reset_double_jump: false,
                adhesion_velocity: Vec3::ZERO,
            };
        }

        // Not active: check automatic side-wall latch in mid-air.
        if let Some(contact) = input.wall_contact
            && self.can_attach(&contact, *velocity, input.look_dir)
        {
            let normal_xz =
                Vec3::new(contact.wall_normal.x, 0.0, contact.wall_normal.z).normalize();
            let horiz = Vec3::new(velocity.x, 0.0, velocity.z);
            let tangent = wall_tangent_aligned(normal_xz, horiz, input.look_dir);
            let fwd = if horiz.length_squared() > 0.25 {
                horiz.normalize()
            } else {
                Vec3::new(input.look_dir.x, 0.0, input.look_dir.z).normalize_or(tangent)
            };
            let right = fwd.cross(Vec3::Y).normalize_or_zero();
            let side = if normal_xz.dot(right) >= 0.0 {
                WallSide::Left
            } else {
                WallSide::Right
            };

            self.active = true;
            self.side = Some(side);
            self.wall_id = contact.wall_id;
            self.wall_normal = normal_xz;
            self.elapsed = 0.0;

            let speed = horiz.length().max(self.config.min_cruise_speed);
            velocity.x = tangent.x * speed;
            velocity.z = tangent.z * speed;
            if velocity.y < 0.0 {
                velocity.y *= 0.25;
            }

            let target_bank = self.target_bank_deg();
            self.blend_bank(target_bank, dt);

            return WallRunTickOutput {
                action: WallRunAction::Attached,
                active: true,
                side: Some(side),
                camera_bank_deg: self.camera_bank_deg,
                gravity_scale: self.current_gravity_scale(),
                reset_double_jump: true,
                adhesion_velocity: -normal_xz * self.config.wall_adhesion_speed,
            };
        }

        self.blend_bank(0.0, dt);
        WallRunTickOutput {
            action: WallRunAction::None,
            active: false,
            side: None,
            camera_bank_deg: self.camera_bank_deg,
            gravity_scale: 1.0,
            reset_double_jump: false,
            adhesion_velocity: Vec3::ZERO,
        }
    }

    /// Convenience helper stepping [`WallRunState`] and automatically resetting double-jump on
    /// [`KineticAirController`] whenever a wall latch occurs.
    pub fn step_with_air_controller(
        &mut self,
        dt: f32,
        input: WallRunInput,
        air: &mut KineticAirController,
    ) -> WallRunTickOutput {
        let out = self.step(dt, input, &mut air.velocity);
        if out.reset_double_jump {
            air.on_wall_run_attach();
        }
        out
    }

    fn can_attach(&self, contact: &WallContactProbe, velocity: Vec3, look_dir: Vec3) -> bool {
        if contact.wall_normal.y.abs() > self.config.max_wall_slope_y
            || contact.distance > self.config.max_wall_distance
        {
            return false;
        }
        let normal_xz =
            Vec3::new(contact.wall_normal.x, 0.0, contact.wall_normal.z).normalize_or_zero();
        if normal_xz.length_squared() < 0.5 {
            return false;
        }
        let horiz = Vec3::new(velocity.x, 0.0, velocity.z);
        if horiz.length() < self.config.min_attach_speed {
            return false;
        }
        // Reject same-wall re-latch during cooldown.
        if self.relatch_cooldown_remaining > 0.0
            && (self.last_wall_id == Some(contact.wall_id)
                || normal_xz.dot(self.last_wall_normal) > 0.94)
        {
            return false;
        }
        // Require non-trivial side alignment along the wall rather than head-on impact.
        let tangent = wall_tangent_aligned(normal_xz, horiz, look_dir);
        let dir = horiz.normalize();
        dir.dot(tangent).abs() > 0.3
    }

    fn perform_jump_off(
        &mut self,
        look_dir: Vec3,
        velocity: &mut Vec3,
        dt: f32,
    ) -> WallRunTickOutput {
        let normal_xz = Vec3::new(self.wall_normal.x, 0.0, self.wall_normal.z).normalize_or_zero();
        let horiz = Vec3::new(velocity.x, 0.0, velocity.z);
        let tangent = wall_tangent_aligned(normal_xz, horiz, look_dir);

        let look_xz = Vec3::new(look_dir.x, 0.0, look_dir.z).normalize_or(tangent);
        // How strongly the player is looking away from the wall into the arena.
        let look_away_dot = look_xz.dot(normal_xz).clamp(0.0, 1.0);
        // Keep launch direction in the non-wall hemisphere so looking into the wall never stalls.
        let safe_look = if look_xz.dot(normal_xz) < 0.0 {
            (look_xz - normal_xz * look_xz.dot(normal_xz)).normalize_or(tangent)
        } else {
            look_xz
        };

        let boost_mag = self.config.jump_off_look_boost_speed * (0.25 + 0.75 * look_away_dot);
        let kick_xz = horiz + normal_xz * self.config.jump_off_normal_speed + safe_look * boost_mag;
        velocity.x = kick_xz.x;
        velocity.z = kick_xz.z;
        velocity.y = velocity.y.max(0.0) + self.config.jump_off_up_speed;

        self.begin_same_wall_cooldown();
        self.active = false;
        self.side = None;
        self.elapsed = 0.0;
        self.blend_bank(0.0, dt);

        WallRunTickOutput {
            action: WallRunAction::JumpedOff,
            active: false,
            side: None,
            camera_bank_deg: self.camera_bank_deg,
            gravity_scale: 1.0,
            reset_double_jump: false,
            adhesion_velocity: Vec3::ZERO,
        }
    }

    fn begin_same_wall_cooldown(&mut self) {
        self.last_wall_id = Some(self.wall_id);
        self.last_wall_normal = self.wall_normal;
        self.relatch_cooldown_remaining = self.config.same_wall_cooldown_sec;
    }

    fn target_bank_deg(&self) -> f32 {
        match self.side {
            Some(WallSide::Left) => self.config.camera_bank_deg,
            Some(WallSide::Right) => -self.config.camera_bank_deg,
            None => 0.0,
        }
    }

    fn blend_bank(&mut self, target: f32, dt: f32) {
        let dt = safe_dt(dt, 0.1);
        let step = (self.config.bank_blend_speed * dt).clamp(0.0, 1.0);
        self.camera_bank_deg += (target - self.camera_bank_deg) * step;
        if (self.camera_bank_deg - target).abs() < 1e-3 {
            self.camera_bank_deg = target;
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "arena.wallrun_max_duration".into(),
                intent: "Maximum continuous wall-run duration before gravity drop-off".into(),
                unit: "s".into(),
                min: 0.5,
                max: 6.0,
                default_value: f64::from(self.config.max_duration_sec),
            },
            FeelSpecKnob {
                key: "arena.wallrun_camera_bank_deg".into(),
                intent: "Camera bank roll tilt magnitude while wall-running".into(),
                unit: "deg".into(),
                min: 0.0,
                max: 25.0,
                default_value: f64::from(self.config.camera_bank_deg),
            },
            FeelSpecKnob {
                key: "arena.wallrun_jump_boost".into(),
                intent: "Look-away speed boost granted on Titanfall wall-kick jump-off".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 12.0,
                default_value: f64::from(self.config.jump_off_look_boost_speed),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        let v = value as f32;
        match key {
            "arena.wallrun_max_duration" => self.config.max_duration_sec = v.clamp(0.5, 6.0),
            "arena.wallrun_camera_bank_deg" => self.config.camera_bank_deg = v.clamp(0.0, 25.0),
            "arena.wallrun_jump_boost" => {
                self.config.jump_off_look_boost_speed = v.clamp(0.0, 12.0)
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

fn wall_tangent_aligned(normal_xz: Vec3, horiz_vel: Vec3, look_dir: Vec3) -> Vec3 {
    let raw_tangent = Vec3::Y.cross(normal_xz).normalize_or_zero();
    let ref_dir = if horiz_vel.length_squared() > 0.25 {
        horiz_vel
    } else {
        Vec3::new(look_dir.x, 0.0, look_dir.z)
    };
    if raw_tangent.dot(ref_dir) < 0.0 {
        -raw_tangent
    } else {
        raw_tangent
    }
}

// ============================================================================
// 3. CoD Modern Warfare Dual-Layer Recoil & Tac-Sprint
// ============================================================================

/// Tunable configuration for [`DualRecoilRig`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualRecoilConfig {
    // ---- Layer 1: Aim-ray climb (`gun_kick` / `view_kick`) ----
    /// Upward aim-ray pitch climb per shot (degrees).
    pub aim_pitch_kick_deg: f32,
    /// Horizontal aim-ray yaw drift per shot (degrees).
    pub aim_yaw_kick_deg: f32,
    /// Per-shot multiplier curve over sustained fire (mirrors CoD `climbShape`).
    pub aim_climb_curve: Vec<f32>,
    /// Deterministic sinusoidal yaw frequency across sustained shots.
    pub aim_yaw_pattern_freq: f32,
    /// Natural frequency (Hz) of the auto-centering aim-ray spring.
    pub aim_center_freq_hz: f32,
    /// Damping ratio of the auto-centering aim-ray spring (`~0.85..1.0`).
    pub aim_center_damping: f32,
    /// Slow exponential residual time constant (seconds) for sustained climb settling.
    pub aim_residual_tau_sec: f32,
    /// Fraction `[0.0, 1.0]` of each shot's aim kick placed into the residual accumulator.
    pub aim_residual_share: f32,
    /// Maximum cumulative aim-ray pitch climb (degrees).
    pub aim_pitch_limit_deg: f32,
    /// Delay after firing stops before sustained-fire pattern index resets (seconds).
    pub pattern_reset_delay_sec: f32,
    /// Multiplier reducing actual aim climb while ADS.
    pub ads_aim_scale: f32,

    // ---- Layer 2: High-frequency visual receiver/optic bounce (`visual_weapon_kick`) ----
    /// Natural frequency (Hz) of translational receiver kickback spring.
    pub visual_pos_freq_hz: f32,
    /// Damping ratio of translational receiver bounce (`< 1.0` = snappy underdamped).
    pub visual_pos_damping: f32,
    /// Natural frequency (Hz) of rotational optic/receiver bounce spring.
    pub visual_rot_freq_hz: f32,
    /// Damping ratio of rotational optic/receiver bounce.
    pub visual_rot_damping: f32,
    /// Rearward receiver kickback per shot (meters, `-Z` in weapon space).
    pub visual_kickback_z: f32,
    /// Upward receiver hop per shot (meters, `+Y`).
    pub visual_kick_up_y: f32,
    /// Visual muzzle/optic pitch kick per shot (degrees, does NOT shift aim ray).
    pub visual_pitch_kick_deg: f32,
    /// Visual yaw jitter kick per shot (degrees).
    pub visual_yaw_kick_deg: f32,
    /// Visual receiver roll kick per shot (degrees).
    pub visual_roll_kick_deg: f32,
    /// Multiplier bracing visual weapon bounce while ADS so the sight picture stays readable.
    pub ads_visual_scale: f32,
    /// Hard clamp on visual optic rotation magnitude (degrees) preventing blinding bounce.
    pub max_optic_bounce_deg: f32,
}

impl Default for DualRecoilConfig {
    fn default() -> Self {
        Self {
            aim_pitch_kick_deg: 1.15,
            aim_yaw_kick_deg: 0.35,
            aim_climb_curve: vec![1.45, 1.30, 1.15, 1.05, 1.00, 0.92, 0.85],
            aim_yaw_pattern_freq: 0.72,
            aim_center_freq_hz: 7.5,
            aim_center_damping: 0.92,
            aim_residual_tau_sec: 0.28,
            aim_residual_share: 0.38,
            aim_pitch_limit_deg: 16.0,
            pattern_reset_delay_sec: 0.38,
            ads_aim_scale: 0.78,

            visual_pos_freq_hz: 9.5,
            visual_pos_damping: 0.45,
            visual_rot_freq_hz: 10.5,
            visual_rot_damping: 0.44,
            visual_kickback_z: 0.022,
            visual_kick_up_y: 0.0065,
            visual_pitch_kick_deg: 2.6,
            visual_yaw_kick_deg: 0.85,
            visual_roll_kick_deg: 2.2,
            ads_visual_scale: 0.52,
            max_optic_bounce_deg: 5.5,
        }
    }
}

/// CoD Modern Warfare dual-layer recoil rig strictly separating aim-ray climb from
/// high-frequency viewmodel/optic bounce.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualRecoilRig {
    pub config: DualRecoilConfig,
    /// Spring component of actual aim-ray climb `(yaw_deg, pitch_deg)`.
    #[serde(with = "crate::serde_vec2")]
    pub aim_spring_deg: Vec2,
    #[serde(with = "crate::serde_vec2")]
    pub aim_spring_vel_deg: Vec2,
    /// Exponential residual component of actual aim-ray climb `(yaw_deg, pitch_deg)`.
    #[serde(with = "crate::serde_vec2")]
    pub aim_residual_deg: Vec2,

    /// Visual receiver positional kick `(right, up, back)` in meters.
    #[serde(with = "crate::serde_vec3")]
    pub visual_pos_offset: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub visual_pos_vel: Vec3,
    /// Visual optic/receiver rotational bounce `(pitch_deg, yaw_deg, roll_deg)`.
    #[serde(with = "crate::serde_vec3")]
    pub visual_rot_deg: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub visual_rot_vel_deg: Vec3,

    pub sustained_shots: u32,
    pub time_since_shot: f32,
    pub pattern_seed: u64,
}

impl Default for DualRecoilRig {
    fn default() -> Self {
        Self::new(0x004D_34A1, DualRecoilConfig::default())
    }
}

impl DualRecoilRig {
    /// Creates a new [`DualRecoilRig`] with a deterministic `pattern_seed`.
    #[must_use]
    pub fn new(pattern_seed: u64, config: DualRecoilConfig) -> Self {
        Self {
            config,
            aim_spring_deg: Vec2::ZERO,
            aim_spring_vel_deg: Vec2::ZERO,
            aim_residual_deg: Vec2::ZERO,
            visual_pos_offset: Vec3::ZERO,
            visual_pos_vel: Vec3::ZERO,
            visual_rot_deg: Vec3::ZERO,
            visual_rot_vel_deg: Vec3::ZERO,
            sustained_shots: 0,
            time_since_shot: 10.0,
            pattern_seed,
        }
    }

    /// Actual aim-ray recoil climb `(yaw_deg, pitch_deg)` used to offset weapon/camera aim rays.
    ///
    /// Strictly independent of `visual_weapon_kick`.
    #[must_use]
    pub fn aim_kick_deg(&self) -> Vec2 {
        self.aim_spring_deg + self.aim_residual_deg
    }

    /// High-frequency visual receiver translation offset `(x, y, z)` in meters.
    #[must_use]
    pub const fn visual_weapon_kick_pos(&self) -> Vec3 {
        self.visual_pos_offset
    }

    /// High-frequency visual optic/receiver bounce `(pitch_deg, yaw_deg, roll_deg)`.
    #[must_use]
    pub const fn visual_weapon_kick_rot_deg(&self) -> Vec3 {
        self.visual_rot_deg
    }

    /// Applies player manual recoil pull-down compensation `(yaw_deg, pitch_deg)` exclusively
    /// to the aim-ray layer without mutating `visual_weapon_kick`.
    pub fn compensate_aim_input(&mut self, pull_deg: Vec2) {
        let pull_deg = sanitize_vec2(pull_deg, Vec2::ZERO);
        self.aim_residual_deg += pull_deg * 0.5;
        self.aim_spring_deg += pull_deg * 0.5;
        self.aim_residual_deg.y = self.aim_residual_deg.y.clamp(
            -self.config.aim_pitch_limit_deg,
            self.config.aim_pitch_limit_deg,
        );
        self.aim_spring_deg.y = self.aim_spring_deg.y.clamp(
            -self.config.aim_pitch_limit_deg,
            self.config.aim_pitch_limit_deg,
        );
    }

    /// Fires one shot, injecting deterministic pattern climb into Layer 1 (`aim_kick`) and
    /// independent high-frequency impulse into Layer 2 (`visual_weapon_kick`).
    pub fn fire_shot(&mut self, ads_alpha: f32, stance_scale: f32) {
        let ads = safe_clamp_f32(ads_alpha, 0.0, 1.0, 0.0);
        let stance = safe_clamp_f32(stance_scale, 0.25, 2.0, 1.0);
        let shot_idx = self.sustained_shots;
        self.sustained_shots = self.sustained_shots.saturating_add(1);
        self.time_since_shot = 0.0;

        // Layer 1: Deterministic sustained-fire pattern climb (`gun_kick` / `view_kick`).
        let curve_mult = if self.config.aim_climb_curve.is_empty() {
            1.0
        } else {
            let i = (shot_idx as usize).min(self.config.aim_climb_curve.len() - 1);
            self.config.aim_climb_curve[i]
        };
        let aim_scale = (1.0 - (1.0 - self.config.ads_aim_scale) * ads) * stance;
        let phase = (self.pattern_seed as f32) * 0.001
            + (shot_idx as f32) * self.config.aim_yaw_pattern_freq;
        let yaw_wave = phase.sin() * 0.75 + (phase * 1.93 + 1.1).sin() * 0.25;

        let aim_pitch = self.config.aim_pitch_kick_deg * curve_mult * aim_scale;
        let aim_yaw = self.config.aim_yaw_kick_deg * yaw_wave * aim_scale;
        let share = self.config.aim_residual_share.clamp(0.0, 1.0);

        self.aim_spring_deg.x += aim_yaw * (1.0 - share);
        self.aim_spring_deg.y = (self.aim_spring_deg.y + aim_pitch * (1.0 - share))
            .min(self.config.aim_pitch_limit_deg);
        self.aim_residual_deg.x += aim_yaw * share;
        self.aim_residual_deg.y =
            (self.aim_residual_deg.y + aim_pitch * share).min(self.config.aim_pitch_limit_deg);

        // Layer 2: High-frequency punchy optic/receiver bounce (`visual_weapon_kick`).
        let vis_scale = (1.0 - (1.0 - self.config.ads_visual_scale) * ads) * stance;
        let sign = if shot_idx.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let wp = core::f32::consts::TAU * self.config.visual_pos_freq_hz.max(1.0);
        let wr = core::f32::consts::TAU * self.config.visual_rot_freq_hz.max(1.0);

        self.visual_pos_vel += Vec3::new(
            sign * self.config.visual_kick_up_y * 0.25 * vis_scale * wp,
            self.config.visual_kick_up_y * vis_scale * wp,
            self.config.visual_kickback_z * vis_scale * wp,
        );
        self.visual_rot_vel_deg += Vec3::new(
            self.config.visual_pitch_kick_deg * vis_scale * wr,
            sign * self.config.visual_yaw_kick_deg * vis_scale * wr,
            (0.6 + 0.4 * sign) * self.config.visual_roll_kick_deg * vis_scale * wr,
        );
    }

    /// Advances both decoupled spring layers with sub-stepping and clean denormal zero-settling.
    pub fn tick(&mut self, dt: f32) {
        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return;
        }

        self.time_since_shot += dt;
        if self.time_since_shot >= self.config.pattern_reset_delay_sec {
            self.sustained_shots = 0;
        }

        // Sub-step springs for framerate independence across 30/60/120/240 Hz ticks.
        let mut remaining = dt;
        let mut guard = 0_u32;
        while remaining > 1e-6 && guard < 40 {
            let h = remaining.min(MAX_SPRING_SUB_DT);
            remaining -= h;
            guard += 1;

            // Layer 1: Auto-centering aim-ray spring + exponential residual decay.
            let (next_ax, next_vax) = step_spring_scalar(
                self.aim_spring_deg.x,
                self.aim_spring_vel_deg.x,
                self.config.aim_center_freq_hz,
                self.config.aim_center_damping,
                h,
            );
            let (next_ay, next_vay) = step_spring_scalar(
                self.aim_spring_deg.y,
                self.aim_spring_vel_deg.y,
                self.config.aim_center_freq_hz,
                self.config.aim_center_damping,
                h,
            );
            self.aim_spring_deg = Vec2::new(next_ax, next_ay);
            self.aim_spring_vel_deg = Vec2::new(next_vax, next_vay);

            let tau = self.config.aim_residual_tau_sec.max(1e-3);
            let decay = (-h / tau).exp();
            self.aim_residual_deg *= decay;

            // Layer 2: High-frequency visual receiver position + rotation springs.
            for axis in 0..3 {
                let (p, pv) = step_spring_scalar(
                    self.visual_pos_offset[axis],
                    self.visual_pos_vel[axis],
                    self.config.visual_pos_freq_hz,
                    self.config.visual_pos_damping,
                    h,
                );
                self.visual_pos_offset[axis] = p;
                self.visual_pos_vel[axis] = pv;

                let (r, rv) = step_spring_scalar(
                    self.visual_rot_deg[axis],
                    self.visual_rot_vel_deg[axis],
                    self.config.visual_rot_freq_hz,
                    self.config.visual_rot_damping,
                    h,
                );
                self.visual_rot_deg[axis] = r;
                self.visual_rot_vel_deg[axis] = rv;
            }
        }

        // Clamp visual optic bounce so rapid fire feels visceral without blinding sight picture.
        let max_vis_deg = self.config.max_optic_bounce_deg.max(0.1);
        if self.visual_rot_deg.length() > max_vis_deg {
            self.visual_rot_deg = self.visual_rot_deg.normalize() * max_vis_deg;
        }

        // Snap near-zero ringing to exact 0.0 for deterministic idle frames.
        if self.aim_spring_deg.length() < 1e-4 && self.aim_spring_vel_deg.length() < 1e-3 {
            self.aim_spring_deg = Vec2::ZERO;
            self.aim_spring_vel_deg = Vec2::ZERO;
        }
        if self.aim_residual_deg.length() < 1e-4 {
            self.aim_residual_deg = Vec2::ZERO;
        }
        if self.visual_pos_offset.length() < 1e-5 && self.visual_pos_vel.length() < 1e-4 {
            self.visual_pos_offset = Vec3::ZERO;
            self.visual_pos_vel = Vec3::ZERO;
        }
        if self.visual_rot_deg.length() < 1e-4 && self.visual_rot_vel_deg.length() < 1e-3 {
            self.visual_rot_deg = Vec3::ZERO;
            self.visual_rot_vel_deg = Vec3::ZERO;
        }
    }

    /// True when both decoupled recoil layers have settled cleanly back to zero.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.aim_kick_deg() == Vec2::ZERO
            && self.visual_pos_offset == Vec3::ZERO
            && self.visual_rot_deg == Vec3::ZERO
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "arena.recoil_aim_pitch_deg".into(),
                intent: "Actual aim-ray pitch climb per shot (Layer 1 gun_kick)".into(),
                unit: "deg".into(),
                min: 0.0,
                max: 6.0,
                default_value: f64::from(self.config.aim_pitch_kick_deg),
            },
            FeelSpecKnob {
                key: "arena.recoil_visual_pitch_deg".into(),
                intent: "High-frequency visual optic/receiver pitch bounce (Layer 2)".into(),
                unit: "deg".into(),
                min: 0.0,
                max: 12.0,
                default_value: f64::from(self.config.visual_pitch_kick_deg),
            },
            FeelSpecKnob {
                key: "arena.recoil_max_optic_bounce_deg".into(),
                intent: "Maximum optic rotational bounce ceiling preventing blinded aim".into(),
                unit: "deg".into(),
                min: 0.5,
                max: 15.0,
                default_value: f64::from(self.config.max_optic_bounce_deg),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        let v = value as f32;
        match key {
            "arena.recoil_aim_pitch_deg" => self.config.aim_pitch_kick_deg = v.clamp(0.0, 6.0),
            "arena.recoil_visual_pitch_deg" => {
                self.config.visual_pitch_kick_deg = v.clamp(0.0, 12.0);
            }
            "arena.recoil_max_optic_bounce_deg" => {
                self.config.max_optic_bounce_deg = v.clamp(0.5, 15.0);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

fn step_spring_scalar(x: f32, v: f32, freq_hz: f32, damping: f32, dt: f32) -> (f32, f32) {
    let w = core::f32::consts::TAU * freq_hz.max(0.1);
    let k = w * w;
    let c = 2.0 * damping.max(0.05) * w;
    let a = -k * x - c * v;
    let next_v = v + a * dt;
    let next_x = x + next_v * dt;
    (next_x, next_v)
}

/// Active sprint tier in CoD Modern Warfare locomotion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SprintTier {
    #[default]
    Walk,
    Sprint,
    TacSprint,
}

/// Tunable configuration for [`TacSprintState`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacSprintConfig {
    pub walk_speed: f32,
    pub sprint_speed: f32,
    pub tac_sprint_speed: f32,
    /// Double-tap window to activate tactical sprint (seconds, MWII `0.32s`).
    pub double_tap_window_sec: f32,
    /// Minimum forward stick/move intent required to sustain sprint (`cos` threshold).
    pub forward_dot_min: f32,
    /// Full stamina pool duration at continuous tactical sprint (seconds).
    pub tac_sprint_duration_sec: f32,
    /// Delay after stopping tac-sprint before stamina begins regenerating (seconds).
    pub regen_delay_sec: f32,
    /// Stamina regeneration rate (`stamina_units / sec`, `0.0..=1.0`).
    pub regen_rate_per_sec: f32,
    /// Cooldown lockout after depleting `tac_sprint_stamina` to zero (seconds).
    pub exhausted_lockout_sec: f32,
    /// Minimum stamina required to trigger a fresh tactical sprint (`0.0..=1.0`).
    pub min_activation_stamina: f32,
    /// Weapon raise delay when firing out of normal sprint (milliseconds).
    pub sprint_to_fire_ms: f32,
    /// Weapon raise delay when firing out of tactical sprint (milliseconds).
    pub tac_sprint_to_fire_ms: f32,
    /// Reduced raise delay remaining when tactical sprint is canceled by a slide (milliseconds).
    pub slide_cancel_to_fire_ms: f32,
}

impl Default for TacSprintConfig {
    fn default() -> Self {
        Self {
            walk_speed: 4.57,
            sprint_speed: 7.01,
            tac_sprint_speed: 8.38,
            double_tap_window_sec: 0.32,
            forward_dot_min: 0.55,
            tac_sprint_duration_sec: 5.5,
            regen_delay_sec: 1.1,
            regen_rate_per_sec: 0.35,
            exhausted_lockout_sec: 1.6,
            min_activation_stamina: 0.15,
            sprint_to_fire_ms: 155.0,
            tac_sprint_to_fire_ms: 285.0,
            slide_cancel_to_fire_ms: 35.0,
        }
    }
}

/// Per-tick input for [`TacSprintState::tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TacSprintInput {
    pub forward_intent: f32,
    pub sprint_held: bool,
    pub sprint_pressed: bool,
    /// Optional dedicated tactical-sprint keybind edge.
    pub tac_sprint_pressed: bool,
    /// Slide trigger edge; immediately cancels tactical sprint and clears high-ready penalty.
    pub slide_pressed: bool,
    pub ads_held: bool,
    pub fire_pressed: bool,
    pub grounded: bool,
}

/// Per-tick output from [`TacSprintState::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacSprintOutput {
    pub tier: SprintTier,
    pub target_speed: f32,
    pub tac_sprint_stamina: f32,
    pub raise_gate_remaining_ms: f32,
    pub can_fire: bool,
    pub canceled_by_slide: bool,
}

/// CoD Modern Warfare tactical sprint stamina & weapon-raise gate controller.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacSprintState {
    pub config: TacSprintConfig,
    pub tier: SprintTier,
    /// Normalized tactical sprint stamina pool in `[0.0, 1.0]`.
    pub tac_sprint_stamina: f32,
    /// Remaining weapon raise gate delay before a shot can fire (milliseconds).
    pub raise_gate_remaining_ms: f32,
    pub exhausted_lockout_remaining: f32,
    pub regen_delay_remaining: f32,
    pub time_since_sprint_press: f32,
    pub was_canceled_by_slide: bool,
}

impl Default for TacSprintState {
    fn default() -> Self {
        Self::new(TacSprintConfig::default())
    }
}

impl TacSprintState {
    /// Creates a [`TacSprintState`] with full `tac_sprint_stamina = 1.0`.
    #[must_use]
    pub fn new(config: TacSprintConfig) -> Self {
        Self {
            config,
            tier: SprintTier::Walk,
            tac_sprint_stamina: 1.0,
            raise_gate_remaining_ms: 0.0,
            exhausted_lockout_remaining: 0.0,
            regen_delay_remaining: 0.0,
            time_since_sprint_press: 10.0,
            was_canceled_by_slide: false,
        }
    }

    /// Target horizontal speed for the active [`SprintTier`] (m/s).
    #[must_use]
    pub const fn target_speed(&self) -> f32 {
        match self.tier {
            SprintTier::Walk => self.config.walk_speed,
            SprintTier::Sprint => self.config.sprint_speed,
            SprintTier::TacSprint => self.config.tac_sprint_speed,
        }
    }

    /// Weapon-raise latency for the current sprint tier (milliseconds).
    #[must_use]
    pub const fn active_to_fire_ms(&self) -> f32 {
        match self.tier {
            SprintTier::Walk => 0.0,
            SprintTier::Sprint => self.config.sprint_to_fire_ms,
            SprintTier::TacSprint => self.config.tac_sprint_to_fire_ms,
        }
    }

    /// True once the sprint-to-fire or tac-sprint-to-fire raise gate has cleared.
    #[must_use]
    pub fn can_fire(&self) -> bool {
        self.raise_gate_remaining_ms <= 0.0
    }

    /// Advances tactical sprint stamina, double-tap detection, slide cancel, and raise gates.
    pub fn tick(&mut self, dt: f32, input: TacSprintInput) -> TacSprintOutput {
        let dt = safe_dt(dt, 0.1);
        self.was_canceled_by_slide = false;

        if dt <= 0.0 {
            return TacSprintOutput {
                tier: self.tier,
                target_speed: self.target_speed(),
                tac_sprint_stamina: self.tac_sprint_stamina,
                raise_gate_remaining_ms: self.raise_gate_remaining_ms,
                can_fire: self.can_fire(),
                canceled_by_slide: false,
            };
        }

        self.exhausted_lockout_remaining = (self.exhausted_lockout_remaining - dt).max(0.0);
        self.regen_delay_remaining = (self.regen_delay_remaining - dt).max(0.0);
        self.raise_gate_remaining_ms = (self.raise_gate_remaining_ms - dt * 1000.0).max(0.0);

        let double_tap_triggered = input.sprint_pressed
            && self.time_since_sprint_press <= self.config.double_tap_window_sec;
        if input.sprint_pressed {
            self.time_since_sprint_press = 0.0;
        } else {
            self.time_since_sprint_press += dt;
        }

        // Slide immediately cancels tactical sprint and trims its weapon-raise penalty.
        if input.slide_pressed {
            if self.tier == SprintTier::TacSprint
                || self.raise_gate_remaining_ms > self.config.slide_cancel_to_fire_ms
            {
                self.was_canceled_by_slide = true;
            }
            self.tier = SprintTier::Walk;
            self.raise_gate_remaining_ms = self
                .raise_gate_remaining_ms
                .min(self.config.slide_cancel_to_fire_ms);
            self.regen_delay_remaining = self.regen_delay_remaining.max(0.25);
            return TacSprintOutput {
                tier: self.tier,
                target_speed: self.target_speed(),
                tac_sprint_stamina: self.tac_sprint_stamina,
                raise_gate_remaining_ms: self.raise_gate_remaining_ms,
                can_fire: self.can_fire(),
                canceled_by_slide: self.was_canceled_by_slide,
            };
        }

        // Firing or ADS initiates the tier-appropriate raise gate and drops sprint.
        if input.fire_pressed || input.ads_held {
            let gate_ms = self.active_to_fire_ms();
            if gate_ms > self.raise_gate_remaining_ms {
                self.raise_gate_remaining_ms = gate_ms;
            }
            self.tier = SprintTier::Walk;
        } else {
            let can_sprint = input.sprint_held
                && input.forward_intent >= self.config.forward_dot_min
                && (input.grounded || self.tier != SprintTier::Walk)
                && self.raise_gate_remaining_ms <= 0.0;

            if !can_sprint {
                self.tier = SprintTier::Walk;
            } else {
                let want_tac = (double_tap_triggered || input.tac_sprint_pressed)
                    && self.exhausted_lockout_remaining <= 0.0
                    && self.tac_sprint_stamina >= self.config.min_activation_stamina;
                if want_tac {
                    self.tier = SprintTier::TacSprint;
                } else if self.tier == SprintTier::Walk {
                    self.tier = SprintTier::Sprint;
                }
            }
        }

        if self.tier == SprintTier::TacSprint {
            let drain_rate = 1.0 / self.config.tac_sprint_duration_sec.max(0.2);
            self.tac_sprint_stamina = (self.tac_sprint_stamina - drain_rate * dt).max(0.0);
            self.regen_delay_remaining = self.config.regen_delay_sec;
            if self.tac_sprint_stamina <= 0.0 {
                self.tier = SprintTier::Sprint;
                self.exhausted_lockout_remaining = self.config.exhausted_lockout_sec;
            }
        } else if self.regen_delay_remaining <= 0.0 {
            self.tac_sprint_stamina =
                (self.tac_sprint_stamina + self.config.regen_rate_per_sec * dt).min(1.0);
        }

        TacSprintOutput {
            tier: self.tier,
            target_speed: self.target_speed(),
            tac_sprint_stamina: self.tac_sprint_stamina,
            raise_gate_remaining_ms: self.raise_gate_remaining_ms,
            can_fire: self.can_fire(),
            canceled_by_slide: self.was_canceled_by_slide,
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "arena.tac_sprint_speed".into(),
                intent: "Maximum horizontal movement speed during tactical sprint".into(),
                unit: "m/s".into(),
                min: 6.0,
                max: 14.0,
                default_value: f64::from(self.config.tac_sprint_speed),
            },
            FeelSpecKnob {
                key: "arena.sprint_to_fire_ms".into(),
                intent: "Weapon-raise delay when firing out of standard sprint".into(),
                unit: "ms".into(),
                min: 20.0,
                max: 400.0,
                default_value: f64::from(self.config.sprint_to_fire_ms),
            },
            FeelSpecKnob {
                key: "arena.tac_sprint_to_fire_ms".into(),
                intent: "Weapon-raise delay when firing out of tactical sprint".into(),
                unit: "ms".into(),
                min: 50.0,
                max: 600.0,
                default_value: f64::from(self.config.tac_sprint_to_fire_ms),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        let v = value as f32;
        match key {
            "arena.tac_sprint_speed" => self.config.tac_sprint_speed = v.clamp(6.0, 14.0),
            "arena.sprint_to_fire_ms" => self.config.sprint_to_fire_ms = v.clamp(20.0, 400.0),
            "arena.tac_sprint_to_fire_ms" => {
                self.config.tac_sprint_to_fire_ms = v.clamp(50.0, 600.0);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

// ============================================================================
// 4. Precision Input-Parity AimAssistEnvelope (Zero on MouseKeyboard!)
// ============================================================================

/// Active player input device governing whether aim assist may engage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputDeviceKind {
    /// Mouse & keyboard: strictly zero rotational assist, zero friction, zero bullet magnetism.
    #[default]
    MouseKeyboard,
    /// Analog gamepad controller: uses bounded [`AimAssistEnvelope`] for cross-input parity.
    Gamepad,
}

/// Lightweight target representation evaluated by [`AimAssistEnvelope`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AimAssistTarget {
    pub target_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub center: Vec3,
    pub radius: f32,
}

impl AimAssistTarget {
    /// Builds an [`AimAssistTarget`] from a ballistic target hitbox.
    #[must_use]
    pub const fn from_ballistic(target: &BallisticTarget) -> Self {
        Self {
            target_id: target.entity_id,
            center: target.center,
            radius: target.radius,
        }
    }
}

/// Tunable configuration for [`AimAssistEnvelope`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AimAssistConfig {
    pub enabled: bool,
    /// Reticle adhesion slowdown strength `[0.0, 0.9]` when sweeping across a target.
    pub adhesion_friction_strength: f32,
    /// Rotational pull strength `[0.0, 0.8]` applied while player input is active.
    pub rotational_assist_strength: f32,
    /// Maximum angular correction speed of rotational assist (deg/s).
    pub max_rotational_rate_deg_per_sec: f32,
    /// Angular cone radius (degrees) for reticle friction & rotational assist.
    pub friction_cone_deg: f32,
    /// Angular cone radius (degrees) for subtle bullet magnetism.
    pub magnetism_cone_deg: f32,
    /// Fraction `[0.0, 1.0]` of angular error corrected within `magnetism_cone_deg`.
    pub magnetism_strength: f32,
    /// Minimum optimal range (m) ramping up smoothly from point-blank.
    pub optimal_range_min_m: f32,
    /// Full-strength optimal engagement range ceiling (m).
    pub optimal_range_max_m: f32,
    /// Additional tail distance beyond `optimal_range_max_m` where assist tapers to zero (m).
    pub range_falloff_tail_m: f32,
    /// Requires active movement/look stick input before rotational assist engages.
    pub require_active_input_for_rotation: bool,
}

impl Default for AimAssistConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            adhesion_friction_strength: 0.45,
            rotational_assist_strength: 0.30,
            max_rotational_rate_deg_per_sec: 18.0,
            friction_cone_deg: 5.0,
            magnetism_cone_deg: 2.0,
            magnetism_strength: 0.38,
            optimal_range_min_m: 2.0,
            optimal_range_max_m: 45.0,
            range_falloff_tail_m: 15.0,
            require_active_input_for_rotation: true,
        }
    }
}

/// Output from [`AimAssistEnvelope::evaluate_reticle_assist`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReticleAssistOutput {
    /// Final look delta `(yaw_deg, pitch_deg)` after bounded friction and rotational assist.
    #[serde(with = "crate::serde_vec2")]
    pub effective_look_delta_deg: Vec2,
    /// Additive rotational assist delta `(yaw_deg, pitch_deg)` (always `Vec2::ZERO` on Mouse).
    #[serde(with = "crate::serde_vec2")]
    pub rotational_nudge_deg: Vec2,
    /// Look sensitivity friction multiplier in `[0.1, 1.0]` (always `1.0` on Mouse).
    pub friction_scale: f32,
    pub engaged_target_id: Option<u64>,
}

impl ReticleAssistOutput {
    const fn identity(raw_look_delta_deg: Vec2) -> Self {
        Self {
            effective_look_delta_deg: raw_look_delta_deg,
            rotational_nudge_deg: Vec2::ZERO,
            friction_scale: 1.0,
            engaged_target_id: None,
        }
    }
}

/// Output from [`AimAssistEnvelope::apply_bullet_magnetism`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BulletMagnetismOutput {
    #[serde(with = "crate::serde_vec3")]
    pub adjusted_dir: Vec3,
    pub deflection_deg: f32,
    pub target_id: Option<u64>,
}

/// Tunable gamepad aim-assist envelope with a hard zero guarantee for mouse & keyboard.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AimAssistEnvelope {
    pub config: AimAssistConfig,
}

impl AimAssistEnvelope {
    /// Creates an [`AimAssistEnvelope`] from `config`.
    #[must_use]
    pub const fn new(config: AimAssistConfig) -> Self {
        Self { config }
    }

    /// Computes range-band attenuation `[0.0, 1.0]` for `distance_m`.
    #[must_use]
    pub fn range_weight(&self, distance_m: f32) -> f32 {
        if distance_m <= 0.0 {
            return 0.0;
        }
        let r_min = self.config.optimal_range_min_m.max(0.0);
        let r_max = self.config.optimal_range_max_m.max(r_min);
        let tail = self.config.range_falloff_tail_m.max(0.0);

        if distance_m < r_min {
            (distance_m / r_min.max(1e-4)).clamp(0.0, 1.0)
        } else if distance_m <= r_max {
            1.0
        } else if tail > 1e-4 && distance_m < r_max + tail {
            1.0 - ((distance_m - r_max) / tail).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Evaluates reticle adhesion friction & rotational pull.
    ///
    /// Hard-returns exact identity (`friction_scale == 1.0`, `rotational_nudge_deg == ZERO`,
    /// `effective_look_delta_deg == raw_look_delta_deg`) for [`InputDeviceKind::MouseKeyboard`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_reticle_assist(
        &self,
        device: InputDeviceKind,
        aim_origin: Vec3,
        aim_dir: Vec3,
        raw_look_delta_deg: Vec2,
        move_stick: Vec2,
        targets: &[AimAssistTarget],
        ads_alpha: f32,
        dt: f32,
    ) -> ReticleAssistOutput {
        let raw_look_delta_deg = sanitize_vec2(raw_look_delta_deg, Vec2::ZERO);
        let move_stick = sanitize_vec2(move_stick, Vec2::ZERO);
        let dt = safe_dt(dt, 0.1);

        if device == InputDeviceKind::MouseKeyboard || !self.config.enabled {
            return ReticleAssistOutput::identity(raw_look_delta_deg);
        }

        let cone = self.config.friction_cone_deg.max(0.0);
        if cone <= 1e-4 {
            return ReticleAssistOutput::identity(raw_look_delta_deg);
        }

        let Some(sample) = self.find_best_target(aim_origin, aim_dir, cone, targets) else {
            return ReticleAssistOutput::identity(raw_look_delta_deg);
        };

        let cone_weight = (1.0 - (sample.angle_deg / cone)).clamp(0.0, 1.0);
        let ads_mult = 0.85 + 0.15 * safe_clamp_f32(ads_alpha, 0.0, 1.0, 0.0);
        let weight = (sample.range_weight * cone_weight * ads_mult).clamp(0.0, 1.0);

        let friction_strength = self.config.adhesion_friction_strength.clamp(0.0, 0.9);
        let friction_scale = (1.0 - friction_strength * weight).clamp(0.1, 1.0);

        let active_input = !self.config.require_active_input_for_rotation
            || move_stick.length() > 0.05
            || raw_look_delta_deg.length() > 1e-3;

        let rotational_nudge_deg = if active_input && dt > 0.0 {
            let max_step = self.config.max_rotational_rate_deg_per_sec.max(0.0) * dt;
            let pull_factor =
                (self.config.rotational_assist_strength.clamp(0.0, 0.8) * weight * dt * 10.0)
                    .clamp(0.0, 1.0);
            let desired = sample.angular_err_deg * pull_factor;
            let mag = desired.length();
            if mag > max_step && mag > 1e-6 {
                desired * (max_step / mag)
            } else {
                desired
            }
        } else {
            Vec2::ZERO
        };

        ReticleAssistOutput {
            effective_look_delta_deg: raw_look_delta_deg * friction_scale + rotational_nudge_deg,
            rotational_nudge_deg,
            friction_scale,
            engaged_target_id: Some(sample.target_id),
        }
    }

    /// Evaluates subtle bullet-magnetism cone within optimal range.
    ///
    /// Hard-returns exact unmodified `shot_dir` (`deflection_deg == 0.0`) for
    /// [`InputDeviceKind::MouseKeyboard`].
    #[must_use]
    pub fn apply_bullet_magnetism(
        &self,
        device: InputDeviceKind,
        muzzle_origin: Vec3,
        shot_dir: Vec3,
        targets: &[AimAssistTarget],
    ) -> BulletMagnetismOutput {
        let dir = shot_dir.normalize_or_zero();
        if device == InputDeviceKind::MouseKeyboard
            || !self.config.enabled
            || dir.length_squared() < 0.5
        {
            return BulletMagnetismOutput {
                adjusted_dir: dir,
                deflection_deg: 0.0,
                target_id: None,
            };
        }

        let cone = self.config.magnetism_cone_deg.max(0.0);
        if cone <= 1e-4 {
            return BulletMagnetismOutput {
                adjusted_dir: dir,
                deflection_deg: 0.0,
                target_id: None,
            };
        }

        let Some(sample) = self.find_best_target(muzzle_origin, dir, cone, targets) else {
            return BulletMagnetismOutput {
                adjusted_dir: dir,
                deflection_deg: 0.0,
                target_id: None,
            };
        };

        let cone_weight = (1.0 - (sample.angle_deg / cone)).clamp(0.0, 1.0);
        let blend =
            (self.config.magnetism_strength.clamp(0.0, 1.0) * sample.range_weight * cone_weight)
                .clamp(0.0, 1.0);
        if blend <= 1e-5 || sample.angle_deg <= 1e-5 {
            return BulletMagnetismOutput {
                adjusted_dir: dir,
                deflection_deg: 0.0,
                target_id: Some(sample.target_id),
            };
        }

        let axis = dir.cross(sample.to_target_dir);
        if axis.length_squared() < 1e-10 {
            return BulletMagnetismOutput {
                adjusted_dir: dir,
                deflection_deg: 0.0,
                target_id: Some(sample.target_id),
            };
        }
        let max_rad = cone.to_radians();
        let angle_rad = sample.angle_deg.to_radians();
        let bend_rad = (angle_rad * blend).min(max_rad);
        let rot = Quat::from_axis_angle(axis.normalize(), bend_rad);
        let adjusted_dir = (rot * dir).normalize_or(dir);
        let deflection_deg = dir.dot(adjusted_dir).clamp(-1.0, 1.0).acos().to_degrees();

        BulletMagnetismOutput {
            adjusted_dir,
            deflection_deg,
            target_id: Some(sample.target_id),
        }
    }

    fn find_best_target(
        &self,
        origin: Vec3,
        aim_dir: Vec3,
        cone_deg: f32,
        targets: &[AimAssistTarget],
    ) -> Option<TargetSample> {
        let fwd = aim_dir.normalize_or_zero();
        if fwd.length_squared() < 0.5 {
            return None;
        }
        let up_ref = if fwd.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
        let right = fwd.cross(up_ref).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();

        let mut best: Option<TargetSample> = None;
        for target in targets {
            let delta = target.center - origin;
            let dist = delta.length();
            if dist <= 1e-3 {
                continue;
            }
            let rw = self.range_weight(dist);
            if rw <= 1e-4 {
                continue;
            }
            let to_target = delta / dist;
            let center_angle_deg = fwd.dot(to_target).clamp(-1.0, 1.0).acos().to_degrees();
            // Include target hitbox angular radius only up to half of cone so huge targets don't hijack aim.
            let ang_radius_deg = (target.radius.max(0.0) / dist)
                .atan()
                .to_degrees()
                .min(cone_deg * 0.5);
            let effective_angle = (center_angle_deg - ang_radius_deg).max(0.0);
            if effective_angle > cone_deg {
                continue;
            }

            let yaw_err_deg = to_target.dot(right).atan2(to_target.dot(fwd)).to_degrees();
            let pitch_err_deg = to_target.dot(up).atan2(to_target.dot(fwd)).to_degrees();
            let candidate = TargetSample {
                target_id: target.target_id,
                angle_deg: effective_angle,
                range_weight: rw,
                angular_err_deg: Vec2::new(yaw_err_deg, pitch_err_deg),
                to_target_dir: to_target,
            };

            if best.is_none_or(|b| candidate.angle_deg < b.angle_deg) {
                best = Some(candidate);
            }
        }
        best
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "arena.aim_assist.adhesion_friction".into(),
                intent:
                    "Gamepad reticle slowdown strength inside target friction cone (0 on mouse)"
                        .into(),
                unit: "0..1".into(),
                min: 0.0,
                max: 0.9,
                default_value: f64::from(self.config.adhesion_friction_strength),
            },
            FeelSpecKnob {
                key: "arena.aim_assist.rotational_strength".into(),
                intent: "Gamepad rotational aim-assist strength during active input (0 on mouse)"
                    .into(),
                unit: "0..1".into(),
                min: 0.0,
                max: 0.8,
                default_value: f64::from(self.config.rotational_assist_strength),
            },
            FeelSpecKnob {
                key: "arena.aim_assist.magnetism_cone_deg".into(),
                intent:
                    "Gamepad bullet-magnetism cone half-angle within optimal range (0 on mouse)"
                        .into(),
                unit: "deg".into(),
                min: 0.0,
                max: 6.0,
                default_value: f64::from(self.config.magnetism_cone_deg),
            },
            FeelSpecKnob {
                key: "arena.aim_assist.magnetism_strength".into(),
                intent: "Gamepad bullet-magnetism angular pull fraction (0 on mouse)".into(),
                unit: "0..1".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.config.magnetism_strength),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        let v = value as f32;
        match key {
            "arena.aim_assist.adhesion_friction" => {
                self.config.adhesion_friction_strength = v.clamp(0.0, 0.9);
            }
            "arena.aim_assist.rotational_strength" => {
                self.config.rotational_assist_strength = v.clamp(0.0, 0.8);
            }
            "arena.aim_assist.magnetism_cone_deg" => {
                self.config.magnetism_cone_deg = v.clamp(0.0, 6.0);
            }
            "arena.aim_assist.magnetism_strength" => {
                self.config.magnetism_strength = v.clamp(0.0, 1.0);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct TargetSample {
    target_id: u64,
    angle_deg: f32,
    range_weight: f32,
    angular_err_deg: Vec2,
    to_target_dir: Vec3,
}

// ============================================================================
// 5. DOOM Eternal Push-Forward Combat Loop (`GloryStaggerState`)
// ============================================================================

/// Phase of an enemy's stagger & glory execution state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum StaggerPhase {
    #[default]
    Normal,
    Staggered {
        remaining_sec: f32,
        weakpoint_broken: bool,
    },
    Executing {
        remaining_sec: f32,
        weakpoint_broken: bool,
        style: FinisherStyle,
    },
    Finished,
}

/// Execution style classification influencing drop bonuses & animation cues.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FinisherStyle {
    Standard,
    MomentumAerial,
    WeakpointBreak,
}

/// Tunable parameters for [`GloryStaggerState`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GloryStaggerConfig {
    /// Cumulative stagger points required to enter the vulnerable `Staggered` window.
    pub stagger_threshold: f32,
    /// Flat stagger bonus awarded when destroying an enemy weakpoint.
    pub weakpoint_break_stagger_bonus: f32,
    /// Duration the enemy remains staggered & open for a finisher (seconds).
    pub stagger_window_sec: f32,
    /// Duration of the close-range execution animation before rewards spawn (seconds).
    pub execution_duration_sec: f32,
    /// Post-recovery immunity preventing infinite stunlock if player misses the window (seconds).
    pub recovery_immunity_sec: f32,
    /// Maximum ground distance to initiate a close-range finisher (meters).
    pub finisher_range_m: f32,
    /// Extended lunge range when the attacker is airborne or dashing (meters).
    pub momentum_lunge_range_m: f32,
    /// Base armor restored on a standard finisher.
    pub base_armor_drop: f32,
    /// Base health restored on a standard finisher.
    pub base_health_drop: f32,
    /// Base magazine/reserve ammo fraction restored (`0.0..=1.0`).
    pub base_ammo_fraction_drop: f32,
    /// Bonus multiplier applied to armor/health/ammo drops when a weakpoint was broken.
    pub weakpoint_reward_multiplier: f32,
}

impl Default for GloryStaggerConfig {
    fn default() -> Self {
        Self {
            stagger_threshold: 100.0,
            weakpoint_break_stagger_bonus: 65.0,
            stagger_window_sec: 3.5,
            execution_duration_sec: 0.45,
            recovery_immunity_sec: 1.5,
            finisher_range_m: 4.0,
            momentum_lunge_range_m: 6.0,
            base_armor_drop: 25.0,
            base_health_drop: 20.0,
            base_ammo_fraction_drop: 0.25,
            weakpoint_reward_multiplier: 1.5,
        }
    }
}

/// Event emitted when damage or weakpoint break advances [`GloryStaggerState`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum StaggerEvent {
    WeakpointBroken {
        bonus_stagger: f32,
        entered_stagger: bool,
    },
    EnteredStagger {
        window_sec: f32,
        weakpoint_broken: bool,
    },
    Recovered,
}

/// Rejection reason when [`GloryStaggerState::try_start_finisher`] fails.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GloryFinisherRejected {
    NotStaggered,
    OutOfRange { distance_m: f32, max_range_m: f32 },
}

/// Reward bundle dropped upon completing a close-range glory finisher.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GloryFinisherReward {
    pub armor_restored: f32,
    pub health_restored: f32,
    pub ammo_fraction_restored: f32,
    pub weakpoint_bonus_applied: bool,
    pub style: FinisherStyle,
}

/// DOOM Eternal push-forward stagger & close-range execution state machine.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GloryStaggerState {
    pub config: GloryStaggerConfig,
    pub phase: StaggerPhase,
    pub stagger_meter: f32,
    pub weakpoints_broken: u32,
    pub recovery_immunity_remaining: f32,
}

impl Default for GloryStaggerState {
    fn default() -> Self {
        Self::new(GloryStaggerConfig::default())
    }
}

impl GloryStaggerState {
    /// Creates a new [`GloryStaggerState`] in `StaggerPhase::Normal`.
    #[must_use]
    pub fn new(config: GloryStaggerConfig) -> Self {
        Self {
            config,
            phase: StaggerPhase::Normal,
            stagger_meter: 0.0,
            weakpoints_broken: 0,
            recovery_immunity_remaining: 0.0,
        }
    }

    /// True while the enemy is open to a close-range glory finisher.
    #[must_use]
    pub const fn is_staggered(&self) -> bool {
        matches!(self.phase, StaggerPhase::Staggered { .. })
    }

    /// Records incoming combat damage and optional weakpoint break, potentially triggering stagger.
    pub fn register_hit(
        &mut self,
        damage: f32,
        hit_zone: HitZone,
        is_weakpoint_break: bool,
    ) -> Option<StaggerEvent> {
        if !matches!(self.phase, StaggerPhase::Normal) {
            return None;
        }
        if self.recovery_immunity_remaining > 0.0 && !is_weakpoint_break {
            return None;
        }

        let zone_scale = match hit_zone {
            HitZone::Vulnerable => 2.25,
            HitZone::Head => 1.65,
            HitZone::Torso => 1.0,
            HitZone::Limb => 0.85,
        };
        let mut added = damage.max(0.0) * zone_scale;
        if is_weakpoint_break {
            self.weakpoints_broken = self.weakpoints_broken.saturating_add(1);
            added += self.config.weakpoint_break_stagger_bonus.max(0.0);
            self.recovery_immunity_remaining = 0.0;
        }

        self.stagger_meter = (self.stagger_meter + added).min(self.config.stagger_threshold * 2.0);
        let entered = self.stagger_meter >= self.config.stagger_threshold;
        if entered {
            let wp = self.weakpoints_broken > 0;
            self.phase = StaggerPhase::Staggered {
                remaining_sec: self.config.stagger_window_sec.max(0.1),
                weakpoint_broken: wp,
            };
            if is_weakpoint_break {
                return Some(StaggerEvent::WeakpointBroken {
                    bonus_stagger: self.config.weakpoint_break_stagger_bonus,
                    entered_stagger: true,
                });
            }
            return Some(StaggerEvent::EnteredStagger {
                window_sec: self.config.stagger_window_sec,
                weakpoint_broken: wp,
            });
        }

        is_weakpoint_break.then_some(StaggerEvent::WeakpointBroken {
            bonus_stagger: self.config.weakpoint_break_stagger_bonus,
            entered_stagger: false,
        })
    }

    /// Attempts to initiate a close-range push-forward finisher on a staggered target.
    pub fn try_start_finisher(
        &mut self,
        attacker_pos: Vec3,
        target_pos: Vec3,
        has_momentum_or_airborne: bool,
    ) -> Result<FinisherStyle, GloryFinisherRejected> {
        let StaggerPhase::Staggered {
            weakpoint_broken, ..
        } = self.phase
        else {
            return Err(GloryFinisherRejected::NotStaggered);
        };

        let dist = (target_pos - attacker_pos).length();
        let max_range = if has_momentum_or_airborne {
            self.config
                .momentum_lunge_range_m
                .max(self.config.finisher_range_m)
        } else {
            self.config.finisher_range_m
        };

        if dist > max_range {
            return Err(GloryFinisherRejected::OutOfRange {
                distance_m: dist,
                max_range_m: max_range,
            });
        }

        let style = if weakpoint_broken {
            FinisherStyle::WeakpointBreak
        } else if has_momentum_or_airborne {
            FinisherStyle::MomentumAerial
        } else {
            FinisherStyle::Standard
        };

        self.phase = StaggerPhase::Executing {
            remaining_sec: self.config.execution_duration_sec.max(0.01),
            weakpoint_broken,
            style,
        };
        Ok(style)
    }

    /// Advances stagger/execution timers and yields [`GloryFinisherReward`] on completion.
    pub fn tick(&mut self, dt: f32) -> (Option<GloryFinisherReward>, Option<StaggerEvent>) {
        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return (None, None);
        }

        self.recovery_immunity_remaining = (self.recovery_immunity_remaining - dt).max(0.0);

        match self.phase {
            StaggerPhase::Normal | StaggerPhase::Finished => (None, None),
            StaggerPhase::Staggered {
                mut remaining_sec,
                weakpoint_broken,
            } => {
                remaining_sec -= dt;
                if remaining_sec <= 0.0 {
                    self.phase = StaggerPhase::Normal;
                    self.stagger_meter = self.config.stagger_threshold * 0.25;
                    self.recovery_immunity_remaining = self.config.recovery_immunity_sec;
                    (None, Some(StaggerEvent::Recovered))
                } else {
                    self.phase = StaggerPhase::Staggered {
                        remaining_sec,
                        weakpoint_broken,
                    };
                    (None, None)
                }
            }
            StaggerPhase::Executing {
                mut remaining_sec,
                weakpoint_broken,
                style,
            } => {
                remaining_sec -= dt;
                if remaining_sec <= 0.0 {
                    self.phase = StaggerPhase::Finished;
                    let mult = if weakpoint_broken {
                        self.config.weakpoint_reward_multiplier.max(1.0)
                    } else {
                        1.0
                    };
                    let reward = GloryFinisherReward {
                        armor_restored: self.config.base_armor_drop * mult,
                        health_restored: self.config.base_health_drop * mult,
                        ammo_fraction_restored: (self.config.base_ammo_fraction_drop * mult)
                            .clamp(0.0, 1.0),
                        weakpoint_bonus_applied: weakpoint_broken,
                        style,
                    };
                    (Some(reward), None)
                } else {
                    self.phase = StaggerPhase::Executing {
                        remaining_sec,
                        weakpoint_broken,
                        style,
                    };
                    (None, None)
                }
            }
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "arena.glory.stagger_window_sec".into(),
                intent: "Duration an enemy remains open for a push-forward glory finisher".into(),
                unit: "s".into(),
                min: 1.0,
                max: 8.0,
                default_value: f64::from(self.config.stagger_window_sec),
            },
            FeelSpecKnob {
                key: "arena.glory.weakpoint_stagger_bonus".into(),
                intent: "Bonus stagger added upon breaking a target weakpoint".into(),
                unit: "pts".into(),
                min: 0.0,
                max: 200.0,
                default_value: f64::from(self.config.weakpoint_break_stagger_bonus),
            },
            FeelSpecKnob {
                key: "arena.glory.base_armor_drop".into(),
                intent: "Armor restored by a close-range glory finisher".into(),
                unit: "armor".into(),
                min: 0.0,
                max: 100.0,
                default_value: f64::from(self.config.base_armor_drop),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        let v = value as f32;
        match key {
            "arena.glory.stagger_window_sec" => {
                self.config.stagger_window_sec = v.clamp(1.0, 8.0);
            }
            "arena.glory.weakpoint_stagger_bonus" => {
                self.config.weakpoint_break_stagger_bonus = v.clamp(0.0, 200.0);
            }
            "arena.glory.base_armor_drop" => self.config.base_armor_drop = v.clamp(0.0, 100.0),
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

/// Returns all combined [`FeelSpecKnob`] descriptors for `arena_kinetic` subsystems.
#[must_use]
pub fn arena_kinetic_feel_specs() -> Vec<FeelSpecKnob> {
    let mut specs = KineticAirController::default().feel_specs();
    specs.extend(WallRunState::default().feel_specs());
    specs.extend(DualRecoilRig::default().feel_specs());
    specs.extend(TacSprintState::default().feel_specs());
    specs.extend(AimAssistEnvelope::default().feel_specs());
    specs.extend(GloryStaggerState::default().feel_specs());
    specs
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quake_90_deg_wishdir_airstrafe_strictly_increases_speed_above_ground_wish_speed() {
        let mut air = KineticAirController::default();
        let ground_wish_speed = air.config.ground_wish_speed;
        air.velocity = Vec3::new(0.0, 4.0, ground_wish_speed);
        air.was_grounded = false;

        // Straight W-key (+Z) mid-air at ground_wish_speed must NOT inflate speed above ground cap.
        let straight = air.step(
            1.0 / 120.0,
            KineticAirInput {
                wish_dir: Vec3::Z,
                grounded: false,
                ..KineticAirInput::default()
            },
        );
        assert!(
            (straight.horizontal_speed - ground_wish_speed).abs() < 1e-4,
            "holding straight forward in mid-air must not accelerate past wish_speed"
        );

        // Air-strafing at 90 degrees perpendicular to current horizontal velocity continuously
        // gives current_proj == 0, producing authentic emergent speed gain strictly above ground_wish_speed!
        for _ in 0..90 {
            let horiz = Vec3::new(air.velocity.x, 0.0, air.velocity.z).normalize();
            let perp_90 = Vec3::new(-horiz.z, 0.0, horiz.x);
            assert!(horiz.dot(perp_90).abs() < 1e-5);
            air.step(
                1.0 / 120.0,
                KineticAirInput {
                    wish_dir: perp_90,
                    grounded: false,
                    ..KineticAirInput::default()
                },
            );
        }

        assert!(
            air.horizontal_speed() > ground_wish_speed + 1.5,
            "90-deg air-strafe should exceed ground_wish_speed ({}), got {}",
            ground_wish_speed,
            air.horizontal_speed()
        );
    }

    #[test]
    fn slide_hop_and_bhop_grace_preserve_momentum_across_landing_tick() {
        let mut air = KineticAirController::new(KineticAirConfig {
            bhop_grace_ticks: 3,
            slide_hop_boost: 0.4,
            ..KineticAirConfig::default()
        });
        let overspeed = 12.5;
        air.velocity = Vec3::new(0.0, -3.0, overspeed);
        air.was_grounded = false;

        // Landing tick 0: player touches ground without jumping yet -> bhop_grace_ticks bypasses friction.
        let land = air.step(
            1.0 / 60.0,
            KineticAirInput {
                wish_dir: Vec3::Z,
                grounded: true,
                jump_pressed: false,
                crouch_held: true,
                suppress_double_jump: false,
            },
        );
        assert!(land.friction_bypassed);
        assert!((land.horizontal_speed - overspeed).abs() < 1e-4);

        // Tick 1 (still inside bhop_grace_ticks): player executes crouch slide-hop jump.
        let hop = air.step(
            1.0 / 60.0,
            KineticAirInput {
                wish_dir: Vec3::Z,
                grounded: true,
                jump_pressed: true,
                crouch_held: true,
                suppress_double_jump: false,
            },
        );
        assert!(hop.jumped);
        assert!(hop.slide_hopped);
        assert!(hop.friction_bypassed);
        assert!(hop.airborne_after_step);
        assert!(
            hop.horizontal_speed >= overspeed + 0.35,
            "slide-hop within grace window must preserve & boost momentum, got {}",
            hop.horizontal_speed
        );

        // Contrast: exhausting bhop_grace_ticks without jumping applies ground friction and bleeds speed.
        let mut slow = KineticAirController::new(KineticAirConfig {
            bhop_grace_ticks: 2,
            ..KineticAirConfig::default()
        });
        slow.velocity = Vec3::new(0.0, -2.0, overspeed);
        slow.was_grounded = false;
        for _ in 0..6 {
            slow.step(
                1.0 / 60.0,
                KineticAirInput {
                    wish_dir: Vec3::Z,
                    grounded: true,
                    ..KineticAirInput::default()
                },
            );
        }
        assert!(slow.horizontal_speed() < overspeed - 0.3);
    }

    #[test]
    fn titanfall_wall_run_resets_double_jump_curves_gravity_banks_and_boosts_jump_off() {
        let mut air = KineticAirController {
            velocity: Vec3::new(0.0, -4.0, -9.0),
            was_grounded: false,
            ..KineticAirController::default()
        };

        // Burn double-jump mid-air before latching wall.
        let dj = air.step(
            1.0 / 60.0,
            KineticAirInput {
                wish_dir: Vec3::NEG_Z,
                grounded: false,
                jump_pressed: true,
                ..KineticAirInput::default()
            },
        );
        assert!(dj.double_jumped);
        assert_eq!(air.double_jumps_remaining, 0);

        // Moving -Z (right = +X): wall on player's LEFT has outward normal = +X!
        let mut wall = WallRunState::default();
        let attach = wall.step_with_air_controller(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: false,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 101,
                    wall_normal: Vec3::X,
                    distance: 0.4,
                }),
            },
            &mut air,
        );
        assert_eq!(attach.action, WallRunAction::Attached);
        assert_eq!(attach.side, Some(WallSide::Left));
        assert!(attach.reset_double_jump);
        assert_eq!(
            air.double_jumps_remaining, air.config.max_double_jumps,
            "wall-run attach must reset double-jump charge"
        );
        let early_g = attach.gravity_scale;

        // Curve along wall for 0.6s: camera banks smoothly toward +15 deg and gravity scale rises.
        let mut mid = attach;
        for i in 0..36 {
            let angle = (i as f32) * 0.008;
            let curved_normal = Vec3::new(angle.cos(), 0.0, angle.sin()).normalize();
            mid = wall.step_with_air_controller(
                1.0 / 60.0,
                WallRunInput {
                    grounded: false,
                    jump_pressed: false,
                    look_dir: Vec3::NEG_Z,
                    wall_contact: Some(WallContactProbe {
                        wall_id: 102,
                        wall_normal: curved_normal,
                        distance: 0.4,
                    }),
                },
                &mut air,
            );
            assert_eq!(mid.action, WallRunAction::Continuing);
        }
        assert!(mid.gravity_scale > early_g);
        assert!(mid.camera_bank_deg > 12.0 && mid.camera_bank_deg <= 15.01);

        let pre_jump_speed = air.horizontal_speed();
        // Look away from wall (+X and -Z diagonal) and jump off!
        let jump_off = wall.step_with_air_controller(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: true,
                look_dir: Vec3::new(1.0, 0.0, -1.0).normalize(),
                wall_contact: Some(WallContactProbe {
                    wall_id: 102,
                    wall_normal: Vec3::X,
                    distance: 0.4,
                }),
            },
            &mut air,
        );
        assert_eq!(jump_off.action, WallRunAction::JumpedOff);
        assert!(!jump_off.active);
        assert!(air.velocity.y >= wall.config.jump_off_up_speed - 0.01);
        assert!(
            air.horizontal_speed() > pre_jump_speed + 3.0,
            "look-away + normal jump-off must boost horizontal speed"
        );

        // Same-wall re-latch cooldown blocks immediate re-attach to wall 102 until cooldown expires.
        let blocked = wall.step_with_air_controller(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: false,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 102,
                    wall_normal: Vec3::X,
                    distance: 0.4,
                }),
            },
            &mut air,
        );
        assert_eq!(blocked.action, WallRunAction::None);
        assert!(!blocked.active);
    }

    #[test]
    fn cod_dual_recoil_decouples_aim_from_visual_kick_and_settles_to_zero() {
        let mut rig_full = DualRecoilRig::default();
        let mut rig_zero_vis = DualRecoilRig::new(
            rig_full.pattern_seed,
            DualRecoilConfig {
                visual_pitch_kick_deg: 0.0,
                visual_yaw_kick_deg: 0.0,
                visual_roll_kick_deg: 0.0,
                visual_kickback_z: 0.0,
                visual_kick_up_y: 0.0,
                ..DualRecoilConfig::default()
            },
        );

        let mut peak_vis_pos = 0.0_f32;
        let mut peak_vis_rot = 0.0_f32;
        for _ in 0..8 {
            rig_full.fire_shot(1.0, 1.0);
            rig_zero_vis.fire_shot(1.0, 1.0);
            for _ in 0..4 {
                rig_full.tick(1.0 / 60.0);
                rig_zero_vis.tick(1.0 / 60.0);
                peak_vis_pos = peak_vis_pos.max(rig_full.visual_weapon_kick_pos().length());
                peak_vis_rot = peak_vis_rot.max(rig_full.visual_weapon_kick_rot_deg().length());
            }
        }

        // Strict decoupling: Layer 1 aim_kick_deg is bit-identical even with zeroed Layer 2 visual kick.
        assert_eq!(rig_full.aim_kick_deg(), rig_zero_vis.aim_kick_deg());
        assert!(rig_full.aim_kick_deg().y > 1.0);
        assert!(peak_vis_pos > 1e-3);
        assert!(peak_vis_rot > 0.1);
        assert!(peak_vis_rot <= rig_full.config.max_optic_bounce_deg + 1e-4);
        assert_eq!(rig_zero_vis.visual_weapon_kick_pos(), Vec3::ZERO);
        assert_eq!(rig_zero_vis.visual_weapon_kick_rot_deg(), Vec3::ZERO);

        // Both layers settle cleanly back to exact zero.
        for _ in 0..180 {
            rig_full.tick(1.0 / 60.0);
        }
        assert!(rig_full.is_settled());
        assert_eq!(rig_full.aim_kick_deg(), Vec2::ZERO);
        assert_eq!(rig_full.visual_weapon_kick_pos(), Vec3::ZERO);
        assert_eq!(rig_full.visual_weapon_kick_rot_deg(), Vec3::ZERO);
    }

    #[test]
    fn tac_sprint_double_tap_distinct_raise_gates_and_slide_cancel() {
        let mut tac = TacSprintState::default();
        assert!((tac.tac_sprint_stamina - 1.0).abs() < 1e-6);

        // First sprint tap enters normal Sprint.
        let s1 = tac.tick(
            1.0 / 60.0,
            TacSprintInput {
                forward_intent: 1.0,
                sprint_held: true,
                sprint_pressed: true,
                grounded: true,
                ..TacSprintInput::default()
            },
        );
        assert_eq!(s1.tier, SprintTier::Sprint);
        assert!((tac.active_to_fire_ms() - tac.config.sprint_to_fire_ms).abs() < 1e-4);

        // Firing from normal sprint applies sprint_to_fire_ms.
        let f_sprint = tac.tick(
            1.0 / 60.0,
            TacSprintInput {
                forward_intent: 1.0,
                fire_pressed: true,
                grounded: true,
                ..TacSprintInput::default()
            },
        );
        assert!(!f_sprint.can_fire);
        assert!(f_sprint.raise_gate_remaining_ms <= tac.config.sprint_to_fire_ms);

        // Wait out gate, then double-tap sprint within window -> TacSprint!
        for _ in 0..12 {
            tac.tick(
                1.0 / 60.0,
                TacSprintInput {
                    forward_intent: 1.0,
                    sprint_held: true,
                    grounded: true,
                    ..TacSprintInput::default()
                },
            );
        }
        tac.tick(
            1.0 / 60.0,
            TacSprintInput {
                forward_intent: 1.0,
                sprint_held: true,
                sprint_pressed: true,
                grounded: true,
                ..TacSprintInput::default()
            },
        );
        let s2 = tac.tick(
            0.08,
            TacSprintInput {
                forward_intent: 1.0,
                sprint_held: true,
                sprint_pressed: true,
                grounded: true,
                ..TacSprintInput::default()
            },
        );
        assert_eq!(s2.tier, SprintTier::TacSprint);
        assert!(s2.target_speed > tac.config.sprint_speed);
        assert!(s2.tac_sprint_stamina < 1.0);
        assert!(tac.config.tac_sprint_to_fire_ms > tac.config.sprint_to_fire_ms);

        // Firing from TacSprint incurs larger tac_sprint_to_fire_ms gate; slide cancels it!
        let f_tac = tac.tick(
            1.0 / 120.0,
            TacSprintInput {
                forward_intent: 1.0,
                fire_pressed: true,
                grounded: true,
                ..TacSprintInput::default()
            },
        );
        assert!(f_tac.raise_gate_remaining_ms > tac.config.sprint_to_fire_ms);
        let canceled = tac.tick(
            1.0 / 120.0,
            TacSprintInput {
                forward_intent: 1.0,
                slide_pressed: true,
                grounded: true,
                ..TacSprintInput::default()
            },
        );
        assert!(canceled.canceled_by_slide);
        assert_eq!(canceled.tier, SprintTier::Walk);
        assert!(canceled.raise_gate_remaining_ms <= tac.config.slide_cancel_to_fire_ms);
    }

    #[test]
    fn mouse_keyboard_guarantees_exact_zero_aim_assist_while_gamepad_applies_bounded_parity() {
        let assist = AimAssistEnvelope::default();
        // Facing -Z (right = +X): target at +0.45 on X is ~1.29 deg to the RIGHT.
        let targets = [AimAssistTarget {
            target_id: 7,
            center: Vec3::new(0.45, 0.0, -20.0),
            radius: 0.35,
        }];
        let raw_delta = Vec2::new(1.5, -0.4);
        let shot_dir = Vec3::NEG_Z;

        // MouseKeyboard: exact 0.0 modification on BOTH reticle assist and bullet magnetism.
        let mk_reticle = assist.evaluate_reticle_assist(
            InputDeviceKind::MouseKeyboard,
            Vec3::ZERO,
            Vec3::NEG_Z,
            raw_delta,
            Vec2::new(1.0, 0.0),
            &targets,
            1.0,
            1.0 / 60.0,
        );
        assert_eq!(mk_reticle.effective_look_delta_deg, raw_delta);
        assert_eq!(mk_reticle.rotational_nudge_deg, Vec2::ZERO);
        assert!((mk_reticle.friction_scale - 1.0).abs() < 1e-7);
        assert!(mk_reticle.engaged_target_id.is_none());

        let mk_mag = assist.apply_bullet_magnetism(
            InputDeviceKind::MouseKeyboard,
            Vec3::ZERO,
            shot_dir,
            &targets,
        );
        assert_eq!(mk_mag.adjusted_dir, shot_dir);
        assert!((mk_mag.deflection_deg - 0.0).abs() < 1e-7);
        assert!(mk_mag.target_id.is_none());

        // Gamepad: bounded friction slowdown (< 1.0), rotational assist, and bounded magnetism.
        let gp_reticle = assist.evaluate_reticle_assist(
            InputDeviceKind::Gamepad,
            Vec3::ZERO,
            Vec3::NEG_Z,
            raw_delta,
            Vec2::new(1.0, 0.0),
            &targets,
            1.0,
            1.0 / 60.0,
        );
        assert_eq!(gp_reticle.engaged_target_id, Some(7));
        assert!(gp_reticle.friction_scale < 1.0 && gp_reticle.friction_scale >= 0.1);
        assert!(gp_reticle.rotational_nudge_deg.x > 0.0);

        let gp_mag =
            assist.apply_bullet_magnetism(InputDeviceKind::Gamepad, Vec3::ZERO, shot_dir, &targets);
        assert_eq!(gp_mag.target_id, Some(7));
        assert!(
            gp_mag.deflection_deg > 0.0
                && gp_mag.deflection_deg <= assist.config.magnetism_cone_deg
        );
        assert!(gp_mag.adjusted_dir.x > 0.0);
    }

    #[test]
    fn glory_stagger_weakpoint_break_and_close_range_finisher_rewards() {
        let mut stagger = GloryStaggerState::default();

        // Non-lethal body hit builds stagger without entering stagger yet.
        assert!(stagger.register_hit(35.0, HitZone::Torso, false).is_none());
        assert!(!stagger.is_staggered());

        // Weakpoint break adds bonus stagger and triggers Staggered window!
        let ev = stagger.register_hit(15.0, HitZone::Vulnerable, true);
        assert!(matches!(
            ev,
            Some(StaggerEvent::WeakpointBroken {
                entered_stagger: true,
                ..
            })
        ));
        assert!(stagger.is_staggered());

        // Too far away -> rejected.
        assert!(matches!(
            stagger.try_start_finisher(Vec3::ZERO, Vec3::new(0.0, 0.0, 12.0), false),
            Err(GloryFinisherRejected::OutOfRange { .. })
        ));

        // Close-range push-forward finisher -> executes and grants boosted armor/health/ammo!
        let style = stagger
            .try_start_finisher(Vec3::ZERO, Vec3::new(0.0, 0.0, 3.0), false)
            .expect("within close finisher range");
        assert_eq!(style, FinisherStyle::WeakpointBreak);

        let mut reward = None;
        for _ in 0..40 {
            let (r, _) = stagger.tick(1.0 / 60.0);
            if r.is_some() {
                reward = r;
                break;
            }
        }
        let drop = reward.expect("finisher should complete and grant drops");
        assert!(drop.weakpoint_bonus_applied);
        assert!(drop.armor_restored > stagger.config.base_armor_drop);
        assert!(drop.health_restored > stagger.config.base_health_drop);
        assert!(drop.ammo_fraction_restored > stagger.config.base_ammo_fraction_drop);
    }

    #[test]
    fn arena_kinetic_feel_specs_roundtrip_and_bounds() {
        let mut air = KineticAirController::default();
        air.apply_feel_knob("arena.air_accel", 65.0).unwrap();
        air.apply_feel_knob("arena.bhop_grace_ticks", 5.0).unwrap();
        assert!((air.config.air_accel - 65.0).abs() < 1e-6);
        assert_eq!(air.config.bhop_grace_ticks, 5);
        assert!(air.apply_feel_knob("arena.unknown", 1.0).is_err());

        let mut wall = WallRunState::default();
        wall.apply_feel_knob("arena.wallrun_camera_bank_deg", 18.0)
            .unwrap();
        assert!((wall.config.camera_bank_deg - 18.0).abs() < 1e-6);

        let mut recoil = DualRecoilRig::default();
        recoil
            .apply_feel_knob("arena.recoil_max_optic_bounce_deg", 4.0)
            .unwrap();
        assert!((recoil.config.max_optic_bounce_deg - 4.0).abs() < 1e-6);

        let mut tac = TacSprintState::default();
        tac.apply_feel_knob("arena.tac_sprint_to_fire_ms", 260.0)
            .unwrap();
        assert!((tac.config.tac_sprint_to_fire_ms - 260.0).abs() < 1e-6);

        let mut assist = AimAssistEnvelope::default();
        assist
            .apply_feel_knob("arena.aim_assist.adhesion_friction", 0.55)
            .unwrap();
        assert!((assist.config.adhesion_friction_strength - 0.55).abs() < 1e-6);

        let mut glory = GloryStaggerState::default();
        glory
            .apply_feel_knob("arena.glory.base_armor_drop", 40.0)
            .unwrap();
        assert!((glory.config.base_armor_drop - 40.0).abs() < 1e-6);

        let specs = crate::default_fps_feel_specs();
        assert!(specs.iter().any(|k| k.key == "arena.air_accel"));
        assert!(
            specs
                .iter()
                .any(|k| k.key == "arena.wallrun_camera_bank_deg")
        );
        assert!(
            specs
                .iter()
                .any(|k| k.key == "arena.recoil_visual_pitch_deg")
        );
        assert!(specs.iter().any(|k| k.key == "arena.tac_sprint_to_fire_ms"));
        assert!(
            specs
                .iter()
                .any(|k| k.key == "arena.aim_assist.adhesion_friction")
        );
        assert!(specs.iter().any(|k| k.key == "arena.glory.base_armor_drop"));
    }

    #[test]
    fn wall_run_allows_opposite_wall_immediately_and_relatches_same_wall_after_cooldown() {
        let mut wall = WallRunState::default();
        let mut vel = Vec3::new(0.0, 0.0, -9.0);

        let a1 = wall.step(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: false,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 1,
                    wall_normal: Vec3::X,
                    distance: 0.3,
                }),
            },
            &mut vel,
        );
        assert_eq!(a1.action, WallRunAction::Attached);

        // Jump off wall 1.
        let j1 = wall.step(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: true,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 1,
                    wall_normal: Vec3::X,
                    distance: 0.3,
                }),
            },
            &mut vel,
        );
        assert_eq!(j1.action, WallRunAction::JumpedOff);

        // Immediately latch opposite wall (wall 2 on right, normal = -X) despite wall 1 cooldown.
        let a2 = wall.step(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: false,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 2,
                    wall_normal: Vec3::NEG_X,
                    distance: 0.3,
                }),
            },
            &mut vel,
        );
        assert_eq!(a2.action, WallRunAction::Attached);
        assert_eq!(a2.side, Some(WallSide::Right));
        assert!(a2.camera_bank_deg < 0.0);

        // Jump off wall 2 and wait out cooldown before re-latching wall 2.
        wall.step(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: true,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 2,
                    wall_normal: Vec3::NEG_X,
                    distance: 0.3,
                }),
            },
            &mut vel,
        );
        for _ in 0..30 {
            wall.step(
                1.0 / 60.0,
                WallRunInput {
                    grounded: false,
                    jump_pressed: false,
                    look_dir: Vec3::NEG_Z,
                    wall_contact: None,
                },
                &mut vel,
            );
        }
        let relatch = wall.step(
            1.0 / 60.0,
            WallRunInput {
                grounded: false,
                jump_pressed: false,
                look_dir: Vec3::NEG_Z,
                wall_contact: Some(WallContactProbe {
                    wall_id: 2,
                    wall_normal: Vec3::NEG_X,
                    distance: 0.3,
                }),
            },
            &mut vel,
        );
        assert_eq!(relatch.action, WallRunAction::Attached);
    }

    #[test]
    fn aim_assist_respects_range_cutoff_and_active_input_gate_and_recoil_compensates_aim_only() {
        let assist = AimAssistEnvelope::default();
        let far_target = [AimAssistTarget {
            target_id: 99,
            center: Vec3::new(0.4, 0.0, -80.0), // past optimal_range_max_m (45) + tail (15) = 60m
            radius: 0.4,
        }];
        let out_of_range = assist.evaluate_reticle_assist(
            InputDeviceKind::Gamepad,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 0.0),
            &far_target,
            1.0,
            1.0 / 60.0,
        );
        assert!(out_of_range.engaged_target_id.is_none());
        assert!((out_of_range.friction_scale - 1.0).abs() < 1e-6);

        // In-range target with zero stick/look input: rotational assist stays 0.0 (anti-exploit).
        let near_target = [AimAssistTarget {
            target_id: 100,
            center: Vec3::new(0.45, 0.0, -20.0),
            radius: 0.35,
        }];
        let idle_gp = assist.evaluate_reticle_assist(
            InputDeviceKind::Gamepad,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec2::ZERO,
            Vec2::ZERO,
            &near_target,
            1.0,
            1.0 / 60.0,
        );
        assert_eq!(idle_gp.engaged_target_id, Some(100));
        assert_eq!(idle_gp.rotational_nudge_deg, Vec2::ZERO);

        // DualRecoilRig manual compensation reduces aim climb without altering visual weapon kick.
        let mut rig = DualRecoilRig::default();
        rig.fire_shot(0.5, 1.0);
        rig.tick(1.0 / 60.0);
        let vis_pos_before = rig.visual_weapon_kick_pos();
        let vis_rot_before = rig.visual_weapon_kick_rot_deg();
        let aim_before = rig.aim_kick_deg();
        rig.compensate_aim_input(Vec2::new(0.0, -aim_before.y * 0.5));
        assert!(rig.aim_kick_deg().y < aim_before.y);
        assert_eq!(rig.visual_weapon_kick_pos(), vis_pos_before);
        assert_eq!(rig.visual_weapon_kick_rot_deg(), vis_rot_before);
    }

    #[test]
    fn glory_stagger_window_expiry_recovers_and_aerial_finisher_extends_lunge_range() {
        let mut stagger = GloryStaggerState::default();
        stagger.register_hit(110.0, HitZone::Torso, false);
        assert!(stagger.is_staggered());

        // Aerial/dash momentum allows lunge up to momentum_lunge_range_m (6.0m > 4.0m standard).
        assert!(matches!(
            stagger.try_start_finisher(Vec3::ZERO, Vec3::new(0.0, 0.0, 5.0), false),
            Err(GloryFinisherRejected::OutOfRange { .. })
        ));

        // Let stagger window expire without executing -> recovers to Normal with immunity.
        let mut recovered = false;
        for _ in 0..250 {
            let (_, ev) = stagger.tick(1.0 / 60.0);
            if matches!(ev, Some(StaggerEvent::Recovered)) {
                recovered = true;
                break;
            }
        }
        assert!(recovered);
        assert!(!stagger.is_staggered());
        assert!(stagger.recovery_immunity_remaining > 0.0);

        // Wait out immunity, re-stagger, and finish via MomentumAerial at 5.0m!
        for _ in 0..100 {
            stagger.tick(1.0 / 60.0);
        }
        stagger.register_hit(110.0, HitZone::Torso, false);
        let style = stagger
            .try_start_finisher(Vec3::ZERO, Vec3::new(0.0, 0.0, 5.0), true)
            .expect("aerial momentum extends finisher lunge range");
        assert_eq!(style, FinisherStyle::MomentumAerial);
    }

    #[test]
    fn all_six_controllers_safe_dt_edge_cases_never_poison_state() {
        let edge_dts = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0, 10.0];

        // 1. KineticAirController + accelerate_wishdir
        let mut air = KineticAirController {
            velocity: Vec3::new(4.0, 0.0, 6.0),
            ..KineticAirController::default()
        };
        for &dt in &edge_dts {
            let acc = accelerate_wishdir(air.velocity, Vec3::X, 8.0, 12.0, dt);
            assert!(acc.is_finite(), "accelerate_wishdir non-finite for dt={dt}");
            let out = air.step(
                dt,
                KineticAirInput {
                    wish_dir: Vec3::Z,
                    grounded: true,
                    jump_pressed: false,
                    crouch_held: false,
                    suppress_double_jump: false,
                },
            );
            assert!(
                out.velocity.is_finite() && out.horizontal_speed.is_finite(),
                "KineticAirController poisoned for dt={dt}: {out:?}"
            );
        }

        // 2. WallRunState
        let mut wall = WallRunState::default();
        let mut vel = Vec3::new(0.0, 1.0, 9.0);
        let probe = WallContactProbe {
            wall_id: 1,
            wall_normal: Vec3::X,
            distance: 0.4,
        };
        for &dt in &edge_dts {
            let out = wall.step(
                dt,
                WallRunInput {
                    grounded: false,
                    jump_pressed: false,
                    look_dir: Vec3::Z,
                    wall_contact: Some(probe),
                },
                &mut vel,
            );
            assert!(
                vel.is_finite()
                    && out.camera_bank_deg.is_finite()
                    && out.gravity_scale.is_finite()
                    && out.adhesion_velocity.is_finite(),
                "WallRunState poisoned for dt={dt}: vel={vel:?}, out={out:?}"
            );
        }

        // 3. DualRecoilRig (including non-finite fire_shot/compensate args)
        let mut recoil = DualRecoilRig::default();
        recoil.fire_shot(f32::NAN, f32::INFINITY);
        recoil.compensate_aim_input(Vec2::NAN);
        assert!(recoil.aim_kick_deg().is_finite());
        assert!(recoil.visual_weapon_kick_pos().is_finite());
        assert!(recoil.visual_weapon_kick_rot_deg().is_finite());
        recoil.fire_shot(0.5, 1.0);
        for &dt in &edge_dts {
            recoil.tick(dt);
            assert!(
                recoil.aim_kick_deg().is_finite()
                    && recoil.visual_weapon_kick_pos().is_finite()
                    && recoil.visual_weapon_kick_rot_deg().is_finite(),
                "DualRecoilRig poisoned for dt={dt}"
            );
        }

        // 4. TacSprintState
        let mut sprint = TacSprintState::default();
        for &dt in &edge_dts {
            let out = sprint.tick(
                dt,
                TacSprintInput {
                    forward_intent: 1.0,
                    sprint_held: true,
                    sprint_pressed: true,
                    tac_sprint_pressed: false,
                    slide_pressed: false,
                    ads_held: false,
                    fire_pressed: false,
                    grounded: true,
                },
            );
            assert!(
                out.target_speed.is_finite()
                    && out.tac_sprint_stamina.is_finite()
                    && out.raise_gate_remaining_ms.is_finite(),
                "TacSprintState poisoned for dt={dt}: {out:?}"
            );
        }

        // 5. AimAssistEnvelope
        let assist = AimAssistEnvelope::default();
        let targets = [AimAssistTarget {
            target_id: 7,
            center: Vec3::new(0.25, 1.6, 12.0),
            radius: 0.45,
        }];
        for &dt in &edge_dts {
            let out = assist.evaluate_reticle_assist(
                InputDeviceKind::Gamepad,
                Vec3::new(0.0, 1.6, 0.0),
                Vec3::Z,
                Vec2::new(1.0, 0.0),
                Vec2::new(0.6, 0.0),
                &targets,
                f32::NAN,
                dt,
            );
            assert!(
                out.effective_look_delta_deg.is_finite()
                    && out.rotational_nudge_deg.is_finite()
                    && out.friction_scale.is_finite(),
                "AimAssistEnvelope poisoned for dt={dt}: {out:?}"
            );
        }

        // 6. GloryStaggerState
        let mut stagger = GloryStaggerState::default();
        stagger.register_hit(110.0, HitZone::Torso, false);
        for &dt in &edge_dts {
            let _ = stagger.tick(dt);
            assert!(
                stagger.stagger_meter.is_finite()
                    && stagger.recovery_immunity_remaining.is_finite(),
                "GloryStaggerState poisoned for dt={dt}"
            );
        }
    }
}
