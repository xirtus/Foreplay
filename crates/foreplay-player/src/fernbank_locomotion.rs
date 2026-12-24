// SPDX-License-Identifier: MPL-2.0
//! Fernbank Live Locomotion & Heroic Wingsuit Flight Extensions (`MPL-2.0`).
//!
//! Strictly gated to `--fernbank` (`AssetProfile::Fernbank`) in `hyper_view.rs` so
//! Track H (`--hyper`) guided walks and checkpoint digests remain 100% untouched.
//!
//! Provides deterministic 120 Hz extensions atop `foreplay_physics::expedition`:
//! - **Double Jump:** Single mid-air jump (`air_jumps_remaining: u8`) resetting on
//!   grounded, vaulting/climbing, or swimming contact.
//! - **Sprint-Slide:** Smooth 0.55 s (`66` ticks @ 120 Hz) momentum burst (`+3.2 m/s`)
//!   decaying cleanly over time when triggered while moving fast on the ground.
//! - **Ledge-Boost / Climb Assist:** Forward carry-through momentum when finishing or
//!   jumping out of a vault/climb (`Mode::Vaulting`).
//! - **Wingsuit / Heroic Flight:** Mid-air aerodynamic glide (`KeyX` or high-altitude
//!   double-tap `Space`) with dive acceleration up to `38 m/s`, pull-up speed-to-lift
//!   conversion, gentle `-1.4 m/s` cruise sink, banking turn responsiveness, and
//!   automatic clean disengage on ground touchdown.

use bevy_math::{Vec2, Vec3};
use foreplay_physics::expedition::Mode;
use foreplay_physics::free_climb_ik::OVERHANG_NORMAL_Y_THRESHOLD;
use std::f32::consts::PI;

/// Fixed locomotion simulation frequency in Hz.
pub const LOCOMOTION_HZ: u32 = 120;
/// Fixed timestep in seconds (`1 / 120`).
pub const LOCOMOTION_DT: f32 = 1.0 / LOCOMOTION_HZ as f32;

/// Maximum consecutive air jumps before landing, climbing, or swimming.
pub const MAX_AIR_JUMPS: u8 = 1;
/// Upward velocity granted by a Double Jump (m/s).
pub const DOUBLE_JUMP_UPWARD_VEL: f32 = 7.4;
/// Forward directional boost granted by a Double Jump (m/s).
pub const DOUBLE_JUMP_FORWARD_BOOST: f32 = 2.4;
/// Maximum upward velocity at which a Double Jump may fire (prevents instant ground-jump stack).
pub const DOUBLE_JUMP_MAX_CURRENT_VY: f32 = 6.0;
/// Maximum horizontal speed after a Double Jump directional boost (m/s).
pub const DOUBLE_JUMP_MAX_HORIZ_SPEED: f32 = 12.0;

/// Duration of a Sprint-Slide in 120 Hz ticks (`0.55 s`).
pub const SLIDE_DURATION_TICKS: u16 = 66;
/// Cooldown after a Sprint-Slide finishes in 120 Hz ticks (`0.25 s`).
pub const SLIDE_COOLDOWN_TICKS: u16 = 30;
/// Initial horizontal speed burst added by a Sprint-Slide (m/s).
pub const SLIDE_BURST_SPEED: f32 = 3.2;
/// Minimum grounded horizontal speed required to initiate a Sprint-Slide (m/s).
pub const SLIDE_MIN_ENTRY_SPEED: f32 = 3.5;

/// Upward velocity granted by a Ledge-Boost jump out of a vault/climb (m/s).
pub const LEDGE_BOOST_UPWARD_VEL: f32 = 3.6;
/// Forward carry-through velocity granted by Ledge-Boost / Climb Assist (m/s).
pub const LEDGE_BOOST_FORWARD_VEL: f32 = 2.6;
/// Maximum normalized free-climb stamina (`0.0..=1.0`).
pub const CLIMB_STAMINA_MAX: f32 = 1.0;
/// Upward velocity boost granted by a live wall-climb assist step (m/s).
pub const CLIMB_WALL_BOOST_UPWARD_VEL: f32 = 4.2;
/// Base stamina cost per wall-climb assist step on a vertical wall.
pub const CLIMB_WALL_BOOST_STAMINA_COST: f32 = 0.14;
/// Stamina drain multiplier when climbing an overhang (`wall_normal.y < -0.15`).
pub const CLIMB_OVERHANG_DRAIN_MULTIPLIER: f32 = 2.5;
/// Stamina regeneration rate per second while grounded or swimming.
pub const CLIMB_STAMINA_REGEN_PER_SEC: f32 = 0.35;

/// Minimum forward airspeed while gliding in the wingsuit (m/s).
pub const WINGSUIT_MIN_SPEED: f32 = 11.0;
/// Level-flight cruise airspeed in the wingsuit (m/s).
pub const WINGSUIT_CRUISE_SPEED: f32 = 16.0;
/// Maximum dive airspeed in the wingsuit (m/s).
pub const WINGSUIT_MAX_SPEED: f32 = 38.0;
/// Gentle vertical sink rate at level cruise (m/s).
pub const WINGSUIT_CRUISE_SINK: f32 = -1.4;
/// Minimum altitude above ground (m) to deploy the wingsuit via airborne double-tap `Space`.
pub const WINGSUIT_MIN_DEPLOY_HEIGHT: f32 = 3.5;
/// Double-tap `Space` detection window in 120 Hz ticks (`0.30 s`).
pub const WINGSUIT_DOUBLE_TAP_WINDOW_TICKS: u16 = 36;
/// Banking horizontal steering responsiveness (rad/s).
pub const WINGSUIT_BANK_RESPONSE: f32 = 4.8;

/// HUD feedback cues emitted by [`FernbankLocomotionExt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocomotionCue {
    DoubleJump,
    SprintSlide,
    LedgeBoost,
    WingsuitEngaged,
    WingsuitDisengaged,
}

impl LocomotionCue {
    /// Short cue label (e.g. `"Double Jump"`).
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::DoubleJump => "Double Jump",
            Self::SprintSlide => "Slide",
            Self::LedgeBoost => "Ledge Boost",
            Self::WingsuitEngaged => "Wingsuit Engaged",
            Self::WingsuitDisengaged => "Wingsuit Disengaged",
        }
    }

    /// Full HUD notice string matching `hyper_view.rs` formatting.
    #[must_use]
    pub const fn hud_text(self) -> &'static str {
        match self {
            Self::DoubleJump => "Locomotion    /    Double Jump",
            Self::SprintSlide => "Locomotion    /    Slide",
            Self::LedgeBoost => "Locomotion    /    Ledge Boost",
            Self::WingsuitEngaged => "Flight    /    Wingsuit Engaged",
            Self::WingsuitDisengaged => "Flight    /    Wingsuit Disengaged",
        }
    }
}

/// Unit horizontal forward vector matching `Expedition::forward()` on the XZ plane.
#[inline]
#[must_use]
pub fn horizontal_forward(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, -yaw.cos())
}

#[inline]
fn wrap_angle_pi(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle < -PI {
        angle += 2.0 * PI;
    }
    angle
}

#[inline]
fn fnv1a_mix(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_mix_f32(hash: &mut u64, value: f32) {
    let normalized = if value == 0.0 { 0.0_f32 } else { value };
    fnv1a_mix(hash, &normalized.to_bits().to_le_bytes());
}

/// Per-session Fernbank locomotion extension state stepped at 120 Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct FernbankLocomotionExt {
    /// Remaining mid-air jumps (resets to `1` on grounded, vaulting/climbing, or swimming).
    pub air_jumps_remaining: u8,
    /// Remaining ticks in an active Sprint-Slide (`0` when idle).
    pub slide_ticks_remaining: u16,
    /// Cooldown ticks before another Sprint-Slide can begin.
    pub slide_cooldown_ticks: u16,
    /// Unit XZ direction of the active Sprint-Slide.
    pub slide_dir: [f32; 2],
    /// Grounded entry horizontal speed captured when the slide started (m/s).
    pub slide_base_speed: f32,
    /// Whether heroic Wingsuit flight is currently active.
    pub wingsuit_active: bool,
    /// Current wingsuit forward airspeed (m/s).
    pub wingsuit_airspeed: f32,
    /// Smoothed visual/aerodynamic bank angle in radians.
    pub wingsuit_bank_rad: f32,
    /// Previous tick's player yaw (radians) for bank-rate computation.
    pub last_yaw: f32,
    /// Remaining ticks in the airborne double-tap `Space` window for wingsuit deploy.
    pub double_tap_ticks: u16,
    /// Previous tick's expedition movement mode.
    pub prev_mode: Mode,
    /// Total ledge-boost assists triggered in this session.
    pub ledge_boosts_triggered: u32,
    /// Active decaying upward climb-wall boost velocity (m/s).
    pub climb_wall_boost: f32,
    /// Normalized free-climb stamina in `0.0..=1.0`.
    pub climb_stamina: f32,
    /// Total 120 Hz simulation ticks elapsed.
    pub tick: u64,
}

impl Default for FernbankLocomotionExt {
    fn default() -> Self {
        Self::new()
    }
}

impl FernbankLocomotionExt {
    /// Creates a fresh locomotion extension state ready for 120 Hz stepping.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            air_jumps_remaining: MAX_AIR_JUMPS,
            slide_ticks_remaining: 0,
            slide_cooldown_ticks: 0,
            slide_dir: [0.0, -1.0],
            slide_base_speed: 0.0,
            wingsuit_active: false,
            wingsuit_airspeed: 0.0,
            wingsuit_bank_rad: 0.0,
            last_yaw: 0.0,
            double_tap_ticks: 0,
            prev_mode: Mode::Grounded,
            ledge_boosts_triggered: 0,
            climb_wall_boost: 0.0,
            climb_stamina: CLIMB_STAMINA_MAX,
            tick: 0,
        }
    }

    /// Resets all transient locomotion and flight state cleanly.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` when a Sprint-Slide is currently active.
    #[must_use]
    pub const fn is_sliding(&self) -> bool {
        self.slide_ticks_remaining > 0
    }

    /// Attempts to trigger a mid-air Double Jump (or high-altitude double-tap Wingsuit deploy).
    ///
    /// - Consumes `air_jumps_remaining` when airborne and `velocity.y < 6.0`.
    /// - Grants `velocity.y = 7.4` plus a crisp forward directional boost.
    /// - If the air jump was already spent and `Space` is tapped again within the double-tap
    ///   window high above the ground, engages the Wingsuit automatically.
    pub fn try_double_jump(
        &mut self,
        mode: Mode,
        velocity: &mut Vec3,
        yaw: f32,
        height_above_ground: f32,
    ) -> Option<LocomotionCue> {
        if mode == Mode::Vaulting {
            return self.try_ledge_boost(mode, velocity, yaw);
        }
        if mode != Mode::Airborne || self.wingsuit_active {
            return None;
        }
        if self.air_jumps_remaining > 0 && velocity.y < DOUBLE_JUMP_MAX_CURRENT_VY {
            self.air_jumps_remaining -= 1;
            self.slide_ticks_remaining = 0;
            self.double_tap_ticks = WINGSUIT_DOUBLE_TAP_WINDOW_TICKS;

            let fwd = horizontal_forward(yaw);
            let mut horiz = Vec2::new(
                velocity.x + fwd.x * DOUBLE_JUMP_FORWARD_BOOST,
                velocity.z + fwd.z * DOUBLE_JUMP_FORWARD_BOOST,
            );
            let speed = horiz.length();
            if speed > DOUBLE_JUMP_MAX_HORIZ_SPEED {
                horiz *= DOUBLE_JUMP_MAX_HORIZ_SPEED / speed;
            }
            velocity.x = horiz.x;
            velocity.y = DOUBLE_JUMP_UPWARD_VEL;
            velocity.z = horiz.y;
            return Some(LocomotionCue::DoubleJump);
        }

        if self.air_jumps_remaining == 0
            && self.double_tap_ticks > 0
            && height_above_ground >= WINGSUIT_MIN_DEPLOY_HEIGHT
        {
            self.engage_wingsuit(velocity, yaw);
            return Some(LocomotionCue::WingsuitEngaged);
        }

        None
    }

    /// Attempts to trigger a grounded Sprint-Slide (`+3.2 m/s` burst decaying over 66 ticks).
    pub fn try_sprint_slide(
        &mut self,
        mode: Mode,
        velocity: &mut Vec3,
        yaw: f32,
    ) -> Option<LocomotionCue> {
        if mode != Mode::Grounded
            || self.wingsuit_active
            || self.slide_ticks_remaining > 0
            || self.slide_cooldown_ticks > 0
        {
            return None;
        }
        let horiz = Vec2::new(velocity.x, velocity.z);
        let horiz_speed = horiz.length();
        if horiz_speed < SLIDE_MIN_ENTRY_SPEED {
            return None;
        }
        let dir = if horiz_speed > 1e-4 {
            horiz / horiz_speed
        } else {
            let fwd = horizontal_forward(yaw);
            Vec2::new(fwd.x, fwd.z)
        };
        self.slide_dir = [dir.x, dir.y];
        self.slide_base_speed = horiz_speed;
        self.slide_ticks_remaining = SLIDE_DURATION_TICKS;
        self.slide_cooldown_ticks = SLIDE_DURATION_TICKS + SLIDE_COOLDOWN_TICKS;

        let boosted = horiz_speed + SLIDE_BURST_SPEED;
        velocity.x = dir.x * boosted;
        velocity.z = dir.y * boosted;
        Some(LocomotionCue::SprintSlide)
    }

    /// Grants a crisp upward + forward Ledge-Boost when jumping out of a climb/vault.
    pub fn try_ledge_boost(
        &mut self,
        mode: Mode,
        velocity: &mut Vec3,
        yaw: f32,
    ) -> Option<LocomotionCue> {
        if mode != Mode::Vaulting {
            return None;
        }
        let fwd = horizontal_forward(yaw);
        velocity.x += fwd.x * LEDGE_BOOST_FORWARD_VEL;
        velocity.y = velocity.y.max(LEDGE_BOOST_UPWARD_VEL);
        velocity.z += fwd.z * LEDGE_BOOST_FORWARD_VEL;
        self.ledge_boosts_triggered = self.ledge_boosts_triggered.saturating_add(1);
        Some(LocomotionCue::LedgeBoost)
    }

    /// Assists a live wall-climb step when facing a climbable wall with remaining stamina.
    ///
    /// Drains `climb_stamina` (accelerated on overhangs where `wall_normal.y < -0.15`),
    /// grants an upward `climb_wall_boost`, restores the mid-air jump charge, and returns
    /// `Some(LocomotionCue::LedgeBoost)` on success.
    pub fn try_wall_climb_step(
        &mut self,
        mode: Mode,
        velocity: &mut Vec3,
        wall_normal: Vec3,
        yaw: f32,
    ) -> Option<LocomotionCue> {
        if self.wingsuit_active || mode == Mode::Swimming || self.climb_stamina < 0.05 {
            return None;
        }
        let overhang_mult = if wall_normal.y < OVERHANG_NORMAL_Y_THRESHOLD {
            CLIMB_OVERHANG_DRAIN_MULTIPLIER
        } else {
            1.0
        };
        let cost = CLIMB_WALL_BOOST_STAMINA_COST * overhang_mult;
        if self.climb_stamina < cost {
            self.climb_stamina = 0.0;
            self.climb_wall_boost = 0.0;
            return None;
        }

        self.climb_stamina = (self.climb_stamina - cost).max(0.0);
        self.climb_wall_boost = CLIMB_WALL_BOOST_UPWARD_VEL;
        self.air_jumps_remaining = MAX_AIR_JUMPS;

        let fwd = horizontal_forward(yaw);
        velocity.x += fwd.x * 0.85;
        velocity.y = velocity.y.max(CLIMB_WALL_BOOST_UPWARD_VEL);
        velocity.z += fwd.z * 0.85;
        self.ledge_boosts_triggered = self.ledge_boosts_triggered.saturating_add(1);
        Some(LocomotionCue::LedgeBoost)
    }

    /// Toggles Wingsuit flight in mid-air (`KeyX`). Disengaging is always allowed.
    pub fn toggle_wingsuit(
        &mut self,
        mode: Mode,
        velocity: &mut Vec3,
        yaw: f32,
    ) -> Option<LocomotionCue> {
        if self.wingsuit_active {
            self.disengage_wingsuit();
            return Some(LocomotionCue::WingsuitDisengaged);
        }
        if mode != Mode::Airborne {
            return None;
        }
        self.engage_wingsuit(velocity, yaw);
        Some(LocomotionCue::WingsuitEngaged)
    }

    fn engage_wingsuit(&mut self, velocity: &mut Vec3, yaw: f32) {
        self.wingsuit_active = true;
        self.slide_ticks_remaining = 0;
        self.double_tap_ticks = 0;
        self.last_yaw = yaw;
        let current_horiz = Vec2::new(velocity.x, velocity.z).length();
        self.wingsuit_airspeed = current_horiz.clamp(WINGSUIT_MIN_SPEED, WINGSUIT_MAX_SPEED);
        self.wingsuit_bank_rad = 0.0;
        let fwd = horizontal_forward(yaw);
        velocity.x = fwd.x * self.wingsuit_airspeed;
        velocity.y = velocity.y.max(WINGSUIT_CRUISE_SINK);
        velocity.z = fwd.z * self.wingsuit_airspeed;
    }

    fn disengage_wingsuit(&mut self) {
        self.wingsuit_active = false;
        self.wingsuit_airspeed = 0.0;
        self.wingsuit_bank_rad = 0.0;
    }

    /// Advances all Fernbank locomotion extensions by one deterministic 120 Hz tick.
    ///
    /// Returns an optional [`LocomotionCue`] when an automatic state transition occurs
    /// (such as wingsuit auto-disengage on ground touchdown or climb-finish ledge boost).
    pub fn step_120hz(
        &mut self,
        mode: Mode,
        velocity: &mut Vec3,
        yaw: f32,
        pitch: f32,
    ) -> Option<LocomotionCue> {
        self.tick = self.tick.saturating_add(1);
        let mut cue = None;

        if self.slide_cooldown_ticks > 0 {
            self.slide_cooldown_ticks -= 1;
        }
        if self.double_tap_ticks > 0 {
            self.double_tap_ticks -= 1;
        }
        if self.climb_wall_boost > 0.0 {
            self.climb_wall_boost = (self.climb_wall_boost - 8.0 * LOCOMOTION_DT).max(0.0);
        }

        // Reset air jump charge whenever grounded, climbing/vaulting, or swimming.
        if matches!(mode, Mode::Grounded | Mode::Vaulting | Mode::Swimming) {
            self.air_jumps_remaining = MAX_AIR_JUMPS;
            self.double_tap_ticks = 0;
        }
        if matches!(mode, Mode::Grounded | Mode::Swimming) {
            self.climb_stamina = (self.climb_stamina + CLIMB_STAMINA_REGEN_PER_SEC * LOCOMOTION_DT)
                .min(CLIMB_STAMINA_MAX);
        }

        // Ledge-Boost / Climb Assist: carry forward momentum cleanly upon finishing a vault.
        if self.prev_mode == Mode::Vaulting && mode == Mode::Grounded {
            let fwd = horizontal_forward(yaw);
            velocity.x += fwd.x * LEDGE_BOOST_FORWARD_VEL;
            velocity.z += fwd.z * LEDGE_BOOST_FORWARD_VEL;
            self.ledge_boosts_triggered = self.ledge_boosts_triggered.saturating_add(1);
            cue = Some(LocomotionCue::LedgeBoost);
        }

        // Sprint-Slide smooth momentum decay over 66 ticks (0.55 s @ 120 Hz).
        if self.slide_ticks_remaining > 0 {
            if mode == Mode::Grounded {
                self.slide_ticks_remaining -= 1;
                let t = f32::from(self.slide_ticks_remaining) / f32::from(SLIDE_DURATION_TICKS);
                // Smoothstep ease-out curve from 1.0 -> 0.0.
                let decay = t * t * (3.0 - 2.0 * t);
                let target_speed =
                    self.slide_base_speed * (0.72 + 0.28 * t) + SLIDE_BURST_SPEED * decay;
                velocity.x = self.slide_dir[0] * target_speed;
                velocity.z = self.slide_dir[1] * target_speed;
            } else {
                // Leaving the ground cleanly ends the slide while preserving leap momentum.
                self.slide_ticks_remaining = 0;
            }
        }

        // Wingsuit / Heroic Flight 120 Hz aerodynamic glide physics.
        if self.wingsuit_active {
            if mode != Mode::Airborne {
                self.disengage_wingsuit();
                cue = Some(LocomotionCue::WingsuitDisengaged);
            } else {
                let clamped_pitch = pitch.clamp(-1.25, 1.05);
                let dive_sin = (-clamped_pitch).max(0.0).sin();
                let pull_sin = clamped_pitch.max(0.0).sin();

                // Diving accelerates up to 38 m/s; pulling up trades airspeed for lift.
                let dive_accel = 26.0 * dive_sin;
                let pull_decel = 18.0 * pull_sin;
                let excess = (self.wingsuit_airspeed - WINGSUIT_CRUISE_SPEED).max(0.0);
                let aero_drag = 0.16 * excess;
                let min_pull =
                    if self.wingsuit_airspeed < WINGSUIT_CRUISE_SPEED && clamped_pitch <= 0.0 {
                        2.5
                    } else {
                        0.0
                    };

                self.wingsuit_airspeed = (self.wingsuit_airspeed
                    + (dive_accel + min_pull - pull_decel - aero_drag) * LOCOMOTION_DT)
                    .clamp(WINGSUIT_MIN_SPEED, WINGSUIT_MAX_SPEED);

                // Vertical velocity: gentle -1.4 m/s cruise sink; dive descends; pull-up lifts.
                let vertical = if clamped_pitch < 0.0 {
                    WINGSUIT_CRUISE_SINK + self.wingsuit_airspeed * clamped_pitch.sin() * 0.65
                } else {
                    let lift_energy = (self.wingsuit_airspeed - 9.0).max(0.0);
                    WINGSUIT_CRUISE_SINK + lift_energy * pull_sin * 0.72
                }
                .clamp(-26.0, 14.0);

                // Banking turn responsiveness: steer horizontal velocity smoothly toward yaw heading.
                let yaw_delta = wrap_angle_pi(yaw - self.last_yaw);
                let yaw_rate = yaw_delta * LOCOMOTION_HZ as f32;
                let target_bank = (-yaw_rate * 0.45).clamp(-0.85, 0.85);
                let bank_blend = (8.0 * LOCOMOTION_DT).clamp(0.0, 1.0);
                self.wingsuit_bank_rad += (target_bank - self.wingsuit_bank_rad) * bank_blend;

                let desired_fwd = horizontal_forward(yaw);
                let desired_dir = Vec2::new(desired_fwd.x, desired_fwd.z).normalize_or_zero();
                let current_dir = Vec2::new(velocity.x, velocity.z)
                    .try_normalize()
                    .unwrap_or(desired_dir);
                let turn_alpha = (WINGSUIT_BANK_RESPONSE * LOCOMOTION_DT).clamp(0.0, 1.0);
                let steered_dir = current_dir
                    .lerp(desired_dir, turn_alpha)
                    .try_normalize()
                    .unwrap_or(desired_dir);

                let horiz_speed = (self.wingsuit_airspeed * clamped_pitch.cos().max(0.45))
                    .min(WINGSUIT_MAX_SPEED);
                velocity.x = steered_dir.x * horiz_speed;
                velocity.y = vertical;
                velocity.z = steered_dir.y * horiz_speed;
            }
        }

        self.last_yaw = yaw;
        self.prev_mode = mode;
        cue
    }

    /// Canonical 64-bit FNV-1a digest over all deterministic locomotion state fields.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_mix(&mut h, b"fernbank.locomotion.v1");
        fnv1a_mix(&mut h, &[self.air_jumps_remaining]);
        fnv1a_mix(&mut h, &self.slide_ticks_remaining.to_le_bytes());
        fnv1a_mix(&mut h, &self.slide_cooldown_ticks.to_le_bytes());
        fnv1a_mix_f32(&mut h, self.slide_dir[0]);
        fnv1a_mix_f32(&mut h, self.slide_dir[1]);
        fnv1a_mix_f32(&mut h, self.slide_base_speed);
        fnv1a_mix(&mut h, &[u8::from(self.wingsuit_active)]);
        fnv1a_mix_f32(&mut h, self.wingsuit_airspeed);
        fnv1a_mix_f32(&mut h, self.wingsuit_bank_rad);
        fnv1a_mix_f32(&mut h, self.last_yaw);
        fnv1a_mix(&mut h, &self.double_tap_ticks.to_le_bytes());
        let mode_id: u8 = match self.prev_mode {
            Mode::Grounded => 0,
            Mode::Airborne => 1,
            Mode::Swimming => 2,
            Mode::Vaulting => 3,
            Mode::Recovering => 4,
        };
        fnv1a_mix(&mut h, &[mode_id]);
        fnv1a_mix(&mut h, &self.ledge_boosts_triggered.to_le_bytes());
        fnv1a_mix_f32(&mut h, self.climb_wall_boost);
        fnv1a_mix_f32(&mut h, self.climb_stamina);
        fnv1a_mix(&mut h, &self.tick.to_le_bytes());
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_jump_grants_air_burst_and_resets_on_landing() {
        let mut loco = FernbankLocomotionExt::new();
        let mut vel = Vec3::new(0.0, 2.0, -4.0);

        let cue = loco.try_double_jump(Mode::Airborne, &mut vel, 0.0, 2.0);
        assert_eq!(cue, Some(LocomotionCue::DoubleJump));
        assert_eq!(cue.unwrap().short_label(), "Double Jump");
        assert_eq!(loco.air_jumps_remaining, 0);
        assert!((vel.y - DOUBLE_JUMP_UPWARD_VEL).abs() < 1e-5);
        assert!(
            vel.z < -4.0 - 1.5,
            "double jump should add forward directional burst: vel={vel:?}"
        );

        // Touching down on ground resets air jump charge to 1.
        loco.step_120hz(Mode::Grounded, &mut vel, 0.0, 0.0);
        assert_eq!(loco.air_jumps_remaining, MAX_AIR_JUMPS);

        // Can double jump again on the next airborne arc.
        vel = Vec3::new(0.0, 1.0, -2.0);
        let second = loco.try_double_jump(Mode::Airborne, &mut vel, 0.0, 2.0);
        assert_eq!(second, Some(LocomotionCue::DoubleJump));
        assert_eq!(loco.air_jumps_remaining, 0);
    }

    #[test]
    fn single_air_jump_limit_prevents_infinite_jumping() {
        let mut loco = FernbankLocomotionExt::new();
        let mut vel = Vec3::new(0.0, 1.5, -3.0);

        assert_eq!(
            loco.try_double_jump(Mode::Airborne, &mut vel, 0.0, 1.5),
            Some(LocomotionCue::DoubleJump)
        );
        assert_eq!(loco.air_jumps_remaining, 0);

        // Subsequent mid-air Space presses at low altitude cannot double-jump again.
        vel.y = 0.5;
        assert_eq!(
            loco.try_double_jump(Mode::Airborne, &mut vel, 0.0, 1.5),
            None
        );
        assert!((vel.y - 0.5).abs() < 1e-5);
        assert!(!loco.wingsuit_active);

        // Swimming and climbing/vaulting both restore the air-jump charge.
        loco.step_120hz(Mode::Swimming, &mut vel, 0.0, 0.0);
        assert_eq!(loco.air_jumps_remaining, 1);
    }

    #[test]
    fn sprint_slide_grants_burst_and_decays_smoothly_over_66_ticks() {
        let mut loco = FernbankLocomotionExt::new();

        // Standing still cannot trigger a sprint-slide.
        let mut slow_vel = Vec3::new(0.0, 0.0, -1.0);
        assert_eq!(
            loco.try_sprint_slide(Mode::Grounded, &mut slow_vel, 0.0),
            None
        );

        // Sprinting forward triggers a +3.2 m/s burst lasting 66 ticks.
        let entry_speed = 6.4_f32;
        let mut vel = Vec3::new(0.0, 0.0, -entry_speed);
        let cue = loco.try_sprint_slide(Mode::Grounded, &mut vel, 0.0);
        assert_eq!(cue, Some(LocomotionCue::SprintSlide));
        assert_eq!(loco.slide_ticks_remaining, SLIDE_DURATION_TICKS);
        assert!((vel.length() - (entry_speed + SLIDE_BURST_SPEED)).abs() < 1e-4);

        let mut prev_speed = vel.length();
        for _ in 0..SLIDE_DURATION_TICKS {
            loco.step_120hz(Mode::Grounded, &mut vel, 0.0, 0.0);
            let cur_speed = Vec2::new(vel.x, vel.z).length();
            assert!(
                cur_speed <= prev_speed + 1e-4,
                "slide speed should decay monotonically: prev={prev_speed}, cur={cur_speed}"
            );
            prev_speed = cur_speed;
        }
        assert_eq!(loco.slide_ticks_remaining, 0);
        assert!(!loco.is_sliding());
        assert!(
            prev_speed < entry_speed,
            "slide should finish below entry speed"
        );
    }

    #[test]
    fn wingsuit_dive_accelerates_pull_up_lifts_and_auto_disengages_on_ground() {
        let mut loco = FernbankLocomotionExt::new();
        let mut vel = Vec3::new(0.0, -1.0, -8.0);

        // Cannot deploy on ground.
        assert_eq!(loco.toggle_wingsuit(Mode::Grounded, &mut vel, 0.0), None);
        assert!(!loco.wingsuit_active);

        // Deploy in mid-air.
        assert_eq!(
            loco.toggle_wingsuit(Mode::Airborne, &mut vel, 0.0),
            Some(LocomotionCue::WingsuitEngaged)
        );
        assert!(loco.wingsuit_active);

        // Level cruise exhibits gentle -1.4 m/s sink.
        loco.step_120hz(Mode::Airborne, &mut vel, 0.0, 0.0);
        assert!((vel.y - WINGSUIT_CRUISE_SINK).abs() < 1e-4);

        // Diving (pitch < 0) accelerates airspeed strongly toward 38 m/s.
        let speed_before_dive = loco.wingsuit_airspeed;
        for _ in 0..180 {
            loco.step_120hz(Mode::Airborne, &mut vel, 0.0, -0.75);
        }
        assert!(
            loco.wingsuit_airspeed > speed_before_dive + 14.0,
            "diving should accelerate wingsuit: before={speed_before_dive}, after={}",
            loco.wingsuit_airspeed
        );
        assert!(loco.wingsuit_airspeed <= WINGSUIT_MAX_SPEED);

        // Pulling up (pitch > 0) converts airspeed into positive vertical lift.
        let speed_before_pull = loco.wingsuit_airspeed;
        loco.step_120hz(Mode::Airborne, &mut vel, 0.0, 0.5);
        assert!(
            vel.y > 4.0,
            "pulling up at high airspeed should generate climb lift: vy={}",
            vel.y
        );
        for _ in 0..60 {
            loco.step_120hz(Mode::Airborne, &mut vel, 0.0, 0.5);
        }
        assert!(
            loco.wingsuit_airspeed < speed_before_pull,
            "climbing should trade airspeed for lift"
        );

        // Banking turn steers velocity toward new yaw heading.
        for _ in 0..45 {
            loco.step_120hz(Mode::Airborne, &mut vel, 0.65, 0.0);
        }
        assert!(
            vel.x > 3.0,
            "banking right (yaw > 0) should steer velocity +X: vel={vel:?}"
        );

        // Touching down automatically disengages wingsuit cleanly.
        let land_cue = loco.step_120hz(Mode::Grounded, &mut vel, 0.65, 0.0);
        assert_eq!(land_cue, Some(LocomotionCue::WingsuitDisengaged));
        assert!(!loco.wingsuit_active);
    }

    #[test]
    fn locomotion_120hz_simulation_is_bit_exact_deterministic() {
        fn run_sequence() -> (Vec3, u64) {
            let mut loco = FernbankLocomotionExt::new();
            let mut vel = Vec3::new(0.0, 0.0, -6.2);

            assert_eq!(
                loco.try_sprint_slide(Mode::Grounded, &mut vel, 0.0),
                Some(LocomotionCue::SprintSlide)
            );
            for _ in 0..30 {
                loco.step_120hz(Mode::Grounded, &mut vel, 0.0, 0.0);
            }

            vel.y = 3.0;
            assert_eq!(
                loco.try_double_jump(Mode::Airborne, &mut vel, 0.25, 4.5),
                Some(LocomotionCue::DoubleJump)
            );
            for _ in 0..10 {
                loco.step_120hz(Mode::Airborne, &mut vel, 0.25, -0.1);
            }

            // Double-tap Space high above ground deploys wingsuit.
            assert_eq!(
                loco.try_double_jump(Mode::Airborne, &mut vel, 0.25, 6.0),
                Some(LocomotionCue::WingsuitEngaged)
            );
            for i in 0..120 {
                let yaw = 0.25 + (i as f32) * 0.005;
                let pitch = if i < 70 { -0.55 } else { 0.40 };
                loco.step_120hz(Mode::Airborne, &mut vel, yaw, pitch);
            }
            (vel, loco.state_digest())
        }

        let (vel_a, digest_a) = run_sequence();
        let (vel_b, digest_b) = run_sequence();
        assert_eq!(
            vel_a.to_array().map(f32::to_bits),
            vel_b.to_array().map(f32::to_bits)
        );
        assert_eq!(digest_a, digest_b);

        // Reset restores clean initial state & digest.
        let mut loco = FernbankLocomotionExt::new();
        let initial_digest = loco.state_digest();
        let mut v = Vec3::new(0.0, 1.0, -5.0);
        loco.try_double_jump(Mode::Airborne, &mut v, 0.0, 2.0);
        assert_ne!(loco.state_digest(), initial_digest);
        loco.reset();
        assert_eq!(loco.state_digest(), initial_digest);
    }

    #[test]
    fn wall_climb_step_boosts_tracks_stamina_and_drains_faster_on_overhang() {
        let mut loco = FernbankLocomotionExt::new();
        let mut vel = Vec3::new(0.0, 0.5, 0.0);

        // Vertical wall step boosts upward and drains standard stamina.
        let cue = loco.try_wall_climb_step(Mode::Airborne, &mut vel, Vec3::Z, 0.0);
        assert_eq!(cue, Some(LocomotionCue::LedgeBoost));
        assert!((vel.y - CLIMB_WALL_BOOST_UPWARD_VEL).abs() < 1e-5);
        assert!((loco.climb_wall_boost - CLIMB_WALL_BOOST_UPWARD_VEL).abs() < 1e-5);
        let after_vertical = loco.climb_stamina;
        assert!((after_vertical - (1.0 - CLIMB_WALL_BOOST_STAMINA_COST)).abs() < 1e-5);

        // Overhang wall normal (normal.y < -0.15) drains faster.
        let overhang_normal = Vec3::new(0.0, -0.5, 0.866_025_4);
        let over_cue = loco.try_wall_climb_step(Mode::Airborne, &mut vel, overhang_normal, 0.0);
        assert_eq!(over_cue, Some(LocomotionCue::LedgeBoost));
        let overhang_drain = after_vertical - loco.climb_stamina;
        assert!(
            overhang_drain > CLIMB_WALL_BOOST_STAMINA_COST * 2.0,
            "overhang climb step should drain faster: drain={overhang_drain}"
        );

        // Grounded ticks decay climb_wall_boost and regenerate climb_stamina.
        let low_stamina = loco.climb_stamina;
        for _ in 0..120 {
            loco.step_120hz(Mode::Grounded, &mut vel, 0.0, 0.0);
        }
        assert_eq!(loco.climb_wall_boost, 0.0);
        assert!(loco.climb_stamina > low_stamina + 0.30);
    }
}
