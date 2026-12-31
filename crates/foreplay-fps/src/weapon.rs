//! Perspective switching (`FPP`/`TPP`), procedural weapon sway, idle breathing,
//! spring-damped recoil kick/recovery, ADS blending, and optic magnification/FOV.
//!
//! Mirrors and upgrades Voyager FPS v3's `GamePerspectiveModeEnum`, `WeaponComp`,
//! `BP_WeaponParent`, `AimRecoilEnum`, and `WeaponScopeCameraComp` with deterministic
//! fixed-tick springs and `FeelSpecKnob` live tuning.

use bevy_ecs::prelude::Component;
use bevy_math::Vec2;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::FpsError;
use crate::finite_math::{
    Fnv1a64, safe_clamp_f32, safe_dt, sanitize_f32, sanitize_knob_f64, sanitize_vec2,
    step_spring_1d, step_spring_vec2,
};

/// Perspective policy matching Voyager's `GamePerspectiveModeEnum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PerspectiveMode {
    /// Locked strictly to First-Person Perspective.
    FppLock,
    /// Starts in FPP and allows switching to TPP when clearance permits.
    #[default]
    FppToTpp,
    /// Locked strictly to Third-Person Perspective.
    TppLock,
    /// Starts in TPP and allows switching to FPP.
    TppToFppSwitch,
}

/// Active camera view state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActivePerspective {
    #[default]
    Fpp,
    Tpp,
}

/// Full-body FPS/TPS camera rig state.
///
/// Mirrors `FirstPersonPerspectiveSceneComp` + `FPPHeadMesh` shadow-only hiding
/// and `CameraCheckerComp` TPP clearance checks.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerspectiveRig {
    pub mode: PerspectiveMode,
    pub active: ActivePerspective,
    /// Smooth blend factor: `0.0` = FPP, `1.0` = TPP.
    pub blend_alpha: f32,
    /// Blend speed in alpha units per second.
    pub blend_speed: f32,
    /// True when the local player's head mesh is hidden from the FPP camera (shadows still cast).
    pub hide_owner_head_mesh: bool,
    /// Eye height offset relative to character origin (adjusted for stance/crouch/slide).
    pub eye_height_z: f32,
    pub standing_eye_height_z: f32,
    pub crouched_eye_height_z: f32,
}

impl Default for PerspectiveRig {
    fn default() -> Self {
        Self {
            mode: PerspectiveMode::FppToTpp,
            active: ActivePerspective::Fpp,
            blend_alpha: 0.0,
            blend_speed: 8.0,
            hide_owner_head_mesh: true,
            eye_height_z: 1.65,
            standing_eye_height_z: 1.65,
            crouched_eye_height_z: 1.05,
        }
    }
}

impl PerspectiveRig {
    /// Creates a rig configured for the given `PerspectiveMode`.
    pub fn new(mode: PerspectiveMode) -> Self {
        let (active, blend_alpha, hide_head) = match mode {
            PerspectiveMode::FppLock | PerspectiveMode::FppToTpp => {
                (ActivePerspective::Fpp, 0.0, true)
            }
            PerspectiveMode::TppLock | PerspectiveMode::TppToFppSwitch => {
                (ActivePerspective::Tpp, 1.0, false)
            }
        };
        Self {
            mode,
            active,
            blend_alpha,
            hide_owner_head_mesh: hide_head,
            ..Self::default()
        }
    }

    /// Attempts to switch perspective, respecting mode locks and TPP camera clearance.
    pub fn request_switch(
        &mut self,
        target: ActivePerspective,
        tpp_clearance_ok: bool,
    ) -> Result<ActivePerspective, FpsError> {
        if self.active == target {
            return Ok(self.active);
        }
        match (self.mode, target) {
            (PerspectiveMode::FppLock, ActivePerspective::Tpp)
            | (PerspectiveMode::TppLock, ActivePerspective::Fpp) => {
                return Err(FpsError::PerspectiveLocked(self.mode));
            }
            (_, ActivePerspective::Tpp) if !tpp_clearance_ok => {
                return Err(FpsError::TppObstructionBlocked);
            }
            _ => {}
        }
        self.active = target;
        self.hide_owner_head_mesh = matches!(target, ActivePerspective::Fpp);
        Ok(self.active)
    }

    /// Toggles between FPP and TPP if allowed by `mode` and clearance.
    pub fn toggle(&mut self, tpp_clearance_ok: bool) -> Result<ActivePerspective, FpsError> {
        let next = match self.active {
            ActivePerspective::Fpp => ActivePerspective::Tpp,
            ActivePerspective::Tpp => ActivePerspective::Fpp,
        };
        self.request_switch(next, tpp_clearance_ok)
    }

    /// Advances smooth FPP/TPP camera blend and stance eye height.
    pub fn tick(&mut self, dt: f32, crouched_or_sliding: bool) {
        self.blend_alpha = safe_clamp_f32(self.blend_alpha, 0.0, 1.0, 0.0);
        let standing = sanitize_f32(self.standing_eye_height_z, 1.65);
        let crouched = sanitize_f32(self.crouched_eye_height_z, 1.05);
        self.eye_height_z = sanitize_f32(self.eye_height_z, standing);

        let dt = safe_dt(dt, 1.0);
        if dt <= 0.0 {
            return;
        }
        let target_alpha = match self.active {
            ActivePerspective::Fpp => 0.0,
            ActivePerspective::Tpp => 1.0,
        };
        let speed = sanitize_f32(self.blend_speed, 8.0).max(0.0);
        let step = safe_clamp_f32(speed * dt, 0.0, 1.0, 0.0);
        self.blend_alpha += (target_alpha - self.blend_alpha) * step;
        if (self.blend_alpha - target_alpha).abs() < 1e-4 {
            self.blend_alpha = target_alpha;
        }

        let target_eye = if crouched_or_sliding {
            crouched
        } else {
            standing
        };
        self.eye_height_z += (target_eye - self.eye_height_z) * step;
    }

    /// Canonical 64-bit FNV-1a state digest for deterministic rollback & oracle tracing.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u8(match self.mode {
            PerspectiveMode::FppLock => 0,
            PerspectiveMode::FppToTpp => 1,
            PerspectiveMode::TppLock => 2,
            PerspectiveMode::TppToFppSwitch => 3,
        });
        h.write_u8(match self.active {
            ActivePerspective::Fpp => 0,
            ActivePerspective::Tpp => 1,
        });
        h.write_f32(self.blend_alpha);
        h.write_f32(self.blend_speed);
        h.write_bool(self.hide_owner_head_mesh);
        h.write_f32(self.eye_height_z);
        h.write_f32(self.standing_eye_height_z);
        h.write_f32(self.crouched_eye_height_z);
        h.finish()
    }
}

/// Thermal weapon state mirroring Voyager's `HeatStatusEnum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeatStatus {
    #[default]
    Cool,
    Warm,
    Overheated,
}

/// Optic/scope parameters for ADS FOV and sensitivity scaling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpticSpec {
    /// Optic magnification factor (`1.0` = iron sights, `1.5` = holo, `4.0` = ACOG, `8.0` = sniper).
    pub magnification: f32,
    /// Hipfire vertical field of view in degrees.
    pub hip_fov_deg: f32,
    /// Base ADS vertical field of view at 1x magnification in degrees.
    pub base_ads_fov_deg: f32,
    /// True if optic activates a dedicated Picture-in-Picture / overlay scope pass.
    pub uses_scope_overlay: bool,
    /// Minimum sensitivity multiplier floor at high magnification.
    pub min_sensitivity_scale: f32,
}

impl Default for OpticSpec {
    fn default() -> Self {
        Self {
            magnification: 1.5,
            hip_fov_deg: 90.0,
            base_ads_fov_deg: 72.0,
            uses_scope_overlay: false,
            min_sensitivity_scale: 0.15,
        }
    }
}

impl OpticSpec {
    /// Target vertical FOV when fully aimed down sights.
    pub fn ads_fov_deg(&self) -> f32 {
        let mag = sanitize_f32(self.magnification, 1.0).max(1.0);
        let hip_fov = sanitize_f32(self.hip_fov_deg, 90.0).max(8.0);
        let base_ads = sanitize_f32(self.base_ads_fov_deg, 72.0);
        safe_clamp_f32(base_ads / mag, 8.0, hip_fov, 8.0)
    }

    /// Interpolated FOV for a given `ads_alpha` in `[0.0, 1.0]`.
    pub fn interpolated_fov_deg(&self, ads_alpha: f32) -> f32 {
        let a = safe_clamp_f32(ads_alpha, 0.0, 1.0, 0.0);
        let hip_fov = sanitize_f32(self.hip_fov_deg, 90.0).max(8.0);
        hip_fov + (self.ads_fov_deg() - hip_fov) * a
    }

    /// Interpolated magnification factor for a given `ads_alpha` in `[0.0, 1.0]`.
    pub fn interpolated_magnification(&self, ads_alpha: f32) -> f32 {
        let a = safe_clamp_f32(ads_alpha, 0.0, 1.0, 0.0);
        let mag = sanitize_f32(self.magnification, 1.0).max(1.0);
        1.0 + (mag - 1.0) * a
    }

    /// Mouse look sensitivity multiplier scaled inversely with current magnification.
    pub fn sensitivity_multiplier(&self, ads_alpha: f32) -> f32 {
        let mag = self.interpolated_magnification(ads_alpha).max(1.0);
        let min_scale = safe_clamp_f32(self.min_sensitivity_scale, 0.01, 1.0, 0.15);
        safe_clamp_f32(1.0 / mag, min_scale, 1.0, min_scale)
    }
}

/// Tunable parameters for `ProceduralWeaponRig`, exportable as `FeelSpecKnob`s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponFeelConfig {
    /// Spring stiffness for weapon sway (rad/s^2 per rad).
    pub sway_stiffness: f32,
    /// Spring damping for weapon sway.
    pub sway_damping: f32,
    /// Scale applied to mouse look delta for sway impulse.
    pub sway_look_scale: f32,
    /// Maximum sway offset magnitude (radians / normalized units).
    pub sway_max_offset: f32,
    /// Idle breathing frequency in Hz.
    pub breath_frequency_hz: f32,
    /// Idle breathing amplitude (radians).
    pub breath_amplitude: f32,
    /// Multiplier reducing idle breathing while ADS or holding breath.
    pub ads_breath_scale: f32,
    /// Pitch recoil kick per shot (degrees, positive = upward).
    pub recoil_pitch_kick_deg: f32,
    /// Yaw recoil kick magnitude per shot (degrees).
    pub recoil_yaw_kick_deg: f32,
    /// Z-axis weapon pushback impulse per shot (meters).
    pub recoil_kickback_z: f32,
    /// Maximum cumulative pitch recoil cap (degrees).
    pub recoil_pitch_limit_deg: f32,
    /// Spring stiffness returning recoil pitch/yaw back to zero.
    pub recoil_recovery_stiffness: f32,
    /// Spring damping for recoil recovery.
    pub recoil_recovery_damping: f32,
    /// ADS blend speed (alpha per second).
    pub ads_blend_speed: f32,
    /// Multiplier reducing recoil kick while fully ADS.
    pub ads_recoil_scale: f32,
    /// Optic magnification and FOV specification.
    pub optic: OpticSpec,
}

impl Default for WeaponFeelConfig {
    fn default() -> Self {
        Self {
            sway_stiffness: 140.0,
            sway_damping: 20.0,
            sway_look_scale: 0.08,
            sway_max_offset: 0.12,
            breath_frequency_hz: 0.35,
            breath_amplitude: 0.008,
            ads_breath_scale: 0.30,
            recoil_pitch_kick_deg: 2.2,
            recoil_yaw_kick_deg: 0.65,
            recoil_kickback_z: 0.035,
            recoil_pitch_limit_deg: 18.0,
            recoil_recovery_stiffness: 95.0,
            recoil_recovery_damping: 17.0,
            ads_blend_speed: 10.0,
            ads_recoil_scale: 0.72,
            optic: OpticSpec::default(),
        }
    }
}

/// Per-tick input fed to `ProceduralWeaponRig::tick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WeaponRigInput {
    /// Mouse/stick look delta `(yaw_delta, pitch_delta)` for this tick.
    #[serde(with = "crate::serde_vec2")]
    pub look_delta: Vec2,
    /// Horizontal movement velocity in local character space `(strafe_right, forward)`.
    #[serde(with = "crate::serde_vec2")]
    pub local_move_vel: Vec2,
    /// True while the player holds Aim Down Sights.
    pub ads_held: bool,
    /// True while the player holds steady-aim / breath-hold.
    pub hold_breath: bool,
}

/// Deterministic spring-damped procedural weapon rig.
///
/// Handles sway, idle breathing, recoil kick + pitch/yaw recovery, ADS blending,
/// optic magnification/FOV interpolation, and `FeelSpecKnob` export.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProceduralWeaponRig {
    pub config: WeaponFeelConfig,
    /// Current sway offset `(yaw, pitch)`.
    #[serde(with = "crate::serde_vec2")]
    pub sway_offset: Vec2,
    /// Current sway spring velocity.
    #[serde(with = "crate::serde_vec2")]
    pub sway_velocity: Vec2,
    /// Idle breathing phase in radians.
    pub breath_phase: f32,
    /// Current idle breathing offset `(yaw, pitch)`.
    #[serde(with = "crate::serde_vec2")]
    pub breath_offset: Vec2,
    /// Current recoil angles in degrees `(yaw_deg, pitch_deg)`.
    #[serde(with = "crate::serde_vec2")]
    pub recoil_angles_deg: Vec2,
    /// Current recoil spring velocity in deg/s.
    #[serde(with = "crate::serde_vec2")]
    pub recoil_velocity_deg: Vec2,
    /// Current Z-axis weapon pushback offset in meters.
    pub kickback_z: f32,
    /// Current Z-axis pushback velocity in m/s.
    pub kickback_vel_z: f32,
    /// Current ADS blend in `[0.0, 1.0]`.
    pub ads_alpha: f32,
    /// Deterministic shot counter used for alternating horizontal recoil pattern.
    pub shot_sequence: u32,
    /// Optional thermal weapon heat in `[0.0, 1.0]`.
    pub heat: f32,
    pub heat_status: HeatStatus,
}

impl Default for ProceduralWeaponRig {
    fn default() -> Self {
        Self::new(WeaponFeelConfig::default())
    }
}

impl ProceduralWeaponRig {
    /// Creates a new weapon rig with the given `WeaponFeelConfig`.
    pub fn new(config: WeaponFeelConfig) -> Self {
        Self {
            config,
            sway_offset: Vec2::ZERO,
            sway_velocity: Vec2::ZERO,
            breath_phase: 0.0,
            breath_offset: Vec2::ZERO,
            recoil_angles_deg: Vec2::ZERO,
            recoil_velocity_deg: Vec2::ZERO,
            kickback_z: 0.0,
            kickback_vel_z: 0.0,
            ads_alpha: 0.0,
            shot_sequence: 0,
            heat: 0.0,
            heat_status: HeatStatus::Cool,
        }
    }

    /// Applies an instantaneous deterministic recoil kick for a fired shot.
    ///
    /// `yaw_sign_bias` in `[-1.0, 1.0]` lets callers inject deterministic spread/pattern bias;
    /// passing `0.0` alternates left/right deterministically from `shot_sequence`.
    pub fn fire_shot(&mut self, yaw_sign_bias: f32) {
        self.shot_sequence = self.shot_sequence.wrapping_add(1);
        self.ads_alpha = safe_clamp_f32(self.ads_alpha, 0.0, 1.0, 0.0);
        self.recoil_angles_deg = sanitize_vec2(self.recoil_angles_deg, Vec2::ZERO);
        self.recoil_velocity_deg = sanitize_vec2(self.recoil_velocity_deg, Vec2::ZERO);
        self.kickback_z = sanitize_f32(self.kickback_z, 0.0).max(0.0);
        self.kickback_vel_z = sanitize_f32(self.kickback_vel_z, 0.0);
        self.heat = safe_clamp_f32(self.heat, 0.0, 1.0, 0.0);

        let ads_recoil_scale = safe_clamp_f32(self.config.ads_recoil_scale, 0.0, 2.0, 0.72);
        let ads_mult = 1.0 - (1.0 - ads_recoil_scale) * self.ads_alpha;

        let pitch_kick = sanitize_f32(self.config.recoil_pitch_kick_deg, 2.2).max(0.0) * ads_mult;
        let yaw_bias = sanitize_f32(yaw_sign_bias, 0.0);
        let yaw_dir = if yaw_bias.abs() > 1e-4 {
            safe_clamp_f32(yaw_bias, -1.0, 1.0, 0.0)
        } else if self.shot_sequence.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let yaw_kick =
            sanitize_f32(self.config.recoil_yaw_kick_deg, 0.65).max(0.0) * yaw_dir * ads_mult;
        let recoil_limit = sanitize_f32(self.config.recoil_pitch_limit_deg, 18.0)
            .abs()
            .max(0.1);

        self.recoil_angles_deg.y = safe_clamp_f32(
            self.recoil_angles_deg.y + pitch_kick,
            -recoil_limit,
            recoil_limit,
            0.0,
        );
        self.recoil_angles_deg.x = safe_clamp_f32(
            self.recoil_angles_deg.x + yaw_kick,
            -recoil_limit,
            recoil_limit,
            0.0,
        );
        self.recoil_velocity_deg.y =
            sanitize_f32(self.recoil_velocity_deg.y + pitch_kick * 4.0, 0.0);
        self.recoil_velocity_deg.x = sanitize_f32(self.recoil_velocity_deg.x + yaw_kick * 3.0, 0.0);

        let kb_kick = sanitize_f32(self.config.recoil_kickback_z, 0.035).max(0.0);
        self.kickback_z = safe_clamp_f32(self.kickback_z + kb_kick * ads_mult, 0.0, 0.15, 0.0);
        self.kickback_vel_z = sanitize_f32(self.kickback_vel_z + kb_kick * 6.0, 0.0);

        self.heat = safe_clamp_f32(self.heat + 0.08, 0.0, 1.0, 0.0);
        self.heat_status = if self.heat >= 0.99 {
            HeatStatus::Overheated
        } else if self.heat >= 0.5 {
            HeatStatus::Warm
        } else {
            HeatStatus::Cool
        };
    }

    /// Advances sway spring, idle breathing, recoil recovery, ADS blend, and heat cooling.
    pub fn tick(&mut self, dt: f32, input: WeaponRigInput) {
        self.sway_offset = sanitize_vec2(self.sway_offset, Vec2::ZERO);
        self.sway_velocity = sanitize_vec2(self.sway_velocity, Vec2::ZERO);
        self.breath_phase = sanitize_f32(self.breath_phase, 0.0);
        self.breath_offset = sanitize_vec2(self.breath_offset, Vec2::ZERO);
        self.recoil_angles_deg = sanitize_vec2(self.recoil_angles_deg, Vec2::ZERO);
        self.recoil_velocity_deg = sanitize_vec2(self.recoil_velocity_deg, Vec2::ZERO);
        self.kickback_z = sanitize_f32(self.kickback_z, 0.0).max(0.0);
        self.kickback_vel_z = sanitize_f32(self.kickback_vel_z, 0.0);
        self.ads_alpha = safe_clamp_f32(self.ads_alpha, 0.0, 1.0, 0.0);
        self.heat = safe_clamp_f32(self.heat, 0.0, 1.0, 0.0);

        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return;
        }

        let look_delta = sanitize_vec2(input.look_delta, Vec2::ZERO);
        let local_move_vel = sanitize_vec2(input.local_move_vel, Vec2::ZERO);

        // 1. ADS blend interpolation.
        let target_ads = if input.ads_held { 1.0 } else { 0.0 };
        let ads_speed = sanitize_f32(self.config.ads_blend_speed, 10.0).max(0.0);
        let ads_step = safe_clamp_f32(ads_speed * dt, 0.0, 1.0, 0.0);
        self.ads_alpha += (target_ads - self.ads_alpha) * ads_step;
        if (self.ads_alpha - target_ads).abs() < 1e-4 {
            self.ads_alpha = target_ads;
        }

        // 2. Unconditionally stable spring-damped weapon sway (lags opposite to look delta & strafe).
        let ads_sway_damp = 1.0 - 0.55 * self.ads_alpha;
        let sway_look_scale = sanitize_f32(self.config.sway_look_scale, 0.08);
        let target_sway = sanitize_vec2(
            Vec2::new(
                (-look_delta.x * sway_look_scale - local_move_vel.x * 0.004) * ads_sway_damp,
                (-look_delta.y * sway_look_scale) * ads_sway_damp,
            ),
            Vec2::ZERO,
        );
        let sway_k = sanitize_f32(self.config.sway_stiffness, 140.0).max(0.0);
        let sway_c = sanitize_f32(self.config.sway_damping, 20.0).max(0.0);
        step_spring_vec2(
            &mut self.sway_offset,
            &mut self.sway_velocity,
            target_sway,
            sway_k,
            sway_c,
            dt,
        );
        let max_sway = sanitize_f32(self.config.sway_max_offset, 0.12).max(1e-4);
        let sway_len = self.sway_offset.length();
        if sway_len > max_sway && sway_len.is_finite() {
            self.sway_offset = (self.sway_offset / sway_len) * max_sway;
        } else if !sway_len.is_finite() {
            self.sway_offset = Vec2::ZERO;
            self.sway_velocity = Vec2::ZERO;
        }

        // 3. Idle breathing figure-8 oscillation.
        let tau = core::f32::consts::TAU;
        let breath_freq = sanitize_f32(self.config.breath_frequency_hz, 0.35).max(0.0);
        let next_phase = self.breath_phase + tau * breath_freq * dt;
        self.breath_phase = if next_phase.is_finite() {
            next_phase.rem_euclid(tau)
        } else {
            0.0
        };
        let ads_breath_scale = safe_clamp_f32(self.config.ads_breath_scale, 0.0, 1.0, 0.30);
        let breath_scale = if input.hold_breath {
            0.10
        } else {
            1.0 - (1.0 - ads_breath_scale) * self.ads_alpha
        };
        let amp = sanitize_f32(self.config.breath_amplitude, 0.008).max(0.0) * breath_scale;
        self.breath_offset = Vec2::new(
            (self.breath_phase * 0.5).sin() * amp * 0.5,
            self.breath_phase.sin() * amp,
        );

        // 4. Unconditionally stable spring-damped recoil pitch/yaw recovery back to neutral aim.
        let recoil_k = sanitize_f32(self.config.recoil_recovery_stiffness, 95.0).max(0.0);
        let recoil_c = sanitize_f32(self.config.recoil_recovery_damping, 17.0).max(0.0);
        step_spring_vec2(
            &mut self.recoil_angles_deg,
            &mut self.recoil_velocity_deg,
            Vec2::ZERO,
            recoil_k,
            recoil_c,
            dt,
        );
        let recoil_limit = sanitize_f32(self.config.recoil_pitch_limit_deg, 18.0)
            .abs()
            .max(0.1);
        self.recoil_angles_deg.y =
            safe_clamp_f32(self.recoil_angles_deg.y, -recoil_limit, recoil_limit, 0.0);
        self.recoil_angles_deg.x =
            safe_clamp_f32(self.recoil_angles_deg.x, -recoil_limit, recoil_limit, 0.0);

        // 5. Unconditionally stable Z-axis kickback spring recovery.
        step_spring_1d(
            &mut self.kickback_z,
            &mut self.kickback_vel_z,
            0.0,
            recoil_k,
            recoil_c,
            dt,
        );
        if self.kickback_z <= 0.0 {
            self.kickback_z = 0.0;
            if self.kickback_vel_z < 0.0 {
                self.kickback_vel_z = 0.0;
            }
        } else {
            self.kickback_z = self.kickback_z.min(0.15);
        }

        // 6. Passive weapon cooling.
        self.heat = safe_clamp_f32(self.heat - 0.15 * dt, 0.0, 1.0, 0.0);
        if self.heat < 0.25 {
            self.heat_status = HeatStatus::Cool;
        } else if self.heat < 0.99 && self.heat_status != HeatStatus::Overheated {
            self.heat_status = HeatStatus::Warm;
        }
    }

    /// Canonical 64-bit FNV-1a state digest for deterministic rollback & oracle tracing.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_vec2(self.sway_offset);
        h.write_vec2(self.sway_velocity);
        h.write_f32(self.breath_phase);
        h.write_vec2(self.breath_offset);
        h.write_vec2(self.recoil_angles_deg);
        h.write_vec2(self.recoil_velocity_deg);
        h.write_f32(self.kickback_z);
        h.write_f32(self.kickback_vel_z);
        h.write_f32(self.ads_alpha);
        h.write_u32(self.shot_sequence);
        h.write_f32(self.heat);
        h.write_u8(match self.heat_status {
            HeatStatus::Cool => 0,
            HeatStatus::Warm => 1,
            HeatStatus::Overheated => 2,
        });
        h.write_f32(self.config.sway_stiffness);
        h.write_f32(self.config.sway_damping);
        h.write_f32(self.config.recoil_pitch_kick_deg);
        h.write_f32(self.config.recoil_recovery_stiffness);
        h.write_f32(self.config.ads_blend_speed);
        h.write_f32(self.config.optic.magnification);
        h.finish()
    }

    /// Combined procedural aim offset `(yaw, pitch)` from sway + breathing (in radians).
    pub fn total_sway_and_breath(&self) -> Vec2 {
        self.sway_offset + self.breath_offset
    }

    /// Current interpolated camera FOV in degrees.
    pub fn current_fov_deg(&self) -> f32 {
        self.config.optic.interpolated_fov_deg(self.ads_alpha)
    }

    /// Current interpolated optic magnification factor.
    pub fn current_magnification(&self) -> f32 {
        self.config.optic.interpolated_magnification(self.ads_alpha)
    }

    /// Current look sensitivity multiplier for active ADS/scope state.
    pub fn current_sensitivity_multiplier(&self) -> f32 {
        self.config.optic.sensitivity_multiplier(self.ads_alpha)
    }

    /// True if scope overlay/PiP pass should be active (`uses_scope_overlay` and ADS > 85%).
    pub fn is_scope_overlay_active(&self) -> bool {
        self.config.optic.uses_scope_overlay && self.ads_alpha >= 0.85
    }

    /// Exports live-tunable `FeelSpecKnob` descriptors for Foreplay's editor & agent API.
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "weapon.sway_stiffness".into(),
                intent: "Spring stiffness returning procedural weapon sway to center".into(),
                unit: "1/s^2".into(),
                min: 20.0,
                max: 400.0,
                default_value: f64::from(self.config.sway_stiffness),
            },
            FeelSpecKnob {
                key: "weapon.sway_damping".into(),
                intent: "Spring damping controlling weapon sway overshoot".into(),
                unit: "1/s".into(),
                min: 2.0,
                max: 60.0,
                default_value: f64::from(self.config.sway_damping),
            },
            FeelSpecKnob {
                key: "weapon.breath_amplitude".into(),
                intent: "Idle breathing figure-8 aim sway amplitude".into(),
                unit: "rad".into(),
                min: 0.0,
                max: 0.05,
                default_value: f64::from(self.config.breath_amplitude),
            },
            FeelSpecKnob {
                key: "weapon.recoil_pitch_kick_deg".into(),
                intent: "Upward pitch recoil kick per shot".into(),
                unit: "deg".into(),
                min: 0.1,
                max: 12.0,
                default_value: f64::from(self.config.recoil_pitch_kick_deg),
            },
            FeelSpecKnob {
                key: "weapon.recoil_recovery_stiffness".into(),
                intent: "Spring stiffness recovering weapon recoil back to aim point".into(),
                unit: "1/s^2".into(),
                min: 10.0,
                max: 300.0,
                default_value: f64::from(self.config.recoil_recovery_stiffness),
            },
            FeelSpecKnob {
                key: "weapon.ads_blend_speed".into(),
                intent: "Speed of Aim Down Sights transition".into(),
                unit: "1/s".into(),
                min: 2.0,
                max: 30.0,
                default_value: f64::from(self.config.ads_blend_speed),
            },
            FeelSpecKnob {
                key: "weapon.optic_magnification".into(),
                intent: "ADS optic zoom magnification factor".into(),
                unit: "x".into(),
                min: 1.0,
                max: 16.0,
                default_value: f64::from(self.config.optic.magnification),
            },
        ]
    }

    /// Applies a `FeelSpecKnob` override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        match key {
            "weapon.sway_stiffness" => {
                self.config.sway_stiffness =
                    sanitize_knob_f64(value, 20.0, 400.0, self.config.sway_stiffness);
            }
            "weapon.sway_damping" => {
                self.config.sway_damping =
                    sanitize_knob_f64(value, 2.0, 60.0, self.config.sway_damping);
            }
            "weapon.breath_amplitude" => {
                self.config.breath_amplitude =
                    sanitize_knob_f64(value, 0.0, 0.05, self.config.breath_amplitude);
            }
            "weapon.recoil_pitch_kick_deg" => {
                self.config.recoil_pitch_kick_deg =
                    sanitize_knob_f64(value, 0.1, 12.0, self.config.recoil_pitch_kick_deg);
            }
            "weapon.recoil_recovery_stiffness" => {
                self.config.recoil_recovery_stiffness =
                    sanitize_knob_f64(value, 10.0, 300.0, self.config.recoil_recovery_stiffness);
            }
            "weapon.ads_blend_speed" => {
                self.config.ads_blend_speed =
                    sanitize_knob_f64(value, 2.0, 30.0, self.config.ads_blend_speed);
            }
            "weapon.optic_magnification" => {
                self.config.optic.magnification =
                    sanitize_knob_f64(value, 1.0, 16.0, self.config.optic.magnification);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}
