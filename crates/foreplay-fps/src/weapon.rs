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
        let dt = dt.max(0.0);
        let target_alpha = match self.active {
            ActivePerspective::Fpp => 0.0,
            ActivePerspective::Tpp => 1.0,
        };
        let step = (self.blend_speed * dt).min(1.0);
        self.blend_alpha += (target_alpha - self.blend_alpha) * step;
        if (self.blend_alpha - target_alpha).abs() < 1e-4 {
            self.blend_alpha = target_alpha;
        }

        let target_eye = if crouched_or_sliding {
            self.crouched_eye_height_z
        } else {
            self.standing_eye_height_z
        };
        self.eye_height_z += (target_eye - self.eye_height_z) * step;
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
        let mag = self.magnification.max(1.0);
        (self.base_ads_fov_deg / mag).clamp(8.0, self.hip_fov_deg)
    }

    /// Interpolated FOV for a given `ads_alpha` in `[0.0, 1.0]`.
    pub fn interpolated_fov_deg(&self, ads_alpha: f32) -> f32 {
        let a = ads_alpha.clamp(0.0, 1.0);
        self.hip_fov_deg + (self.ads_fov_deg() - self.hip_fov_deg) * a
    }

    /// Interpolated magnification factor for a given `ads_alpha` in `[0.0, 1.0]`.
    pub fn interpolated_magnification(&self, ads_alpha: f32) -> f32 {
        let a = ads_alpha.clamp(0.0, 1.0);
        1.0 + (self.magnification.max(1.0) - 1.0) * a
    }

    /// Mouse look sensitivity multiplier scaled inversely with current magnification.
    pub fn sensitivity_multiplier(&self, ads_alpha: f32) -> f32 {
        let mag = self.interpolated_magnification(ads_alpha);
        (1.0 / mag).clamp(self.min_sensitivity_scale, 1.0)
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
        let ads_mult = 1.0 - (1.0 - self.config.ads_recoil_scale) * self.ads_alpha;

        let pitch_kick = self.config.recoil_pitch_kick_deg * ads_mult;
        let yaw_dir = if yaw_sign_bias.abs() > 1e-4 {
            yaw_sign_bias.clamp(-1.0, 1.0)
        } else if self.shot_sequence.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let yaw_kick = self.config.recoil_yaw_kick_deg * yaw_dir * ads_mult;

        self.recoil_angles_deg.y =
            (self.recoil_angles_deg.y + pitch_kick).min(self.config.recoil_pitch_limit_deg);
        self.recoil_angles_deg.x += yaw_kick;
        self.recoil_velocity_deg.y += pitch_kick * 4.0;
        self.recoil_velocity_deg.x += yaw_kick * 3.0;

        self.kickback_z = (self.kickback_z + self.config.recoil_kickback_z * ads_mult).min(0.15);
        self.kickback_vel_z += self.config.recoil_kickback_z * 6.0;

        self.heat = (self.heat + 0.08).min(1.0);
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
        let dt = dt.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }

        // 1. ADS blend interpolation.
        let target_ads = if input.ads_held { 1.0 } else { 0.0 };
        let ads_step = (self.config.ads_blend_speed * dt).min(1.0);
        self.ads_alpha += (target_ads - self.ads_alpha) * ads_step;
        if (self.ads_alpha - target_ads).abs() < 1e-4 {
            self.ads_alpha = target_ads;
        }

        // 2. Spring-damped weapon sway (lags opposite to look delta & strafe).
        let ads_sway_damp = 1.0 - 0.55 * self.ads_alpha;
        let target_sway = Vec2::new(
            (-input.look_delta.x * self.config.sway_look_scale
                - input.local_move_vel.x * 0.004)
                * ads_sway_damp,
            (-input.look_delta.y * self.config.sway_look_scale) * ads_sway_damp,
        );
        let sway_accel = (target_sway - self.sway_offset) * self.config.sway_stiffness
            - self.sway_velocity * self.config.sway_damping;
        self.sway_velocity += sway_accel * dt;
        self.sway_offset += self.sway_velocity * dt;
        let max_sway = self.config.sway_max_offset.max(1e-4);
        if self.sway_offset.length() > max_sway {
            self.sway_offset = self.sway_offset.normalize() * max_sway;
        }

        // 3. Idle breathing figure-8 oscillation.
        let tau = core::f32::consts::TAU;
        self.breath_phase = (self.breath_phase + tau * self.config.breath_frequency_hz * dt) % tau;
        let breath_scale = if input.hold_breath {
            0.10
        } else {
            1.0 - (1.0 - self.config.ads_breath_scale) * self.ads_alpha
        };
        let amp = self.config.breath_amplitude * breath_scale;
        self.breath_offset = Vec2::new(
            (self.breath_phase * 0.5).sin() * amp * 0.5,
            self.breath_phase.sin() * amp,
        );

        // 4. Spring-damped recoil pitch/yaw recovery back to neutral aim.
        let recoil_accel = -self.recoil_angles_deg * self.config.recoil_recovery_stiffness
            - self.recoil_velocity_deg * self.config.recoil_recovery_damping;
        self.recoil_velocity_deg += recoil_accel * dt;
        self.recoil_angles_deg += self.recoil_velocity_deg * dt;
        self.recoil_angles_deg.y = self
            .recoil_angles_deg
            .y
            .clamp(-self.config.recoil_pitch_limit_deg, self.config.recoil_pitch_limit_deg);

        // 5. Z-axis kickback spring recovery.
        let kb_accel = -self.kickback_z * self.config.recoil_recovery_stiffness
            - self.kickback_vel_z * self.config.recoil_recovery_damping;
        self.kickback_vel_z += kb_accel * dt;
        self.kickback_z = (self.kickback_z + self.kickback_vel_z * dt).max(0.0);

        // 6. Passive weapon cooling.
        self.heat = (self.heat - 0.15 * dt).max(0.0);
        if self.heat < 0.25 {
            self.heat_status = HeatStatus::Cool;
        } else if self.heat < 0.99 && self.heat_status != HeatStatus::Overheated {
            self.heat_status = HeatStatus::Warm;
        }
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
        let v = value as f32;
        match key {
            "weapon.sway_stiffness" => self.config.sway_stiffness = v.clamp(20.0, 400.0),
            "weapon.sway_damping" => self.config.sway_damping = v.clamp(2.0, 60.0),
            "weapon.breath_amplitude" => self.config.breath_amplitude = v.clamp(0.0, 0.05),
            "weapon.recoil_pitch_kick_deg" => {
                self.config.recoil_pitch_kick_deg = v.clamp(0.1, 12.0);
            }
            "weapon.recoil_recovery_stiffness" => {
                self.config.recoil_recovery_stiffness = v.clamp(10.0, 300.0);
            }
            "weapon.ads_blend_speed" => self.config.ads_blend_speed = v.clamp(2.0, 30.0),
            "weapon.optic_magnification" => {
                self.config.optic.magnification = v.clamp(1.0, 16.0);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}
