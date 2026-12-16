//! Phase A Priority #2 — Voyager FPS v3 Clean-Room Runtime Port (`voyager_port`).
//!
//! Mirrors and upgrades `VoyagerThirdPersonShooter` v3.4.2 (`WeaponComp`, `BP_WeaponParent`,
//! `AimRecoilEnum`, `HeatStatusEnum`, `WeaponScopeCameraComp`, `BP_ProjectileParent`,
//! `BP_PhysicalMaterialLibrary`, `AC_TraceTraversal`, and `CoverRepositioningTypeEnum`)
//! as deterministic `120 Hz` fixed-tick Rust/ECS subsystems.
//!
//! Reuses `foreplay-fps` primitives ([`OpticSpec`], [`BallisticSolver`], [`HitboxHistoryRing`],
//! [`TacticalLocomotion`], [`TraversalProbe`], [`HeatStatus`]) without duplicating physics
//! or locomotion math.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::TAU;

use bevy_ecs::prelude::Component;
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::ballistics::{
    BallisticEvent, BallisticObstacle, BallisticSolver, BallisticTarget, HitZone,
    HitboxHistoryRing, Projectile, RewindHit, SurfaceMaterial,
};
use crate::feedback::HitFeedbackEvent;
use crate::hyper_fps_rig::{HYPER_FPS_DT, HYPER_FPS_SIM_HZ};
use crate::locomotion::{
    LeanState, LocomotionInput, LocomotionMode, TacticalLocomotion, TacticalLocomotionConfig,
    TraversalProbe, VaultKind,
};
use crate::weapon::{HeatStatus, OpticSpec};

/// Canonical fixed simulation rate in Hz for Voyager FPS combat (120 Hz lockstep).
pub const VOYAGER_SIM_HZ: u32 = HYPER_FPS_SIM_HZ;

/// Canonical fixed step duration in seconds (`1.0 / 120.0`).
pub const VOYAGER_DT: f32 = HYPER_FPS_DT;

/// Golden angle in radians (`~137.508 deg`) used for deterministic shotgun pellet patterns.
const GOLDEN_ANGLE_RAD: f32 = 2.399_963_1;

/// Voyager FPS firearm archetypes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerWeaponArchetype {
    #[default]
    Carbine,
    Sidearm,
    MarksmanRifle,
    Shotgun,
    Smg,
}

/// Selectable firearm trigger mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerFireMode {
    #[default]
    Semi,
    Burst,
    Auto,
}

/// Voyager FPS optic specification with FOV zoom, ADS timing, dual-render PiP,
/// scope sway scaling, and subtle wide-angle peripheral distortion hint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerOpticSpec {
    #[default]
    IronSights,
    RedDot1x,
    Holo1_5x,
    Acog4x,
    Variable6x,
}

/// Resolved numeric parameters for a [`VoyagerOpticSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerOpticProfile {
    /// Optic magnification factor (`1.0`..=`6.0`).
    pub magnification: f32,
    /// Hipfire vertical FOV in degrees.
    pub hip_fov_deg: f32,
    /// Base ADS vertical FOV at 1x magnification in degrees.
    pub base_ads_fov_deg: f32,
    /// Full hip-to-ADS transition duration in seconds.
    pub ads_time_s: f32,
    /// True if the optic uses a dual-render Picture-in-Picture / overlay scope pass.
    pub dual_render_pip: bool,
    /// Multiplier applied to procedural weapon sway while fully aimed down sights.
    pub scope_sway_scale: f32,
    /// Subtle wide-angle peripheral lens distortion hint in `[0.0, 1.0]` for the renderer.
    pub peripheral_distortion_hint: f32,
    /// Minimum look sensitivity multiplier floor at full zoom.
    pub min_sensitivity_scale: f32,
}

impl VoyagerOpticSpec {
    /// Returns the canonical numeric profile for this optic.
    #[must_use]
    pub const fn profile(self) -> VoyagerOpticProfile {
        match self {
            Self::IronSights => VoyagerOpticProfile {
                magnification: 1.0,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 76.0,
                ads_time_s: 0.16,
                dual_render_pip: false,
                scope_sway_scale: 0.75,
                peripheral_distortion_hint: 0.0,
                min_sensitivity_scale: 0.50,
            },
            Self::RedDot1x => VoyagerOpticProfile {
                magnification: 1.0,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 74.0,
                ads_time_s: 0.18,
                dual_render_pip: false,
                scope_sway_scale: 0.68,
                peripheral_distortion_hint: 0.015,
                min_sensitivity_scale: 0.45,
            },
            Self::Holo1_5x => VoyagerOpticProfile {
                magnification: 1.5,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 72.0,
                ads_time_s: 0.21,
                dual_render_pip: false,
                scope_sway_scale: 0.62,
                peripheral_distortion_hint: 0.030,
                min_sensitivity_scale: 0.35,
            },
            Self::Acog4x => VoyagerOpticProfile {
                magnification: 4.0,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 72.0,
                ads_time_s: 0.28,
                dual_render_pip: true,
                scope_sway_scale: 0.45,
                peripheral_distortion_hint: 0.065,
                min_sensitivity_scale: 0.18,
            },
            Self::Variable6x => VoyagerOpticProfile {
                magnification: 6.0,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 72.0,
                ads_time_s: 0.34,
                dual_render_pip: true,
                scope_sway_scale: 0.35,
                peripheral_distortion_hint: 0.095,
                min_sensitivity_scale: 0.12,
            },
        }
    }

    /// Converts this Voyager optic into `foreplay-fps`'s core [`OpticSpec`].
    #[must_use]
    pub const fn to_optic_spec(self) -> OpticSpec {
        let p = self.profile();
        OpticSpec {
            magnification: p.magnification,
            hip_fov_deg: p.hip_fov_deg,
            base_ads_fov_deg: p.base_ads_fov_deg,
            uses_scope_overlay: p.dual_render_pip,
            min_sensitivity_scale: p.min_sensitivity_scale,
        }
    }

    /// Returns the interpolated camera FOV in degrees for `ads_alpha` in `[0.0, 1.0]`.
    #[must_use]
    pub fn fov_deg(self, ads_alpha: f32) -> f32 {
        self.to_optic_spec().interpolated_fov_deg(ads_alpha)
    }

    /// Returns the interpolated magnification factor for `ads_alpha` in `[0.0, 1.0]`.
    #[must_use]
    pub fn magnification_at(self, ads_alpha: f32) -> f32 {
        self.to_optic_spec().interpolated_magnification(ads_alpha)
    }

    /// Returns the interpolated sway scale (`1.0` at hipfire -> `scope_sway_scale` at full ADS).
    #[must_use]
    pub fn sway_scale_at(self, ads_alpha: f32) -> f32 {
        let a = ads_alpha.clamp(0.0, 1.0);
        let target = self.profile().scope_sway_scale;
        1.0 + (target - 1.0) * a
    }

    /// Returns the subtle wide-angle peripheral distortion hint scaled by `ads_alpha`.
    #[must_use]
    pub fn peripheral_distortion_at(self, ads_alpha: f32) -> f32 {
        self.profile().peripheral_distortion_hint * ads_alpha.clamp(0.0, 1.0)
    }

    /// Returns look sensitivity multiplier scaled inversely with current magnification.
    #[must_use]
    pub fn sensitivity_multiplier(self, ads_alpha: f32) -> f32 {
        self.to_optic_spec().sensitivity_multiplier(ads_alpha)
    }

    /// True if dual-render PiP scope pass should be active at this `ads_alpha`.
    #[must_use]
    pub fn is_dual_render_active(self, ads_alpha: f32) -> bool {
        self.profile().dual_render_pip && ads_alpha >= 0.85
    }
}

/// Pure-data firearm specification derived from a [`VoyagerWeaponArchetype`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerWeaponSpec {
    pub archetype: VoyagerWeaponArchetype,
    /// Cyclic rate of fire in rounds per minute.
    pub rpm: f32,
    /// Detachable magazine or tube capacity (excluding the +1 chambered round).
    pub magazine_capacity: u16,
    /// True if the firearm supports a closed-bolt chambered (+1) round on tactical reload.
    pub supports_chamber_round: bool,
    pub default_fire_mode: VoyagerFireMode,
    pub supported_fire_modes: Vec<VoyagerFireMode>,
    /// Number of rounds fired per burst trigger pull when in [`VoyagerFireMode::Burst`].
    pub burst_count: u8,
    /// Duration of a tactical reload (chamber still loaded) in seconds.
    pub tactical_reload_s: f32,
    /// Duration of an empty reload (includes bolt/slide rack) in seconds.
    pub empty_reload_s: f32,
    /// Nominal projectile muzzle speed in m/s.
    pub muzzle_speed_mps: f32,
    /// Base kinetic damage per projectile/pellet at muzzle speed.
    pub base_damage: f32,
    /// Initial penetration energy budget for [`VoyagerBallisticSolver`].
    pub penetration_energy: f32,
    /// Number of projectiles spawned per shot (`1` for rifles/pistols, `8` for shotgun).
    pub pellets_per_shot: u8,
    /// Base hipfire spread cone half-angle in degrees.
    pub base_hip_spread_deg: f32,
    /// Base ADS spread cone half-angle in degrees.
    pub base_ads_spread_deg: f32,
    /// Spread bloom added per fired shot in degrees.
    pub bloom_per_shot_deg: f32,
    /// Spread bloom decay rate in degrees per second.
    pub bloom_decay_deg_per_s: f32,
    /// Maximum accumulated spread bloom in degrees.
    pub max_bloom_deg: f32,
    /// Quadratic aerodynamic drag coefficient `k` (1/m).
    pub drag_k: f32,
    /// Gravity multiplier applied to projectiles.
    pub gravity_scale: f32,
    /// Progressive recoil pattern `(yaw_deg, pitch_deg)` indexed by sustained shot index.
    pub recoil_pattern_deg: Vec<[f32; 2]>,
    /// Maximum cumulative upward pitch recoil in degrees.
    pub recoil_pitch_limit_deg: f32,
    /// Spring stiffness returning recoil angles to neutral (1/s^2).
    pub recoil_recovery_stiffness: f32,
    /// Spring damping for recoil recovery (1/s).
    pub recoil_recovery_damping: f32,
    /// Multiplier applied to recoil kick when fully ADS.
    pub ads_recoil_scale: f32,
    /// Thermal heat added per shot in `[0.0, 1.0]`.
    pub heat_per_shot: f32,
    /// Passive thermal heat cooling rate per second.
    pub heat_cool_per_s: f32,
    /// Default optic mounted on this archetype.
    pub default_optic: VoyagerOpticSpec,
}

impl VoyagerWeaponArchetype {
    /// Returns the canonical [`VoyagerWeaponSpec`] for this archetype.
    #[must_use]
    pub fn spec(self) -> VoyagerWeaponSpec {
        match self {
            Self::Carbine => VoyagerWeaponSpec {
                archetype: self,
                rpm: 720.0,
                magazine_capacity: 30,
                supports_chamber_round: true,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![
                    VoyagerFireMode::Auto,
                    VoyagerFireMode::Burst,
                    VoyagerFireMode::Semi,
                ],
                burst_count: 3,
                tactical_reload_s: 1.85,
                empty_reload_s: 2.45,
                muzzle_speed_mps: 860.0,
                base_damage: 32.0,
                penetration_energy: 560.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 2.2,
                base_ads_spread_deg: 0.18,
                bloom_per_shot_deg: 0.32,
                bloom_decay_deg_per_s: 3.4,
                max_bloom_deg: 3.8,
                drag_k: 0.00042,
                gravity_scale: 1.0,
                recoil_pattern_deg: vec![
                    [0.05, 1.15],
                    [-0.18, 1.28],
                    [0.24, 1.38],
                    [0.35, 1.44],
                    [-0.30, 1.50],
                    [-0.42, 1.55],
                    [0.38, 1.58],
                    [0.22, 1.60],
                ],
                recoil_pitch_limit_deg: 16.0,
                recoil_recovery_stiffness: 110.0,
                recoil_recovery_damping: 19.0,
                ads_recoil_scale: 0.72,
                heat_per_shot: 0.032,
                heat_cool_per_s: 0.22,
                default_optic: VoyagerOpticSpec::Holo1_5x,
            },
            Self::Sidearm => VoyagerWeaponSpec {
                archetype: self,
                rpm: 420.0,
                magazine_capacity: 15,
                supports_chamber_round: true,
                default_fire_mode: VoyagerFireMode::Semi,
                supported_fire_modes: vec![VoyagerFireMode::Semi],
                burst_count: 1,
                tactical_reload_s: 1.35,
                empty_reload_s: 1.85,
                muzzle_speed_mps: 390.0,
                base_damage: 28.0,
                penetration_energy: 260.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.6,
                base_ads_spread_deg: 0.25,
                bloom_per_shot_deg: 0.45,
                bloom_decay_deg_per_s: 4.5,
                max_bloom_deg: 3.2,
                drag_k: 0.00075,
                gravity_scale: 1.0,
                recoil_pattern_deg: vec![
                    [0.08, 1.55],
                    [-0.12, 1.65],
                    [0.14, 1.72],
                    [-0.16, 1.75],
                ],
                recoil_pitch_limit_deg: 14.0,
                recoil_recovery_stiffness: 135.0,
                recoil_recovery_damping: 22.0,
                ads_recoil_scale: 0.78,
                heat_per_shot: 0.045,
                heat_cool_per_s: 0.28,
                default_optic: VoyagerOpticSpec::IronSights,
            },
            Self::MarksmanRifle => VoyagerWeaponSpec {
                archetype: self,
                rpm: 240.0,
                magazine_capacity: 10,
                supports_chamber_round: true,
                default_fire_mode: VoyagerFireMode::Semi,
                supported_fire_modes: vec![VoyagerFireMode::Semi],
                burst_count: 1,
                tactical_reload_s: 2.15,
                empty_reload_s: 2.85,
                muzzle_speed_mps: 940.0,
                base_damage: 68.0,
                penetration_energy: 980.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 3.4,
                base_ads_spread_deg: 0.06,
                bloom_per_shot_deg: 0.55,
                bloom_decay_deg_per_s: 2.8,
                max_bloom_deg: 3.0,
                drag_k: 0.00028,
                gravity_scale: 1.0,
                recoil_pattern_deg: vec![
                    [0.04, 2.80],
                    [-0.10, 3.05],
                    [0.12, 3.20],
                    [-0.14, 3.30],
                ],
                recoil_pitch_limit_deg: 20.0,
                recoil_recovery_stiffness: 85.0,
                recoil_recovery_damping: 16.5,
                ads_recoil_scale: 0.65,
                heat_per_shot: 0.08,
                heat_cool_per_s: 0.20,
                default_optic: VoyagerOpticSpec::Acog4x,
            },
            Self::Shotgun => VoyagerWeaponSpec {
                archetype: self,
                rpm: 110.0,
                magazine_capacity: 8,
                supports_chamber_round: true,
                default_fire_mode: VoyagerFireMode::Semi,
                supported_fire_modes: vec![VoyagerFireMode::Semi],
                burst_count: 1,
                tactical_reload_s: 2.30,
                empty_reload_s: 2.95,
                muzzle_speed_mps: 420.0,
                base_damage: 16.0,
                penetration_energy: 210.0,
                pellets_per_shot: 8,
                base_hip_spread_deg: 4.5,
                base_ads_spread_deg: 2.8,
                bloom_per_shot_deg: 0.90,
                bloom_decay_deg_per_s: 2.6,
                max_bloom_deg: 4.0,
                drag_k: 0.00110,
                gravity_scale: 1.0,
                recoil_pattern_deg: vec![
                    [0.10, 4.20],
                    [-0.18, 4.45],
                    [0.20, 4.60],
                ],
                recoil_pitch_limit_deg: 24.0,
                recoil_recovery_stiffness: 78.0,
                recoil_recovery_damping: 16.0,
                ads_recoil_scale: 0.80,
                heat_per_shot: 0.11,
                heat_cool_per_s: 0.24,
                default_optic: VoyagerOpticSpec::RedDot1x,
            },
            Self::Smg => VoyagerWeaponSpec {
                archetype: self,
                rpm: 900.0,
                magazine_capacity: 32,
                supports_chamber_round: true,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![
                    VoyagerFireMode::Auto,
                    VoyagerFireMode::Burst,
                    VoyagerFireMode::Semi,
                ],
                burst_count: 3,
                tactical_reload_s: 1.55,
                empty_reload_s: 2.10,
                muzzle_speed_mps: 460.0,
                base_damage: 24.0,
                penetration_energy: 310.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.8,
                base_ads_spread_deg: 0.30,
                bloom_per_shot_deg: 0.26,
                bloom_decay_deg_per_s: 4.2,
                max_bloom_deg: 4.4,
                drag_k: 0.00068,
                gravity_scale: 1.0,
                recoil_pattern_deg: vec![
                    [0.12, 0.85],
                    [-0.22, 0.95],
                    [0.30, 1.02],
                    [-0.36, 1.08],
                    [0.40, 1.12],
                    [-0.42, 1.15],
                ],
                recoil_pitch_limit_deg: 15.0,
                recoil_recovery_stiffness: 125.0,
                recoil_recovery_damping: 20.0,
                ads_recoil_scale: 0.74,
                heat_per_shot: 0.025,
                heat_cool_per_s: 0.26,
                default_optic: VoyagerOpticSpec::RedDot1x,
            },
        }
    }
}

/// Active reload phase of [`VoyagerWeaponController`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum VoyagerReloadState {
    #[default]
    Idle,
    Reloading {
        tactical: bool,
        elapsed_s: f32,
        duration_s: f32,
    },
}

/// Stance-dependent handling multipliers produced by [`VoyagerTacticalStance`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerStanceModifiers {
    pub recoil_multiplier: f32,
    pub sway_multiplier: f32,
    pub spread_multiplier: f32,
    pub ads_speed_multiplier: f32,
    pub camera_roll_deg: f32,
    pub lateral_offset_m: f32,
    pub eye_height_m: f32,
}

impl Default for VoyagerStanceModifiers {
    fn default() -> Self {
        Self {
            recoil_multiplier: 1.0,
            sway_multiplier: 1.0,
            spread_multiplier: 1.0,
            ads_speed_multiplier: 1.0,
            camera_roll_deg: 0.0,
            lateral_offset_m: 0.0,
            eye_height_m: 1.65,
        }
    }
}

/// Per-tick input for [`VoyagerWeaponController::tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VoyagerWeaponInput {
    pub trigger_held: bool,
    pub ads_held: bool,
    pub reload_pressed: bool,
    pub cycle_fire_mode_pressed: bool,
    pub stance_modifiers: VoyagerStanceModifiers,
}

/// Discrete weapon events emitted during a fixed simulation tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VoyagerWeaponEvent {
    Fired {
        shot_sequence: u32,
        pellets: u8,
        mag_rounds: u16,
        chambered: bool,
        #[serde(with = "crate::serde_vec2")]
        recoil_kick_deg: Vec2,
        spread_deg: f32,
    },
    DryFire,
    ReloadStarted {
        tactical: bool,
        duration_s: f32,
    },
    ReloadCompleted {
        tactical: bool,
        mag_rounds: u16,
        chambered: bool,
        reserve_ammo: u32,
    },
    FireModeChanged {
        mode: VoyagerFireMode,
    },
    Overheated,
}

/// Deterministic `120 Hz` Voyager FPS weapon controller.
///
/// Tracks chambered (+1) vs. magazine ammo, tactical vs. empty reloads, semi/burst/auto
/// fire selector cadence, progressive recoil pattern + spring recovery, thermal heat,
/// spread bloom, and ADS optic transitions.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerWeaponController {
    pub spec: VoyagerWeaponSpec,
    pub optic: VoyagerOpticSpec,
    pub fire_mode: VoyagerFireMode,
    /// Rounds currently seated in the magazine (excluding the chambered round).
    pub mag_rounds: u16,
    /// True if a live round is currently seated in the chamber (+1 capacity on tactical reload).
    pub chambered: bool,
    /// Reserve ammunition pool.
    pub reserve_ammo: u32,
    pub reload_state: VoyagerReloadState,
    /// Remaining cyclic cooldown until next shot can fire (seconds).
    pub fire_cooldown_s: f32,
    /// Queued rounds remaining in an active burst.
    pub burst_rounds_remaining: u8,
    /// Previous tick trigger state for semi/burst rising-edge detection.
    pub prev_trigger_held: bool,
    /// Monotonic shot counter for deterministic recoil/pellet patterns.
    pub shot_sequence: u32,
    /// Index into progressive recoil pattern (decays toward 0 when not firing).
    pub recoil_pattern_index: u32,
    /// Time since last fired shot (seconds).
    pub time_since_last_shot_s: f32,
    /// Current recoil angles in degrees `(yaw_deg, pitch_deg)`.
    #[serde(with = "crate::serde_vec2")]
    pub recoil_angles_deg: Vec2,
    /// Current recoil spring angular velocity in deg/s.
    #[serde(with = "crate::serde_vec2")]
    pub recoil_velocity_deg: Vec2,
    /// Accumulated spread bloom in degrees.
    pub spread_bloom_deg: f32,
    /// Thermal weapon heat in `[0.0, 1.0]`.
    pub heat: f32,
    pub heat_status: HeatStatus,
    /// Current ADS blend in `[0.0, 1.0]`.
    pub ads_alpha: f32,
}

impl VoyagerWeaponController {
    /// Constructs a combat-ready weapon with a full magazine and a chambered round if supported.
    ///
    /// Note: Starts with `mag_rounds = magazine_capacity - 1` and `chambered = true` (total = `magazine_capacity`)
    /// so performing a tactical reload after loading a fresh mag tops up to `magazine_capacity + 1`.
    #[must_use]
    pub fn new(archetype: VoyagerWeaponArchetype, reserve_ammo: u32) -> Self {
        let spec = archetype.spec();
        let optic = spec.default_optic;
        let fire_mode = spec.default_fire_mode;
        let (mag_rounds, chambered) = if spec.supports_chamber_round && spec.magazine_capacity > 0 {
            (spec.magazine_capacity - 1, true)
        } else {
            (spec.magazine_capacity, false)
        };
        Self {
            spec,
            optic,
            fire_mode,
            mag_rounds,
            chambered,
            reserve_ammo,
            reload_state: VoyagerReloadState::Idle,
            fire_cooldown_s: 0.0,
            burst_rounds_remaining: 0,
            prev_trigger_held: false,
            shot_sequence: 0,
            recoil_pattern_index: 0,
            time_since_last_shot_s: 1.0,
            recoil_angles_deg: Vec2::ZERO,
            recoil_velocity_deg: Vec2::ZERO,
            spread_bloom_deg: 0.0,
            heat: 0.0,
            heat_status: HeatStatus::Cool,
            ads_alpha: 0.0,
        }
    }

    /// Equips a different [`VoyagerOpticSpec`].
    pub fn set_optic(&mut self, optic: VoyagerOpticSpec) {
        self.optic = optic;
    }

    /// Attempts to select `mode`; returns `true` if supported by this weapon's spec.
    pub fn set_fire_mode(&mut self, mode: VoyagerFireMode) -> bool {
        if self.spec.supported_fire_modes.contains(&mode) {
            self.fire_mode = mode;
            self.burst_rounds_remaining = 0;
            true
        } else {
            false
        }
    }

    /// Cycles to the next supported fire mode, returning the newly active mode.
    pub fn cycle_fire_mode(&mut self) -> VoyagerFireMode {
        if self.spec.supported_fire_modes.len() <= 1 {
            return self.fire_mode;
        }
        let cur_idx = self
            .spec
            .supported_fire_modes
            .iter()
            .position(|m| *m == self.fire_mode)
            .unwrap_or(0);
        let next_idx = (cur_idx + 1) % self.spec.supported_fire_modes.len();
        self.fire_mode = self.spec.supported_fire_modes[next_idx];
        self.burst_rounds_remaining = 0;
        self.fire_mode
    }

    /// Total rounds currently loaded in the firearm (`mag_rounds + u16::from(chambered)`).
    #[must_use]
    pub const fn total_loaded_rounds(&self) -> u16 {
        self.mag_rounds + if self.chambered { 1 } else { 0 }
    }

    /// True when a reload is currently in progress.
    #[must_use]
    pub const fn is_reloading(&self) -> bool {
        matches!(self.reload_state, VoyagerReloadState::Reloading { .. })
    }

    /// Current interpolated camera FOV in degrees.
    #[must_use]
    pub fn current_fov_deg(&self) -> f32 {
        self.optic.fov_deg(self.ads_alpha)
    }

    /// Current interpolated optic magnification factor.
    #[must_use]
    pub fn current_magnification(&self) -> f32 {
        self.optic.magnification_at(self.ads_alpha)
    }

    /// Current procedural sway scale combining optic ADS scale and stance multiplier.
    #[must_use]
    pub fn current_sway_scale(&self, stance: &VoyagerStanceModifiers) -> f32 {
        self.optic.sway_scale_at(self.ads_alpha) * stance.sway_multiplier.max(0.1)
    }

    /// Current subtle wide-angle peripheral distortion hint for the render pass.
    #[must_use]
    pub fn peripheral_distortion_hint(&self) -> f32 {
        self.optic.peripheral_distortion_at(self.ads_alpha)
    }

    /// Current spread half-angle in degrees (hip/ADS blend + bloom) scaled by stance.
    #[must_use]
    pub fn current_spread_deg(&self, stance: &VoyagerStanceModifiers) -> f32 {
        let base = self.spec.base_hip_spread_deg
            + (self.spec.base_ads_spread_deg - self.spec.base_hip_spread_deg) * self.ads_alpha;
        (base + self.spread_bloom_deg) * stance.spread_multiplier.max(0.1)
    }

    /// Advances the weapon controller by one canonical `120 Hz` tick (`VOYAGER_DT`).
    pub fn tick_120hz(&mut self, input: VoyagerWeaponInput) -> Vec<VoyagerWeaponEvent> {
        self.tick(VOYAGER_DT, input)
    }

    /// Advances the weapon controller by `dt` seconds.
    pub fn tick(&mut self, dt: f32, input: VoyagerWeaponInput) -> Vec<VoyagerWeaponEvent> {
        let mut events = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return events;
        }
        let dt = dt.min(0.1);

        // 1. Fire selector toggle.
        if input.cycle_fire_mode_pressed {
            let prev = self.fire_mode;
            let next = self.cycle_fire_mode();
            if next != prev {
                events.push(VoyagerWeaponEvent::FireModeChanged { mode: next });
            }
        }

        // 2. Reload state machine.
        if let VoyagerReloadState::Reloading {
            tactical,
            elapsed_s,
            duration_s,
        } = self.reload_state
        {
            let next_elapsed = elapsed_s + dt;
            if next_elapsed + 1e-5 >= duration_s {
                self.finish_reload(tactical, &mut events);
            } else {
                self.reload_state = VoyagerReloadState::Reloading {
                    tactical,
                    elapsed_s: next_elapsed,
                    duration_s,
                };
            }
        } else if input.reload_pressed {
            self.try_start_reload(&mut events);
        }

        // 3. ADS blend transition.
        let target_ads = if input.ads_held && !self.is_reloading() {
            1.0
        } else {
            0.0
        };
        let ads_dur =
            (self.optic.profile().ads_time_s / input.stance_modifiers.ads_speed_multiplier.max(0.25))
                .max(0.02);
        let ads_delta = dt / ads_dur;
        if target_ads > self.ads_alpha {
            self.ads_alpha = (self.ads_alpha + ads_delta).min(1.0);
        } else if target_ads < self.ads_alpha {
            self.ads_alpha = (self.ads_alpha - ads_delta).max(0.0);
        }

        // 4. Firing cooldown, trigger edge & burst queue.
        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);
        if self.fire_cooldown_s <= 1e-5 {
            self.fire_cooldown_s = 0.0;
        }
        self.time_since_last_shot_s += dt;
        if self.time_since_last_shot_s > 0.35 {
            self.recoil_pattern_index = 0;
        }

        let trigger_rising = input.trigger_held && !self.prev_trigger_held;
        if !self.is_reloading() {
            if self.fire_mode == VoyagerFireMode::Burst && trigger_rising && self.burst_rounds_remaining == 0 {
                self.burst_rounds_remaining = self.spec.burst_count.max(1);
            }

            let wants_shot = match self.fire_mode {
                VoyagerFireMode::Semi => trigger_rising,
                VoyagerFireMode::Burst => self.burst_rounds_remaining > 0,
                VoyagerFireMode::Auto => input.trigger_held,
            };

            if wants_shot && self.fire_cooldown_s <= 0.0 {
                if self.heat_status == HeatStatus::Overheated {
                    if trigger_rising {
                        events.push(VoyagerWeaponEvent::DryFire);
                    }
                    self.burst_rounds_remaining = 0;
                } else if self.consume_round() {
                    self.execute_shot(&input.stance_modifiers, &mut events);
                    if self.fire_mode == VoyagerFireMode::Burst {
                        self.burst_rounds_remaining = self.burst_rounds_remaining.saturating_sub(1);
                    }
                } else {
                    if trigger_rising || self.burst_rounds_remaining > 0 {
                        events.push(VoyagerWeaponEvent::DryFire);
                    }
                    self.burst_rounds_remaining = 0;
                }
            }
        }
        self.prev_trigger_held = input.trigger_held;

        // 5. Spring-damped recoil recovery.
        let recoil_accel = -self.recoil_angles_deg * self.spec.recoil_recovery_stiffness
            - self.recoil_velocity_deg * self.spec.recoil_recovery_damping;
        self.recoil_velocity_deg += recoil_accel * dt;
        self.recoil_angles_deg += self.recoil_velocity_deg * dt;
        self.recoil_angles_deg.y = self
            .recoil_angles_deg
            .y
            .clamp(-self.spec.recoil_pitch_limit_deg, self.spec.recoil_pitch_limit_deg);

        // 6. Spread bloom decay & thermal cooling.
        self.spread_bloom_deg =
            (self.spread_bloom_deg - self.spec.bloom_decay_deg_per_s * dt).max(0.0);
        self.heat = (self.heat - self.spec.heat_cool_per_s * dt).max(0.0);
        if self.heat < 0.25 {
            self.heat_status = HeatStatus::Cool;
        } else if self.heat < 0.99 && self.heat_status != HeatStatus::Overheated {
            self.heat_status = HeatStatus::Warm;
        }

        events
    }

    fn try_start_reload(&mut self, events: &mut Vec<VoyagerWeaponEvent>) {
        if self.reserve_ammo == 0 {
            return;
        }
        let max_mag = self.spec.magazine_capacity;
        let already_full = if self.spec.supports_chamber_round {
            self.chambered && self.mag_rounds >= max_mag
        } else {
            self.mag_rounds >= max_mag
        };
        if already_full {
            return;
        }

        let tactical = self.spec.supports_chamber_round && self.chambered;
        let duration_s = if tactical {
            self.spec.tactical_reload_s
        } else {
            self.spec.empty_reload_s
        };
        self.burst_rounds_remaining = 0;
        self.reload_state = VoyagerReloadState::Reloading {
            tactical,
            elapsed_s: 0.0,
            duration_s,
        };
        events.push(VoyagerWeaponEvent::ReloadStarted {
            tactical,
            duration_s,
        });
    }

    fn finish_reload(&mut self, tactical: bool, events: &mut Vec<VoyagerWeaponEvent>) {
        let cap = self.spec.magazine_capacity;
        if tactical && self.spec.supports_chamber_round && self.chambered {
            // Tactical (+1) reload: chambered round stays seated, magazine fills to capacity.
            let needed = u32::from(cap.saturating_sub(self.mag_rounds));
            let take = needed.min(self.reserve_ammo);
            self.mag_rounds = self.mag_rounds.saturating_add(take as u16);
            self.reserve_ammo -= take;
        } else {
            // Empty reload: fill magazine from reserve, then rack 1 round into chamber if supported.
            let needed = u32::from(cap.saturating_sub(self.mag_rounds));
            let take = needed.min(self.reserve_ammo);
            self.mag_rounds = self.mag_rounds.saturating_add(take as u16);
            self.reserve_ammo -= take;
            if self.spec.supports_chamber_round && !self.chambered && self.mag_rounds > 0 {
                self.mag_rounds -= 1;
                self.chambered = true;
            }
        }
        self.reload_state = VoyagerReloadState::Idle;
        events.push(VoyagerWeaponEvent::ReloadCompleted {
            tactical,
            mag_rounds: self.mag_rounds,
            chambered: self.chambered,
            reserve_ammo: self.reserve_ammo,
        });
    }

    fn consume_round(&mut self) -> bool {
        if self.spec.supports_chamber_round {
            if !self.chambered {
                return false;
            }
            // Fire chambered round, then auto-strip next round from magazine if available.
            if self.mag_rounds > 0 {
                self.mag_rounds -= 1;
                self.chambered = true;
            } else {
                self.chambered = false;
            }
            true
        } else if self.mag_rounds > 0 {
            self.mag_rounds -= 1;
            true
        } else {
            false
        }
    }

    fn execute_shot(
        &mut self,
        stance: &VoyagerStanceModifiers,
        events: &mut Vec<VoyagerWeaponEvent>,
    ) {
        self.shot_sequence = self.shot_sequence.wrapping_add(1);
        let pat_len = self.spec.recoil_pattern_deg.len().max(1);
        let pat_idx = (self.recoil_pattern_index as usize).min(pat_len - 1);
        let [base_yaw, base_pitch] = self
            .spec
            .recoil_pattern_deg
            .get(pat_idx)
            .copied()
            .unwrap_or([0.0, 1.2]);
        self.recoil_pattern_index = self.recoil_pattern_index.saturating_add(1);
        self.time_since_last_shot_s = 0.0;

        let ads_mult = 1.0 - (1.0 - self.spec.ads_recoil_scale) * self.ads_alpha;
        let recoil_scale = ads_mult * stance.recoil_multiplier.max(0.2);
        let kick = Vec2::new(base_yaw * recoil_scale, base_pitch * recoil_scale);

        self.recoil_angles_deg.x += kick.x;
        self.recoil_angles_deg.y =
            (self.recoil_angles_deg.y + kick.y).min(self.spec.recoil_pitch_limit_deg);
        self.recoil_velocity_deg += Vec2::new(kick.x * 3.0, kick.y * 4.0);

        let spread_deg = self.current_spread_deg(stance);
        self.spread_bloom_deg =
            (self.spread_bloom_deg + self.spec.bloom_per_shot_deg).min(self.spec.max_bloom_deg);

        let cycle_s = 60.0 / self.spec.rpm.max(1.0);
        self.fire_cooldown_s += cycle_s;

        let prev_status = self.heat_status;
        self.heat = (self.heat + self.spec.heat_per_shot).min(1.0);
        self.heat_status = if self.heat >= 0.99 {
            HeatStatus::Overheated
        } else if self.heat >= 0.50 {
            HeatStatus::Warm
        } else {
            HeatStatus::Cool
        };

        events.push(VoyagerWeaponEvent::Fired {
            shot_sequence: self.shot_sequence,
            pellets: self.spec.pellets_per_shot,
            mag_rounds: self.mag_rounds,
            chambered: self.chambered,
            recoil_kick_deg: kick,
            spread_deg,
        });

        if self.heat_status == HeatStatus::Overheated && prev_status != HeatStatus::Overheated {
            events.push(VoyagerWeaponEvent::Overheated);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the weapon controller state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_u8(self.spec.archetype as u8);
        h.write_u8(self.optic as u8);
        h.write_u8(self.fire_mode as u8);
        h.write_u16(self.mag_rounds);
        h.write_u8(u8::from(self.chambered));
        h.write_u32(self.reserve_ammo);
        h.write_u32(self.shot_sequence);
        h.write_u32(self.recoil_pattern_index);
        h.write_f32(self.fire_cooldown_s);
        h.write_f32(self.recoil_angles_deg.x);
        h.write_f32(self.recoil_angles_deg.y);
        h.write_f32(self.recoil_velocity_deg.x);
        h.write_f32(self.recoil_velocity_deg.y);
        h.write_f32(self.spread_bloom_deg);
        h.write_f32(self.heat);
        h.write_f32(self.ads_alpha);
        h.finish()
    }
}

/// Shot origin descriptor used to spawn projectiles from a [`VoyagerWeaponController`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerShotOrigin {
    pub shooter_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub muzzle_position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub aim_direction: Vec3,
    pub tick: u64,
}

/// Confirmed lag-compensated or projectile hit result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerHitConfirmation {
    pub shooter_id: u64,
    pub confirmed_tick: u64,
    pub target_id: u64,
    pub hit_zone: HitZone,
    pub surface: SurfaceMaterial,
    pub damage: f32,
    pub distance_m: f32,
    #[serde(with = "crate::serde_vec3")]
    pub world_point: Vec3,
    pub feedback: HitFeedbackEvent,
}

impl VoyagerHitConfirmation {
    /// Builds a [`VoyagerHitConfirmation`] from a rewound [`RewindHit`].
    #[must_use]
    pub fn from_rewind(shooter_id: u64, hit: RewindHit) -> Self {
        Self {
            shooter_id,
            confirmed_tick: hit.rewound_tick,
            target_id: hit.target_id,
            hit_zone: hit.hit_zone,
            surface: hit.surface,
            damage: hit.damage,
            distance_m: hit.distance,
            world_point: hit.point,
            feedback: hit.feedback,
        }
    }
}

/// Deterministic ballistic solver for Voyager FPS.
///
/// Wraps `foreplay-fps`'s [`BallisticSolver`] for parabolic gravity, quadratic air drag,
/// multi-material surface penetration energy loss, oblique ricochet thresholds, and
/// lag-compensated hit confirmation against [`HitboxHistoryRing`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerBallisticSolver {
    pub inner: BallisticSolver,
    pub next_projectile_id: u64,
}

impl Default for VoyagerBallisticSolver {
    fn default() -> Self {
        Self {
            inner: BallisticSolver::default(),
            next_projectile_id: 1,
        }
    }
}

impl VoyagerBallisticSolver {
    /// Creates a Voyager ballistic solver with custom gravity.
    #[must_use]
    pub fn with_gravity(gravity: Vec3) -> Self {
        Self {
            inner: BallisticSolver::with_gravity(gravity),
            next_projectile_id: 1,
        }
    }

    /// Spawns deterministic projectile(s) for a fired shot (single round or golden-angle pellet fan).
    pub fn spawn_shot_projectiles(
        &mut self,
        spec: &VoyagerWeaponSpec,
        origin: VoyagerShotOrigin,
        shot_sequence: u32,
        spread_deg: f32,
    ) -> Vec<Projectile> {
        let pellets = spec.pellets_per_shot.max(1);
        let forward = origin.aim_direction.normalize_or_zero();
        let forward = if forward.length_squared() > 1e-6 {
            forward
        } else {
            Vec3::Z
        };
        let (right, up) = orthonormal_basis(forward);
        let spread_rad = spread_deg.max(0.0).to_radians();

        let mut out = Vec::with_capacity(usize::from(pellets));
        for pellet_idx in 0..pellets {
            let dir = if pellets == 1 {
                forward
            } else {
                // Deterministic golden-angle Vogel disc inside the spread cone.
                let frac = (f32::from(pellet_idx) + 0.5) / f32::from(pellets);
                let r = frac.sqrt() * spread_rad;
                let theta =
                    (f32::from(pellet_idx) * GOLDEN_ANGLE_RAD + (shot_sequence as f32) * 0.73) % TAU;
                (forward + right * (r * theta.cos()) + up * (r * theta.sin())).normalize_or_zero()
            };

            let id = self.next_projectile_id;
            self.next_projectile_id = self.next_projectile_id.wrapping_add(1).max(1);
            let mut proj = Projectile::new(
                id,
                origin.shooter_id,
                origin.muzzle_position,
                dir,
                spec.muzzle_speed_mps,
                spec.base_damage,
                spec.penetration_energy,
            );
            proj.drag_k = spec.drag_k;
            proj.gravity_scale = spec.gravity_scale;
            out.push(proj);
        }
        out
    }

    /// Advances a projectile by one canonical `120 Hz` tick (`VOYAGER_DT`).
    pub fn step_projectile_120hz(
        &self,
        tick: u64,
        proj: &mut Projectile,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
    ) -> Vec<BallisticEvent> {
        self.inner
            .step_projectile(tick, proj, VOYAGER_DT, obstacles, targets)
    }

    /// Advances a projectile by `dt` seconds.
    pub fn step_projectile(
        &self,
        tick: u64,
        proj: &mut Projectile,
        dt: f32,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
    ) -> Vec<BallisticEvent> {
        self.inner
            .step_projectile(tick, proj, dt, obstacles, targets)
    }

    /// Performs deterministic lag-compensated hit confirmation against [`HitboxHistoryRing`].
    #[must_use]
    pub fn confirm_hit_rewound(
        &self,
        ring: &HitboxHistoryRing,
        origin: VoyagerShotOrigin,
        rewind_tick: u64,
        max_dist_m: f32,
        base_damage: f32,
    ) -> Option<VoyagerHitConfirmation> {
        ring.rewind_raycast(
            rewind_tick,
            origin.muzzle_position,
            origin.aim_direction,
            max_dist_m,
            base_damage,
        )
        .map(|hit| VoyagerHitConfirmation::from_rewind(origin.shooter_id, hit))
    }
}

/// Per-tick input for [`VoyagerTacticalStance::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerStanceInput {
    /// Horizontal movement direction in world XZ.
    #[serde(with = "crate::serde_vec3")]
    pub move_dir: Vec3,
    pub sprint_held: bool,
    pub crouch_pressed: bool,
    pub jump_pressed: bool,
    pub dash_pressed: bool,
    /// Continuous free-form lean request in `[-1.0, 1.0]` (`-1.0` = full left, `+1.0` = full right).
    pub lean_axis: f32,
    /// Wall clearance scale `[0.0, 1.0]` for left lean.
    pub lean_clearance_left: f32,
    /// Wall clearance scale `[0.0, 1.0]` for right lean.
    pub lean_clearance_right: f32,
    /// Surface normal directly beneath the character.
    #[serde(with = "crate::serde_vec3")]
    pub ground_normal: Vec3,
    /// Optional obstacle probe to trigger a low-obstacle hurdle/vault/mantle.
    pub vault_probe: Option<TraversalProbe>,
}

impl Default for VoyagerStanceInput {
    fn default() -> Self {
        Self {
            move_dir: Vec3::ZERO,
            sprint_held: false,
            crouch_pressed: false,
            jump_pressed: false,
            dash_pressed: false,
            lean_axis: 0.0,
            lean_clearance_left: 1.0,
            lean_clearance_right: 1.0,
            ground_normal: Vec3::Y,
            vault_probe: None,
        }
    }
}

/// Tactical stance & movement controller wrapping [`TacticalLocomotion`].
///
/// Supports continuous free-form lean (`-1.0..=1.0`), sprint-to-slide momentum boost,
/// low-obstacle vaulting, and stance-dependent recoil/sway/spread multipliers.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerTacticalStance {
    pub locomotion: TacticalLocomotion,
    /// Smooth continuous free-form lean in `[-1.0, 1.0]`.
    pub lean_alpha: f32,
    /// Standing eye height in meters.
    pub standing_eye_height_m: f32,
    /// Crouched/sliding eye height in meters.
    pub crouched_eye_height_m: f32,
    /// Current interpolated eye height in meters.
    pub eye_height_m: f32,
    /// Last vault classification triggered, if any.
    pub last_vault_kind: Option<VaultKind>,
}

impl Default for VoyagerTacticalStance {
    fn default() -> Self {
        Self::new(TacticalLocomotionConfig::default())
    }
}

impl VoyagerTacticalStance {
    /// Creates a new tactical stance controller with the given locomotion config.
    #[must_use]
    pub fn new(config: TacticalLocomotionConfig) -> Self {
        Self {
            locomotion: TacticalLocomotion::new(config),
            lean_alpha: 0.0,
            standing_eye_height_m: 1.65,
            crouched_eye_height_m: 1.05,
            eye_height_m: 1.65,
            last_vault_kind: None,
        }
    }

    /// Advances tactical locomotion and continuous free-form lean by one `120 Hz` tick.
    pub fn tick_120hz(&mut self, input: VoyagerStanceInput) -> VoyagerStanceModifiers {
        self.tick(VOYAGER_DT, input)
    }

    /// Advances tactical locomotion, vault initiation, and continuous free-form lean by `dt`.
    pub fn tick(&mut self, dt: f32, input: VoyagerStanceInput) -> VoyagerStanceModifiers {
        if !dt.is_finite() || dt <= 0.0 {
            return self.modifiers();
        }
        let dt = dt.min(0.1);

        // 1. Optional low-obstacle vault initiation when grounded or sliding.
        if let Some(probe) = input.vault_probe
            && !matches!(self.locomotion.mode, LocomotionMode::Traversing { .. })
            && let Some(kind) = self.locomotion.try_start_traversal(probe)
        {
            self.last_vault_kind = Some(kind);
        }

        // 2. Delegate core movement/slide/vault/dash physics to TacticalLocomotion.
        let discrete_lean = if input.lean_axis < -0.15 {
            LeanState::Left
        } else if input.lean_axis > 0.15 {
            LeanState::Right
        } else {
            LeanState::None
        };
        self.locomotion.tick(
            dt,
            LocomotionInput {
                move_dir: input.move_dir,
                climb_axis: 0.0,
                sprint_held: input.sprint_held,
                crouch_pressed: input.crouch_pressed,
                jump_pressed: input.jump_pressed,
                dash_pressed: input.dash_pressed,
                lean_request: discrete_lean,
                ground_normal: input.ground_normal,
                lean_clearance_left: input.lean_clearance_left,
                lean_clearance_right: input.lean_clearance_right,
            },
        );

        // 3. Continuous free-form lean (-1.0..=1.0) clamped by wall clearance.
        let clamped_target = input.lean_axis.clamp(
            -input.lean_clearance_left.clamp(0.0, 1.0),
            input.lean_clearance_right.clamp(0.0, 1.0),
        );
        let lean_step = (self.locomotion.config.lean_speed * dt).min(1.0);
        self.lean_alpha += (clamped_target - self.lean_alpha) * lean_step;
        if (self.lean_alpha - clamped_target).abs() < 1e-4 {
            self.lean_alpha = clamped_target;
        }
        self.locomotion.lean_alpha = self.lean_alpha;

        // 4. Smooth eye height transition for crouch/slide stances.
        let target_eye = if self.locomotion.is_low_stance() {
            self.crouched_eye_height_m
        } else {
            self.standing_eye_height_m
        };
        let eye_step = (10.0 * dt).min(1.0);
        self.eye_height_m += (target_eye - self.eye_height_m) * eye_step;

        self.modifiers()
    }

    /// Computes stance-dependent recoil, sway, spread, and camera offset modifiers.
    #[must_use]
    pub fn modifiers(&self) -> VoyagerStanceModifiers {
        let (base_recoil, base_sway, base_spread, ads_speed) = match self.locomotion.mode {
            LocomotionMode::Grounded {
                sprinting: false,
                crouched: true,
            } => (0.78, 0.75, 0.80, 1.08),
            LocomotionMode::Grounded {
                sprinting: true,
                crouched: false,
            } => (1.20, 1.30, 1.50, 0.85),
            LocomotionMode::Grounded { .. } => (1.00, 1.00, 1.00, 1.00),
            LocomotionMode::Sliding { .. } => (1.25, 1.35, 1.45, 0.82),
            LocomotionMode::Traversing { .. } | LocomotionMode::Dashing { .. } => {
                (1.35, 1.50, 1.75, 0.70)
            }
            LocomotionMode::LadderClimbing { .. } => (1.40, 1.60, 1.85, 0.65),
        };

        let lean_mag = self.lean_alpha.abs();
        VoyagerStanceModifiers {
            recoil_multiplier: base_recoil + 0.05 * lean_mag,
            sway_multiplier: base_sway + 0.08 * lean_mag,
            spread_multiplier: base_spread + 0.06 * lean_mag,
            ads_speed_multiplier: ads_speed,
            camera_roll_deg: self.lean_alpha * self.locomotion.config.lean_max_roll_deg,
            lateral_offset_m: self.lean_alpha * self.locomotion.config.lean_max_lateral_offset,
            eye_height_m: self.eye_height_m,
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the stance state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_f32(self.locomotion.position.x);
        h.write_f32(self.locomotion.position.y);
        h.write_f32(self.locomotion.position.z);
        h.write_f32(self.locomotion.velocity.x);
        h.write_f32(self.locomotion.velocity.y);
        h.write_f32(self.locomotion.velocity.z);
        h.write_f32(self.lean_alpha);
        h.write_f32(self.eye_height_m);
        let mode_tag = match self.locomotion.mode {
            LocomotionMode::Grounded {
                sprinting,
                crouched,
            } => (u8::from(sprinting) << 1) | u8::from(crouched),
            LocomotionMode::Sliding { .. } => 10,
            LocomotionMode::Traversing { .. } => 20,
            LocomotionMode::Dashing { .. } => 30,
            LocomotionMode::LadderClimbing { .. } => 40,
        };
        h.write_u8(mode_tag);
        h.finish()
    }
}

/// Builds a deterministic right-handed orthonormal basis `(right, up)` around `forward`.
fn orthonormal_basis(forward: Vec3) -> (Vec3, Vec3) {
    let ref_up = if forward.y.abs() < 0.99 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let right = forward.cross(ref_up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    (right, up)
}

/// Minimal deterministic FNV-1a 64-bit hasher for bit-exact state digests.
struct FnvHasher(u64);

impl FnvHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        let canonical = if v == 0.0 { 0.0_f32 } else { v };
        self.write_bytes(&canonical.to_bits().to_le_bytes());
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feedback::HitFeedbackKind;

    #[test]
    fn tactical_plus_one_vs_empty_reload() {
        let mut carbine = VoyagerWeaponController::new(VoyagerWeaponArchetype::Carbine, 90);
        // Starts at 29 in mag + 1 chambered = 30 total.
        assert_eq!(carbine.mag_rounds, 29);
        assert!(carbine.chambered);
        assert_eq!(carbine.total_loaded_rounds(), 30);

        // Tactical reload with chambered round tops up mag to 30 -> 30 + 1 = 31 total.
        let start_ev = carbine.tick_120hz(VoyagerWeaponInput {
            reload_pressed: true,
            ..Default::default()
        });
        assert!(start_ev.iter().any(|e| matches!(
            e,
            VoyagerWeaponEvent::ReloadStarted { tactical: true, .. }
        )));

        let tac_ticks = (carbine.spec.tactical_reload_s * (VOYAGER_SIM_HZ as f32)).ceil() as u32 + 2;
        let mut completed_tac = false;
        for _ in 0..tac_ticks {
            let evs = carbine.tick_120hz(VoyagerWeaponInput::default());
            if evs.iter().any(|e| matches!(
                e,
                VoyagerWeaponEvent::ReloadCompleted {
                    tactical: true,
                    mag_rounds: 30,
                    chambered: true,
                    reserve_ammo: 89
                }
            )) {
                completed_tac = true;
            }
        }
        assert!(completed_tac);
        assert_eq!(carbine.total_loaded_rounds(), 31);

        // Empty the weapon completely, then run an empty reload.
        carbine.mag_rounds = 0;
        carbine.chambered = false;
        let empty_start = carbine.tick_120hz(VoyagerWeaponInput {
            reload_pressed: true,
            ..Default::default()
        });
        assert!(empty_start.iter().any(|e| matches!(
            e,
            VoyagerWeaponEvent::ReloadStarted {
                tactical: false,
                duration_s
            } if (*duration_s - carbine.spec.empty_reload_s).abs() < 1e-5
        )));

        // Must NOT be done at tactical reload duration (empty reload is slower).
        let mid_ticks = (carbine.spec.tactical_reload_s * (VOYAGER_SIM_HZ as f32)) as u32;
        for _ in 0..mid_ticks {
            carbine.tick_120hz(VoyagerWeaponInput::default());
        }
        assert!(carbine.is_reloading());

        let rem_ticks =
            ((carbine.spec.empty_reload_s - carbine.spec.tactical_reload_s) * (VOYAGER_SIM_HZ as f32))
                .ceil() as u32
                + 5;
        for _ in 0..rem_ticks {
            carbine.tick_120hz(VoyagerWeaponInput::default());
        }
        assert!(!carbine.is_reloading());
        // Empty reload racks 1 round into the chamber: 29 in mag + 1 chambered = 30 total.
        assert_eq!(carbine.mag_rounds, 29);
        assert!(carbine.chambered);
        assert_eq!(carbine.total_loaded_rounds(), 30);
        assert_eq!(carbine.reserve_ammo, 59);
    }

    #[test]
    fn semi_burst_auto_cadence_and_ammo_accounting() {
        let mut carbine = VoyagerWeaponController::new(VoyagerWeaponArchetype::Carbine, 60);

        // 1. Semi mode: holding trigger across 30 ticks fires only 1 round until released.
        assert!(carbine.set_fire_mode(VoyagerFireMode::Semi));
        let mut semi_shots = 0;
        for _ in 0..30 {
            let evs = carbine.tick_120hz(VoyagerWeaponInput {
                trigger_held: true,
                ..Default::default()
            });
            semi_shots += evs
                .iter()
                .filter(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
                .count();
        }
        assert_eq!(semi_shots, 1);
        assert_eq!(carbine.total_loaded_rounds(), 29);

        // Release trigger, switch to Burst (3 rounds), tap once and release immediately.
        carbine.tick_120hz(VoyagerWeaponInput::default());
        assert!(carbine.set_fire_mode(VoyagerFireMode::Burst));
        let mut burst_shots = 0;
        for tick in 0..45 {
            let evs = carbine.tick_120hz(VoyagerWeaponInput {
                trigger_held: tick == 0,
                ..Default::default()
            });
            burst_shots += evs
                .iter()
                .filter(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
                .count();
        }
        assert_eq!(burst_shots, 3);
        assert_eq!(carbine.total_loaded_rounds(), 26);

        // 3. Auto mode at 720 RPM = 12 shots/sec -> 10 ticks per shot at 120 Hz.
        // Over 120 ticks (1.0 s), holding trigger fires 12 shots (or 13 with tick 0 inclusive).
        assert!(carbine.set_fire_mode(VoyagerFireMode::Auto));
        carbine.fire_cooldown_s = 0.0;
        let mut auto_shots = 0;
        for _ in 0..120 {
            let evs = carbine.tick_120hz(VoyagerWeaponInput {
                trigger_held: true,
                ..Default::default()
            });
            auto_shots += evs
                .iter()
                .filter(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
                .count();
        }
        assert!((12..=13).contains(&auto_shots), "expected ~12 shots/s at 720 RPM, got {auto_shots}");
        assert_eq!(carbine.total_loaded_rounds(), 26 - auto_shots as u16);
    }

    #[test]
    fn ads_optic_zoom_sway_and_distortion_convergence() {
        let optics = [
            VoyagerOpticSpec::IronSights,
            VoyagerOpticSpec::RedDot1x,
            VoyagerOpticSpec::Holo1_5x,
            VoyagerOpticSpec::Acog4x,
            VoyagerOpticSpec::Variable6x,
        ];
        let stance = VoyagerStanceModifiers::default();

        let mut prev_fov = 90.0_f32;
        let mut prev_sway = 1.0_f32;
        for optic in optics {
            let mut w = VoyagerWeaponController::new(VoyagerWeaponArchetype::MarksmanRifle, 40);
            w.set_optic(optic);
            for _ in 0..60 {
                w.tick_120hz(VoyagerWeaponInput {
                    ads_held: true,
                    stance_modifiers: stance,
                    ..Default::default()
                });
            }
            assert!((w.ads_alpha - 1.0).abs() < 1e-4);
            let fov = w.current_fov_deg();
            let sway = w.current_sway_scale(&stance);
            assert!(fov <= prev_fov + 1e-3, "higher optics must narrow FOV");
            assert!(sway <= prev_sway + 1e-3, "higher optics must tighten sway scale");
            prev_fov = fov;
            prev_sway = sway;

            if matches!(optic, VoyagerOpticSpec::Acog4x | VoyagerOpticSpec::Variable6x) {
                assert!(optic.is_dual_render_active(w.ads_alpha));
                assert!(w.peripheral_distortion_hint() > 0.05);
            } else {
                assert!(!optic.is_dual_render_active(w.ads_alpha));
            }
        }
    }

    #[test]
    fn ballistic_penetration_ricochet_stop_and_hitbox_history_confirmation() {
        let mut solver = VoyagerBallisticSolver::default();
        let dmr = VoyagerWeaponArchetype::MarksmanRifle.spec();

        // 1. Penetration through thin wood, then stop on thick metal.
        let wood = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 5.0),
            normal: Vec3::NEG_Z,
            face_radius: 4.0,
            thickness: 0.25,
            material: SurfaceMaterial::Wood,
        };
        let thick_metal = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::NEG_Z,
            face_radius: 4.0,
            thickness: 0.60, // 0.60 * 2200 = 1320 > remaining energy
            material: SurfaceMaterial::Metal,
        };
        let mut projs = solver.spawn_shot_projectiles(
            &dmr,
            VoyagerShotOrigin {
                shooter_id: 7,
                muzzle_position: Vec3::ZERO,
                aim_direction: Vec3::Z,
                tick: 1,
            },
            1,
            0.0,
        );
        assert_eq!(projs.len(), 1);

        let mut penetrated = false;
        let mut stopped = false;
        for tick in 1..10_u64 {
            let evs = solver.step_projectile_120hz(
                tick,
                &mut projs[0],
                &[wood.clone(), thick_metal.clone()],
                &mut [],
            );
            for ev in evs {
                match ev {
                    BallisticEvent::Penetrated {
                        material: SurfaceMaterial::Wood,
                        ..
                    } => penetrated = true,
                    BallisticEvent::Stopped {
                        material: SurfaceMaterial::Metal,
                        ..
                    } => stopped = true,
                    _ => {}
                }
            }
        }
        assert!(penetrated);
        assert!(stopped);
        assert!(!projs[0].alive);

        // 2. Oblique grazing ricochet on metal plate.
        let floor = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 4.0),
            normal: Vec3::Y,
            face_radius: 10.0,
            thickness: 0.5,
            material: SurfaceMaterial::Metal,
        };
        let shallow_dir = Vec3::new(0.0, -8.0_f32.to_radians().sin(), 8.0_f32.to_radians().cos());
        let mut ric_projs = solver.spawn_shot_projectiles(
            &dmr,
            VoyagerShotOrigin {
                shooter_id: 7,
                muzzle_position: Vec3::new(0.0, 0.5, 0.0),
                aim_direction: shallow_dir,
                tick: 20,
            },
            2,
            0.0,
        );
        let mut ricocheted = false;
        for tick in 20..25_u64 {
            let evs = solver.step_projectile_120hz(
                tick,
                &mut ric_projs[0],
                std::slice::from_ref(&floor),
                &mut [],
            );
            if evs
                .iter()
                .any(|e| matches!(e, BallisticEvent::Ricocheted { material: SurfaceMaterial::Metal, .. }))
            {
                ricocheted = true;
                break;
            }
        }
        assert!(ricocheted);
        assert!(ric_projs[0].velocity.y > 0.0);

        // 3. Lag-compensated hit confirmation via HitboxHistoryRing.
        let mut ring = HitboxHistoryRing::new(16);
        ring.record_tick(
            100,
            vec![BallisticTarget {
                entity_id: 55,
                center: Vec3::new(0.0, 1.65, 25.0),
                radius: 0.22,
                hit_zone: HitZone::Head,
                surface: SurfaceMaterial::Flesh,
                health: 120.0,
            }],
        );
        ring.record_tick(
            102,
            vec![BallisticTarget {
                entity_id: 55,
                center: Vec3::new(2.0, 1.65, 25.0),
                radius: 0.22,
                hit_zone: HitZone::Head,
                surface: SurfaceMaterial::Flesh,
                health: 120.0,
            }],
        );

        let confirm = solver
            .confirm_hit_rewound(
                &ring,
                VoyagerShotOrigin {
                    shooter_id: 7,
                    muzzle_position: Vec3::new(1.0, 1.65, 0.0),
                    aim_direction: Vec3::Z,
                    tick: 102,
                },
                101,
                100.0,
                dmr.base_damage,
            )
            .expect("rewound headshot at tick 101 must confirm");
        assert_eq!(confirm.target_id, 55);
        assert_eq!(confirm.hit_zone, HitZone::Head);
        assert_eq!(confirm.feedback.kind, HitFeedbackKind::Kill);
        assert!((confirm.damage - dmr.base_damage * 2.5).abs() < 1e-3);
    }

    #[test]
    fn lean_slide_vault_and_stance_multipliers() {
        let mut stance = VoyagerTacticalStance::default();

        // 1. Free-form continuous right lean (0.65) while sprinting forward.
        for _ in 0..80 {
            stance.tick_120hz(VoyagerStanceInput {
                move_dir: Vec3::Z,
                sprint_held: true,
                lean_axis: 0.65,
                ..Default::default()
            });
        }
        assert!((stance.lean_alpha - 0.65).abs() < 0.02);
        let sprint_mods = stance.modifiers();
        assert!(sprint_mods.camera_roll_deg > 8.0);
        assert!(sprint_mods.lateral_offset_m > 0.20);
        assert!(sprint_mods.recoil_multiplier > 1.2);

        // 2. Sprint-to-slide momentum boost.
        let pre_slide_speed = stance.locomotion.velocity.length();
        let slide_mods = stance.tick_120hz(VoyagerStanceInput {
            move_dir: Vec3::Z,
            crouch_pressed: true,
            lean_axis: 0.0,
            ..Default::default()
        });
        assert!(matches!(stance.locomotion.mode, LocomotionMode::Sliding { .. }));
        assert!(stance.locomotion.velocity.length() > pre_slide_speed);
        assert!(slide_mods.sway_multiplier > 1.3);

        // 3. Low-obstacle vault transition.
        let probe = TraversalProbe {
            obstacle_height: 0.85,
            obstacle_depth: 0.50,
            target_ledge_pos: Vec3::new(0.0, 0.85, 12.0),
            has_top_clearance: true,
        };
        stance.tick_120hz(VoyagerStanceInput {
            vault_probe: Some(probe),
            ..Default::default()
        });
        assert_eq!(stance.last_vault_kind, Some(VaultKind::Hurdle));
        assert!(matches!(stance.locomotion.mode, LocomotionMode::Traversing { .. }));

        for _ in 0..70 {
            stance.tick_120hz(VoyagerStanceInput::default());
        }
        assert!(matches!(stance.locomotion.mode, LocomotionMode::Grounded { .. }));
        assert!((stance.locomotion.position - Vec3::new(0.0, 0.85, 12.0)).length() < 1e-3);

        // 4. Crouched stance reduces recoil & sway compared to standing.
        let standing_mods = stance.modifiers();
        stance.tick_120hz(VoyagerStanceInput {
            crouch_pressed: true,
            ..Default::default()
        });
        let crouched_mods = stance.modifiers();
        assert!(crouched_mods.recoil_multiplier < standing_mods.recoil_multiplier);
        assert!(crouched_mods.sway_multiplier < standing_mods.sway_multiplier);
    }

    #[test]
    fn bit_exact_120hz_determinism() {
        let run_sim = || {
            let mut weapon = VoyagerWeaponController::new(VoyagerWeaponArchetype::Smg, 128);
            weapon.set_optic(VoyagerOpticSpec::Holo1_5x);
            let mut stance = VoyagerTacticalStance::default();
            let mut solver = VoyagerBallisticSolver::default();
            let mut projectiles = Vec::new();
            let mut total_fired = 0_u32;

            for tick in 0..360_u64 {
                let s_mods = stance.tick_120hz(VoyagerStanceInput {
                    move_dir: if tick < 120 { Vec3::Z } else { Vec3::X },
                    sprint_held: tick < 40,
                    crouch_pressed: tick == 40 || tick == 160,
                    lean_axis: if tick % 60 < 30 { -0.75 } else { 0.50 },
                    ..Default::default()
                });

                let w_events = weapon.tick_120hz(VoyagerWeaponInput {
                    trigger_held: (20..90).contains(&tick) || (295..345).contains(&tick),
                    ads_held: (10..150).contains(&tick) || (290..350).contains(&tick),
                    reload_pressed: tick == 95,
                    cycle_fire_mode_pressed: tick == 290,
                    stance_modifiers: s_mods,
                });

                for ev in w_events {
                    if let VoyagerWeaponEvent::Fired {
                        shot_sequence,
                        spread_deg,
                        ..
                    } = ev
                    {
                        total_fired += 1;
                        let spawned = solver.spawn_shot_projectiles(
                            &weapon.spec,
                            VoyagerShotOrigin {
                                shooter_id: 1,
                                muzzle_position: stance.locomotion.position + Vec3::new(0.0, s_mods.eye_height_m, 0.0),
                                aim_direction: Vec3::Z,
                                tick,
                            },
                            shot_sequence,
                            spread_deg,
                        );
                        projectiles.extend(spawned);
                    }
                }

                for proj in &mut projectiles {
                    solver.step_projectile_120hz(tick, proj, &[], &mut []);
                }
            }

            (weapon, stance, projectiles, total_fired)
        };

        let (w1, s1, p1, f1) = run_sim();
        let (w2, s2, p2, f2) = run_sim();

        assert!(f1 > 10);
        assert_eq!(f1, f2);
        assert_eq!(w1, w2);
        assert_eq!(w1.state_hash(), w2.state_hash());
        assert_eq!(s1, s2);
        assert_eq!(s1.state_hash(), s2.state_hash());
        assert_eq!(p1, p2);
    }

    #[test]
    fn shotgun_multi_pellet_determinism_and_recoil_recovery() {
        let mut shotgun = VoyagerWeaponController::new(VoyagerWeaponArchetype::Shotgun, 24);
        let mut solver = VoyagerBallisticSolver::default();

        let evs = shotgun.tick_120hz(VoyagerWeaponInput {
            trigger_held: true,
            ..Default::default()
        });
        let (seq, pellets, spread) = evs
            .iter()
            .find_map(|e| match e {
                VoyagerWeaponEvent::Fired {
                    shot_sequence,
                    pellets,
                    spread_deg,
                    ..
                } => Some((*shot_sequence, *pellets, *spread_deg)),
                _ => None,
            })
            .expect("shotgun must fire on tick 0");
        assert_eq!(pellets, 8);
        assert!(shotgun.recoil_angles_deg.y > 3.5);

        let spawned = solver.spawn_shot_projectiles(
            &shotgun.spec,
            VoyagerShotOrigin {
                shooter_id: 3,
                muzzle_position: Vec3::ZERO,
                aim_direction: Vec3::Z,
                tick: 0,
            },
            seq,
            spread,
        );
        assert_eq!(spawned.len(), 8);
        // Distinct pellet directions inside spread cone.
        assert_ne!(spawned[0].velocity, spawned[1].velocity);

        // Spring recovery returns recoil close to zero within 1.5s.
        for _ in 0..180 {
            shotgun.tick_120hz(VoyagerWeaponInput::default());
        }
        assert!(shotgun.recoil_angles_deg.length() < 0.05);
        assert!(shotgun.spread_bloom_deg < 0.01);
    }
}
