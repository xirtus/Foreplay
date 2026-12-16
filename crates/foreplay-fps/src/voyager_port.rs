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

/// Selectable firearm trigger mode (`Safe`, `Semi`, `Burst3`, `FullAuto`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerFireMode {
    Safe,
    #[default]
    Semi,
    Burst,
    Auto,
}

impl VoyagerFireMode {
    /// Alias for 3-round burst fire mode (`Burst`).
    #[allow(non_upper_case_globals)]
    pub const Burst3: Self = Self::Burst;

    /// Alias for full-automatic fire mode (`Auto`).
    #[allow(non_upper_case_globals)]
    pub const FullAuto: Self = Self::Auto;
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
    Sniper8x,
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
            Self::Sniper8x => VoyagerOpticProfile {
                magnification: 8.0,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 72.0,
                ads_time_s: 0.38,
                dual_render_pip: true,
                scope_sway_scale: 0.28,
                peripheral_distortion_hint: 0.110,
                min_sensitivity_scale: 0.09,
            },
        }
    }

    /// True if this optic supports `Shift` breath-hold steady aim (4x, 6x, 8x magnified optics).
    #[must_use]
    pub const fn supports_breath_hold(self) -> bool {
        matches!(self, Self::Acog4x | Self::Variable6x | Self::Sniper8x)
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
                    VoyagerFireMode::Safe,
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
                supported_fire_modes: vec![VoyagerFireMode::Semi, VoyagerFireMode::Safe],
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
                supported_fire_modes: vec![VoyagerFireMode::Semi, VoyagerFireMode::Safe],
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
                supported_fire_modes: vec![VoyagerFireMode::Semi, VoyagerFireMode::Safe],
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
                    VoyagerFireMode::Safe,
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
                VoyagerFireMode::Safe => {
                    self.burst_rounds_remaining = 0;
                    false
                }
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

/// Tactical gadget / throwable slot categories in Voyager FPS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerGadgetKind {
    #[default]
    FragGrenade,
    Flashbang,
    SmokeCanister,
    StimPack,
}

impl VoyagerGadgetKind {
    /// Canonical ordered gadget wheel slots.
    pub const ALL: [Self; 4] = [
        Self::FragGrenade,
        Self::Flashbang,
        Self::SmokeCanister,
        Self::StimPack,
    ];

    /// Zero-based slot index in [`VoyagerGadgetKind::ALL`].
    #[must_use]
    pub const fn slot_index(self) -> usize {
        match self {
            Self::FragGrenade => 0,
            Self::Flashbang => 1,
            Self::SmokeCanister => 2,
            Self::StimPack => 3,
        }
    }

    /// Returns the pure-data [`VoyagerGadgetSpec`] for this gadget kind.
    #[must_use]
    pub const fn spec(self) -> VoyagerGadgetSpec {
        match self {
            Self::FragGrenade => VoyagerGadgetSpec {
                kind: self,
                is_throwable: true,
                fuse_s: 3.5,
                radius_m: 8.0,
                max_damage: 135.0,
                heal_amount: 0.0,
                stamina_restore: 0.0,
                throw_speed_mps: 22.0,
                effect_duration_s: 0.25,
                cooldown_s: 0.65,
                max_charges: 2,
            },
            Self::Flashbang => VoyagerGadgetSpec {
                kind: self,
                is_throwable: true,
                fuse_s: 1.5,
                radius_m: 12.0,
                max_damage: 5.0,
                heal_amount: 0.0,
                stamina_restore: 0.0,
                throw_speed_mps: 24.0,
                effect_duration_s: 3.2,
                cooldown_s: 0.55,
                max_charges: 2,
            },
            Self::SmokeCanister => VoyagerGadgetSpec {
                kind: self,
                is_throwable: true,
                fuse_s: 1.2,
                radius_m: 7.5,
                max_damage: 0.0,
                heal_amount: 0.0,
                stamina_restore: 0.0,
                throw_speed_mps: 20.0,
                effect_duration_s: 14.0,
                cooldown_s: 0.60,
                max_charges: 2,
            },
            Self::StimPack => VoyagerGadgetSpec {
                kind: self,
                is_throwable: false,
                fuse_s: 0.0,
                radius_m: 0.0,
                max_damage: 0.0,
                heal_amount: 45.0,
                stamina_restore: 0.55,
                throw_speed_mps: 0.0,
                effect_duration_s: 6.0,
                cooldown_s: 1.20,
                max_charges: 2,
            },
        }
    }
}

/// Pure-data tuning parameters for a [`VoyagerGadgetKind`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerGadgetSpec {
    pub kind: VoyagerGadgetKind,
    pub is_throwable: bool,
    pub fuse_s: f32,
    pub radius_m: f32,
    pub max_damage: f32,
    pub heal_amount: f32,
    pub stamina_restore: f32,
    pub throw_speed_mps: f32,
    pub effect_duration_s: f32,
    pub cooldown_s: f32,
    pub max_charges: u8,
}

/// Live in-flight or active-cloud tactical gadget state simulated at 120 Hz.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerActiveGadget {
    pub kind: VoyagerGadgetKind,
    pub owner_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    pub fuse_remaining_s: f32,
    pub detonated: bool,
    pub effect_remaining_s: f32,
    pub bounces: u8,
}

/// Per-tick input for [`VoyagerGadgetLoadout::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerGadgetInput {
    pub select_gadget: Option<VoyagerGadgetKind>,
    pub cycle_gadget_pressed: bool,
    pub use_or_cook_held: bool,
    #[serde(with = "crate::serde_vec3")]
    pub throw_origin: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub throw_dir: Vec3,
    pub owner_id: u64,
}

impl Default for VoyagerGadgetInput {
    fn default() -> Self {
        Self {
            select_gadget: None,
            cycle_gadget_pressed: false,
            use_or_cook_held: false,
            throw_origin: Vec3::new(0.0, 1.5, 0.0),
            throw_dir: Vec3::Z,
            owner_id: 0,
        }
    }
}

/// Discrete gadget events emitted by [`VoyagerGadgetLoadout`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum VoyagerGadgetEvent {
    Equipped {
        kind: VoyagerGadgetKind,
    },
    CookingStarted {
        kind: VoyagerGadgetKind,
        fuse_s: f32,
    },
    Thrown {
        kind: VoyagerGadgetKind,
        remaining_charges: u8,
        remaining_fuse_s: f32,
    },
    Detonated {
        kind: VoyagerGadgetKind,
        #[serde(with = "crate::serde_vec3")]
        position: Vec3,
        radius_m: f32,
        max_damage: f32,
    },
    StimApplied {
        heal_amount: f32,
        stamina_restore: f32,
        duration_s: f32,
    },
    OutOfCharges {
        kind: VoyagerGadgetKind,
    },
}

/// Deterministic `120 Hz` tactical gadget & throwable loadout controller.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerGadgetLoadout {
    pub active_slot: VoyagerGadgetKind,
    /// Remaining charges indexed by [`VoyagerGadgetKind::slot_index`].
    pub charges: [u8; 4],
    pub cooking_elapsed_s: Option<f32>,
    pub use_cooldown_s: f32,
    pub prev_held: bool,
    pub stim_buff_remaining_s: f32,
    pub active_gadgets: Vec<VoyagerActiveGadget>,
}

impl Default for VoyagerGadgetLoadout {
    fn default() -> Self {
        Self {
            active_slot: VoyagerGadgetKind::FragGrenade,
            charges: [
                VoyagerGadgetKind::FragGrenade.spec().max_charges,
                VoyagerGadgetKind::Flashbang.spec().max_charges,
                VoyagerGadgetKind::SmokeCanister.spec().max_charges,
                VoyagerGadgetKind::StimPack.spec().max_charges,
            ],
            cooking_elapsed_s: None,
            use_cooldown_s: 0.0,
            prev_held: false,
            stim_buff_remaining_s: 0.0,
            active_gadgets: Vec::new(),
        }
    }
}

impl VoyagerGadgetLoadout {
    /// Returns remaining charges for `kind`.
    #[must_use]
    pub const fn charges_of(&self, kind: VoyagerGadgetKind) -> u8 {
        self.charges[kind.slot_index()]
    }

    /// Advances active thrown gadgets, cooking fuses, and stim timers at `120 Hz`.
    pub fn tick_120hz(&mut self, input: VoyagerGadgetInput) -> Vec<VoyagerGadgetEvent> {
        self.tick(VOYAGER_DT, input)
    }

    /// Advances the gadget loadout by `dt` seconds.
    pub fn tick(&mut self, dt: f32, input: VoyagerGadgetInput) -> Vec<VoyagerGadgetEvent> {
        let mut events = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return events;
        }
        let dt = dt.min(0.1);

        self.use_cooldown_s = (self.use_cooldown_s - dt).max(0.0);
        self.stim_buff_remaining_s = (self.stim_buff_remaining_s - dt).max(0.0);

        if let Some(target) = input.select_gadget
            && target != self.active_slot
            && self.cooking_elapsed_s.is_none()
        {
            self.active_slot = target;
            events.push(VoyagerGadgetEvent::Equipped { kind: target });
        } else if input.cycle_gadget_pressed && self.cooking_elapsed_s.is_none() {
            let next_idx = (self.active_slot.slot_index() + 1) % VoyagerGadgetKind::ALL.len();
            self.active_slot = VoyagerGadgetKind::ALL[next_idx];
            events.push(VoyagerGadgetEvent::Equipped {
                kind: self.active_slot,
            });
        }

        let spec = self.active_slot.spec();
        let slot_idx = self.active_slot.slot_index();
        let rising = input.use_or_cook_held && !self.prev_held;

        if spec.is_throwable {
            if let Some(cook_elapsed) = self.cooking_elapsed_s {
                let next_cook = cook_elapsed + dt;
                if next_cook >= spec.fuse_s {
                    // Overcooked in hand: immediate detonation at throw_origin.
                    self.cooking_elapsed_s = None;
                    self.charges[slot_idx] = self.charges[slot_idx].saturating_sub(1);
                    self.use_cooldown_s = spec.cooldown_s;
                    self.active_gadgets.push(VoyagerActiveGadget {
                        kind: self.active_slot,
                        owner_id: input.owner_id,
                        position: input.throw_origin,
                        velocity: Vec3::ZERO,
                        fuse_remaining_s: 0.0,
                        detonated: true,
                        effect_remaining_s: spec.effect_duration_s,
                        bounces: 0,
                    });
                    events.push(VoyagerGadgetEvent::Detonated {
                        kind: self.active_slot,
                        position: input.throw_origin,
                        radius_m: spec.radius_m,
                        max_damage: spec.max_damage,
                    });
                } else if !input.use_or_cook_held {
                    // Release throws the cooked projectile with remaining fuse.
                    let rem_fuse = (spec.fuse_s - next_cook).max(0.05);
                    self.cooking_elapsed_s = None;
                    self.charges[slot_idx] = self.charges[slot_idx].saturating_sub(1);
                    self.use_cooldown_s = spec.cooldown_s;
                    let dir = input.throw_dir.normalize_or_zero();
                    let dir = if dir.length_squared() > 1e-6 {
                        dir
                    } else {
                        Vec3::Z
                    };
                    self.active_gadgets.push(VoyagerActiveGadget {
                        kind: self.active_slot,
                        owner_id: input.owner_id,
                        position: input.throw_origin,
                        velocity: dir * spec.throw_speed_mps + Vec3::new(0.0, 2.2, 0.0),
                        fuse_remaining_s: rem_fuse,
                        detonated: false,
                        effect_remaining_s: spec.effect_duration_s,
                        bounces: 0,
                    });
                    events.push(VoyagerGadgetEvent::Thrown {
                        kind: self.active_slot,
                        remaining_charges: self.charges[slot_idx],
                        remaining_fuse_s: rem_fuse,
                    });
                } else {
                    self.cooking_elapsed_s = Some(next_cook);
                }
            } else if rising && self.use_cooldown_s <= 0.0 {
                if self.charges[slot_idx] > 0 {
                    self.cooking_elapsed_s = Some(0.0);
                    events.push(VoyagerGadgetEvent::CookingStarted {
                        kind: self.active_slot,
                        fuse_s: spec.fuse_s,
                    });
                } else {
                    events.push(VoyagerGadgetEvent::OutOfCharges {
                        kind: self.active_slot,
                    });
                }
            }
        } else if rising && self.use_cooldown_s <= 0.0 {
            // Instant-use gadget (StimPack).
            if self.charges[slot_idx] > 0 {
                self.charges[slot_idx] -= 1;
                self.use_cooldown_s = spec.cooldown_s;
                self.stim_buff_remaining_s = spec.effect_duration_s;
                events.push(VoyagerGadgetEvent::StimApplied {
                    heal_amount: spec.heal_amount,
                    stamina_restore: spec.stamina_restore,
                    duration_s: spec.effect_duration_s,
                });
            } else {
                events.push(VoyagerGadgetEvent::OutOfCharges {
                    kind: self.active_slot,
                });
            }
        }
        self.prev_held = input.use_or_cook_held;

        // Step active thrown gadgets (gravity, floor bounce, fuse detonation, cloud decay).
        let gravity = Vec3::new(0.0, -9.81, 0.0);
        for g in &mut self.active_gadgets {
            if !g.detonated {
                g.velocity += gravity * dt;
                g.position += g.velocity * dt;
                if g.position.y < 0.0 && g.velocity.y < 0.0 {
                    g.position.y = 0.0;
                    g.velocity.y = -g.velocity.y * 0.42;
                    g.velocity.x *= 0.78;
                    g.velocity.z *= 0.78;
                    g.bounces = g.bounces.saturating_add(1);
                }
                g.fuse_remaining_s -= dt;
                if g.fuse_remaining_s <= 0.0 {
                    g.fuse_remaining_s = 0.0;
                    g.detonated = true;
                    let g_spec = g.kind.spec();
                    events.push(VoyagerGadgetEvent::Detonated {
                        kind: g.kind,
                        position: g.position,
                        radius_m: g_spec.radius_m,
                        max_damage: g_spec.max_damage,
                    });
                }
            } else {
                g.effect_remaining_s = (g.effect_remaining_s - dt).max(0.0);
            }
        }
        self.active_gadgets
            .retain(|g| !g.detonated || g.effect_remaining_s > 0.0);

        events
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the gadget loadout state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_u8(self.active_slot as u8);
        h.write_bytes(&self.charges);
        h.write_f32(self.cooking_elapsed_s.unwrap_or(-1.0));
        h.write_f32(self.use_cooldown_s);
        h.write_f32(self.stim_buff_remaining_s);
        h.write_u32(self.active_gadgets.len() as u32);
        for g in &self.active_gadgets {
            h.write_u8(g.kind as u8);
            h.write_u8(u8::from(g.detonated));
            h.write_f32(g.position.x);
            h.write_f32(g.position.y);
            h.write_f32(g.position.z);
            h.write_f32(g.fuse_remaining_s);
            h.write_f32(g.effect_remaining_s);
        }
        h.finish()
    }
}

/// Per-tick input for [`VoyagerCombatCondition::tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VoyagerCombatConditionInput {
    /// `Shift` steady-aim breath-hold input.
    pub breath_hold_held: bool,
    /// True when sprinting (suppresses stamina regen).
    pub is_sprinting: bool,
    /// Current optic mounted on the active firearm.
    pub optic: VoyagerOpticSpec,
    /// Current ADS blend in `[0.0, 1.0]`.
    pub ads_alpha: f32,
    /// True if a `StimPack` buff is currently active.
    pub stim_active: bool,
}

/// Suppression, spring-damped hit-flinch, and stamina-sway breath-hold controller.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerCombatCondition {
    /// Accumulated near-miss suppression intensity in `[0.0, 1.0]`.
    pub suppression: f32,
    /// Remaining delay before suppression begins decaying (seconds).
    pub suppression_decay_delay_s: f32,
    /// Spring-damped hit-flinch offset `(yaw_deg, pitch_deg)`.
    #[serde(with = "crate::serde_vec2")]
    pub flinch_angles_deg: Vec2,
    /// Hit-flinch spring angular velocity (deg/s).
    #[serde(with = "crate::serde_vec2")]
    pub flinch_velocity_deg: Vec2,
    /// Breath-hold / tactical stamina in `[0.0, 1.0]`.
    pub stamina: f32,
    /// True when `Shift` steady aim is actively stabilizing a 4x/6x/8x optic.
    pub breath_hold_active: bool,
    /// True if breath was exhausted and must recover to `>= 0.30` before re-engaging.
    pub breath_hold_exhausted: bool,
    /// Elapsed simulation time used for deterministic sway oscillation.
    pub sway_clock_s: f32,
}

impl Default for VoyagerCombatCondition {
    fn default() -> Self {
        Self {
            suppression: 0.0,
            suppression_decay_delay_s: 0.0,
            flinch_angles_deg: Vec2::ZERO,
            flinch_velocity_deg: Vec2::ZERO,
            stamina: 1.0,
            breath_hold_active: false,
            breath_hold_exhausted: false,
            sway_clock_s: 0.0,
        }
    }
}

impl VoyagerCombatCondition {
    /// Applies near-miss suppression impulse in `[0.0, 1.0]`.
    pub fn apply_suppression(&mut self, intensity: f32) {
        if intensity.is_finite() && intensity > 0.0 {
            self.suppression = (self.suppression + intensity).clamp(0.0, 1.0);
            self.suppression_decay_delay_s = 0.65;
        }
    }

    /// Applies spring-damped aim-punch flinch from incoming damage.
    pub fn apply_hit_flinch(&mut self, damage: f32, impulse_dir: Vec2) {
        if !damage.is_finite() || damage <= 0.0 {
            return;
        }
        let mag = (damage * 0.065).clamp(0.35, 5.5);
        let dir = if impulse_dir.length_squared() > 1e-6 {
            impulse_dir.normalize()
        } else {
            Vec2::new(0.25, 1.0).normalize()
        };
        self.flinch_angles_deg += dir * mag;
        self.flinch_velocity_deg += dir * (mag * 6.0);
    }

    /// Restores stamina (e.g. from a `StimPack` injection).
    pub fn restore_stamina(&mut self, amount: f32) {
        if amount.is_finite() && amount > 0.0 {
            self.stamina = (self.stamina + amount).clamp(0.0, 1.0);
            if self.stamina >= 0.30 {
                self.breath_hold_exhausted = false;
            }
        }
    }

    /// Combined sway multiplier from breath-hold steady aim, exhaustion, and suppression.
    #[must_use]
    pub fn sway_multiplier(&self) -> f32 {
        let breath_scale = if self.breath_hold_active {
            0.25
        } else if self.breath_hold_exhausted {
            1.35
        } else {
            1.0 + (1.0 - self.stamina) * 0.35
        };
        let suppression_scale = 1.0 + self.suppression * 0.85;
        breath_scale * suppression_scale
    }

    /// Combined spread multiplier from suppression.
    #[must_use]
    pub fn spread_multiplier(&self) -> f32 {
        1.0 + self.suppression * 0.45
    }

    /// Deterministic procedural scope/weapon sway offset in degrees `(yaw_deg, pitch_deg)`.
    #[must_use]
    pub fn sway_offset_deg(
        &self,
        optic: VoyagerOpticSpec,
        ads_alpha: f32,
        stance: &VoyagerStanceModifiers,
    ) -> Vec2 {
        let base_amp = 0.18 * optic.sway_scale_at(ads_alpha) * stance.sway_multiplier.max(0.1);
        let amp = base_amp * self.sway_multiplier();
        let t = self.sway_clock_s;
        Vec2::new(
            (t * 1.35).sin() * amp,
            (t * 2.10).cos() * amp * 0.75 + (t * 0.85).sin() * amp * 0.25,
        )
    }

    /// Advances suppression, hit-flinch spring, and breath-hold stamina by one `120 Hz` tick.
    pub fn tick_120hz(&mut self, input: VoyagerCombatConditionInput) {
        self.tick(VOYAGER_DT, input);
    }

    /// Advances suppression, hit-flinch spring, and breath-hold stamina by `dt` seconds.
    pub fn tick(&mut self, dt: f32, input: VoyagerCombatConditionInput) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.1);
        self.sway_clock_s += dt;

        // 1. Suppression decay after hold delay.
        if self.suppression_decay_delay_s > 0.0 {
            self.suppression_decay_delay_s = (self.suppression_decay_delay_s - dt).max(0.0);
        } else {
            self.suppression = (self.suppression - 0.35 * dt).max(0.0);
        }

        // 2. Hit-flinch critically-damped spring recovery.
        let flinch_accel = -self.flinch_angles_deg * 150.0 - self.flinch_velocity_deg * 24.0;
        self.flinch_velocity_deg += flinch_accel * dt;
        self.flinch_angles_deg += self.flinch_velocity_deg * dt;
        if self.flinch_angles_deg.length_squared() < 1e-6
            && self.flinch_velocity_deg.length_squared() < 1e-6
        {
            self.flinch_angles_deg = Vec2::ZERO;
            self.flinch_velocity_deg = Vec2::ZERO;
        }

        // 3. Stamina & Shift breath-hold steady aim for 4x/6x/8x optics.
        let can_hold = input.breath_hold_held
            && input.ads_alpha >= 0.75
            && input.optic.supports_breath_hold()
            && !self.breath_hold_exhausted
            && self.stamina > 0.05;

        if can_hold {
            self.breath_hold_active = true;
            self.stamina = (self.stamina - 0.22 * dt).max(0.0);
            if self.stamina <= 0.0 {
                self.breath_hold_active = false;
                self.breath_hold_exhausted = true;
            }
        } else {
            self.breath_hold_active = false;
            if !input.is_sprinting {
                let regen = if input.stim_active { 0.36 } else { 0.18 };
                self.stamina = (self.stamina + regen * dt).min(1.0);
            }
            if self.breath_hold_exhausted && self.stamina >= 0.30 {
                self.breath_hold_exhausted = false;
            }
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the combat condition state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_f32(self.suppression);
        h.write_f32(self.suppression_decay_delay_s);
        h.write_f32(self.flinch_angles_deg.x);
        h.write_f32(self.flinch_angles_deg.y);
        h.write_f32(self.flinch_velocity_deg.x);
        h.write_f32(self.flinch_velocity_deg.y);
        h.write_f32(self.stamina);
        h.write_u8(u8::from(self.breath_hold_active));
        h.write_u8(u8::from(self.breath_hold_exhausted));
        h.write_f32(self.sway_clock_s);
        h.finish()
    }
}

/// Computes a full 1P/3P synchronized 64-bit FNV-1a state digest across weapon, stance,
/// tactical gadgets, combat condition, and perspective lock state.
#[must_use]
pub fn voyager_state_digest(
    weapon: &VoyagerWeaponController,
    stance: &VoyagerTacticalStance,
    gadgets: &VoyagerGadgetLoadout,
    condition: &VoyagerCombatCondition,
    perspective_1p: bool,
) -> u64 {
    let mut h = FnvHasher::new();
    h.write_bytes(&weapon.state_hash().to_le_bytes());
    h.write_bytes(&stance.state_hash().to_le_bytes());
    h.write_bytes(&gadgets.state_hash().to_le_bytes());
    h.write_bytes(&condition.state_hash().to_le_bytes());
    h.write_u8(u8::from(perspective_1p));
    h.finish()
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
            VoyagerOpticSpec::Sniper8x,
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

            if matches!(
                optic,
                VoyagerOpticSpec::Acog4x | VoyagerOpticSpec::Variable6x | VoyagerOpticSpec::Sniper8x
            ) {
                assert!(optic.is_dual_render_active(w.ads_alpha));
                assert!(optic.supports_breath_hold());
                assert!(w.peripheral_distortion_hint() > 0.05);
            } else {
                assert!(!optic.is_dual_render_active(w.ads_alpha));
                assert!(!optic.supports_breath_hold());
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

    #[test]
    fn fire_mode_safe_semi_burst3_full_auto() {
        let mut carbine = VoyagerWeaponController::new(VoyagerWeaponArchetype::Carbine, 60);
        assert!(carbine.set_fire_mode(VoyagerFireMode::Safe));
        for _ in 0..20 {
            let evs = carbine.tick_120hz(VoyagerWeaponInput {
                trigger_held: true,
                ..Default::default()
            });
            assert!(evs.is_empty(), "Safe mode must block all shots");
        }
        assert_eq!(carbine.total_loaded_rounds(), 30);

        carbine.tick_120hz(VoyagerWeaponInput::default());
        assert!(carbine.set_fire_mode(VoyagerFireMode::Burst3));
        let mut burst_shots = 0;
        for tick in 0..40 {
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

        assert!(carbine.set_fire_mode(VoyagerFireMode::FullAuto));
        carbine.fire_cooldown_s = 0.0;
        let auto_evs = carbine.tick_120hz(VoyagerWeaponInput {
            trigger_held: true,
            ..Default::default()
        });
        assert!(auto_evs
            .iter()
            .any(|e| matches!(e, VoyagerWeaponEvent::Fired { .. })));
    }

    #[test]
    fn tactical_gadgets_cook_throw_bounce_detonate_and_stim() {
        let mut loadout = VoyagerGadgetLoadout::default();
        assert_eq!(loadout.charges_of(VoyagerGadgetKind::FragGrenade), 2);

        // Cook frag grenade for 0.5s (60 ticks), then release to throw.
        let start_evs = loadout.tick_120hz(VoyagerGadgetInput {
            use_or_cook_held: true,
            ..Default::default()
        });
        assert!(start_evs.iter().any(|e| matches!(
            e,
            VoyagerGadgetEvent::CookingStarted {
                kind: VoyagerGadgetKind::FragGrenade,
                ..
            }
        )));
        for _ in 0..59 {
            loadout.tick_120hz(VoyagerGadgetInput {
                use_or_cook_held: true,
                ..Default::default()
            });
        }
        let throw_evs = loadout.tick_120hz(VoyagerGadgetInput {
            use_or_cook_held: false,
            throw_dir: Vec3::new(0.0, 0.25, 1.0),
            ..Default::default()
        });
        assert!(throw_evs.iter().any(|e| matches!(
            e,
            VoyagerGadgetEvent::Thrown {
                kind: VoyagerGadgetKind::FragGrenade,
                remaining_charges: 1,
                ..
            }
        )));

        // Step until frag detonates (~3.0s remaining fuse = 360 ticks).
        let mut detonated = false;
        for _ in 0..370 {
            let evs = loadout.tick_120hz(VoyagerGadgetInput::default());
            if evs.iter().any(|e| matches!(
                e,
                VoyagerGadgetEvent::Detonated {
                    kind: VoyagerGadgetKind::FragGrenade,
                    ..
                }
            )) {
                detonated = true;
                break;
            }
        }
        assert!(detonated);

        // Select StimPack and apply instant heal/stamina buff.
        let stim_evs = loadout.tick_120hz(VoyagerGadgetInput {
            select_gadget: Some(VoyagerGadgetKind::StimPack),
            use_or_cook_held: true,
            ..Default::default()
        });
        assert!(stim_evs.iter().any(|e| matches!(
            e,
            VoyagerGadgetEvent::StimApplied {
                heal_amount,
                stamina_restore,
                ..
            } if *heal_amount > 40.0 && *stamina_restore > 0.5
        )));
        assert_eq!(loadout.charges_of(VoyagerGadgetKind::StimPack), 1);
    }

    #[test]
    fn suppression_hit_flinch_and_breath_hold_steady_aim() {
        let mut cond = VoyagerCombatCondition::default();
        let baseline_sway = cond.sway_multiplier();

        // 1. Shift breath-hold engages on 4x/8x optics when ADS >= 0.75.
        cond.tick_120hz(VoyagerCombatConditionInput {
            breath_hold_held: true,
            optic: VoyagerOpticSpec::Sniper8x,
            ads_alpha: 1.0,
            ..Default::default()
        });
        assert!(cond.breath_hold_active);
        assert!(cond.sway_multiplier() < baseline_sway * 0.5);

        // 2. Suppression and hit-flinch spike sway and aim punch, then decay.
        cond.apply_suppression(0.8);
        cond.apply_hit_flinch(35.0, Vec2::new(0.2, 1.0));
        assert!(cond.flinch_angles_deg.y > 1.0);
        assert!(cond.spread_multiplier() > 1.3);

        for _ in 0..240 {
            cond.tick_120hz(VoyagerCombatConditionInput {
                breath_hold_held: false,
                optic: VoyagerOpticSpec::Sniper8x,
                ads_alpha: 1.0,
                ..Default::default()
            });
        }
        assert!(cond.flinch_angles_deg.length() < 0.05);
        assert!(cond.suppression < 0.35);
    }

    #[test]
    fn voyager_1p_3p_synchronized_state_digest() {
        let w = VoyagerWeaponController::new(VoyagerWeaponArchetype::Carbine, 90);
        let s = VoyagerTacticalStance::default();
        let g = VoyagerGadgetLoadout::default();
        let c = VoyagerCombatCondition::default();

        let d1 = voyager_state_digest(&w, &s, &g, &c, true);
        let d1_repeat = voyager_state_digest(&w, &s, &g, &c, true);
        let d3 = voyager_state_digest(&w, &s, &g, &c, false);

        assert_eq!(d1, d1_repeat);
        assert_ne!(d1, d3);
    }
}
