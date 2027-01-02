//! Phase A Priority #2 — Voyager FPS v3 Clean-Room Runtime Port (`voyager_port`).
//!
//! Mirrors and upgrades `VoyagerThirdPersonShooter` v3.4.2 (`WeaponComp`, `BP_WeaponParent`,
//! `AimRecoilEnum`, `HeatStatusEnum`, `WeaponScopeCameraComp`, `BP_ProjectileParent`,
//! `BP_PhysicalMaterialLibrary`, `AC_TraceTraversal`, `CoverRepositioningTypeEnum`,
//! `EnergyComp`, `BP_Ability*`, `BP_MountedGunParent`, `BP_Grenade`, `BP_MeleeWeaponParent`,
//! and `AC_WeaponTuneUpComp`) as deterministic `120 Hz` fixed-tick Rust/ECS subsystems.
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
use crate::feedback::{HitFeedbackEvent, HitFeedbackKind};
use crate::finite_math::{safe_dt, sanitize_vec3};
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

/// Voyager FPS firearm and mounted turret archetypes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerWeaponArchetype {
    #[default]
    Carbine,
    Sidearm,
    MarksmanRifle,
    Shotgun,
    Smg,
    BlastPistol,
    ElectricGun,
    FlameThrower,
    HeavyMachineGun,
    Launcher,
    PlasmaRifle,
    PlasmaVehicleWeapon,
    SniperRifle,
    MountedGun,
}

impl VoyagerWeaponArchetype {
    /// Alias matching UE `BP_AssaultRifle`.
    #[allow(non_upper_case_globals)]
    pub const AssaultRifle: Self = Self::Carbine;

    /// Alias matching UE `BP_MurdockShotgun`.
    #[allow(non_upper_case_globals)]
    pub const MurdockShotgun: Self = Self::Shotgun;

    /// Alias matching UE `BP_HeavyMachineGunForUE5M`.
    #[allow(non_upper_case_globals)]
    pub const HeavyMachineGunUE5M: Self = Self::HeavyMachineGun;

    /// Canonical ordered list of all weapon & mounted gun archetypes.
    pub const ALL: [Self; 14] = [
        Self::Carbine,
        Self::Sidearm,
        Self::MarksmanRifle,
        Self::Shotgun,
        Self::Smg,
        Self::BlastPistol,
        Self::ElectricGun,
        Self::FlameThrower,
        Self::HeavyMachineGun,
        Self::Launcher,
        Self::PlasmaRifle,
        Self::PlasmaVehicleWeapon,
        Self::SniperRifle,
        Self::MountedGun,
    ];

    /// The 10 core Voyager UE firearms (`AssaultRifle`/`Carbine`, `BlastPistol`, `ElectricGun`,
    /// `FlameThrower`, `HeavyMachineGun`, `Launcher`, `MurdockShotgun`/`Shotgun`, `PlasmaRifle`,
    /// `PlasmaVehicleWeapon`, `SniperRifle`).
    pub const VOYAGER_FIREARMS: [Self; 10] = [
        Self::Carbine,
        Self::BlastPistol,
        Self::ElectricGun,
        Self::FlameThrower,
        Self::HeavyMachineGun,
        Self::Launcher,
        Self::Shotgun,
        Self::PlasmaRifle,
        Self::PlasmaVehicleWeapon,
        Self::SniperRifle,
    ];

    /// True if this archetype is a heat-driven fixed/emplaced turret (`BP_MountedGun`).
    #[must_use]
    pub const fn is_mounted(self) -> bool {
        matches!(self, Self::MountedGun)
    }

    /// Human-readable display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Carbine => "Assault Rifle / Carbine",
            Self::Sidearm => "Sidearm",
            Self::MarksmanRifle => "Marksman Rifle",
            Self::Shotgun => "Murdock Shotgun",
            Self::Smg => "Submachine Gun",
            Self::BlastPistol => "Blast Pistol",
            Self::ElectricGun => "Electric Gun",
            Self::FlameThrower => "Flamethrower",
            Self::HeavyMachineGun => "Heavy Machine Gun",
            Self::Launcher => "Rocket Launcher",
            Self::PlasmaRifle => "Plasma Rifle",
            Self::PlasmaVehicleWeapon => "Plasma Vehicle Cannon",
            Self::SniperRifle => "Sniper Rifle",
            Self::MountedGun => "Mounted Turret Gun",
        }
    }
}

/// Voyager damage taxonomy mirroring UE `BP_DamageType*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerDamageKind {
    #[default]
    Bullet,
    Critical,
    Electrical,
    Flame,
    Melee,
    MeleeWithKnockdown,
    Plasma,
    Radial,
    RadialFlame,
    RadialPlasma,
}

/// Projectile spawn pattern mirroring UE `ProjectileSpawnTypeEnum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerProjectileSpawnKind {
    #[default]
    Default,
    Spread,
    ElectricBeam,
    Flamethrower,
}

/// Crosshair widget archetype mirroring UE `WB_Crosshair*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerCrosshairKind {
    #[default]
    Cross,
    Circle,
    SquareCross,
    Shotgun,
    Angular,
    MountedGun,
}

/// Scope overlay widget archetype mirroring UE `WB_WeaponScope1..3`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerScopeOverlayKind {
    #[default]
    None,
    Scope1,
    Scope2,
    Scope3,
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
    /// Detachable magazine or tube capacity (excluding the +1 chambered round; `0` if heat-driven).
    pub magazine_capacity: u16,
    /// True if the firearm supports a closed-bolt chambered (+1) round on tactical reload.
    pub supports_chamber_round: bool,
    /// True for heat-driven emplacements (`BP_MountedGun`) that fire without consuming magazines.
    pub heat_driven: bool,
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
    /// Base kinetic/energy damage per projectile/pellet at muzzle speed.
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
    /// UE `DeflectionRate` baseline scalar (`0.0..=1.0`).
    pub deflection_rate: f32,
    /// Quadratic aerodynamic drag coefficient `k` (1/m).
    pub drag_k: f32,
    /// Gravity multiplier applied to projectiles (negative = buoyant rise, e.g. `-0.04` flame gas).
    pub gravity_scale: f32,
    /// Projectile collision sphere radius in meters (`0.07` default, `0.15` flame, `0.198` plasma vehicle).
    pub projectile_radius_m: f32,
    /// Projectile max lifespan in seconds (`4.0` default, `0.5` flame gas).
    pub max_lifetime_s: f32,
    /// Weakpoint / armor vulnerability multiplier (`20.0` HMG, `7.0` Shotgun, `3.0` Plasma/Sniper).
    pub vulnerable_damage_multiplier: f32,
    /// Critical hit rate in `[0.0, 1.0]`.
    pub critical_hit_rate: f32,
    /// Explosive splash radius in meters (`5.0` for `Launcher`, `0.0` for non-explosive).
    pub splash_radius_m: f32,
    /// Radial force impulse radius in meters (`7.0` for `Launcher`).
    pub radial_force_radius_m: f32,
    /// Radial force impulse strength (`70_000.0` for `Launcher`).
    pub radial_impulse: f32,
    /// Damage taxonomy applied by this firearm.
    pub damage_kind: VoyagerDamageKind,
    /// Spawn pattern (`Default`, `Spread`, `ElectricBeam`, `Flamethrower`).
    pub spawn_kind: VoyagerProjectileSpawnKind,
    /// Continuous beam DPS (`40.0` for `ElectricGun`, `0.0` otherwise).
    pub beam_dps: f32,
    /// Continuous beam max reach in meters (`28.0` for `ElectricGun`, `0.0` otherwise).
    pub beam_range_m: f32,
    /// Max chain-zap arc hops (`3` for `ElectricGun`, `0` otherwise).
    pub chain_zap_max_jumps: u8,
    /// Chain-zap search radius in meters (`6.0` for `ElectricGun`).
    pub chain_zap_radius_m: f32,
    /// Chain-zap damage retention per jump (`0.65` for `ElectricGun`).
    pub chain_zap_falloff: f32,
    /// Flame cone half-angle in degrees (`14.0` for `FlameThrower`).
    pub flame_cone_half_angle_deg: f32,
    /// Flame cone effective range in meters (`11.5` for `FlameThrower`).
    pub flame_range_m: f32,
    /// Flame burn DoT DPS (`18.0` for `FlameThrower`).
    pub flame_dot_dps: f32,
    /// Flame burn DoT duration in seconds (`3.0` for `FlameThrower`).
    pub flame_dot_duration_s: f32,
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
    /// UE crosshair widget kind (`WB_Crosshair*`).
    pub crosshair: VoyagerCrosshairKind,
    /// UE overlay scope widget kind (`WB_WeaponScope1..3`).
    pub scope_overlay: VoyagerScopeOverlayKind,
    /// True if weapon mounts a world-space holographic sight (`HasHoloSight`).
    pub has_holo_sight: bool,
    /// True if weapon activates an overlay scope pass (`HasScope`).
    pub has_scope: bool,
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
                heat_driven: false,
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
                deflection_rate: 0.5,
                drag_k: 0.00042,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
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
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: true,
                has_scope: false,
            },
            Self::Sidearm => VoyagerWeaponSpec {
                archetype: self,
                rpm: 420.0,
                magazine_capacity: 15,
                supports_chamber_round: true,
                heat_driven: false,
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
                deflection_rate: 0.35,
                drag_k: 0.00075,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.08, 1.55], [-0.12, 1.65], [0.14, 1.72], [-0.16, 1.75]],
                recoil_pitch_limit_deg: 14.0,
                recoil_recovery_stiffness: 135.0,
                recoil_recovery_damping: 22.0,
                ads_recoil_scale: 0.78,
                heat_per_shot: 0.045,
                heat_cool_per_s: 0.28,
                default_optic: VoyagerOpticSpec::IronSights,
                crosshair: VoyagerCrosshairKind::Circle,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: false,
                has_scope: false,
            },
            Self::MarksmanRifle => VoyagerWeaponSpec {
                archetype: self,
                rpm: 240.0,
                magazine_capacity: 10,
                supports_chamber_round: true,
                heat_driven: false,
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
                deflection_rate: 0.3,
                drag_k: 0.00028,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.04, 2.80], [-0.10, 3.05], [0.12, 3.20], [-0.14, 3.30]],
                recoil_pitch_limit_deg: 20.0,
                recoil_recovery_stiffness: 85.0,
                recoil_recovery_damping: 16.5,
                ads_recoil_scale: 0.65,
                heat_per_shot: 0.08,
                heat_cool_per_s: 0.20,
                default_optic: VoyagerOpticSpec::Acog4x,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::Scope2,
                has_holo_sight: false,
                has_scope: true,
            },
            Self::Shotgun => VoyagerWeaponSpec {
                archetype: self,
                rpm: 110.0,
                magazine_capacity: 8,
                supports_chamber_round: true,
                heat_driven: false,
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
                deflection_rate: 0.7,
                drag_k: 0.00110,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 7.0,
                critical_hit_rate: 0.7,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Spread,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.10, 4.20], [-0.18, 4.45], [0.20, 4.60]],
                recoil_pitch_limit_deg: 24.0,
                recoil_recovery_stiffness: 78.0,
                recoil_recovery_damping: 16.0,
                ads_recoil_scale: 0.80,
                heat_per_shot: 0.11,
                heat_cool_per_s: 0.24,
                default_optic: VoyagerOpticSpec::RedDot1x,
                crosshair: VoyagerCrosshairKind::Shotgun,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: true,
                has_scope: false,
            },
            Self::Smg => VoyagerWeaponSpec {
                archetype: self,
                rpm: 900.0,
                magazine_capacity: 32,
                supports_chamber_round: true,
                heat_driven: false,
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
                deflection_rate: 0.45,
                drag_k: 0.00068,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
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
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: false,
                has_scope: false,
            },
            Self::BlastPistol => VoyagerWeaponSpec {
                archetype: self,
                rpm: 120.0,
                magazine_capacity: 12,
                supports_chamber_round: true,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Semi,
                supported_fire_modes: vec![VoyagerFireMode::Semi, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 1.40,
                empty_reload_s: 1.95,
                muzzle_speed_mps: 190.0,
                base_damage: 50.0,
                penetration_energy: 480.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.4,
                base_ads_spread_deg: 0.16,
                bloom_per_shot_deg: 0.55,
                bloom_decay_deg_per_s: 4.0,
                max_bloom_deg: 3.4,
                deflection_rate: 0.5,
                drag_k: 0.00050,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 10.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.14, 2.00], [-0.18, 2.15], [0.16, 2.25]],
                recoil_pitch_limit_deg: 10.0,
                recoil_recovery_stiffness: 120.0,
                recoil_recovery_damping: 20.0,
                ads_recoil_scale: 0.5,
                heat_per_shot: 0.06,
                heat_cool_per_s: 0.25,
                default_optic: VoyagerOpticSpec::IronSights,
                crosshair: VoyagerCrosshairKind::Circle,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: false,
                has_scope: false,
            },
            Self::ElectricGun => VoyagerWeaponSpec {
                archetype: self,
                rpm: 900.0,
                magazine_capacity: 100,
                supports_chamber_round: false,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![VoyagerFireMode::Auto, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 2.05,
                empty_reload_s: 2.50,
                muzzle_speed_mps: 40.0,
                base_damage: 50.0,
                penetration_energy: 180.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.2,
                base_ads_spread_deg: 0.22,
                bloom_per_shot_deg: 0.10,
                bloom_decay_deg_per_s: 4.5,
                max_bloom_deg: 2.2,
                deflection_rate: 0.0,
                drag_k: 0.0,
                gravity_scale: 0.0,
                projectile_radius_m: 0.08,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.7,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Electrical,
                spawn_kind: VoyagerProjectileSpawnKind::ElectricBeam,
                beam_dps: 40.0,
                beam_range_m: 28.0,
                chain_zap_max_jumps: 3,
                chain_zap_radius_m: 6.0,
                chain_zap_falloff: 0.65,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.08, 0.80], [-0.08, 0.85], [0.06, 0.80]],
                recoil_pitch_limit_deg: 10.0,
                recoil_recovery_stiffness: 130.0,
                recoil_recovery_damping: 22.0,
                ads_recoil_scale: 0.5,
                heat_per_shot: 0.012,
                heat_cool_per_s: 0.28,
                default_optic: VoyagerOpticSpec::RedDot1x,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: false,
                has_scope: false,
            },
            Self::FlameThrower => VoyagerWeaponSpec {
                archetype: self,
                rpm: 600.0,
                magazine_capacity: 70,
                supports_chamber_round: false,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![VoyagerFireMode::Auto, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 2.20,
                empty_reload_s: 2.75,
                muzzle_speed_mps: 23.0,
                base_damage: 30.0,
                penetration_energy: 0.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 4.0,
                base_ads_spread_deg: 2.6,
                bloom_per_shot_deg: 0.18,
                bloom_decay_deg_per_s: 3.8,
                max_bloom_deg: 5.5,
                deflection_rate: 0.0,
                drag_k: 0.045,
                gravity_scale: -0.04,
                projectile_radius_m: 0.15,
                max_lifetime_s: 0.5,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.7,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.15,
                radial_impulse: 250.0,
                damage_kind: VoyagerDamageKind::Flame,
                spawn_kind: VoyagerProjectileSpawnKind::Flamethrower,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 14.0,
                flame_range_m: 11.5,
                flame_dot_dps: 18.0,
                flame_dot_duration_s: 3.0,
                recoil_pattern_deg: vec![[0.04, 0.40], [-0.04, 0.42]],
                recoil_pitch_limit_deg: 10.0,
                recoil_recovery_stiffness: 140.0,
                recoil_recovery_damping: 22.0,
                ads_recoil_scale: 0.5,
                heat_per_shot: 0.015,
                heat_cool_per_s: 0.25,
                default_optic: VoyagerOpticSpec::Holo1_5x,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: true,
                has_scope: false,
            },
            Self::HeavyMachineGun => VoyagerWeaponSpec {
                archetype: self,
                rpm: 420.0,
                magazine_capacity: 50,
                supports_chamber_round: false,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![VoyagerFireMode::Auto, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 2.80,
                empty_reload_s: 3.40,
                muzzle_speed_mps: 100.0,
                base_damage: 30.0,
                penetration_energy: 850.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 2.8,
                base_ads_spread_deg: 0.35,
                bloom_per_shot_deg: 0.28,
                bloom_decay_deg_per_s: 3.0,
                max_bloom_deg: 4.8,
                deflection_rate: 0.6,
                drag_k: 0.00038,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 20.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1500.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.14, 1.00], [-0.20, 1.05], [0.22, 1.10], [-0.18, 1.12]],
                recoil_pitch_limit_deg: 3.0,
                recoil_recovery_stiffness: 115.0,
                recoil_recovery_damping: 20.0,
                ads_recoil_scale: 0.5,
                heat_per_shot: 0.022,
                heat_cool_per_s: 0.22,
                default_optic: VoyagerOpticSpec::Holo1_5x,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: true,
                has_scope: false,
            },
            Self::Launcher => VoyagerWeaponSpec {
                archetype: self,
                rpm: 60.0,
                magazine_capacity: 5,
                supports_chamber_round: false,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Semi,
                supported_fire_modes: vec![VoyagerFireMode::Semi, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 2.50,
                empty_reload_s: 3.10,
                muzzle_speed_mps: 30.0,
                base_damage: 333.0,
                penetration_energy: 0.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.5,
                base_ads_spread_deg: 0.10,
                bloom_per_shot_deg: 0.80,
                bloom_decay_deg_per_s: 2.4,
                max_bloom_deg: 3.0,
                deflection_rate: 0.0,
                drag_k: 0.0,
                gravity_scale: 0.0,
                projectile_radius_m: 0.12,
                max_lifetime_s: 5.0,
                vulnerable_damage_multiplier: 1.0,
                critical_hit_rate: 1.0,
                splash_radius_m: 5.0,
                radial_force_radius_m: 7.0,
                radial_impulse: 70_000.0,
                damage_kind: VoyagerDamageKind::Radial,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.20, 10.0], [-0.20, 10.0]],
                recoil_pitch_limit_deg: 20.0,
                recoil_recovery_stiffness: 75.0,
                recoil_recovery_damping: 16.0,
                ads_recoil_scale: 0.5,
                heat_per_shot: 0.22,
                heat_cool_per_s: 0.24,
                default_optic: VoyagerOpticSpec::Holo1_5x,
                crosshair: VoyagerCrosshairKind::SquareCross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: true,
                has_scope: false,
            },
            Self::PlasmaRifle => VoyagerWeaponSpec {
                archetype: self,
                rpm: 180.0,
                magazine_capacity: 15,
                supports_chamber_round: false,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![
                    VoyagerFireMode::Auto,
                    VoyagerFireMode::Burst,
                    VoyagerFireMode::Semi,
                    VoyagerFireMode::Safe,
                ],
                burst_count: 3,
                tactical_reload_s: 1.90,
                empty_reload_s: 2.35,
                muzzle_speed_mps: 300.0,
                base_damage: 50.0,
                penetration_energy: 640.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.4,
                base_ads_spread_deg: 0.08,
                bloom_per_shot_deg: 0.20,
                bloom_decay_deg_per_s: 3.6,
                max_bloom_deg: 2.5,
                deflection_rate: 0.1,
                drag_k: 0.00018,
                gravity_scale: 0.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 3.0,
                critical_hit_rate: 0.7,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Plasma,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.05, 0.50], [-0.06, 0.55]],
                recoil_pitch_limit_deg: 5.0,
                recoil_recovery_stiffness: 120.0,
                recoil_recovery_damping: 20.0,
                ads_recoil_scale: 2.0,
                heat_per_shot: 0.06,
                heat_cool_per_s: 0.26,
                default_optic: VoyagerOpticSpec::Variable6x,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::Scope3,
                has_holo_sight: false,
                has_scope: true,
            },
            Self::PlasmaVehicleWeapon => VoyagerWeaponSpec {
                archetype: self,
                rpm: 180.0,
                magazine_capacity: 15,
                supports_chamber_round: false,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![VoyagerFireMode::Auto, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 1.80,
                empty_reload_s: 2.20,
                muzzle_speed_mps: 70.0,
                base_damage: 150.0,
                penetration_energy: 900.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 0.9,
                base_ads_spread_deg: 0.15,
                bloom_per_shot_deg: 0.18,
                bloom_decay_deg_per_s: 3.8,
                max_bloom_deg: 2.0,
                deflection_rate: 0.1,
                drag_k: 0.0,
                gravity_scale: 0.0,
                projectile_radius_m: 0.198,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 3.0,
                critical_hit_rate: 0.7,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.20,
                radial_impulse: 2000.0,
                damage_kind: VoyagerDamageKind::Plasma,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.04, 0.40]],
                recoil_pitch_limit_deg: 2.0,
                recoil_recovery_stiffness: 135.0,
                recoil_recovery_damping: 22.0,
                ads_recoil_scale: 0.5,
                heat_per_shot: 0.05,
                heat_cool_per_s: 0.30,
                default_optic: VoyagerOpticSpec::IronSights,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: false,
                has_scope: false,
            },
            Self::SniperRifle => VoyagerWeaponSpec {
                archetype: self,
                rpm: 60.0,
                magazine_capacity: 5,
                supports_chamber_round: true,
                heat_driven: false,
                default_fire_mode: VoyagerFireMode::Semi,
                supported_fire_modes: vec![VoyagerFireMode::Semi, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 2.35,
                empty_reload_s: 3.05,
                muzzle_speed_mps: 300.0,
                base_damage: 233.0,
                penetration_energy: 1400.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 4.0,
                base_ads_spread_deg: 0.03,
                bloom_per_shot_deg: 0.70,
                bloom_decay_deg_per_s: 2.4,
                max_bloom_deg: 3.2,
                deflection_rate: 0.3,
                drag_k: 0.00022,
                gravity_scale: 0.85,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 3.0,
                critical_hit_rate: 0.5,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1500.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.06, 2.00], [-0.08, 2.15]],
                recoil_pitch_limit_deg: 7.0,
                recoil_recovery_stiffness: 80.0,
                recoil_recovery_damping: 16.0,
                ads_recoil_scale: 1.0,
                heat_per_shot: 0.14,
                heat_cool_per_s: 0.22,
                default_optic: VoyagerOpticSpec::Sniper8x,
                crosshair: VoyagerCrosshairKind::Cross,
                scope_overlay: VoyagerScopeOverlayKind::Scope2,
                has_holo_sight: false,
                has_scope: true,
            },
            Self::MountedGun => VoyagerWeaponSpec {
                archetype: self,
                rpm: 600.0,
                magazine_capacity: 0,
                supports_chamber_round: false,
                heat_driven: true,
                default_fire_mode: VoyagerFireMode::Auto,
                supported_fire_modes: vec![VoyagerFireMode::Auto, VoyagerFireMode::Safe],
                burst_count: 1,
                tactical_reload_s: 0.0,
                empty_reload_s: 0.0,
                muzzle_speed_mps: 200.0,
                base_damage: 15.0,
                penetration_energy: 620.0,
                pellets_per_shot: 1,
                base_hip_spread_deg: 1.4,
                base_ads_spread_deg: 0.55,
                bloom_per_shot_deg: 0.12,
                bloom_decay_deg_per_s: 3.6,
                max_bloom_deg: 2.8,
                deflection_rate: 0.5,
                drag_k: 0.00036,
                gravity_scale: 1.0,
                projectile_radius_m: 0.07,
                max_lifetime_s: 4.0,
                vulnerable_damage_multiplier: 4.0,
                critical_hit_rate: 0.7133,
                splash_radius_m: 0.0,
                radial_force_radius_m: 0.0608,
                radial_impulse: 1000.0,
                damage_kind: VoyagerDamageKind::Bullet,
                spawn_kind: VoyagerProjectileSpawnKind::Default,
                beam_dps: 0.0,
                beam_range_m: 0.0,
                chain_zap_max_jumps: 0,
                chain_zap_radius_m: 0.0,
                chain_zap_falloff: 0.0,
                flame_cone_half_angle_deg: 0.0,
                flame_range_m: 0.0,
                flame_dot_dps: 0.0,
                flame_dot_duration_s: 0.0,
                recoil_pattern_deg: vec![[0.08, 0.30], [-0.08, 0.32]],
                recoil_pitch_limit_deg: 4.0,
                recoil_recovery_stiffness: 145.0,
                recoil_recovery_damping: 22.0,
                ads_recoil_scale: 0.65,
                heat_per_shot: 0.035,
                heat_cool_per_s: 0.25,
                default_optic: VoyagerOpticSpec::IronSights,
                crosshair: VoyagerCrosshairKind::MountedGun,
                scope_overlay: VoyagerScopeOverlayKind::None,
                has_holo_sight: false,
                has_scope: false,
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
        let ads_dur = (self.optic.profile().ads_time_s
            / input.stance_modifiers.ads_speed_multiplier.max(0.25))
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
            if self.fire_mode == VoyagerFireMode::Burst
                && trigger_rising
                && self.burst_rounds_remaining == 0
            {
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
        self.recoil_angles_deg.y = self.recoil_angles_deg.y.clamp(
            -self.spec.recoil_pitch_limit_deg,
            self.spec.recoil_pitch_limit_deg,
        );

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
        if self.spec.heat_driven || self.reserve_ammo == 0 {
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
        if self.spec.heat_driven {
            return true;
        }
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

    /// Applies persistent `DA_TuneUp*` tier upgrades (`0..=4` per stat) to this controller.
    pub fn apply_tune_up(&mut self, levels: VoyagerWeaponTuneUpLevels) {
        self.spec = self.spec.archetype.spec().with_tune_up(levels);
        self.mag_rounds = self.mag_rounds.min(self.spec.magazine_capacity);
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

/// Per-projectile Voyager metadata tracked deterministically by [`VoyagerBallisticSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerProjectileMeta {
    pub archetype: VoyagerWeaponArchetype,
    pub vulnerable_damage_multiplier: f32,
    pub critical_hit_rate: f32,
    pub projectile_radius_m: f32,
    pub splash_radius_m: f32,
    pub radial_force_radius_m: f32,
    pub radial_impulse: f32,
    pub damage_kind: VoyagerDamageKind,
    pub chain_zap_max_jumps: u8,
    pub chain_zap_radius_m: f32,
    pub chain_zap_falloff: f32,
    pub flame_dot_dps: f32,
    pub flame_dot_duration_s: f32,
}

impl Default for VoyagerProjectileMeta {
    fn default() -> Self {
        Self {
            archetype: VoyagerWeaponArchetype::Carbine,
            vulnerable_damage_multiplier: 4.0,
            critical_hit_rate: 0.5,
            projectile_radius_m: 0.07,
            splash_radius_m: 0.0,
            radial_force_radius_m: 0.0608,
            radial_impulse: 1000.0,
            damage_kind: VoyagerDamageKind::Bullet,
            chain_zap_max_jumps: 0,
            chain_zap_radius_m: 0.0,
            chain_zap_falloff: 0.0,
            flame_dot_dps: 0.0,
            flame_dot_duration_s: 0.0,
        }
    }
}

impl VoyagerProjectileMeta {
    /// Extracts projectile resolution metadata from a [`VoyagerWeaponSpec`].
    #[must_use]
    pub const fn from_spec(spec: &VoyagerWeaponSpec) -> Self {
        Self {
            archetype: spec.archetype,
            vulnerable_damage_multiplier: spec.vulnerable_damage_multiplier,
            critical_hit_rate: spec.critical_hit_rate,
            projectile_radius_m: spec.projectile_radius_m,
            splash_radius_m: spec.splash_radius_m,
            radial_force_radius_m: spec.radial_force_radius_m,
            radial_impulse: spec.radial_impulse,
            damage_kind: spec.damage_kind,
            chain_zap_max_jumps: spec.chain_zap_max_jumps,
            chain_zap_radius_m: spec.chain_zap_radius_m,
            chain_zap_falloff: spec.chain_zap_falloff,
            flame_dot_dps: spec.flame_dot_dps,
            flame_dot_duration_s: spec.flame_dot_duration_s,
        }
    }
}

/// Parameters for a deterministic radial explosion or shockwave.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerRadialBlastSpec {
    pub damage_kind: VoyagerDamageKind,
    pub base_damage: f32,
    pub inner_radius_m: f32,
    pub damage_radius_m: f32,
    pub force_radius_m: f32,
    pub impulse_strength: f32,
    pub upward_impulse: f32,
}

/// Per-target effect from a radial blast or shockwave.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerRadialHit {
    pub target_id: u64,
    pub distance_m: f32,
    pub damage: f32,
    pub killed: bool,
    #[serde(with = "crate::serde_vec3")]
    pub impulse: Vec3,
}

/// Summary of a radial blast / rocket / grenade / slam shockwave evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerRadialBlastReport {
    #[serde(with = "crate::serde_vec3")]
    pub origin: Vec3,
    pub damage_kind: VoyagerDamageKind,
    pub damage_radius_m: f32,
    pub force_radius_m: f32,
    pub hits: Vec<VoyagerRadialHit>,
}

/// Evaluates radial splash damage and knockback impulse against `targets`.
#[must_use]
pub fn resolve_radial_blast(
    spec: VoyagerRadialBlastSpec,
    origin: Vec3,
    excluded_entity: Option<u64>,
    targets: &mut [BallisticTarget],
) -> VoyagerRadialBlastReport {
    let mut hits = Vec::new();
    let max_reach = spec.damage_radius_m.max(spec.force_radius_m);
    for tgt in targets.iter_mut() {
        if Some(tgt.entity_id) == excluded_entity || tgt.health <= 0.0 {
            continue;
        }
        let delta = tgt.center - origin;
        let dist = delta.length();
        if dist > max_reach {
            continue;
        }
        let damage = if dist <= spec.damage_radius_m && spec.damage_radius_m > 0.0 {
            let scale = if dist <= spec.inner_radius_m {
                1.0
            } else {
                let span = (spec.damage_radius_m - spec.inner_radius_m).max(1e-4);
                let frac = ((dist - spec.inner_radius_m) / span).clamp(0.0, 1.0);
                1.0 - 0.75 * frac
            };
            let dmg = spec.base_damage * scale;
            tgt.health = (tgt.health - dmg).max(0.0);
            dmg
        } else {
            0.0
        };
        let impulse = if dist <= spec.force_radius_m && spec.force_radius_m > 0.0 {
            let radial_dir = if dist > 1e-4 { delta / dist } else { Vec3::Y };
            let falloff = (1.0 - (dist / spec.force_radius_m) * 0.65).clamp(0.2, 1.0);
            radial_dir * (spec.impulse_strength * falloff)
                + Vec3::Y * (spec.upward_impulse * falloff)
        } else {
            Vec3::ZERO
        };
        hits.push(VoyagerRadialHit {
            target_id: tgt.entity_id,
            distance_m: dist,
            damage,
            killed: tgt.health <= 0.0,
            impulse,
        });
    }
    VoyagerRadialBlastReport {
        origin,
        damage_kind: spec.damage_kind,
        damage_radius_m: spec.damage_radius_m,
        force_radius_m: spec.force_radius_m,
        hits,
    }
}

/// Chain-zap electrical arc emitted by [`VoyagerWeaponArchetype::ElectricGun`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerChainZapArc {
    pub hop: u8,
    pub source_target_id: u64,
    pub target_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub from_pos: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub to_pos: Vec3,
    pub damage: f32,
    pub killed: bool,
}

/// Result of a continuous `BP_ElectricBeamVolume` + chain-zap evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerElectricBeamReport {
    #[serde(with = "crate::serde_vec3")]
    pub beam_start: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub beam_end: Vec3,
    pub blocked_by_barrier: bool,
    pub blocked_by_obstacle: bool,
    pub primary_hit: Option<VoyagerHitConfirmation>,
    pub chain_arcs: Vec<VoyagerChainZapArc>,
}

/// Active flame DoT stack on a target (`BP_DamageTypeFlame`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerBurnState {
    pub target_id: u64,
    pub remaining_s: f32,
    pub dps: f32,
    pub stacks: u8,
}

/// Discrete burn DoT tick applied during [`VoyagerBallisticSolver::step_burn_dots`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerBurnTick {
    pub target_id: u64,
    pub damage: f32,
    pub remaining_health: f32,
    pub killed: bool,
}

/// Burn application emitted when a flame projectile or cone hits a target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerBurnApplication {
    pub target_id: u64,
    pub dps: f32,
    pub duration_s: f32,
    pub stacks: u8,
}

/// Output from [`VoyagerBallisticSolver::step_flame_cone`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerFlameConeReport {
    pub direct_hits: Vec<VoyagerHitConfirmation>,
    pub burn_applications: Vec<VoyagerBurnApplication>,
}

/// Barrier projectile interception event emitted during [`VoyagerBallisticSolver::step_voyager_projectile`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerBarrierAbsorption {
    pub barrier_id: u64,
    pub barrier_owner_id: u64,
    pub projectile_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub point: Vec3,
    pub absorbed_damage: f32,
}

/// Full combat outcome returned by [`VoyagerBallisticSolver::step_voyager_projectile`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VoyagerBallisticOutcome {
    pub events: Vec<BallisticEvent>,
    pub hit_confirmations: Vec<VoyagerHitConfirmation>,
    pub radial_blasts: Vec<VoyagerRadialBlastReport>,
    pub chain_zaps: Vec<VoyagerChainZapArc>,
    pub barrier_absorptions: Vec<VoyagerBarrierAbsorption>,
    pub burn_applications: Vec<VoyagerBurnApplication>,
}

/// Fixed power-of-two capacity of the direct-mapped compatibility lookup cache on
/// [`VoyagerBallisticSolver`]. Live combat resolution reads inline [`Projectile::voyager_meta`];
/// this bounded ring preserves O(1) [`VoyagerBallisticSolver::projectile_meta`] lookup for
/// downstream callers without unbounded heap growth.
const RECENT_META_CAP: usize = 2048;

/// Deterministic ballistic solver for Voyager FPS.
///
/// Wraps `foreplay-fps`'s [`BallisticSolver`] for parabolic gravity, quadratic air drag,
/// multi-material surface penetration energy loss, oblique ricochet thresholds,
/// weakspot vulnerability multipliers (`20x` HMG), explosive splash + impulse (`Launcher`),
/// electrical beam + chain zap (`ElectricGun`), flame cone DoT (`FlameThrower`),
/// barrier interception (`EnergyBarrier`), and lag-compensated hit confirmation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoyagerBallisticSolver {
    pub inner: BallisticSolver,
    pub next_projectile_id: u64,
    #[serde(skip)]
    recent_meta: Vec<Option<(u64, VoyagerProjectileMeta)>>,
}

impl PartialEq for VoyagerBallisticSolver {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner && self.next_projectile_id == other.next_projectile_id
    }
}

impl Default for VoyagerBallisticSolver {
    fn default() -> Self {
        Self {
            inner: BallisticSolver::default(),
            next_projectile_id: 1,
            recent_meta: Vec::new(),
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
            recent_meta: Vec::new(),
        }
    }

    /// Returns Voyager metadata for a recently spawned `projectile_id` in O(1) from a strictly
    /// bounded direct-mapped ring cache (`RECENT_META_CAP` slots). Primary combat code should
    /// read [`Projectile::voyager_meta`] / [`Self::projectile_meta_of`] directly.
    #[must_use]
    pub fn projectile_meta(&self, projectile_id: u64) -> Option<VoyagerProjectileMeta> {
        let slot = self
            .recent_meta
            .get((projectile_id as usize) & (RECENT_META_CAP - 1))
            .copied()
            .flatten()?;
        if slot.0 == projectile_id {
            Some(slot.1)
        } else {
            None
        }
    }

    /// Returns inline Voyager metadata stored directly on `proj`.
    #[must_use]
    pub const fn projectile_meta_of(proj: &Projectile) -> Option<VoyagerProjectileMeta> {
        proj.voyager_meta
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
        let meta = VoyagerProjectileMeta::from_spec(spec);
        if self.recent_meta.is_empty() {
            self.recent_meta = vec![None; RECENT_META_CAP];
        }

        let mut out = Vec::with_capacity(usize::from(pellets));
        for pellet_idx in 0..pellets {
            let dir = if pellets == 1 {
                forward
            } else {
                // Deterministic golden-angle Vogel disc inside the spread cone.
                let frac = (f32::from(pellet_idx) + 0.5) / f32::from(pellets);
                let r = frac.sqrt() * spread_rad;
                let theta = (f32::from(pellet_idx) * GOLDEN_ANGLE_RAD
                    + (shot_sequence as f32) * 0.73)
                    % TAU;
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
            proj.max_lifetime = spec.max_lifetime_s;
            if spec.splash_radius_m > 0.0
                || matches!(
                    spec.damage_kind,
                    VoyagerDamageKind::Flame
                        | VoyagerDamageKind::Plasma
                        | VoyagerDamageKind::Electrical
                )
            {
                proj.ricochets_remaining = 0;
            }
            proj.voyager_meta = Some(meta);
            self.recent_meta[(id as usize) & (RECENT_META_CAP - 1)] = Some((id, meta));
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

    /// Advances a projectile by one `120 Hz` tick with full Voyager combat semantics:
    /// barrier absorption, `20x` armor vulnerability multipliers, `Launcher` splash + impulse,
    /// `ElectricGun` chain zap, and `FlameThrower` DoT application.
    pub fn step_voyager_projectile_120hz(
        &mut self,
        tick: u64,
        proj: &mut Projectile,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
        barriers: &mut [VoyagerEnergyBarrier],
        burns: Option<&mut Vec<VoyagerBurnState>>,
    ) -> VoyagerBallisticOutcome {
        self.step_voyager_projectile(tick, proj, VOYAGER_DT, obstacles, targets, barriers, burns)
    }

    /// Advances a projectile by `dt` seconds with full Voyager combat semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn step_voyager_projectile(
        &mut self,
        tick: u64,
        proj: &mut Projectile,
        dt: f32,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
        barriers: &mut [VoyagerEnergyBarrier],
        mut burns: Option<&mut Vec<VoyagerBurnState>>,
    ) -> VoyagerBallisticOutcome {
        let mut outcome = VoyagerBallisticOutcome::default();
        let dt = safe_dt(dt, 10.0);
        if !proj.alive || dt <= 0.0 {
            return outcome;
        }

        let meta = proj.voyager_meta.unwrap_or_default();
        let start = sanitize_vec3(proj.position, Vec3::ZERO);
        let owner_id = proj.owner_id;

        let step = self.inner.step_projectile_internal_with_barriers(
            tick,
            proj,
            dt,
            obstacles,
            targets,
            |seg_origin, seg_dir, seg_len| {
                let mut closest_barrier: Option<(f32, usize, Vec3)> = None;
                let mut best_len = seg_len;
                for (idx, bar) in barriers.iter().enumerate() {
                    if !bar.is_blocking(owner_id) {
                        continue;
                    }
                    if let Some((t, pt)) =
                        intersect_segment_barrier_t(seg_origin, seg_dir, best_len, bar)
                        && closest_barrier.is_none_or(|(best_t, _, _)| t < best_t)
                    {
                        best_len = t;
                        closest_barrier = Some((t, idx, pt));
                    }
                }
                closest_barrier
            },
        );

        if let Some((bar_idx, bar_pt)) = step.blocked_by_barrier {
            let absorbed = proj.current_base_damage();
            proj.position = bar_pt;
            proj.velocity = Vec3::ZERO;
            proj.alive = false;
            let bar = &mut barriers[bar_idx];
            bar.record_absorption(absorbed);
            outcome.barrier_absorptions.push(VoyagerBarrierAbsorption {
                barrier_id: bar.barrier_id,
                barrier_owner_id: bar.owner_id,
                projectile_id: proj.id,
                point: bar_pt,
                absorbed_damage: absorbed,
            });
            outcome.events = step.events;
            return outcome;
        }

        let mut detonated_at: Option<Vec3> = None;
        let mut corrected_events = Vec::with_capacity(step.events.len());
        for mut ev in step.events {
            match &mut ev {
                BallisticEvent::TargetHit {
                    target_id,
                    hit_zone,
                    surface,
                    point,
                    damage,
                    killed,
                    feedback,
                } => {
                    if meta.splash_radius_m > 0.0 {
                        // Explosive rockets apply unified AoE splash rather than double-counting direct + splash.
                        if let Some((tgt_idx, pre_health)) = step.hit_target {
                            targets[tgt_idx].health = pre_health;
                        }
                        detonated_at = Some(*point);
                    } else {
                        if *hit_zone == HitZone::Vulnerable
                            && (meta.vulnerable_damage_multiplier
                                - HitZone::Vulnerable.damage_multiplier())
                            .abs()
                                > 1e-4
                            && let Some((tgt_idx, pre_health)) = step.hit_target
                            && let Some(tgt) = targets.get_mut(tgt_idx)
                            && tgt.entity_id == *target_id
                            && tgt.hit_zone == *hit_zone
                        {
                            let base_dmg = *damage / HitZone::Vulnerable.damage_multiplier();
                            let scaled = base_dmg * meta.vulnerable_damage_multiplier;
                            tgt.health = (pre_health - scaled).max(0.0);
                            *damage = scaled;
                            *killed = tgt.health <= 0.0;
                            feedback.damage = scaled;
                            feedback.kind = if *killed {
                                HitFeedbackKind::Kill
                            } else {
                                HitFeedbackKind::Critical
                            };
                        }
                        outcome.hit_confirmations.push(VoyagerHitConfirmation {
                            shooter_id: proj.owner_id,
                            confirmed_tick: tick,
                            target_id: *target_id,
                            hit_zone: *hit_zone,
                            surface: *surface,
                            damage: *damage,
                            distance_m: (*point - start).length(),
                            world_point: *point,
                            feedback: feedback.clone(),
                        });

                        if meta.chain_zap_max_jumps > 0 {
                            let arcs = propagate_chain_zap(
                                *target_id,
                                *point,
                                *damage,
                                proj.owner_id,
                                meta.chain_zap_max_jumps,
                                meta.chain_zap_radius_m,
                                meta.chain_zap_falloff,
                                obstacles,
                                barriers,
                                targets,
                            );
                            outcome.chain_zaps.extend(arcs);
                        }

                        if meta.flame_dot_dps > 0.0 && meta.flame_dot_duration_s > 0.0 {
                            let stacks = if let Some(burn_vec) = burns.as_deref_mut() {
                                apply_burn_stack(
                                    burn_vec,
                                    *target_id,
                                    meta.flame_dot_dps,
                                    meta.flame_dot_duration_s,
                                )
                            } else {
                                1
                            };
                            outcome.burn_applications.push(VoyagerBurnApplication {
                                target_id: *target_id,
                                dps: meta.flame_dot_dps,
                                duration_s: meta.flame_dot_duration_s,
                                stacks,
                            });
                        }
                    }
                }
                BallisticEvent::Stopped { point, .. } if meta.splash_radius_m > 0.0 => {
                    detonated_at = Some(*point);
                }
                _ => {}
            }
            corrected_events.push(ev);
        }

        // Ground-plane impact trigger for explosive rockets if still alive and dipping below y=0.
        if detonated_at.is_none()
            && meta.splash_radius_m > 0.0
            && start.y > 0.0
            && proj.position.y <= 0.0
        {
            let frac = (start.y / (start.y - proj.position.y).max(1e-5)).clamp(0.0, 1.0);
            let ground_pt = start.lerp(proj.position, frac);
            proj.position = ground_pt;
            proj.velocity = Vec3::ZERO;
            proj.alive = false;
            detonated_at = Some(ground_pt);
        }

        if let Some(blast_origin) = detonated_at {
            let blast_spec = VoyagerRadialBlastSpec {
                damage_kind: meta.damage_kind,
                base_damage: proj.base_damage,
                inner_radius_m: 1.5,
                damage_radius_m: meta.splash_radius_m,
                force_radius_m: meta.radial_force_radius_m,
                impulse_strength: meta.radial_impulse,
                upward_impulse: 0.0,
            };
            let report =
                resolve_radial_blast(blast_spec, blast_origin, Some(proj.owner_id), targets);
            for hit in &report.hits {
                if hit.damage > 0.0 {
                    outcome.hit_confirmations.push(VoyagerHitConfirmation {
                        shooter_id: proj.owner_id,
                        confirmed_tick: tick,
                        target_id: hit.target_id,
                        hit_zone: HitZone::Torso,
                        surface: SurfaceMaterial::Flesh,
                        damage: hit.damage,
                        distance_m: hit.distance_m,
                        world_point: blast_origin,
                        feedback: HitFeedbackEvent {
                            tick,
                            kind: if hit.killed {
                                HitFeedbackKind::Kill
                            } else {
                                HitFeedbackKind::Critical
                            },
                            target_id: Some(hit.target_id),
                            hit_zone: Some(HitZone::Torso),
                            surface: SurfaceMaterial::Flesh,
                            damage: hit.damage,
                            world_point: blast_origin,
                        },
                    });
                }
            }
            outcome.radial_blasts.push(report);
        }

        outcome.events = corrected_events;
        outcome
    }

    /// Evaluates `BP_ElectricBeamVolume` continuous beam trace plus multi-hop chain zap.
    #[allow(clippy::too_many_arguments)]
    pub fn fire_electric_beam_and_chain_zap(
        &self,
        tick: u64,
        origin: VoyagerShotOrigin,
        spec: &VoyagerWeaponSpec,
        dt: f32,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
        barriers: &[VoyagerEnergyBarrier],
    ) -> VoyagerElectricBeamReport {
        let dir = origin.aim_direction.normalize_or_zero();
        let dir = if dir.length_squared() > 1e-6 {
            dir
        } else {
            Vec3::Z
        };
        let max_range = spec.beam_range_m.max(1.0);

        let mut closest_obs: Option<(f32, Vec3)> = None;
        for obs in obstacles {
            if let Some((t, pt)) =
                intersect_segment_disc_t(origin.muzzle_position, dir, max_range, obs)
                && closest_obs.is_none_or(|(best, _)| t < best)
            {
                closest_obs = Some((t, pt));
            }
        }
        let mut closest_bar: Option<(f32, Vec3)> = None;
        for bar in barriers {
            if !bar.is_blocking(origin.shooter_id) {
                continue;
            }
            if let Some((t, pt)) =
                intersect_segment_barrier_t(origin.muzzle_position, dir, max_range, bar)
                && closest_bar.is_none_or(|(best, _)| t < best)
            {
                closest_bar = Some((t, pt));
            }
        }
        let mut closest_tgt: Option<(f32, usize, Vec3)> = None;
        for (idx, tgt) in targets.iter().enumerate() {
            if tgt.entity_id == origin.shooter_id || tgt.health <= 0.0 {
                continue;
            }
            if let Some((t, pt)) = intersect_segment_sphere_t(
                origin.muzzle_position,
                dir,
                max_range,
                tgt.center,
                tgt.radius,
            ) && closest_tgt.is_none_or(|(best, _, _)| t < best)
            {
                closest_tgt = Some((t, idx, pt));
            }
        }

        let obs_t = closest_obs.map_or(f32::INFINITY, |(t, _)| t);
        let tgt_t = closest_tgt.map_or(f32::INFINITY, |(t, _, _)| t);

        if let Some((bar_t, pt)) = closest_bar
            && bar_t <= obs_t
            && bar_t <= tgt_t
            && bar_t.is_finite()
        {
            return VoyagerElectricBeamReport {
                beam_start: origin.muzzle_position,
                beam_end: pt,
                blocked_by_barrier: true,
                blocked_by_obstacle: false,
                primary_hit: None,
                chain_arcs: Vec::new(),
            };
        }
        if let Some((obs_t, pt)) = closest_obs
            && obs_t <= tgt_t
            && obs_t.is_finite()
        {
            return VoyagerElectricBeamReport {
                beam_start: origin.muzzle_position,
                beam_end: pt,
                blocked_by_barrier: false,
                blocked_by_obstacle: true,
                primary_hit: None,
                chain_arcs: Vec::new(),
            };
        }
        if let Some((dist, tgt_idx, pt)) = closest_tgt {
            let base_tick_dmg = if dt > 0.0 && spec.beam_dps > 0.0 {
                spec.beam_dps * dt
            } else {
                spec.base_damage
            };
            let (target_id, hit_zone, surface, damage, killed) = {
                let tgt = &mut targets[tgt_idx];
                let zone_mult = if tgt.hit_zone == HitZone::Vulnerable {
                    spec.vulnerable_damage_multiplier
                } else {
                    tgt.hit_zone.damage_multiplier()
                };
                let dmg = base_tick_dmg * zone_mult;
                tgt.health = (tgt.health - dmg).max(0.0);
                (
                    tgt.entity_id,
                    tgt.hit_zone,
                    tgt.surface,
                    dmg,
                    tgt.health <= 0.0,
                )
            };
            let feedback = HitFeedbackEvent {
                tick,
                kind: if killed {
                    HitFeedbackKind::Kill
                } else if hit_zone.is_critical() {
                    HitFeedbackKind::Critical
                } else {
                    HitFeedbackKind::Normal
                },
                target_id: Some(target_id),
                hit_zone: Some(hit_zone),
                surface,
                damage,
                world_point: pt,
            };
            let chain_arcs = propagate_chain_zap(
                target_id,
                pt,
                damage,
                origin.shooter_id,
                spec.chain_zap_max_jumps,
                spec.chain_zap_radius_m,
                spec.chain_zap_falloff,
                obstacles,
                barriers,
                targets,
            );
            return VoyagerElectricBeamReport {
                beam_start: origin.muzzle_position,
                beam_end: pt,
                blocked_by_barrier: false,
                blocked_by_obstacle: false,
                primary_hit: Some(VoyagerHitConfirmation {
                    shooter_id: origin.shooter_id,
                    confirmed_tick: tick,
                    target_id,
                    hit_zone,
                    surface,
                    damage,
                    distance_m: dist,
                    world_point: pt,
                    feedback,
                }),
                chain_arcs,
            };
        }

        VoyagerElectricBeamReport {
            beam_start: origin.muzzle_position,
            beam_end: origin.muzzle_position + dir * max_range,
            blocked_by_barrier: false,
            blocked_by_obstacle: false,
            primary_hit: None,
            chain_arcs: Vec::new(),
        }
    }

    /// Evaluates `BP_FlameThrower` cone AoE damage and applies/refreshes [`VoyagerBurnState`] DoTs.
    #[allow(clippy::too_many_arguments)]
    pub fn step_flame_cone(
        &self,
        tick: u64,
        origin: VoyagerShotOrigin,
        spec: &VoyagerWeaponSpec,
        dt: f32,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
        barriers: &[VoyagerEnergyBarrier],
        burns: &mut Vec<VoyagerBurnState>,
    ) -> VoyagerFlameConeReport {
        let mut report = VoyagerFlameConeReport {
            direct_hits: Vec::new(),
            burn_applications: Vec::new(),
        };
        let dir = origin.aim_direction.normalize_or_zero();
        let dir = if dir.length_squared() > 1e-6 {
            dir
        } else {
            Vec3::Z
        };
        let range = spec.flame_range_m.max(0.5);
        let cos_cone = spec.flame_cone_half_angle_deg.to_radians().cos();
        let shot_rate_hz = (spec.rpm / 60.0).max(1.0);
        let direct_dmg_scale = if dt > 0.0 {
            (dt * shot_rate_hz).min(1.0)
        } else {
            1.0
        };

        for tgt in targets.iter_mut() {
            if tgt.entity_id == origin.shooter_id || tgt.health <= 0.0 {
                continue;
            }
            let to_tgt = tgt.center - origin.muzzle_position;
            let dist = to_tgt.length();
            if dist > range || dist <= 1e-5 {
                continue;
            }
            let to_dir = to_tgt / dist;
            if to_dir.dot(dir) < cos_cone {
                continue;
            }
            if is_ray_occluded(
                origin.muzzle_position,
                to_dir,
                dist,
                origin.shooter_id,
                obstacles,
                barriers,
            ) {
                continue;
            }

            let dist_falloff = (1.0 - 0.45 * (dist / range)).clamp(0.45, 1.0);
            let dmg = spec.base_damage * direct_dmg_scale * dist_falloff;
            tgt.health = (tgt.health - dmg).max(0.0);
            let killed = tgt.health <= 0.0;
            report.direct_hits.push(VoyagerHitConfirmation {
                shooter_id: origin.shooter_id,
                confirmed_tick: tick,
                target_id: tgt.entity_id,
                hit_zone: tgt.hit_zone,
                surface: tgt.surface,
                damage: dmg,
                distance_m: dist,
                world_point: tgt.center,
                feedback: HitFeedbackEvent {
                    tick,
                    kind: if killed {
                        HitFeedbackKind::Kill
                    } else {
                        HitFeedbackKind::Normal
                    },
                    target_id: Some(tgt.entity_id),
                    hit_zone: Some(tgt.hit_zone),
                    surface: tgt.surface,
                    damage: dmg,
                    world_point: tgt.center,
                },
            });

            if spec.flame_dot_dps > 0.0 && spec.flame_dot_duration_s > 0.0 {
                let stacks = apply_burn_stack(
                    burns,
                    tgt.entity_id,
                    spec.flame_dot_dps,
                    spec.flame_dot_duration_s,
                );
                report.burn_applications.push(VoyagerBurnApplication {
                    target_id: tgt.entity_id,
                    dps: spec.flame_dot_dps,
                    duration_s: spec.flame_dot_duration_s,
                    stacks,
                });
            }
        }
        report
    }

    /// Advances active flame burn DoTs by `dt` seconds and damages matching targets.
    pub fn step_burn_dots(
        dt: f32,
        burns: &mut Vec<VoyagerBurnState>,
        targets: &mut [BallisticTarget],
    ) -> Vec<VoyagerBurnTick> {
        let mut ticks = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return ticks;
        }
        let dt = dt.min(0.1);
        for burn in burns.iter_mut() {
            if burn.remaining_s <= 0.0 {
                continue;
            }
            let step_dt = dt.min(burn.remaining_s);
            burn.remaining_s = (burn.remaining_s - step_dt).max(0.0);
            if let Some(tgt) = targets.iter_mut().find(|t| t.entity_id == burn.target_id)
                && tgt.health > 0.0
            {
                let stack_mult = 1.0 + 0.35 * f32::from(burn.stacks.saturating_sub(1));
                let dmg = burn.dps * stack_mult * step_dt;
                tgt.health = (tgt.health - dmg).max(0.0);
                ticks.push(VoyagerBurnTick {
                    target_id: tgt.entity_id,
                    damage: dmg,
                    remaining_health: tgt.health,
                    killed: tgt.health <= 0.0,
                });
            }
        }
        burns.retain(|b| b.remaining_s > 0.0);
        ticks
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

/// Upgradeable weapon tune-up category mirroring UE `E_WeaponTuneUpType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerTuneUpStat {
    Power,
    AmmoCapacity,
    RateOfFire,
    Precision,
}

/// Per-weapon 4-tier upgrade state mirroring `AC_WeaponTuneUpComp` & `DA_TuneUp*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoyagerWeaponTuneUpLevels {
    pub power_tier: u8,
    pub ammo_capacity_tier: u8,
    pub rate_of_fire_tier: u8,
    pub precision_tier: u8,
}

impl VoyagerWeaponTuneUpLevels {
    /// Max upgrade tier (`4` tiers per stat across Voyager `DA_TuneUp*`).
    pub const MAX_TIER: u8 = 4;
}

impl VoyagerWeaponSpec {
    /// Returns a tuned copy of this spec with `DA_TuneUp*` tier multipliers applied.
    #[must_use]
    pub fn with_tune_up(mut self, levels: VoyagerWeaponTuneUpLevels) -> Self {
        let p = f32::from(levels.power_tier.min(VoyagerWeaponTuneUpLevels::MAX_TIER));
        let a = f32::from(
            levels
                .ammo_capacity_tier
                .min(VoyagerWeaponTuneUpLevels::MAX_TIER),
        );
        let r = f32::from(
            levels
                .rate_of_fire_tier
                .min(VoyagerWeaponTuneUpLevels::MAX_TIER),
        );
        let pr = f32::from(
            levels
                .precision_tier
                .min(VoyagerWeaponTuneUpLevels::MAX_TIER),
        );

        self.base_damage *= 1.0 + 0.12 * p;
        self.beam_dps *= 1.0 + 0.12 * p;
        if self.magazine_capacity > 0 && levels.ammo_capacity_tier > 0 {
            let bonus = (f32::from(self.magazine_capacity) * 0.15 * a).ceil() as u16;
            self.magazine_capacity = self
                .magazine_capacity
                .saturating_add(bonus.max(u16::from(levels.ammo_capacity_tier)));
        }
        self.rpm *= 1.0 + 0.08 * r;
        let prec_scale = (1.0 - 0.10 * pr).clamp(0.4, 1.0);
        self.base_hip_spread_deg *= prec_scale;
        self.base_ads_spread_deg *= prec_scale;
        self.bloom_per_shot_deg *= prec_scale;
        self
    }
}

/// Emplaced / mounted heavy turret controller mirroring `BP_MountedGunParent` & `BP_MountedGun`.
///
/// Enforces UE's `MinRotationYaw = -80°`, `MaxRotationYaw = +80°` traverse clamp,
/// heat-driven firing (`Cool` / `Warm` / `Overheated`), and operator mount/dismount state.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerMountedGun {
    pub spec: VoyagerWeaponSpec,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub base_forward: Vec3,
    pub muzzle_forward_offset_m: f32,
    pub muzzle_height_offset_m: f32,
    pub min_yaw_deg: f32,
    pub max_yaw_deg: f32,
    pub min_pitch_deg: f32,
    pub max_pitch_deg: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub max_slew_deg_per_s: f32,
    pub operator_id: Option<u64>,
    pub heat: f32,
    pub heat_status: HeatStatus,
    pub fire_cooldown_s: f32,
    pub spread_bloom_deg: f32,
    pub shot_sequence: u32,
}

impl Default for VoyagerMountedGun {
    fn default() -> Self {
        Self::new(Vec3::ZERO, Vec3::Z)
    }
}

/// Per-tick control input for [`VoyagerMountedGun::tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VoyagerMountedGunInput {
    /// Operator actor requesting mount (`Some(id)`) or `None` when unmanned.
    pub operator_id: Option<u64>,
    /// Desired local turret yaw offset in degrees relative to `base_forward`.
    pub desired_yaw_deg: f32,
    /// Desired pitch angle in degrees (`+` = upward).
    pub desired_pitch_deg: f32,
    pub trigger_held: bool,
    pub ads_held: bool,
}

/// Discrete events emitted by [`VoyagerMountedGun`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum VoyagerMountedGunEvent {
    Mounted {
        operator_id: u64,
    },
    Dismounted {
        operator_id: u64,
    },
    Fired {
        shot_origin: VoyagerShotOrigin,
        shot_sequence: u32,
        spread_deg: f32,
        heat: f32,
    },
    HeatStatusChanged {
        status: HeatStatus,
    },
    Overheated,
}

impl VoyagerMountedGun {
    /// UE `BP_MountedGunParent` minimum yaw angle (`-80.0°`).
    pub const DEFAULT_MIN_YAW_DEG: f32 = -80.0;
    /// UE `BP_MountedGunParent` maximum yaw angle (`+80.0°`).
    pub const DEFAULT_MAX_YAW_DEG: f32 = 80.0;

    /// Constructs a mounted turret at `position` facing `base_forward` with `±80°` yaw limits.
    #[must_use]
    pub fn new(position: Vec3, base_forward: Vec3) -> Self {
        let mut fwd = Vec3::new(base_forward.x, 0.0, base_forward.z).normalize_or_zero();
        if fwd.length_squared() < 1e-6 {
            fwd = Vec3::Z;
        }
        Self {
            spec: VoyagerWeaponArchetype::MountedGun.spec(),
            position,
            base_forward: fwd,
            muzzle_forward_offset_m: 1.15,
            muzzle_height_offset_m: 1.25,
            min_yaw_deg: Self::DEFAULT_MIN_YAW_DEG,
            max_yaw_deg: Self::DEFAULT_MAX_YAW_DEG,
            min_pitch_deg: -35.0,
            max_pitch_deg: 45.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            max_slew_deg_per_s: 240.0,
            operator_id: None,
            heat: 0.0,
            heat_status: HeatStatus::Cool,
            fire_cooldown_s: 0.0,
            spread_bloom_deg: 0.0,
            shot_sequence: 0,
        }
    }

    /// World-space normalized turret aim direction from clamped `yaw_deg` & `pitch_deg`.
    #[must_use]
    pub fn aim_direction(&self) -> Vec3 {
        let yaw = self.yaw_deg.to_radians();
        let pitch = self.pitch_deg.to_radians();
        let (sy, cy) = yaw.sin_cos();
        let right_base = self.base_forward.cross(Vec3::Y).normalize_or_zero();
        let horiz = (self.base_forward * cy + right_base * sy).normalize_or_zero();
        let (sp, cp) = pitch.sin_cos();
        (horiz * cp + Vec3::Y * sp).normalize_or_zero()
    }

    /// World-space muzzle position along current turret orientation.
    #[must_use]
    pub fn muzzle_position(&self) -> Vec3 {
        self.position
            + Vec3::new(0.0, self.muzzle_height_offset_m, 0.0)
            + self.aim_direction() * self.muzzle_forward_offset_m
    }

    /// Advances the mounted turret by one canonical `120 Hz` tick.
    pub fn tick_120hz(
        &mut self,
        tick: u64,
        input: VoyagerMountedGunInput,
    ) -> Vec<VoyagerMountedGunEvent> {
        self.tick(tick, VOYAGER_DT, input)
    }

    /// Advances mounted turret yaw/pitch clamping, heat state, and gunfire by `dt` seconds.
    pub fn tick(
        &mut self,
        tick: u64,
        dt: f32,
        input: VoyagerMountedGunInput,
    ) -> Vec<VoyagerMountedGunEvent> {
        let mut events = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return events;
        }
        let dt = dt.min(0.1);

        if input.operator_id != self.operator_id {
            if let Some(prev) = self.operator_id {
                events.push(VoyagerMountedGunEvent::Dismounted { operator_id: prev });
            }
            self.operator_id = input.operator_id;
            if let Some(next) = self.operator_id {
                events.push(VoyagerMountedGunEvent::Mounted { operator_id: next });
            }
        }

        // Clamp desired turret rotation strictly inside [min_yaw_deg, max_yaw_deg] (±80°).
        let target_yaw = input
            .desired_yaw_deg
            .clamp(self.min_yaw_deg, self.max_yaw_deg);
        let target_pitch = input
            .desired_pitch_deg
            .clamp(self.min_pitch_deg, self.max_pitch_deg);
        let max_step = self.max_slew_deg_per_s * dt;
        self.yaw_deg = (self.yaw_deg + (target_yaw - self.yaw_deg).clamp(-max_step, max_step))
            .clamp(self.min_yaw_deg, self.max_yaw_deg);
        self.pitch_deg = (self.pitch_deg
            + (target_pitch - self.pitch_deg).clamp(-max_step, max_step))
        .clamp(self.min_pitch_deg, self.max_pitch_deg);

        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);
        if self.fire_cooldown_s <= 1e-5 {
            self.fire_cooldown_s = 0.0;
        }
        self.spread_bloom_deg =
            (self.spread_bloom_deg - self.spec.bloom_decay_deg_per_s * dt).max(0.0);

        let prev_status = self.heat_status;
        let actively_firing = self.operator_id.is_some()
            && input.trigger_held
            && self.heat_status != HeatStatus::Overheated;
        if let Some(op_id) = self.operator_id
            && input.trigger_held
            && self.heat_status != HeatStatus::Overheated
            && self.fire_cooldown_s <= 0.0
        {
            self.shot_sequence = self.shot_sequence.wrapping_add(1);
            self.fire_cooldown_s += 60.0 / self.spec.rpm.max(1.0);
            let base_spread = if input.ads_held {
                self.spec.base_ads_spread_deg
            } else {
                self.spec.base_hip_spread_deg
            };
            let spread_deg = base_spread + self.spread_bloom_deg;
            self.spread_bloom_deg =
                (self.spread_bloom_deg + self.spec.bloom_per_shot_deg).min(self.spec.max_bloom_deg);
            self.heat = (self.heat + self.spec.heat_per_shot).min(1.0);
            self.heat_status = if self.heat >= 0.99 {
                HeatStatus::Overheated
            } else if self.heat >= 0.50 {
                HeatStatus::Warm
            } else {
                HeatStatus::Cool
            };
            let shot_origin = VoyagerShotOrigin {
                shooter_id: op_id,
                muzzle_position: self.muzzle_position(),
                aim_direction: self.aim_direction(),
                tick,
            };
            events.push(VoyagerMountedGunEvent::Fired {
                shot_origin,
                shot_sequence: self.shot_sequence,
                spread_deg,
                heat: self.heat,
            });
            if self.heat_status == HeatStatus::Overheated {
                events.push(VoyagerMountedGunEvent::Overheated);
            }
        } else if !actively_firing {
            self.heat = (self.heat - self.spec.heat_cool_per_s * dt).max(0.0);
            if self.heat < 0.25 {
                self.heat_status = HeatStatus::Cool;
            } else if self.heat < 0.99 && self.heat_status != HeatStatus::Overheated {
                self.heat_status = HeatStatus::Warm;
            }
        }

        if self.heat_status != prev_status {
            events.push(VoyagerMountedGunEvent::HeatStatusChanged {
                status: self.heat_status,
            });
        }
        events
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the mounted gun state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_f32(self.yaw_deg);
        h.write_f32(self.pitch_deg);
        h.write_f32(self.heat);
        h.write_u8(self.heat_status as u8);
        h.write_u32(self.shot_sequence);
        h.write_u64(self.operator_id.unwrap_or(0));
        h.finish()
    }
}

/// All 7 melee weapons from `BP_MeleeWeaponParent` (`VOYAGER_EXHAUSTION_SPEC.md` §3.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerMeleeKind {
    #[default]
    HeroSword,
    CyberBladeGreen,
    CyberBladeRed,
    Glimmer,
    GruntlingWeapon,
    IceAxe,
    Machette,
}

/// Melee combo DataTable identifier (`DT_Combo*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerComboTableKind {
    #[default]
    Sword,
    Axe,
    SoldierMelee,
    Zombie,
}

/// Single step inside a [`VoyagerComboTableKind`] sequence (`ComboSectionStruct`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerComboStep {
    pub name: &'static str,
    pub cooldown_s: f32,
    pub alt_special_prob: f32,
    pub damage_scale: f32,
}

/// Pure-data melee weapon specification mirroring `BP_MeleeWeaponParent`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerMeleeSpec {
    pub kind: VoyagerMeleeKind,
    pub damage_min: f32,
    pub damage_max: f32,
    pub impulse_multiplier: f32,
    pub price_credits: u32,
    pub reach_m: f32,
    pub combo_table: VoyagerComboTableKind,
}

impl VoyagerMeleeKind {
    /// Canonical list of all 7 Voyager melee weapons.
    pub const ALL: [Self; 7] = [
        Self::HeroSword,
        Self::CyberBladeGreen,
        Self::CyberBladeRed,
        Self::Glimmer,
        Self::GruntlingWeapon,
        Self::IceAxe,
        Self::Machette,
    ];

    /// Returns the pure-data melee weapon spec matching UE values.
    #[must_use]
    pub const fn spec(self) -> VoyagerMeleeSpec {
        match self {
            Self::CyberBladeGreen => VoyagerMeleeSpec {
                kind: self,
                damage_min: 70.0,
                damage_max: 80.0,
                impulse_multiplier: 2.2,
                price_credits: 3_500,
                reach_m: 2.4,
                combo_table: VoyagerComboTableKind::Sword,
            },
            Self::CyberBladeRed => VoyagerMeleeSpec {
                kind: self,
                damage_min: 80.0,
                damage_max: 100.0,
                impulse_multiplier: 2.4,
                price_credits: 5_000,
                reach_m: 2.4,
                combo_table: VoyagerComboTableKind::Sword,
            },
            Self::Glimmer => VoyagerMeleeSpec {
                kind: self,
                damage_min: 60.0,
                damage_max: 70.0,
                impulse_multiplier: 1.7,
                price_credits: 1_500,
                reach_m: 2.1,
                combo_table: VoyagerComboTableKind::Sword,
            },
            Self::GruntlingWeapon => VoyagerMeleeSpec {
                kind: self,
                damage_min: 100.0,
                damage_max: 150.0,
                impulse_multiplier: 1.0,
                price_credits: 0,
                reach_m: 2.2,
                combo_table: VoyagerComboTableKind::Zombie,
            },
            Self::HeroSword => VoyagerMeleeSpec {
                kind: self,
                damage_min: 100.0,
                damage_max: 130.0,
                impulse_multiplier: 2.0,
                price_credits: 2_500,
                reach_m: 2.5,
                combo_table: VoyagerComboTableKind::Sword,
            },
            Self::IceAxe => VoyagerMeleeSpec {
                kind: self,
                damage_min: 90.0,
                damage_max: 110.0,
                impulse_multiplier: 2.7,
                price_credits: 6_000,
                reach_m: 2.3,
                combo_table: VoyagerComboTableKind::Axe,
            },
            Self::Machette => VoyagerMeleeSpec {
                kind: self,
                damage_min: 65.0,
                damage_max: 75.0,
                impulse_multiplier: 2.0,
                price_credits: 2_500,
                reach_m: 2.1,
                combo_table: VoyagerComboTableKind::SoldierMelee,
            },
        }
    }
}

impl VoyagerComboTableKind {
    /// Returns the static combo step table mirroring `DT_Combo*`.
    #[must_use]
    pub const fn steps(self) -> &'static [VoyagerComboStep] {
        match self {
            Self::Sword => &[
                VoyagerComboStep {
                    name: "Attack1",
                    cooldown_s: 0.25,
                    alt_special_prob: 0.2,
                    damage_scale: 1.0,
                },
                VoyagerComboStep {
                    name: "Attack2",
                    cooldown_s: 0.25,
                    alt_special_prob: 0.2,
                    damage_scale: 1.15,
                },
                VoyagerComboStep {
                    name: "Whirlwind",
                    cooldown_s: 1.30,
                    alt_special_prob: 0.2,
                    damage_scale: 1.50,
                },
            ],
            Self::Axe => &[
                VoyagerComboStep {
                    name: "Attack1",
                    cooldown_s: 1.00,
                    alt_special_prob: 0.2,
                    damage_scale: 1.0,
                },
                VoyagerComboStep {
                    name: "Attack2",
                    cooldown_s: 1.00,
                    alt_special_prob: 0.2,
                    damage_scale: 1.2,
                },
                VoyagerComboStep {
                    name: "Attack3",
                    cooldown_s: 1.00,
                    alt_special_prob: 0.2,
                    damage_scale: 1.4,
                },
            ],
            Self::SoldierMelee => &[
                VoyagerComboStep {
                    name: "Attack1",
                    cooldown_s: 1.00,
                    alt_special_prob: 0.2,
                    damage_scale: 1.0,
                },
                VoyagerComboStep {
                    name: "Attack2",
                    cooldown_s: 0.25,
                    alt_special_prob: 0.2,
                    damage_scale: 1.15,
                },
                VoyagerComboStep {
                    name: "Whirlwind",
                    cooldown_s: 1.00,
                    alt_special_prob: 0.2,
                    damage_scale: 1.45,
                },
            ],
            Self::Zombie => &[VoyagerComboStep {
                name: "Scratch",
                cooldown_s: 0.25,
                alt_special_prob: 0.2,
                damage_scale: 1.0,
            }],
        }
    }
}

/// Discrete melee swing event emitted by [`VoyagerMeleeController`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerMeleeSwing {
    pub kind: VoyagerMeleeKind,
    pub step_index: usize,
    pub step_name: &'static str,
    pub is_special_alt: bool,
    pub damage: f32,
    pub impulse_multiplier: f32,
    pub cooldown_s: f32,
}

/// Deterministic `120 Hz` melee combo controller mirroring `MeleeComp` + `DT_Combo*`.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerMeleeController {
    pub spec: VoyagerMeleeSpec,
    pub combo_index: usize,
    pub cooldown_s: f32,
    pub combo_reset_timer_s: f32,
    pub swing_sequence: u32,
}

impl VoyagerMeleeController {
    /// Creates a new melee controller for `kind`.
    #[must_use]
    pub const fn new(kind: VoyagerMeleeKind) -> Self {
        Self {
            spec: kind.spec(),
            combo_index: 0,
            cooldown_s: 0.0,
            combo_reset_timer_s: 0.0,
            swing_sequence: 0,
        }
    }

    /// Advances timers and executes a melee swing when `attack_pressed` and cooldown allows.
    pub fn tick_120hz(&mut self, attack_pressed: bool) -> Option<VoyagerMeleeSwing> {
        self.tick(VOYAGER_DT, attack_pressed)
    }

    /// Advances timers by `dt` seconds and triggers the next combo step if pressed.
    pub fn tick(&mut self, dt: f32, attack_pressed: bool) -> Option<VoyagerMeleeSwing> {
        if !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let dt = dt.min(0.1);
        self.cooldown_s = (self.cooldown_s - dt).max(0.0);
        if self.combo_reset_timer_s > 0.0 {
            self.combo_reset_timer_s = (self.combo_reset_timer_s - dt).max(0.0);
            if self.combo_reset_timer_s <= 0.0 {
                self.combo_index = 0;
            }
        }
        if !attack_pressed || self.cooldown_s > 0.0 {
            return None;
        }
        let steps = self.spec.combo_table.steps();
        let idx = self.combo_index % steps.len();
        let step = steps[idx];
        self.swing_sequence = self.swing_sequence.wrapping_add(1);
        // Deterministic roll against alt_special_prob using swing_sequence parity/modulus.
        let roll = ((self.swing_sequence.wrapping_mul(2_654_435_761) >> 24) as f32) / 256.0;
        let is_special_alt = roll < step.alt_special_prob;
        let mid_dmg = 0.5 * (self.spec.damage_min + self.spec.damage_max);
        let damage = mid_dmg * step.damage_scale * if is_special_alt { 1.25 } else { 1.0 };
        self.cooldown_s = step.cooldown_s;
        self.combo_reset_timer_s = step.cooldown_s + 0.85;
        self.combo_index = (idx + 1) % steps.len();
        Some(VoyagerMeleeSwing {
            kind: self.spec.kind,
            step_index: idx,
            step_name: step.name,
            is_special_alt,
            damage,
            impulse_multiplier: self.spec.impulse_multiplier,
            cooldown_s: step.cooldown_s,
        })
    }
}

/// Explosive destructible barrel prop (`BP_BarrelExplosive`, `BP_BarrelPlasma`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoyagerBarrelKind {
    Explosive,
    Plasma,
}

impl VoyagerBarrelKind {
    /// Returns the [`VoyagerRadialBlastSpec`] for this barrel (`333` dmg, `5 m` radius).
    #[must_use]
    pub const fn blast_spec(self) -> VoyagerRadialBlastSpec {
        let damage_kind = match self {
            Self::Explosive => VoyagerDamageKind::RadialFlame,
            Self::Plasma => VoyagerDamageKind::RadialPlasma,
        };
        VoyagerRadialBlastSpec {
            damage_kind,
            base_damage: 333.0,
            inner_radius_m: 1.5,
            damage_radius_m: 5.0,
            force_radius_m: 7.0,
            impulse_strength: 50_000.0,
            upward_impulse: 4_000.0,
        }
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
    /// UE `BP_Grenade` + `PM_GrenadePhysicsMat`: `Restitution = 0.0` sticky stop, `700.0` dmg, `5.0 m` radius, `3.0 s` fuse.
    StickyGrenade,
    Flashbang,
    SmokeCanister,
    StimPack,
}

impl VoyagerGadgetKind {
    /// Canonical ordered gadget wheel slots.
    pub const ALL: [Self; 5] = [
        Self::FragGrenade,
        Self::StickyGrenade,
        Self::Flashbang,
        Self::SmokeCanister,
        Self::StimPack,
    ];

    /// Zero-based slot index in [`VoyagerGadgetKind::ALL`].
    #[must_use]
    pub const fn slot_index(self) -> usize {
        match self {
            Self::FragGrenade => 0,
            Self::StickyGrenade => 1,
            Self::Flashbang => 2,
            Self::SmokeCanister => 3,
            Self::StimPack => 4,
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
                restitution: 0.42,
                lateral_damping: 0.78,
                radial_impulse: 24_000.0,
                sticky_on_contact: false,
                gravity_mps2: -9.81,
            },
            Self::StickyGrenade => VoyagerGadgetSpec {
                kind: self,
                is_throwable: true,
                fuse_s: 3.0,
                radius_m: 5.0,
                max_damage: 700.0,
                heal_amount: 0.0,
                stamina_restore: 0.0,
                throw_speed_mps: 20.0,
                effect_duration_s: 0.25,
                cooldown_s: 0.65,
                max_charges: 2,
                restitution: 0.0,
                lateral_damping: 0.0,
                radial_impulse: 70_000.0,
                sticky_on_contact: true,
                gravity_mps2: -18.0,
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
                restitution: 0.42,
                lateral_damping: 0.78,
                radial_impulse: 0.0,
                sticky_on_contact: false,
                gravity_mps2: -9.81,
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
                restitution: 0.42,
                lateral_damping: 0.78,
                radial_impulse: 0.0,
                sticky_on_contact: false,
                gravity_mps2: -9.81,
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
                restitution: 0.0,
                lateral_damping: 0.0,
                radial_impulse: 0.0,
                sticky_on_contact: false,
                gravity_mps2: 0.0,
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
    /// Surface bounce restitution (`0.0` for UE `PM_GrenadePhysicsMat`).
    pub restitution: f32,
    /// Horizontal velocity retention per bounce (`0.0` for dead-stop sticky contact).
    pub lateral_damping: f32,
    /// Radial blast impulse (`70_000.0` for `BP_Grenade`).
    pub radial_impulse: f32,
    /// True if grenade halts and attaches on first surface/target contact (`BP_GrenadeAttached`).
    pub sticky_on_contact: bool,
    /// Gravity acceleration along Y in m/s² (`-18.0` UE `DefaultGravityZ`, `-9.81` standard).
    pub gravity_mps2: f32,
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
    pub stuck: bool,
    pub attached_target_id: Option<u64>,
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
    Stuck {
        kind: VoyagerGadgetKind,
        #[serde(with = "crate::serde_vec3")]
        position: Vec3,
        attached_target_id: Option<u64>,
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
    pub charges: [u8; 5],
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
                VoyagerGadgetKind::StickyGrenade.spec().max_charges,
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

    /// Predicts a parabolic throw trajectory matching UE `ThrowComp` arc preview.
    #[must_use]
    pub fn predict_throw_arc(
        &self,
        kind: VoyagerGadgetKind,
        origin: Vec3,
        throw_dir: Vec3,
        max_steps: usize,
        step_dt: f32,
    ) -> Vec<Vec3> {
        let spec = kind.spec();
        if !spec.is_throwable || max_steps == 0 || !step_dt.is_finite() || step_dt <= 0.0 {
            return Vec::new();
        }
        let dir = throw_dir.normalize_or_zero();
        let dir = if dir.length_squared() > 1e-6 {
            dir
        } else {
            Vec3::Z
        };
        let mut pos = origin;
        let mut vel = dir * spec.throw_speed_mps + Vec3::new(0.0, 2.2, 0.0);
        let gravity = Vec3::new(0.0, spec.gravity_mps2, 0.0);
        let mut points = Vec::with_capacity(max_steps + 1);
        points.push(pos);
        for _ in 0..max_steps {
            vel += gravity * step_dt;
            pos += vel * step_dt;
            if pos.y <= 0.0 {
                points.push(Vec3::new(pos.x, 0.0, pos.z));
                break;
            }
            points.push(pos);
        }
        points
    }

    /// Advances active thrown gadgets, cooking fuses, and stim timers at `120 Hz`.
    pub fn tick_120hz(&mut self, input: VoyagerGadgetInput) -> Vec<VoyagerGadgetEvent> {
        self.tick(VOYAGER_DT, input)
    }

    /// Advances the gadget loadout by `dt` seconds.
    pub fn tick(&mut self, dt: f32, input: VoyagerGadgetInput) -> Vec<VoyagerGadgetEvent> {
        let (events, _) = self.tick_with_world(dt, input, &[], &mut []);
        events
    }

    /// Advances the gadget loadout by `dt` seconds against world obstacles & targets,
    /// supporting `BP_GrenadeAttached` target attachment and returning radial blast reports.
    pub fn tick_with_world(
        &mut self,
        dt: f32,
        input: VoyagerGadgetInput,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
    ) -> (Vec<VoyagerGadgetEvent>, Vec<VoyagerRadialBlastReport>) {
        let mut events = Vec::new();
        let mut blasts = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return (events, blasts);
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
                        stuck: false,
                        attached_target_id: None,
                    });
                    events.push(VoyagerGadgetEvent::Detonated {
                        kind: self.active_slot,
                        position: input.throw_origin,
                        radius_m: spec.radius_m,
                        max_damage: spec.max_damage,
                    });
                    if spec.max_damage > 0.0 {
                        blasts.push(resolve_radial_blast(
                            VoyagerRadialBlastSpec {
                                damage_kind: VoyagerDamageKind::Radial,
                                base_damage: spec.max_damage,
                                inner_radius_m: 1.5,
                                damage_radius_m: spec.radius_m,
                                force_radius_m: spec.radius_m,
                                impulse_strength: spec.radial_impulse,
                                upward_impulse: 0.0,
                            },
                            input.throw_origin,
                            None,
                            targets,
                        ));
                    }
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
                        stuck: false,
                        attached_target_id: None,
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

        // Step active thrown gadgets (gravity, sticky attach / floor bounce, fuse detonation, cloud decay).
        for g in &mut self.active_gadgets {
            if !g.detonated {
                let g_spec = g.kind.spec();
                if g.stuck {
                    if let Some(tgt_id) = g.attached_target_id
                        && let Some(tgt) = targets
                            .iter()
                            .find(|t| t.entity_id == tgt_id && t.health > 0.0)
                    {
                        g.position = tgt.center;
                    }
                } else {
                    let prev_pos = g.position;
                    let gravity = Vec3::new(0.0, g_spec.gravity_mps2, 0.0);
                    g.velocity += gravity * dt;
                    let next_pos = prev_pos + g.velocity * dt;
                    let seg = next_pos - prev_pos;
                    let seg_len = seg.length();

                    let mut stuck_now = false;
                    if g_spec.sticky_on_contact && seg_len > 1e-6 {
                        let seg_dir = seg / seg_len;
                        // Check target sphere attachment (`BP_GrenadeAttached`) first.
                        let mut best_tgt: Option<(f32, u64, Vec3)> = None;
                        for tgt in targets.iter() {
                            if tgt.entity_id == g.owner_id || tgt.health <= 0.0 {
                                continue;
                            }
                            if let Some((t, pt)) = intersect_segment_sphere_t(
                                prev_pos, seg_dir, seg_len, tgt.center, tgt.radius,
                            ) && best_tgt.is_none_or(|(bt, _, _)| t < bt)
                            {
                                best_tgt = Some((t, tgt.entity_id, pt));
                            }
                        }
                        let mut best_obs: Option<(f32, Vec3)> = None;
                        for obs in obstacles {
                            if let Some((t, pt)) =
                                intersect_segment_disc_t(prev_pos, seg_dir, seg_len, obs)
                                && best_obs.is_none_or(|(bt, _)| t < bt)
                            {
                                best_obs = Some((t, pt));
                            }
                        }

                        let obs_t = best_obs.map_or(f32::INFINITY, |(t, _)| t);
                        if let Some((tgt_t, tgt_id, pt)) = best_tgt
                            && tgt_t <= obs_t
                            && tgt_t.is_finite()
                        {
                            g.position = pt;
                            g.velocity = Vec3::ZERO;
                            g.stuck = true;
                            g.attached_target_id = Some(tgt_id);
                            stuck_now = true;
                            events.push(VoyagerGadgetEvent::Stuck {
                                kind: g.kind,
                                position: g.position,
                                attached_target_id: Some(tgt_id),
                            });
                        } else if let Some((obs_t, pt)) = best_obs
                            && obs_t.is_finite()
                        {
                            g.position = pt;
                            g.velocity = Vec3::ZERO;
                            g.stuck = true;
                            g.attached_target_id = None;
                            stuck_now = true;
                            events.push(VoyagerGadgetEvent::Stuck {
                                kind: g.kind,
                                position: g.position,
                                attached_target_id: None,
                            });
                        }
                    }

                    if !stuck_now {
                        g.position = next_pos;
                        if g.position.y < 0.0 && g.velocity.y < 0.0 {
                            g.position.y = 0.0;
                            if g_spec.sticky_on_contact || g_spec.restitution <= 0.0 {
                                // UE `PM_GrenadePhysicsMat`: dead-stop sticky placement, zero bounce.
                                g.velocity = Vec3::ZERO;
                                g.stuck = true;
                                events.push(VoyagerGadgetEvent::Stuck {
                                    kind: g.kind,
                                    position: g.position,
                                    attached_target_id: None,
                                });
                            } else {
                                g.velocity.y = -g.velocity.y * g_spec.restitution;
                                g.velocity.x *= g_spec.lateral_damping;
                                g.velocity.z *= g_spec.lateral_damping;
                                g.bounces = g.bounces.saturating_add(1);
                            }
                        }
                    }
                }

                g.fuse_remaining_s -= dt;
                if g.fuse_remaining_s <= 0.0 {
                    g.fuse_remaining_s = 0.0;
                    g.detonated = true;
                    events.push(VoyagerGadgetEvent::Detonated {
                        kind: g.kind,
                        position: g.position,
                        radius_m: g_spec.radius_m,
                        max_damage: g_spec.max_damage,
                    });
                    if g_spec.max_damage > 0.0 {
                        blasts.push(resolve_radial_blast(
                            VoyagerRadialBlastSpec {
                                damage_kind: VoyagerDamageKind::Radial,
                                base_damage: g_spec.max_damage,
                                inner_radius_m: 1.5,
                                damage_radius_m: g_spec.radius_m,
                                force_radius_m: g_spec.radius_m,
                                impulse_strength: g_spec.radial_impulse,
                                upward_impulse: 0.0,
                            },
                            g.position,
                            None,
                            targets,
                        ));
                    }
                }
            } else {
                g.effect_remaining_s = (g.effect_remaining_s - dt).max(0.0);
            }
        }
        self.active_gadgets
            .retain(|g| !g.detonated || g.effect_remaining_s > 0.0);

        (events, blasts)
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
            h.write_u8(u8::from(g.stuck));
            h.write_f32(g.position.x);
            h.write_f32(g.position.y);
            h.write_f32(g.position.z);
            h.write_f32(g.fuse_remaining_s);
            h.write_f32(g.effect_remaining_s);
        }
        h.finish()
    }
}

/// Canonical maximum energy value mirroring UE `EnergyComp::MaxEnergyValue = 100.0`.
pub const VOYAGER_MAX_ENERGY: f32 = 100.0;

/// Canonical energy refill speed per second mirroring UE `EnergyComp::FillingSpeed = 10.0`.
pub const VOYAGER_ENERGY_REFILL_SPEED: f32 = 10.0;

/// Canonical delay after energy drain before regeneration begins (`EnergyComp::RefillStartDelay = 3.0 s`).
pub const VOYAGER_ENERGY_REFILL_DELAY_S: f32 = 3.0;

/// Canonical `HealthComp` Medkit heal benefit (`1000.0 HP`) & player max health (`700.0 HP`).
pub const VOYAGER_MAIN_CHAR_MAX_HEALTH: f32 = 700.0;
pub const VOYAGER_MEDKIT_HEALTH_BENEFIT: f32 = 1000.0;

/// All 5 Voyager player abilities driven by `EnergyComp` (`BP_AbilityParent` subclasses).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EnergyAbilityKind {
    #[default]
    Dash,
    EnergyBarrier,
    HealingProbe,
    Slam,
    TurretCompanion,
}

/// Pure-data specification for a [`EnergyAbilityKind`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnergyAbilitySpec {
    pub kind: EnergyAbilityKind,
    pub energy_cost: f32,
    pub cooldown_s: f32,
    pub duration_s: f32,
    pub unlock_cost: u32,
    pub radius_m: f32,
    pub power: f32,
}

impl EnergyAbilityKind {
    /// Canonical ordered list of all 5 Voyager player energy abilities.
    pub const ALL: [Self; 5] = [
        Self::Dash,
        Self::EnergyBarrier,
        Self::HealingProbe,
        Self::Slam,
        Self::TurretCompanion,
    ];

    /// Zero-based slot index in [`EnergyAbilityKind::ALL`].
    #[must_use]
    pub const fn slot_index(self) -> usize {
        match self {
            Self::Dash => 0,
            Self::EnergyBarrier => 1,
            Self::HealingProbe => 2,
            Self::Slam => 3,
            Self::TurretCompanion => 4,
        }
    }

    /// Returns the UE-faithful [`EnergyAbilitySpec`] for this ability.
    #[must_use]
    pub const fn spec(self) -> EnergyAbilitySpec {
        match self {
            Self::Dash => EnergyAbilitySpec {
                kind: self,
                energy_cost: 5.0,
                cooldown_s: 0.0,
                duration_s: 0.22,
                unlock_cost: 0,
                radius_m: 0.0,
                power: 18.0,
            },
            Self::EnergyBarrier => EnergyAbilitySpec {
                kind: self,
                energy_cost: 30.0,
                cooldown_s: 60.0,
                duration_s: 30.0,
                unlock_cost: 0,
                radius_m: 1.7,
                power: 1500.0,
            },
            Self::HealingProbe => EnergyAbilitySpec {
                kind: self,
                energy_cost: 70.0,
                cooldown_s: 30.0,
                duration_s: 15.0,
                unlock_cost: 0,
                radius_m: 6.0,
                power: 40.0,
            },
            Self::Slam => EnergyAbilitySpec {
                kind: self,
                energy_cost: 30.0,
                cooldown_s: 5.0,
                duration_s: 0.35,
                unlock_cost: 13_000,
                radius_m: 6.5,
                power: 180.0,
            },
            Self::TurretCompanion => EnergyAbilitySpec {
                kind: self,
                energy_cost: 30.0,
                cooldown_s: 5.0,
                duration_s: 15.0,
                unlock_cost: 0,
                radius_m: 20.0,
                power: 30.0,
            },
        }
    }
}

/// Per-ability cooldown, active timer, and unlock tracking inside [`EnergyAbilityState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyAbilitySlotState {
    pub cooldown_remaining_s: f32,
    pub active_remaining_s: f32,
    pub unlocked: bool,
    pub activations: u32,
}

/// Rejection reasons when trying to cast an [`EnergyAbilityKind`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum EnergyAbilityError {
    Locked {
        kind: EnergyAbilityKind,
        unlock_cost: u32,
    },
    OnCooldown {
        kind: EnergyAbilityKind,
        remaining_s: f32,
    },
    InsufficientEnergy {
        kind: EnergyAbilityKind,
        required: f32,
        available: f32,
    },
}

/// Spatial cast context supplied when activating an [`EnergyAbilityKind`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnergyCastContext {
    pub caster_id: u64,
    pub team_id: u32,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub forward: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub dash_direction: Vec3,
}

impl Default for EnergyCastContext {
    fn default() -> Self {
        Self {
            caster_id: 1,
            team_id: 0,
            position: Vec3::ZERO,
            forward: Vec3::Z,
            dash_direction: Vec3::Z,
        }
    }
}

/// Deployable kinetic energy barrier mirroring `BP_EnergyBarrier`.
///
/// Blocks incoming non-owner projectiles (`owner_id != barrier.owner_id`) while allowing
/// the owner's own projectiles through unimpeded.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerEnergyBarrier {
    pub barrier_id: u64,
    pub owner_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub center: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub forward: Vec3,
    pub half_width_m: f32,
    pub half_height_m: f32,
    pub remaining_s: f32,
    pub shield_health: f32,
    pub max_shield_health: f32,
    pub absorbed_projectiles: u32,
    pub absorbed_damage: f32,
    pub active: bool,
}

impl VoyagerEnergyBarrier {
    /// True if this barrier blocks projectiles fired by `projectile_owner_id`.
    #[must_use]
    pub fn is_blocking(&self, projectile_owner_id: u64) -> bool {
        self.active
            && self.remaining_s > 0.0
            && self.shield_health > 0.0
            && projectile_owner_id != self.owner_id
    }

    /// Records absorbed projectile impact damage and deactivates if shield capacity is depleted.
    pub fn record_absorption(&mut self, damage: f32) {
        let dmg = damage.max(0.0);
        self.absorbed_projectiles = self.absorbed_projectiles.saturating_add(1);
        self.absorbed_damage += dmg;
        self.shield_health = (self.shield_health - dmg).max(0.0);
        if self.shield_health <= 0.0 {
            self.active = false;
        }
    }

    /// Intercepts any incoming enemy projectiles crossing the barrier during `dt` seconds.
    pub fn absorb_projectiles(
        &mut self,
        dt: f32,
        projectiles: &mut [Projectile],
    ) -> Vec<VoyagerBarrierAbsorption> {
        let mut absorbed = Vec::new();
        let dt = safe_dt(dt, 10.0);
        if !self.active || self.remaining_s <= 0.0 || self.shield_health <= 0.0 || dt <= 0.0 {
            return absorbed;
        }
        for proj in projectiles.iter_mut() {
            if !proj.alive || !self.is_blocking(proj.owner_id) {
                continue;
            }
            let step = proj.velocity * dt;
            let len = step.length();
            if len <= 1e-6 {
                continue;
            }
            let dir = step / len;
            if let Some((_, pt)) = intersect_segment_barrier_t(proj.position, dir, len, self) {
                let dmg = proj.current_base_damage();
                proj.position = pt;
                proj.velocity = Vec3::ZERO;
                proj.alive = false;
                self.record_absorption(dmg);
                absorbed.push(VoyagerBarrierAbsorption {
                    barrier_id: self.barrier_id,
                    barrier_owner_id: self.owner_id,
                    projectile_id: proj.id,
                    point: pt,
                    absorbed_damage: dmg,
                });
                if !self.active {
                    break;
                }
            }
        }
        absorbed
    }
}

/// Allied actor vital record healed by [`VoyagerHealingProbe`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerVitalActor {
    pub entity_id: u64,
    pub team_id: u32,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    pub health: f32,
    pub max_health: f32,
}

/// Deployable healing probe mirroring `BP_HealingProbe` (`SelfDestructTime = 15.0 s`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerHealingProbe {
    pub probe_id: u64,
    pub owner_id: u64,
    pub team_id: u32,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    pub remaining_s: f32,
    pub heal_radius_m: f32,
    pub heal_per_second: f32,
    pub pulse_interval_s: f32,
    pub pulse_timer_s: f32,
    pub total_healed: f32,
    pub pulses_emitted: u32,
}

/// Autonomous deployable burst-fire turret mirroring `BP_AbilityTurretCompanion` & `BP_TurretCompanion`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoyagerTurretCompanion {
    pub turret_id: u64,
    pub owner_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub aim_direction: Vec3,
    pub remaining_s: f32,
    pub sight_radius_m: f32,
    pub burst_size: u8,
    pub burst_remaining: u8,
    pub intra_burst_s: f32,
    pub burst_interval_s: f32,
    pub fire_cooldown_s: f32,
    pub burst_cooldown_s: f32,
    pub muzzle_speed_mps: f32,
    pub damage_per_shot: f32,
    pub penetration_energy: f32,
    pub shots_fired: u32,
    pub locked_target_id: Option<u64>,
}

/// Discrete events emitted by [`EnergyAbilityState`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EnergyAbilityEvent {
    DashTriggered {
        #[serde(with = "crate::serde_vec3")]
        direction: Vec3,
        impulse_mps: f32,
        duration_s: f32,
    },
    BarrierDeployed {
        barrier_id: u64,
        #[serde(with = "crate::serde_vec3")]
        center: Vec3,
        duration_s: f32,
    },
    BarrierAbsorbed(VoyagerBarrierAbsorption),
    BarrierExpired {
        barrier_id: u64,
    },
    HealingProbeDeployed {
        probe_id: u64,
        #[serde(with = "crate::serde_vec3")]
        position: Vec3,
        duration_s: f32,
    },
    HealingPulse {
        probe_id: u64,
        actor_id: u64,
        healed_amount: f32,
        new_health: f32,
    },
    HealingProbeExpired {
        probe_id: u64,
    },
    SlamShockwave {
        #[serde(with = "crate::serde_vec3")]
        origin: Vec3,
        radius_m: f32,
        hits: Vec<VoyagerRadialHit>,
    },
    TurretDeployed {
        turret_id: u64,
        #[serde(with = "crate::serde_vec3")]
        position: Vec3,
        duration_s: f32,
    },
    TurretBurstShot {
        turret_id: u64,
        target_id: u64,
        projectile_id: u64,
        #[serde(with = "crate::serde_vec3")]
        muzzle_position: Vec3,
        #[serde(with = "crate::serde_vec3")]
        aim_direction: Vec3,
    },
    TurretExpired {
        turret_id: u64,
    },
    AbilityUnlocked {
        kind: EnergyAbilityKind,
        cost_credits: u32,
    },
}

/// Deterministic `120 Hz` `EnergyComp` + 5-Ability runtime state (`MaxEnergy = 100.0`).
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnergyAbilityState {
    pub energy: f32,
    pub max_energy: f32,
    pub refill_speed_per_s: f32,
    pub refill_start_delay_s: f32,
    pub refill_delay_remaining_s: f32,
    pub slots: [EnergyAbilitySlotState; 5],
    pub active_barriers: Vec<VoyagerEnergyBarrier>,
    pub active_probes: Vec<VoyagerHealingProbe>,
    pub active_turrets: Vec<VoyagerTurretCompanion>,
    pub next_deployable_id: u64,
}

impl Default for EnergyAbilityState {
    fn default() -> Self {
        Self::new()
    }
}

impl EnergyAbilityState {
    /// Canonical `EnergyComp::MaxEnergyValue` (`100.0`).
    pub const MAX_ENERGY: f32 = VOYAGER_MAX_ENERGY;

    /// Constructs a full-energy (`100.0 / 100.0`) state with all 5 abilities unlocked for combat.
    #[must_use]
    pub fn new() -> Self {
        let mut slots = [EnergyAbilitySlotState::default(); 5];
        for slot in &mut slots {
            slot.unlocked = true;
        }
        Self {
            energy: Self::MAX_ENERGY,
            max_energy: Self::MAX_ENERGY,
            refill_speed_per_s: VOYAGER_ENERGY_REFILL_SPEED,
            refill_start_delay_s: VOYAGER_ENERGY_REFILL_DELAY_S,
            refill_delay_remaining_s: 0.0,
            slots,
            active_barriers: Vec::new(),
            active_probes: Vec::new(),
            active_turrets: Vec::new(),
            next_deployable_id: 1,
        }
    }

    /// Constructs an `EnergyComp` state mirroring UE campaign unlock gating (`Slam` costs `13,000` credits).
    #[must_use]
    pub fn campaign_locked() -> Self {
        let mut s = Self::new();
        s.slots[EnergyAbilityKind::Slam.slot_index()].unlocked = false;
        s
    }

    /// Unlocks `kind` directly.
    pub fn unlock_ability(&mut self, kind: EnergyAbilityKind) {
        self.slots[kind.slot_index()].unlocked = true;
    }

    /// Unlocks `kind` by deducting `spec.unlock_cost` from `credits`.
    pub fn unlock_with_credits(
        &mut self,
        kind: EnergyAbilityKind,
        credits: &mut u32,
    ) -> Result<(), EnergyAbilityError> {
        let slot = &mut self.slots[kind.slot_index()];
        if slot.unlocked {
            return Ok(());
        }
        let cost = kind.spec().unlock_cost;
        if *credits < cost {
            return Err(EnergyAbilityError::Locked {
                kind,
                unlock_cost: cost,
            });
        }
        *credits -= cost;
        slot.unlocked = true;
        Ok(())
    }

    /// Current energy fraction in `[0.0, 1.0]`.
    #[must_use]
    pub fn energy_percent(&self) -> f32 {
        if self.max_energy > 0.0 {
            (self.energy / self.max_energy).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Remaining cooldown in seconds for `kind`.
    #[must_use]
    pub fn cooldown_remaining(&self, kind: EnergyAbilityKind) -> f32 {
        self.slots[kind.slot_index()].cooldown_remaining_s
    }

    /// True if `kind` can currently be activated (unlocked, off cooldown, sufficient energy).
    #[must_use]
    pub fn can_activate(&self, kind: EnergyAbilityKind) -> bool {
        let slot = self.slots[kind.slot_index()];
        let spec = kind.spec();
        slot.unlocked && slot.cooldown_remaining_s <= 0.0 && self.energy + 1e-4 >= spec.energy_cost
    }

    /// Attempts to activate `kind`, deducting energy, starting cooldown, and spawning effects/deployables.
    pub fn try_activate(
        &mut self,
        kind: EnergyAbilityKind,
        ctx: &EnergyCastContext,
        targets: &mut [BallisticTarget],
    ) -> Result<Vec<EnergyAbilityEvent>, EnergyAbilityError> {
        let idx = kind.slot_index();
        let spec = kind.spec();
        let slot = self.slots[idx];
        if !slot.unlocked {
            return Err(EnergyAbilityError::Locked {
                kind,
                unlock_cost: spec.unlock_cost,
            });
        }
        if slot.cooldown_remaining_s > 0.0 {
            return Err(EnergyAbilityError::OnCooldown {
                kind,
                remaining_s: slot.cooldown_remaining_s,
            });
        }
        if self.energy + 1e-4 < spec.energy_cost {
            return Err(EnergyAbilityError::InsufficientEnergy {
                kind,
                required: spec.energy_cost,
                available: self.energy,
            });
        }

        self.energy = (self.energy - spec.energy_cost).max(0.0);
        self.refill_delay_remaining_s = self.refill_start_delay_s;
        self.slots[idx].cooldown_remaining_s = spec.cooldown_s;
        self.slots[idx].active_remaining_s = spec.duration_s;
        self.slots[idx].activations = self.slots[idx].activations.saturating_add(1);

        let mut fwd = ctx.forward.normalize_or_zero();
        if fwd.length_squared() < 1e-6 {
            fwd = Vec3::Z;
        }
        let mut events = Vec::new();
        match kind {
            EnergyAbilityKind::Dash => {
                let mut dash_dir = ctx.dash_direction.normalize_or_zero();
                if dash_dir.length_squared() < 1e-6 {
                    dash_dir = fwd;
                }
                events.push(EnergyAbilityEvent::DashTriggered {
                    direction: dash_dir,
                    impulse_mps: spec.power,
                    duration_s: spec.duration_s,
                });
            }
            EnergyAbilityKind::EnergyBarrier => {
                let id = self.next_deployable_id;
                self.next_deployable_id = self.next_deployable_id.wrapping_add(1).max(1);
                let center = ctx.position + fwd * 2.2 + Vec3::new(0.0, 1.15, 0.0);
                self.active_barriers.push(VoyagerEnergyBarrier {
                    barrier_id: id,
                    owner_id: ctx.caster_id,
                    center,
                    forward: fwd,
                    half_width_m: spec.radius_m,
                    half_height_m: 1.15,
                    remaining_s: spec.duration_s,
                    shield_health: spec.power,
                    max_shield_health: spec.power,
                    absorbed_projectiles: 0,
                    absorbed_damage: 0.0,
                    active: true,
                });
                events.push(EnergyAbilityEvent::BarrierDeployed {
                    barrier_id: id,
                    center,
                    duration_s: spec.duration_s,
                });
            }
            EnergyAbilityKind::HealingProbe => {
                let id = self.next_deployable_id;
                self.next_deployable_id = self.next_deployable_id.wrapping_add(1).max(1);
                let pos = ctx.position + fwd * 1.5;
                self.active_probes.push(VoyagerHealingProbe {
                    probe_id: id,
                    owner_id: ctx.caster_id,
                    team_id: ctx.team_id,
                    position: pos,
                    remaining_s: spec.duration_s,
                    heal_radius_m: spec.radius_m,
                    heal_per_second: spec.power,
                    pulse_interval_s: 0.5,
                    pulse_timer_s: 0.0,
                    total_healed: 0.0,
                    pulses_emitted: 0,
                });
                events.push(EnergyAbilityEvent::HealingProbeDeployed {
                    probe_id: id,
                    position: pos,
                    duration_s: spec.duration_s,
                });
            }
            EnergyAbilityKind::Slam => {
                let report = resolve_radial_blast(
                    VoyagerRadialBlastSpec {
                        damage_kind: VoyagerDamageKind::Radial,
                        base_damage: spec.power,
                        inner_radius_m: 2.0,
                        damage_radius_m: spec.radius_m,
                        force_radius_m: spec.radius_m,
                        impulse_strength: 45_000.0,
                        upward_impulse: 7_500.0,
                    },
                    ctx.position,
                    Some(ctx.caster_id),
                    targets,
                );
                events.push(EnergyAbilityEvent::SlamShockwave {
                    origin: ctx.position,
                    radius_m: spec.radius_m,
                    hits: report.hits,
                });
            }
            EnergyAbilityKind::TurretCompanion => {
                let id = self.next_deployable_id;
                self.next_deployable_id = self.next_deployable_id.wrapping_add(1).max(1);
                let pos = ctx.position + fwd * 1.5 + Vec3::new(0.0, 0.85, 0.0);
                self.active_turrets.push(VoyagerTurretCompanion {
                    turret_id: id,
                    owner_id: ctx.caster_id,
                    position: pos,
                    aim_direction: fwd,
                    remaining_s: spec.duration_s,
                    sight_radius_m: spec.radius_m,
                    burst_size: 3,
                    burst_remaining: 0,
                    intra_burst_s: 0.09,
                    burst_interval_s: 0.55,
                    fire_cooldown_s: 0.0,
                    burst_cooldown_s: 0.0,
                    muzzle_speed_mps: 50.0,
                    damage_per_shot: spec.power,
                    penetration_energy: 320.0,
                    shots_fired: 0,
                    locked_target_id: None,
                });
                events.push(EnergyAbilityEvent::TurretDeployed {
                    turret_id: id,
                    position: pos,
                    duration_s: spec.duration_s,
                });
            }
        }
        Ok(events)
    }

    /// Advances energy regeneration, cooldowns, barrier interception, healing probe pulses,
    /// and turret companion burst fire by one canonical `120 Hz` tick (`VOYAGER_DT`).
    pub fn step_120hz(
        &mut self,
        projectiles: &mut Vec<Projectile>,
        targets: &[BallisticTarget],
        allies: &mut [VoyagerVitalActor],
        solver: &mut VoyagerBallisticSolver,
    ) -> Vec<EnergyAbilityEvent> {
        self.step(VOYAGER_DT, projectiles, targets, allies, solver)
    }

    /// Advances energy regeneration, cooldowns, and all active deployables by `dt` seconds.
    pub fn step(
        &mut self,
        dt: f32,
        projectiles: &mut Vec<Projectile>,
        targets: &[BallisticTarget],
        allies: &mut [VoyagerVitalActor],
        solver: &mut VoyagerBallisticSolver,
    ) -> Vec<EnergyAbilityEvent> {
        let mut events = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return events;
        }
        let dt = dt.min(0.1);

        // 1. EnergyComp refill delay + linear regeneration (`10.0 / s` after `3.0 s`).
        if self.refill_delay_remaining_s > 0.0 {
            self.refill_delay_remaining_s = (self.refill_delay_remaining_s - dt).max(0.0);
        } else if self.energy < self.max_energy {
            self.energy = (self.energy + self.refill_speed_per_s * dt).min(self.max_energy);
        }

        // 2. Per-ability cooldowns & active timers.
        for slot in &mut self.slots {
            slot.cooldown_remaining_s = (slot.cooldown_remaining_s - dt).max(0.0);
            if slot.cooldown_remaining_s <= 1e-5 {
                slot.cooldown_remaining_s = 0.0;
            }
            slot.active_remaining_s = (slot.active_remaining_s - dt).max(0.0);
        }

        // 3. EnergyBarrier interception + expiration.
        for barrier in &mut self.active_barriers {
            let absorbed = barrier.absorb_projectiles(dt, projectiles);
            for abs in absorbed {
                events.push(EnergyAbilityEvent::BarrierAbsorbed(abs));
            }
            barrier.remaining_s = (barrier.remaining_s - dt).max(0.0);
            if barrier.remaining_s <= 0.0 || !barrier.active {
                events.push(EnergyAbilityEvent::BarrierExpired {
                    barrier_id: barrier.barrier_id,
                });
            }
        }
        self.active_barriers
            .retain(|b| b.active && b.remaining_s > 0.0);

        // 4. HealingProbe periodic AoE heal pulses + self-destruct timer.
        for probe in &mut self.active_probes {
            probe.remaining_s = (probe.remaining_s - dt).max(0.0);
            probe.pulse_timer_s -= dt;
            if probe.pulse_timer_s <= 0.0 && probe.remaining_s > 0.0 {
                probe.pulse_timer_s += probe.pulse_interval_s;
                probe.pulses_emitted = probe.pulses_emitted.saturating_add(1);
                let pulse_heal = probe.heal_per_second * probe.pulse_interval_s;
                for ally in allies.iter_mut() {
                    if ally.team_id != probe.team_id || ally.health >= ally.max_health {
                        continue;
                    }
                    if (ally.position - probe.position).length() <= probe.heal_radius_m {
                        let before = ally.health;
                        ally.health = (ally.health + pulse_heal).min(ally.max_health);
                        let gained = ally.health - before;
                        if gained > 0.0 {
                            probe.total_healed += gained;
                            events.push(EnergyAbilityEvent::HealingPulse {
                                probe_id: probe.probe_id,
                                actor_id: ally.entity_id,
                                healed_amount: gained,
                                new_health: ally.health,
                            });
                        }
                    }
                }
            }
            if probe.remaining_s <= 0.0 {
                events.push(EnergyAbilityEvent::HealingProbeExpired {
                    probe_id: probe.probe_id,
                });
            }
        }
        self.active_probes.retain(|p| p.remaining_s > 0.0);

        // 5. TurretCompanion autonomous target acquisition + 3-round burst fire.
        for turret in &mut self.active_turrets {
            turret.remaining_s = (turret.remaining_s - dt).max(0.0);
            turret.fire_cooldown_s = (turret.fire_cooldown_s - dt).max(0.0);
            turret.burst_cooldown_s = (turret.burst_cooldown_s - dt).max(0.0);

            if turret.remaining_s > 0.0 {
                let locked = turret.locked_target_id.and_then(|tid| {
                    targets.iter().find(|t| {
                        t.entity_id == tid
                            && t.entity_id != turret.owner_id
                            && t.health > 0.0
                            && (t.center - turret.position).length() <= turret.sight_radius_m
                    })
                });
                let chosen = locked.or_else(|| {
                    targets
                        .iter()
                        .filter(|t| t.entity_id != turret.owner_id && t.health > 0.0)
                        .filter_map(|t| {
                            let d = (t.center - turret.position).length();
                            (d <= turret.sight_radius_m).then_some((d, t))
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .map(|(_, t)| t)
                });

                if let Some(target) = chosen {
                    turret.locked_target_id = Some(target.entity_id);
                    let dir = (target.center - turret.position).normalize_or_zero();
                    if dir.length_squared() > 1e-6 {
                        turret.aim_direction = dir;
                    }
                    if turret.burst_remaining == 0 && turret.burst_cooldown_s <= 0.0 {
                        turret.burst_remaining = turret.burst_size.max(1);
                    }
                    if turret.burst_remaining > 0 && turret.fire_cooldown_s <= 0.0 {
                        let proj_id = solver.next_projectile_id;
                        solver.next_projectile_id =
                            solver.next_projectile_id.wrapping_add(1).max(1);
                        let muzzle = turret.position + turret.aim_direction * 0.45;
                        let mut proj = Projectile::new(
                            proj_id,
                            turret.owner_id,
                            muzzle,
                            turret.aim_direction,
                            turret.muzzle_speed_mps,
                            turret.damage_per_shot,
                            turret.penetration_energy,
                        );
                        proj.drag_k = 0.00025;
                        proj.gravity_scale = 0.0;
                        projectiles.push(proj);

                        turret.shots_fired = turret.shots_fired.saturating_add(1);
                        turret.burst_remaining -= 1;
                        turret.fire_cooldown_s = turret.intra_burst_s;
                        if turret.burst_remaining == 0 {
                            turret.burst_cooldown_s = turret.burst_interval_s;
                        }
                        events.push(EnergyAbilityEvent::TurretBurstShot {
                            turret_id: turret.turret_id,
                            target_id: target.entity_id,
                            projectile_id: proj_id,
                            muzzle_position: muzzle,
                            aim_direction: turret.aim_direction,
                        });
                    }
                } else {
                    turret.locked_target_id = None;
                }
            } else {
                events.push(EnergyAbilityEvent::TurretExpired {
                    turret_id: turret.turret_id,
                });
            }
        }
        self.active_turrets.retain(|t| t.remaining_s > 0.0);

        events
    }

    /// Computes a deterministic 64-bit FNV-1a digest of `EnergyComp` & deployable state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_f32(self.energy);
        h.write_f32(self.refill_delay_remaining_s);
        for slot in &self.slots {
            h.write_f32(slot.cooldown_remaining_s);
            h.write_f32(slot.active_remaining_s);
            h.write_u8(u8::from(slot.unlocked));
            h.write_u32(slot.activations);
        }
        h.write_u32(self.active_barriers.len() as u32);
        for b in &self.active_barriers {
            h.write_u64(b.barrier_id);
            h.write_u32(b.absorbed_projectiles);
            h.write_f32(b.shield_health);
            h.write_f32(b.remaining_s);
        }
        h.write_u32(self.active_probes.len() as u32);
        for p in &self.active_probes {
            h.write_u64(p.probe_id);
            h.write_u32(p.pulses_emitted);
            h.write_f32(p.remaining_s);
        }
        h.write_u32(self.active_turrets.len() as u32);
        for t in &self.active_turrets {
            h.write_u64(t.turret_id);
            h.write_u32(t.shots_fired);
            h.write_f32(t.remaining_s);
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
        let fallback_dir = Vec2::new(0.25, 1.0).normalize();
        let dir = if impulse_dir.is_finite() {
            let len_sq = impulse_dir.length_squared();
            if len_sq > 1e-6 && len_sq.is_finite() {
                impulse_dir / len_sq.sqrt()
            } else {
                let max_c = impulse_dir.x.abs().max(impulse_dir.y.abs());
                if max_c > 1e-6 && max_c.is_finite() {
                    let scaled = impulse_dir / max_c;
                    let slen = scaled.length();
                    if slen > 0.0 && slen.is_finite() {
                        scaled / slen
                    } else {
                        fallback_dir
                    }
                } else {
                    fallback_dir
                }
            }
        } else {
            fallback_dir
        };
        if !self.flinch_angles_deg.is_finite() {
            self.flinch_angles_deg = Vec2::ZERO;
        }
        if !self.flinch_velocity_deg.is_finite() {
            self.flinch_velocity_deg = Vec2::ZERO;
        }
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
        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return;
        }
        self.sway_clock_s += dt;

        // 1. Suppression decay after hold delay.
        if self.suppression_decay_delay_s > 0.0 {
            self.suppression_decay_delay_s = (self.suppression_decay_delay_s - dt).max(0.0);
        } else {
            self.suppression = (self.suppression - 0.35 * dt).max(0.0);
        }

        // 2. Hit-flinch analytical critically-damped spring:
        //    x'' + 2*w*x' + w^2*x = 0, exact closed form with exp(-w*dt) (unconditionally stable).
        const FLINCH_OMEGA: f32 = 12.247_449; // sqrt(150.0)
        if !self.flinch_angles_deg.is_finite() {
            self.flinch_angles_deg = Vec2::ZERO;
        }
        if !self.flinch_velocity_deg.is_finite() {
            self.flinch_velocity_deg = Vec2::ZERO;
        }
        let decay = (-FLINCH_OMEGA * dt).exp();
        let x0 = self.flinch_angles_deg;
        let v0 = self.flinch_velocity_deg;
        let c2 = v0 + x0 * FLINCH_OMEGA;
        self.flinch_angles_deg = (x0 + c2 * dt) * decay;
        self.flinch_velocity_deg = (v0 - c2 * (FLINCH_OMEGA * dt)) * decay;
        if !self.flinch_angles_deg.is_finite()
            || !self.flinch_velocity_deg.is_finite()
            || (self.flinch_angles_deg.length_squared() < 1e-6
                && self.flinch_velocity_deg.length_squared() < 1e-6)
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

/// Computes an extended synchronized 64-bit FNV-1a digest including `EnergyComp` abilities
/// and optional `MountedGun` emplacement state.
#[must_use]
pub fn voyager_full_combat_digest(
    weapon: &VoyagerWeaponController,
    stance: &VoyagerTacticalStance,
    gadgets: &VoyagerGadgetLoadout,
    condition: &VoyagerCombatCondition,
    abilities: &EnergyAbilityState,
    mounted_gun: Option<&VoyagerMountedGun>,
    perspective_1p: bool,
) -> u64 {
    let mut h = FnvHasher::new();
    h.write_bytes(
        &voyager_state_digest(weapon, stance, gadgets, condition, perspective_1p).to_le_bytes(),
    );
    h.write_bytes(&abilities.state_hash().to_le_bytes());
    if let Some(mg) = mounted_gun {
        h.write_u8(1);
        h.write_bytes(&mg.state_hash().to_le_bytes());
    } else {
        h.write_u8(0);
    }
    h.finish()
}

/// Ray-disc intersection against a [`BallisticObstacle`] along `[0, max_dist]`.
fn intersect_segment_disc_t(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    obs: &BallisticObstacle,
) -> Option<(f32, Vec3)> {
    let denom = dir.dot(obs.normal);
    if denom.abs() <= 1e-5 {
        return None;
    }
    let t = (obs.center - origin).dot(obs.normal) / denom;
    if t < 0.0 || t > max_dist {
        return None;
    }
    let pt = origin + dir * t;
    if (pt - obs.center).length_squared() <= obs.face_radius * obs.face_radius {
        Some((t, pt))
    } else {
        None
    }
}

/// Analytic ray-sphere intersection along `[0, max_dist]`.
fn intersect_segment_sphere_t(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    center: Vec3,
    radius: f32,
) -> Option<(f32, Vec3)> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    if c <= 0.0 {
        return Some((0.0, origin));
    }
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t >= 0.0 && t <= max_dist {
        Some((t, origin + dir * t))
    } else {
        None
    }
}

/// Oriented rectangle intersection against a [`VoyagerEnergyBarrier`] along `[0, max_dist]`.
fn intersect_segment_barrier_t(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    barrier: &VoyagerEnergyBarrier,
) -> Option<(f32, Vec3)> {
    let normal = barrier.forward.normalize_or_zero();
    if normal.length_squared() < 1e-6 {
        return None;
    }
    let denom = dir.dot(normal);
    if denom.abs() <= 1e-5 {
        return None;
    }
    let t = (barrier.center - origin).dot(normal) / denom;
    if t < 0.0 || t > max_dist {
        return None;
    }
    let pt = origin + dir * t;
    let (right, up) = orthonormal_basis(normal);
    let rel = pt - barrier.center;
    if rel.dot(right).abs() <= barrier.half_width_m && rel.dot(up).abs() <= barrier.half_height_m {
        Some((t, pt))
    } else {
        None
    }
}

/// True if the ray `[origin, origin + dir * dist]` is occluded by any obstacle or blocking barrier.
fn is_ray_occluded(
    origin: Vec3,
    dir: Vec3,
    dist: f32,
    shooter_id: u64,
    obstacles: &[BallisticObstacle],
    barriers: &[VoyagerEnergyBarrier],
) -> bool {
    let check_dist = (dist - 0.02).max(0.0);
    if check_dist <= 0.0 {
        return false;
    }
    obstacles
        .iter()
        .any(|o| intersect_segment_disc_t(origin, dir, check_dist, o).is_some())
        || barriers.iter().any(|b| {
            b.is_blocking(shooter_id)
                && intersect_segment_barrier_t(origin, dir, check_dist, b).is_some()
        })
}

/// Propagates deterministic chain-zap arcs across unoccluded nearby targets.
#[allow(clippy::too_many_arguments)]
fn propagate_chain_zap(
    primary_target_id: u64,
    primary_point: Vec3,
    primary_damage: f32,
    shooter_id: u64,
    max_jumps: u8,
    radius_m: f32,
    falloff: f32,
    obstacles: &[BallisticObstacle],
    barriers: &[VoyagerEnergyBarrier],
    targets: &mut [BallisticTarget],
) -> Vec<VoyagerChainZapArc> {
    let mut arcs = Vec::new();
    if max_jumps == 0 || radius_m <= 0.0 || falloff <= 0.0 {
        return arcs;
    }
    let mut visited = vec![primary_target_id];
    let mut anchor_id = primary_target_id;
    let mut anchor_pos = primary_point;
    let mut hop_dmg = primary_damage;

    for hop in 1..=max_jumps {
        hop_dmg *= falloff;
        let next_idx = targets
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.entity_id != shooter_id && t.health > 0.0 && !visited.contains(&t.entity_id)
            })
            .filter_map(|(idx, t)| {
                let delta = t.center - anchor_pos;
                let dist = delta.length();
                if dist <= 1e-5 || dist > radius_m {
                    return None;
                }
                let dir = delta / dist;
                if is_ray_occluded(anchor_pos, dir, dist, shooter_id, obstacles, barriers) {
                    return None;
                }
                Some((dist, idx))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, idx)| idx);

        let Some(idx) = next_idx else {
            break;
        };
        let tgt = &mut targets[idx];
        tgt.health = (tgt.health - hop_dmg).max(0.0);
        let arc = VoyagerChainZapArc {
            hop,
            source_target_id: anchor_id,
            target_id: tgt.entity_id,
            from_pos: anchor_pos,
            to_pos: tgt.center,
            damage: hop_dmg,
            killed: tgt.health <= 0.0,
        };
        visited.push(tgt.entity_id);
        anchor_id = tgt.entity_id;
        anchor_pos = tgt.center;
        arcs.push(arc);
    }
    arcs
}

/// Applies or refreshes a flame burn DoT stack (capped at `3` stacks) and returns active stack count.
fn apply_burn_stack(
    burns: &mut Vec<VoyagerBurnState>,
    target_id: u64,
    dps: f32,
    duration_s: f32,
) -> u8 {
    if let Some(existing) = burns.iter_mut().find(|b| b.target_id == target_id) {
        existing.stacks = existing.stacks.saturating_add(1).min(3);
        existing.remaining_s = existing.remaining_s.max(duration_s);
        existing.dps = existing.dps.max(dps);
        existing.stacks
    } else {
        burns.push(VoyagerBurnState {
            target_id,
            remaining_s: duration_s,
            dps,
            stacks: 1,
        });
        1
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

    fn write_u64(&mut self, v: u64) {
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
        assert!(
            start_ev
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::ReloadStarted { tactical: true, .. }))
        );

        let tac_ticks =
            (carbine.spec.tactical_reload_s * (VOYAGER_SIM_HZ as f32)).ceil() as u32 + 2;
        let mut completed_tac = false;
        for _ in 0..tac_ticks {
            let evs = carbine.tick_120hz(VoyagerWeaponInput::default());
            if evs.iter().any(|e| {
                matches!(
                    e,
                    VoyagerWeaponEvent::ReloadCompleted {
                        tactical: true,
                        mag_rounds: 30,
                        chambered: true,
                        reserve_ammo: 89
                    }
                )
            }) {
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

        let rem_ticks = ((carbine.spec.empty_reload_s - carbine.spec.tactical_reload_s)
            * (VOYAGER_SIM_HZ as f32))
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
        assert!(
            (12..=13).contains(&auto_shots),
            "expected ~12 shots/s at 720 RPM, got {auto_shots}"
        );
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
            assert!(
                sway <= prev_sway + 1e-3,
                "higher optics must tighten sway scale"
            );
            prev_fov = fov;
            prev_sway = sway;

            if matches!(
                optic,
                VoyagerOpticSpec::Acog4x
                    | VoyagerOpticSpec::Variable6x
                    | VoyagerOpticSpec::Sniper8x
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
            if evs.iter().any(|e| {
                matches!(
                    e,
                    BallisticEvent::Ricocheted {
                        material: SurfaceMaterial::Metal,
                        ..
                    }
                )
            }) {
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
        assert!(matches!(
            stance.locomotion.mode,
            LocomotionMode::Sliding { .. }
        ));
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
        assert!(matches!(
            stance.locomotion.mode,
            LocomotionMode::Traversing { .. }
        ));

        for _ in 0..70 {
            stance.tick_120hz(VoyagerStanceInput::default());
        }
        assert!(matches!(
            stance.locomotion.mode,
            LocomotionMode::Grounded { .. }
        ));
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
                                muzzle_position: stance.locomotion.position
                                    + Vec3::new(0.0, s_mods.eye_height_m, 0.0),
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
        assert!(
            auto_evs
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
        );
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
            if evs.iter().any(|e| {
                matches!(
                    e,
                    VoyagerGadgetEvent::Detonated {
                        kind: VoyagerGadgetKind::FragGrenade,
                        ..
                    }
                )
            }) {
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

    #[test]
    fn all_10_voyager_firearms_hmg_armor_vuln_and_launcher_splash_impulse() {
        assert_eq!(VoyagerWeaponArchetype::VOYAGER_FIREARMS.len(), 10);
        assert_eq!(VoyagerWeaponArchetype::ALL.len(), 14);
        for arch in VoyagerWeaponArchetype::ALL {
            let spec = arch.spec();
            assert_eq!(spec.archetype, arch);
            assert!(spec.rpm > 0.0);
            assert!(spec.muzzle_speed_mps > 0.0);
        }

        // Verify exact UE specs for expanded firearms.
        assert_eq!(
            VoyagerWeaponArchetype::BlastPistol.spec().magazine_capacity,
            12
        );
        assert_eq!(VoyagerWeaponArchetype::BlastPistol.spec().base_damage, 50.0);
        assert_eq!(
            VoyagerWeaponArchetype::ElectricGun.spec().magazine_capacity,
            100
        );
        assert_eq!(
            VoyagerWeaponArchetype::FlameThrower
                .spec()
                .magazine_capacity,
            70
        );
        assert_eq!(
            VoyagerWeaponArchetype::PlasmaRifle.spec().magazine_capacity,
            15
        );
        assert_eq!(
            VoyagerWeaponArchetype::PlasmaRifle.spec().muzzle_speed_mps,
            300.0
        );
        assert_eq!(
            VoyagerWeaponArchetype::SniperRifle.spec().base_damage,
            233.0
        );

        // HeavyMachineGun: 50-rd open belt + 20x armor vulnerability multiplier.
        let mut hmg = VoyagerWeaponController::new(VoyagerWeaponArchetype::HeavyMachineGun, 150);
        assert_eq!(hmg.total_loaded_rounds(), 50);
        assert!(!hmg.chambered);
        let hmg_fire = hmg.tick_120hz(VoyagerWeaponInput {
            trigger_held: true,
            ..Default::default()
        });
        assert!(
            hmg_fire
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
        );
        assert_eq!(hmg.total_loaded_rounds(), 49);

        let mut solver = VoyagerBallisticSolver::default();
        let mut hmg_projs = solver.spawn_shot_projectiles(
            &hmg.spec,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                aim_direction: Vec3::Z,
                tick: 0,
            },
            1,
            0.0,
        );
        let mut armor_target = [BallisticTarget {
            entity_id: 42,
            center: Vec3::new(0.0, 1.5, 0.7),
            radius: 0.35,
            hit_zone: HitZone::Vulnerable,
            surface: SurfaceMaterial::Metal,
            health: 700.0,
        }];
        let out = solver.step_voyager_projectile_120hz(
            1,
            &mut hmg_projs[0],
            &[],
            &mut armor_target,
            &mut [],
            None,
        );
        assert_eq!(out.hit_confirmations.len(), 1);
        let hit_dmg = out.hit_confirmations[0].damage;
        // 30 base dmg * 20.0 VulnMult = ~600 (minor quadratic drag over 0.35m).
        assert!(
            hit_dmg > 580.0 && hit_dmg <= 600.0,
            "expected ~600 20x HMG vuln dmg, got {hit_dmg}"
        );
        assert!((armor_target[0].health - (700.0 - hit_dmg)).abs() < 1e-3);

        // Launcher: 333 splash dmg, 5m radius, 70k radial impulse.
        let mut launcher = VoyagerWeaponController::new(VoyagerWeaponArchetype::Launcher, 15);
        assert_eq!(launcher.spec.magazine_capacity, 5);
        launcher.apply_tune_up(VoyagerWeaponTuneUpLevels {
            power_tier: 2,
            ammo_capacity_tier: 1,
            rate_of_fire_tier: 0,
            precision_tier: 0,
        });
        assert!(launcher.spec.base_damage > 333.0);
        assert!(launcher.spec.magazine_capacity > 5);

        let base_launcher = VoyagerWeaponArchetype::Launcher.spec();
        let mut rockets = solver.spawn_shot_projectiles(
            &base_launcher,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                aim_direction: Vec3::Z,
                tick: 2,
            },
            1,
            0.0,
        );
        let wall = [BallisticObstacle {
            center: Vec3::new(0.0, 1.5, 1.2),
            normal: Vec3::NEG_Z,
            face_radius: 5.0,
            thickness: 1.0,
            material: SurfaceMaterial::Concrete,
        }];
        let mut splash_targets = [
            BallisticTarget {
                entity_id: 10,
                center: Vec3::new(0.5, 1.5, 1.2), // 0.5m from blast (< inner 1.5m -> full 333)
                radius: 0.3,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 400.0,
            },
            BallisticTarget {
                entity_id: 11,
                center: Vec3::new(4.0, 1.5, 1.2), // 4.0m from blast (< 5m radius -> falloff dmg)
                radius: 0.3,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 400.0,
            },
            BallisticTarget {
                entity_id: 12,
                center: Vec3::new(6.2, 1.5, 1.2), // 6.2m (> 5m dmg radius, < 7m impulse radius)
                radius: 0.3,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 400.0,
            },
        ];
        let mut rocket_outcome = VoyagerBallisticOutcome::default();
        for t in 3..15_u64 {
            let step = solver.step_voyager_projectile_120hz(
                t,
                &mut rockets[0],
                &wall,
                &mut splash_targets,
                &mut [],
                None,
            );
            if !step.radial_blasts.is_empty() {
                rocket_outcome = step;
                break;
            }
        }
        assert_eq!(rocket_outcome.radial_blasts.len(), 1);
        let blast = &rocket_outcome.radial_blasts[0];
        assert!(
            (splash_targets[0].health - 67.0).abs() < 1e-3,
            "inner target takes 333 splash"
        );
        assert!(splash_targets[1].health < 400.0 && splash_targets[1].health > 100.0);
        assert!(
            (splash_targets[2].health - 400.0).abs() < 1e-3,
            "outside 5m takes 0 splash dmg"
        );
        let outer_hit = blast
            .hits
            .iter()
            .find(|h| h.target_id == 12)
            .expect("inside 7m impulse radius");
        assert!(
            outer_hit.impulse.length() > 14_000.0,
            "expected strong 70k-based radial impulse"
        );
    }

    #[test]
    fn electric_gun_beam_and_chain_zap_and_flamethrower_cone_dot() {
        let solver = VoyagerBallisticSolver::default();
        let electric_spec = VoyagerWeaponArchetype::ElectricGun.spec();

        // 3 targets chained within 6m each, plus a 4th outside 6m chain range.
        let mut chain_targets = [
            BallisticTarget {
                entity_id: 21,
                center: Vec3::new(0.0, 1.5, 10.0),
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 200.0,
            },
            BallisticTarget {
                entity_id: 22,
                center: Vec3::new(4.0, 1.5, 10.0),
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 200.0,
            },
            BallisticTarget {
                entity_id: 23,
                center: Vec3::new(8.0, 1.5, 10.0),
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 200.0,
            },
            BallisticTarget {
                entity_id: 24,
                center: Vec3::new(20.0, 1.5, 10.0),
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 200.0,
            },
        ];

        let beam_rep = solver.fire_electric_beam_and_chain_zap(
            1,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                aim_direction: Vec3::Z,
                tick: 1,
            },
            &electric_spec,
            0.25,
            &[],
            &mut chain_targets,
            &[],
        );
        assert!(beam_rep.primary_hit.is_some());
        assert_eq!(beam_rep.chain_arcs.len(), 2);
        assert_eq!(beam_rep.chain_arcs[0].target_id, 22);
        assert_eq!(beam_rep.chain_arcs[1].target_id, 23);
        assert!(beam_rep.chain_arcs[0].damage > beam_rep.chain_arcs[1].damage);
        assert!((chain_targets[3].health - 200.0).abs() < 1e-4);

        // EnergyBarrier blocks enemy beam completely.
        let enemy_barrier = [VoyagerEnergyBarrier {
            barrier_id: 99,
            owner_id: 2,
            center: Vec3::new(0.0, 1.5, 5.0),
            forward: Vec3::NEG_Z,
            half_width_m: 2.0,
            half_height_m: 1.5,
            remaining_s: 20.0,
            shield_health: 1500.0,
            max_shield_health: 1500.0,
            absorbed_projectiles: 0,
            absorbed_damage: 0.0,
            active: true,
        }];
        let blocked = solver.fire_electric_beam_and_chain_zap(
            2,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                aim_direction: Vec3::Z,
                tick: 2,
            },
            &electric_spec,
            0.25,
            &[],
            &mut chain_targets,
            &enemy_barrier,
        );
        assert!(blocked.blocked_by_barrier);
        assert!(blocked.primary_hit.is_none());

        // FlameThrower: negative gravity_scale (-0.04) rising gas + 0.5s lifespan + cone DoT.
        let flame_spec = VoyagerWeaponArchetype::FlameThrower.spec();
        let mut flame_solver = VoyagerBallisticSolver::default();
        let mut flame_projs = flame_solver.spawn_shot_projectiles(
            &flame_spec,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                aim_direction: Vec3::Z,
                tick: 3,
            },
            1,
            0.0,
        );
        assert!((flame_projs[0].gravity_scale - (-0.04)).abs() < 1e-6);
        assert!((flame_projs[0].max_lifetime - 0.5).abs() < 1e-6);
        for t in 1..40_u64 {
            flame_solver.step_projectile_120hz(t, &mut flame_projs[0], &[], &mut []);
        }
        // Buoyant upward rise + aerodynamic drag slowdown, then expires after 0.5s (60 ticks).
        assert!(flame_projs[0].position.y > 1.5);
        assert!(flame_projs[0].velocity.z < 23.0);
        for t in 40..70_u64 {
            flame_solver.step_projectile_120hz(t, &mut flame_projs[0], &[], &mut []);
        }
        assert!(!flame_projs[0].alive);

        let mut flame_targets = [
            BallisticTarget {
                entity_id: 31,
                center: Vec3::new(0.5, 1.5, 6.0),
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 150.0,
            },
            BallisticTarget {
                entity_id: 32,
                center: Vec3::new(8.0, 1.5, 4.0), // Outside 14 deg half-angle cone
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 150.0,
            },
        ];
        let mut burns = Vec::new();
        let cone_rep = flame_solver.step_flame_cone(
            10,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                aim_direction: Vec3::Z,
                tick: 10,
            },
            &flame_spec,
            0.1,
            &[],
            &mut flame_targets,
            &[],
            &mut burns,
        );
        assert_eq!(cone_rep.direct_hits.len(), 1);
        assert_eq!(burns.len(), 1);
        let hp_after_direct = flame_targets[0].health;
        assert!((flame_targets[1].health - 150.0).abs() < 1e-4);

        let mut total_dot_ticks = 0;
        for _ in 0..120 {
            let dot_ticks =
                VoyagerBallisticSolver::step_burn_dots(VOYAGER_DT, &mut burns, &mut flame_targets);
            total_dot_ticks += dot_ticks.len();
        }
        assert_eq!(total_dot_ticks, 120);
        assert!(flame_targets[0].health < hp_after_direct - 15.0);
    }

    #[test]
    fn mounted_gun_yaw_80_deg_clamp_and_overheat_cycle() {
        let mut gun = VoyagerMountedGun::new(Vec3::ZERO, Vec3::Z);

        // Request +135° yaw and -120° yaw; must clamp strictly to [-80°, +80°].
        for tick in 0..120_u64 {
            gun.tick_120hz(
                tick,
                VoyagerMountedGunInput {
                    operator_id: Some(7),
                    desired_yaw_deg: 135.0,
                    desired_pitch_deg: 12.0,
                    trigger_held: false,
                    ads_held: false,
                },
            );
        }
        assert!(
            (gun.yaw_deg - 80.0).abs() < 1e-3,
            "must clamp at +80 deg, got {}",
            gun.yaw_deg
        );

        for tick in 120..300_u64 {
            gun.tick_120hz(
                tick,
                VoyagerMountedGunInput {
                    operator_id: Some(7),
                    desired_yaw_deg: -120.0,
                    desired_pitch_deg: -10.0,
                    trigger_held: false,
                    ads_held: false,
                },
            );
        }
        assert!(
            (gun.yaw_deg - (-80.0)).abs() < 1e-3,
            "must clamp at -80 deg, got {}",
            gun.yaw_deg
        );

        // Sustained firing heats gun to HeatStatus::Overheated and locks out firing until cooled.
        let mut shots = 0_u32;
        let mut saw_overheated = false;
        for tick in 300..900_u64 {
            let evs = gun.tick_120hz(
                tick,
                VoyagerMountedGunInput {
                    operator_id: Some(7),
                    desired_yaw_deg: 0.0,
                    desired_pitch_deg: 0.0,
                    trigger_held: true,
                    ads_held: false,
                },
            );
            for ev in evs {
                match ev {
                    VoyagerMountedGunEvent::Fired { .. } => shots += 1,
                    VoyagerMountedGunEvent::Overheated => saw_overheated = true,
                    _ => {}
                }
            }
            if saw_overheated {
                break;
            }
        }
        assert!(saw_overheated);
        assert!(shots >= 25);
        assert_eq!(gun.heat_status, HeatStatus::Overheated);

        // Release trigger for 4.0s (480 ticks) -> cools below 0.25 back to Cool.
        for tick in 900..1380_u64 {
            let evs = gun.tick_120hz(
                tick,
                VoyagerMountedGunInput {
                    operator_id: Some(7),
                    desired_yaw_deg: 0.0,
                    desired_pitch_deg: 0.0,
                    trigger_held: false,
                    ads_held: false,
                },
            );
            assert!(
                !evs.iter()
                    .any(|e| matches!(e, VoyagerMountedGunEvent::Fired { .. }))
            );
        }
        assert_eq!(gun.heat_status, HeatStatus::Cool);
    }

    #[test]
    fn energy_comp_5_abilities_cooldowns_barrier_absorption_and_slam_shockwave() {
        let mut abilities = EnergyAbilityState::campaign_locked();
        assert!((abilities.energy - 100.0).abs() < 1e-5);
        let ctx = EnergyCastContext {
            caster_id: 1,
            team_id: 1,
            position: Vec3::ZERO,
            forward: Vec3::Z,
            dash_direction: Vec3::X,
        };
        let mut targets = [
            BallisticTarget {
                entity_id: 50,
                center: Vec3::new(0.0, 0.0, 3.0),
                radius: 0.5,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 300.0,
            },
            BallisticTarget {
                entity_id: 51,
                center: Vec3::new(0.0, 0.0, 10.0), // Outside 6.5m slam radius
                radius: 0.5,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 300.0,
            },
        ];

        // Slam is locked in campaign mode until 13,000 credits spent.
        assert_eq!(
            abilities.try_activate(EnergyAbilityKind::Slam, &ctx, &mut targets),
            Err(EnergyAbilityError::Locked {
                kind: EnergyAbilityKind::Slam,
                unlock_cost: 13_000,
            })
        );
        let mut credits = 15_000;
        abilities
            .unlock_with_credits(EnergyAbilityKind::Slam, &mut credits)
            .expect("15k credits must unlock Slam");
        assert_eq!(credits, 2_000);

        // Activate Dash (5 energy, 0s CD).
        let dash_evs = abilities
            .try_activate(EnergyAbilityKind::Dash, &ctx, &mut targets)
            .expect("Dash must succeed");
        assert!(
            dash_evs
                .iter()
                .any(|e| matches!(e, EnergyAbilityEvent::DashTriggered { .. }))
        );
        assert!((abilities.energy - 95.0).abs() < 1e-4);
        assert_eq!(abilities.cooldown_remaining(EnergyAbilityKind::Dash), 0.0);

        // Activate Slam (30 energy, 5s CD) -> radial shockwave damages target 50, skips 51.
        let slam_evs = abilities
            .try_activate(EnergyAbilityKind::Slam, &ctx, &mut targets)
            .expect("Slam must succeed");
        assert!(slam_evs.iter().any(|e| matches!(
            e,
            EnergyAbilityEvent::SlamShockwave { hits, .. } if hits.len() == 1 && hits[0].impulse.y > 0.0
        )));
        assert!((abilities.energy - 65.0).abs() < 1e-4);
        assert!(targets[0].health < 300.0);
        assert!((targets[1].health - 300.0).abs() < 1e-4);

        // Immediate second Slam rejected by 5.0s cooldown.
        assert!(matches!(
            abilities.try_activate(EnergyAbilityKind::Slam, &ctx, &mut targets),
            Err(EnergyAbilityError::OnCooldown {
                kind: EnergyAbilityKind::Slam,
                ..
            })
        ));

        // Deploy EnergyBarrier (30 energy, 60s CD, 30s duration) at z = 2.2m.
        let bar_evs = abilities
            .try_activate(EnergyAbilityKind::EnergyBarrier, &ctx, &mut targets)
            .expect("Barrier must deploy");
        assert!(
            bar_evs
                .iter()
                .any(|e| matches!(e, EnergyAbilityEvent::BarrierDeployed { .. }))
        );
        assert!((abilities.energy - 35.0).abs() < 1e-4);

        // InsufficientEnergy check: HealingProbe costs 70, only 35 remaining.
        assert!(matches!(
            abilities.try_activate(EnergyAbilityKind::HealingProbe, &ctx, &mut targets),
            Err(EnergyAbilityError::InsufficientEnergy {
                kind: EnergyAbilityKind::HealingProbe,
                ..
            })
        ));

        // Barrier absorbs incoming enemy projectile (owner_id = 2) while letting owner's pass (owner_id = 1).
        let mut solver = VoyagerBallisticSolver::default();
        let mut projectiles = vec![
            Projectile::new(
                101,
                2,
                Vec3::new(0.0, 1.15, 2.3),
                Vec3::NEG_Z,
                100.0,
                45.0,
                200.0,
            ),
            Projectile::new(
                102,
                1,
                Vec3::new(0.0, 1.15, 2.1),
                Vec3::Z,
                100.0,
                45.0,
                200.0,
            ),
        ];

        // Step 240 ticks (2.0s < 3.0s RefillStartDelay): energy stays at 35.0; enemy round absorbed!
        let mut absorbed_ev = false;
        for _ in 0..240 {
            let evs = abilities.step_120hz(&mut projectiles, &targets, &mut [], &mut solver);
            if evs
                .iter()
                .any(|e| matches!(e, EnergyAbilityEvent::BarrierAbsorbed(_)))
            {
                absorbed_ev = true;
            }
        }
        assert!(absorbed_ev);
        assert!(
            !projectiles[0].alive,
            "enemy projectile must be absorbed by EnergyBarrier"
        );
        assert!(
            projectiles[1].alive,
            "owner projectile must pass through own EnergyBarrier"
        );
        assert_eq!(abilities.active_barriers[0].absorbed_projectiles, 1);
        assert!(
            (abilities.energy - 35.0).abs() < 1e-3,
            "must not refill before 3.0s delay"
        );

        // Step 360 more ticks (total 5.0s = 3.0s delay + 2.0s refill at 10/s -> ~55.0 energy).
        for _ in 0..360 {
            abilities.step_120hz(&mut projectiles, &targets, &mut [], &mut solver);
        }
        assert!(
            (abilities.energy - 55.0).abs() < 0.35,
            "expected ~55 energy after 2s refill at 10/s, got {}",
            abilities.energy
        );
    }

    #[test]
    fn energy_comp_healing_probe_and_turret_companion_autonomous_burst() {
        let mut abilities = EnergyAbilityState::new();
        let mut solver = VoyagerBallisticSolver::default();
        let ctx = EnergyCastContext {
            caster_id: 1,
            team_id: 1,
            position: Vec3::ZERO,
            forward: Vec3::Z,
            dash_direction: Vec3::Z,
        };
        let mut allies = [
            VoyagerVitalActor {
                entity_id: 1,
                team_id: 1,
                position: Vec3::new(0.0, 0.0, 2.0), // Near probe at (0,0,1.5)
                health: 250.0,
                max_health: VOYAGER_MAIN_CHAR_MAX_HEALTH,
            },
            VoyagerVitalActor {
                entity_id: 2,
                team_id: 1,
                position: Vec3::new(15.0, 0.0, 0.0), // Outside 6.0m heal radius
                health: 250.0,
                max_health: VOYAGER_MAIN_CHAR_MAX_HEALTH,
            },
        ];
        let mut enemies = [BallisticTarget {
            entity_id: 80,
            center: Vec3::new(0.0, 0.85, 10.0),
            radius: 0.6,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 400.0,
        }];

        // Deploy HealingProbe (70 E, 15s duration) and TurretCompanion (30 E, 15s duration).
        abilities
            .try_activate(EnergyAbilityKind::HealingProbe, &ctx, &mut enemies)
            .expect("HealingProbe deploys");
        abilities
            .try_activate(EnergyAbilityKind::TurretCompanion, &ctx, &mut enemies)
            .expect("TurretCompanion deploys");
        assert!((abilities.energy - 0.0).abs() < 1e-4);

        let mut projectiles = Vec::new();
        let mut turret_shots = 0_u32;
        let mut heal_pulses = 0_u32;
        // Simulate 2.0 seconds (240 ticks at 120 Hz) and step turret projectiles against enemy.
        for tick in 0..240_u64 {
            let evs = abilities.step_120hz(&mut projectiles, &enemies, &mut allies, &mut solver);
            for ev in evs {
                match ev {
                    EnergyAbilityEvent::TurretBurstShot { .. } => turret_shots += 1,
                    EnergyAbilityEvent::HealingPulse { .. } => heal_pulses += 1,
                    _ => {}
                }
            }
            for proj in &mut projectiles {
                solver.step_projectile_120hz(tick, proj, &[], &mut enemies);
            }
        }
        assert!(heal_pulses >= 3);
        assert!(allies[0].health > 300.0, "in-range ally must heal");
        assert!(
            (allies[1].health - 250.0).abs() < 1e-4,
            "out-of-range ally must not heal"
        );
        assert!(
            turret_shots >= 6,
            "turret must fire multiple 3-round bursts, got {turret_shots}"
        );
        assert!(
            enemies[0].health < 400.0,
            "turret projectiles must damage target"
        );

        // Advance another 13.5 seconds so both 15.0s deployables self-destruct cleanly.
        for _ in 0..(13 * 120 + 60) {
            abilities.step_120hz(&mut projectiles, &enemies, &mut allies, &mut solver);
        }
        assert!(abilities.active_probes.is_empty());
        assert!(abilities.active_turrets.is_empty());
    }

    #[test]
    fn sticky_grenade_zero_restitution_attach_and_700_blast() {
        let sticky_spec = VoyagerGadgetKind::StickyGrenade.spec();
        assert_eq!(sticky_spec.restitution, 0.0);
        assert_eq!(sticky_spec.max_damage, 700.0);
        assert_eq!(sticky_spec.radius_m, 5.0);
        assert_eq!(sticky_spec.fuse_s, 3.0);

        let mut loadout = VoyagerGadgetLoadout::default();
        // Parabolic arc preview terminates cleanly at floor y=0.
        let arc = loadout.predict_throw_arc(
            VoyagerGadgetKind::StickyGrenade,
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::Z,
            240,
            1.0 / 30.0,
        );
        assert!(arc.len() > 3);
        assert!((arc.last().unwrap().y - 0.0).abs() < 1e-5);

        // 1. Floor sticky placement: zero bounce (`bounces == 0`, `stuck == true`), 700 dmg / 5m blast.
        loadout.tick_120hz(VoyagerGadgetInput {
            select_gadget: Some(VoyagerGadgetKind::StickyGrenade),
            use_or_cook_held: true,
            throw_origin: Vec3::new(0.0, 1.5, 0.0),
            throw_dir: Vec3::Z,
            owner_id: 1,
            ..Default::default()
        });
        loadout.tick_120hz(VoyagerGadgetInput {
            use_or_cook_held: false,
            throw_origin: Vec3::new(0.0, 1.5, 0.0),
            throw_dir: Vec3::new(0.0, -0.35, 1.0),
            owner_id: 1,
            ..Default::default()
        });

        let mut stuck_event = false;
        let mut blast_report: Option<VoyagerRadialBlastReport> = None;
        let mut targets = [
            BallisticTarget {
                entity_id: 71,
                center: Vec3::new(2.0, 0.5, 4.5), // Offset laterally from flight path, inside 5m blast radius
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 800.0,
            },
            BallisticTarget {
                entity_id: 72,
                center: Vec3::new(0.0, 0.5, 25.0), // Well outside 5.0m radius
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 800.0,
            },
        ];

        for _ in 0..380 {
            let (evs, blasts) = loadout.tick_with_world(
                VOYAGER_DT,
                VoyagerGadgetInput::default(),
                &[],
                &mut targets,
            );
            if evs.iter().any(|e| {
                matches!(
                    e,
                    VoyagerGadgetEvent::Stuck {
                        kind: VoyagerGadgetKind::StickyGrenade,
                        attached_target_id: None,
                        ..
                    }
                )
            }) {
                stuck_event = true;
                let active = &loadout.active_gadgets[0];
                assert_eq!(active.bounces, 0);
                assert_eq!(active.velocity, Vec3::ZERO);
                assert!(active.stuck);
            }
            if let Some(b) = blasts.into_iter().next() {
                blast_report = Some(b);
                break;
            }
        }
        assert!(
            stuck_event,
            "StickyGrenade must stick dead-stop on floor contact"
        );
        let blast = blast_report.expect("StickyGrenade must detonate after 3.0s fuse");
        assert_eq!(blast.damage_radius_m, 5.0);
        assert!(
            targets[0].health < 400.0,
            "target inside 5m radius must take heavy 700-scale dmg"
        );
        assert!(
            (targets[1].health - 800.0).abs() < 1e-4,
            "target outside 5m must take 0 dmg"
        );

        // 2. Target attachment (`BP_GrenadeAttached`): sticks to target 90 and tracks its movement.
        loadout.use_cooldown_s = 0.0;
        let mut attached_targets = [BallisticTarget {
            entity_id: 90,
            center: Vec3::new(0.0, 1.5, 2.0),
            radius: 0.6,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 900.0,
        }];
        loadout.tick_120hz(VoyagerGadgetInput {
            use_or_cook_held: true,
            throw_origin: Vec3::new(0.0, 1.5, 0.0),
            throw_dir: Vec3::Z,
            owner_id: 1,
            ..Default::default()
        });
        loadout.tick_120hz(VoyagerGadgetInput {
            use_or_cook_held: false,
            throw_origin: Vec3::new(0.0, 1.5, 0.0),
            throw_dir: Vec3::Z,
            owner_id: 1,
            ..Default::default()
        });

        let mut attached = false;
        let mut attached_detonated = false;
        for tick in 0..380_u32 {
            // Move target forward after initial stick window.
            if tick > 30 {
                attached_targets[0].center.x += 0.03;
            }
            let (evs, blasts) = loadout.tick_with_world(
                VOYAGER_DT,
                VoyagerGadgetInput::default(),
                &[],
                &mut attached_targets,
            );
            if evs.iter().any(|e| {
                matches!(
                    e,
                    VoyagerGadgetEvent::Stuck {
                        attached_target_id: Some(90),
                        ..
                    }
                )
            }) {
                attached = true;
            }
            if !blasts.is_empty() {
                attached_detonated = true;
                break;
            }
        }
        assert!(attached, "StickyGrenade must attach to struck target");
        assert!(attached_detonated);
        // Stuck at target center -> full 700.0 damage applied -> 900 - 700 = 200 HP!
        assert!((attached_targets[0].health - 200.0).abs() < 1e-3);
    }

    #[test]
    fn melee_weapons_combos_and_full_combat_determinism_digest() {
        assert_eq!(VoyagerMeleeKind::ALL.len(), 7);
        for kind in VoyagerMeleeKind::ALL {
            let spec = kind.spec();
            assert!(spec.damage_max >= spec.damage_min);
            assert!(!spec.combo_table.steps().is_empty());
        }

        let mut sword = VoyagerMeleeController::new(VoyagerMeleeKind::CyberBladeRed);
        let mut names = Vec::new();
        for _ in 0..400 {
            if let Some(swing) = sword.tick_120hz(true) {
                names.push(swing.step_name);
                if names.len() == 3 {
                    break;
                }
            }
        }
        assert_eq!(names, vec!["Attack1", "Attack2", "Whirlwind"]);

        // Explosive barrel blast verification (333 dmg, 5m radius).
        let mut barrel_targets = [BallisticTarget {
            entity_id: 300,
            center: Vec3::new(0.0, 0.5, 0.5),
            radius: 0.4,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 400.0,
        }];
        let barrel_rep = resolve_radial_blast(
            VoyagerBarrelKind::Plasma.blast_spec(),
            Vec3::ZERO,
            None,
            &mut barrel_targets,
        );
        assert_eq!(barrel_rep.hits.len(), 1);
        assert!((barrel_targets[0].health - 67.0).abs() < 1e-3);

        // Full combat digest determinism including EnergyAbilityState + VoyagerMountedGun.
        let w = VoyagerWeaponController::new(VoyagerWeaponArchetype::PlasmaRifle, 60);
        let s = VoyagerTacticalStance::default();
        let g = VoyagerGadgetLoadout::default();
        let c = VoyagerCombatCondition::default();
        let a = EnergyAbilityState::default();
        let m = VoyagerMountedGun::default();
        let d1 = voyager_full_combat_digest(&w, &s, &g, &c, &a, Some(&m), true);
        let d2 = voyager_full_combat_digest(&w, &s, &g, &c, &a, Some(&m), true);
        let d_no_mount = voyager_full_combat_digest(&w, &s, &g, &c, &a, None, true);
        assert_eq!(d1, d2);
        assert_ne!(d1, d_no_mount);
    }

    #[test]
    fn inline_projectile_meta_100k_shots_zero_leak_across_step_and_absorb() {
        let mut solver = VoyagerBallisticSolver::default();
        let carbine = VoyagerWeaponArchetype::Carbine.spec();
        let hmg = VoyagerWeaponArchetype::HeavyMachineGun.spec();
        let base_size = std::mem::size_of_val(&solver);
        assert!(solver.recent_meta.is_empty());

        // 50,000 shots stepped via step_projectile_120hz (previously leaked 50k BTreeMap entries).
        for i in 0..50_000u64 {
            let mut projs = solver.spawn_shot_projectiles(
                &carbine,
                VoyagerShotOrigin {
                    shooter_id: 1,
                    muzzle_position: Vec3::ZERO,
                    aim_direction: Vec3::Z,
                    tick: i,
                },
                i as u32,
                0.0,
            );
            assert_eq!(projs.len(), 1);
            let inline_meta = VoyagerBallisticSolver::projectile_meta_of(&projs[0]);
            assert_eq!(
                inline_meta.map(|m| m.archetype),
                Some(VoyagerWeaponArchetype::Carbine)
            );
            // Downstream caller parity: live lookup returns exact spawned metadata.
            assert_eq!(solver.projectile_meta(projs[0].id), inline_meta);
            let _ = solver.step_projectile_120hz(i, &mut projs[0], &[], &mut []);
        }

        // 50,000 shots absorbed by an energy barrier via absorb_projectiles (previously leaked 50k).
        for i in 0..50_000u64 {
            let mut projs = solver.spawn_shot_projectiles(
                &hmg,
                VoyagerShotOrigin {
                    shooter_id: 99,
                    muzzle_position: Vec3::new(0.0, 1.5, 0.0),
                    aim_direction: Vec3::Z,
                    tick: i,
                },
                i as u32,
                0.0,
            );
            let inline_meta = projs[0].voyager_meta;
            assert_eq!(
                inline_meta.map(|m| m.vulnerable_damage_multiplier),
                Some(hmg.vulnerable_damage_multiplier)
            );
            assert_eq!(solver.projectile_meta(projs[0].id), inline_meta);
            let mut barrier = VoyagerEnergyBarrier {
                barrier_id: 1,
                owner_id: 1,
                center: Vec3::new(0.0, 1.5, 0.4),
                forward: Vec3::NEG_Z,
                half_width_m: 2.0,
                half_height_m: 2.0,
                remaining_s: 10.0,
                shield_health: 500.0,
                max_shield_health: 500.0,
                absorbed_projectiles: 0,
                absorbed_damage: 0.0,
                active: true,
            };
            let absorbed = barrier.absorb_projectiles(VOYAGER_DT, &mut projs);
            assert_eq!(absorbed.len(), 1);
            assert!(!projs[0].alive);
        }

        assert_eq!(solver.next_projectile_id, 100_001);
        assert_eq!(std::mem::size_of_val(&solver), base_size);
        // Strictly O(1) bounded ring cache: never exceeds RECENT_META_CAP and evicts ancient IDs.
        assert_eq!(solver.recent_meta.len(), RECENT_META_CAP);
        assert!(solver.recent_meta.capacity() <= RECENT_META_CAP);
        assert_eq!(solver.projectile_meta(1), None);
        assert_eq!(
            solver.projectile_meta(100_000).map(|m| m.archetype),
            Some(VoyagerWeaponArchetype::HeavyMachineGun)
        );
    }

    #[test]
    fn vulnerable_hitzone_match_does_not_corrupt_sibling_torso_hitbox() {
        let mut solver = VoyagerBallisticSolver::with_gravity(Vec3::ZERO);
        let hmg = VoyagerWeaponArchetype::HeavyMachineGun.spec();
        let mut projs = solver.spawn_shot_projectiles(
            &hmg,
            VoyagerShotOrigin {
                shooter_id: 1,
                muzzle_position: Vec3::new(0.0, 2.0, 0.0),
                aim_direction: Vec3::Z,
                tick: 0,
            },
            1,
            0.0,
        );
        // Same entity_id = 42 has Torso at index 0 (off-ray) and Vulnerable at index 1 (on-ray).
        let mut targets = [
            BallisticTarget {
                entity_id: 42,
                center: Vec3::new(0.0, 0.5, 1.0),
                radius: 0.35,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 1000.0,
            },
            BallisticTarget {
                entity_id: 42,
                center: Vec3::new(0.0, 2.0, 1.0),
                radius: 0.35,
                hit_zone: HitZone::Vulnerable,
                surface: SurfaceMaterial::Metal,
                health: 700.0,
            },
        ];

        let out = solver.step_voyager_projectile_120hz(
            1,
            &mut projs[0],
            &[],
            &mut targets,
            &mut [],
            None,
        );
        assert_eq!(out.hit_confirmations.len(), 1);
        assert_eq!(out.hit_confirmations[0].hit_zone, HitZone::Vulnerable);
        let dmg = out.hit_confirmations[0].damage;
        assert!(dmg > 580.0 && dmg <= 600.0, "expected ~600 20x HMG vuln dmg, got {dmg}");
        // Torso hitbox on the same entity_id MUST remain completely untouched!
        assert_eq!(
            targets[0].health, 1000.0,
            "sibling Torso hitbox was corrupted: {}",
            targets[0].health
        );
        // Vulnerable hitbox MUST receive the exact 20x damage.
        assert!(
            (targets[1].health - (700.0 - dmg)).abs() < 1e-3,
            "Vulnerable hitbox health mismatch: got {}, expected {}",
            targets[1].health,
            700.0 - dmg
        );
    }

    #[test]
    fn hit_flinch_analytical_spring_converges_at_dt_0_1_and_guards_impulse_dir() {
        let mut cond = VoyagerCombatCondition::default();
        cond.apply_hit_flinch(50.0, Vec2::X);
        assert!(cond.flinch_angles_deg.x > 0.0);
        assert!(cond.flinch_angles_deg.is_finite());

        for tick in 0..60 {
            cond.tick(0.1, VoyagerCombatConditionInput::default());
            assert!(
                cond.flinch_angles_deg.is_finite() && cond.flinch_velocity_deg.is_finite(),
                "flinch diverged at dt=0.1 tick {tick}: angle={:?}, vel={:?}",
                cond.flinch_angles_deg,
                cond.flinch_velocity_deg
            );
        }
        assert_eq!(cond.flinch_angles_deg, Vec2::ZERO);
        assert_eq!(cond.flinch_velocity_deg, Vec2::ZERO);

        // Non-finite and extreme impulse directions must never poison state.
        for bad_dir in [
            Vec2::NAN,
            Vec2::INFINITY,
            Vec2::NEG_INFINITY,
            Vec2::new(f32::MAX, f32::MAX),
            Vec2::ZERO,
        ] {
            let mut c = VoyagerCombatCondition::default();
            c.apply_hit_flinch(50.0, bad_dir);
            assert!(
                c.flinch_angles_deg.is_finite() && c.flinch_velocity_deg.is_finite(),
                "bad_dir={bad_dir:?} poisoned flinch"
            );
            for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
                c.tick(bad_dt, VoyagerCombatConditionInput::default());
                assert!(c.flinch_angles_deg.is_finite() && c.flinch_velocity_deg.is_finite());
            }
            for _ in 0..60 {
                c.tick(0.1, VoyagerCombatConditionInput::default());
            }
            assert_eq!(c.flinch_angles_deg, Vec2::ZERO);
        }
    }

    #[test]
    fn perf_bench_lag_comp_320x128_and_100proj_x_64targets() {
        use std::collections::{BTreeMap, VecDeque};
        use std::hint::black_box;
        use std::time::Instant;

        use crate::ballistics::HitboxHistoryFrame;

        const ENTITIES: u64 = 80;
        const FRAMES: usize = 128;
        const ZONES: [HitZone; 4] = [
            HitZone::Head,
            HitZone::Torso,
            HitZone::Limb,
            HitZone::Vulnerable,
        ];
        #[cfg(debug_assertions)]
        const REWIND_ITERS: usize = 16;
        #[cfg(not(debug_assertions))]
        const REWIND_ITERS: usize = 512;
        #[cfg(debug_assertions)]
        const PROJ_TICKS: u64 = 6;
        #[cfg(not(debug_assertions))]
        const PROJ_TICKS: u64 = 60;

        let make_frame_targets = |tick: u64| -> Vec<BallisticTarget> {
            let mut out = Vec::with_capacity((ENTITIES as usize) * ZONES.len());
            let shift = (tick as f32) * 0.05;
            for e in (1..=ENTITIES).rev() {
                for (zi, &zone) in ZONES.iter().enumerate() {
                    out.push(BallisticTarget {
                        entity_id: e,
                        center: Vec3::new(
                            (e as f32) * 1.5 + shift,
                            1.0 + (zi as f32) * 0.35,
                            20.0 + ((e % 7) as f32) * 2.0,
                        ),
                        radius: 0.25,
                        hit_zone: zone,
                        surface: SurfaceMaterial::Flesh,
                        health: 100.0,
                    });
                }
            }
            out
        };

        // --- BEFORE baseline: legacy VecDeque linear scan + O(N^2) lerp + alloc ---
        // Steady-state sorted target list matching live ECS/sandbox entity order.
        let mut sorted_targets = make_frame_targets(0);
        sorted_targets.sort_unstable_by_key(|t| (t.entity_id, t.hit_zone));
        let mut legacy_frames: VecDeque<HitboxHistoryFrame> = VecDeque::with_capacity(FRAMES);
        let t_rec_before = Instant::now();
        for f in 0..(FRAMES * 2) {
            if legacy_frames.len() >= FRAMES {
                legacy_frames.pop_front();
            }
            legacy_frames.push_back(HitboxHistoryFrame {
                tick: (f as u64) * 2,
                targets: sorted_targets.clone(),
            });
        }
        let rec_before = t_rec_before.elapsed();

        let mut legacy_moving: VecDeque<HitboxHistoryFrame> = VecDeque::with_capacity(FRAMES);
        for f in 0..FRAMES {
            let tick = 256 + (f as u64) * 2;
            legacy_moving.push_back(HitboxHistoryFrame {
                tick,
                targets: make_frame_targets(tick),
            });
        }
        let legacy_rewind = |frames: &VecDeque<HitboxHistoryFrame>,
                             target_tick: u64,
                             origin: Vec3,
                             dir: Vec3,
                             max_dist: f32|
         -> Option<(f32, u64)> {
            let sampled: Vec<BallisticTarget> = (0..frames.len().saturating_sub(1))
                .find_map(|i| {
                    let a = &frames[i];
                    let b = &frames[i + 1];
                    if a.tick < target_tick && target_tick < b.tick {
                        let alpha = (target_tick - a.tick) as f32 / (b.tick - a.tick) as f32;
                        let mut out = Vec::with_capacity(a.targets.len());
                        for ta in &a.targets {
                            let mut interp = *ta;
                            if let Some(tb) = b.targets.iter().find(|t| {
                                t.entity_id == ta.entity_id && t.hit_zone == ta.hit_zone
                            }) {
                                interp.center = ta.center.lerp(tb.center, alpha);
                            }
                            out.push(interp);
                        }
                        Some(out)
                    } else {
                        None
                    }
                })?;
            let mut best: Option<(f32, u64)> = None;
            for tgt in &sampled {
                if tgt.health <= 0.0 {
                    continue;
                }
                if let Some((t, _)) =
                    intersect_segment_sphere_t(origin, dir, max_dist, tgt.center, tgt.radius)
                    && best.is_none_or(|(bt, _)| t < bt)
                {
                    best = Some((t, tgt.entity_id));
                }
            }
            best
        };

        let t_rew_before = Instant::now();
        let mut legacy_hits = 0usize;
        for q in 0..REWIND_ITERS {
            let query_tick = 257 + ((q % (FRAMES - 1)) as u64) * 2;
            let shift = (query_tick as f32) * 0.05;
            let origin = Vec3::new(40.0 * 1.5 + shift, 1.0, 0.0);
            if let Some(hit) = legacy_rewind(
                &legacy_moving,
                black_box(query_tick),
                black_box(origin),
                black_box(Vec3::Z),
                100.0,
            ) {
                black_box(hit);
                legacy_hits += 1;
            }
        }
        let rew_before = t_rew_before.elapsed();
        assert_eq!(legacy_hits, REWIND_ITERS);

        // --- AFTER: binary-search + sorted slots + zero-alloc streaming rewind ---
        let mut ring = HitboxHistoryRing::new(FRAMES);
        let t_rec_after = Instant::now();
        for f in 0..(FRAMES * 2) {
            ring.record_tick_slice((f as u64) * 2, &sorted_targets);
        }
        let rec_after = t_rec_after.elapsed();

        let mut moving_ring = HitboxHistoryRing::new(FRAMES);
        for f in 0..FRAMES {
            let tick = 256 + (f as u64) * 2;
            moving_ring.record_tick(tick, make_frame_targets(tick));
        }

        let t_rew_after = Instant::now();
        let mut after_hits = 0usize;
        for q in 0..REWIND_ITERS {
            let query_tick = 257 + ((q % (FRAMES - 1)) as u64) * 2;
            let shift = (query_tick as f32) * 0.05;
            let origin = Vec3::new(40.0 * 1.5 + shift, 1.0, 0.0);
            if let Some(hit) = moving_ring.rewind_raycast(
                black_box(query_tick),
                black_box(origin),
                black_box(Vec3::Z),
                100.0,
                35.0,
            ) {
                black_box(hit.damage);
                after_hits += 1;
            }
        }
        let rew_after = t_rew_after.elapsed();
        assert_eq!(after_hits, REWIND_ITERS);

        // --- 2. 100 projectiles x 64 targets: BEFORE (BTreeMap + targets.to_vec()) vs AFTER ---
        let spec = VoyagerWeaponArchetype::Carbine.spec();
        let make_100_projs = |solver: &mut VoyagerBallisticSolver| -> Vec<Projectile> {
            let mut projs = Vec::with_capacity(100);
            for i in 0..100u64 {
                let spawned = solver.spawn_shot_projectiles(
                    &spec,
                    VoyagerShotOrigin {
                        shooter_id: 1,
                        muzzle_position: Vec3::new((i as f32) * 0.1, 1.5, 0.0),
                        aim_direction: Vec3::Z,
                        tick: 0,
                    },
                    i as u32,
                    0.0,
                );
                projs.extend(spawned);
            }
            projs
        };
        let make_64_targets = || -> Vec<BallisticTarget> {
            (0..64u64)
                .map(|i| BallisticTarget {
                    entity_id: 1000 + i,
                    center: Vec3::new(20.0 + (i as f32) * 0.8, 1.5, 15.0 + (i as f32) * 0.5),
                    radius: 0.35,
                    hit_zone: HitZone::Torso,
                    surface: SurfaceMaterial::Flesh,
                    health: 100.0,
                })
                .collect()
        };

        // BEFORE simulation: BTreeMap lookup + targets.to_vec() per projectile step.
        let mut before_solver = VoyagerBallisticSolver::default();
        let mut before_projs = make_100_projs(&mut before_solver);
        let mut before_meta: BTreeMap<u64, VoyagerProjectileMeta> = BTreeMap::new();
        for p in &before_projs {
            before_meta.insert(p.id, VoyagerProjectileMeta::from_spec(&spec));
        }
        let mut before_targets = make_64_targets();
        let t_proj_before = Instant::now();
        let mut before_steps = 0usize;
        for tick in 1..=PROJ_TICKS {
            for proj in &mut before_projs {
                let meta = before_meta.get(&proj.id).copied().unwrap_or_default();
                let pre = black_box(before_targets.to_vec());
                let evs = before_solver.inner.step_projectile(
                    tick,
                    proj,
                    VOYAGER_DT,
                    &[],
                    &mut before_targets,
                );
                black_box((meta.splash_radius_m, pre.len(), evs.len()));
                before_steps += 1;
            }
        }
        let proj_before = t_proj_before.elapsed();

        // AFTER: inline VoyagerProjectileMeta + zero targets clone.
        let mut after_solver = VoyagerBallisticSolver::default();
        let mut after_projs = make_100_projs(&mut after_solver);
        let mut after_targets = make_64_targets();
        let mut barriers = Vec::new();
        let t_proj_after = Instant::now();
        let mut after_steps = 0usize;
        for tick in 1..=PROJ_TICKS {
            for proj in &mut after_projs {
                let out = after_solver.step_voyager_projectile_120hz(
                    tick,
                    proj,
                    &[],
                    &mut after_targets,
                    &mut barriers,
                    None,
                );
                black_box(out.events.len());
                after_steps += 1;
            }
        }
        let proj_after = t_proj_after.elapsed();
        assert_eq!(before_steps, after_steps);

        println!(
            "PERF_BENCH_COMPARE\n  record_256x320:  BEFORE={:.3}ms ({:.2}us/f) -> AFTER={:.3}ms ({:.2}us/f) ({:.2}x)\n  rewind_{REWIND_ITERS}x320x128: BEFORE={:.3}ms ({:.2}us/q) -> AFTER={:.3}ms ({:.2}us/q) ({:.2}x)\n  step_{after_steps}_100px64t: BEFORE={:.3}ms ({:.2}us/s) -> AFTER={:.3}ms ({:.2}us/s) ({:.2}x)",
            rec_before.as_secs_f64() * 1e3,
            rec_before.as_secs_f64() * 1e6 / ((FRAMES * 2) as f64),
            rec_after.as_secs_f64() * 1e3,
            rec_after.as_secs_f64() * 1e6 / ((FRAMES * 2) as f64),
            rec_before.as_secs_f64() / rec_after.as_secs_f64().max(1e-12),
            rew_before.as_secs_f64() * 1e3,
            rew_before.as_secs_f64() * 1e6 / (REWIND_ITERS as f64),
            rew_after.as_secs_f64() * 1e3,
            rew_after.as_secs_f64() * 1e6 / (REWIND_ITERS as f64),
            rew_before.as_secs_f64() / rew_after.as_secs_f64().max(1e-12),
            proj_before.as_secs_f64() * 1e3,
            proj_before.as_secs_f64() * 1e6 / (after_steps as f64),
            proj_after.as_secs_f64() * 1e3,
            proj_after.as_secs_f64() * 1e6 / (after_steps as f64),
            proj_before.as_secs_f64() / proj_after.as_secs_f64().max(1e-12),
        );
    }

    #[test]
    fn voyager_barrier_behind_penetrated_wood_blocks_projectile_in_same_tick() {
        let mut solver = VoyagerBallisticSolver {
            inner: BallisticSolver::with_gravity(Vec3::ZERO),
            ..VoyagerBallisticSolver::default()
        };
        let wood_cover = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 1.0),
            normal: Vec3::NEG_Z,
            face_radius: 2.0,
            thickness: 0.05,
            material: SurfaceMaterial::Wood,
        };
        let mut barriers = vec![VoyagerEnergyBarrier {
            barrier_id: 501,
            owner_id: 99,
            center: Vec3::new(0.0, 0.0, 2.5),
            forward: Vec3::NEG_Z,
            half_width_m: 3.0,
            half_height_m: 3.0,
            remaining_s: 10.0,
            shield_health: 500.0,
            max_shield_health: 500.0,
            absorbed_projectiles: 0,
            absorbed_damage: 0.0,
            active: true,
        }];
        let mut targets = vec![BallisticTarget {
            entity_id: 99,
            center: Vec3::new(0.0, 0.0, 4.0),
            radius: 0.35,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 100.0,
        }];
        let mut proj = Projectile::new(701, 1, Vec3::ZERO, Vec3::Z, 900.0, 40.0, 500.0);
        proj.drag_k = 0.0;

        let out = solver.step_voyager_projectile_120hz(
            1,
            &mut proj,
            std::slice::from_ref(&wood_cover),
            &mut targets,
            &mut barriers,
            None,
        );

        assert!(!proj.alive, "barrier behind penetrated cover must stop round");
        assert_eq!(out.barrier_absorptions.len(), 1, "barrier must absorb penetrated round: {out:?}");
        assert_eq!(barriers[0].absorbed_projectiles, 1);
        assert!(barriers[0].absorbed_damage > 30.0 && barriers[0].absorbed_damage < 40.0);
        assert!(out.hit_confirmations.is_empty(), "target behind barrier must not be hit");
        assert_eq!(targets[0].health, 100.0, "target health must remain untouched");
        assert!(
            out.events
                .iter()
                .any(|e| matches!(e, BallisticEvent::Penetrated { material: SurfaceMaterial::Wood, .. })),
            "wood penetration event before barrier impact must be preserved"
        );
    }

    #[test]
    fn voyager_barrier_along_ricochet_path_blocks_reflected_round_in_same_tick() {
        let mut solver = VoyagerBallisticSolver {
            inner: BallisticSolver::with_gravity(Vec3::ZERO),
            ..VoyagerBallisticSolver::default()
        };
        let angle = 10.0_f32.to_radians();
        let metal_plate = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 1.0),
            normal: Vec3::Y,
            face_radius: 5.0,
            thickness: 0.5,
            material: SurfaceMaterial::Metal,
        };
        let start_y = angle.tan();
        let dir = Vec3::new(0.0, -angle.sin(), angle.cos());
        // Barrier sits strictly along the post-ricochet ray at z=2.0 (completely missed by the initial downward ray).
        let mut barriers = vec![VoyagerEnergyBarrier {
            barrier_id: 502,
            owner_id: 99,
            center: Vec3::new(0.0, angle.tan(), 2.0),
            forward: Vec3::NEG_Z,
            half_width_m: 3.0,
            half_height_m: 0.5,
            remaining_s: 10.0,
            shield_health: 500.0,
            max_shield_health: 500.0,
            absorbed_projectiles: 0,
            absorbed_damage: 0.0,
            active: true,
        }];
        let mut targets = vec![BallisticTarget {
            entity_id: 99,
            center: Vec3::new(0.0, 2.0 * angle.tan(), 3.0),
            radius: 0.25,
            hit_zone: HitZone::Head,
            surface: SurfaceMaterial::Flesh,
            health: 100.0,
        }];
        let mut proj = Projectile::new(702, 1, Vec3::new(0.0, start_y, 0.0), dir, 900.0, 40.0, 600.0);
        proj.drag_k = 0.0;

        let out = solver.step_voyager_projectile_120hz(
            1,
            &mut proj,
            std::slice::from_ref(&metal_plate),
            &mut targets,
            &mut barriers,
            None,
        );

        assert!(!proj.alive, "barrier on ricochet ray must stop projectile");
        assert_eq!(out.barrier_absorptions.len(), 1, "barrier must absorb ricocheted round: {out:?}");
        assert_eq!(barriers[0].absorbed_projectiles, 1);
        assert!(out.hit_confirmations.is_empty(), "target behind ricochet barrier must stay unharmed");
        assert_eq!(targets[0].health, 100.0);
        assert!(
            out.events
                .iter()
                .any(|e| matches!(e, BallisticEvent::Ricocheted { material: SurfaceMaterial::Metal, .. })),
            "ricochet event prior to barrier absorption must be preserved"
        );
    }

    #[test]
    fn voyager_penetration_hits_target_behind_cover_with_hit_confirmation_in_same_tick() {
        let mut solver = VoyagerBallisticSolver {
            inner: BallisticSolver::with_gravity(Vec3::ZERO),
            ..VoyagerBallisticSolver::default()
        };
        let wood_cover = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 1.0),
            normal: Vec3::NEG_Z,
            face_radius: 2.0,
            thickness: 0.05,
            material: SurfaceMaterial::Wood,
        };
        let mut targets = vec![BallisticTarget {
            entity_id: 99,
            center: Vec3::new(0.0, 0.0, 3.0),
            radius: 0.35,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 100.0,
        }];
        let mut barriers = Vec::new();
        let mut proj = Projectile::new(703, 1, Vec3::ZERO, Vec3::Z, 900.0, 40.0, 500.0);
        proj.drag_k = 0.0;

        let out = solver.step_voyager_projectile_120hz(
            1,
            &mut proj,
            std::slice::from_ref(&wood_cover),
            &mut targets,
            &mut barriers,
            None,
        );

        assert!(!proj.alive);
        assert_eq!(out.hit_confirmations.len(), 1, "must confirm target hit behind cover in same tick: {out:?}");
        assert!(targets[0].health < 100.0);
        assert!(
            out.events
                .iter()
                .any(|e| matches!(e, BallisticEvent::Penetrated { .. }))
        );
    }
}
