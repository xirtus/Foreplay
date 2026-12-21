// SPDX-License-Identifier: MPL-2.0
//! Ranged weapon arsenal, ballistics, hit detection, and `.fpa` weapon rig loader for Oxide.
//!
//! Pure Rust + `bevy_math` (`#![forbid(unsafe_code)]`) simulation module covering:
//! - [`OxideWeaponKind::Pistol`] (`SKM_Pistol.fpa`): 9mm, 15-round mag, semi-auto, 28 dmg.
//! - [`OxideWeaponKind::Rifle`] (`SKM_Rifle.fpa`): 7.62mm, 30-round mag, full-auto, 34 dmg.
//! - [`OxideWeaponKind::Shotgun`] (`SKM_Shotgun.fpa`): 12-gauge buckshot, 8-shell tube, 8-pellet spread, 16x8 dmg.
//! - [`OxideWeaponKind::Bow`] (`SKM_Bow_Legend.fpa`): arrows, draw-charge multiplier, parabolic drop, 45-85 dmg.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::error::Error;
use std::f32::consts::TAU;
use std::fmt;
use std::path::{Path, PathBuf};

use bevy_math::{Mat4, Quat, Vec2, Vec3};

const MAX_ACTIVE_PROJECTILES: usize = 256;
const FPSKIN01_STRIDE: usize = 64;
const FPSKIN02_STRIDE: usize = 80;
const FPSKIN_MAX_BONES: usize = 1024;
const FPSKIN_MAX_VERTS: usize = 1_000_000;
const FPSKIN_MAX_INDICES: usize = 6_000_000;
const FPSKIN_MAX_SECTIONS: usize = 256;

/// Ammunition types shared across Oxide ranged weapons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OxideAmmoKind {
    NineMm,
    SevenSixTwo,
    Buckshot,
    Arrow,
}

impl OxideAmmoKind {
    /// Ordered list of all Oxide ammunition types.
    pub const ALL: [Self; 4] = [Self::NineMm, Self::SevenSixTwo, Self::Buckshot, Self::Arrow];

    /// Dense array index `0..4`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::NineMm => 0,
            Self::SevenSixTwo => 1,
            Self::Buckshot => 2,
            Self::Arrow => 3,
        }
    }

    /// Human-readable display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NineMm => "9mm Rounds",
            Self::SevenSixTwo => "7.62mm Rounds",
            Self::Buckshot => "12G Buckshot",
            Self::Arrow => "Broadhead Arrows",
        }
    }

    /// Compact caliber/ammo label for HUD counters.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::NineMm => "9mm",
            Self::SevenSixTwo => "7.62mm",
            Self::Buckshot => "Buckshot",
            Self::Arrow => "Arrows",
        }
    }

    /// Standard starting reserve ammo count for a fresh loadout.
    #[must_use]
    pub const fn default_reserve(self) -> u32 {
        match self {
            Self::NineMm => 60,
            Self::SevenSixTwo => 120,
            Self::Buckshot => 32,
            Self::Arrow => 24,
        }
    }
}

/// Trigger and chamber cycling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OxideFireMode {
    SemiAuto,
    FullAuto,
    PumpAction,
    DrawRelease,
}

/// Ranged weapon archetypes supported by Oxide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum OxideWeaponKind {
    Pistol,
    Rifle,
    Shotgun,
    Bow,
}

impl OxideWeaponKind {
    /// Ordered list of all 4 Oxide ranged weapon archetypes.
    pub const ALL: [Self; 4] = [Self::Pistol, Self::Rifle, Self::Shotgun, Self::Bow];

    /// Dense array index `0..4`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Pistol => 0,
            Self::Rifle => 1,
            Self::Shotgun => 2,
            Self::Bow => 3,
        }
    }

    /// Lookup archetype from dense index `0..4`.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Pistol),
            1 => Some(Self::Rifle),
            2 => Some(Self::Shotgun),
            3 => Some(Self::Bow),
            _ => None,
        }
    }

    /// Clean debranded display name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        self.spec().display_name
    }

    /// Mounted skeletal mesh filename inside `motion/`.
    #[must_use]
    pub const fn fpa_filename(self) -> &'static str {
        self.spec().fpa_filename
    }

    /// Ammunition type consumed by this weapon.
    #[must_use]
    pub const fn ammo_kind(self) -> OxideAmmoKind {
        self.spec().ammo_kind
    }

    /// Static weapon specification table entry.
    #[must_use]
    pub const fn spec(self) -> WeaponSpec {
        match self {
            Self::Pistol => WeaponSpec {
                kind: Self::Pistol,
                display_name: "9mm Pistol",
                fpa_filename: "SKM_Pistol.fpa",
                ammo_kind: OxideAmmoKind::NineMm,
                fire_mode: OxideFireMode::SemiAuto,
                mag_capacity: 15,
                base_damage: 28.0,
                max_damage: 28.0,
                pellets: 1,
                fire_interval_s: 0.18,
                reload_duration_s: 1.35,
                muzzle_speed_mps: 360.0,
                max_speed_mps: 360.0,
                gravity_mps2: 0.0,
                drag_per_s: 0.15,
                max_range_m: 120.0,
                max_lifetime_s: 0.60,
                hip_spread_rad: 0.012,
                ads_spread_rad: 0.003,
                bloom_per_shot_rad: 0.014,
                max_bloom_rad: 0.075,
                spread_recovery_per_s: 0.085,
                recoil_pitch_rad: 0.028,
                recoil_yaw_rad: 0.008,
                recoil_recovery_per_s: 12.0,
                ads_fov_mul: 0.82,
                ads_transition_s: 0.16,
                ads_exit_s: 0.10,
                bow_full_draw_s: 0.0,
            },
            Self::Rifle => WeaponSpec {
                kind: Self::Rifle,
                display_name: "7.62mm Rifle",
                fpa_filename: "SKM_Rifle.fpa",
                ammo_kind: OxideAmmoKind::SevenSixTwo,
                fire_mode: OxideFireMode::FullAuto,
                mag_capacity: 30,
                base_damage: 34.0,
                max_damage: 34.0,
                pellets: 1,
                fire_interval_s: 0.10,
                reload_duration_s: 1.95,
                muzzle_speed_mps: 780.0,
                max_speed_mps: 780.0,
                gravity_mps2: 0.0,
                drag_per_s: 0.08,
                max_range_m: 260.0,
                max_lifetime_s: 0.80,
                hip_spread_rad: 0.016,
                ads_spread_rad: 0.0035,
                bloom_per_shot_rad: 0.012,
                max_bloom_rad: 0.095,
                spread_recovery_per_s: 0.065,
                recoil_pitch_rad: 0.022,
                recoil_yaw_rad: 0.011,
                recoil_recovery_per_s: 10.0,
                ads_fov_mul: 0.65,
                ads_transition_s: 0.20,
                ads_exit_s: 0.13,
                bow_full_draw_s: 0.0,
            },
            Self::Shotgun => WeaponSpec {
                kind: Self::Shotgun,
                display_name: "12G Pump Shotgun",
                fpa_filename: "SKM_Shotgun.fpa",
                ammo_kind: OxideAmmoKind::Buckshot,
                fire_mode: OxideFireMode::PumpAction,
                mag_capacity: 8,
                base_damage: 16.0,
                max_damage: 16.0,
                pellets: 8,
                fire_interval_s: 0.78,
                reload_duration_s: 2.15,
                muzzle_speed_mps: 320.0,
                max_speed_mps: 320.0,
                gravity_mps2: 0.0,
                drag_per_s: 0.45,
                max_range_m: 55.0,
                max_lifetime_s: 0.35,
                hip_spread_rad: 0.068,
                ads_spread_rad: 0.048,
                bloom_per_shot_rad: 0.028,
                max_bloom_rad: 0.120,
                spread_recovery_per_s: 0.075,
                recoil_pitch_rad: 0.072,
                recoil_yaw_rad: 0.018,
                recoil_recovery_per_s: 8.5,
                ads_fov_mul: 0.84,
                ads_transition_s: 0.18,
                ads_exit_s: 0.12,
                bow_full_draw_s: 0.0,
            },
            Self::Bow => WeaponSpec {
                kind: Self::Bow,
                display_name: "Legend Recurve Bow",
                fpa_filename: "SKM_Bow_Legend.fpa",
                ammo_kind: OxideAmmoKind::Arrow,
                fire_mode: OxideFireMode::DrawRelease,
                mag_capacity: 1,
                base_damage: 45.0,
                max_damage: 85.0,
                pellets: 1,
                fire_interval_s: 0.25,
                reload_duration_s: 0.45,
                muzzle_speed_mps: 28.0,
                max_speed_mps: 64.0,
                gravity_mps2: 9.81,
                drag_per_s: 0.04,
                max_range_m: 140.0,
                max_lifetime_s: 4.50,
                hip_spread_rad: 0.024,
                ads_spread_rad: 0.002,
                bloom_per_shot_rad: 0.004,
                max_bloom_rad: 0.030,
                spread_recovery_per_s: 0.100,
                recoil_pitch_rad: 0.012,
                recoil_yaw_rad: 0.003,
                recoil_recovery_per_s: 14.0,
                ads_fov_mul: 0.72,
                ads_transition_s: 0.22,
                ads_exit_s: 0.22,
                bow_full_draw_s: 0.95,
            },
        }
    }
}

/// Immutable weapon configuration parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeaponSpec {
    pub kind: OxideWeaponKind,
    pub display_name: &'static str,
    pub fpa_filename: &'static str,
    pub ammo_kind: OxideAmmoKind,
    pub fire_mode: OxideFireMode,
    pub mag_capacity: u32,
    pub base_damage: f32,
    pub max_damage: f32,
    pub pellets: u8,
    pub fire_interval_s: f32,
    pub reload_duration_s: f32,
    pub muzzle_speed_mps: f32,
    pub max_speed_mps: f32,
    pub gravity_mps2: f32,
    pub drag_per_s: f32,
    pub max_range_m: f32,
    pub max_lifetime_s: f32,
    pub hip_spread_rad: f32,
    pub ads_spread_rad: f32,
    pub bloom_per_shot_rad: f32,
    pub max_bloom_rad: f32,
    pub spread_recovery_per_s: f32,
    pub recoil_pitch_rad: f32,
    pub recoil_yaw_rad: f32,
    pub recoil_recovery_per_s: f32,
    pub ads_fov_mul: f32,
    /// Time for a full hip-to-sight transition.
    pub ads_transition_s: f32,
    /// Time for a full sight-to-hip transition.
    pub ads_exit_s: f32,
    pub bow_full_draw_s: f32,
}

/// Per-weapon magazine and ownership state stored inside [`OxideArsenal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeaponSlotState {
    pub kind: OxideWeaponKind,
    pub unlocked: bool,
    pub mag: u32,
}

/// Per-tick weapon input consumed by [`OxideArsenal::step`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeaponInput {
    pub trigger_held: bool,
    pub trigger_just_pressed: bool,
    pub ads_held: bool,
    pub reload_just_pressed: bool,
    pub select_weapon: Option<OxideWeaponKind>,
}

/// Telemetry event emitted whenever a weapon discharges one or more projectiles.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponFireEvent {
    pub weapon: OxideWeaponKind,
    pub ammo: OxideAmmoKind,
    pub origin: Vec3,
    pub aim_dir: Vec3,
    pub muzzle_velocity: Vec3,
    pub projectile_count: u8,
    pub damage_per_projectile: f32,
    pub draw_charge: f32,
    pub recoil_kick: Vec2,
    pub spread_rad: f32,
    pub is_ads: bool,
    pub remaining_mag: u32,
    pub remaining_reserve: u32,
}

/// Projectile classification for ballistic simulation and visual tracers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjectileKind {
    BulletTracer,
    BuckshotPellet,
    Arrow,
}

/// Active simulated projectile (bullet tracer, buckshot pellet, or parabolic arrow).
#[derive(Debug, Clone, PartialEq)]
pub struct OxideProjectile {
    pub id: u64,
    pub weapon: OxideWeaponKind,
    pub kind: ProjectileKind,
    pub pos: Vec3,
    pub prev_pos: Vec3,
    pub vel: Vec3,
    pub gravity_mps2: f32,
    pub drag_per_s: f32,
    pub damage: f32,
    pub radius_m: f32,
    pub age_s: f32,
    pub max_lifetime_s: f32,
    pub distance_traveled_m: f32,
    pub max_range_m: f32,
    pub alive: bool,
}

impl OxideProjectile {
    /// Unit flight direction derived from current velocity.
    #[must_use]
    pub fn forward_dir(&self) -> Vec3 {
        self.vel.try_normalize().unwrap_or(Vec3::NEG_Z)
    }

    /// World-space tracer streak `(tail, head)` clamped to `max_len_m`.
    #[must_use]
    pub fn tracer_segment(&self, max_len_m: f32) -> (Vec3, Vec3) {
        let step_vec = self.pos - self.prev_pos;
        let len = step_vec.length();
        if len > 1e-4 {
            let tail = self.pos - (step_vec / len) * len.min(max_len_m.max(0.05));
            (tail, self.pos)
        } else {
            let dir = self.forward_dir();
            (self.pos - dir * max_len_m.clamp(0.05, 1.5), self.pos)
        }
    }
}

/// Creature capsule/sphere hit volume for projectile intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreatureHitTarget {
    pub id: usize,
    pub capsule_a: Vec3,
    pub capsule_b: Vec3,
    pub radius: f32,
    pub headshot_y: Option<f32>,
}

impl CreatureHitTarget {
    /// Builds an upright standing capsule from ground-level `feet_pos`.
    #[must_use]
    pub fn from_standing(id: usize, feet_pos: Vec3, height_m: f32, radius_m: f32) -> Self {
        let r = radius_m.max(0.05);
        let h = height_m.max(r * 2.0);
        Self {
            id,
            capsule_a: feet_pos + Vec3::Y * r,
            capsule_b: feet_pos + Vec3::Y * (h - r).max(r),
            radius: r,
            headshot_y: Some(feet_pos.y + h * 0.80),
        }
    }

    /// Builds a spherical creature hit volume with no headshot multiplier override.
    #[must_use]
    pub fn sphere(id: usize, center: Vec3, radius: f32) -> Self {
        let r = radius.max(0.01);
        Self {
            id,
            capsule_a: center,
            capsule_b: center,
            radius: r,
            headshot_y: None,
        }
    }

    /// Builds an arbitrary capsule hit volume.
    #[must_use]
    pub fn capsule(id: usize, capsule_a: Vec3, capsule_b: Vec3, radius: f32) -> Self {
        Self {
            id,
            capsule_a,
            capsule_b,
            radius: radius.max(0.01),
            headshot_y: None,
        }
    }
}

/// Resolved impact emitted when a projectile intersects a creature target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectileHit {
    pub projectile_id: u64,
    pub weapon: OxideWeaponKind,
    pub target_id: usize,
    pub hit_pos: Vec3,
    pub hit_normal: Vec3,
    pub damage: f32,
    pub critical: bool,
    pub distance_m: f32,
}

/// Complete player ranged weapon state, ammo inventory, handling springs, and active projectiles.
#[derive(Debug, Clone)]
pub struct OxideArsenal {
    equipped: OxideWeaponKind,
    slots: [WeaponSlotState; 4],
    reserve_ammo: [u32; 4],
    auto_reload: bool,
    fire_cooldown_s: f32,
    reload_remaining_s: f32,
    reload_total_s: f32,
    reloading_weapon: Option<OxideWeaponKind>,
    ads_held: bool,
    ads_alpha: f32,
    fov_mul: f32,
    recoil_offset: Vec2,
    bloom_rad: f32,
    bow_drawing: bool,
    bow_draw_s: f32,
    rng_state: u64,
    next_projectile_id: u64,
    shots_fired_total: u64,
    projectiles: Vec<OxideProjectile>,
}

impl Default for OxideArsenal {
    fn default() -> Self {
        Self::new()
    }
}

impl OxideArsenal {
    /// Creates an arsenal with all 4 Oxide weapons unlocked, full mags, and standard reserves.
    #[must_use]
    pub fn new() -> Self {
        Self::with_seed(0x4F58_4944_4557_4541)
    }

    /// Creates a standard loadout using an explicit deterministic PRNG seed.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        Self {
            equipped: OxideWeaponKind::Pistol,
            slots: [
                WeaponSlotState {
                    kind: OxideWeaponKind::Pistol,
                    unlocked: true,
                    mag: OxideWeaponKind::Pistol.spec().mag_capacity,
                },
                WeaponSlotState {
                    kind: OxideWeaponKind::Rifle,
                    unlocked: true,
                    mag: OxideWeaponKind::Rifle.spec().mag_capacity,
                },
                WeaponSlotState {
                    kind: OxideWeaponKind::Shotgun,
                    unlocked: true,
                    mag: OxideWeaponKind::Shotgun.spec().mag_capacity,
                },
                WeaponSlotState {
                    kind: OxideWeaponKind::Bow,
                    unlocked: true,
                    mag: OxideWeaponKind::Bow.spec().mag_capacity,
                },
            ],
            reserve_ammo: [
                OxideAmmoKind::NineMm.default_reserve(),
                OxideAmmoKind::SevenSixTwo.default_reserve(),
                OxideAmmoKind::Buckshot.default_reserve(),
                OxideAmmoKind::Arrow.default_reserve(),
            ],
            auto_reload: false,
            fire_cooldown_s: 0.0,
            reload_remaining_s: 0.0,
            reload_total_s: 0.0,
            reloading_weapon: None,
            ads_held: false,
            ads_alpha: 0.0,
            fov_mul: 1.0,
            recoil_offset: Vec2::ZERO,
            bloom_rad: 0.0,
            bow_drawing: false,
            bow_draw_s: 0.0,
            rng_state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            next_projectile_id: 1,
            shots_fired_total: 0,
            projectiles: Vec::new(),
        }
    }

    /// Creates an empty arsenal with zero ammo and only the `Pistol` slot unlocked at 0 rounds.
    #[must_use]
    pub fn empty() -> Self {
        let mut arsenal = Self::new();
        for slot in &mut arsenal.slots {
            slot.unlocked = slot.kind == OxideWeaponKind::Pistol;
            slot.mag = 0;
        }
        arsenal.reserve_ammo = [0; 4];
        arsenal
    }

    /// Currently equipped weapon archetype.
    #[must_use]
    pub const fn equipped(&self) -> OxideWeaponKind {
        self.equipped
    }

    /// Specification of the currently equipped weapon.
    #[must_use]
    pub const fn spec(&self) -> WeaponSpec {
        self.equipped.spec()
    }

    /// Switches to `kind` if unlocked, canceling active reloads and bow draw state.
    pub fn equip(&mut self, kind: OxideWeaponKind) -> bool {
        if !self.slots[kind.index()].unlocked {
            return false;
        }
        if self.equipped != kind {
            self.equipped = kind;
            self.cancel_reload();
            self.cancel_bow_draw();
            self.fire_cooldown_s = 0.0;
            self.ads_held = false;
            self.ads_alpha = 0.0;
            self.fov_mul = 1.0;
            self.bloom_rad = 0.0;
            self.recoil_offset = Vec2::ZERO;
        }
        true
    }

    /// Cycles to the next or previous unlocked weapon.
    pub fn cycle_weapon(&mut self, step: isize) -> OxideWeaponKind {
        if step == 0 {
            return self.equipped;
        }
        let len = OxideWeaponKind::ALL.len() as isize;
        let cur = self.equipped.index() as isize;
        for offset in 1..=len {
            let idx = (cur + step.signum() * offset).rem_euclid(len) as usize;
            if let Some(kind) = OxideWeaponKind::from_index(idx)
                && self.equip(kind)
            {
                return kind;
            }
        }
        self.equipped
    }

    /// Unlocks a weapon slot and optionally fills its magazine to capacity.
    pub fn unlock_weapon(&mut self, kind: OxideWeaponKind, fill_mag: bool) {
        let slot = &mut self.slots[kind.index()];
        slot.unlocked = true;
        if fill_mag {
            slot.mag = kind.spec().mag_capacity;
        }
    }

    /// True if `kind` is unlocked in this arsenal.
    #[must_use]
    pub const fn is_unlocked(&self, kind: OxideWeaponKind) -> bool {
        self.slots[kind.index()].unlocked
    }

    /// Rounds currently chambered/loaded in `kind`.
    #[must_use]
    pub const fn mag(&self, kind: OxideWeaponKind) -> u32 {
        self.slots[kind.index()].mag
    }

    /// Rounds currently loaded in the equipped weapon.
    #[must_use]
    pub const fn active_mag(&self) -> u32 {
        self.slots[self.equipped.index()].mag
    }

    /// Magazine/tube capacity of `kind`.
    #[must_use]
    pub const fn mag_capacity(&self, kind: OxideWeaponKind) -> u32 {
        kind.spec().mag_capacity
    }

    /// Explicitly sets loaded rounds for `kind`, clamped to capacity.
    pub fn set_mag(&mut self, kind: OxideWeaponKind, rounds: u32) {
        self.slots[kind.index()].mag = rounds.min(kind.spec().mag_capacity);
    }

    /// Reserve ammunition available for `ammo`.
    #[must_use]
    pub const fn reserve(&self, ammo: OxideAmmoKind) -> u32 {
        self.reserve_ammo[ammo.index()]
    }

    /// Reserve ammunition available for the currently equipped weapon.
    #[must_use]
    pub const fn active_reserve(&self) -> u32 {
        self.reserve_ammo[self.equipped.ammo_kind().index()]
    }

    /// Adds reserve ammunition of type `ammo` (saturating).
    pub fn add_ammo(&mut self, ammo: OxideAmmoKind, amount: u32) {
        let slot = &mut self.reserve_ammo[ammo.index()];
        *slot = slot.saturating_add(amount);
    }

    /// Set the exposed reserve count from an authoritative inventory.
    pub fn set_reserve(&mut self, ammo: OxideAmmoKind, amount: u32) {
        self.reserve_ammo[ammo.index()] = amount;
    }

    /// Enables or disables automatic reload when stepping with an empty magazine and available reserve.
    pub fn set_auto_reload(&mut self, enabled: bool) {
        self.auto_reload = enabled;
    }

    /// Whether automatic reload on empty is enabled.
    #[must_use]
    pub const fn auto_reload(&self) -> bool {
        self.auto_reload
    }

    /// True while a reload timer is actively counting down.
    #[must_use]
    pub fn is_reloading(&self) -> bool {
        self.reload_remaining_s > 0.0 && self.reloading_weapon.is_some()
    }

    /// Weapon currently being reloaded, if any.
    #[must_use]
    pub const fn reloading_weapon(&self) -> Option<OxideWeaponKind> {
        self.reloading_weapon
    }

    /// Remaining seconds until the active reload finishes (`0.0` when idle).
    #[must_use]
    pub const fn reload_remaining_s(&self) -> f32 {
        self.reload_remaining_s
    }

    /// Normalized reload completion progress in `0.0..=1.0`.
    #[must_use]
    pub fn reload_progress(&self) -> f32 {
        if !self.is_reloading() || self.reload_total_s <= 0.0 {
            0.0
        } else {
            (1.0 - self.reload_remaining_s / self.reload_total_s).clamp(0.0, 1.0)
        }
    }

    /// Starts a timed reload for the equipped weapon if magazine is below capacity and reserve > 0.
    pub fn start_reload(&mut self) -> bool {
        if self.is_reloading() {
            return false;
        }
        let kind = self.equipped;
        let spec = kind.spec();
        if self.slots[kind.index()].mag >= spec.mag_capacity {
            return false;
        }
        if self.reserve_ammo[spec.ammo_kind.index()] == 0 {
            return false;
        }
        self.cancel_bow_draw();
        self.ads_held = false;
        self.reload_total_s = spec.reload_duration_s.max(0.01);
        self.reload_remaining_s = self.reload_total_s;
        self.reloading_weapon = Some(kind);
        true
    }

    /// Cancels an active reload without consuming reserve ammo.
    pub fn cancel_reload(&mut self) {
        self.reload_remaining_s = 0.0;
        self.reload_total_s = 0.0;
        self.reloading_weapon = None;
    }

    /// Seconds remaining before the equipped weapon can fire again.
    #[must_use]
    pub const fn fire_cooldown_s(&self) -> f32 {
        self.fire_cooldown_s
    }

    /// True if the equipped weapon is unlocked, off cooldown, not reloading, and has ammo loaded.
    #[must_use]
    pub fn can_fire(&self) -> bool {
        let slot = self.slots[self.equipped.index()];
        slot.unlocked && slot.mag > 0 && self.fire_cooldown_s <= 0.0 && !self.is_reloading()
    }

    /// True if ADS is currently held (and not suppressed by reload).
    #[must_use]
    pub const fn is_ads(&self) -> bool {
        self.ads_held
    }

    /// Normalized ADS zoom interpolation blend in `0.0..=1.0`.
    #[must_use]
    pub const fn ads_alpha(&self) -> f32 {
        self.ads_alpha
    }

    /// Current interpolated camera FOV multiplier (`1.0` hipfire down to `spec.ads_fov_mul`).
    #[must_use]
    pub const fn fov_mul(&self) -> f32 {
        self.fov_mul
    }

    /// Convenience helper scaling a base camera FOV (degrees) by [`Self::fov_mul`].
    #[must_use]
    pub fn effective_fov_deg(&self, base_fov_deg: f32) -> f32 {
        base_fov_deg * self.fov_mul
    }

    /// Current dynamic recoil offset `(yaw_rad, pitch_rad)`.
    #[must_use]
    pub const fn recoil_offset(&self) -> Vec2 {
        self.recoil_offset
    }

    /// Current dynamic shot bloom (radians) added to base spread.
    #[must_use]
    pub const fn current_bloom_rad(&self) -> f32 {
        self.bloom_rad
    }

    /// Combined half-cone spread angle (radians) factoring hip/ADS blend, bow draw, and bloom.
    #[must_use]
    pub fn current_spread_rad(&self) -> f32 {
        let spec = self.equipped.spec();
        let base = if self.equipped == OxideWeaponKind::Bow && self.bow_drawing {
            let draw = self.bow_draw_charge();
            let hip_tight = spec.hip_spread_rad * (1.0 - 0.75 * draw);
            hip_tight + (spec.ads_spread_rad - hip_tight) * self.ads_alpha
        } else {
            spec.hip_spread_rad + (spec.ads_spread_rad - spec.hip_spread_rad) * self.ads_alpha
        };
        (base + self.bloom_rad).max(0.0)
    }

    /// Applies current recoil offset onto `(cam_yaw, cam_pitch)`.
    #[must_use]
    pub fn apply_recoil_to_aim(&self, cam_yaw: f32, cam_pitch: f32) -> (f32, f32) {
        (
            cam_yaw + self.recoil_offset.x,
            (cam_pitch + self.recoil_offset.y).clamp(-1.45, 1.45),
        )
    }

    /// True while drawing the bow string back.
    #[must_use]
    pub const fn is_bow_drawing(&self) -> bool {
        self.bow_drawing
    }

    /// Normalized bow draw charge in `0.0..=1.0`.
    #[must_use]
    pub fn bow_draw_charge(&self) -> f32 {
        if self.equipped != OxideWeaponKind::Bow || !self.bow_drawing {
            return 0.0;
        }
        let full = self.equipped.spec().bow_full_draw_s.max(0.01);
        (self.bow_draw_s / full).clamp(0.0, 1.0)
    }

    /// Arrow damage at the current draw charge (`45.0..=85.0`).
    #[must_use]
    pub fn bow_preview_damage(&self) -> f32 {
        Self::bow_damage_for_charge(self.bow_draw_charge())
    }

    /// Arrow launch speed at the current draw charge (`28.0..=64.0` m/s).
    #[must_use]
    pub fn bow_preview_speed(&self) -> f32 {
        Self::bow_speed_for_charge(self.bow_draw_charge())
    }

    /// Damage curve for the bow given normalized draw charge in `0.0..=1.0`.
    #[must_use]
    pub fn bow_damage_for_charge(draw_charge: f32) -> f32 {
        let spec = OxideWeaponKind::Bow.spec();
        let t = draw_charge.clamp(0.0, 1.0);
        spec.base_damage + (spec.max_damage - spec.base_damage) * t
    }

    /// Launch speed curve for the bow given normalized draw charge in `0.0..=1.0`.
    #[must_use]
    pub fn bow_speed_for_charge(draw_charge: f32) -> f32 {
        let spec = OxideWeaponKind::Bow.spec();
        let t = draw_charge.clamp(0.0, 1.0);
        spec.muzzle_speed_mps + (spec.max_speed_mps - spec.muzzle_speed_mps) * t
    }

    /// Cancels an active bow draw without consuming an arrow.
    pub fn cancel_bow_draw(&mut self) {
        self.bow_drawing = false;
        self.bow_draw_s = 0.0;
    }

    /// Immediately attempts to fire the currently equipped weapon along `aim_dir`.
    ///
    /// For [`OxideWeaponKind::Bow`], this uses [`Self::bow_draw_charge`] (`0.0` if not drawn,
    /// yielding `45.0` base damage). To fire the bow at a specific draw charge, use
    /// [`Self::fire_bow_charged`].
    pub fn try_fire(&mut self, origin: Vec3, aim_dir: Vec3) -> Option<WeaponFireEvent> {
        let draw_charge = if self.equipped == OxideWeaponKind::Bow && self.bow_drawing {
            self.bow_draw_charge()
        } else {
            0.0
        };
        self.fire_internal(origin, aim_dir, draw_charge)
    }

    /// Fires the equipped weapon (intended for [`OxideWeaponKind::Bow`]) at an explicit
    /// `draw_charge` clamped to `0.0..=1.0`, scaling arrow damage (`45.0..=85.0`) and speed.
    pub fn fire_bow_charged(
        &mut self,
        origin: Vec3,
        aim_dir: Vec3,
        draw_charge: f32,
    ) -> Option<WeaponFireEvent> {
        if self.equipped != OxideWeaponKind::Bow {
            return self.try_fire(origin, aim_dir);
        }
        self.fire_internal(origin, aim_dir, draw_charge.clamp(0.0, 1.0))
    }

    /// Advances weapon timers, reload progress, ADS zoom, recoil/spread recovery, and processes input.
    pub fn step(
        &mut self,
        dt: f32,
        input: WeaponInput,
        muzzle_origin: Vec3,
        aim_dir: Vec3,
    ) -> Option<WeaponFireEvent> {
        self.step_inner(dt, input, muzzle_origin, aim_dir, None)
    }

    /// Step a weapon whose reloads and bow shots need to debit an external inventory.
    /// The callback reports the number of rounds actually taken, at most the requested quantity.
    pub fn step_with_inventory(
        &mut self,
        dt: f32,
        input: WeaponInput,
        muzzle_origin: Vec3,
        aim_dir: Vec3,
        mut take_ammo: impl FnMut(OxideAmmoKind, u32) -> u32,
    ) -> Option<WeaponFireEvent> {
        self.step_inner(dt, input, muzzle_origin, aim_dir, Some(&mut take_ammo))
    }

    fn step_inner(
        &mut self,
        dt: f32,
        input: WeaponInput,
        muzzle_origin: Vec3,
        aim_dir: Vec3,
        mut take_ammo: Option<&mut dyn FnMut(OxideAmmoKind, u32) -> u32>,
    ) -> Option<WeaponFireEvent> {
        if let Some(kind) = input.select_weapon
            && kind != self.equipped
        {
            self.equip(kind);
        }

        let dt = dt.max(0.0);
        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);

        if self.reload_remaining_s > 0.0 {
            self.reload_remaining_s = (self.reload_remaining_s - dt).max(0.0);
            if self.reload_remaining_s <= 0.0 {
                match take_ammo.as_mut() {
                    Some(cb) => self.complete_reload(Some(&mut **cb)),
                    None => self.complete_reload(None),
                }
            }
        }

        let spec = self.equipped.spec();
        let inventory_bow = spec.fire_mode == OxideFireMode::DrawRelease && take_ammo.is_some();
        self.bloom_rad = (self.bloom_rad - spec.spread_recovery_per_s * dt).max(0.0);
        if self.recoil_offset.length_squared() > 0.0 {
            let decay = (-spec.recoil_recovery_per_s * dt).exp();
            self.recoil_offset *= decay;
            if self.recoil_offset.length_squared() < 1e-10 {
                self.recoil_offset = Vec2::ZERO;
            }
        }

        self.ads_held = input.ads_held && !self.is_reloading();
        if self.ads_held {
            self.ads_alpha = (self.ads_alpha + dt / spec.ads_transition_s.max(0.01)).min(1.0);
        } else {
            self.ads_alpha = (self.ads_alpha - dt / spec.ads_exit_s.max(0.01)).max(0.0);
        }
        let smooth = self.ads_alpha * self.ads_alpha * (3.0 - 2.0 * self.ads_alpha);
        self.fov_mul = 1.0 + (spec.ads_fov_mul - 1.0) * smooth;

        if input.reload_just_pressed && !inventory_bow {
            self.start_reload();
        }

        if self.is_reloading() {
            self.cancel_bow_draw();
            return None;
        }

        let fired = match spec.fire_mode {
            OxideFireMode::DrawRelease => {
                let can_nock = if inventory_bow {
                    self.active_reserve() > 0
                } else {
                    self.active_mag() > 0
                };
                if !self.bow_drawing
                    && (input.trigger_just_pressed || input.trigger_held)
                    && self.fire_cooldown_s <= 0.0
                    && can_nock
                {
                    self.bow_drawing = true;
                    self.bow_draw_s = 0.0;
                }
                if self.bow_drawing {
                    if input.trigger_held {
                        self.bow_draw_s = (self.bow_draw_s + dt).min(spec.bow_full_draw_s);
                        None
                    } else {
                        let charge = self.bow_draw_charge();
                        self.bow_drawing = false;
                        self.bow_draw_s = 0.0;
                        if let Some(take) = take_ammo {
                            if !can_nock
                                || !muzzle_origin.is_finite()
                                || !self.is_unlocked(spec.kind)
                                || take(spec.ammo_kind, 1) == 0
                            {
                                return None;
                            }
                            self.reserve_ammo[spec.ammo_kind.index()] -= 1;
                            self.set_mag(spec.kind, 1);
                        }
                        self.fire_bow_charged(muzzle_origin, aim_dir, charge)
                    }
                } else {
                    None
                }
            }
            OxideFireMode::FullAuto => {
                if input.trigger_held || input.trigger_just_pressed {
                    self.try_fire(muzzle_origin, aim_dir)
                } else {
                    None
                }
            }
            OxideFireMode::SemiAuto | OxideFireMode::PumpAction => {
                if input.trigger_just_pressed {
                    self.try_fire(muzzle_origin, aim_dir)
                } else {
                    None
                }
            }
        };

        if fired.is_none()
            && self.auto_reload
            && !inventory_bow
            && !self.bow_drawing
            && self.fire_cooldown_s <= 0.0
            && self.active_mag() == 0
            && self.active_reserve() > 0
        {
            self.start_reload();
        }

        fired
    }

    /// Read-only slice of live projectiles.
    #[must_use]
    pub fn projectiles(&self) -> &[OxideProjectile] {
        &self.projectiles
    }

    /// Mutable reference to live projectiles.
    pub fn projectiles_mut(&mut self) -> &mut Vec<OxideProjectile> {
        &mut self.projectiles
    }

    /// Clears all active projectiles.
    pub fn clear_projectiles(&mut self) {
        self.projectiles.clear();
    }

    /// Steps all active projectiles by `dt` seconds and resolves ray-sphere/capsule creature hits.
    pub fn step_projectiles(
        &mut self,
        dt: f32,
        targets: &[CreatureHitTarget],
    ) -> Vec<ProjectileHit> {
        step_projectile_slice_with_world(&mut self.projectiles, dt, targets, |_, _| None)
    }

    /// Steps all active projectiles with an additional solid world/terrain occlusion callback.
    ///
    /// `world_hit(seg_start, seg_end)` should return `Some(t)` in `0.0..=1.0` if terrain or static
    /// geometry intersects the swept projectile segment before reaching a creature target.
    pub fn step_projectiles_with_world<F>(
        &mut self,
        dt: f32,
        targets: &[CreatureHitTarget],
        world_hit: F,
    ) -> Vec<ProjectileHit>
    where
        F: FnMut(Vec3, Vec3) -> Option<f32>,
    {
        step_projectile_slice_with_world(&mut self.projectiles, dt, targets, world_hit)
    }

    fn complete_reload(&mut self, take_ammo: Option<&mut dyn FnMut(OxideAmmoKind, u32) -> u32>) {
        let Some(kind) = self.reloading_weapon.take() else {
            self.reload_remaining_s = 0.0;
            self.reload_total_s = 0.0;
            return;
        };
        let spec = kind.spec();
        let slot = &mut self.slots[kind.index()];
        let needed = spec.mag_capacity.saturating_sub(slot.mag);
        let reserve = &mut self.reserve_ammo[spec.ammo_kind.index()];
        let requested = needed.min(*reserve);
        let take = match take_ammo {
            Some(take) if requested > 0 => take(spec.ammo_kind, requested).min(requested),
            _ => requested,
        };
        *reserve -= take;
        slot.mag += take;
        self.reload_remaining_s = 0.0;
        self.reload_total_s = 0.0;
    }

    fn fire_internal(
        &mut self,
        origin: Vec3,
        aim_dir: Vec3,
        draw_charge: f32,
    ) -> Option<WeaponFireEvent> {
        if !self.can_fire() || !origin.is_finite() {
            return None;
        }
        let kind = self.equipped;
        let spec = kind.spec();
        let dir = aim_dir.try_normalize().unwrap_or(Vec3::NEG_Z);
        let charge = draw_charge.clamp(0.0, 1.0);

        let spread_rad = if kind == OxideWeaponKind::Bow {
            let hip_tight = spec.hip_spread_rad * (1.0 - 0.75 * charge);
            let base = hip_tight + (spec.ads_spread_rad - hip_tight) * self.ads_alpha;
            (base + self.bloom_rad).max(0.0)
        } else {
            self.current_spread_rad()
        };

        let (damage, speed, proj_kind) = match kind {
            OxideWeaponKind::Bow => (
                Self::bow_damage_for_charge(charge),
                Self::bow_speed_for_charge(charge),
                ProjectileKind::Arrow,
            ),
            OxideWeaponKind::Shotgun => (
                spec.base_damage,
                spec.muzzle_speed_mps,
                ProjectileKind::BuckshotPellet,
            ),
            OxideWeaponKind::Pistol | OxideWeaponKind::Rifle => (
                spec.base_damage,
                spec.muzzle_speed_mps,
                ProjectileKind::BulletTracer,
            ),
        };

        self.slots[kind.index()].mag -= 1;
        self.fire_cooldown_s = spec.fire_interval_s;
        self.bow_drawing = false;
        self.bow_draw_s = 0.0;
        self.shots_fired_total = self.shots_fired_total.saturating_add(1);

        let pellets = spec.pellets.max(1);
        let (right, up) = orthonormal_basis(dir);
        let mut center_vel = dir * speed;

        for i in 0..pellets {
            let pellet_dir =
                sample_cone_direction(dir, right, up, spread_rad, i, pellets, &mut self.rng_state);
            let vel = pellet_dir * speed;
            if i == 0 {
                center_vel = vel;
            }
            if self.projectiles.len() >= MAX_ACTIVE_PROJECTILES {
                self.projectiles.remove(0);
            }
            let id = self.next_projectile_id;
            self.next_projectile_id = self.next_projectile_id.saturating_add(1);
            self.projectiles.push(OxideProjectile {
                id,
                weapon: kind,
                kind: proj_kind,
                pos: origin,
                prev_pos: origin,
                vel,
                gravity_mps2: spec.gravity_mps2,
                drag_per_s: spec.drag_per_s,
                damage,
                radius_m: 0.0,
                age_s: 0.0,
                max_lifetime_s: spec.max_lifetime_s,
                distance_traveled_m: 0.0,
                max_range_m: spec.max_range_m,
                alive: true,
            });
        }

        self.bloom_rad = (self.bloom_rad + spec.bloom_per_shot_rad).min(spec.max_bloom_rad);
        let yaw_sign = next_unit_f32(&mut self.rng_state) * 2.0 - 1.0;
        let ads_recoil_scale = 1.0 - 0.28 * self.ads_alpha;
        let recoil_kick = Vec2::new(
            yaw_sign * spec.recoil_yaw_rad * ads_recoil_scale,
            spec.recoil_pitch_rad * ads_recoil_scale,
        );
        self.recoil_offset = (self.recoil_offset + recoil_kick)
            .clamp(Vec2::new(-0.35, -0.35), Vec2::new(0.35, 0.35));

        Some(WeaponFireEvent {
            weapon: kind,
            ammo: spec.ammo_kind,
            origin,
            aim_dir: dir,
            muzzle_velocity: center_vel,
            projectile_count: pellets,
            damage_per_projectile: damage,
            draw_charge: if kind == OxideWeaponKind::Bow {
                charge
            } else {
                1.0
            },
            recoil_kick,
            spread_rad,
            is_ads: self.ads_held,
            remaining_mag: self.slots[kind.index()].mag,
            remaining_reserve: self.reserve_ammo[spec.ammo_kind.index()],
        })
    }
}

/// Advances a projectile list by `dt` seconds and resolves creature + world hits.
pub fn step_projectile_slice_with_world<F>(
    projectiles: &mut Vec<OxideProjectile>,
    dt: f32,
    targets: &[CreatureHitTarget],
    mut world_hit: F,
) -> Vec<ProjectileHit>
where
    F: FnMut(Vec3, Vec3) -> Option<f32>,
{
    let mut hits = Vec::new();
    if dt <= 0.0 || !dt.is_finite() {
        return hits;
    }

    for proj in projectiles.iter_mut() {
        if !proj.alive {
            continue;
        }
        proj.prev_pos = proj.pos;

        let accel = Vec3::new(0.0, -proj.gravity_mps2, 0.0);
        let drag = (1.0 - proj.drag_per_s * dt).clamp(0.0, 1.0);
        let next_vel = proj.vel * drag + accel * dt;
        let next_pos = proj.pos + (proj.vel + next_vel) * (0.5 * dt);

        let world_t = world_hit(proj.prev_pos, next_pos).filter(|t| (0.0..=1.0).contains(t));
        let mut best: Option<(f32, &CreatureHitTarget)> = None;

        for target in targets {
            let radius = target.radius + proj.radius_m.max(0.0);
            if let Some(t) = segment_capsule_intersect(
                proj.prev_pos,
                next_pos,
                target.capsule_a,
                target.capsule_b,
                radius,
            ) && world_t.is_none_or(|wt| t <= wt)
                && best.is_none_or(|(bt, _)| t < bt)
            {
                best = Some((t, target));
            }
        }

        if let Some((t, target)) = best {
            let hit_pos = proj.prev_pos.lerp(next_pos, t);
            let step_dist = proj.prev_pos.distance(hit_pos);
            proj.pos = hit_pos;
            proj.distance_traveled_m += step_dist;
            proj.age_s += dt * t;
            proj.alive = false;

            let closest = closest_point_on_segment(hit_pos, target.capsule_a, target.capsule_b);
            let seg_dir = (next_pos - proj.prev_pos)
                .try_normalize()
                .unwrap_or(Vec3::NEG_Z);
            let hit_normal = (hit_pos - closest).try_normalize().unwrap_or(-seg_dir);
            let critical = target.headshot_y.is_some_and(|hy| hit_pos.y >= hy);
            let damage = if critical {
                proj.damage * 1.5
            } else {
                proj.damage
            };

            hits.push(ProjectileHit {
                projectile_id: proj.id,
                weapon: proj.weapon,
                target_id: target.id,
                hit_pos,
                hit_normal,
                damage,
                critical,
                distance_m: proj.distance_traveled_m,
            });
            continue;
        }

        if let Some(wt) = world_t {
            let hit_pos = proj.prev_pos.lerp(next_pos, wt);
            proj.distance_traveled_m += proj.prev_pos.distance(hit_pos);
            proj.pos = hit_pos;
            proj.age_s += dt * wt;
            proj.alive = false;
            continue;
        }

        proj.distance_traveled_m += proj.prev_pos.distance(next_pos);
        proj.pos = next_pos;
        proj.vel = next_vel;
        proj.age_s += dt;

        if proj.age_s >= proj.max_lifetime_s || proj.distance_traveled_m >= proj.max_range_m {
            proj.alive = false;
        }
    }

    projectiles.retain(|p| p.alive);
    hits
}

/// Ray-sphere intersection returning hit distance along normalized `dir` within `0.0..=max_dist`.
#[must_use]
pub fn ray_sphere_intersect(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    center: Vec3,
    radius: f32,
) -> Option<f32> {
    if max_dist < 0.0 || !max_dist.is_finite() {
        return None;
    }
    let unit = dir.try_normalize()?;
    let end = origin + unit * max_dist;
    segment_sphere_intersect(origin, end, center, radius).map(|t| t * max_dist)
}

/// Segment-sphere intersection returning normalized parameter `t` in `0.0..=1.0`.
#[must_use]
pub fn segment_sphere_intersect(
    seg_start: Vec3,
    seg_end: Vec3,
    center: Vec3,
    radius: f32,
) -> Option<f32> {
    if radius <= 0.0 || !seg_start.is_finite() || !seg_end.is_finite() || !center.is_finite() {
        return None;
    }
    let m = seg_start - center;
    let c = m.length_squared() - radius * radius;
    if c <= 0.0 {
        return Some(0.0);
    }
    let d = seg_end - seg_start;
    let a = d.length_squared();
    if a <= 1e-12 {
        return None;
    }
    let hb = m.dot(d);
    if hb > 0.0 {
        return None;
    }
    let disc = hb * hb - a * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-hb - disc.sqrt()) / a;
    (0.0..=1.0).contains(&t).then_some(t)
}

/// Ray-capsule intersection returning hit distance along normalized `dir` within `0.0..=max_dist`.
#[must_use]
pub fn ray_capsule_intersect(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    cap_a: Vec3,
    cap_b: Vec3,
    radius: f32,
) -> Option<f32> {
    if max_dist < 0.0 || !max_dist.is_finite() {
        return None;
    }
    let unit = dir.try_normalize()?;
    let end = origin + unit * max_dist;
    segment_capsule_intersect(origin, end, cap_a, cap_b, radius).map(|t| t * max_dist)
}

/// Exact segment-capsule intersection returning earliest normalized entry `t` in `0.0..=1.0`.
#[must_use]
pub fn segment_capsule_intersect(
    seg_start: Vec3,
    seg_end: Vec3,
    cap_a: Vec3,
    cap_b: Vec3,
    radius: f32,
) -> Option<f32> {
    if radius <= 0.0
        || !seg_start.is_finite()
        || !seg_end.is_finite()
        || !cap_a.is_finite()
        || !cap_b.is_finite()
    {
        return None;
    }
    let ab = cap_b - cap_a;
    let ab_len_sq = ab.length_squared();
    if ab_len_sq <= 1e-8 {
        return segment_sphere_intersect(seg_start, seg_end, cap_a, radius);
    }

    let closest0 = closest_point_on_segment(seg_start, cap_a, cap_b);
    if seg_start.distance_squared(closest0) <= radius * radius {
        return Some(0.0);
    }

    let mut best_t: Option<f32> = None;
    let mut consider = |t_opt: Option<f32>| {
        if let Some(t) = t_opt
            && (0.0..=1.0).contains(&t)
            && best_t.is_none_or(|b| t < b)
        {
            best_t = Some(t);
        }
    };

    consider(segment_sphere_intersect(seg_start, seg_end, cap_a, radius));
    consider(segment_sphere_intersect(seg_start, seg_end, cap_b, radius));

    let ab_len = ab_len_sq.sqrt();
    let u = ab / ab_len;
    let m = seg_start - cap_a;
    let d = seg_end - seg_start;
    let m_perp = m - u * m.dot(u);
    let d_perp = d - u * d.dot(u);

    let a = d_perp.length_squared();
    let c = m_perp.length_squared() - radius * radius;
    if a > 1e-10 && c >= 0.0 {
        let hb = m_perp.dot(d_perp);
        if hb <= 0.0 {
            let disc = hb * hb - a * c;
            if disc >= 0.0 {
                let t = (-hb - disc.sqrt()) / a;
                if (0.0..=1.0).contains(&t) {
                    let proj = (m + d * t).dot(u);
                    if (0.0..=ab_len).contains(&proj) {
                        consider(Some(t));
                    }
                }
            }
        }
    }

    best_t
}

#[inline]
fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return a;
    }
    let s = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * s
}

#[inline]
fn orthonormal_basis(forward: Vec3) -> (Vec3, Vec3) {
    let up_ref = if forward.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let right = forward.cross(up_ref).normalize_or(Vec3::X);
    let up = right.cross(forward).normalize_or(Vec3::Y);
    (right, up)
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_unit_f32(state: &mut u64) -> f32 {
    let bits = (next_u64(state) >> 40) as u32;
    (bits as f32) / ((1u32 << 24) as f32)
}

fn sample_cone_direction(
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    spread_rad: f32,
    pellet_idx: u8,
    total_pellets: u8,
    rng: &mut u64,
) -> Vec3 {
    if spread_rad <= 1e-6 {
        return forward;
    }
    let u = next_unit_f32(rng);
    let v = next_unit_f32(rng);
    let (theta, angle) = if total_pellets <= 1 {
        (u * TAU, spread_rad * v.sqrt())
    } else {
        let sector_span = TAU / f32::from(total_pellets);
        let theta = (f32::from(pellet_idx) + 0.15 + 0.70 * u) * sector_span;
        let radial_frac = if pellet_idx == 0 {
            0.12 + 0.28 * v
        } else {
            0.35 + 0.65 * v.sqrt()
        };
        (theta, spread_rad * radial_frac)
    };
    let offset = (right * theta.cos() + up * theta.sin()) * angle.tan();
    (forward + offset).normalize_or(forward)
}

// ============================================================================
// `.fpa` Weapon Rig Parser & Motion Directory Discovery
// ============================================================================

/// Error returned when parsing or loading a `.fpa` skeletal weapon rig.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeaponRigError {
    InvalidMagic,
    Truncated,
    InvalidCounts,
    InvalidJointHierarchy,
    InvalidUtf8,
    InvalidIndex,
    NonFiniteVertex,
    TrailingData,
    Io(String),
}

impl fmt::Display for WeaponRigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => {
                f.write_str("invalid .fpa magic header (expected FPSKIN01/FPSKIN02)")
            }
            Self::Truncated => f.write_str("unexpected end of .fpa stream"),
            Self::InvalidCounts => f.write_str("invalid joint, vertex, index, or section counts"),
            Self::InvalidJointHierarchy => f.write_str("invalid .fpa parent bone index"),
            Self::InvalidUtf8 => f.write_str("non-UTF8 bone name in .fpa rig"),
            Self::InvalidIndex => f.write_str("out-of-range vertex or bone index in .fpa rig"),
            Self::NonFiniteVertex => f.write_str("non-finite vertex position in .fpa rig"),
            Self::TrailingData => f.write_str("unexpected trailing bytes after .fpa index buffer"),
            Self::Io(msg) => write!(f, "weapon rig I/O error: {msg}"),
        }
    }
}

impl Error for WeaponRigError {}

/// Joint entry parsed from a `.fpa` skeletal weapon mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponJoint {
    pub name: String,
    pub parent: i32,
    pub local_translation: Vec3,
    pub local_rotation: Quat,
    pub local_scale: Vec3,
    pub world_bind: Mat4,
    pub inv_bind: Mat4,
}

/// Material primitive section range inside a `.fpa` mesh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeaponSection {
    pub slot: u32,
    pub material_id: u32,
    pub index_start: usize,
    pub index_count: usize,
}

/// Decoded `.fpa` skeletal weapon rig (`FPSKIN01` / `FPSKIN02`).
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponRigMesh {
    pub kind: Option<OxideWeaponKind>,
    pub magic: [u8; 8],
    pub joints: Vec<WeaponJoint>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub skin_joints: Vec<[u32; 12]>,
    pub indices: Vec<u32>,
    pub sections: Vec<WeaponSection>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl WeaponRigMesh {
    /// Parses a binary `.fpa` (`FPSKIN01` or `FPSKIN02`) weapon mesh into meters-scale Y-up RH space.
    pub fn parse_fpa(bytes: &[u8]) -> Result<Self, WeaponRigError> {
        let mut cur = bytes;
        let magic_slice = take_bytes(&mut cur, 8).ok_or(WeaponRigError::Truncated)?;
        let mut magic = [0u8; 8];
        magic.copy_from_slice(magic_slice);
        let (stride, influences) = match &magic {
            b"FPSKIN01" => (FPSKIN01_STRIDE, 8usize),
            b"FPSKIN02" => (FPSKIN02_STRIDE, 12usize),
            _ => return Err(WeaponRigError::InvalidMagic),
        };

        let joints_count =
            read_u32_le(take_bytes(&mut cur, 4).ok_or(WeaponRigError::Truncated)?) as usize;
        let nv = read_u32_le(take_bytes(&mut cur, 4).ok_or(WeaponRigError::Truncated)?) as usize;
        let ni = read_u32_le(take_bytes(&mut cur, 4).ok_or(WeaponRigError::Truncated)?) as usize;
        let np = read_u32_le(take_bytes(&mut cur, 4).ok_or(WeaponRigError::Truncated)?) as usize;
        if !(1..=FPSKIN_MAX_BONES).contains(&joints_count)
            || !(1..=FPSKIN_MAX_VERTS).contains(&nv)
            || !(3..=FPSKIN_MAX_INDICES).contains(&ni)
            || !ni.is_multiple_of(3)
            || !(1..=FPSKIN_MAX_SECTIONS).contains(&np)
        {
            return Err(WeaponRigError::InvalidCounts);
        }

        let mut joints: Vec<WeaponJoint> = Vec::with_capacity(joints_count);
        for i in 0..joints_count {
            let hdr = take_bytes(&mut cur, 44).ok_or(WeaponRigError::Truncated)?;
            let parent = read_i32_le(&hdr[0..4]);
            if parent >= i as i32 || parent < if i == 0 { -1 } else { 0 } {
                return Err(WeaponRigError::InvalidJointHierarchy);
            }
            let mut t = [0.0f32; 10];
            for (k, slot) in t.iter_mut().enumerate() {
                *slot = read_f32_le(&hdr[4 + k * 4..8 + k * 4]);
            }
            let nb = take_bytes(&mut cur, 2).ok_or(WeaponRigError::Truncated)?;
            let nlen = u16::from_le_bytes([nb[0], nb[1]]) as usize;
            let name_bytes = take_bytes(&mut cur, nlen).ok_or(WeaponRigError::Truncated)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| WeaponRigError::InvalidUtf8)?
                .to_owned();

            let raw_rot = Quat::from_xyzw(-t[1], -t[2], t[0], t[3]);
            let local_rotation = if raw_rot.is_finite() && raw_rot.length_squared() > 1e-8 {
                raw_rot.normalize()
            } else {
                Quat::IDENTITY
            };
            let local_translation = Vec3::new(t[5], t[6], -t[4]) * 0.01;
            let raw_scale = Vec3::new(t[8], t[9], t[7]);
            let local_scale = Vec3::new(
                if raw_scale.x.abs() < 1e-4 {
                    1.0
                } else {
                    raw_scale.x
                },
                if raw_scale.y.abs() < 1e-4 {
                    1.0
                } else {
                    raw_scale.y
                },
                if raw_scale.z.abs() < 1e-4 {
                    1.0
                } else {
                    raw_scale.z
                },
            );
            let local_mat = Mat4::from_scale_rotation_translation(
                local_scale,
                local_rotation,
                local_translation,
            );
            let world_bind = if parent < 0 {
                local_mat
            } else {
                joints[parent as usize].world_bind * local_mat
            };
            joints.push(WeaponJoint {
                name,
                parent,
                local_translation,
                local_rotation,
                local_scale,
                world_bind,
                inv_bind: world_bind.inverse(),
            });
        }

        let mut sections = Vec::with_capacity(np);
        let mut ix_sum = 0usize;
        for sec_idx in 0..np {
            let mat_id = read_u32_le(take_bytes(&mut cur, 4).ok_or(WeaponRigError::Truncated)?);
            let count =
                read_u32_le(take_bytes(&mut cur, 4).ok_or(WeaponRigError::Truncated)?) as usize;
            let next_sum = ix_sum
                .checked_add(count)
                .ok_or(WeaponRigError::InvalidCounts)?;
            if !count.is_multiple_of(3) || next_sum > ni {
                return Err(WeaponRigError::InvalidCounts);
            }
            sections.push(WeaponSection {
                slot: sec_idx as u32,
                material_id: mat_id,
                index_start: ix_sum,
                index_count: count,
            });
            ix_sum = next_sum;
        }
        if ix_sum != ni {
            return Err(WeaponRigError::InvalidCounts);
        }

        let v_len = nv
            .checked_mul(stride)
            .ok_or(WeaponRigError::InvalidCounts)?;
        let ix_len = ni.checked_mul(4).ok_or(WeaponRigError::InvalidCounts)?;
        let v_bytes = take_bytes(&mut cur, v_len).ok_or(WeaponRigError::Truncated)?;
        let ix_bytes = take_bytes(&mut cur, ix_len).ok_or(WeaponRigError::Truncated)?;
        if !cur.is_empty() {
            return Err(WeaponRigError::TrailingData);
        }

        let mut positions = Vec::with_capacity(nv);
        let mut normals = Vec::with_capacity(nv);
        let mut uvs = Vec::with_capacity(nv);
        let mut skin_joints = Vec::with_capacity(nv);
        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);

        for row in v_bytes.chunks_exact(stride) {
            let p = Vec3::new(
                read_f32_le(&row[4..8]),
                read_f32_le(&row[8..12]),
                -read_f32_le(&row[0..4]),
            ) * 0.01;
            if !p.is_finite() {
                return Err(WeaponRigError::NonFiniteVertex);
            }
            bounds_min = bounds_min.min(p);
            bounds_max = bounds_max.max(p);

            let n = Vec3::new(
                read_f32_le(&row[16..20]),
                read_f32_le(&row[20..24]),
                -read_f32_le(&row[12..16]),
            )
            .try_normalize()
            .unwrap_or(Vec3::Y);
            let u = read_f32_le(&row[24..28]);
            let v = read_f32_le(&row[28..32]);

            let mut inf = [0u32; 12];
            for (k, slot) in inf.iter_mut().take(influences).enumerate() {
                let packed = read_u32_le(&row[32 + k * 4..36 + k * 4]);
                if ((packed >> 16) as usize) >= joints_count {
                    return Err(WeaponRigError::InvalidIndex);
                }
                *slot = packed;
            }
            positions.push(p.to_array());
            normals.push(n.to_array());
            uvs.push([
                if u.is_finite() { u } else { 0.0 },
                if v.is_finite() { v } else { 0.0 },
            ]);
            skin_joints.push(inf);
        }

        let mut indices = Vec::with_capacity(ni);
        for chunk in ix_bytes.chunks_exact(4) {
            let idx = read_u32_le(chunk);
            if (idx as usize) >= nv {
                return Err(WeaponRigError::InvalidIndex);
            }
            indices.push(idx);
        }

        Ok(Self {
            kind: None,
            magic,
            joints,
            positions,
            normals,
            uvs,
            skin_joints,
            indices,
            sections,
            bounds_min,
            bounds_max,
        })
    }

    /// Parses a binary `.fpa` mesh and tags it with `kind`.
    pub fn parse_fpa_for_kind(kind: OxideWeaponKind, bytes: &[u8]) -> Result<Self, WeaponRigError> {
        let mut rig = Self::parse_fpa(bytes)?;
        rig.kind = Some(kind);
        Ok(rig)
    }

    /// Case-insensitive joint lookup by bone name.
    #[must_use]
    pub fn find_joint(&self, name: &str) -> Option<(usize, &WeaponJoint)> {
        self.joints
            .iter()
            .enumerate()
            .find(|(_, j)| j.name.eq_ignore_ascii_case(name))
    }

    /// Bind-pose muzzle / nock origin in local weapon meters.
    #[must_use]
    pub fn muzzle_local_pos(&self) -> Vec3 {
        if let Some((_, barrel)) = self.find_joint("Barrel") {
            return barrel.world_bind.transform_point3(Vec3::ZERO);
        }
        if let Some((_, nock)) = self.find_joint("bow_string_mid") {
            return nock.world_bind.transform_point3(Vec3::ZERO);
        }
        Vec3::new(
            self.bounds_max.x,
            (self.bounds_min.y + self.bounds_max.y) * 0.5,
            0.0,
        )
    }

    /// Bind-pose grip origin in local weapon meters.
    #[must_use]
    pub fn grip_local_pos(&self) -> Vec3 {
        if let Some((_, grip)) = self.find_joint("Grip") {
            return grip.world_bind.transform_point3(Vec3::ZERO);
        }
        if let Some((_, base)) = self.find_joint("bow_base") {
            return base.world_bind.transform_point3(Vec3::ZERO);
        }
        Vec3::ZERO
    }

    /// Number of decoded triangles (`indices.len() / 3`).
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Collection of the 4 optional `.fpa` skeletal weapon rigs (`Pistol`, `Rifle`, `Shotgun`, `Bow`).
#[derive(Debug, Clone, Default)]
pub struct WeaponRigBank {
    pub pistol: Option<WeaponRigMesh>,
    pub rifle: Option<WeaponRigMesh>,
    pub shotgun: Option<WeaponRigMesh>,
    pub bow: Option<WeaponRigMesh>,
}

impl WeaponRigBank {
    /// Loads whichever of the 4 weapon `.fpa` files exist and parse cleanly under `motion_dir`.
    #[must_use]
    pub fn load_from_motion_dir(motion_dir: &Path) -> Self {
        let mut bank = Self::default();
        if !motion_dir.is_dir() {
            return bank;
        }
        for kind in OxideWeaponKind::ALL {
            let path = motion_dir.join(kind.fpa_filename());
            if path.is_file()
                && let Ok(bytes) = std::fs::read(&path)
                && let Ok(rig) = WeaponRigMesh::parse_fpa_for_kind(kind, &bytes)
            {
                bank.set(kind, Some(rig));
            }
        }
        bank
    }

    /// Loads and validates all 4 weapon `.fpa` rigs under `motion_dir`, failing on missing or corrupt files.
    pub fn load_from_motion_dir_strict(motion_dir: &Path) -> Result<Self, WeaponRigError> {
        let mut bank = Self::default();
        for kind in OxideWeaponKind::ALL {
            let path = motion_dir.join(kind.fpa_filename());
            let bytes = std::fs::read(&path)
                .map_err(|err| WeaponRigError::Io(format!("{}: {err}", path.display())))?;
            let rig = WeaponRigMesh::parse_fpa_for_kind(kind, &bytes)?;
            bank.set(kind, Some(rig));
        }
        Ok(bank)
    }

    /// Discovers the mounted Oxide `motion/` directory if present and loads available weapon `.fpa` rigs.
    #[must_use]
    pub fn load_optional_default_rigs() -> Self {
        find_weapon_motion_dir()
            .map(|dir| Self::load_from_motion_dir(&dir))
            .unwrap_or_default()
    }

    /// Returns a reference to the loaded rig for `kind`, if available.
    #[must_use]
    pub const fn get(&self, kind: OxideWeaponKind) -> Option<&WeaponRigMesh> {
        match kind {
            OxideWeaponKind::Pistol => self.pistol.as_ref(),
            OxideWeaponKind::Rifle => self.rifle.as_ref(),
            OxideWeaponKind::Shotgun => self.shotgun.as_ref(),
            OxideWeaponKind::Bow => self.bow.as_ref(),
        }
    }

    /// Number of weapon rigs successfully loaded (`0..=4`).
    #[must_use]
    pub const fn loaded_count(&self) -> usize {
        self.pistol.is_some() as usize
            + self.rifle.is_some() as usize
            + self.shotgun.is_some() as usize
            + self.bow.is_some() as usize
    }

    /// True if all 4 `.fpa` weapon rigs are loaded.
    #[must_use]
    pub const fn all_loaded(&self) -> bool {
        self.loaded_count() == 4
    }

    fn set(&mut self, kind: OxideWeaponKind, rig: Option<WeaponRigMesh>) {
        match kind {
            OxideWeaponKind::Pistol => self.pistol = rig,
            OxideWeaponKind::Rifle => self.rifle = rig,
            OxideWeaponKind::Shotgun => self.shotgun = rig,
            OxideWeaponKind::Bow => self.bow = rig,
        }
    }
}

/// Locates the Oxide archive `motion/` directory containing the `.fpa` weapon rigs, if mounted on disk.
#[must_use]
pub fn find_weapon_motion_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(archive_env) = std::env::var_os("OXIDE_MST_ARCHIVE") {
        candidates.push(PathBuf::from(archive_env).join("motion"));
    }
    candidates.extend([
        PathBuf::from("port_mounts/port-archives/hyper-mst/motion"),
        PathBuf::from("../port_mounts/port-archives/hyper-mst/motion"),
        PathBuf::from("../../port_mounts/port-archives/hyper-mst/motion"),
    ]);
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        candidates
            .push(Path::new(manifest_dir).join("../../port_mounts/port-archives/hyper-mst/motion"));
    }
    candidates
        .into_iter()
        .find(|dir| dir.is_dir() && dir.join(OxideWeaponKind::Pistol.fpa_filename()).is_file())
}

#[inline]
fn take_bytes<'a>(cursor: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (head, tail) = cursor.split_at_checked(len)?;
    *cursor = tail;
    Some(head)
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_i32_le(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_fpa(joints_count: usize, bone_names: &[&str], magic: &[u8; 8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(magic);
        out.extend_from_slice(&(joints_count as u32).to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes()); // nv
        out.extend_from_slice(&3u32.to_le_bytes()); // ni
        out.extend_from_slice(&1u32.to_le_bytes()); // np

        for i in 0..joints_count {
            let parent: i32 = if i == 0 { -1 } else { 0 };
            out.extend_from_slice(&parent.to_le_bytes());
            // qx, qy, qz, qw, px_cm, py_cm, pz_cm, sx, sy, sz
            let vals = [
                0.0f32,
                0.0,
                0.0,
                1.0,
                (i as f32) * 10.0,
                0.0,
                5.0,
                1.0,
                1.0,
                1.0,
            ];
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let name = bone_names[i].as_bytes();
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(name);
        }

        // 1 section
        out.extend_from_slice(&42u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());

        let influences = if magic == b"FPSKIN02" { 12 } else { 8 };
        let verts = [[0.0f32, 0.0, 0.0], [10.0, 5.0, 0.0], [0.0, 15.0, 2.0]];
        for p in verts {
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
            // normal
            for c in [0.0f32, 0.0, 1.0] {
                out.extend_from_slice(&c.to_le_bytes());
            }
            // uv
            out.extend_from_slice(&0.5f32.to_le_bytes());
            out.extend_from_slice(&0.5f32.to_le_bytes());
            // bone influences
            for k in 0..influences {
                let packed: u32 = if k == 0 { 65535 } else { 0 };
                out.extend_from_slice(&packed.to_le_bytes());
            }
        }
        for idx in [0u32, 1, 2] {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        out
    }

    #[test]
    fn weapon_specs_match_oxide_archetypes() {
        let pistol = OxideWeaponKind::Pistol.spec();
        assert_eq!(pistol.fpa_filename, "SKM_Pistol.fpa");
        assert_eq!(pistol.ammo_kind, OxideAmmoKind::NineMm);
        assert_eq!(pistol.mag_capacity, 15);
        assert_eq!(pistol.fire_mode, OxideFireMode::SemiAuto);
        assert_eq!(pistol.base_damage, 28.0);

        let rifle = OxideWeaponKind::Rifle.spec();
        assert_eq!(rifle.fpa_filename, "SKM_Rifle.fpa");
        assert_eq!(rifle.ammo_kind, OxideAmmoKind::SevenSixTwo);
        assert_eq!(rifle.mag_capacity, 30);
        assert_eq!(rifle.fire_mode, OxideFireMode::FullAuto);
        assert_eq!(rifle.base_damage, 34.0);

        let shotgun = OxideWeaponKind::Shotgun.spec();
        assert_eq!(shotgun.fpa_filename, "SKM_Shotgun.fpa");
        assert_eq!(shotgun.ammo_kind, OxideAmmoKind::Buckshot);
        assert_eq!(shotgun.mag_capacity, 8);
        assert_eq!(shotgun.pellets, 8);
        assert_eq!(shotgun.base_damage, 16.0);
        assert_eq!(shotgun.base_damage * f32::from(shotgun.pellets), 128.0);

        let bow = OxideWeaponKind::Bow.spec();
        assert_eq!(bow.fpa_filename, "SKM_Bow_Legend.fpa");
        assert_eq!(bow.ammo_kind, OxideAmmoKind::Arrow);
        assert_eq!(bow.fire_mode, OxideFireMode::DrawRelease);
        assert_eq!(bow.base_damage, 45.0);
        assert_eq!(bow.max_damage, 85.0);
        assert!(bow.gravity_mps2 > 0.0);
    }

    #[test]
    fn pistol_firing_semi_auto_depletion_and_reload() {
        let mut arsenal = OxideArsenal::new();
        assert_eq!(arsenal.equipped(), OxideWeaponKind::Pistol);
        assert_eq!(arsenal.active_mag(), 15);
        assert_eq!(arsenal.active_reserve(), 60);

        // Holding trigger without a fresh edge press must NOT auto-fire semi-auto Pistol.
        let origin = Vec3::new(0.0, 1.6, 0.0);
        let aim = Vec3::NEG_Z;
        let first = arsenal
            .step(
                0.016,
                WeaponInput {
                    trigger_just_pressed: true,
                    trigger_held: true,
                    ..Default::default()
                },
                origin,
                aim,
            )
            .expect("first semi-auto pistol shot should fire");
        assert_eq!(first.damage_per_projectile, 28.0);
        assert_eq!(first.remaining_mag, 14);

        let held_follow = arsenal.step(
            0.25,
            WeaponInput {
                trigger_just_pressed: false,
                trigger_held: true,
                ..Default::default()
            },
            origin,
            aim,
        );
        assert!(
            held_follow.is_none(),
            "semi-auto must require release before next shot"
        );

        // Deplete remaining 14 rounds.
        for expected_rem in (0..14).rev() {
            let ev = arsenal
                .step(
                    0.25,
                    WeaponInput {
                        trigger_just_pressed: true,
                        ..Default::default()
                    },
                    origin,
                    aim,
                )
                .expect("chambered round should fire after cooldown");
            assert_eq!(ev.remaining_mag, expected_rem);
        }
        assert_eq!(arsenal.active_mag(), 0);
        assert!(
            arsenal.try_fire(origin, aim).is_none(),
            "empty magazine must refuse firing"
        );

        // Start timed reload and verify firing stays blocked until reload completes.
        assert!(arsenal.start_reload());
        assert!(arsenal.is_reloading());
        assert!(arsenal.try_fire(origin, aim).is_none());

        arsenal.step(0.60, WeaponInput::default(), origin, aim);
        assert!(arsenal.is_reloading());
        assert!(arsenal.reload_progress() > 0.3);

        arsenal.step(0.90, WeaponInput::default(), origin, aim);
        assert!(!arsenal.is_reloading());
        assert_eq!(arsenal.active_mag(), 15);
        assert_eq!(arsenal.active_reserve(), 45);
    }

    #[test]
    fn rifle_full_auto_cadence_ads_zoom_and_recoil_recovery() {
        let mut arsenal = OxideArsenal::new();
        assert!(arsenal.equip(OxideWeaponKind::Rifle));
        assert_eq!(arsenal.active_mag(), 30);

        let origin = Vec3::ZERO;
        let aim = Vec3::NEG_Z;

        // Ramp into full ADS and verify fov_mul interpolates down to 0.65.
        for _ in 0..20 {
            arsenal.step(
                0.02,
                WeaponInput {
                    ads_held: true,
                    ..Default::default()
                },
                origin,
                aim,
            );
        }
        assert!((arsenal.ads_alpha() - 1.0).abs() < 1e-5);
        assert!((arsenal.fov_mul() - 0.65).abs() < 1e-5);
        assert!(arsenal.current_spread_rad() < OxideWeaponKind::Rifle.spec().hip_spread_rad);

        // Hold trigger for 0.25s at 0.05s steps -> fires at t=0.05, 0.15, 0.25 (3 shots).
        let mut fired_count = 0u32;
        for _ in 0..5 {
            if let Some(ev) = arsenal.step(
                0.05,
                WeaponInput {
                    trigger_held: true,
                    ads_held: true,
                    ..Default::default()
                },
                origin,
                aim,
            ) {
                fired_count += 1;
                assert_eq!(ev.damage_per_projectile, 34.0);
                assert!(ev.is_ads);
            }
        }
        assert_eq!(fired_count, 3);
        assert_eq!(arsenal.active_mag(), 27);
        let peak_recoil = arsenal.recoil_offset().y;
        let peak_bloom = arsenal.current_bloom_rad();
        assert!(peak_recoil > 0.0);
        assert!(peak_bloom > 0.0);

        // Release trigger and ADS: recoil, bloom, and fov_mul recover smoothly.
        for _ in 0..40 {
            arsenal.step(0.05, WeaponInput::default(), origin, aim);
        }
        assert!(arsenal.recoil_offset().length() < 1e-4);
        assert_eq!(arsenal.current_bloom_rad(), 0.0);
        assert!((arsenal.fov_mul() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rifle_releases_ads_faster_and_grades_recoil_through_the_transition() {
        let spec = OxideWeaponKind::Rifle.spec();
        let sample_shot = |ads_seconds| {
            let mut arsenal = OxideArsenal::new();
            assert!(arsenal.equip(spec.kind));
            arsenal.step(
                ads_seconds,
                WeaponInput {
                    ads_held: true,
                    ..Default::default()
                },
                Vec3::ZERO,
                Vec3::NEG_Z,
            );
            let shot = arsenal
                .try_fire(Vec3::ZERO, Vec3::NEG_Z)
                .expect("rifle shot");
            (arsenal, shot.recoil_kick.y)
        };

        let (_, hip_recoil) = sample_shot(0.0);
        let (_, halfway_recoil) = sample_shot(spec.ads_transition_s * 0.5);
        let (mut aimed, sighted_recoil) = sample_shot(spec.ads_transition_s);
        assert!(hip_recoil > halfway_recoil && halfway_recoil > sighted_recoil);
        assert!((halfway_recoil - (hip_recoil + sighted_recoil) * 0.5).abs() < 1e-6);

        aimed.step(
            spec.ads_exit_s * 0.5,
            WeaponInput::default(),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        assert!((aimed.ads_alpha() - 0.5).abs() < 1e-6);
        aimed.step(
            spec.ads_exit_s * 0.5,
            WeaponInput::default(),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        assert_eq!(aimed.ads_alpha(), 0.0);
        assert_eq!(aimed.fov_mul(), 1.0);
    }

    #[test]
    fn shotgun_multi_pellet_spread_spawns_eight_distinct_pellets() {
        let mut arsenal = OxideArsenal::new();
        assert!(arsenal.equip(OxideWeaponKind::Shotgun));

        let origin = Vec3::new(0.0, 1.5, 0.0);
        let aim = Vec3::NEG_Z;
        let event = arsenal
            .try_fire(origin, aim)
            .expect("shotgun should fire 8 pellets");
        assert_eq!(event.projectile_count, 8);
        assert_eq!(event.damage_per_projectile, 16.0);
        assert_eq!(event.remaining_mag, 7);
        assert_eq!(arsenal.projectiles().len(), 8);

        let dirs: Vec<Vec3> = arsenal
            .projectiles()
            .iter()
            .map(|p| {
                assert_eq!(p.kind, ProjectileKind::BuckshotPellet);
                assert_eq!(p.damage, 16.0);
                p.forward_dir()
            })
            .collect();

        // All 8 pellets remain inside the cone and diverge from one another.
        let max_cone = OxideWeaponKind::Shotgun.spec().hip_spread_rad + 1e-3;
        for (i, &di) in dirs.iter().enumerate() {
            let angle = di.dot(aim).clamp(-1.0, 1.0).acos();
            assert!(
                angle <= max_cone,
                "pellet {i} exceeded spread cone: {angle} > {max_cone}"
            );
            for (j, &dj) in dirs.iter().enumerate().skip(i + 1) {
                assert!(
                    di.distance(dj) > 1e-3,
                    "pellets {i} and {j} collapsed to identical direction"
                );
            }
        }
    }

    #[test]
    fn bow_draw_charge_scales_damage_speed_and_parabolic_drop() {
        let mut arsenal = OxideArsenal::new();
        assert!(arsenal.equip(OxideWeaponKind::Bow));
        let origin = Vec3::new(0.0, 2.0, 0.0);
        let aim = Vec3::NEG_Z;

        // 1. Minimum quick-shot (0% draw -> 45 dmg, 28 m/s).
        let min_ev = arsenal
            .fire_bow_charged(origin, aim, 0.0)
            .expect("minimum draw arrow");
        assert!((min_ev.damage_per_projectile - 45.0).abs() < 1e-4);
        assert!((min_ev.muzzle_velocity.length() - 28.0).abs() < 1.0);

        // Reload next arrow.
        assert!(arsenal.start_reload());
        arsenal.step(0.6, WeaponInput::default(), origin, aim);
        assert_eq!(arsenal.active_mag(), 1);

        // 2. Half draw (~50% -> 65 dmg) via held input.
        arsenal.step(
            0.475,
            WeaponInput {
                trigger_just_pressed: true,
                trigger_held: true,
                ..Default::default()
            },
            origin,
            aim,
        );
        assert!(arsenal.is_bow_drawing());
        assert!((arsenal.bow_draw_charge() - 0.5).abs() < 1e-3);
        let half_ev = arsenal
            .step(
                0.016,
                WeaponInput {
                    trigger_held: false,
                    ..Default::default()
                },
                origin,
                aim,
            )
            .expect("half-draw release");
        assert!((half_ev.damage_per_projectile - 65.0).abs() < 0.25);

        // Reload and draw to 100% -> 85 dmg, 64 m/s.
        arsenal.clear_projectiles();
        assert!(arsenal.start_reload());
        arsenal.step(0.6, WeaponInput::default(), origin, aim);
        arsenal.step(
            1.2,
            WeaponInput {
                trigger_just_pressed: true,
                trigger_held: true,
                ..Default::default()
            },
            origin,
            aim,
        );
        assert!((arsenal.bow_draw_charge() - 1.0).abs() < 1e-5);
        let full_ev = arsenal
            .step(
                0.016,
                WeaponInput {
                    trigger_held: false,
                    ..Default::default()
                },
                origin,
                aim,
            )
            .expect("full-draw release");
        assert!((full_ev.damage_per_projectile - 85.0).abs() < 1e-4);
        assert!((full_ev.muzzle_velocity.length() - 64.0).abs() < 1.0);

        // Simulate 1 second of arrow flight and verify parabolic drop under gravity.
        let initial_y = arsenal.projectiles()[0].pos.y;
        for _ in 0..20 {
            let hits = arsenal.step_projectiles(0.05, &[]);
            assert!(hits.is_empty());
        }
        let after_y = arsenal.projectiles()[0].pos.y;
        assert!(
            after_y < initial_y - 3.5,
            "arrow should drop under gravity: initial_y={initial_y}, after_y={after_y}"
        );
    }

    #[test]
    fn inventory_bow_spends_one_arrow_on_release_and_none_on_cancel() {
        let mut arsenal = OxideArsenal::new();
        let kind = OxideWeaponKind::Bow;
        arsenal.set_mag(kind, 0);
        arsenal.set_reserve(OxideAmmoKind::Arrow, 1);
        let input = WeaponInput {
            select_weapon: Some(kind),
            trigger_held: true,
            ..Default::default()
        };
        let mut available = 1;
        let mut take = |ammo, count: u32| {
            assert_eq!(ammo, OxideAmmoKind::Arrow);
            let used = count.min(available);
            available -= used;
            used
        };

        assert!(
            arsenal
                .step_with_inventory(0.1, input, Vec3::ZERO, Vec3::NEG_Z, &mut take)
                .is_none()
        );
        assert!(arsenal.is_bow_drawing());
        arsenal.cancel_bow_draw();
        assert!(
            arsenal
                .step_with_inventory(
                    0.1,
                    WeaponInput::default(),
                    Vec3::ZERO,
                    Vec3::NEG_Z,
                    &mut take
                )
                .is_none()
        );
        assert_eq!(arsenal.active_reserve(), 1);
        assert!(
            arsenal
                .step_with_inventory(0.2, input, Vec3::ZERO, Vec3::NEG_Z, &mut take)
                .is_none()
        );
        let arrow = arsenal
            .step_with_inventory(
                0.1,
                WeaponInput::default(),
                Vec3::ZERO,
                Vec3::NEG_Z,
                &mut take,
            )
            .unwrap();
        assert_eq!(arrow.weapon, kind);
        assert_eq!((arrow.remaining_mag, arrow.remaining_reserve), (0, 0));
        assert_eq!(available, 0);
        assert_eq!(arsenal.projectiles().len(), 1);
    }

    #[test]
    fn projectile_ray_sphere_and_capsule_hit_detection() {
        // Exact ray/segment primitives.
        assert!(
            ray_sphere_intersect(
                Vec3::ZERO,
                Vec3::NEG_Z,
                50.0,
                Vec3::new(0.0, 0.0, -20.0),
                0.8
            )
            .is_some()
        );
        assert!(
            ray_sphere_intersect(
                Vec3::ZERO,
                Vec3::NEG_Z,
                50.0,
                Vec3::new(2.0, 0.0, -20.0),
                0.8
            )
            .is_none()
        );
        assert!(
            ray_capsule_intersect(
                Vec3::new(0.0, 1.2, 0.0),
                Vec3::NEG_Z,
                50.0,
                Vec3::new(0.0, 0.5, -18.0),
                Vec3::new(0.0, 1.8, -18.0),
                0.5,
            )
            .is_some()
        );

        // Live projectile hit detection against a creature capsule + non-critical chest shot.
        let mut arsenal = OxideArsenal::new();
        arsenal.equip(OxideWeaponKind::Rifle);
        // Set ADS fully so center tracer shoots straight along aim_dir.
        for _ in 0..15 {
            arsenal.step(
                0.02,
                WeaponInput {
                    ads_held: true,
                    ..Default::default()
                },
                Vec3::ZERO,
                Vec3::NEG_Z,
            );
        }

        let origin = Vec3::new(0.0, 1.0, 0.0);
        let aim = Vec3::NEG_Z;
        arsenal.try_fire(origin, aim).expect("rifle shot");

        let targets = [
            CreatureHitTarget::from_standing(7, Vec3::new(0.0, 0.0, -14.0), 1.9, 0.55),
            CreatureHitTarget::from_standing(9, Vec3::new(6.0, 0.0, -14.0), 1.9, 0.55),
        ];

        let hits = arsenal.step_projectiles(0.04, &targets);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].target_id, 7);
        assert_eq!(hits[0].damage, 34.0);
        assert!(!hits[0].critical);
        assert!(
            arsenal.projectiles().is_empty(),
            "hit projectile must despawn"
        );

        // World terrain occlusion blocks hit on creature behind hill/wall.
        arsenal.step(
            0.15,
            WeaponInput {
                ads_held: true,
                ..Default::default()
            },
            origin,
            aim,
        );
        arsenal.try_fire(origin, aim).expect("second rifle shot");
        let occluded_hits = arsenal.step_projectiles_with_world(0.04, &targets, |_, _| Some(0.25));
        assert!(occluded_hits.is_empty());
        assert!(arsenal.projectiles().is_empty());

        // Critical headshot hit + sphere hit target check.
        let head_targets = [
            CreatureHitTarget::from_standing(11, Vec3::new(0.0, 0.0, -14.0), 1.9, 0.55),
            CreatureHitTarget::sphere(12, Vec3::new(10.0, 1.0, -14.0), 0.6),
        ];
        arsenal.step(
            0.15,
            WeaponInput {
                ads_held: true,
                ..Default::default()
            },
            origin,
            aim,
        );
        arsenal
            .try_fire(Vec3::new(0.0, 1.75, 0.0), aim)
            .expect("headshot rifle shot");
        let crit_hits = arsenal.step_projectiles(0.04, &head_targets);
        assert_eq!(crit_hits.len(), 1);
        assert_eq!(crit_hits[0].target_id, 11);
        assert!(crit_hits[0].critical);
        assert_eq!(crit_hits[0].damage, 34.0 * 1.5);

        arsenal.step(
            0.15,
            WeaponInput {
                ads_held: true,
                ..Default::default()
            },
            origin,
            aim,
        );
        arsenal
            .try_fire(Vec3::new(10.0, 1.0, 0.0), aim)
            .expect("sphere target shot");
        let sphere_hits = arsenal.step_projectiles(0.04, &head_targets);
        assert_eq!(sphere_hits.len(), 1);
        assert_eq!(sphere_hits[0].target_id, 12);
        assert!(!sphere_hits[0].critical);
        assert_eq!(sphere_hits[0].damage, 34.0);
    }

    #[test]
    fn fpa_weapon_rig_parsing_synthetic_and_optional_archive() {
        let syn_bytes = build_synthetic_fpa(2, &["Root", "Barrel"], b"FPSKIN01");
        let syn_rig = WeaponRigMesh::parse_fpa_for_kind(OxideWeaponKind::Pistol, &syn_bytes)
            .expect("synthetic FPSKIN01 rig should parse");
        assert_eq!(syn_rig.joints.len(), 2);
        assert_eq!(syn_rig.triangle_count(), 1);
        assert!(syn_rig.find_joint("barrel").is_some());
        assert!((syn_rig.muzzle_local_pos() - Vec3::new(0.0, 0.10, -0.10)).length() < 1e-4);

        let syn_v2 = build_synthetic_fpa(2, &["Root", "Barrel"], b"FPSKIN02");
        let syn_rig_v2 = WeaponRigMesh::parse_fpa_for_kind(OxideWeaponKind::Rifle, &syn_v2)
            .expect("synthetic FPSKIN02 rig should parse");
        assert_eq!(syn_rig_v2.magic, *b"FPSKIN02");
        assert_eq!(syn_rig_v2.triangle_count(), 1);

        assert_eq!(
            WeaponRigMesh::parse_fpa(b"BADMAGIC12345678"),
            Err(WeaponRigError::InvalidMagic)
        );

        // If the Oxide motion archive is mounted on disk, parse all 4 real weapon .fpa rigs.
        if let Some(motion_dir) = find_weapon_motion_dir() {
            let bank = WeaponRigBank::load_from_motion_dir_strict(&motion_dir)
                .expect("all 4 weapon .fpa rigs in mounted motion dir should parse");
            assert!(bank.all_loaded());
            for kind in OxideWeaponKind::ALL {
                let rig = bank.get(kind).expect("rig present");
                assert!(rig.triangle_count() > 1000);
                assert!(!rig.joints.is_empty());
            }
            assert!(bank.pistol.as_ref().unwrap().find_joint("Barrel").is_some());
            assert!(bank.rifle.as_ref().unwrap().find_joint("Barrel").is_some());
            assert!(
                bank.shotgun
                    .as_ref()
                    .unwrap()
                    .find_joint("Barrel")
                    .is_some()
            );
            assert!(
                bank.bow
                    .as_ref()
                    .unwrap()
                    .find_joint("bow_string_mid")
                    .is_some()
            );
        }
    }
}
