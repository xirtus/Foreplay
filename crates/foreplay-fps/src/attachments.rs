//! Modular weapon attachment socket tree, compatibility/rail-clearance validation,
//! and deterministic stat synthesis onto [`ProceduralWeaponRig`] and [`Projectile`].
//!
//! Clean-room `MPL-2.0` synthesis inspired by Dunpix Ultimate Weapon Customization
//! System (`DUWepCustSys`), upgraded with:
//! - **10 modular slots** (`Barrel`, `Muzzle`, `Optic`, `Handguard`, `Underbarrel`,
//!   `TacticalRail`, `Magazine`, `Stock`, `AmmoType`, `CamoSkin`).
//! - **Hierarchical child sockets**: equipping a [`AttachmentSlotKind::Handguard`]
//!   dynamically unlocks child [`AttachmentSlotKind::Underbarrel`] and
//!   [`AttachmentSlotKind::TacticalRail`] sockets; unequipping or swapping the parent
//!   cleanly cascades and returns detached children to [`AttachmentInventory`].
//! - **Compatibility & Picatinny/M-LOK rail clearance checks**: rejects incompatible
//!   weapon platforms, missing/forbidden tags, mutual exclusions
//!   ([`AttachmentError::IncompatiblePart`]), and overlapping millimeter rail spans
//!   ([`AttachmentError::RailCollision`]) transactionally without partial mutation.
//! - **Deterministic stat synthesis ([`CompiledWeaponStats`])**: aggregates recoil
//!   pitch/yaw multipliers, ADS speed, sway damping, muzzle velocity, ballistic
//!   penetration bonus, magazine capacity, sound suppression (`is_suppressed`), camo
//!   tints, and active [`OpticSpec`] magnification directly onto [`ProceduralWeaponRig`].

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ballistics::Projectile;
use crate::finite_math::{Fnv1a64, safe_clamp_f32, sanitize_f32};
use crate::weapon::{OpticSpec, ProceduralWeaponRig, WeaponFeelConfig};

/// Modular weapon attachment socket kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AttachmentSlotKind {
    Barrel,
    Muzzle,
    Optic,
    Handguard,
    Underbarrel,
    TacticalRail,
    Magazine,
    Stock,
    AmmoType,
    CamoSkin,
}

impl AttachmentSlotKind {
    /// Canonical deterministic iteration order across all 10 modular weapon slots.
    pub const ALL: [Self; 10] = [
        Self::Barrel,
        Self::Muzzle,
        Self::Optic,
        Self::Handguard,
        Self::Underbarrel,
        Self::TacticalRail,
        Self::Magazine,
        Self::Stock,
        Self::AmmoType,
        Self::CamoSkin,
    ];

    /// Conventional hierarchical parent slot for dependent sockets, if any.
    ///
    /// `Underbarrel` and `TacticalRail` mount onto a `Handguard`.
    #[must_use]
    pub const fn default_parent_slot(self) -> Option<Self> {
        match self {
            Self::Underbarrel | Self::TacticalRail => Some(Self::Handguard),
            Self::Barrel
            | Self::Muzzle
            | Self::Optic
            | Self::Handguard
            | Self::Magazine
            | Self::Stock
            | Self::AmmoType
            | Self::CamoSkin => None,
        }
    }
}

/// Physical rail or mounting clearance zone on the weapon chassis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RailZone {
    TopReceiverRail,
    TopHandguardRail,
    BottomHandguardRail,
    LeftHandguardRail,
    RightHandguardRail,
    MuzzleCrown,
    MagazineWell,
}

/// Physical clearance interval `[start_mm, end_mm)` occupied on a [`RailZone`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RailOccupancy {
    pub zone: RailZone,
    /// Longitudinal half-open interval `[start_mm, end_mm)` in millimeters.
    /// `None` locks the entire [`RailZone`] exclusively.
    pub span_mm: Option<(i32, i32)>,
}

impl RailOccupancy {
    /// Occupies the entire [`RailZone`] exclusively.
    #[must_use]
    pub const fn full(zone: RailZone) -> Self {
        Self {
            zone,
            span_mm: None,
        }
    }

    /// Occupies a half-open millimeter interval `[start_mm, end_mm)` on `zone`.
    ///
    /// Automatically orders endpoints so `start <= end`.
    #[must_use]
    pub const fn span(zone: RailZone, start_mm: i32, end_mm: i32) -> Self {
        let (lo, hi) = if start_mm <= end_mm {
            (start_mm, end_mm)
        } else {
            (end_mm, start_mm)
        };
        Self {
            zone,
            span_mm: Some((lo, hi)),
        }
    }

    /// Returns `true` if `self` physically overlaps `other` on the same [`RailZone`].
    ///
    /// Flush touching spans such as `[0, 120)` and `[120, 220)` do not collide.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        if !matches!(
            (self.zone, other.zone),
            (RailZone::TopReceiverRail, RailZone::TopReceiverRail)
                | (RailZone::TopHandguardRail, RailZone::TopHandguardRail)
                | (RailZone::BottomHandguardRail, RailZone::BottomHandguardRail)
                | (RailZone::LeftHandguardRail, RailZone::LeftHandguardRail)
                | (RailZone::RightHandguardRail, RailZone::RightHandguardRail)
                | (RailZone::MuzzleCrown, RailZone::MuzzleCrown)
                | (RailZone::MagazineWell, RailZone::MagazineWell)
        ) {
            return false;
        }
        match (self.span_mm, other.span_mm) {
            (None, _) | (_, None) => true,
            (Some((a_start, a_end)), Some((b_start, b_end))) => a_start < b_end && b_start < a_end,
        }
    }
}

/// Errors returned by modular weapon attachment validation and inventory operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AttachmentError {
    #[error("attachment slot {slot:?} is locked; equip parent {required_parent:?} first")]
    SlotLocked {
        slot: AttachmentSlotKind,
        required_parent: AttachmentSlotKind,
    },
    #[error("attachment `{part_id}` is incompatible: {reason}")]
    IncompatiblePart { part_id: String, reason: String },
    #[error("rail clearance collision for `{part_id}` against `{conflicting_part_id}` on {zone:?}")]
    RailCollision {
        part_id: String,
        conflicting_part_id: String,
        zone: RailZone,
    },
    #[error("attachment `{0}` not found in inventory")]
    PartNotInInventory(String),
    #[error("invalid attachment definition `{part_id}`: {reason}")]
    InvalidPartDefinition { part_id: String, reason: String },
}

/// Deterministic numeric & functional modifiers contributed by an [`AttachmentPart`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttachmentStatModifiers {
    /// Multiplier applied to upward pitch recoil per shot (neutral `1.0`).
    pub recoil_pitch_mult: f32,
    /// Multiplier applied to horizontal yaw recoil per shot (neutral `1.0`).
    pub recoil_yaw_mult: f32,
    /// Multiplier applied to [`WeaponFeelConfig::ads_blend_speed`] (neutral `1.0`).
    pub ads_speed_mult: f32,
    /// Multiplier applied to [`WeaponFeelConfig::sway_damping`] (neutral `1.0`).
    pub sway_damping_mult: f32,
    /// Additive delta added to [`WeaponFeelConfig::sway_damping`] after multiplication.
    pub sway_damping_bonus: f32,
    /// Multiplier applied to projectile muzzle speed (neutral `1.0`).
    pub muzzle_velocity_mult: f32,
    /// Additive delta in m/s applied to muzzle speed after multiplication.
    pub muzzle_velocity_bonus_mps: f32,
    /// Multiplier applied to base ballistic penetration energy (neutral `1.0`).
    pub penetration_energy_mult: f32,
    /// Additive penetration energy bonus (Joules/normalized units) after multiplication.
    pub penetration_energy_bonus: f32,
    /// Multiplier applied to base projectile damage (neutral `1.0`).
    pub damage_mult: f32,
    /// Multiplier applied to cyclic fire rate in RPM (neutral `1.0`).
    pub fire_rate_mult: f32,
    /// Multiplier applied to reload duration in seconds (neutral `1.0`).
    pub reload_time_mult: f32,
    /// Multiplier applied to hipfire angular spread in degrees (neutral `1.0`).
    pub hip_spread_mult: f32,
    /// Signed magazine round-count adjustment (e.g., `+15` extended baseplate).
    pub magazine_capacity_delta: i32,
    /// Optional explicit magazine capacity override (e.g., `Some(60)` for a drum mag).
    pub magazine_capacity_override: Option<u32>,
    /// Signed attachment weight in kilograms.
    pub mass_kg_delta: f32,
    /// Acoustic discharge signature delta in decibels (e.g., `-34.0` for suppressors).
    pub noise_db_delta: f32,
    /// True if this attachment acoustically suppresses muzzle blast (`is_suppressed = true`).
    pub grants_suppression: bool,
    /// Optional optic specification override replacing the weapon's iron sights.
    pub optic_override: Option<OpticSpec>,
    /// Optional primary masked camo tint (`DUWepCustSys` `MaskedColor1` parity).
    pub camo_primary_rgba: Option<[f32; 4]>,
    /// Optional secondary masked camo tint (`DUWepCustSys` `MaskedColor2` parity).
    pub camo_secondary_rgba: Option<[f32; 4]>,
}

impl Default for AttachmentStatModifiers {
    fn default() -> Self {
        Self {
            recoil_pitch_mult: 1.0,
            recoil_yaw_mult: 1.0,
            ads_speed_mult: 1.0,
            sway_damping_mult: 1.0,
            sway_damping_bonus: 0.0,
            muzzle_velocity_mult: 1.0,
            muzzle_velocity_bonus_mps: 0.0,
            penetration_energy_mult: 1.0,
            penetration_energy_bonus: 0.0,
            damage_mult: 1.0,
            fire_rate_mult: 1.0,
            reload_time_mult: 1.0,
            hip_spread_mult: 1.0,
            magazine_capacity_delta: 0,
            magazine_capacity_override: None,
            mass_kg_delta: 0.0,
            noise_db_delta: 0.0,
            grants_suppression: false,
            optic_override: None,
            camo_primary_rgba: None,
            camo_secondary_rgba: None,
        }
    }
}

/// Modular weapon attachment descriptor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttachmentPart {
    pub id: String,
    pub display_name: String,
    pub slot: AttachmentSlotKind,
    /// If non-empty, restricts equipping to weapons whose `weapon_id` or `platform_tags` match.
    pub compatible_weapons: BTreeSet<String>,
    /// Capability / mounting tags contributed while equipped (e.g., `"rail.picatinny"`, `"threaded_muzzle"`).
    pub provided_tags: BTreeSet<String>,
    /// Tags that must be present on the weapon chassis or another surviving attachment.
    pub required_tags: BTreeSet<String>,
    /// Tags that must NOT be present anywhere on the weapon chassis or surviving attachments.
    pub forbidden_tags: BTreeSet<String>,
    /// Specific attachment IDs mutually exclusive with this part.
    pub incompatible_part_ids: BTreeSet<String>,
    /// Child attachment slots unlocked while this part is mounted.
    ///
    /// Defaults to `{Underbarrel, TacticalRail}` for `AttachmentSlotKind::Handguard`.
    pub unlocked_child_slots: BTreeSet<AttachmentSlotKind>,
    /// Physical rail/clearance footprints checked against the base weapon and other parts.
    pub rail_occupancies: Vec<RailOccupancy>,
    /// Numeric and functional weapon modifiers contributed while mounted.
    pub stats: AttachmentStatModifiers,
}

impl AttachmentPart {
    /// Creates a new attachment part.
    ///
    /// When `slot == AttachmentSlotKind::Handguard`, `unlocked_child_slots` defaults
    /// to `{Underbarrel, TacticalRail}` (override via [`Self::with_unlocked_child_slots`]).
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        display_name: impl Into<String>,
        slot: AttachmentSlotKind,
    ) -> Self {
        let mut unlocked_child_slots = BTreeSet::new();
        if slot == AttachmentSlotKind::Handguard {
            unlocked_child_slots.insert(AttachmentSlotKind::Underbarrel);
            unlocked_child_slots.insert(AttachmentSlotKind::TacticalRail);
        }
        Self {
            id: id.into(),
            display_name: display_name.into(),
            slot,
            compatible_weapons: BTreeSet::new(),
            provided_tags: BTreeSet::new(),
            required_tags: BTreeSet::new(),
            forbidden_tags: BTreeSet::new(),
            incompatible_part_ids: BTreeSet::new(),
            unlocked_child_slots,
            rail_occupancies: Vec::new(),
            stats: AttachmentStatModifiers::default(),
        }
    }

    #[must_use]
    pub fn with_stats(mut self, stats: AttachmentStatModifiers) -> Self {
        self.stats = stats;
        self
    }

    #[must_use]
    pub fn with_unlocked_child_slots(
        mut self,
        slots: impl IntoIterator<Item = AttachmentSlotKind>,
    ) -> Self {
        self.unlocked_child_slots = slots.into_iter().collect();
        self
    }

    #[must_use]
    pub fn with_compatible_weapons(
        mut self,
        weapons: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.compatible_weapons = weapons.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_provided_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.provided_tags = tags.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_required_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.required_tags = tags.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_forbidden_tags(
        mut self,
        tags: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.forbidden_tags = tags.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_incompatible_part_ids(
        mut self,
        part_ids: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.incompatible_part_ids = part_ids.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_rail_occupancy(mut self, occupancy: RailOccupancy) -> Self {
        self.rail_occupancies.push(occupancy);
        self
    }
}

/// Base receiver / chassis definition onto which modular parts are mounted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponBaseSpec {
    pub weapon_id: String,
    pub platform_tags: BTreeSet<String>,
    /// Sockets available on the bare receiver without parent attachments.
    pub base_unlocked_slots: BTreeSet<AttachmentSlotKind>,
    /// Permanent physical rail blockages on the receiver (e.g., fixed front sight post).
    pub blocked_rail_spans: Vec<RailOccupancy>,
    pub base_feel: WeaponFeelConfig,
    pub base_muzzle_velocity_mps: f32,
    pub base_penetration_energy: f32,
    pub base_damage: f32,
    pub base_fire_rate_rpm: f32,
    pub base_reload_time_s: f32,
    pub base_hip_spread_deg: f32,
    pub base_magazine_capacity: u32,
    pub base_mass_kg: f32,
    pub base_noise_db: f32,
    pub integrally_suppressed: bool,
    pub default_camo_primary_rgba: [f32; 4],
    pub default_camo_secondary_rgba: [f32; 4],
}

impl Default for WeaponBaseSpec {
    fn default() -> Self {
        let base_unlocked_slots = [
            AttachmentSlotKind::Barrel,
            AttachmentSlotKind::Muzzle,
            AttachmentSlotKind::Optic,
            AttachmentSlotKind::Handguard,
            AttachmentSlotKind::Magazine,
            AttachmentSlotKind::Stock,
            AttachmentSlotKind::AmmoType,
            AttachmentSlotKind::CamoSkin,
        ]
        .into_iter()
        .collect();

        Self {
            weapon_id: "standard_rifle".to_string(),
            platform_tags: ["rifle".to_string(), "556x45".to_string()]
                .into_iter()
                .collect(),
            base_unlocked_slots,
            blocked_rail_spans: Vec::new(),
            base_feel: WeaponFeelConfig::default(),
            base_muzzle_velocity_mps: 880.0,
            base_penetration_energy: 520.0,
            base_damage: 34.0,
            base_fire_rate_rpm: 750.0,
            base_reload_time_s: 2.1,
            base_hip_spread_deg: 1.8,
            base_magazine_capacity: 30,
            base_mass_kg: 3.1,
            base_noise_db: 158.0,
            integrally_suppressed: false,
            default_camo_primary_rgba: [0.15, 0.16, 0.18, 1.0],
            default_camo_secondary_rgba: [0.25, 0.27, 0.30, 1.0],
        }
    }
}

/// Deterministic stash entry for [`AttachmentInventory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttachmentInventoryEntry {
    pub part: AttachmentPart,
    pub quantity: u32,
}

/// Deterministic spare-parts inventory receiving unequipped and cascade-detached attachments.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AttachmentInventory {
    entries: BTreeMap<String, AttachmentInventoryEntry>,
}

impl AttachmentInventory {
    /// Creates an empty attachment stash.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `quantity` copies of `part` into the inventory.
    pub fn insert_many(&mut self, part: AttachmentPart, quantity: u32) {
        if quantity == 0 {
            return;
        }
        let id = part.id.clone();
        self.entries
            .entry(id)
            .and_modify(|e| {
                e.quantity = e.quantity.saturating_add(quantity);
                e.part = part.clone();
            })
            .or_insert(AttachmentInventoryEntry { part, quantity });
    }

    /// Inserts a single copy of `part` into the inventory.
    pub fn insert(&mut self, part: AttachmentPart) {
        self.insert_many(part, 1);
    }

    /// Removes and returns one copy of `part_id` if present.
    pub fn take(&mut self, part_id: &str) -> Option<AttachmentPart> {
        let entry = self.entries.get_mut(part_id)?;
        let part = entry.part.clone();
        if entry.quantity <= 1 {
            self.entries.remove(part_id);
        } else {
            entry.quantity -= 1;
        }
        Some(part)
    }

    /// Returns stored count for `part_id`.
    #[must_use]
    pub fn count(&self, part_id: &str) -> u32 {
        self.entries.get(part_id).map_or(0, |e| e.quantity)
    }

    /// Returns `true` if at least one copy of `part_id` is stored.
    #[must_use]
    pub fn contains(&self, part_id: &str) -> bool {
        self.count(part_id) > 0
    }

    /// Returns total number of individual attachment items stored across all IDs.
    #[must_use]
    pub fn total_items(&self) -> u32 {
        self.entries
            .values()
            .fold(0_u32, |acc, e| acc.saturating_add(e.quantity))
    }

    /// Returns read-only view of all stored attachment stacks.
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<String, AttachmentInventoryEntry> {
        &self.entries
    }
}

/// Deterministically synthesized weapon characteristics ready for [`ProceduralWeaponRig`] and [`BallisticSolver`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledWeaponStats {
    pub recoil_pitch_multiplier: f32,
    pub recoil_yaw_multiplier: f32,
    pub ads_speed_multiplier: f32,
    pub sway_damping_multiplier: f32,
    pub recoil_pitch_kick_deg: f32,
    pub recoil_yaw_kick_deg: f32,
    pub ads_blend_speed: f32,
    pub sway_damping: f32,
    pub muzzle_velocity_mps: f32,
    pub penetration_energy: f32,
    /// Net change in penetration energy relative to [`WeaponBaseSpec::base_penetration_energy`].
    pub penetration_energy_bonus: f32,
    pub base_damage: f32,
    pub fire_rate_rpm: f32,
    pub reload_time_s: f32,
    pub hip_spread_deg: f32,
    pub magazine_capacity: u32,
    pub is_suppressed: bool,
    pub noise_db: f32,
    pub total_mass_kg: f32,
    pub optic: OpticSpec,
    pub camo_primary_rgba: [f32; 4],
    pub camo_secondary_rgba: [f32; 4],
    pub feel_config: WeaponFeelConfig,
}

impl CompiledWeaponStats {
    /// Writes synthesized recoil, ADS speed, sway damping, and [`OpticSpec`] directly onto `rig`.
    pub fn apply_to_rig(&self, rig: &mut ProceduralWeaponRig) {
        rig.config = self.feel_config.clone();
    }

    /// Creates a new [`ProceduralWeaponRig`] initialized with `self.feel_config`.
    #[must_use]
    pub fn to_weapon_rig(&self) -> ProceduralWeaponRig {
        ProceduralWeaponRig::new(self.feel_config.clone())
    }

    /// Spawns a [`Projectile`] using the synthesized muzzle velocity, damage, and penetration energy.
    #[must_use]
    pub fn spawn_projectile(
        &self,
        id: u64,
        owner_id: u64,
        origin: Vec3,
        direction: Vec3,
    ) -> Projectile {
        Projectile::new(
            id,
            owner_id,
            origin,
            direction,
            self.muzzle_velocity_mps,
            self.base_damage,
            self.penetration_energy,
        )
    }
}

/// Hierarchical modular weapon configuration with transactional equip/unequip and stat synthesis.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponBuild {
    pub base: WeaponBaseSpec,
    equipped: BTreeMap<AttachmentSlotKind, AttachmentPart>,
}

impl Default for WeaponBuild {
    fn default() -> Self {
        Self::new(WeaponBaseSpec::default())
    }
}

impl WeaponBuild {
    /// Creates a bare weapon build from `base` with zero attachments mounted.
    #[must_use]
    pub fn new(base: WeaponBaseSpec) -> Self {
        Self {
            base,
            equipped: BTreeMap::new(),
        }
    }

    /// Computes all currently unlocked attachment slots via deterministic fixed-point reachability.
    #[must_use]
    pub fn unlocked_slots(&self) -> BTreeSet<AttachmentSlotKind> {
        compute_unlocked_slots(&self.base.base_unlocked_slots, &self.equipped)
    }

    /// Returns `true` if `slot` is currently unlocked for mounting.
    #[must_use]
    pub fn is_slot_unlocked(&self, slot: AttachmentSlotKind) -> bool {
        self.unlocked_slots().contains(&slot)
    }

    /// Returns the attachment currently mounted in `slot`, if any.
    #[must_use]
    pub fn equipped(&self, slot: AttachmentSlotKind) -> Option<&AttachmentPart> {
        self.equipped.get(&slot)
    }

    /// Read-only view of all equipped slots in canonical slot order.
    #[must_use]
    pub fn equipped_slots(&self) -> &BTreeMap<AttachmentSlotKind, AttachmentPart> {
        &self.equipped
    }

    /// Validates whether `part` can be mounted without mutating `self`.
    pub fn can_equip(&self, part: &AttachmentPart) -> Result<(), AttachmentError> {
        self.simulate_equip(part).map(|_| ())
    }

    /// Transactionally equips `part` into `part.slot`.
    ///
    /// Returns any displaced part in `part.slot` plus any child attachments that became
    /// locked and cascade-detached (in deterministic slot order). On error, leaves `self` untouched.
    pub fn equip(&mut self, part: AttachmentPart) -> Result<Vec<AttachmentPart>, AttachmentError> {
        let (candidate, detached) = self.simulate_equip(&part)?;
        self.equipped = candidate;
        Ok(detached)
    }

    /// Takes `part_id` from `inventory`, equips it onto `self`, and returns any displaced
    /// or cascade-detached attachments back into `inventory`.
    ///
    /// Transactional: if validation fails, neither `self` nor `inventory` is modified.
    pub fn equip_from_inventory(
        &mut self,
        part_id: &str,
        inventory: &mut AttachmentInventory,
    ) -> Result<Vec<AttachmentPart>, AttachmentError> {
        let Some(entry) = inventory.entries().get(part_id) else {
            return Err(AttachmentError::PartNotInInventory(part_id.to_string()));
        };
        let part_preview = entry.part.clone();
        let (candidate, detached) = self.simulate_equip(&part_preview)?;

        let taken = inventory
            .take(part_id)
            .ok_or_else(|| AttachmentError::PartNotInInventory(part_id.to_string()))?;
        debug_assert_eq!(taken.id, part_preview.id);

        self.equipped = candidate;
        for removed in &detached {
            inventory.insert(removed.clone());
        }
        Ok(detached)
    }

    /// Unequips `slot` and iteratively cascades to detach any surviving attachments whose slots
    /// are no longer unlocked OR whose `required_tags` are no longer satisfied.
    ///
    /// Returns all detached parts in deterministic slot order (`slot` plus cascaded dependents).
    pub fn unequip(&mut self, slot: AttachmentSlotKind) -> Vec<AttachmentPart> {
        let Some(removed_root) = self.equipped.remove(&slot) else {
            return Vec::new();
        };

        let mut detached = vec![removed_root];

        loop {
            let reachable = compute_unlocked_slots(&self.base.base_unlocked_slots, &self.equipped);

            let mut active_tags = self.base.platform_tags.clone();
            for surviving in self.equipped.values() {
                active_tags.extend(surviving.provided_tags.iter().cloned());
            }

            let mut cascade_slots = Vec::new();
            for &s in &AttachmentSlotKind::ALL {
                if let Some(part) = self.equipped.get(&s) {
                    let slot_unreachable = !reachable.contains(&s);
                    let missing_required_tag = part
                        .required_tags
                        .iter()
                        .any(|req| !active_tags.contains(req));
                    if slot_unreachable || missing_required_tag {
                        cascade_slots.push(s);
                    }
                }
            }

            if cascade_slots.is_empty() {
                break;
            }

            for orphan_slot in cascade_slots {
                if let Some(child) = self.equipped.remove(&orphan_slot) {
                    detached.push(child);
                }
            }
        }
        detached
    }

    /// Unequips `slot` (and any cascaded children) and inserts all detached parts into `inventory`.
    pub fn unequip_to_inventory(
        &mut self,
        slot: AttachmentSlotKind,
        inventory: &mut AttachmentInventory,
    ) -> Vec<AttachmentPart> {
        let detached = self.unequip(slot);
        for part in &detached {
            inventory.insert(part.clone());
        }
        detached
    }

    /// Deterministically synthesizes all equipped attachments and base chassis stats into [`CompiledWeaponStats`].
    #[must_use]
    pub fn compile_stats(&self) -> CompiledWeaponStats {
        let mut recoil_pitch_mult = 1.0_f32;
        let mut recoil_yaw_mult = 1.0_f32;
        let mut ads_speed_mult = 1.0_f32;
        let mut sway_damping_mult = 1.0_f32;
        let mut sway_damping_bonus = 0.0_f32;
        let mut muzzle_velocity_mult = 1.0_f32;
        let mut muzzle_velocity_bonus = 0.0_f32;
        let mut penetration_mult = 1.0_f32;
        let mut penetration_bonus = 0.0_f32;
        let mut damage_mult = 1.0_f32;
        let mut fire_rate_mult = 1.0_f32;
        let mut reload_time_mult = 1.0_f32;
        let mut hip_spread_mult = 1.0_f32;
        let mut mag_cap_override: Option<u32> = None;
        let mut mag_cap_delta: i32 = 0;
        let mut mass_delta = 0.0_f32;
        let mut noise_delta = 0.0_f32;
        let mut is_suppressed = self.base.integrally_suppressed;
        let mut optic = sanitize_optic(&self.base.base_feel.optic);
        let mut camo_primary = sanitize_rgba(self.base.default_camo_primary_rgba);
        let mut camo_secondary = sanitize_rgba(self.base.default_camo_secondary_rgba);

        for slot in AttachmentSlotKind::ALL {
            let Some(part) = self.equipped.get(&slot) else {
                continue;
            };
            let m = &part.stats;
            recoil_pitch_mult = (recoil_pitch_mult
                * safe_clamp_f32(m.recoil_pitch_mult, 0.05, 100.0, 1.0))
            .min(1.0e4);
            recoil_yaw_mult =
                (recoil_yaw_mult * safe_clamp_f32(m.recoil_yaw_mult, 0.05, 100.0, 1.0)).min(1.0e4);
            ads_speed_mult =
                (ads_speed_mult * safe_clamp_f32(m.ads_speed_mult, 0.1, 100.0, 1.0)).min(1.0e4);
            sway_damping_mult = (sway_damping_mult
                * safe_clamp_f32(m.sway_damping_mult, 0.1, 100.0, 1.0))
            .min(1.0e4);
            sway_damping_bonus += safe_clamp_f32(m.sway_damping_bonus, -1000.0, 1000.0, 0.0);
            muzzle_velocity_mult = (muzzle_velocity_mult
                * safe_clamp_f32(m.muzzle_velocity_mult, 0.1, 100.0, 1.0))
            .min(1.0e4);
            muzzle_velocity_bonus +=
                safe_clamp_f32(m.muzzle_velocity_bonus_mps, -10_000.0, 10_000.0, 0.0);
            penetration_mult = (penetration_mult
                * safe_clamp_f32(m.penetration_energy_mult, 0.0, 100.0, 1.0))
            .min(1.0e4);
            penetration_bonus +=
                safe_clamp_f32(m.penetration_energy_bonus, -100_000.0, 100_000.0, 0.0);
            damage_mult =
                (damage_mult * safe_clamp_f32(m.damage_mult, 0.05, 100.0, 1.0)).min(1.0e4);
            fire_rate_mult =
                (fire_rate_mult * safe_clamp_f32(m.fire_rate_mult, 0.1, 100.0, 1.0)).min(1.0e4);
            reload_time_mult =
                (reload_time_mult * safe_clamp_f32(m.reload_time_mult, 0.1, 100.0, 1.0)).min(1.0e4);
            hip_spread_mult =
                (hip_spread_mult * safe_clamp_f32(m.hip_spread_mult, 0.05, 100.0, 1.0)).min(1.0e4);

            if let Some(ov) = m.magazine_capacity_override {
                mag_cap_override = Some(ov);
            }
            mag_cap_delta = mag_cap_delta.saturating_add(m.magazine_capacity_delta);
            mass_delta += safe_clamp_f32(m.mass_kg_delta, -100.0, 100.0, 0.0);
            noise_delta += safe_clamp_f32(m.noise_db_delta, -300.0, 300.0, 0.0);
            is_suppressed |= m.grants_suppression;

            if let Some(opt) = &m.optic_override {
                optic = sanitize_optic(opt);
            }
            if let Some(c1) = m.camo_primary_rgba {
                camo_primary = sanitize_rgba(c1);
            }
            if let Some(c2) = m.camo_secondary_rgba {
                camo_secondary = sanitize_rgba(c2);
            }
        }

        let base_feel = &self.base.base_feel;
        let base_pitch = sanitize_f32(base_feel.recoil_pitch_kick_deg, 2.2).max(0.0);
        let base_yaw = sanitize_f32(base_feel.recoil_yaw_kick_deg, 0.65).max(0.0);
        let base_ads = sanitize_f32(base_feel.ads_blend_speed, 10.0).max(0.1);
        let base_sway = sanitize_f32(base_feel.sway_damping, 20.0).max(0.1);

        let recoil_pitch_kick_deg = safe_clamp_f32(base_pitch * recoil_pitch_mult, 0.05, 25.0, 2.2);
        let recoil_yaw_kick_deg = safe_clamp_f32(base_yaw * recoil_yaw_mult, 0.0, 20.0, 0.65);
        let ads_blend_speed = safe_clamp_f32(base_ads * ads_speed_mult, 1.0, 40.0, 10.0);
        let sway_damping = safe_clamp_f32(
            base_sway * sway_damping_mult + sway_damping_bonus,
            1.0,
            100.0,
            20.0,
        );

        let base_muzzle = sanitize_f32(self.base.base_muzzle_velocity_mps, 880.0).max(10.0);
        let muzzle_velocity_mps = safe_clamp_f32(
            base_muzzle * muzzle_velocity_mult + muzzle_velocity_bonus,
            10.0,
            1.0e5,
            base_muzzle,
        );
        let base_pen = sanitize_f32(self.base.base_penetration_energy, 520.0).max(0.0);
        let penetration_energy = safe_clamp_f32(
            base_pen * penetration_mult + penetration_bonus,
            0.0,
            1.0e7,
            base_pen,
        );
        let penetration_energy_bonus = sanitize_f32(penetration_energy - base_pen, 0.0);

        let base_mag = mag_cap_override.unwrap_or(self.base.base_magazine_capacity);
        let mag_signed = i64::from(base_mag).saturating_add(i64::from(mag_cap_delta));
        let magazine_capacity = mag_signed.clamp(1, i64::from(u32::MAX)) as u32;

        let mut feel_config = base_feel.clone();
        feel_config.recoil_pitch_kick_deg = recoil_pitch_kick_deg;
        feel_config.recoil_yaw_kick_deg = recoil_yaw_kick_deg;
        feel_config.ads_blend_speed = ads_blend_speed;
        feel_config.sway_damping = sway_damping;
        feel_config.optic = optic.clone();

        let base_damage = sanitize_f32(self.base.base_damage, 34.0).max(0.1);
        let base_rpm = sanitize_f32(self.base.base_fire_rate_rpm, 750.0).max(1.0);
        let base_reload = sanitize_f32(self.base.base_reload_time_s, 2.1).max(0.1);
        let base_spread = sanitize_f32(self.base.base_hip_spread_deg, 1.8).max(0.0);
        let base_noise = sanitize_f32(self.base.base_noise_db, 158.0).max(20.0);
        let base_mass = sanitize_f32(self.base.base_mass_kg, 3.1).max(0.2);

        CompiledWeaponStats {
            recoil_pitch_multiplier: recoil_pitch_mult,
            recoil_yaw_multiplier: recoil_yaw_mult,
            ads_speed_multiplier: ads_speed_mult,
            sway_damping_multiplier: sway_damping_mult,
            recoil_pitch_kick_deg,
            recoil_yaw_kick_deg,
            ads_blend_speed,
            sway_damping,
            muzzle_velocity_mps,
            penetration_energy,
            penetration_energy_bonus,
            base_damage: safe_clamp_f32(base_damage * damage_mult, 0.1, 1.0e6, base_damage),
            fire_rate_rpm: safe_clamp_f32(base_rpm * fire_rate_mult, 1.0, 1.0e5, base_rpm),
            reload_time_s: safe_clamp_f32(base_reload * reload_time_mult, 0.1, 1.0e3, base_reload),
            hip_spread_deg: safe_clamp_f32(base_spread * hip_spread_mult, 0.0, 90.0, base_spread),
            magazine_capacity,
            is_suppressed,
            noise_db: safe_clamp_f32(base_noise + noise_delta, 20.0, 250.0, base_noise),
            total_mass_kg: safe_clamp_f32(base_mass + mass_delta, 0.2, 500.0, base_mass),
            optic,
            camo_primary_rgba: camo_primary,
            camo_secondary_rgba: camo_secondary,
            feel_config,
        }
    }

    /// Synthesizes attachment stats and writes them directly onto `rig`.
    pub fn apply_to_rig(&self, rig: &mut ProceduralWeaponRig) -> CompiledWeaponStats {
        let stats = self.compile_stats();
        stats.apply_to_rig(rig);
        stats
    }

    /// Compiles current attachments into a fresh [`ProceduralWeaponRig`].
    #[must_use]
    pub fn build_weapon_rig(&self) -> ProceduralWeaponRig {
        self.compile_stats().to_weapon_rig()
    }

    /// Canonical 64-bit FNV-1a digest over weapon ID, mounted parts, and all compiled stats
    /// (with `-0.0` and `NaN` canonicalization).
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str(&self.base.weapon_id);
        for slot in AttachmentSlotKind::ALL {
            if let Some(part) = self.equipped.get(&slot) {
                h.write_u8(slot as u8);
                h.write_str(&part.id);
            }
        }
        let stats = self.compile_stats();
        h.write_f32(stats.recoil_pitch_kick_deg);
        h.write_f32(stats.recoil_yaw_kick_deg);
        h.write_f32(stats.ads_blend_speed);
        h.write_f32(stats.sway_damping);
        h.write_f32(stats.muzzle_velocity_mps);
        h.write_f32(stats.penetration_energy);
        h.write_f32(stats.base_damage);
        h.write_f32(stats.fire_rate_rpm);
        h.write_f32(stats.reload_time_s);
        h.write_f32(stats.hip_spread_deg);
        h.write_u32(stats.magazine_capacity);
        h.write_bool(stats.is_suppressed);
        h.write_f32(stats.noise_db);
        h.write_f32(stats.total_mass_kg);
        h.write_f32(stats.optic.magnification);
        h.write_f32(stats.optic.hip_fov_deg);
        h.write_f32(stats.optic.base_ads_fov_deg);
        h.write_bool(stats.optic.uses_scope_overlay);
        h.write_f32(stats.optic.min_sensitivity_scale);
        for c in stats.camo_primary_rgba {
            h.write_f32(c);
        }
        for c in stats.camo_secondary_rgba {
            h.write_f32(c);
        }
        h.finish()
    }

    /// Deterministic FNV-1a 64-bit hash over weapon ID, mounted parts, and synthesized stats.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        self.state_digest()
    }

    fn simulate_equip(
        &self,
        part: &AttachmentPart,
    ) -> Result<
        (
            BTreeMap<AttachmentSlotKind, AttachmentPart>,
            Vec<AttachmentPart>,
        ),
        AttachmentError,
    > {
        if part.unlocked_child_slots.contains(&part.slot) {
            return Err(AttachmentError::InvalidPartDefinition {
                part_id: part.id.clone(),
                reason: format!("slot {:?} cannot unlock itself", part.slot),
            });
        }

        // Verify the target slot is currently unlocked by the receiver or a surviving parent
        // (ignoring `part.slot` itself so replacing an unlocked parent stays valid).
        let mut without_target = self.equipped.clone();
        let displaced = without_target.remove(&part.slot);
        let unlocked_for_target =
            compute_unlocked_slots(&self.base.base_unlocked_slots, &without_target);
        if !unlocked_for_target.contains(&part.slot) {
            return Err(AttachmentError::SlotLocked {
                slot: part.slot,
                required_parent: part
                    .slot
                    .default_parent_slot()
                    .unwrap_or(AttachmentSlotKind::Handguard),
            });
        }

        // Check weapon platform compatibility for the candidate part.
        if !part.compatible_weapons.is_empty()
            && !part.compatible_weapons.contains(&self.base.weapon_id)
            && !part
                .compatible_weapons
                .iter()
                .any(|w| self.base.platform_tags.contains(w))
        {
            return Err(AttachmentError::IncompatiblePart {
                part_id: part.id.clone(),
                reason: format!("not compatible with weapon `{}`", self.base.weapon_id),
            });
        }

        // Install candidate into simulated map and cascade-prune any child slots that are no
        // longer reachable under the new part.
        let mut candidate = without_target;
        candidate.insert(part.slot, part.clone());
        let final_unlocked = compute_unlocked_slots(&self.base.base_unlocked_slots, &candidate);

        let mut detached = Vec::new();
        if let Some(old) = displaced {
            detached.push(old);
        }

        let mut orphaned_slots = Vec::new();
        for &s in &AttachmentSlotKind::ALL {
            if candidate.contains_key(&s) && !final_unlocked.contains(&s) {
                orphaned_slots.push(s);
            }
        }
        for s in orphaned_slots {
            if let Some(orphan) = candidate.remove(&s) {
                detached.push(orphan);
            }
        }

        // Aggregate all active tags across the base weapon and all surviving parts.
        let mut active_tags = self.base.platform_tags.clone();
        for surviving in candidate.values() {
            active_tags.extend(surviving.provided_tags.iter().cloned());
        }

        // Validate every surviving part's tags, explicit exclusions, and rail clearances.
        for (&slot_a, part_a) in &candidate {
            for req in &part_a.required_tags {
                if !active_tags.contains(req) {
                    return Err(AttachmentError::IncompatiblePart {
                        part_id: part.id.clone(),
                        reason: format!("missing required tag `{req}` for `{}`", part_a.id),
                    });
                }
            }
            for forb in &part_a.forbidden_tags {
                if active_tags.contains(forb) {
                    return Err(AttachmentError::IncompatiblePart {
                        part_id: part.id.clone(),
                        reason: format!("conflicts with forbidden tag `{forb}` on `{}`", part_a.id),
                    });
                }
            }

            // Check against base weapon blocked rail spans.
            for occ_a in &part_a.rail_occupancies {
                for blocked in &self.base.blocked_rail_spans {
                    if occ_a.overlaps(blocked) {
                        return Err(AttachmentError::RailCollision {
                            part_id: part_a.id.clone(),
                            conflicting_part_id: self.base.weapon_id.clone(),
                            zone: occ_a.zone,
                        });
                    }
                }
            }

            // Pairwise check against other surviving parts.
            for (&slot_b, part_b) in &candidate {
                if slot_a == slot_b {
                    continue;
                }
                if part_a.incompatible_part_ids.contains(&part_b.id)
                    || part_b.incompatible_part_ids.contains(&part_a.id)
                {
                    return Err(AttachmentError::IncompatiblePart {
                        part_id: part.id.clone(),
                        reason: format!(
                            "`{}` is mutually exclusive with `{}`",
                            part_a.id, part_b.id
                        ),
                    });
                }

                for occ_a in &part_a.rail_occupancies {
                    for occ_b in &part_b.rail_occupancies {
                        if occ_a.overlaps(occ_b) {
                            let (new_id, other_id) = if slot_a == part.slot {
                                (&part_a.id, &part_b.id)
                            } else {
                                (&part_b.id, &part_a.id)
                            };
                            return Err(AttachmentError::RailCollision {
                                part_id: new_id.clone(),
                                conflicting_part_id: other_id.clone(),
                                zone: occ_a.zone,
                            });
                        }
                    }
                }
            }
        }

        Ok((candidate, detached))
    }
}

/// Sanitizes an [`OpticSpec`] against non-finite or inverted bounds.
fn sanitize_optic(optic: &OpticSpec) -> OpticSpec {
    let hip_fov_deg = safe_clamp_f32(optic.hip_fov_deg, 8.0, 170.0, 90.0);
    OpticSpec {
        magnification: safe_clamp_f32(optic.magnification, 1.0, 64.0, 1.0),
        hip_fov_deg,
        base_ads_fov_deg: safe_clamp_f32(optic.base_ads_fov_deg, 8.0, hip_fov_deg, 72.0),
        uses_scope_overlay: optic.uses_scope_overlay,
        min_sensitivity_scale: safe_clamp_f32(optic.min_sensitivity_scale, 0.01, 1.0, 0.15),
    }
}

/// Sanitizes an RGBA color array to finite `[0.0, 1.0]` components.
fn sanitize_rgba(rgba: [f32; 4]) -> [f32; 4] {
    [
        safe_clamp_f32(rgba[0], 0.0, 1.0, 0.0),
        safe_clamp_f32(rgba[1], 0.0, 1.0, 0.0),
        safe_clamp_f32(rgba[2], 0.0, 1.0, 0.0),
        safe_clamp_f32(rgba[3], 0.0, 1.0, 1.0),
    ]
}

/// Fixed-point socket reachability from `base_unlocked` across currently mounted attachments.
fn compute_unlocked_slots(
    base_unlocked: &BTreeSet<AttachmentSlotKind>,
    equipped: &BTreeMap<AttachmentSlotKind, AttachmentPart>,
) -> BTreeSet<AttachmentSlotKind> {
    let mut unlocked = base_unlocked.clone();
    loop {
        let mut added = false;
        for slot in AttachmentSlotKind::ALL {
            if unlocked.contains(&slot)
                && let Some(part) = equipped.get(&slot)
            {
                for &child in &part.unlocked_child_slots {
                    if unlocked.insert(child) {
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
    }
    unlocked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ballistics::{BallisticObstacle, BallisticSolver, SurfaceMaterial};
    use crate::weapon::WeaponRigInput;
    use bevy_math::Vec2;

    fn tactical_handguard() -> AttachmentPart {
        AttachmentPart::new(
            "hg_mlok_13",
            "13.5\" M-LOK Rail",
            AttachmentSlotKind::Handguard,
        )
        .with_provided_tags(["rail.mlok", "rail.top_full"])
        .with_stats(AttachmentStatModifiers {
            ads_speed_mult: 1.06,
            sway_damping_mult: 1.05,
            mass_kg_delta: 0.28,
            ..AttachmentStatModifiers::default()
        })
    }

    fn vertical_foregrip() -> AttachmentPart {
        AttachmentPart::new(
            "grip_vertical",
            "Vertical Foregrip",
            AttachmentSlotKind::Underbarrel,
        )
        .with_required_tags(["rail.mlok"])
        .with_rail_occupancy(RailOccupancy::span(RailZone::BottomHandguardRail, 40, 110))
        .with_stats(AttachmentStatModifiers {
            recoil_pitch_mult: 0.84,
            recoil_yaw_mult: 0.86,
            sway_damping_mult: 1.22,
            ads_speed_mult: 0.96,
            mass_kg_delta: 0.12,
            ..AttachmentStatModifiers::default()
        })
    }

    fn peq15_laser() -> AttachmentPart {
        AttachmentPart::new(
            "tac_peq15",
            "PEQ-15 IR Laser",
            AttachmentSlotKind::TacticalRail,
        )
        .with_rail_occupancy(RailOccupancy::span(RailZone::TopHandguardRail, 20, 120))
        .with_stats(AttachmentStatModifiers {
            ads_speed_mult: 1.12,
            hip_spread_mult: 0.65,
            mass_kg_delta: 0.21,
            ..AttachmentStatModifiers::default()
        })
    }

    #[test]
    fn handguard_unlocks_underbarrel_and_tactical_rail_and_unequip_cascades_to_inventory() {
        let mut build = WeaponBuild::default();
        let mut inv = AttachmentInventory::new();

        let hg = tactical_handguard();
        let grip = vertical_foregrip();
        let laser = peq15_laser();
        inv.insert(hg.clone());
        inv.insert(grip.clone());
        inv.insert(laser.clone());

        // Child sockets are locked before equipping a Handguard.
        assert!(!build.is_slot_unlocked(AttachmentSlotKind::Underbarrel));
        assert!(!build.is_slot_unlocked(AttachmentSlotKind::TacticalRail));
        assert_eq!(
            build.equip_from_inventory(&grip.id, &mut inv),
            Err(AttachmentError::SlotLocked {
                slot: AttachmentSlotKind::Underbarrel,
                required_parent: AttachmentSlotKind::Handguard,
            })
        );
        assert_eq!(
            build.equip_from_inventory(&laser.id, &mut inv),
            Err(AttachmentError::SlotLocked {
                slot: AttachmentSlotKind::TacticalRail,
                required_parent: AttachmentSlotKind::Handguard,
            })
        );
        // Inventory remains untouched on transactional error.
        assert_eq!(inv.count(&grip.id), 1);
        assert_eq!(inv.count(&laser.id), 1);

        // Equip Handguard -> dynamically unlocks Underbarrel & TacticalRail.
        assert!(
            build
                .equip_from_inventory(&hg.id, &mut inv)
                .unwrap()
                .is_empty()
        );
        assert!(build.is_slot_unlocked(AttachmentSlotKind::Underbarrel));
        assert!(build.is_slot_unlocked(AttachmentSlotKind::TacticalRail));
        assert_eq!(inv.count(&hg.id), 0);

        // Now both child attachments mount cleanly.
        build.equip_from_inventory(&grip.id, &mut inv).unwrap();
        build.equip_from_inventory(&laser.id, &mut inv).unwrap();
        assert_eq!(inv.total_items(), 0);
        assert_eq!(build.equipped_slots().len(), 3);

        // Unequip Handguard -> cleanly cascades Underbarrel & TacticalRail back to inventory!
        let detached = build.unequip_to_inventory(AttachmentSlotKind::Handguard, &mut inv);
        assert_eq!(detached.len(), 3);
        assert!(build.equipped_slots().is_empty());
        assert!(!build.is_slot_unlocked(AttachmentSlotKind::Underbarrel));
        assert!(!build.is_slot_unlocked(AttachmentSlotKind::TacticalRail));
        assert_eq!(inv.count(&hg.id), 1);
        assert_eq!(inv.count(&grip.id), 1);
        assert_eq!(inv.count(&laser.id), 1);
    }

    #[test]
    fn swapping_handguard_cascades_removed_child_slot_and_enforces_tags() {
        let mut build = WeaponBuild::default();
        let mut inv = AttachmentInventory::new();

        let hg_full = tactical_handguard();
        // Sleek handguard unlocks ONLY Underbarrel (no TacticalRail) and still has M-LOK.
        let hg_sleek = AttachmentPart::new(
            "hg_sleek",
            "Sleek Competition Handguard",
            AttachmentSlotKind::Handguard,
        )
        .with_unlocked_child_slots([AttachmentSlotKind::Underbarrel])
        .with_provided_tags(["rail.mlok"]);

        let grip = vertical_foregrip();
        let laser = peq15_laser();

        inv.insert(hg_full.clone());
        inv.insert(hg_sleek.clone());
        inv.insert(grip.clone());
        inv.insert(laser.clone());

        build.equip_from_inventory(&hg_full.id, &mut inv).unwrap();
        build.equip_from_inventory(&grip.id, &mut inv).unwrap();
        build.equip_from_inventory(&laser.id, &mut inv).unwrap();

        // Swapping to hg_sleek displaces hg_full AND cascades laser back to inventory,
        // while keeping grip mounted because Underbarrel stays unlocked and `rail.mlok` holds.
        let displaced = build.equip_from_inventory(&hg_sleek.id, &mut inv).unwrap();
        assert_eq!(displaced.len(), 2);
        assert!(build.equipped(AttachmentSlotKind::TacticalRail).is_none());
        assert!(build.equipped(AttachmentSlotKind::Underbarrel).is_some());
        assert_eq!(inv.count(&hg_full.id), 1);
        assert_eq!(inv.count(&laser.id), 1);
        assert_eq!(inv.count(&grip.id), 0);
    }

    #[test]
    fn compatibility_tags_and_rail_collision_reject_cleanly() {
        let mut build = WeaponBuild::default();
        build.equip(tactical_handguard()).unwrap();
        build.equip(peq15_laser()).unwrap();

        // 1. Incompatible weapon platform.
        let ak_stock =
            AttachmentPart::new("stock_ak", "AK Folding Stock", AttachmentSlotKind::Stock)
                .with_compatible_weapons(["ak_74"]);
        assert!(matches!(
            build.equip(ak_stock),
            Err(AttachmentError::IncompatiblePart { .. })
        ));

        // 2. Forbidden / missing tag mismatch (suppressor requires threaded_barrel, or forbidden tag).
        let subsonic_ammo =
            AttachmentPart::new("ammo_sub", "Subsonic 300BLK", AttachmentSlotKind::AmmoType)
                .with_required_tags(["barrel.300blk"]);
        assert!(matches!(
            build.equip(subsonic_ammo),
            Err(AttachmentError::IncompatiblePart { .. })
        ));

        // 3. Overlapping millimeter rail clearance on TopHandguardRail -> RailCollision!
        // PEQ-15 occupies TopHandguardRail [20, 120); long thermal optic overhangs [80, 160).
        let overhanging_optic = AttachmentPart::new(
            "optic_thermal",
            "Long Thermal Scope",
            AttachmentSlotKind::Optic,
        )
        .with_rail_occupancy(RailOccupancy::span(RailZone::TopReceiverRail, 0, 140))
        .with_rail_occupancy(RailOccupancy::span(RailZone::TopHandguardRail, 80, 160));
        assert_eq!(
            build.equip(overhanging_optic),
            Err(AttachmentError::RailCollision {
                part_id: "optic_thermal".to_string(),
                conflicting_part_id: "tac_peq15".to_string(),
                zone: RailZone::TopHandguardRail,
            })
        );

        // 4. Flush adjacent optic spanning TopHandguardRail [120, 210) sits cleanly next to PEQ-15 [20, 120)!
        let flush_optic = AttachmentPart::new("optic_acog", "ACOG 4x32", AttachmentSlotKind::Optic)
            .with_rail_occupancy(RailOccupancy::span(RailZone::TopReceiverRail, 20, 110))
            .with_rail_occupancy(RailOccupancy::span(RailZone::TopHandguardRail, 120, 210));
        assert!(build.equip(flush_optic).is_ok());
    }

    #[test]
    fn compiled_stats_synthesize_onto_weapon_rig_and_ballistics() {
        let mut build = WeaponBuild::default();

        let barrel = AttachmentPart::new(
            "barrel_20in_match",
            "20\" Match Fluted Barrel",
            AttachmentSlotKind::Barrel,
        )
        .with_provided_tags(["threaded_muzzle"])
        .with_stats(AttachmentStatModifiers {
            muzzle_velocity_mult: 1.15,
            muzzle_velocity_bonus_mps: 38.0,
            recoil_pitch_mult: 0.90,
            ads_speed_mult: 0.90,
            ..AttachmentStatModifiers::default()
        });

        let suppressor = AttachmentPart::new(
            "muzzle_suppressor_ti",
            "Titanium Sound Suppressor",
            AttachmentSlotKind::Muzzle,
        )
        .with_required_tags(["threaded_muzzle"])
        .with_stats(AttachmentStatModifiers {
            grants_suppression: true,
            noise_db_delta: -34.0,
            recoil_pitch_mult: 0.80,
            recoil_yaw_mult: 0.75,
            muzzle_velocity_bonus_mps: 25.0,
            sway_damping_mult: 1.10,
            ..AttachmentStatModifiers::default()
        });

        let scope_4x =
            AttachmentPart::new("optic_4x", "4x Marksman Scope", AttachmentSlotKind::Optic)
                .with_stats(AttachmentStatModifiers {
                    optic_override: Some(OpticSpec {
                        magnification: 4.0,
                        hip_fov_deg: 90.0,
                        base_ads_fov_deg: 72.0,
                        uses_scope_overlay: true,
                        min_sensitivity_scale: 0.15,
                    }),
                    ads_speed_mult: 0.85,
                    ..AttachmentStatModifiers::default()
                });

        let ap_ammo = AttachmentPart::new(
            "ammo_m855a1",
            "M855A1 Tungsten Core",
            AttachmentSlotKind::AmmoType,
        )
        .with_stats(AttachmentStatModifiers {
            penetration_energy_mult: 1.25,
            penetration_energy_bonus: 220.0,
            damage_mult: 1.10,
            recoil_pitch_mult: 1.08,
            ..AttachmentStatModifiers::default()
        });

        let drum_mag =
            AttachmentPart::new("mag_60", "60-Round Quad Mag", AttachmentSlotKind::Magazine)
                .with_stats(AttachmentStatModifiers {
                    magazine_capacity_override: Some(60),
                    ads_speed_mult: 0.82,
                    reload_time_mult: 1.35,
                    ..AttachmentStatModifiers::default()
                });

        let heavy_stock = AttachmentPart::new(
            "stock_prs",
            "Precision Marksman Stock",
            AttachmentSlotKind::Stock,
        )
        .with_stats(AttachmentStatModifiers {
            recoil_pitch_mult: 0.85,
            recoil_yaw_mult: 0.80,
            sway_damping_mult: 1.30,
            sway_damping_bonus: 4.0,
            ..AttachmentStatModifiers::default()
        });

        let camo = AttachmentPart::new(
            "camo_obsidian",
            "Obsidian Chroma",
            AttachmentSlotKind::CamoSkin,
        )
        .with_stats(AttachmentStatModifiers {
            camo_primary_rgba: Some([0.05, 0.05, 0.08, 1.0]),
            camo_secondary_rgba: Some([0.18, 0.72, 0.90, 1.0]),
            ..AttachmentStatModifiers::default()
        });

        build.equip(tactical_handguard()).unwrap();
        build.equip(vertical_foregrip()).unwrap();
        build.equip(barrel).unwrap();
        build.equip(suppressor).unwrap();
        build.equip(scope_4x).unwrap();
        build.equip(ap_ammo).unwrap();
        build.equip(drum_mag).unwrap();
        build.equip(heavy_stock).unwrap();
        build.equip(camo).unwrap();

        let mut rig = ProceduralWeaponRig::default();
        let stats = build.apply_to_rig(&mut rig);

        assert!(stats.is_suppressed);
        assert!((stats.noise_db - 124.0).abs() < 1e-3);
        assert_eq!(stats.magazine_capacity, 60);
        assert!((stats.muzzle_velocity_mps - (880.0 * 1.15 + 38.0 + 25.0)).abs() < 1e-2);
        assert!((stats.penetration_energy - (520.0 * 1.25 + 220.0)).abs() < 1e-2);
        assert!((stats.penetration_energy_bonus - 350.0).abs() < 1e-2);
        assert!((stats.optic.magnification - 4.0).abs() < 1e-6);

        // Verify direct synthesis onto ProceduralWeaponRig & FeelSpecKnob exports.
        assert!((rig.config.recoil_pitch_kick_deg - stats.recoil_pitch_kick_deg).abs() < 1e-6);
        assert!((rig.config.recoil_yaw_kick_deg - stats.recoil_yaw_kick_deg).abs() < 1e-6);
        assert!((rig.config.ads_blend_speed - stats.ads_blend_speed).abs() < 1e-6);
        assert!((rig.config.sway_damping - stats.sway_damping).abs() < 1e-6);
        assert!(rig.feel_specs().iter().any(|k| {
            k.key == "weapon.optic_magnification" && (k.default_value - 4.0).abs() < 1e-6
        }));

        // Tick ADS to full and verify 4x scope FOV & overlay activate on the synthesized rig.
        for _ in 0..120 {
            rig.tick(
                1.0 / 60.0,
                WeaponRigInput {
                    look_delta: Vec2::ZERO,
                    local_move_vel: Vec2::ZERO,
                    ads_held: true,
                    hold_breath: false,
                },
            );
        }
        assert!(rig.is_scope_overlay_active());
        assert!((rig.current_fov_deg() - 18.0).abs() < 1e-2);

        // Verify synthesized ballistic penetration bonus punches through concrete where stock would fail.
        let solver = BallisticSolver::default();
        let concrete_barrier = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 5.0),
            normal: Vec3::NEG_Z,
            face_radius: 4.0,
            thickness: 0.55, // 0.55m * 1250 = 687.5 energy cost (stock 520 stops; AP 870 penetrates!)
            material: SurfaceMaterial::Concrete,
        };
        let mut ap_proj = stats.spawn_projectile(10, 1, Vec3::ZERO, Vec3::Z);
        let events =
            solver.step_projectile(0, &mut ap_proj, 1.0 / 60.0, &[concrete_barrier], &mut []);
        assert!(ap_proj.alive);
        assert!(events.iter().any(|ev| matches!(
            ev,
            crate::ballistics::BallisticEvent::Penetrated {
                material: SurfaceMaterial::Concrete,
                ..
            }
        )));
    }

    #[test]
    fn state_hash_and_serde_traits_are_deterministic() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<WeaponBuild>();
        assert_serde::<AttachmentPart>();
        assert_serde::<AttachmentInventory>();
        assert_serde::<CompiledWeaponStats>();

        let mut build_a = WeaponBuild::default();
        let baseline_hash = build_a.state_hash();
        build_a.equip(tactical_handguard()).unwrap();
        build_a.equip(vertical_foregrip()).unwrap();
        let loaded_hash = build_a.state_hash();
        assert_ne!(loaded_hash, baseline_hash);

        // Unequipping parent and re-mounting identical parts reproduces bit-exact state & hash.
        let mut build_b = build_a.clone();
        let detached = build_b.unequip(AttachmentSlotKind::Handguard);
        assert_eq!(detached.len(), 2);
        assert_eq!(build_b.state_hash(), baseline_hash);

        build_b.equip(tactical_handguard()).unwrap();
        build_b.equip(vertical_foregrip()).unwrap();
        assert_eq!(build_a, build_b);
        assert_eq!(build_a.state_hash(), build_b.state_hash());
    }

    #[test]
    fn rail_full_zone_base_blockage_mutual_exclusion_and_inventory_errors() {
        // Reversed span endpoints normalize properly.
        let norm_span = RailOccupancy::span(RailZone::TopHandguardRail, 150, 50);
        assert_eq!(norm_span.span_mm, Some((50, 150)));
        assert!(norm_span.overlaps(&RailOccupancy::full(RailZone::TopHandguardRail)));

        // Base weapon with a fixed front sight post blocking TopHandguardRail [140, 180).
        let base = WeaponBaseSpec {
            blocked_rail_spans: vec![RailOccupancy::span(RailZone::TopHandguardRail, 140, 180)],
            ..WeaponBaseSpec::default()
        };
        let mut build = WeaponBuild::new(base);
        build.equip(tactical_handguard()).unwrap();

        let blocked_laser = AttachmentPart::new(
            "laser_blocked",
            "Long Rail Laser",
            AttachmentSlotKind::TacticalRail,
        )
        .with_rail_occupancy(RailOccupancy::span(RailZone::TopHandguardRail, 110, 160));
        assert_eq!(
            build.equip(blocked_laser),
            Err(AttachmentError::RailCollision {
                part_id: "laser_blocked".to_string(),
                conflicting_part_id: "standard_rifle".to_string(),
                zone: RailZone::TopHandguardRail,
            })
        );

        // Forbidden tag & mutual exclusion checks.
        let heavy_barrel =
            AttachmentPart::new("barrel_bull", "Bull Barrel", AttachmentSlotKind::Barrel)
                .with_provided_tags(["bull_profile"])
                .with_incompatible_part_ids(["muzzle_brake_std"]);
        build.equip(heavy_barrel).unwrap();

        let muzzle_brake = AttachmentPart::new(
            "muzzle_brake_std",
            "Standard Muzzle Brake",
            AttachmentSlotKind::Muzzle,
        );
        assert!(matches!(
            build.equip(muzzle_brake),
            Err(AttachmentError::IncompatiblePart { .. })
        ));

        let shrouded_muzzle = AttachmentPart::new(
            "muzzle_shroud",
            "Shroud Compensator",
            AttachmentSlotKind::Muzzle,
        )
        .with_forbidden_tags(["bull_profile"]);
        assert!(matches!(
            build.equip(shrouded_muzzle),
            Err(AttachmentError::IncompatiblePart { .. })
        ));

        // Self-unlocking slot rejected as InvalidPartDefinition.
        let bad_part = AttachmentPart::new(
            "bad_hg",
            "Self-Loop Handguard",
            AttachmentSlotKind::Handguard,
        )
        .with_unlocked_child_slots([AttachmentSlotKind::Handguard]);
        assert!(matches!(
            build.equip(bad_part),
            Err(AttachmentError::InvalidPartDefinition { .. })
        ));

        // Missing inventory lookup & magazine floor clamp.
        let mut inv = AttachmentInventory::new();
        assert_eq!(
            build.equip_from_inventory("nonexistent", &mut inv),
            Err(AttachmentError::PartNotInInventory(
                "nonexistent".to_string()
            ))
        );
        let single_shot_mag = AttachmentPart::new(
            "mag_single",
            "Single-Feed Block",
            AttachmentSlotKind::Magazine,
        )
        .with_stats(AttachmentStatModifiers {
            magazine_capacity_delta: -50,
            ..AttachmentStatModifiers::default()
        });
        build.equip(single_shot_mag).unwrap();
        assert_eq!(build.compile_stats().magazine_capacity, 1);
    }
}
