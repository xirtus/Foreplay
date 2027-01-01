//! Modular Base Building, Survival Homeostasis, Farming & Dynamic Faction Economy
//! (`foreplay-rpg::building_survival`).
//!
//! Clean-room `MPL-2.0` synthesis closing Hyper Gamedev Suite's sandbox/survival/economy
//! subsystems (`BuildingSystem`, `FarmingSystem`, `WeatherManager`, `TeamAffiliation`,
//! `Vendor`, `MapSystem` fast travel):
//! - **Modular Snap Base-Building & Structural Stability Graph (`BuildGridGraph`,
//!   `BuildPiece`, `BuildPieceKind`)**: Canonical grid/edge/corner snap placement validation,
//!   Valheim/Rust-style max-stability BFS/Dijkstra solver (`recompute_stability`), material
//!   decay (`Wood` 0.20, `Stone` 0.12, `Metal` 0.08), and deterministic cascade collapse below
//!   `min_stability` (`0.05`) with salvage refunds.
//! - **Survival Homeostasis, Weather Exposure, Farming & Perishables (`SurvivalVitals`,
//!   `CropPlot`, `PerishableTracker`)**: Coupled `hunger`, `thirst`, `fatigue`, `wetness`,
//!   and thermoregulated core body temperature (`core_temp_c`) under ambient weather, wind
//!   chill, clothing insulation, shelter, and nearby heat sources (campfires); multi-stage
//!   crop growth (`Seed -> Sprout -> Mature -> Harvestable -> Withered`); and temperature-
//!   aware perishable spoilage.
//! - **Dynamic Faction Reputation, Supply/Demand Vendor Economy & Fast Travel
//!   (`FactionStandingMatrix`, `DynamicVendorShop`, `FastTravelNetwork`)**: Faction standing
//!   tiers (`Hostile..Exalted`) with direct ally/rival ripple spillover, elastic
//!   supply/demand pricing (`stock_ratio` scarcity multiplier × faction modifier) with
//!   buyback ledger, and discoverable encumbrance/faction-gated fast-travel beacons.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

#[cfg(test)]
use std::cmp::Ordering;
#[cfg(test)]
use std::collections::BinaryHeap;
use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::{Component, Resource};
use foreplay_abilities::{AbilitySystemComponent, GameplayTag};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::digest::Fnv1a64;
use crate::{Inventory, ItemCatalog, ItemCategory, ItemRarity, ItemStack, RpgError, SaveLedger};

/// Errors returned by [`building_survival`](crate::building_survival) operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum BuildingSurvivalError {
    #[error("snap slot {0:?} is already occupied by piece {1}")]
    SlotOccupied(SnapSlot, u64),
    #[error("snap slot {slot:?} is invalid for piece kind {kind:?}")]
    InvalidSlotForKind {
        kind: BuildPieceKind,
        slot: SnapSlot,
    },
    #[error("foundation piece must be grounded")]
    FoundationRequiresGround,
    #[error("piece at {0:?} is neither grounded nor snapped to a supporting piece")]
    UnsupportedPlacement(SnapSlot),
    #[error("piece stability {computed:.3} is below minimum required {min_required:.3}")]
    InsufficientStability { computed: f64, min_required: f64 },
    #[error("build piece {0} not found")]
    UnknownBuildPiece(u64),
    #[error("piece {0} is already at maximum material tier")]
    AlreadyMaxMaterialTier(u64),
    #[error("cannot upgrade piece {piece_id} from {current:?} to {target:?}")]
    CannotDowngradeMaterial {
        piece_id: u64,
        current: BuildMaterial,
        target: BuildMaterial,
    },
    #[error("invalid non-finite or negative amount {0}")]
    InvalidAmount(f64),
    #[error("crop plot `{0}` is not empty (current stage: {1:?})")]
    PlotNotEmpty(String, CropStage),
    #[error("crop plot `{0}` is not ready to harvest (current stage: {1:?})")]
    CropNotHarvestable(String, CropStage),
    #[error("crop plot `{plot_id}` contains `{planted}` instead of spec `{expected}`")]
    CropSpecMismatch {
        plot_id: String,
        planted: String,
        expected: String,
    },
    #[error("crop plot `{0}` does not contain a withered crop")]
    CropNotWithered(String),
    #[error("unknown faction `{0}`")]
    UnknownFaction(String),
    #[error("faction `{0}` is hostile and refuses service")]
    HostileFaction(String),
    #[error("vendor `{vendor_id}` does not stock item `{item_id}`")]
    VendorItemNotStocked { vendor_id: String, item_id: String },
    #[error("vendor `{vendor_id}` lacks stock for `{item_id}` (need {needed}, have {available})")]
    InsufficientVendorStock {
        vendor_id: String,
        item_id: String,
        needed: u32,
        available: u32,
    },
    #[error("vendor `{vendor_id}` does not accept item `{item_id}`")]
    VendorItemRejected { vendor_id: String, item_id: String },
    #[error("vendor `{vendor_id}` lacks gold (need {needed}, have {available})")]
    InsufficientVendorGold {
        vendor_id: String,
        needed: u64,
        available: u64,
    },
    #[error("insufficient player gold (need {needed}, have {available})")]
    InsufficientPlayerGold { needed: u64, available: u64 },
    #[error("buyback entry {0} not found")]
    UnknownBuybackEntry(u64),
    #[error("buyback requested {requested} exceeds entry quantity {available}")]
    InsufficientBuybackQuantity { requested: u32, available: u32 },
    #[error("unknown fast-travel beacon `{0}`")]
    UnknownBeacon(String),
    #[error("fast-travel beacon `{0}` has not been discovered yet")]
    BeaconUndiscovered(String),
    #[error("cannot fast travel while in combat")]
    FastTravelBlockedInCombat,
    #[error("cannot fast travel while overencumbered ({current_weight:.2} > {max_weight:.2})")]
    FastTravelOverencumbered {
        current_weight: f64,
        max_weight: f64,
    },
    #[error(
        "fast-travel beacon `{beacon_id}` requires {required:?} standing with `{faction_id}` (current: {current:?})"
    )]
    FastTravelFactionRequirement {
        beacon_id: String,
        faction_id: String,
        required: ReputationTier,
        current: ReputationTier,
    },
    #[error(transparent)]
    Inventory(#[from] RpgError),
}

// ============================================================================
// 1. Modular Snap Base-Building & Structural Stability Graph
// ============================================================================

/// Default stability loss per hop for wood structures.
pub const WOOD_STABILITY_LOSS: f64 = 0.20;
/// Default stability loss per hop for stone structures.
pub const STONE_STABILITY_LOSS: f64 = 0.12;
/// Default stability loss per hop for metal structures.
pub const METAL_STABILITY_LOSS: f64 = 0.08;
/// Default minimum stability threshold below which pieces collapse.
pub const DEFAULT_MIN_STABILITY: f64 = 0.05;

/// Structural material tier determining stability decay, durability, and upgrade progression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BuildMaterial {
    Wood,
    Stone,
    Metal,
}

impl BuildMaterial {
    /// Stability lost per structural hop across this material.
    #[must_use]
    pub const fn stability_loss(self) -> f64 {
        match self {
            Self::Wood => WOOD_STABILITY_LOSS,
            Self::Stone => STONE_STABILITY_LOSS,
            Self::Metal => METAL_STABILITY_LOSS,
        }
    }

    /// Default hit-point capacity for pieces built from this material.
    #[must_use]
    pub const fn base_max_hp(self) -> f64 {
        match self {
            Self::Wood => 250.0,
            Self::Stone => 500.0,
            Self::Metal => 1000.0,
        }
    }

    /// Next structural upgrade tier, if any.
    #[must_use]
    pub const fn next_tier(self) -> Option<Self> {
        match self {
            Self::Wood => Some(Self::Stone),
            Self::Stone => Some(Self::Metal),
            Self::Metal => None,
        }
    }

    /// Default material resource item identifier used for default build/salvage costs.
    #[must_use]
    pub const fn default_resource_id(self) -> &'static str {
        match self {
            Self::Wood => "wood_plank",
            Self::Stone => "stone_block",
            Self::Metal => "metal_ingot",
        }
    }
}

/// Modular building piece archetype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BuildPieceKind {
    Foundation,
    Pillar,
    Wall,
    FloorCeiling,
    Roof,
    Stairs,
}

impl BuildPieceKind {
    /// Default material unit count for this piece archetype.
    #[must_use]
    pub const fn default_cost_units(self) -> u32 {
        match self {
            Self::Foundation => 6,
            Self::Pillar => 2,
            Self::Wall | Self::FloorCeiling | Self::Roof | Self::Stairs => 4,
        }
    }

    /// Returns `true` if `slot` is a valid socket category for this piece kind.
    #[must_use]
    pub const fn accepts_slot(self, slot: SnapSlot) -> bool {
        matches!(
            (self, slot),
            (Self::Foundation | Self::FloorCeiling, SnapSlot::Floor(_))
                | (Self::Wall, SnapSlot::Wall { .. })
                | (
                    Self::Pillar,
                    SnapSlot::CornerPillar { .. } | SnapSlot::CenterPillar(_)
                )
                | (Self::Stairs, SnapSlot::Interior(_))
                | (Self::Roof, SnapSlot::Roof(_))
        )
    }
}

/// Discrete 3D building grid coordinates (`x, z` horizontal tile, `y` story level).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GridCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl GridCoord {
    /// Creates a new grid coordinate.
    #[must_use]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }
}

/// Cardinal horizontal orientation on the build grid (`North = -Z`, `East = +X`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CardinalDir {
    North,
    East,
    South,
    West,
}

impl CardinalDir {
    /// Rotates 90 degrees clockwise.
    #[must_use]
    pub const fn rotate_cw(self) -> Self {
        match self {
            Self::North => Self::East,
            Self::East => Self::South,
            Self::South => Self::West,
            Self::West => Self::North,
        }
    }

    /// Rotates 90 degrees counter-clockwise.
    #[must_use]
    pub const fn rotate_ccw(self) -> Self {
        match self {
            Self::North => Self::West,
            Self::West => Self::South,
            Self::South => Self::East,
            Self::East => Self::North,
        }
    }
}

/// Horizontal corner of a grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CornerDir {
    NorthWest,
    NorthEast,
    SouthEast,
    SouthWest,
}

/// Canonical edge orientation separating two grid cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EdgeAxis {
    /// Edge running along the X axis (separates `z - 1` and `z`).
    AlongX,
    /// Edge running along the Z axis (separates `x - 1` and `x`).
    AlongZ,
}

/// Canonical snap slot key ensuring pieces occupy non-overlapping sockets per cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SnapSlot {
    Floor(GridCoord),
    Wall {
        x: i32,
        y: i32,
        z: i32,
        axis: EdgeAxis,
    },
    CornerPillar {
        x: i32,
        y: i32,
        z: i32,
    },
    CenterPillar(GridCoord),
    Interior(GridCoord),
    Roof(GridCoord),
}

impl SnapSlot {
    /// Canonical floor/foundation socket at `(x, y, z)`.
    #[must_use]
    pub const fn floor(x: i32, y: i32, z: i32) -> Self {
        Self::Floor(GridCoord::new(x, y, z))
    }

    /// Canonical wall socket on edge `dir` of cell `coord`.
    #[must_use]
    pub const fn wall(coord: GridCoord, dir: CardinalDir) -> Self {
        match dir {
            CardinalDir::North => Self::Wall {
                x: coord.x,
                y: coord.y,
                z: coord.z,
                axis: EdgeAxis::AlongX,
            },
            CardinalDir::South => Self::Wall {
                x: coord.x,
                y: coord.y,
                z: coord.z + 1,
                axis: EdgeAxis::AlongX,
            },
            CardinalDir::West => Self::Wall {
                x: coord.x,
                y: coord.y,
                z: coord.z,
                axis: EdgeAxis::AlongZ,
            },
            CardinalDir::East => Self::Wall {
                x: coord.x + 1,
                y: coord.y,
                z: coord.z,
                axis: EdgeAxis::AlongZ,
            },
        }
    }

    /// Canonical corner pillar socket at `corner` of cell `coord`.
    #[must_use]
    pub const fn corner_pillar(coord: GridCoord, corner: CornerDir) -> Self {
        match corner {
            CornerDir::NorthWest => Self::CornerPillar {
                x: coord.x,
                y: coord.y,
                z: coord.z,
            },
            CornerDir::NorthEast => Self::CornerPillar {
                x: coord.x + 1,
                y: coord.y,
                z: coord.z,
            },
            CornerDir::SouthWest => Self::CornerPillar {
                x: coord.x,
                y: coord.y,
                z: coord.z + 1,
            },
            CornerDir::SouthEast => Self::CornerPillar {
                x: coord.x + 1,
                y: coord.y,
                z: coord.z + 1,
            },
        }
    }

    /// Center pillar socket inside `(x, y, z)`.
    #[must_use]
    pub const fn center_pillar(x: i32, y: i32, z: i32) -> Self {
        Self::CenterPillar(GridCoord::new(x, y, z))
    }

    /// Interior stairs socket inside `(x, y, z)`.
    #[must_use]
    pub const fn stairs(x: i32, y: i32, z: i32) -> Self {
        Self::Interior(GridCoord::new(x, y, z))
    }

    /// Roof socket at `(x, y, z)`.
    #[must_use]
    pub const fn roof(x: i32, y: i32, z: i32) -> Self {
        Self::Roof(GridCoord::new(x, y, z))
    }
}

/// Request specification for placing a new [`BuildPiece`] into a [`BuildGridGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildPiecePlacement {
    pub kind: BuildPieceKind,
    pub material: BuildMaterial,
    pub slot: SnapSlot,
    pub facing: CardinalDir,
    pub is_grounded: bool,
    /// Optional explicit build cost; when `None`, uses default cost for `(kind, material)`.
    #[serde(default)]
    pub build_cost: Option<Vec<ItemStack>>,
}

impl BuildPiecePlacement {
    /// Creates a placement request with default facing (`North`) and material cost.
    #[must_use]
    pub fn new(
        kind: BuildPieceKind,
        material: BuildMaterial,
        slot: SnapSlot,
        is_grounded: bool,
    ) -> Self {
        Self {
            kind,
            material,
            slot,
            facing: CardinalDir::North,
            is_grounded,
            build_cost: None,
        }
    }

    /// Sets piece orientation.
    #[must_use]
    pub const fn with_facing(mut self, facing: CardinalDir) -> Self {
        self.facing = facing;
        self
    }

    /// Overrides the piece's build cost used for salvage calculation.
    #[must_use]
    pub fn with_cost(mut self, cost: Vec<ItemStack>) -> Self {
        self.build_cost = Some(cost);
        self
    }
}

/// Placed structural building piece inside a [`BuildGridGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildPiece {
    pub id: u64,
    pub kind: BuildPieceKind,
    pub material: BuildMaterial,
    pub slot: SnapSlot,
    pub facing: CardinalDir,
    pub is_grounded: bool,
    pub stability: f64,
    pub hp: f64,
    pub max_hp: f64,
    pub build_cost: Vec<ItemStack>,
}

impl BuildPiece {
    /// Computes deterministic salvage items refunded when this piece breaks or collapses.
    #[must_use]
    pub fn salvage(&self, salvage_ratio: f64) -> Vec<ItemStack> {
        let ratio = if salvage_ratio.is_finite() {
            salvage_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if ratio <= 0.0 {
            return Vec::new();
        }
        let mut merged: BTreeMap<String, u32> = BTreeMap::new();
        for stack in &self.build_cost {
            if stack.quantity == 0 {
                continue;
            }
            let raw = (f64::from(stack.quantity) * ratio).floor();
            let qty = (raw as u32).max(1).min(stack.quantity);
            let entry = merged.entry(stack.item_id.clone()).or_insert(0);
            *entry = entry.saturating_add(qty);
        }
        merged
            .into_iter()
            .map(|(item_id, quantity)| ItemStack { item_id, quantity })
            .collect()
    }
}

/// Configuration parameters controlling structural stability and salvage refunds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildGraphConfig {
    pub min_stability: f64,
    pub salvage_ratio: f64,
    pub require_foundation_grounded: bool,
}

impl Default for BuildGraphConfig {
    fn default() -> Self {
        Self {
            min_stability: DEFAULT_MIN_STABILITY,
            salvage_ratio: 0.50,
            require_foundation_grounded: true,
        }
    }
}

/// Summary record for a single piece destroyed or cascade-collapsed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollapsedPiece {
    pub id: u64,
    pub kind: BuildPieceKind,
    pub material: BuildMaterial,
    pub slot: SnapSlot,
    pub previous_stability: f64,
    pub salvage: Vec<ItemStack>,
}

/// Deterministic report produced when destroying or collapsing pieces in [`BuildGridGraph`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CollapseReport {
    pub directly_destroyed_id: Option<u64>,
    pub collapsed_pieces: Vec<CollapsedPiece>,
    pub total_salvage: Vec<ItemStack>,
}

/// Result of applying structural damage to a [`BuildPiece`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DamageOutcome {
    pub piece_id: u64,
    pub remaining_hp: f64,
    pub destroyed: bool,
    pub collapse: Option<CollapseReport>,
}

/// Deterministic ordering key for max-stability Dijkstra priority queue (reference oracle & bench).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct StabilityNode {
    stability: f64,
    piece_id: u64,
}

#[cfg(test)]
impl Eq for StabilityNode {}

#[cfg(test)]
impl Ord for StabilityNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.stability
            .total_cmp(&other.stability)
            .then_with(|| other.piece_id.cmp(&self.piece_id))
    }
}

#[cfg(test)]
impl PartialOrd for StabilityNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Non-serialized cached `min_stability` matching the last full/incremental stability solve.
/// Always compares equal so `PartialEq` ignores transient caches after serde round-trips.
#[derive(Clone, Copy, Debug, Default)]
struct CachedMinStability(Option<f64>);

impl PartialEq for CachedMinStability {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

const EMPTY_IDX: u32 = u32::MAX;
const STABILITY_BUCKETS: usize = 26;

/// Maps any valid stability in `0.0..=1.0` to its exact `0.04`-quantum Dial's bucket (`0..=25`).
/// Because every material loss (`0.08`, `0.12`, `0.20`) is `>= 2` buckets wide, draining buckets
/// from `25` down to `0` finalizes every node's bit-exact IEEE-754 max stability before it relaxes
/// any outgoing neighbor.
#[inline]
fn stability_bucket(stab: f64) -> usize {
    if stab <= 0.0 {
        return 0;
    }
    let scaled = stab * 25.0 + 0.5;
    if scaled >= 25.0 {
        25
    } else {
        scaled as usize
    }
}

#[inline]
fn hash_snap_slot(slot: SnapSlot) -> usize {
    let (tag, x, y, z): (u64, i32, i32, i32) = match slot {
        SnapSlot::Floor(c) => (0, c.x, c.y, c.z),
        SnapSlot::Wall { x, y, z, axis } => {
            (if axis == EdgeAxis::AlongX { 1 } else { 2 }, x, y, z)
        }
        SnapSlot::CornerPillar { x, y, z } => (3, x, y, z),
        SnapSlot::CenterPillar(c) => (4, c.x, c.y, c.z),
        SnapSlot::Interior(c) => (5, c.x, c.y, c.z),
        SnapSlot::Roof(c) => (6, c.x, c.y, c.z),
    };
    let mut h = (x as u32 as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as u32 as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ tag.wrapping_mul(0x517C_C1B7_2722_0A95);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h as usize
}

#[inline]
fn hash_piece_id(id: u64) -> usize {
    let mut h = id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h as usize
}

#[derive(Clone, Copy, Debug)]
struct SlotTableEntry {
    key: SnapSlot,
    val: u32,
}

impl SlotTableEntry {
    const EMPTY: Self = Self {
        key: SnapSlot::Floor(GridCoord::new(0, 0, 0)),
        val: EMPTY_IDX,
    };
}

/// Zero-unsafe open-addressed hash table (`SnapSlot -> u32`) with backward-shift deletion.
#[derive(Clone, Debug, Default)]
struct SlotTable {
    entries: Vec<SlotTableEntry>,
    len: usize,
}

impl SlotTable {
    fn clear(&mut self) {
        for e in &mut self.entries {
            e.val = EMPTY_IDX;
        }
        self.len = 0;
    }

    fn reserve_for(&mut self, needed: usize) {
        let min_cap = (needed.saturating_mul(2).saturating_add(2))
            .next_power_of_two()
            .max(16);
        if self.entries.len() < min_cap {
            self.rehash(min_cap);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let cap = new_cap.next_power_of_two().max(16);
        let mask = cap - 1;
        let mut next = vec![SlotTableEntry::EMPTY; cap];
        for entry in &self.entries {
            if entry.val == EMPTY_IDX {
                continue;
            }
            let mut pos = hash_snap_slot(entry.key) & mask;
            while next[pos].val != EMPTY_IDX {
                pos = (pos + 1) & mask;
            }
            next[pos] = *entry;
        }
        self.entries = next;
    }

    #[inline]
    fn get(&self, key: SnapSlot) -> Option<u32> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = hash_snap_slot(key) & mask;
        loop {
            let e = self.entries[pos];
            if e.val == EMPTY_IDX {
                return None;
            }
            if e.key == key {
                return Some(e.val);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: SnapSlot, val: u32) {
        if (self.len + 1) * 2 >= self.entries.len() {
            let new_cap = (self.entries.len() * 2).max(16);
            self.rehash(new_cap);
        }
        let mask = self.entries.len() - 1;
        let mut pos = hash_snap_slot(key) & mask;
        loop {
            let e = &mut self.entries[pos];
            if e.val == EMPTY_IDX {
                e.key = key;
                e.val = val;
                self.len += 1;
                return;
            }
            if e.key == key {
                e.val = val;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn remove(&mut self, key: SnapSlot) -> Option<u32> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = hash_snap_slot(key) & mask;
        loop {
            let e = self.entries[pos];
            if e.val == EMPTY_IDX {
                return None;
            }
            if e.key == key {
                break;
            }
            pos = (pos + 1) & mask;
        }
        let removed = self.entries[pos].val;
        self.len -= 1;
        let mut empty = pos;
        let mut next = (pos + 1) & mask;
        while self.entries[next].val != EMPTY_IDX {
            let ideal = hash_snap_slot(self.entries[next].key) & mask;
            if (empty.wrapping_sub(ideal) & mask) < (next.wrapping_sub(ideal) & mask) {
                self.entries[empty] = self.entries[next];
                empty = next;
            }
            next = (next + 1) & mask;
        }
        self.entries[empty].val = EMPTY_IDX;
        Some(removed)
    }
}

#[derive(Clone, Copy, Debug)]
struct IdTableEntry {
    key: u64,
    val: u32,
}

impl IdTableEntry {
    const EMPTY: Self = Self {
        key: 0,
        val: EMPTY_IDX,
    };
}

/// Zero-unsafe open-addressed hash table (`piece_id -> u32`) with backward-shift deletion.
#[derive(Clone, Debug, Default)]
struct IdTable {
    entries: Vec<IdTableEntry>,
    len: usize,
}

impl IdTable {
    fn clear(&mut self) {
        for e in &mut self.entries {
            e.val = EMPTY_IDX;
        }
        self.len = 0;
    }

    fn reserve_for(&mut self, needed: usize) {
        let min_cap = (needed.saturating_mul(2).saturating_add(2))
            .next_power_of_two()
            .max(16);
        if self.entries.len() < min_cap {
            self.rehash(min_cap);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let cap = new_cap.next_power_of_two().max(16);
        let mask = cap - 1;
        let mut next = vec![IdTableEntry::EMPTY; cap];
        for entry in &self.entries {
            if entry.val == EMPTY_IDX {
                continue;
            }
            let mut pos = hash_piece_id(entry.key) & mask;
            while next[pos].val != EMPTY_IDX {
                pos = (pos + 1) & mask;
            }
            next[pos] = *entry;
        }
        self.entries = next;
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u32> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = hash_piece_id(key) & mask;
        loop {
            let e = self.entries[pos];
            if e.val == EMPTY_IDX {
                return None;
            }
            if e.key == key {
                return Some(e.val);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u64, val: u32) {
        if (self.len + 1) * 2 >= self.entries.len() {
            let new_cap = (self.entries.len() * 2).max(16);
            self.rehash(new_cap);
        }
        let mask = self.entries.len() - 1;
        let mut pos = hash_piece_id(key) & mask;
        loop {
            let e = &mut self.entries[pos];
            if e.val == EMPTY_IDX {
                e.key = key;
                e.val = val;
                self.len += 1;
                return;
            }
            if e.key == key {
                e.val = val;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) -> Option<u32> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = hash_piece_id(key) & mask;
        loop {
            let e = self.entries[pos];
            if e.val == EMPTY_IDX {
                return None;
            }
            if e.key == key {
                break;
            }
            pos = (pos + 1) & mask;
        }
        let removed = self.entries[pos].val;
        self.len -= 1;
        let mut empty = pos;
        let mut next = (pos + 1) & mask;
        while self.entries[next].val != EMPTY_IDX {
            let ideal = hash_piece_id(self.entries[next].key) & mask;
            if (empty.wrapping_sub(ideal) & mask) < (next.wrapping_sub(ideal) & mask) {
                self.entries[empty] = self.entries[next];
                empty = next;
            }
            next = (next + 1) & mask;
        }
        self.entries[empty].val = EMPTY_IDX;
        Some(removed)
    }
}

/// Inline fixed-capacity neighbor list (exact lattice bounds: max out-degree 17, max in-degree 19).
#[derive(Clone, Copy, Debug)]
struct FixedAdj<const CAP: usize> {
    len: u8,
    items: [u32; CAP],
}

impl<const CAP: usize> Default for FixedAdj<CAP> {
    fn default() -> Self {
        Self {
            len: 0,
            items: [0; CAP],
        }
    }
}

impl<const CAP: usize> FixedAdj<CAP> {
    #[inline]
    fn as_slice(&self) -> &[u32] {
        &self.items[..usize::from(self.len)]
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn push_unique(&mut self, v: u32) {
        let len = usize::from(self.len);
        for &existing in &self.items[..len] {
            if existing == v {
                return;
            }
        }
        if len < CAP {
            self.items[len] = v;
            self.len += 1;
        }
    }

    #[inline]
    fn remove_val(&mut self, v: u32) {
        let len = usize::from(self.len);
        for i in 0..len {
            if self.items[i] == v {
                self.items[i] = self.items[len - 1];
                self.len -= 1;
                return;
            }
        }
    }

    #[inline]
    fn replace_val(&mut self, old: u32, new_val: u32) {
        let len = usize::from(self.len);
        for slot in &mut self.items[..len] {
            if *slot == old {
                *slot = new_val;
                return;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DensePieceNode {
    piece_id: u64,
    stability: f64,
    slot: SnapSlot,
    kind: BuildPieceKind,
    material: BuildMaterial,
    is_grounded: bool,
}

/// Non-serialized dense slab, inline adjacency, and reusable Dial's-bucket scratch for
/// [`BuildGridGraph`]. Always compares equal so `PartialEq` ignores transient caches after serde.
#[derive(Clone, Debug)]
struct StabilityCache {
    synced: bool,
    nodes: Vec<DensePieceNode>,
    outgoing: Vec<FixedAdj<18>>,
    incoming: Vec<FixedAdj<20>>,
    slot_to_idx: SlotTable,
    id_to_idx: IdTable,
    scratch_best: Vec<f64>,
    seen_gen: Vec<u32>,
    gen_counter: u32,
    cone_buf: Vec<u32>,
    buckets: [Vec<u32>; STABILITY_BUCKETS],
}

impl Default for StabilityCache {
    fn default() -> Self {
        Self {
            synced: false,
            nodes: Vec::new(),
            outgoing: Vec::new(),
            incoming: Vec::new(),
            slot_to_idx: SlotTable::default(),
            id_to_idx: IdTable::default(),
            scratch_best: Vec::new(),
            seen_gen: Vec::new(),
            gen_counter: 0,
            cone_buf: Vec::new(),
            buckets: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl PartialEq for StabilityCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl StabilityCache {
    fn new_empty_synced() -> Self {
        Self {
            synced: true,
            ..Self::default()
        }
    }

    fn clear_for_rebuild(&mut self, expected_len: usize) {
        self.nodes.clear();
        self.outgoing.clear();
        self.incoming.clear();
        self.nodes.reserve(expected_len);
        self.outgoing.reserve(expected_len);
        self.incoming.reserve(expected_len);
        self.slot_to_idx.clear();
        self.id_to_idx.clear();
        self.slot_to_idx.reserve_for(expected_len);
        self.id_to_idx.reserve_for(expected_len);
    }

    fn rebuild_from_pieces(&mut self, pieces: &BTreeMap<u64, BuildPiece>) {
        self.clear_for_rebuild(pieces.len());
        for (&id, piece) in pieces {
            let idx = self.nodes.len() as u32;
            self.nodes.push(DensePieceNode {
                piece_id: id,
                stability: piece.stability,
                slot: piece.slot,
                kind: piece.kind,
                material: piece.material,
                is_grounded: piece.is_grounded,
            });
            self.outgoing.push(FixedAdj::default());
            self.incoming.push(FixedAdj::default());
            self.slot_to_idx.insert(piece.slot, idx);
            self.id_to_idx.insert(id, idx);
        }

        // Wire directed support edges in O(V) via O(1) slot hash probes.
        let n = self.nodes.len();
        for sup_idx in 0..n {
            let sup_node = self.nodes[sup_idx];
            let sup_u32 = sup_idx as u32;
            BuildGridGraph::for_each_supported_slot(sup_node.slot, sup_node.kind, |dep_slot| {
                let Some(dep_u32) = self.slot_to_idx.get(dep_slot) else {
                    return;
                };
                if dep_u32 == sup_u32 {
                    return;
                }
                let dep_node = self.nodes[dep_u32 as usize];
                if !dep_node.is_grounded
                    && BuildGridGraph::can_support_meta(
                        sup_node.slot,
                        sup_node.kind,
                        dep_node.slot,
                        dep_node.kind,
                    )
                {
                    self.outgoing[sup_idx].push_unique(dep_u32);
                    self.incoming[dep_u32 as usize].push_unique(sup_u32);
                }
            });
        }
        self.synced = true;
    }

    fn insert_node_with_supporters(
        &mut self,
        node: DensePieceNode,
        supporters: &FixedAdj<20>,
    ) -> u32 {
        let idx = self.nodes.len() as u32;
        let idx_usize = self.nodes.len();
        self.nodes.push(node);
        self.outgoing.push(FixedAdj::default());
        self.incoming.push(*supporters);
        self.slot_to_idx.insert(node.slot, idx);
        self.id_to_idx.insert(node.piece_id, idx);

        for &sup_u32 in supporters.as_slice() {
            self.outgoing[sup_u32 as usize].push_unique(idx);
        }

        BuildGridGraph::for_each_supported_slot(node.slot, node.kind, |dep_slot| {
            let Some(dep_u32) = self.slot_to_idx.get(dep_slot) else {
                return;
            };
            if dep_u32 == idx {
                return;
            }
            let dep_node = self.nodes[dep_u32 as usize];
            if !dep_node.is_grounded
                && BuildGridGraph::can_support_meta(
                    node.slot,
                    node.kind,
                    dep_node.slot,
                    dep_node.kind,
                )
            {
                self.outgoing[idx_usize].push_unique(dep_u32);
                self.incoming[dep_u32 as usize].push_unique(idx);
            }
        });
        idx
    }

    fn remove_node(&mut self, idx: u32) {
        let idx_usize = idx as usize;
        let removed = self.nodes[idx_usize];
        self.slot_to_idx.remove(removed.slot);
        self.id_to_idx.remove(removed.piece_id);

        let out_copy = self.outgoing[idx_usize];
        for &dep in out_copy.as_slice() {
            self.incoming[dep as usize].remove_val(idx);
        }
        let in_copy = self.incoming[idx_usize];
        for &sup in in_copy.as_slice() {
            self.outgoing[sup as usize].remove_val(idx);
        }

        let last = (self.nodes.len() - 1) as u32;
        if idx == last {
            self.nodes.pop();
            self.outgoing.pop();
            self.incoming.pop();
            return;
        }

        self.nodes.swap_remove(idx_usize);
        self.outgoing.swap_remove(idx_usize);
        self.incoming.swap_remove(idx_usize);

        let moved = self.nodes[idx_usize];
        self.slot_to_idx.insert(moved.slot, idx);
        self.id_to_idx.insert(moved.piece_id, idx);

        let moved_out = self.outgoing[idx_usize];
        for &dep in moved_out.as_slice() {
            self.incoming[dep as usize].replace_val(last, idx);
        }
        let moved_in = self.incoming[idx_usize];
        for &sup in moved_in.as_slice() {
            self.outgoing[sup as usize].replace_val(last, idx);
        }
    }

    #[inline]
    fn reserve_two_gens(&mut self) -> (u32, u32) {
        let n = self.nodes.len();
        if self.seen_gen.len() < n {
            self.seen_gen.resize(n, 0);
        }
        if self.gen_counter >= u32::MAX - 4 {
            self.seen_gen.fill(0);
            self.gen_counter = 0;
        }
        let g1 = self.gen_counter + 1;
        let g2 = self.gen_counter + 2;
        self.gen_counter += 2;
        (g1, g2)
    }

    fn solve_full_dense(&mut self, min_stability: f64) {
        let n = self.nodes.len();
        self.scratch_best.clear();
        self.scratch_best.resize(n, 0.0);
        for bucket in &mut self.buckets {
            bucket.clear();
        }
        let (done_gen, _) = self.reserve_two_gens();

        for (i, node) in self.nodes.iter().enumerate() {
            if node.is_grounded {
                self.scratch_best[i] = 1.0;
                self.buckets[25].push(i as u32);
            }
        }

        for b in (0..STABILITY_BUCKETS).rev() {
            while let Some(u_u32) = self.buckets[b].pop() {
                let u = u_u32 as usize;
                if self.seen_gen[u] == done_gen {
                    continue;
                }
                self.seen_gen[u] = done_gen;
                let stab = self.scratch_best[u];
                if stab < min_stability {
                    continue;
                }
                let out = self.outgoing[u];
                for &dep_u32 in out.as_slice() {
                    let dep = dep_u32 as usize;
                    let dep_node = self.nodes[dep];
                    if dep_node.is_grounded {
                        continue;
                    }
                    let next = (stab - dep_node.material.stability_loss()).max(0.0);
                    if next > self.scratch_best[dep] {
                        self.scratch_best[dep] = next;
                        if next >= min_stability {
                            self.buckets[stability_bucket(next)].push(dep_u32);
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn solve_full_readonly(&self, min_stability: f64) -> BTreeMap<u64, f64> {
        let n = self.nodes.len();
        let mut best = vec![0.0_f64; n];
        let mut done = vec![false; n];
        let mut buckets: [Vec<u32>; STABILITY_BUCKETS] = std::array::from_fn(|_| Vec::new());

        for (i, node) in self.nodes.iter().enumerate() {
            if node.is_grounded {
                best[i] = 1.0;
                buckets[25].push(i as u32);
            }
        }

        for b in (0..STABILITY_BUCKETS).rev() {
            while let Some(u_u32) = buckets[b].pop() {
                let u = u_u32 as usize;
                if done[u] {
                    continue;
                }
                done[u] = true;
                let stab = best[u];
                if stab < min_stability {
                    continue;
                }
                let out = self.outgoing[u];
                for &dep_u32 in out.as_slice() {
                    let dep = dep_u32 as usize;
                    let dep_node = self.nodes[dep];
                    if dep_node.is_grounded {
                        continue;
                    }
                    let next = (stab - dep_node.material.stability_loss()).max(0.0);
                    if next > best[dep] {
                        best[dep] = next;
                        if next >= min_stability {
                            buckets[stability_bucket(next)].push(dep_u32);
                        }
                    }
                }
            }
        }

        let mut map = BTreeMap::new();
        for (i, &stab) in best.iter().enumerate() {
            if stab > 0.0 {
                map.insert(self.nodes[i].piece_id, stab);
            }
        }
        map
    }
}

/// Valheim/Rust-style modular snap base-building graph with deterministic BFS/Dijkstra stability.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildGridGraph {
    pub config: BuildGraphConfig,
    next_piece_id: u64,
    pieces: BTreeMap<u64, BuildPiece>,
    slot_index: BTreeMap<SnapSlot, u64>,
    #[serde(skip)]
    last_min_stability: CachedMinStability,
    #[serde(skip)]
    cache: StabilityCache,
}

impl Default for BuildGridGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl BuildGridGraph {
    /// Creates an empty [`BuildGridGraph`] with default stability (`min_stability = 0.05`) and salvage (`0.50`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(BuildGraphConfig::default())
    }

    /// Creates an empty [`BuildGridGraph`] with custom configuration.
    #[must_use]
    pub fn with_config(config: BuildGraphConfig) -> Self {
        let min_stab = config.min_stability;
        Self {
            config,
            next_piece_id: 1,
            pieces: BTreeMap::new(),
            slot_index: BTreeMap::new(),
            last_min_stability: CachedMinStability(Some(min_stab)),
            cache: StabilityCache::new_empty_synced(),
        }
    }

    #[inline]
    fn is_topology_synced(&self) -> bool {
        self.cache.synced && self.cache.nodes.len() == self.pieces.len()
    }

    #[inline]
    fn ensure_topology_synced(&mut self) {
        if !self.is_topology_synced() {
            self.cache.rebuild_from_pieces(&self.pieces);
        }
    }

    #[inline]
    fn is_stability_synced(&self) -> bool {
        self.is_topology_synced() && self.last_min_stability.0 == Some(self.config.min_stability)
    }

    /// Returns the number of intact pieces currently in the graph.
    #[must_use]
    pub fn piece_count(&self) -> usize {
        self.pieces.len()
    }

    /// Looks up a piece by ID.
    #[must_use]
    pub fn piece(&self, id: u64) -> Option<&BuildPiece> {
        self.pieces.get(&id)
    }

    /// Looks up a piece occupying `slot`.
    #[must_use]
    pub fn piece_at_slot(&self, slot: SnapSlot) -> Option<&BuildPiece> {
        self.slot_index
            .get(&slot)
            .and_then(|id| self.pieces.get(id))
    }

    /// Iterates over all placed pieces in deterministic ascending `id` order.
    pub fn pieces(&self) -> impl Iterator<Item = &BuildPiece> {
        self.pieces.values()
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all placed building pieces.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("BuildGridGraph");
        h.write_f64(self.config.min_stability);
        h.write_f64(self.config.salvage_ratio);
        h.write_bool(self.config.require_foundation_grounded);
        h.write_u64(self.next_piece_id);
        h.write_usize(self.pieces.len());
        for (&id, piece) in &self.pieces {
            h.write_u64(id);
            match piece.slot {
                SnapSlot::Floor(c) => {
                    h.write_u8(0);
                    h.write_i32(c.x);
                    h.write_i32(c.y);
                    h.write_i32(c.z);
                }
                SnapSlot::Wall { x, y, z, axis } => {
                    h.write_u8(1);
                    h.write_i32(x);
                    h.write_i32(y);
                    h.write_i32(z);
                    h.write_u8(axis as u8);
                }
                SnapSlot::CornerPillar { x, y, z } => {
                    h.write_u8(2);
                    h.write_i32(x);
                    h.write_i32(y);
                    h.write_i32(z);
                }
                SnapSlot::CenterPillar(c) => {
                    h.write_u8(3);
                    h.write_i32(c.x);
                    h.write_i32(c.y);
                    h.write_i32(c.z);
                }
                SnapSlot::Interior(c) => {
                    h.write_u8(4);
                    h.write_i32(c.x);
                    h.write_i32(c.y);
                    h.write_i32(c.z);
                }
                SnapSlot::Roof(c) => {
                    h.write_u8(5);
                    h.write_i32(c.x);
                    h.write_i32(c.y);
                    h.write_i32(c.z);
                }
            }
            h.write_u8(piece.kind as u8);
            h.write_u8(piece.material as u8);
            h.write_u8(piece.facing as u8);
            h.write_bool(piece.is_grounded);
            h.write_f64(piece.stability);
            h.write_f64(piece.hp);
            h.write_f64(piece.max_hp);
        }
        h.finish()
    }

    /// Validates and places a modular piece, then recomputes structural stability.
    pub fn place_piece(&mut self, req: BuildPiecePlacement) -> Result<u64, BuildingSurvivalError> {
        if !req.kind.accepts_slot(req.slot) {
            return Err(BuildingSurvivalError::InvalidSlotForKind {
                kind: req.kind,
                slot: req.slot,
            });
        }
        self.ensure_topology_synced();
        if let Some(occ_idx) = self.cache.slot_to_idx.get(req.slot) {
            return Err(BuildingSurvivalError::SlotOccupied(
                req.slot,
                self.cache.nodes[occ_idx as usize].piece_id,
            ));
        }
        if req.kind == BuildPieceKind::Foundation
            && self.config.require_foundation_grounded
            && !req.is_grounded
        {
            return Err(BuildingSurvivalError::FoundationRequiresGround);
        }

        let min_req = self.config.min_stability;
        let mut supporters = FixedAdj::<20>::default();
        let (has_support, initial_stability) = if req.is_grounded {
            (true, 1.0)
        } else {
            let mut supported = false;
            let mut best_stab = 0.0_f64;
            let loss = req.material.stability_loss();
            Self::for_each_supporter_slot(req.slot, req.kind, |sup_slot| {
                let Some(sup_u32) = self.cache.slot_to_idx.get(sup_slot) else {
                    return;
                };
                let sup_node = self.cache.nodes[sup_u32 as usize];
                if Self::can_support_meta(sup_node.slot, sup_node.kind, req.slot, req.kind) {
                    supported = true;
                    supporters.push_unique(sup_u32);
                    if sup_node.stability >= min_req {
                        best_stab = best_stab.max((sup_node.stability - loss).max(0.0));
                    }
                }
            });
            (supported, best_stab)
        };
        if !has_support {
            return Err(BuildingSurvivalError::UnsupportedPlacement(req.slot));
        }

        let stability_synced = self.last_min_stability.0 == Some(min_req);
        if stability_synced && initial_stability < min_req {
            return Err(BuildingSurvivalError::InsufficientStability {
                computed: initial_stability,
                min_required: min_req,
            });
        }

        let build_cost = req.build_cost.unwrap_or_else(|| {
            vec![ItemStack {
                item_id: req.material.default_resource_id().to_string(),
                quantity: req.kind.default_cost_units(),
            }]
        });
        let max_hp = req.material.base_max_hp();
        let id = self.next_piece_id;
        let candidate = BuildPiece {
            id,
            kind: req.kind,
            material: req.material,
            slot: req.slot,
            facing: req.facing,
            is_grounded: req.is_grounded,
            stability: if stability_synced {
                initial_stability
            } else {
                0.0
            },
            hp: max_hp,
            max_hp,
            build_cost,
        };
        let dense_node = DensePieceNode {
            piece_id: id,
            stability: candidate.stability,
            slot: candidate.slot,
            kind: candidate.kind,
            material: candidate.material,
            is_grounded: candidate.is_grounded,
        };

        self.next_piece_id += 1;
        self.slot_index.insert(candidate.slot, id);
        self.pieces.insert(id, candidate);
        let new_idx = self
            .cache
            .insert_node_with_supporters(dense_node, &supporters);

        if stability_synced {
            self.propagate_stability_from_dense(new_idx);
            return Ok(id);
        }

        self.cache.solve_full_dense(min_req);
        let computed = self.cache.scratch_best[new_idx as usize];
        if computed < min_req {
            // Roll back placement atomically if the piece lacks structural integrity.
            self.pieces.remove(&id);
            self.slot_index.remove(&req.slot);
            self.cache.remove_node(new_idx);
            self.next_piece_id -= 1;
            return Err(BuildingSurvivalError::InsufficientStability {
                computed,
                min_required: min_req,
            });
        }

        for (node, &stab) in self
            .cache
            .nodes
            .iter_mut()
            .zip(self.cache.scratch_best.iter())
        {
            if stab > 0.0 && stab.to_bits() != node.stability.to_bits() {
                node.stability = stab;
                if let Some(piece) = self.pieces.get_mut(&node.piece_id) {
                    piece.stability = stab;
                }
            }
        }
        self.last_min_stability = CachedMinStability(Some(min_req));
        Ok(id)
    }

    /// Convenience helper to place a grounded [`BuildPieceKind::Foundation`] at `coord`.
    pub fn place_foundation(
        &mut self,
        coord: GridCoord,
        material: BuildMaterial,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(BuildPiecePlacement::new(
            BuildPieceKind::Foundation,
            material,
            SnapSlot::Floor(coord),
            true,
        ))
    }

    /// Convenience helper to place a [`BuildPieceKind::Wall`] on `dir` edge of `coord`.
    pub fn place_wall(
        &mut self,
        coord: GridCoord,
        dir: CardinalDir,
        material: BuildMaterial,
        is_grounded: bool,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(
            BuildPiecePlacement::new(
                BuildPieceKind::Wall,
                material,
                SnapSlot::wall(coord, dir),
                is_grounded,
            )
            .with_facing(dir),
        )
    }

    /// Convenience helper to place a [`BuildPieceKind::Pillar`] at `corner` of `coord`.
    pub fn place_corner_pillar(
        &mut self,
        coord: GridCoord,
        corner: CornerDir,
        material: BuildMaterial,
        is_grounded: bool,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(BuildPiecePlacement::new(
            BuildPieceKind::Pillar,
            material,
            SnapSlot::corner_pillar(coord, corner),
            is_grounded,
        ))
    }

    /// Convenience helper to place a center [`BuildPieceKind::Pillar`] inside `coord`.
    pub fn place_center_pillar(
        &mut self,
        coord: GridCoord,
        material: BuildMaterial,
        is_grounded: bool,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(BuildPiecePlacement::new(
            BuildPieceKind::Pillar,
            material,
            SnapSlot::CenterPillar(coord),
            is_grounded,
        ))
    }

    /// Convenience helper to place a [`BuildPieceKind::FloorCeiling`] at `coord`.
    pub fn place_floor(
        &mut self,
        coord: GridCoord,
        material: BuildMaterial,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(BuildPiecePlacement::new(
            BuildPieceKind::FloorCeiling,
            material,
            SnapSlot::Floor(coord),
            false,
        ))
    }

    /// Convenience helper to place a [`BuildPieceKind::Roof`] at `coord`.
    pub fn place_roof(
        &mut self,
        coord: GridCoord,
        facing: CardinalDir,
        material: BuildMaterial,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(
            BuildPiecePlacement::new(BuildPieceKind::Roof, material, SnapSlot::Roof(coord), false)
                .with_facing(facing),
        )
    }

    /// Convenience helper to place [`BuildPieceKind::Stairs`] inside `coord`.
    pub fn place_stairs(
        &mut self,
        coord: GridCoord,
        facing: CardinalDir,
        material: BuildMaterial,
    ) -> Result<u64, BuildingSurvivalError> {
        self.place_piece(
            BuildPiecePlacement::new(
                BuildPieceKind::Stairs,
                material,
                SnapSlot::Interior(coord),
                false,
            )
            .with_facing(facing),
        )
    }

    /// Rotates a piece's facing orientation (`BuildingSystem.Build Actions.Rotate`).
    pub fn rotate_piece(
        &mut self,
        piece_id: u64,
        facing: CardinalDir,
    ) -> Result<(), BuildingSurvivalError> {
        let piece = self
            .pieces
            .get_mut(&piece_id)
            .ok_or(BuildingSurvivalError::UnknownBuildPiece(piece_id))?;
        piece.facing = facing;
        Ok(())
    }

    /// Repairs a piece's hit points up to `max_hp` (`BuildingSystem.Build Actions.Repair`).
    pub fn repair_piece(
        &mut self,
        piece_id: u64,
        amount: f64,
    ) -> Result<f64, BuildingSurvivalError> {
        if !amount.is_finite() || amount < 0.0 {
            return Err(BuildingSurvivalError::InvalidAmount(amount));
        }
        let piece = self
            .pieces
            .get_mut(&piece_id)
            .ok_or(BuildingSurvivalError::UnknownBuildPiece(piece_id))?;
        piece.hp = (piece.hp + amount).min(piece.max_hp);
        Ok(piece.hp)
    }

    /// Upgrades a piece's material tier (`Wood -> Stone -> Metal`) and recomputes stability.
    pub fn upgrade_piece(
        &mut self,
        piece_id: u64,
        target_material: BuildMaterial,
    ) -> Result<BuildMaterial, BuildingSurvivalError> {
        let piece = self
            .pieces
            .get_mut(&piece_id)
            .ok_or(BuildingSurvivalError::UnknownBuildPiece(piece_id))?;
        if piece.material == BuildMaterial::Metal {
            return Err(BuildingSurvivalError::AlreadyMaxMaterialTier(piece_id));
        }
        if target_material <= piece.material {
            return Err(BuildingSurvivalError::CannotDowngradeMaterial {
                piece_id,
                current: piece.material,
                target: target_material,
            });
        }
        let old_ratio = if piece.max_hp > 0.0 {
            (piece.hp / piece.max_hp).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let new_max = target_material.base_max_hp();
        piece.material = target_material;
        piece.max_hp = new_max;
        piece.hp = new_max * old_ratio;
        piece.build_cost = vec![ItemStack {
            item_id: target_material.default_resource_id().to_string(),
            quantity: piece.kind.default_cost_units(),
        }];

        if self.is_topology_synced()
            && let Some(idx) = self.cache.id_to_idx.get(piece_id)
        {
            let idx_usize = idx as usize;
            self.cache.nodes[idx_usize].material = target_material;
            if self.last_min_stability.0 == Some(self.config.min_stability) {
                if !self.cache.nodes[idx_usize].is_grounded {
                    let min_stability = self.config.min_stability;
                    let new_loss = target_material.stability_loss();
                    let mut best_stab = self.cache.nodes[idx_usize].stability;
                    let inc = self.cache.incoming[idx_usize];
                    for &sup_u32 in inc.as_slice() {
                        let sup_stab = self.cache.nodes[sup_u32 as usize].stability;
                        if sup_stab >= min_stability {
                            best_stab = best_stab.max((sup_stab - new_loss).max(0.0));
                        }
                    }
                    if best_stab > self.cache.nodes[idx_usize].stability {
                        self.cache.nodes[idx_usize].stability = best_stab;
                        if let Some(p) = self.pieces.get_mut(&piece_id) {
                            p.stability = best_stab;
                        }
                        self.propagate_stability_from_dense(idx);
                    }
                }
                return Ok(target_material);
            }
        }

        let _ = self.recompute_stability();
        Ok(target_material)
    }

    /// Applies structural damage to a piece, triggering collapse if HP reaches zero.
    pub fn damage_piece(
        &mut self,
        piece_id: u64,
        amount: f64,
    ) -> Result<DamageOutcome, BuildingSurvivalError> {
        if !amount.is_finite() || amount < 0.0 {
            return Err(BuildingSurvivalError::InvalidAmount(amount));
        }
        let piece = self
            .pieces
            .get_mut(&piece_id)
            .ok_or(BuildingSurvivalError::UnknownBuildPiece(piece_id))?;
        piece.hp = (piece.hp - amount).max(0.0);
        let remaining = piece.hp;
        if remaining <= 0.0 {
            let report = self.destroy_piece(piece_id)?;
            return Ok(DamageOutcome {
                piece_id,
                remaining_hp: 0.0,
                destroyed: true,
                collapse: Some(report),
            });
        }
        Ok(DamageOutcome {
            piece_id,
            remaining_hp: remaining,
            destroyed: false,
            collapse: None,
        })
    }

    /// Destroys a piece and deterministically cascade-collapses any orphaned or unstable pieces.
    pub fn destroy_piece(
        &mut self,
        piece_id: u64,
    ) -> Result<CollapseReport, BuildingSurvivalError> {
        let was_synced = self.is_stability_synced();
        let removed = self
            .pieces
            .remove(&piece_id)
            .ok_or(BuildingSurvivalError::UnknownBuildPiece(piece_id))?;
        self.slot_index.remove(&removed.slot);

        let mut report = CollapseReport {
            directly_destroyed_id: Some(piece_id),
            ..CollapseReport::default()
        };
        let salvage = removed.salvage(self.config.salvage_ratio);
        report.collapsed_pieces.push(CollapsedPiece {
            id: removed.id,
            kind: removed.kind,
            material: removed.material,
            slot: removed.slot,
            previous_stability: removed.stability,
            salvage,
        });

        if !was_synced {
            self.cache.synced = false;
            let cascade = self.recompute_stability();
            report.collapsed_pieces.extend(cascade.collapsed_pieces);
            report.total_salvage = Self::aggregate_salvage(&report.collapsed_pieces);
            return Ok(report);
        }

        let Some(p_idx) = self.cache.id_to_idx.get(piece_id) else {
            self.cache.synced = false;
            let cascade = self.recompute_stability();
            report.collapsed_pieces.extend(cascade.collapsed_pieces);
            report.total_salvage = Self::aggregate_salvage(&report.collapsed_pieces);
            return Ok(report);
        };

        let mut initial_deps = self.cache.outgoing[p_idx as usize];
        let last_idx = (self.cache.nodes.len() - 1) as u32;
        self.cache.remove_node(p_idx);
        if p_idx != last_idx {
            initial_deps.replace_val(last_idx, p_idx);
        }

        if initial_deps.is_empty() {
            report.total_salvage = Self::aggregate_salvage(&report.collapsed_pieces);
            return Ok(report);
        }

        // Collect only the non-grounded forward cone reachable from the removed piece.
        let (cone_gen, done_gen) = self.cache.reserve_two_gens();
        self.cache.cone_buf.clear();
        for &dep_u32 in initial_deps.as_slice() {
            let dep = dep_u32 as usize;
            if !self.cache.nodes[dep].is_grounded && self.cache.seen_gen[dep] != cone_gen {
                self.cache.seen_gen[dep] = cone_gen;
                self.cache.cone_buf.push(dep_u32);
            }
        }

        let half_n = self.cache.nodes.len() / 2;
        let mut head = 0usize;
        let mut use_full_solve = false;
        while head < self.cache.cone_buf.len() {
            if self.cache.cone_buf.len() > half_n && self.cache.cone_buf.len() > 64 {
                use_full_solve = true;
                break;
            }
            let u = self.cache.cone_buf[head] as usize;
            head += 1;
            let out = self.cache.outgoing[u];
            for &dep_u32 in out.as_slice() {
                let dep = dep_u32 as usize;
                if !self.cache.nodes[dep].is_grounded && self.cache.seen_gen[dep] != cone_gen {
                    self.cache.seen_gen[dep] = cone_gen;
                    self.cache.cone_buf.push(dep_u32);
                }
            }
        }

        if use_full_solve {
            let cascade = self.recompute_stability();
            report.collapsed_pieces.extend(cascade.collapsed_pieces);
            report.total_salvage = Self::aggregate_salvage(&report.collapsed_pieces);
            return Ok(report);
        }

        if self.cache.cone_buf.is_empty() {
            report.total_salvage = Self::aggregate_salvage(&report.collapsed_pieces);
            return Ok(report);
        }

        let min_stability = self.config.min_stability;
        let n = self.cache.nodes.len();
        if self.cache.scratch_best.len() < n {
            self.cache.scratch_best.resize(n, 0.0);
        }
        for bucket in &mut self.cache.buckets {
            bucket.clear();
        }

        // Seed every cone node from unaffected boundary supporters outside the cone.
        for &v_u32 in &self.cache.cone_buf {
            let v = v_u32 as usize;
            let loss = self.cache.nodes[v].material.stability_loss();
            let mut seed = 0.0_f64;
            let inc = self.cache.incoming[v];
            for &sup_u32 in inc.as_slice() {
                let sup = sup_u32 as usize;
                if self.cache.seen_gen[sup] != cone_gen {
                    let sup_stab = self.cache.nodes[sup].stability;
                    if sup_stab >= min_stability {
                        seed = seed.max((sup_stab - loss).max(0.0));
                    }
                }
            }
            self.cache.scratch_best[v] = seed;
            if seed >= min_stability {
                self.cache.buckets[stability_bucket(seed)].push(v_u32);
            }
        }

        // Drain 26-bucket Dial's sweep strictly inside the affected cone.
        for b in (0..STABILITY_BUCKETS).rev() {
            while let Some(u_u32) = self.cache.buckets[b].pop() {
                let u = u_u32 as usize;
                if self.cache.seen_gen[u] == done_gen {
                    continue;
                }
                self.cache.seen_gen[u] = done_gen;
                let stab = self.cache.scratch_best[u];
                if stab < min_stability {
                    continue;
                }
                let out = self.cache.outgoing[u];
                for &dep_u32 in out.as_slice() {
                    let dep = dep_u32 as usize;
                    if self.cache.seen_gen[dep] != cone_gen {
                        continue;
                    }
                    let next = (stab - self.cache.nodes[dep].material.stability_loss()).max(0.0);
                    if next > self.cache.scratch_best[dep] {
                        self.cache.scratch_best[dep] = next;
                        if next >= min_stability {
                            self.cache.buckets[stability_bucket(next)].push(dep_u32);
                        }
                    }
                }
            }
        }

        let mut to_collapse: Vec<(u64, f64, i32)> = Vec::new();
        for &u_u32 in &self.cache.cone_buf {
            let u = u_u32 as usize;
            let next = self.cache.scratch_best[u];
            let node = &mut self.cache.nodes[u];
            let prev = node.stability;
            if next < min_stability {
                to_collapse.push((node.piece_id, prev, Self::slot_level(node.slot)));
            } else if next.to_bits() != prev.to_bits() {
                node.stability = next;
                if let Some(piece) = self.pieces.get_mut(&node.piece_id) {
                    piece.stability = next;
                }
            }
        }

        if !to_collapse.is_empty() {
            to_collapse.sort_by(|(id_a, stab_a, y_a), (id_b, stab_b, y_b)| {
                y_b.cmp(y_a)
                    .then_with(|| stab_a.total_cmp(stab_b))
                    .then_with(|| id_a.cmp(id_b))
            });
            for (id, prev_stab, _) in to_collapse {
                if let Some(piece) = self.pieces.remove(&id) {
                    self.slot_index.remove(&piece.slot);
                    if let Some(idx) = self.cache.id_to_idx.get(id) {
                        self.cache.remove_node(idx);
                    }
                    let salvage = piece.salvage(self.config.salvage_ratio);
                    report.collapsed_pieces.push(CollapsedPiece {
                        id: piece.id,
                        kind: piece.kind,
                        material: piece.material,
                        slot: piece.slot,
                        previous_stability: prev_stab,
                        salvage,
                    });
                }
            }
        }

        report.total_salvage = Self::aggregate_salvage(&report.collapsed_pieces);
        Ok(report)
    }

    /// Computes shelter coverage (`0.0..=1.0`) inside cell `coord` from an overhead
    /// `Roof`/`FloorCeiling` (`+0.60`) and surrounding `Wall`s on `coord`'s 4 edges (`+0.10` each).
    #[must_use]
    pub fn shelter_coverage_at(&self, coord: GridCoord) -> f64 {
        let has_overhead = self.pieces.values().any(|p| match p.slot {
            SnapSlot::Roof(c) | SnapSlot::Floor(c) => {
                c.x == coord.x && c.z == coord.z && c.y > coord.y
            }
            _ => false,
        });
        let mut wall_count = 0u32;
        for dir in [
            CardinalDir::North,
            CardinalDir::East,
            CardinalDir::South,
            CardinalDir::West,
        ] {
            if self.slot_index.contains_key(&SnapSlot::wall(coord, dir)) {
                wall_count += 1;
            }
        }
        let roof_score = if has_overhead { 0.60 } else { 0.0 };
        let wall_score = f64::from(wall_count) * 0.10;
        (roof_score + wall_score).clamp(0.0, 1.0)
    }

    /// Recomputes Valheim/Rust-style structural stability across all placed pieces
    /// and deterministically collapses any piece whose stability drops below `min_stability`.
    pub fn recompute_stability(&mut self) -> CollapseReport {
        self.ensure_topology_synced();
        let min_stability = self.config.min_stability;
        self.cache.solve_full_dense(min_stability);

        let mut to_collapse: Vec<(u64, f64, i32)> = Vec::new();
        for (node, &next) in self
            .cache
            .nodes
            .iter_mut()
            .zip(self.cache.scratch_best.iter())
        {
            let prev = node.stability;
            if next < min_stability {
                to_collapse.push((node.piece_id, prev, Self::slot_level(node.slot)));
            } else if next.to_bits() != prev.to_bits() {
                node.stability = next;
                if let Some(piece) = self.pieces.get_mut(&node.piece_id) {
                    piece.stability = next;
                }
            }
        }

        // Deterministic collapse ordering: highest vertical level first, then lowest stability, then ascending ID.
        to_collapse.sort_by(|(id_a, stab_a, y_a), (id_b, stab_b, y_b)| {
            y_b.cmp(y_a)
                .then_with(|| stab_a.total_cmp(stab_b))
                .then_with(|| id_a.cmp(id_b))
        });

        let mut collapsed_pieces = Vec::with_capacity(to_collapse.len());
        for (id, prev_stab, _) in to_collapse {
            if let Some(piece) = self.pieces.remove(&id) {
                self.slot_index.remove(&piece.slot);
                if let Some(idx) = self.cache.id_to_idx.get(id) {
                    self.cache.remove_node(idx);
                }
                let salvage = piece.salvage(self.config.salvage_ratio);
                collapsed_pieces.push(CollapsedPiece {
                    id: piece.id,
                    kind: piece.kind,
                    material: piece.material,
                    slot: piece.slot,
                    previous_stability: prev_stab,
                    salvage,
                });
            }
        }

        let total_salvage = Self::aggregate_salvage(&collapsed_pieces);
        self.last_min_stability = CachedMinStability(Some(min_stability));
        CollapseReport {
            directly_destroyed_id: None,
            collapsed_pieces,
            total_salvage,
        }
    }

    /// Deposits salvaged items from `report` into `inventory` (stopping on full/unknown errors).
    pub fn collect_salvage_into(
        report: &CollapseReport,
        inventory: &mut Inventory,
        catalog: &ItemCatalog,
    ) -> Result<(), BuildingSurvivalError> {
        for stack in &report.total_salvage {
            inventory.add_item(&stack.item_id, stack.quantity, catalog)?;
        }
        Ok(())
    }

    /// Incrementally propagates stability improvements after inserting or upgrading a piece
    /// via a 26-bucket Dial's sweep over maintained dense adjacency (O(affected), zero heap alloc).
    fn propagate_stability_from_dense(&mut self, start_idx: u32) {
        let min_stability = self.config.min_stability;
        let start_usize = start_idx as usize;
        let start_stab = self.cache.nodes[start_usize].stability;
        if start_stab < min_stability {
            return;
        }

        // Fast-path for leaves and non-reinforcing placements (95%+ of place_piece calls).
        let start_out = self.cache.outgoing[start_usize];
        let mut any_improved = false;
        for &dep_u32 in start_out.as_slice() {
            let dep_node = self.cache.nodes[dep_u32 as usize];
            if !dep_node.is_grounded {
                let next = (start_stab - dep_node.material.stability_loss()).max(0.0);
                if next > dep_node.stability {
                    any_improved = true;
                    break;
                }
            }
        }
        if !any_improved {
            return;
        }

        let start_bucket = stability_bucket(start_stab);
        for b in 0..=start_bucket {
            self.cache.buckets[b].clear();
        }
        let (done_gen, _) = self.cache.reserve_two_gens();
        self.cache.buckets[start_bucket].push(start_idx);

        for b in (0..=start_bucket).rev() {
            while let Some(u_u32) = self.cache.buckets[b].pop() {
                let u = u_u32 as usize;
                if self.cache.seen_gen[u] == done_gen {
                    continue;
                }
                self.cache.seen_gen[u] = done_gen;
                let stab = self.cache.nodes[u].stability;
                if stab < min_stability {
                    continue;
                }
                let out = self.cache.outgoing[u];
                for &dep_u32 in out.as_slice() {
                    let dep = dep_u32 as usize;
                    let dep_node = &mut self.cache.nodes[dep];
                    if dep_node.is_grounded {
                        continue;
                    }
                    let next = (stab - dep_node.material.stability_loss()).max(0.0);
                    if next > dep_node.stability {
                        dep_node.stability = next;
                        let pid = dep_node.piece_id;
                        if let Some(piece) = self.pieces.get_mut(&pid) {
                            piece.stability = next;
                        }
                        if next >= min_stability {
                            self.cache.buckets[stability_bucket(next)].push(dep_u32);
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn solve_stability_map(&self) -> BTreeMap<u64, f64> {
        let min_stability = self.config.min_stability;
        if self.is_topology_synced() {
            return self.cache.solve_full_readonly(min_stability);
        }
        let mut temp = StabilityCache::default();
        temp.rebuild_from_pieces(&self.pieces);
        temp.solve_full_readonly(min_stability)
    }

    #[inline]
    fn emit_floor(f: &mut impl FnMut(SnapSlot), x: Option<i32>, y: Option<i32>, z: Option<i32>) {
        if let (Some(x), Some(y), Some(z)) = (x, y, z) {
            f(SnapSlot::Floor(GridCoord::new(x, y, z)));
        }
    }

    #[inline]
    fn emit_roof(f: &mut impl FnMut(SnapSlot), x: Option<i32>, y: Option<i32>, z: Option<i32>) {
        if let (Some(x), Some(y), Some(z)) = (x, y, z) {
            f(SnapSlot::Roof(GridCoord::new(x, y, z)));
        }
    }

    #[inline]
    fn emit_wall(
        f: &mut impl FnMut(SnapSlot),
        x: Option<i32>,
        y: Option<i32>,
        z: Option<i32>,
        axis: EdgeAxis,
    ) {
        if let (Some(x), Some(y), Some(z)) = (x, y, z) {
            f(SnapSlot::Wall { x, y, z, axis });
        }
    }

    #[inline]
    fn emit_corner(f: &mut impl FnMut(SnapSlot), x: Option<i32>, y: Option<i32>, z: Option<i32>) {
        if let (Some(x), Some(y), Some(z)) = (x, y, z) {
            f(SnapSlot::CornerPillar { x, y, z });
        }
    }

    /// Enumerates every lattice [`SnapSlot`] that a piece at `(slot, kind)` can structurally support
    /// (exact O(1) bijective companion to [`Self::can_support`]).
    fn for_each_supported_slot(slot: SnapSlot, kind: BuildPieceKind, mut f: impl FnMut(SnapSlot)) {
        match slot {
            SnapSlot::Floor(sc) => {
                let (x, y, z) = (sc.x, sc.y, sc.z);
                Self::emit_floor(&mut f, x.checked_add(1), Some(y), Some(z));
                Self::emit_floor(&mut f, x.checked_sub(1), Some(y), Some(z));
                Self::emit_floor(&mut f, Some(x), Some(y), z.checked_add(1));
                Self::emit_floor(&mut f, Some(x), Some(y), z.checked_sub(1));
                Self::emit_wall(&mut f, Some(x), Some(y), Some(z), EdgeAxis::AlongX);
                Self::emit_wall(&mut f, Some(x), Some(y), z.checked_add(1), EdgeAxis::AlongX);
                Self::emit_wall(&mut f, Some(x), Some(y), Some(z), EdgeAxis::AlongZ);
                Self::emit_wall(&mut f, x.checked_add(1), Some(y), Some(z), EdgeAxis::AlongZ);
                Self::emit_corner(&mut f, Some(x), Some(y), Some(z));
                Self::emit_corner(&mut f, x.checked_add(1), Some(y), Some(z));
                Self::emit_corner(&mut f, Some(x), Some(y), z.checked_add(1));
                Self::emit_corner(&mut f, x.checked_add(1), Some(y), z.checked_add(1));
                f(SnapSlot::CenterPillar(sc));
                f(SnapSlot::Interior(sc));
                f(SnapSlot::Roof(sc));
            }
            SnapSlot::Wall { x, y, z, axis } => {
                let yp1 = y.checked_add(1);
                Self::emit_wall(&mut f, Some(x), yp1, Some(z), axis);
                match axis {
                    EdgeAxis::AlongX => {
                        let xp1 = x.checked_add(1);
                        Self::emit_wall(&mut f, x.checked_sub(1), Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, Some(x), Some(y), Some(z), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, Some(x), Some(y), z.checked_sub(1), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, xp1, Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, xp1, Some(y), Some(z), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, xp1, Some(y), z.checked_sub(1), EdgeAxis::AlongZ);
                        Self::emit_floor(&mut f, Some(x), yp1, Some(z));
                        Self::emit_floor(&mut f, Some(x), yp1, z.checked_sub(1));
                        Self::emit_roof(&mut f, Some(x), yp1, Some(z));
                        Self::emit_roof(&mut f, Some(x), yp1, z.checked_sub(1));
                        Self::emit_corner(&mut f, Some(x), Some(y), Some(z));
                        Self::emit_corner(&mut f, Some(x), yp1, Some(z));
                        Self::emit_corner(&mut f, xp1, Some(y), Some(z));
                        Self::emit_corner(&mut f, xp1, yp1, Some(z));
                    }
                    EdgeAxis::AlongZ => {
                        let zp1 = z.checked_add(1);
                        Self::emit_wall(&mut f, Some(x), Some(y), z.checked_sub(1), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, Some(x), Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, x.checked_sub(1), Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, Some(x), Some(y), zp1, EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, Some(x), Some(y), zp1, EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, x.checked_sub(1), Some(y), zp1, EdgeAxis::AlongX);
                        Self::emit_floor(&mut f, Some(x), yp1, Some(z));
                        Self::emit_floor(&mut f, x.checked_sub(1), yp1, Some(z));
                        Self::emit_roof(&mut f, Some(x), yp1, Some(z));
                        Self::emit_roof(&mut f, x.checked_sub(1), yp1, Some(z));
                        Self::emit_corner(&mut f, Some(x), Some(y), Some(z));
                        Self::emit_corner(&mut f, Some(x), yp1, Some(z));
                        Self::emit_corner(&mut f, Some(x), Some(y), zp1);
                        Self::emit_corner(&mut f, Some(x), yp1, zp1);
                    }
                }
            }
            SnapSlot::CornerPillar { x, y, z } => {
                let yp1 = y.checked_add(1);
                let xm1 = x.checked_sub(1);
                let zm1 = z.checked_sub(1);
                Self::emit_corner(&mut f, Some(x), yp1, Some(z));
                for cx in [Some(x), xm1] {
                    for cz in [Some(z), zm1] {
                        Self::emit_floor(&mut f, cx, yp1, cz);
                        Self::emit_roof(&mut f, cx, yp1, cz);
                    }
                }
                for ly in [Some(y), yp1] {
                    Self::emit_wall(&mut f, Some(x), ly, Some(z), EdgeAxis::AlongX);
                    Self::emit_wall(&mut f, xm1, ly, Some(z), EdgeAxis::AlongX);
                    Self::emit_wall(&mut f, Some(x), ly, Some(z), EdgeAxis::AlongZ);
                    Self::emit_wall(&mut f, Some(x), ly, zm1, EdgeAxis::AlongZ);
                }
            }
            SnapSlot::CenterPillar(sc) | SnapSlot::Interior(sc) => {
                if let Some(yp1) = sc.y.checked_add(1) {
                    let above = GridCoord::new(sc.x, yp1, sc.z);
                    f(SnapSlot::Floor(above));
                    f(SnapSlot::Roof(above));
                    if matches!(slot, SnapSlot::CenterPillar(_)) && kind == BuildPieceKind::Pillar {
                        f(SnapSlot::CenterPillar(above));
                    } else if matches!(slot, SnapSlot::Interior(_)) && kind == BuildPieceKind::Stairs
                    {
                        f(SnapSlot::Interior(above));
                    }
                }
            }
            SnapSlot::Roof(sc) => {
                for ly in [Some(sc.y), sc.y.checked_add(1)] {
                    Self::emit_roof(&mut f, sc.x.checked_add(1), ly, Some(sc.z));
                    Self::emit_roof(&mut f, sc.x.checked_sub(1), ly, Some(sc.z));
                    Self::emit_roof(&mut f, Some(sc.x), ly, sc.z.checked_add(1));
                    Self::emit_roof(&mut f, Some(sc.x), ly, sc.z.checked_sub(1));
                }
            }
        }
    }

    /// Enumerates every lattice [`SnapSlot`] that could structurally support a piece at
    /// `(slot, kind)` (exact O(1) inverse of [`Self::for_each_supported_slot`]).
    fn for_each_supporter_slot(slot: SnapSlot, kind: BuildPieceKind, mut f: impl FnMut(SnapSlot)) {
        match slot {
            SnapSlot::Floor(dc) => {
                let (x, y, z) = (dc.x, dc.y, dc.z);
                if kind == BuildPieceKind::FloorCeiling {
                    Self::emit_floor(&mut f, x.checked_add(1), Some(y), Some(z));
                    Self::emit_floor(&mut f, x.checked_sub(1), Some(y), Some(z));
                    Self::emit_floor(&mut f, Some(x), Some(y), z.checked_add(1));
                    Self::emit_floor(&mut f, Some(x), Some(y), z.checked_sub(1));
                }
                let ym1 = y.checked_sub(1);
                Self::emit_wall(&mut f, Some(x), ym1, Some(z), EdgeAxis::AlongX);
                Self::emit_wall(&mut f, Some(x), ym1, z.checked_add(1), EdgeAxis::AlongX);
                Self::emit_wall(&mut f, Some(x), ym1, Some(z), EdgeAxis::AlongZ);
                Self::emit_wall(&mut f, x.checked_add(1), ym1, Some(z), EdgeAxis::AlongZ);
                Self::emit_corner(&mut f, Some(x), ym1, Some(z));
                Self::emit_corner(&mut f, x.checked_add(1), ym1, Some(z));
                Self::emit_corner(&mut f, Some(x), ym1, z.checked_add(1));
                Self::emit_corner(&mut f, x.checked_add(1), ym1, z.checked_add(1));
                if let Some(ym1) = ym1 {
                    let below = GridCoord::new(x, ym1, z);
                    f(SnapSlot::CenterPillar(below));
                    f(SnapSlot::Interior(below));
                }
            }
            SnapSlot::Wall { x, y, z, axis } => {
                let ym1 = y.checked_sub(1);
                Self::emit_wall(&mut f, Some(x), ym1, Some(z), axis);
                match axis {
                    EdgeAxis::AlongX => {
                        let xp1 = x.checked_add(1);
                        Self::emit_floor(&mut f, Some(x), Some(y), Some(z));
                        Self::emit_floor(&mut f, Some(x), Some(y), z.checked_sub(1));
                        Self::emit_wall(&mut f, x.checked_sub(1), Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, Some(x), Some(y), Some(z), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, Some(x), Some(y), z.checked_sub(1), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, xp1, Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, xp1, Some(y), Some(z), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, xp1, Some(y), z.checked_sub(1), EdgeAxis::AlongZ);
                        Self::emit_corner(&mut f, Some(x), Some(y), Some(z));
                        Self::emit_corner(&mut f, Some(x), ym1, Some(z));
                        Self::emit_corner(&mut f, xp1, Some(y), Some(z));
                        Self::emit_corner(&mut f, xp1, ym1, Some(z));
                    }
                    EdgeAxis::AlongZ => {
                        let zp1 = z.checked_add(1);
                        Self::emit_floor(&mut f, Some(x), Some(y), Some(z));
                        Self::emit_floor(&mut f, x.checked_sub(1), Some(y), Some(z));
                        Self::emit_wall(&mut f, Some(x), Some(y), z.checked_sub(1), EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, Some(x), Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, x.checked_sub(1), Some(y), Some(z), EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, Some(x), Some(y), zp1, EdgeAxis::AlongZ);
                        Self::emit_wall(&mut f, Some(x), Some(y), zp1, EdgeAxis::AlongX);
                        Self::emit_wall(&mut f, x.checked_sub(1), Some(y), zp1, EdgeAxis::AlongX);
                        Self::emit_corner(&mut f, Some(x), Some(y), Some(z));
                        Self::emit_corner(&mut f, Some(x), ym1, Some(z));
                        Self::emit_corner(&mut f, Some(x), Some(y), zp1);
                        Self::emit_corner(&mut f, Some(x), ym1, zp1);
                    }
                }
            }
            SnapSlot::CornerPillar { x, y, z } => {
                let ym1 = y.checked_sub(1);
                let xm1 = x.checked_sub(1);
                let zm1 = z.checked_sub(1);
                Self::emit_corner(&mut f, Some(x), ym1, Some(z));
                for cx in [Some(x), xm1] {
                    for cz in [Some(z), zm1] {
                        Self::emit_floor(&mut f, cx, Some(y), cz);
                    }
                }
                for ly in [Some(y), ym1] {
                    Self::emit_wall(&mut f, Some(x), ly, Some(z), EdgeAxis::AlongX);
                    Self::emit_wall(&mut f, xm1, ly, Some(z), EdgeAxis::AlongX);
                    Self::emit_wall(&mut f, Some(x), ly, Some(z), EdgeAxis::AlongZ);
                    Self::emit_wall(&mut f, Some(x), ly, zm1, EdgeAxis::AlongZ);
                }
            }
            SnapSlot::CenterPillar(dc) => {
                f(SnapSlot::Floor(dc));
                if let Some(ym1) = dc.y.checked_sub(1) {
                    f(SnapSlot::CenterPillar(GridCoord::new(dc.x, ym1, dc.z)));
                }
            }
            SnapSlot::Interior(dc) => {
                f(SnapSlot::Floor(dc));
                if let Some(ym1) = dc.y.checked_sub(1) {
                    f(SnapSlot::Interior(GridCoord::new(dc.x, ym1, dc.z)));
                }
            }
            SnapSlot::Roof(dc) => {
                let (x, y, z) = (dc.x, dc.y, dc.z);
                f(SnapSlot::Floor(dc));
                let ym1 = y.checked_sub(1);
                Self::emit_wall(&mut f, Some(x), ym1, Some(z), EdgeAxis::AlongX);
                Self::emit_wall(&mut f, Some(x), ym1, z.checked_add(1), EdgeAxis::AlongX);
                Self::emit_wall(&mut f, Some(x), ym1, Some(z), EdgeAxis::AlongZ);
                Self::emit_wall(&mut f, x.checked_add(1), ym1, Some(z), EdgeAxis::AlongZ);
                Self::emit_corner(&mut f, Some(x), ym1, Some(z));
                Self::emit_corner(&mut f, x.checked_add(1), ym1, Some(z));
                Self::emit_corner(&mut f, Some(x), ym1, z.checked_add(1));
                Self::emit_corner(&mut f, x.checked_add(1), ym1, z.checked_add(1));
                if let Some(ym1) = ym1 {
                    let below = GridCoord::new(x, ym1, z);
                    f(SnapSlot::CenterPillar(below));
                    f(SnapSlot::Interior(below));
                }
                for ly in [Some(y), ym1] {
                    Self::emit_roof(&mut f, x.checked_add(1), ly, Some(z));
                    Self::emit_roof(&mut f, x.checked_sub(1), ly, Some(z));
                    Self::emit_roof(&mut f, Some(x), ly, z.checked_add(1));
                    Self::emit_roof(&mut f, Some(x), ly, z.checked_sub(1));
                }
            }
        }
    }

    fn aggregate_salvage(collapsed: &[CollapsedPiece]) -> Vec<ItemStack> {
        let mut totals: BTreeMap<String, u32> = BTreeMap::new();
        for c in collapsed {
            for s in &c.salvage {
                let entry = totals.entry(s.item_id.clone()).or_insert(0);
                *entry = entry.saturating_add(s.quantity);
            }
        }
        totals
            .into_iter()
            .map(|(item_id, quantity)| ItemStack { item_id, quantity })
            .collect()
    }

    const fn slot_level(slot: SnapSlot) -> i32 {
        match slot {
            SnapSlot::Floor(c)
            | SnapSlot::CenterPillar(c)
            | SnapSlot::Interior(c)
            | SnapSlot::Roof(c) => c.y,
            SnapSlot::Wall { y, .. } | SnapSlot::CornerPillar { y, .. } => y,
        }
    }

    fn wall_touches_cell(wx: i32, wy: i32, wz: i32, axis: EdgeAxis, cell: GridCoord) -> bool {
        if wy != cell.y {
            return false;
        }
        let (wx, wz, cx, cz) = (
            i64::from(wx),
            i64::from(wz),
            i64::from(cell.x),
            i64::from(cell.z),
        );
        match axis {
            EdgeAxis::AlongX => wx == cx && (wz == cz || wz == cz + 1),
            EdgeAxis::AlongZ => wz == cz && (wx == cx || wx == cx + 1),
        }
    }

    const fn wall_endpoints(wx: i32, wz: i32, axis: EdgeAxis) -> [(i64, i64); 2] {
        let (wx, wz) = (wx as i64, wz as i64);
        match axis {
            EdgeAxis::AlongX => [(wx, wz), (wx + 1, wz)],
            EdgeAxis::AlongZ => [(wx, wz), (wx, wz + 1)],
        }
    }

    fn corner_touches_cell(px: i32, py: i32, pz: i32, cell: GridCoord) -> bool {
        let (px, pz, cx, cz) = (
            i64::from(px),
            i64::from(pz),
            i64::from(cell.x),
            i64::from(cell.z),
        );
        py == cell.y && (px == cx || px == cx + 1) && (pz == cz || pz == cz + 1)
    }

    /// Structural support predicate: support flows upward (`y -> y + 1`) and horizontally
    /// (`y -> y`) across snapped sockets, never downward onto an unsupported lower level.
    #[cfg(test)]
    fn can_support(supporter: &BuildPiece, dependent: &BuildPiece) -> bool {
        Self::can_support_meta(supporter.slot, supporter.kind, dependent.slot, dependent.kind)
    }

    fn can_support_meta(
        sup_slot: SnapSlot,
        sup_kind: BuildPieceKind,
        dep_slot: SnapSlot,
        dep_kind: BuildPieceKind,
    ) -> bool {
        match sup_slot {
            SnapSlot::Floor(sc) => match dep_slot {
                SnapSlot::Floor(dc) => {
                    dep_kind == BuildPieceKind::FloorCeiling
                        && dc.y == sc.y
                        && (i64::from(sc.x) - i64::from(dc.x)).abs()
                            + (i64::from(sc.z) - i64::from(dc.z)).abs()
                            == 1
                }
                SnapSlot::Wall { x, y, z, axis } => Self::wall_touches_cell(x, y, z, axis, sc),
                SnapSlot::CornerPillar { x, y, z } => Self::corner_touches_cell(x, y, z, sc),
                SnapSlot::CenterPillar(dc) | SnapSlot::Interior(dc) | SnapSlot::Roof(dc) => {
                    dc == sc
                }
            },
            SnapSlot::Wall {
                x: sx,
                y: sy,
                z: sz,
                axis: sa,
            } => {
                let s_ends = Self::wall_endpoints(sx, sz, sa);
                let sy1 = sy.checked_add(1);
                match dep_slot {
                    SnapSlot::Wall {
                        x: dx,
                        y: dy,
                        z: dz,
                        axis: da,
                    } => {
                        if sy1 == Some(dy) && dx == sx && dz == sz && da == sa {
                            return true;
                        }
                        if dy == sy {
                            let d_ends = Self::wall_endpoints(dx, dz, da);
                            return s_ends.iter().any(|p| d_ends.contains(p));
                        }
                        false
                    }
                    SnapSlot::Floor(dc) | SnapSlot::Roof(dc) => {
                        sy1.is_some_and(|y1| Self::wall_touches_cell(sx, y1, sz, sa, dc))
                    }
                    SnapSlot::CornerPillar { x, y, z } => {
                        (y == sy || sy1 == Some(y))
                            && s_ends.contains(&(i64::from(x), i64::from(z)))
                    }
                    SnapSlot::CenterPillar(_) | SnapSlot::Interior(_) => false,
                }
            }
            SnapSlot::CornerPillar {
                x: px,
                y: py,
                z: pz,
            } => {
                let py1 = py.checked_add(1);
                match dep_slot {
                    SnapSlot::CornerPillar { x, y, z } => x == px && z == pz && py1 == Some(y),
                    SnapSlot::Floor(dc) | SnapSlot::Roof(dc) => {
                        py1.is_some_and(|y1| Self::corner_touches_cell(px, y1, pz, dc))
                    }
                    SnapSlot::Wall { x, y, z, axis } => {
                        (y == py || py1 == Some(y))
                            && Self::wall_endpoints(x, z, axis)
                                .contains(&(i64::from(px), i64::from(pz)))
                    }
                    SnapSlot::CenterPillar(_) | SnapSlot::Interior(_) => false,
                }
            }
            SnapSlot::CenterPillar(sc) | SnapSlot::Interior(sc) => {
                let sy1 = sc.y.checked_add(1);
                match dep_slot {
                    SnapSlot::Floor(dc) | SnapSlot::Roof(dc) => {
                        dc.x == sc.x && dc.z == sc.z && sy1 == Some(dc.y)
                    }
                    SnapSlot::CenterPillar(dc) if sup_kind == BuildPieceKind::Pillar => {
                        dc.x == sc.x && dc.z == sc.z && sy1 == Some(dc.y)
                    }
                    SnapSlot::Interior(dc) if sup_kind == BuildPieceKind::Stairs => {
                        dc.x == sc.x && dc.z == sc.z && sy1 == Some(dc.y)
                    }
                    _ => false,
                }
            }
            SnapSlot::Roof(sc) => match dep_slot {
                SnapSlot::Roof(dc) => {
                    (dc.y == sc.y || sc.y.checked_add(1) == Some(dc.y))
                        && (i64::from(sc.x) - i64::from(dc.x)).abs()
                            + (i64::from(sc.z) - i64::from(dc.z)).abs()
                            == 1
                }
                _ => false,
            },
        }
    }
}

// ============================================================================
// 2. Survival Homeostasis, Weather Exposure, Farming & Perishables
// ============================================================================

/// Weather archetypes matching Hyper's `WeatherManager` transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WeatherKind {
    Clear,
    PartlyCloudy,
    Cloudy,
    Overcast,
    Foggy,
    LightRain,
    Rainy,
    Blizzard,
    HailStorm,
    SandStorm,
}

impl WeatherKind {
    /// Default precipitation intensity (`0.0..=1.0`) for this weather kind.
    #[must_use]
    pub const fn default_precipitation(self) -> f64 {
        match self {
            Self::Clear | Self::PartlyCloudy | Self::Cloudy | Self::Overcast | Self::SandStorm => {
                0.0
            }
            Self::Foggy => 0.08,
            Self::LightRain => 0.35,
            Self::Rainy => 0.75,
            Self::Blizzard => 0.55,
            Self::HailStorm => 0.85,
        }
    }
}

/// Instantaneous environmental exposure sample experienced by an actor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatherExposure {
    pub weather: WeatherKind,
    pub ambient_temp_c: f64,
    pub wind_speed_mps: f64,
    /// Precipitation intensity in `0.0..=1.0`.
    pub rain_intensity: f64,
    /// Solar irradiance in `0.0..=1.0`.
    pub sunlight: f64,
    /// Shelter coverage in `0.0..=1.0` (`0.0` = open outdoors, `1.0` = enclosed roofed shelter).
    pub shelter_factor: f64,
    pub submerged_in_water: bool,
}

impl Default for WeatherExposure {
    fn default() -> Self {
        Self {
            weather: WeatherKind::Clear,
            ambient_temp_c: 21.0,
            wind_speed_mps: 2.0,
            rain_intensity: 0.0,
            sunlight: 0.8,
            shelter_factor: 0.0,
            submerged_in_water: false,
        }
    }
}

impl WeatherExposure {
    /// Builds an exposure sample using `weather`'s default precipitation intensity.
    #[must_use]
    pub fn from_weather(
        weather: WeatherKind,
        ambient_temp_c: f64,
        wind_speed_mps: f64,
        sunlight: f64,
        shelter_factor: f64,
    ) -> Self {
        Self {
            weather,
            ambient_temp_c,
            wind_speed_mps: wind_speed_mps.max(0.0),
            rain_intensity: weather.default_precipitation(),
            sunlight: sunlight.clamp(0.0, 1.0),
            shelter_factor: shelter_factor.clamp(0.0, 1.0),
            submerged_in_water: false,
        }
    }
}

/// World-space heat source such as a campfire, brazier, or smelter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatSource {
    pub id: String,
    pub position: [f64; 3],
    /// Peak ambient warmth contribution (°C) at zero distance.
    pub heat_output_c: f64,
    /// Falloff radius in meters.
    pub radius: f64,
    /// Additional wetness evaporation rate (`%/s`) at zero distance.
    pub drying_bonus: f64,
    pub is_lit: bool,
}

impl HeatSource {
    /// Standard survival campfire emitting `+42°C` peak warmth and strong drying within `6.0m`.
    #[must_use]
    pub fn campfire(id: impl Into<String>, position: [f64; 3]) -> Self {
        Self {
            id: id.into(),
            position,
            heat_output_c: 42.0,
            radius: 6.0,
            drying_bonus: 3.5,
            is_lit: true,
        }
    }

    fn attenuation_at(&self, target: [f64; 3]) -> f64 {
        if !self.is_lit || self.radius <= 0.0 {
            return 0.0;
        }
        let dx = target[0] - self.position[0];
        let dy = target[1] - self.position[1];
        let dz = target[2] - self.position[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist >= self.radius {
            return 0.0;
        }
        let lin = 1.0 - dist / self.radius;
        lin * lin
    }
}

/// Thermal insulation and weatherproofing ratings for equipped clothing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClothingInsulation {
    /// Reduces cold gradient toward neutral (`0.0..=0.95`).
    pub cold_insulation: f64,
    /// Reduces rain wetness accumulation (`0.0..=1.0`).
    pub waterproof: f64,
    /// Reduces overheating trapped by heavy gear (`0.0..=1.0`).
    pub heat_breathability: f64,
}

impl Default for ClothingInsulation {
    fn default() -> Self {
        Self::light_cloth()
    }
}

impl ClothingInsulation {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            cold_insulation: 0.0,
            waterproof: 0.0,
            heat_breathability: 1.0,
        }
    }

    #[must_use]
    pub const fn light_cloth() -> Self {
        Self {
            cold_insulation: 0.20,
            waterproof: 0.10,
            heat_breathability: 0.90,
        }
    }

    #[must_use]
    pub const fn winter_fur() -> Self {
        Self {
            cold_insulation: 0.75,
            waterproof: 0.45,
            heat_breathability: 0.25,
        }
    }

    #[must_use]
    pub const fn rain_slicker() -> Self {
        Self {
            cold_insulation: 0.35,
            waterproof: 0.90,
            heat_breathability: 0.50,
        }
    }
}

/// Core body thermal status classification derived from `core_temp_c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ThermalState {
    SevereHypothermia,
    Hypothermia,
    Chilled,
    Normal,
    Overheated,
    Hyperthermia,
}

/// Tunable rates and thresholds for [`SurvivalVitals`] simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurvivalConfig {
    pub hunger_per_second: f64,
    pub thirst_per_second: f64,
    pub fatigue_per_second: f64,
    pub rain_wetness_per_second: f64,
    pub base_drying_per_second: f64,
    pub thermal_rate_per_second: f64,
}

impl Default for SurvivalConfig {
    fn default() -> Self {
        Self {
            hunger_per_second: 0.03,
            thirst_per_second: 0.045,
            fatigue_per_second: 0.025,
            rain_wetness_per_second: 1.5,
            base_drying_per_second: 0.4,
            thermal_rate_per_second: 0.014,
        }
    }
}

/// Coupled survival homeostasis component tracking hunger, thirst, fatigue, wetness,
/// and thermoregulated core body temperature (`core_temp_c`).
///
/// `hunger`, `thirst`, `fatigue`, and `wetness` use a unified `0.0..=100.0` burden scale
/// (`0.0` = satiated/hydrated/rested/dry, `100.0` = starving/dehydrated/exhausted/soaked).
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurvivalVitals {
    pub health: f64,
    pub max_health: f64,
    pub hunger: f64,
    pub thirst: f64,
    pub fatigue: f64,
    pub wetness: f64,
    pub core_temp_c: f64,
    pub perceived_temp_c: f64,
    pub position: [f64; 3],
    pub config: SurvivalConfig,
}

impl Default for SurvivalVitals {
    fn default() -> Self {
        Self::new([0.0, 0.0, 0.0])
    }
}

impl SurvivalVitals {
    /// Creates healthy baseline vitals (`37.0°C`, `100.0` health, `0.0` deficits).
    #[must_use]
    pub fn new(position: [f64; 3]) -> Self {
        Self {
            health: 100.0,
            max_health: 100.0,
            hunger: 0.0,
            thirst: 0.0,
            fatigue: 0.0,
            wetness: 0.0,
            core_temp_c: 37.0,
            perceived_temp_c: 21.0,
            position,
            config: SurvivalConfig::default(),
        }
    }

    /// Reserve-style satiety (`100.0 - hunger`), matching Hyper's `Food` attribute.
    #[must_use]
    pub fn satiety(&self) -> f64 {
        (100.0 - self.hunger).clamp(0.0, 100.0)
    }

    /// Reserve-style hydration (`100.0 - thirst`), matching Hyper's `Hydration` attribute.
    #[must_use]
    pub fn hydration(&self) -> f64 {
        (100.0 - self.thirst).clamp(0.0, 100.0)
    }

    /// Reserve-style energy/restedness (`100.0 - fatigue`), matching Hyper's `Energy` attribute.
    #[must_use]
    pub fn energy(&self) -> f64 {
        (100.0 - self.fatigue).clamp(0.0, 100.0)
    }

    /// Evaluates current [`ThermalState`] from `core_temp_c`.
    #[must_use]
    pub fn thermal_state(&self) -> ThermalState {
        if self.core_temp_c < 32.0 {
            ThermalState::SevereHypothermia
        } else if self.core_temp_c < 35.0 {
            ThermalState::Hypothermia
        } else if self.core_temp_c < 36.2 {
            ThermalState::Chilled
        } else if self.core_temp_c <= 37.8 {
            ThermalState::Normal
        } else if self.core_temp_c <= 39.0 {
            ThermalState::Overheated
        } else {
            ThermalState::Hyperthermia
        }
    }

    /// Returns `true` if `core_temp_c` is below the hypothermia threshold (`< 35.0°C`).
    #[must_use]
    pub fn is_hypothermic(&self) -> bool {
        self.core_temp_c < 35.0
    }

    /// Returns `true` if `core_temp_c` is above the hyperthermia threshold (`> 39.0°C`).
    #[must_use]
    pub fn is_hyperthermic(&self) -> bool {
        self.core_temp_c > 39.0
    }

    /// Computes a deterministic 64-bit FNV-1a digest over survival vitals state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("SurvivalVitals");
        h.write_f64(self.health);
        h.write_f64(self.max_health);
        h.write_f64(self.hunger);
        h.write_f64(self.thirst);
        h.write_f64(self.fatigue);
        h.write_f64(self.wetness);
        h.write_f64(self.core_temp_c);
        h.write_f64(self.perceived_temp_c);
        for coord in self.position {
            h.write_f64(coord);
        }
        h.finish()
    }

    /// Reduces hunger (and optionally thirst for juicy foods/soups).
    pub fn consume_food(&mut self, nutrition: f64, hydration: f64) {
        self.hunger = (self.hunger - nutrition.max(0.0)).clamp(0.0, 100.0);
        self.thirst = (self.thirst - hydration.max(0.0)).clamp(0.0, 100.0);
    }

    /// Reduces thirst (and applies a mild cooling nudge for cool water).
    pub fn drink_water(&mut self, hydration: f64) {
        self.thirst = (self.thirst - hydration.max(0.0)).clamp(0.0, 100.0);
    }

    /// Reduces fatigue through rest or sleep.
    pub fn rest(&mut self, recovery: f64) {
        self.fatigue = (self.fatigue - recovery.max(0.0)).clamp(0.0, 100.0);
    }

    /// Advances coupled survival vitals and thermoregulation over `dt_seconds`.
    ///
    /// Substeps intervals larger than `1.0s` so rapid wetness drying near heat sources couples
    /// smoothly into body temperature recovery.
    pub fn tick(
        &mut self,
        dt_seconds: f64,
        exposure: &WeatherExposure,
        clothing: &ClothingInsulation,
        heat_sources: &[HeatSource],
    ) {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return;
        }
        let steps = (dt_seconds.ceil() as usize).clamp(1, 3600);
        let step_dt = dt_seconds / (steps as f64);
        for _ in 0..steps {
            self.step_once(step_dt, exposure, clothing, heat_sources);
        }
    }

    fn step_once(
        &mut self,
        dt: f64,
        exposure: &WeatherExposure,
        clothing: &ClothingInsulation,
        heat_sources: &[HeatSource],
    ) {
        let shelter = exposure.shelter_factor.clamp(0.0, 1.0);
        let rain_exposed = exposure.rain_intensity.clamp(0.0, 1.0) * (1.0 - shelter);
        let effective_wind = exposure.wind_speed_mps.max(0.0) * (1.0 - shelter);

        let mut fire_warmth = 0.0;
        let mut fire_drying = 0.0;
        for src in heat_sources {
            let att = src.attenuation_at(self.position);
            if att > 0.0 {
                fire_warmth += src.heat_output_c * att;
                fire_drying += src.drying_bonus * att;
            }
        }

        // 1. Wetness accumulation vs drying.
        if exposure.submerged_in_water {
            self.wetness = (self.wetness + 40.0 * dt).clamp(0.0, 100.0);
        } else {
            let waterproof = clothing.waterproof.clamp(0.0, 1.0);
            let wet_gain =
                rain_exposed * (1.0 - waterproof) * self.config.rain_wetness_per_second * dt;
            let ambient_dry_factor = ((exposure.ambient_temp_c - 10.0) * 0.03).max(0.0);
            let dry_rate = (self.config.base_drying_per_second + ambient_dry_factor + fire_drying)
                * (1.0 - rain_exposed);
            self.wetness = (self.wetness + wet_gain - dry_rate * dt).clamp(0.0, 100.0);
        }

        // 2. Perceived temperature: ambient + sun + campfire - wind chill - wetness penalty + insulation.
        let wind_chill_c = if exposure.ambient_temp_c < 22.0 {
            effective_wind * 0.65
        } else {
            effective_wind * 0.15
        };
        let wet_fraction = self.wetness / 100.0;
        let wetness_penalty_c = wet_fraction * (12.0 + effective_wind * 0.50);
        let solar_warmth_c = exposure.sunlight.clamp(0.0, 1.0) * 4.0 * (1.0 - shelter);

        let raw_env_c = exposure.ambient_temp_c + solar_warmth_c + fire_warmth
            - wind_chill_c
            - wetness_penalty_c;

        let effective_insulation =
            clothing.cold_insulation.clamp(0.0, 0.95) * (1.0 - 0.65 * wet_fraction);
        let insulated_env_c = if raw_env_c < 22.0 {
            22.0 - (22.0 - raw_env_c) * (1.0 - effective_insulation)
        } else {
            raw_env_c + (1.0 - clothing.heat_breathability.clamp(0.0, 1.0)) * 5.0
        };
        self.perceived_temp_c = insulated_env_c;

        // 3. Coupled hunger / thirst / fatigue progression.
        let cold_shiver_effort = (18.0 - insulated_env_c).max(0.0) / 30.0;
        let heat_sweat_effort = (insulated_env_c - 28.0).max(0.0) / 20.0;

        self.hunger = (self.hunger
            + self.config.hunger_per_second * (1.0 + cold_shiver_effort * 0.8) * dt)
            .clamp(0.0, 100.0);
        self.thirst = (self.thirst
            + self.config.thirst_per_second * (1.0 + heat_sweat_effort * 1.5) * dt)
            .clamp(0.0, 100.0);
        self.fatigue = (self.fatigue
            + self.config.fatigue_per_second
                * (1.0 + (cold_shiver_effort + heat_sweat_effort) * 0.6)
                * dt)
            .clamp(0.0, 100.0);

        // 4. Thermoregulated core body temperature target.
        let metabolic_reserve =
            (1.0 - 0.45 * (self.hunger / 100.0)) * (1.0 - 0.25 * (self.fatigue / 100.0));
        let hydration_reserve = 1.0 - 0.55 * (self.thirst / 100.0);

        let target_core_c = if insulated_env_c < 18.0 {
            let cold_deficit = 18.0 - insulated_env_c;
            let metabolic_defense = 12.0 * metabolic_reserve;
            let uncompensated = (cold_deficit - metabolic_defense).max(0.0);
            (37.0 - uncompensated * 0.22).clamp(28.0, 37.0)
        } else if insulated_env_c > 28.0 {
            let heat_excess = insulated_env_c - 28.0;
            let sweat_defense = 8.0 * hydration_reserve;
            let uncompensated = (heat_excess - sweat_defense).max(0.0);
            (37.0 + uncompensated * 0.24).clamp(37.0, 42.0)
        } else {
            37.0
        };

        let alpha = 1.0 - (-self.config.thermal_rate_per_second * dt).exp();
        self.core_temp_c += (target_core_c - self.core_temp_c) * alpha;

        // 5. Coupled health drain or mild homeostasis regeneration.
        let mut drain_per_sec = 0.0;
        if self.hunger >= 99.5 {
            drain_per_sec += 0.30;
        }
        if self.thirst >= 99.5 {
            drain_per_sec += 0.45;
        }
        if self.core_temp_c < 35.0 {
            drain_per_sec += 0.25 * (35.0 - self.core_temp_c);
        } else if self.core_temp_c > 39.0 {
            drain_per_sec += 0.30 * (self.core_temp_c - 39.0);
        }

        if drain_per_sec > 0.0 {
            self.health = (self.health - drain_per_sec * dt).clamp(0.0, self.max_health);
        } else if self.hunger < 60.0
            && self.thirst < 60.0
            && matches!(self.thermal_state(), ThermalState::Normal)
        {
            self.health = (self.health + 0.05 * dt).clamp(0.0, self.max_health);
        }
    }

    /// Synchronizes survival vitals onto a `foreplay-abilities` [`AbilitySystemComponent`]
    /// (`Health`, `Food`, `Hydration`, `Energy`) and updates survival status tags.
    pub fn sync_to_asc(&self, asc: &mut AbilitySystemComponent) {
        let updates = [
            ("Health", self.health),
            ("Food", self.satiety()),
            ("Hydration", self.hydration()),
            ("Energy", self.energy()),
        ];
        for (attr, val) in updates {
            if let Some(inst) = asc.attributes.attributes.get_mut(attr) {
                inst.base = val.clamp(inst.min, inst.max);
            }
        }
        asc.recalculate_attributes();

        let survival_root = GameplayTag::new("State.Survival");
        asc.loose_tags.remove_matching(&survival_root);
        match self.thermal_state() {
            ThermalState::SevereHypothermia | ThermalState::Hypothermia => {
                asc.loose_tags
                    .insert(GameplayTag::new("State.Survival.Hypothermia"));
            }
            ThermalState::Hyperthermia => {
                asc.loose_tags
                    .insert(GameplayTag::new("State.Survival.Hyperthermia"));
            }
            _ => {}
        }
        if self.wetness >= 50.0 {
            asc.loose_tags
                .insert(GameplayTag::new("State.Survival.Wet"));
        }
        if self.hunger >= 85.0 {
            asc.loose_tags
                .insert(GameplayTag::new("State.Survival.Starving"));
        }
        if self.thirst >= 85.0 {
            asc.loose_tags
                .insert(GameplayTag::new("State.Survival.Dehydrated"));
        }
    }
}

/// Growth lifecycle stage of a [`CropPlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CropStage {
    Empty,
    Seed,
    Sprout,
    Mature,
    Harvestable,
    Withered,
}

/// Static botanical definition for a farmable crop (`DT_Farmables`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropSpec {
    pub id: String,
    pub seed_item_id: String,
    pub harvest_item_id: String,
    pub base_yield: u32,
    pub max_bonus_yield: u32,
    pub growth_duration_seconds: f64,
    pub min_hydration: f64,
    pub optimal_hydration: f64,
    pub min_sunlight: f64,
    pub wither_dry_seconds: f64,
    pub harvest_window_seconds: f64,
    pub regrows_after_harvest: bool,
}

impl CropSpec {
    /// Creates a standard balanced crop spec with sensible irrigation/sunlight parameters.
    #[must_use]
    pub fn standard(
        id: impl Into<String>,
        seed_item_id: impl Into<String>,
        harvest_item_id: impl Into<String>,
        base_yield: u32,
        growth_duration_seconds: f64,
    ) -> Self {
        Self {
            id: id.into(),
            seed_item_id: seed_item_id.into(),
            harvest_item_id: harvest_item_id.into(),
            base_yield,
            max_bonus_yield: 2,
            growth_duration_seconds: growth_duration_seconds.max(1.0),
            min_hydration: 0.20,
            optimal_hydration: 0.65,
            min_sunlight: 0.20,
            wither_dry_seconds: 120.0,
            harvest_window_seconds: 300.0,
            regrows_after_harvest: false,
        }
    }
}

/// Outcome returned from ticking a [`CropPlot`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropTickOutcome {
    pub previous_stage: CropStage,
    pub current_stage: CropStage,
    pub growth_progress: f64,
    pub soil_hydration: f64,
    pub grew_this_tick: bool,
}

/// Irrigated, sunlight-driven farming plot supporting multi-stage growth and withering.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropPlot {
    pub plot_id: String,
    pub planted_crop_id: Option<String>,
    pub stage: CropStage,
    pub growth_progress: f64,
    pub soil_hydration: f64,
    pub fertilizer_bonus: f64,
    pub dry_stress_seconds: f64,
    pub harvestable_age_seconds: f64,
    pub hydration_quality_accum: f64,
    pub growth_ticks_accum: f64,
}

impl CropPlot {
    /// Creates a fresh empty farming plot.
    #[must_use]
    pub fn new(plot_id: impl Into<String>) -> Self {
        Self {
            plot_id: plot_id.into(),
            planted_crop_id: None,
            stage: CropStage::Empty,
            growth_progress: 0.0,
            soil_hydration: 0.0,
            fertilizer_bonus: 0.0,
            dry_stress_seconds: 0.0,
            harvestable_age_seconds: 0.0,
            hydration_quality_accum: 0.0,
            growth_ticks_accum: 0.0,
        }
    }

    /// Plants a crop seed into an empty plot.
    pub fn plant(&mut self, spec: &CropSpec) -> Result<(), BuildingSurvivalError> {
        if self.stage != CropStage::Empty {
            return Err(BuildingSurvivalError::PlotNotEmpty(
                self.plot_id.clone(),
                self.stage,
            ));
        }
        self.planted_crop_id = Some(spec.id.clone());
        self.stage = CropStage::Seed;
        self.growth_progress = 0.0;
        self.dry_stress_seconds = 0.0;
        self.harvestable_age_seconds = 0.0;
        self.hydration_quality_accum = 0.0;
        self.growth_ticks_accum = 0.0;
        Ok(())
    }

    /// Waters the plot manually, raising `soil_hydration` up to `1.0`.
    pub fn water(&mut self, amount: f64) {
        if amount.is_finite() && amount > 0.0 {
            self.soil_hydration = (self.soil_hydration + amount).clamp(0.0, 1.0);
        }
    }

    /// Applies fertilizer (`0.0..=1.0`), boosting growth speed and bonus harvest yield.
    pub fn fertilize(&mut self, amount: f64) {
        if amount.is_finite() && amount > 0.0 {
            self.fertilizer_bonus = (self.fertilizer_bonus + amount).clamp(0.0, 1.0);
        }
    }

    /// Advances soil hydration, growth stage transitions, and drought/over-ripe withering.
    pub fn tick(
        &mut self,
        dt_seconds: f64,
        rain_intensity: f64,
        sunlight: f64,
        ambient_temp_c: f64,
        spec: &CropSpec,
    ) -> Result<CropTickOutcome, BuildingSurvivalError> {
        let prev = self.stage;
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Ok(CropTickOutcome {
                previous_stage: prev,
                current_stage: self.stage,
                growth_progress: self.growth_progress,
                soil_hydration: self.soil_hydration,
                grew_this_tick: false,
            });
        }

        // Rain replenishes soil moisture while sun/heat slowly evaporates it.
        let rain_gain = rain_intensity.clamp(0.0, 1.0) * 0.03 * dt_seconds;
        let evap_rate = 0.0025 * (1.0 + sunlight.clamp(0.0, 1.0) * 0.6);
        self.soil_hydration =
            (self.soil_hydration + rain_gain - evap_rate * dt_seconds).clamp(0.0, 1.0);

        if matches!(self.stage, CropStage::Empty | CropStage::Withered) {
            return Ok(CropTickOutcome {
                previous_stage: prev,
                current_stage: self.stage,
                growth_progress: self.growth_progress,
                soil_hydration: self.soil_hydration,
                grew_this_tick: false,
            });
        }

        if let Some(planted) = &self.planted_crop_id
            && planted != &spec.id
        {
            return Err(BuildingSurvivalError::CropSpecMismatch {
                plot_id: self.plot_id.clone(),
                planted: planted.clone(),
                expected: spec.id.clone(),
            });
        }

        let mut grew_this_tick = false;
        let sun = sunlight.clamp(0.0, 1.0);

        if self.stage == CropStage::Harvestable {
            self.harvestable_age_seconds += dt_seconds;
            if self.harvestable_age_seconds >= spec.harvest_window_seconds {
                self.stage = CropStage::Withered;
            }
        } else if self.soil_hydration < spec.min_hydration {
            self.dry_stress_seconds += dt_seconds;
            if self.dry_stress_seconds >= spec.wither_dry_seconds {
                self.stage = CropStage::Withered;
            }
        } else {
            self.dry_stress_seconds = (self.dry_stress_seconds - dt_seconds * 0.5).max(0.0);
            if sun >= spec.min_sunlight && ambient_temp_c > 0.0 {
                let hyd_factor = (self.soil_hydration / spec.optimal_hydration.max(0.1)).min(1.15);
                let sun_factor = sun.clamp(0.0, 1.0);
                let fert_factor = 1.0 + self.fertilizer_bonus * 0.35;
                let delta = (dt_seconds / spec.growth_duration_seconds)
                    * hyd_factor
                    * sun_factor
                    * fert_factor;
                self.growth_progress = (self.growth_progress + delta).clamp(0.0, 1.0);
                self.hydration_quality_accum += self.soil_hydration * dt_seconds;
                self.growth_ticks_accum += dt_seconds;
                grew_this_tick = delta > 0.0;

                self.stage = if self.growth_progress >= 1.0 {
                    CropStage::Harvestable
                } else if self.growth_progress >= 0.67 {
                    CropStage::Mature
                } else if self.growth_progress >= 0.33 {
                    CropStage::Sprout
                } else {
                    CropStage::Seed
                };
            }
        }

        Ok(CropTickOutcome {
            previous_stage: prev,
            current_stage: self.stage,
            growth_progress: self.growth_progress,
            soil_hydration: self.soil_hydration,
            grew_this_tick,
        })
    }

    /// Harvests a ready [`CropStage::Harvestable`] crop, yielding [`ItemStack`] output.
    pub fn harvest(&mut self, spec: &CropSpec) -> Result<ItemStack, BuildingSurvivalError> {
        if self.stage != CropStage::Harvestable {
            return Err(BuildingSurvivalError::CropNotHarvestable(
                self.plot_id.clone(),
                self.stage,
            ));
        }
        if let Some(planted) = &self.planted_crop_id
            && planted != &spec.id
        {
            return Err(BuildingSurvivalError::CropSpecMismatch {
                plot_id: self.plot_id.clone(),
                planted: planted.clone(),
                expected: spec.id.clone(),
            });
        }

        let avg_hyd = if self.growth_ticks_accum > 0.0 {
            (self.hydration_quality_accum / self.growth_ticks_accum).clamp(0.0, 1.0)
        } else {
            self.soil_hydration
        };
        let quality_score = (avg_hyd * 0.6 + self.fertilizer_bonus * 0.4).clamp(0.0, 1.0);
        let bonus = ((f64::from(spec.max_bonus_yield) * quality_score).floor() as u32)
            .min(spec.max_bonus_yield);
        let yield_qty = spec.base_yield.saturating_add(bonus);

        if spec.regrows_after_harvest {
            self.stage = CropStage::Mature;
            self.growth_progress = 0.67;
            self.harvestable_age_seconds = 0.0;
        } else {
            self.planted_crop_id = None;
            self.stage = CropStage::Empty;
            self.growth_progress = 0.0;
            self.dry_stress_seconds = 0.0;
            self.harvestable_age_seconds = 0.0;
            self.hydration_quality_accum = 0.0;
            self.growth_ticks_accum = 0.0;
            self.fertilizer_bonus = 0.0;
        }

        Ok(ItemStack {
            item_id: spec.harvest_item_id.clone(),
            quantity: yield_qty,
        })
    }

    /// Clears a [`CropStage::Withered`] crop back to [`CropStage::Empty`].
    pub fn clear_withered(&mut self) -> Result<(), BuildingSurvivalError> {
        if self.stage != CropStage::Withered {
            return Err(BuildingSurvivalError::CropNotWithered(self.plot_id.clone()));
        }
        self.planted_crop_id = None;
        self.stage = CropStage::Empty;
        self.growth_progress = 0.0;
        self.dry_stress_seconds = 0.0;
        self.harvestable_age_seconds = 0.0;
        self.hydration_quality_accum = 0.0;
        self.growth_ticks_accum = 0.0;
        self.fertilizer_bonus = 0.0;
        Ok(())
    }
}

/// Freshness state of a perishable batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpoilageState {
    Fresh,
    Stale,
    Spoiled,
}

/// Container preservation tier slowing perishable decay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StoragePreservation {
    Ambient,
    Cellar,
    SaltedBox,
    PoweredFreezer,
}

impl StoragePreservation {
    /// Decay rate multiplier applied to shelf-life drain.
    #[must_use]
    pub const fn decay_multiplier(self) -> f64 {
        match self {
            Self::Ambient => 1.0,
            Self::Cellar => 0.45,
            Self::SaltedBox => 0.25,
            Self::PoweredFreezer => 0.05,
        }
    }
}

/// Tracked perishable food or reagent batch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerishableEntry {
    pub entry_id: u64,
    pub item_id: String,
    pub quantity: u32,
    pub remaining_freshness_secs: f64,
    pub max_freshness_secs: f64,
    pub state: SpoilageState,
}

impl PerishableEntry {
    /// Normalized remaining freshness (`0.0..=1.0`).
    #[must_use]
    pub fn freshness_ratio(&self) -> f64 {
        if self.max_freshness_secs <= 0.0 {
            return 0.0;
        }
        (self.remaining_freshness_secs / self.max_freshness_secs).clamp(0.0, 1.0)
    }
}

/// Summary of entries that degraded or spoiled during a [`PerishableTracker::tick`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoilageReport {
    pub newly_stale: Vec<u64>,
    pub newly_spoiled: Vec<ItemStack>,
}

/// Deterministic shelf-life tracker for perishable foods, harvests, and reagents.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PerishableTracker {
    next_entry_id: u64,
    pub entries: BTreeMap<u64, PerishableEntry>,
}

impl PerishableTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a perishable stack with `shelf_life_secs` at `100%` freshness.
    pub fn register(
        &mut self,
        item_id: impl Into<String>,
        quantity: u32,
        shelf_life_secs: f64,
    ) -> u64 {
        self.next_entry_id += 1;
        let id = self.next_entry_id;
        let max_secs = shelf_life_secs.max(1.0);
        self.entries.insert(
            id,
            PerishableEntry {
                entry_id: id,
                item_id: item_id.into(),
                quantity,
                remaining_freshness_secs: max_secs,
                max_freshness_secs: max_secs,
                state: SpoilageState::Fresh,
            },
        );
        id
    }

    /// Advances spoilage for all tracked entries given `ambient_temp_c` and `preservation`.
    pub fn tick(
        &mut self,
        dt_seconds: f64,
        ambient_temp_c: f64,
        preservation: StoragePreservation,
    ) -> SpoilageReport {
        let mut report = SpoilageReport::default();
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return report;
        }

        // Warmer ambient air accelerates spoilage; sub-zero weather slows decay.
        let temp_factor = if ambient_temp_c <= 0.0 {
            0.20
        } else {
            (0.5 + (ambient_temp_c / 20.0) * 0.5).clamp(0.3, 2.5)
        };
        let drain = dt_seconds * preservation.decay_multiplier() * temp_factor;

        let mut spoiled_totals: BTreeMap<String, u32> = BTreeMap::new();
        for (&id, entry) in &mut self.entries {
            if entry.state == SpoilageState::Spoiled {
                continue;
            }
            let prev = entry.state;
            entry.remaining_freshness_secs = (entry.remaining_freshness_secs - drain).max(0.0);
            let ratio = entry.freshness_ratio();
            entry.state = if ratio <= 0.0 {
                SpoilageState::Spoiled
            } else if ratio < 0.35 {
                SpoilageState::Stale
            } else {
                SpoilageState::Fresh
            };

            if prev == SpoilageState::Fresh && entry.state == SpoilageState::Stale {
                report.newly_stale.push(id);
            } else if entry.state == SpoilageState::Spoiled {
                let qty_entry = spoiled_totals.entry(entry.item_id.clone()).or_insert(0);
                *qty_entry = qty_entry.saturating_add(entry.quantity);
            }
        }

        report.newly_spoiled = spoiled_totals
            .into_iter()
            .map(|(item_id, quantity)| ItemStack { item_id, quantity })
            .collect();
        report
    }

    /// Removes all [`SpoilageState::Spoiled`] entries and updates `inventory` (optionally
    /// granting `spoiled_output_item` such as `"spoiled_food"` / `"compost"`).
    pub fn purge_spoiled_from_inventory(
        &mut self,
        inventory: &mut Inventory,
        catalog: &ItemCatalog,
        spoiled_output_item: Option<&str>,
    ) -> Result<Vec<ItemStack>, BuildingSurvivalError> {
        let mut spoiled: BTreeMap<String, u32> = BTreeMap::new();
        let spoiled_ids: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| e.state == SpoilageState::Spoiled)
            .map(|(id, _)| *id)
            .collect();

        let mut total_spoiled_units = 0u32;
        for id in spoiled_ids {
            if let Some(entry) = self.entries.remove(&id) {
                let qty_entry = spoiled.entry(entry.item_id).or_insert(0);
                *qty_entry = qty_entry.saturating_add(entry.quantity);
                total_spoiled_units = total_spoiled_units.saturating_add(entry.quantity);
            }
        }

        let mut removed = Vec::new();
        for (item_id, qty) in spoiled {
            let take = qty.min(inventory.count(&item_id));
            if take > 0 {
                inventory.remove_item(&item_id, take)?;
            }
            removed.push(ItemStack {
                item_id,
                quantity: qty,
            });
        }

        if let Some(rot_item) = spoiled_output_item
            && total_spoiled_units > 0
            && catalog.get(rot_item).is_some()
        {
            let _ = inventory.add_item(rot_item, total_spoiled_units, catalog);
        }

        Ok(removed)
    }
}

// ============================================================================
// 3. Dynamic Faction Reputation, Supply/Demand Vendor Economy & Fast Travel
// ============================================================================

/// Discrete standing tier ordered strictly from `Hostile` up to `Exalted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ReputationTier {
    Hostile,
    Unfriendly,
    Neutral,
    Friendly,
    Honored,
    Exalted,
}

impl ReputationTier {
    /// Maps a numeric reputation score to its [`ReputationTier`].
    #[must_use]
    pub const fn from_standing(standing: i32) -> Self {
        if standing < -500 {
            Self::Hostile
        } else if standing < 0 {
            Self::Unfriendly
        } else if standing < 250 {
            Self::Neutral
        } else if standing < 1000 {
            Self::Friendly
        } else if standing < 2500 {
            Self::Honored
        } else {
            Self::Exalted
        }
    }

    /// Merchant buy-price multiplier (`< 1.0` = discount, `> 1.0` = markup).
    #[must_use]
    pub const fn vendor_buy_multiplier(self) -> f64 {
        match self {
            Self::Hostile => 1.50,
            Self::Unfriendly => 1.25,
            Self::Neutral => 1.00,
            Self::Friendly => 0.90,
            Self::Honored => 0.80,
            Self::Exalted => 0.70,
        }
    }

    /// Merchant sell-offer multiplier applied on top of vendor spread (`> 1.0` = higher payout).
    #[must_use]
    pub const fn vendor_sell_multiplier(self) -> f64 {
        match self {
            Self::Hostile => 0.50,
            Self::Unfriendly => 0.75,
            Self::Neutral => 1.00,
            Self::Friendly => 1.05,
            Self::Honored => 1.12,
            Self::Exalted => 1.20,
        }
    }
}

/// Per-faction reputation profile inside a [`FactionStandingMatrix`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactionProfile {
    pub id: String,
    pub name: String,
    pub standing: i32,
    pub min_standing: i32,
    pub max_standing: i32,
}

/// Single faction standing delta recorded in a [`ReputationChangeReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReputationDelta {
    pub faction_id: String,
    pub is_spillover: bool,
    pub previous_standing: i32,
    pub new_standing: i32,
    pub previous_tier: ReputationTier,
    pub new_tier: ReputationTier,
}

/// Full primary + ally/rival spillover report returned by [`FactionStandingMatrix::adjust_reputation`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReputationChangeReport {
    pub changes: Vec<ReputationDelta>,
}

/// Deterministic faction reputation matrix supporting allied/rival 1-hop spillover.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FactionStandingMatrix {
    pub factions: BTreeMap<String, FactionProfile>,
    /// Directed spillover weights `(source_faction, target_faction) -> weight`
    /// (`> 0.0` = allied positive spillover, `< 0.0` = rival inverse spillover).
    pub relations: BTreeMap<(String, String), f64>,
}

impl FactionStandingMatrix {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or updates a faction with `initial_standing` (clamped to `[-3000, 5000]`).
    pub fn register_faction(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        initial_standing: i32,
    ) {
        let id = id.into();
        let min_standing = -3000;
        let max_standing = 5000;
        self.factions.insert(
            id.clone(),
            FactionProfile {
                id,
                name: name.into(),
                standing: initial_standing.clamp(min_standing, max_standing),
                min_standing,
                max_standing,
            },
        );
    }

    /// Registers a symmetric spillover coefficient between `faction_a` and `faction_b`.
    pub fn set_mutual_relation(&mut self, faction_a: &str, faction_b: &str, weight: f64) {
        if faction_a != faction_b && weight.is_finite() {
            let clamped = weight.clamp(-2.0, 2.0);
            self.relations
                .insert((faction_a.to_string(), faction_b.to_string()), clamped);
            self.relations
                .insert((faction_b.to_string(), faction_a.to_string()), clamped);
        }
    }

    /// Sets a directed spillover coefficient from `source_faction` to `target_faction`.
    pub fn set_directed_relation(
        &mut self,
        source_faction: &str,
        target_faction: &str,
        weight: f64,
    ) {
        if source_faction != target_faction && weight.is_finite() {
            self.relations.insert(
                (source_faction.to_string(), target_faction.to_string()),
                weight.clamp(-2.0, 2.0),
            );
        }
    }

    /// Returns numeric standing for `faction_id`.
    #[must_use]
    pub fn standing(&self, faction_id: &str) -> Option<i32> {
        self.factions.get(faction_id).map(|f| f.standing)
    }

    /// Returns the [`ReputationTier`] for `faction_id` (`Neutral` if unregistered).
    #[must_use]
    pub fn tier(&self, faction_id: &str) -> ReputationTier {
        self.factions
            .get(faction_id)
            .map_or(ReputationTier::Neutral, |f| {
                ReputationTier::from_standing(f.standing)
            })
    }

    /// Adjusts standing with `faction_id` by `delta` and applies 1-hop spillover to
    /// allied (`weight > 0`) and rival (`weight < 0`) factions without cyclic oscillation.
    pub fn adjust_reputation(
        &mut self,
        faction_id: &str,
        delta: i32,
    ) -> Result<ReputationChangeReport, BuildingSurvivalError> {
        if !self.factions.contains_key(faction_id) {
            return Err(BuildingSurvivalError::UnknownFaction(
                faction_id.to_string(),
            ));
        }

        let mut report = ReputationChangeReport::default();
        if let Some(primary) = self.apply_single_delta(faction_id, delta, false) {
            report.changes.push(primary);
        }

        let spillover_targets: Vec<(String, i32)> = self
            .relations
            .iter()
            .filter_map(|((src, dst), &weight)| {
                if src == faction_id && weight.is_finite() && weight.abs() > 1e-9 {
                    let clamped_w = weight.clamp(-2.0, 2.0);
                    let raw = f64::from(delta) * clamped_w;
                    if raw.is_finite() {
                        let scaled =
                            raw.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                        (scaled != 0).then(|| (dst.clone(), scaled))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();

        for (target_id, ripple_delta) in spillover_targets {
            if let Some(change) = self.apply_single_delta(&target_id, ripple_delta, true) {
                report.changes.push(change);
            }
        }

        Ok(report)
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all factions and spillover weights.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("FactionStandingMatrix");
        h.write_usize(self.factions.len());
        for (id, profile) in &self.factions {
            h.write_str(id);
            h.write_i32(profile.standing);
            h.write_i32(profile.min_standing);
            h.write_i32(profile.max_standing);
        }
        h.write_usize(self.relations.len());
        for ((src, dst), &w) in &self.relations {
            h.write_str(src);
            h.write_str(dst);
            h.write_f64(if w.is_finite() { w.clamp(-2.0, 2.0) } else { 0.0 });
        }
        h.finish()
    }

    fn apply_single_delta(
        &mut self,
        faction_id: &str,
        delta: i32,
        is_spillover: bool,
    ) -> Option<ReputationDelta> {
        let profile = self.factions.get_mut(faction_id)?;
        let prev = profile.standing;
        let next = prev
            .saturating_add(delta)
            .clamp(profile.min_standing, profile.max_standing);
        profile.standing = next;
        Some(ReputationDelta {
            faction_id: faction_id.to_string(),
            is_spillover,
            previous_standing: prev,
            new_standing: next,
            previous_tier: ReputationTier::from_standing(prev),
            new_tier: ReputationTier::from_standing(next),
        })
    }
}

/// Stock entry for a single item traded by a [`DynamicVendorShop`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VendorStockEntry {
    pub item_id: String,
    pub base_price: u64,
    pub current_stock: u32,
    pub target_stock: u32,
    pub max_stock: u32,
    /// Elasticity exponent (`0.0` = flat pricing, `0.6..=1.0` = responsive scarcity pricing).
    pub elasticity: f64,
    pub restock_per_cycle: u32,
}

impl VendorStockEntry {
    /// Creates a stock entry with standard elasticity (`0.65`) and restock rate.
    #[must_use]
    pub fn new(
        item_id: impl Into<String>,
        base_price: u64,
        current_stock: u32,
        target_stock: u32,
    ) -> Self {
        let target = target_stock.max(1);
        Self {
            item_id: item_id.into(),
            base_price: base_price.max(1),
            current_stock,
            target_stock: target,
            max_stock: target.saturating_mul(3).max(current_stock),
            elasticity: 0.65,
            restock_per_cycle: (target / 4).max(1),
        }
    }

    /// Computes supply/demand scarcity multiplier from `current_stock / target_stock`.
    ///
    /// Guards non-finite elasticity and invalid/reversed clamp bounds so callers never get
    /// `NaN`, panic on `clamp`, or collapse prices to `1`.
    #[must_use]
    pub fn scarcity_multiplier(&self, min_mult: f64, max_mult: f64) -> f64 {
        let lo = if min_mult.is_finite() && min_mult >= 0.0 {
            min_mult
        } else {
            0.40
        };
        let hi = if max_mult.is_finite() && max_mult >= 0.0 {
            max_mult
        } else {
            3.50
        };
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let elasticity = if self.elasticity.is_finite() {
            self.elasticity.clamp(0.0, 10.0)
        } else {
            0.0
        };
        let ratio = (f64::from(self.current_stock) / f64::from(self.target_stock.max(1))).max(0.05);
        let raw = (1.0 / ratio).powf(elasticity);
        let finite_raw = if raw.is_finite() { raw } else { hi };
        finite_raw.clamp(lo, hi)
    }
}

/// Recorded player sale allowing exact-price buyback before buffer eviction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuybackEntry {
    pub entry_id: u64,
    pub item_id: String,
    pub quantity: u32,
    pub total_payout: u64,
}

/// Receipt returned from a buy, sell, or buyback transaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TradeReceipt {
    pub item_id: String,
    pub quantity: u32,
    pub total_gold: u64,
}

/// Dynamic merchant shop with supply/demand price elasticity, faction discount/markup,
/// category interest filtering, and an exact-price buyback ledger.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicVendorShop {
    pub vendor_id: String,
    pub name: String,
    pub faction_id: Option<String>,
    pub vendor_gold: u64,
    /// Spread applied when merchant buys from player (default `0.50` to prevent arbitrage).
    pub sell_spread: f64,
    pub min_scarcity_mult: f64,
    pub max_scarcity_mult: f64,
    pub allow_hostile_trade: bool,
    pub max_buyback_entries: usize,
    pub accepted_categories: BTreeSet<ItemCategory>,
    pub stock: BTreeMap<String, VendorStockEntry>,
    pub buyback_ledger: Vec<BuybackEntry>,
    next_buyback_id: u64,
}

impl DynamicVendorShop {
    /// Creates a new [`DynamicVendorShop`].
    #[must_use]
    pub fn new(
        vendor_id: impl Into<String>,
        name: impl Into<String>,
        faction_id: Option<String>,
        vendor_gold: u64,
    ) -> Self {
        Self {
            vendor_id: vendor_id.into(),
            name: name.into(),
            faction_id,
            vendor_gold,
            sell_spread: 0.50,
            min_scarcity_mult: 0.40,
            max_scarcity_mult: 3.50,
            allow_hostile_trade: false,
            max_buyback_entries: 16,
            accepted_categories: BTreeSet::new(),
            stock: BTreeMap::new(),
            buyback_ledger: Vec::new(),
            next_buyback_id: 1,
        }
    }

    /// Registers or replaces a stocked item entry.
    pub fn add_stock(&mut self, entry: VendorStockEntry) {
        self.stock.insert(entry.item_id.clone(), entry);
    }

    /// Computes a deterministic 64-bit FNV-1a digest over vendor treasury, stock, and buyback ledger.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("DynamicVendorShop");
        h.write_str(&self.vendor_id);
        h.write_u64(self.vendor_gold);
        let spread = if self.sell_spread.is_finite() {
            self.sell_spread.clamp(0.0, 2.0)
        } else {
            0.50
        };
        h.write_f64(spread);
        h.write_usize(self.max_buyback_entries);
        h.write_usize(self.stock.len());
        for (id, entry) in &self.stock {
            h.write_str(id);
            h.write_u64(entry.base_price);
            h.write_u32(entry.current_stock);
            h.write_u32(entry.target_stock);
            h.write_u32(entry.max_stock);
            h.write_f64(if entry.elasticity.is_finite() {
                entry.elasticity
            } else {
                0.0
            });
        }
        h.write_usize(self.buyback_ledger.len());
        for bb in &self.buyback_ledger {
            h.write_u64(bb.entry_id);
            h.write_str(&bb.item_id);
            h.write_u32(bb.quantity);
            h.write_u64(bb.total_payout);
        }
        h.finish()
    }

    fn ensure_faction_allows_trade(
        &self,
        standings: &FactionStandingMatrix,
    ) -> Result<ReputationTier, BuildingSurvivalError> {
        let Some(fid) = &self.faction_id else {
            return Ok(ReputationTier::Neutral);
        };
        let tier = standings.tier(fid);
        if tier == ReputationTier::Hostile && !self.allow_hostile_trade {
            return Err(BuildingSurvivalError::HostileFaction(fid.clone()));
        }
        Ok(tier)
    }

    fn sanitized_sell_spread(&self) -> f64 {
        if self.sell_spread.is_finite() {
            self.sell_spread.clamp(0.0, 2.0)
        } else {
            0.50
        }
    }

    fn unit_buy_price_for_stock(&self, entry: &VendorStockEntry, tier: ReputationTier) -> u64 {
        let scarcity = entry.scarcity_multiplier(self.min_scarcity_mult, self.max_scarcity_mult);
        let raw = (entry.base_price as f64) * scarcity * tier.vendor_buy_multiplier();
        if !raw.is_finite() || raw <= 0.0 {
            1
        } else {
            (raw.round().min(u64::MAX as f64) as u64).max(1)
        }
    }

    fn unit_sell_price_for_stock(&self, entry: &VendorStockEntry, tier: ReputationTier) -> u64 {
        let scarcity = entry.scarcity_multiplier(self.min_scarcity_mult, self.max_scarcity_mult);
        let spread = self.sanitized_sell_spread();
        let raw = (entry.base_price as f64) * scarcity * spread * tier.vendor_sell_multiplier();
        if !raw.is_finite() || raw <= 0.0 {
            1
        } else {
            (raw.round().min(u64::MAX as f64) as u64).max(1)
        }
    }

    /// Quotes the current unit buy price for `item_id` given stock scarcity and faction standing.
    pub fn quote_buy_unit_price(
        &self,
        item_id: &str,
        standings: &FactionStandingMatrix,
    ) -> Result<u64, BuildingSurvivalError> {
        let tier = self.ensure_faction_allows_trade(standings)?;
        let entry =
            self.stock
                .get(item_id)
                .ok_or_else(|| BuildingSurvivalError::VendorItemNotStocked {
                    vendor_id: self.vendor_id.clone(),
                    item_id: item_id.to_string(),
                })?;
        Ok(self.unit_buy_price_for_stock(entry, tier))
    }

    /// Quotes the total gold cost to buy `quantity` units sequentially (marginal scarcity per unit).
    pub fn quote_buy_total(
        &self,
        item_id: &str,
        quantity: u32,
        standings: &FactionStandingMatrix,
    ) -> Result<u64, BuildingSurvivalError> {
        let tier = self.ensure_faction_allows_trade(standings)?;
        let entry =
            self.stock
                .get(item_id)
                .ok_or_else(|| BuildingSurvivalError::VendorItemNotStocked {
                    vendor_id: self.vendor_id.clone(),
                    item_id: item_id.to_string(),
                })?;
        if entry.current_stock < quantity {
            return Err(BuildingSurvivalError::InsufficientVendorStock {
                vendor_id: self.vendor_id.clone(),
                item_id: item_id.to_string(),
                needed: quantity,
                available: entry.current_stock,
            });
        }
        let mut sim = entry.clone();
        let mut total = 0u64;
        for _ in 0..quantity {
            total = total.saturating_add(self.unit_buy_price_for_stock(&sim, tier));
            sim.current_stock = sim.current_stock.saturating_sub(1);
        }
        Ok(total)
    }

    /// Atomically purchases `quantity` of `item_id` from the vendor into `inventory`,
    /// deducting gold from `ledger`.
    pub fn buy_from_vendor(
        &mut self,
        item_id: &str,
        quantity: u32,
        inventory: &mut Inventory,
        ledger: &mut SaveLedger,
        catalog: &ItemCatalog,
        standings: &FactionStandingMatrix,
    ) -> Result<TradeReceipt, BuildingSurvivalError> {
        if quantity == 0 {
            return Ok(TradeReceipt {
                item_id: item_id.to_string(),
                quantity: 0,
                total_gold: 0,
            });
        }
        let total_gold = self.quote_buy_total(item_id, quantity, standings)?;
        if ledger.gold < total_gold {
            return Err(BuildingSurvivalError::InsufficientPlayerGold {
                needed: total_gold,
                available: ledger.gold,
            });
        }

        inventory.add_item(item_id, quantity, catalog)?;
        ledger.gold = ledger.gold.saturating_sub(total_gold);
        self.vendor_gold = self.vendor_gold.saturating_add(total_gold);
        if let Some(entry) = self.stock.get_mut(item_id) {
            entry.current_stock = entry.current_stock.saturating_sub(quantity);
        }

        Ok(TradeReceipt {
            item_id: item_id.to_string(),
            quantity,
            total_gold,
        })
    }

    /// Atomically sells `quantity` of `item_id` from `inventory` to the vendor, updating stock,
    /// paying `ledger.gold`, and appending to `buyback_ledger`.
    pub fn sell_to_vendor(
        &mut self,
        item_id: &str,
        quantity: u32,
        inventory: &mut Inventory,
        ledger: &mut SaveLedger,
        catalog: &ItemCatalog,
        standings: &FactionStandingMatrix,
    ) -> Result<TradeReceipt, BuildingSurvivalError> {
        if quantity == 0 {
            return Ok(TradeReceipt {
                item_id: item_id.to_string(),
                quantity: 0,
                total_gold: 0,
            });
        }
        let tier = self.ensure_faction_allows_trade(standings)?;
        let def = catalog
            .get(item_id)
            .ok_or_else(|| RpgError::UnknownItem(item_id.to_string()))?;
        if !self.accepted_categories.is_empty() && !self.accepted_categories.contains(&def.category)
        {
            return Err(BuildingSurvivalError::VendorItemRejected {
                vendor_id: self.vendor_id.clone(),
                item_id: item_id.to_string(),
            });
        }

        let mut sim = self.stock.get(item_id).cloned().unwrap_or_else(|| {
            let fallback_base = match def.rarity {
                ItemRarity::Common => 10,
                ItemRarity::Uncommon => 25,
                ItemRarity::Rare => 60,
                ItemRarity::Epic => 150,
                ItemRarity::Legendary => 400,
            };
            VendorStockEntry::new(item_id, fallback_base, 0, 5)
        });

        let mut total_payout = 0u64;
        for _ in 0..quantity {
            total_payout = total_payout.saturating_add(self.unit_sell_price_for_stock(&sim, tier));
            let next_stock = sim.current_stock.saturating_add(1);
            sim.current_stock = next_stock.min(sim.max_stock.max(next_stock));
        }

        if self.vendor_gold < total_payout {
            return Err(BuildingSurvivalError::InsufficientVendorGold {
                vendor_id: self.vendor_id.clone(),
                needed: total_payout,
                available: self.vendor_gold,
            });
        }

        inventory.remove_item(item_id, quantity)?;
        self.vendor_gold = self.vendor_gold.saturating_sub(total_payout);
        ledger.gold = ledger.gold.saturating_add(total_payout);
        self.stock.insert(item_id.to_string(), sim);

        self.next_buyback_id = self.next_buyback_id.saturating_add(1);
        let buyback = BuybackEntry {
            entry_id: self.next_buyback_id,
            item_id: item_id.to_string(),
            quantity,
            total_payout,
        };
        if self.max_buyback_entries == 0 {
            self.buyback_ledger.clear();
        } else {
            self.buyback_ledger.push(buyback);
            if self.buyback_ledger.len() > self.max_buyback_entries {
                let overflow = self.buyback_ledger.len() - self.max_buyback_entries;
                self.buyback_ledger.drain(0..overflow);
            }
        }

        Ok(TradeReceipt {
            item_id: item_id.to_string(),
            quantity,
            total_gold: total_payout,
        })
    }

    /// Buys back previously sold items at the exact price the vendor paid (`buyback_ledger`).
    pub fn buyback(
        &mut self,
        entry_id: u64,
        quantity: u32,
        inventory: &mut Inventory,
        ledger: &mut SaveLedger,
        catalog: &ItemCatalog,
        standings: &FactionStandingMatrix,
    ) -> Result<TradeReceipt, BuildingSurvivalError> {
        let _ = self.ensure_faction_allows_trade(standings)?;
        let idx = self
            .buyback_ledger
            .iter()
            .position(|e| e.entry_id == entry_id)
            .ok_or(BuildingSurvivalError::UnknownBuybackEntry(entry_id))?;

        let entry = &self.buyback_ledger[idx];
        if quantity == 0 || quantity > entry.quantity {
            return Err(BuildingSurvivalError::InsufficientBuybackQuantity {
                requested: quantity,
                available: entry.quantity,
            });
        }

        let cost = if quantity == entry.quantity {
            entry.total_payout
        } else {
            let num = u128::from(entry.total_payout) * u128::from(quantity);
            let den = u128::from(entry.quantity);
            let ceil_cost = num.div_ceil(den).min(u128::from(u64::MAX)) as u64;
            if entry.total_payout > 0 {
                ceil_cost.max(1).min(entry.total_payout)
            } else {
                0
            }
        };
        if ledger.gold < cost {
            return Err(BuildingSurvivalError::InsufficientPlayerGold {
                needed: cost,
                available: ledger.gold,
            });
        }

        let item_id = entry.item_id.clone();
        inventory.add_item(&item_id, quantity, catalog)?;
        ledger.gold = ledger.gold.saturating_sub(cost);
        self.vendor_gold = self.vendor_gold.saturating_add(cost);

        if let Some(stock_entry) = self.stock.get_mut(&item_id) {
            stock_entry.current_stock = stock_entry.current_stock.saturating_sub(quantity);
        }

        let entry_mut = &mut self.buyback_ledger[idx];
        entry_mut.quantity = entry_mut.quantity.saturating_sub(quantity);
        entry_mut.total_payout = entry_mut.total_payout.saturating_sub(cost);
        if entry_mut.quantity == 0 {
            self.buyback_ledger.remove(idx);
        }

        Ok(TradeReceipt {
            item_id,
            quantity,
            total_gold: cost,
        })
    }

    /// Gradually moves stocked item counts back toward `target_stock` (`RestockMarket`).
    pub fn restock_cycle(&mut self) {
        for entry in self.stock.values_mut() {
            let step = entry.restock_per_cycle.max(1);
            if entry.current_stock < entry.target_stock {
                entry.current_stock = entry
                    .current_stock
                    .saturating_add(step)
                    .min(entry.target_stock);
            } else if entry.current_stock > entry.target_stock {
                entry.current_stock = entry
                    .current_stock
                    .saturating_sub(step)
                    .max(entry.target_stock);
            }
        }
    }
}

/// Unlockable world fast-travel waypoint beacon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FastTravelBeacon {
    pub id: String,
    pub name: String,
    pub region_id: String,
    pub position: [f64; 3],
    pub discovered: bool,
    /// Controlling faction (if any); `Hostile` standing blocks travel even without a tier gate.
    pub faction_id: Option<String>,
    /// Minimum required standing tier with `faction_id` to use this beacon.
    pub min_reputation_tier: Option<ReputationTier>,
    pub base_gold_cost: u64,
    pub per_meter_gold_cost: f64,
    pub allows_overencumbered: bool,
}

impl FastTravelBeacon {
    /// Creates a fast-travel beacon with standard gold pricing.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        region_id: impl Into<String>,
        position: [f64; 3],
        discovered: bool,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            region_id: region_id.into(),
            position,
            discovered,
            faction_id: None,
            min_reputation_tier: None,
            base_gold_cost: 10,
            per_meter_gold_cost: 0.05,
            allows_overencumbered: false,
        }
    }
}

/// Player travel state evaluated when quoting or executing fast travel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TravelContext {
    pub origin_position: [f64; 3],
    pub in_combat: bool,
    /// Perk/trait override allowing fast travel while overencumbered.
    pub perk_allow_overencumbered: bool,
    /// Distance-to-time conversion (`meters per simulated travel second`).
    pub meters_per_second: f64,
}

impl Default for TravelContext {
    fn default() -> Self {
        Self {
            origin_position: [0.0, 0.0, 0.0],
            in_combat: false,
            perk_allow_overencumbered: false,
            meters_per_second: 15.0,
        }
    }
}

/// Validated quote for fast traveling to a destination beacon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TravelQuote {
    pub destination_id: String,
    pub destination_position: [f64; 3],
    pub distance_meters: f64,
    pub gold_cost: u64,
    pub travel_time_seconds: f64,
}

/// Receipt produced upon executing [`FastTravelNetwork::travel_to`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TravelReceipt {
    pub destination_id: String,
    pub destination_position: [f64; 3],
    pub distance_meters: f64,
    pub gold_spent: u64,
    pub travel_time_seconds: f64,
}

/// Unlockable fast-travel network validating discovery, combat, encumbrance, and faction gates.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FastTravelNetwork {
    pub beacons: BTreeMap<String, FastTravelBeacon>,
}

impl FastTravelNetwork {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a beacon in the network.
    pub fn register_beacon(&mut self, beacon: FastTravelBeacon) {
        self.beacons.insert(beacon.id.clone(), beacon);
    }

    /// Marks `beacon_id` as discovered.
    pub fn discover_beacon(&mut self, beacon_id: &str) -> Result<(), BuildingSurvivalError> {
        let beacon = self
            .beacons
            .get_mut(beacon_id)
            .ok_or_else(|| BuildingSurvivalError::UnknownBeacon(beacon_id.to_string()))?;
        beacon.discovered = true;
        Ok(())
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all registered fast-travel beacons.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("FastTravelNetwork");
        h.write_usize(self.beacons.len());
        for (id, beacon) in &self.beacons {
            h.write_str(id);
            h.write_bool(beacon.discovered);
            for coord in beacon.position {
                h.write_f64(coord);
            }
            h.write_u64(beacon.base_gold_cost);
            h.write_f64(beacon.per_meter_gold_cost);
            h.write_bool(beacon.allows_overencumbered);
        }
        h.finish()
    }

    /// Validates all fast-travel preconditions and computes distance, gold cost, and elapsed time.
    pub fn quote_travel(
        &self,
        destination_id: &str,
        ctx: &TravelContext,
        inventory: &Inventory,
        catalog: &ItemCatalog,
        standings: &FactionStandingMatrix,
    ) -> Result<TravelQuote, BuildingSurvivalError> {
        let beacon = self
            .beacons
            .get(destination_id)
            .ok_or_else(|| BuildingSurvivalError::UnknownBeacon(destination_id.to_string()))?;
        if !beacon.discovered {
            return Err(BuildingSurvivalError::BeaconUndiscovered(
                destination_id.to_string(),
            ));
        }
        if ctx.in_combat {
            return Err(BuildingSurvivalError::FastTravelBlockedInCombat);
        }

        for &coord in ctx.origin_position.iter().chain(beacon.position.iter()) {
            if !coord.is_finite() {
                return Err(BuildingSurvivalError::InvalidAmount(coord));
            }
        }
        if !ctx.meters_per_second.is_finite() || ctx.meters_per_second < 0.0 {
            return Err(BuildingSurvivalError::InvalidAmount(ctx.meters_per_second));
        }
        if !beacon.per_meter_gold_cost.is_finite() || beacon.per_meter_gold_cost < 0.0 {
            return Err(BuildingSurvivalError::InvalidAmount(
                beacon.per_meter_gold_cost,
            ));
        }

        let current_weight = inventory.current_weight(catalog);
        if !current_weight.is_finite() {
            return Err(BuildingSurvivalError::InvalidAmount(current_weight));
        }
        if !inventory.max_weight.is_finite() || inventory.max_weight < 0.0 {
            return Err(BuildingSurvivalError::InvalidAmount(inventory.max_weight));
        }
        if current_weight > inventory.max_weight + 1e-9
            && !beacon.allows_overencumbered
            && !ctx.perk_allow_overencumbered
        {
            return Err(BuildingSurvivalError::FastTravelOverencumbered {
                current_weight,
                max_weight: inventory.max_weight,
            });
        }

        let mut faction_discount = 1.0;
        if let Some(fid) = &beacon.faction_id {
            let tier = standings.tier(fid);
            if tier == ReputationTier::Hostile {
                return Err(BuildingSurvivalError::HostileFaction(fid.clone()));
            }
            if let Some(required) = beacon.min_reputation_tier
                && tier < required
            {
                return Err(BuildingSurvivalError::FastTravelFactionRequirement {
                    beacon_id: beacon.id.clone(),
                    faction_id: fid.clone(),
                    required,
                    current: tier,
                });
            }
            faction_discount = tier.vendor_buy_multiplier().min(1.0);
        }

        let dx = beacon.position[0] - ctx.origin_position[0];
        let dy = beacon.position[1] - ctx.origin_position[1];
        let dz = beacon.position[2] - ctx.origin_position[2];
        let distance_meters = dx.hypot(dy).hypot(dz);
        if !distance_meters.is_finite() {
            return Err(BuildingSurvivalError::InvalidAmount(distance_meters));
        }
        let raw_cost = ((beacon.base_gold_cost as f64)
            + distance_meters * beacon.per_meter_gold_cost.max(0.0))
            * faction_discount;
        if !raw_cost.is_finite() {
            return Err(BuildingSurvivalError::InvalidAmount(raw_cost));
        }
        let gold_cost = if beacon.base_gold_cost == 0 && beacon.per_meter_gold_cost <= 0.0 {
            0
        } else {
            raw_cost.round().clamp(1.0, u64::MAX as f64) as u64
        };
        let speed = ctx.meters_per_second.max(0.1);
        let travel_time_seconds = distance_meters / speed;
        if !travel_time_seconds.is_finite() {
            return Err(BuildingSurvivalError::InvalidAmount(travel_time_seconds));
        }

        Ok(TravelQuote {
            destination_id: beacon.id.clone(),
            destination_position: beacon.position,
            distance_meters,
            gold_cost,
            travel_time_seconds,
        })
    }

    /// Executes fast travel to `destination_id`, deducting gold from `ledger`.
    pub fn travel_to(
        &self,
        destination_id: &str,
        ctx: &TravelContext,
        inventory: &Inventory,
        ledger: &mut SaveLedger,
        catalog: &ItemCatalog,
        standings: &FactionStandingMatrix,
    ) -> Result<TravelReceipt, BuildingSurvivalError> {
        let quote = self.quote_travel(destination_id, ctx, inventory, catalog, standings)?;
        if ledger.gold < quote.gold_cost {
            return Err(BuildingSurvivalError::InsufficientPlayerGold {
                needed: quote.gold_cost,
                available: ledger.gold,
            });
        }
        ledger.gold -= quote.gold_cost;
        Ok(TravelReceipt {
            destination_id: quote.destination_id,
            destination_position: quote.destination_position,
            distance_meters: quote.distance_meters,
            gold_spent: quote.gold_cost,
            travel_time_seconds: quote.travel_time_seconds,
        })
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ItemDef, ItemRarity};
    use foreplay_abilities::AttributeSet;

    fn test_catalog() -> ItemCatalog {
        let mut cat = ItemCatalog::new();
        for (id, name, cat_kind, rarity, weight) in [
            (
                "wood_plank",
                "Wood Plank",
                ItemCategory::Material,
                ItemRarity::Common,
                0.5,
            ),
            (
                "stone_block",
                "Stone Block",
                ItemCategory::Material,
                ItemRarity::Common,
                1.0,
            ),
            (
                "metal_ingot",
                "Metal Ingot",
                ItemCategory::Material,
                ItemRarity::Uncommon,
                1.2,
            ),
            (
                "health_potion",
                "Crimson Vial",
                ItemCategory::Consumable,
                ItemRarity::Uncommon,
                0.4,
            ),
            (
                "wheat_harvest",
                "Golden Wheat",
                ItemCategory::Consumable,
                ItemRarity::Common,
                0.2,
            ),
            (
                "spoiled_food",
                "Compost Rot",
                ItemCategory::Material,
                ItemRarity::Common,
                0.1,
            ),
            (
                "iron_sword",
                "Iron Sword",
                ItemCategory::Weapon,
                ItemRarity::Rare,
                3.0,
            ),
        ] {
            cat.register(ItemDef {
                id: id.into(),
                name: name.into(),
                category: cat_kind,
                rarity,
                max_stack: 50,
                weight,
                equip_slot: None,
                equip_effects: vec![],
                granted_ability: None,
            });
        }
        cat
    }

    #[test]
    fn building_placement_validation_and_sole_foundation_cascade_collapse_preserves_independent_wing()
     {
        let cat = test_catalog();
        let mut graph = BuildGridGraph::new();

        // Reject ungrounded foundation or unsupported floating wall.
        let ungrounded_foundation = graph
            .place_piece(BuildPiecePlacement::new(
                BuildPieceKind::Foundation,
                BuildMaterial::Wood,
                SnapSlot::floor(0, 0, 0),
                false,
            ))
            .unwrap_err();
        assert_eq!(
            ungrounded_foundation,
            BuildingSurvivalError::FoundationRequiresGround
        );

        let floating_wall = graph
            .place_wall(
                GridCoord::new(0, 1, 0),
                CardinalDir::North,
                BuildMaterial::Wood,
                false,
            )
            .unwrap_err();
        assert!(matches!(
            floating_wall,
            BuildingSurvivalError::UnsupportedPlacement(_)
        ));

        // Build Wing A atop a single Wood foundation at (0, 0, 0):
        // Foundation(1.0) -> Wall North(0.80) -> FloorCeiling(0.60) -> Wall South(0.40) -> Roof(0.20),
        // plus Stairs inside (0, 0, 0) (0.80).
        let f_a = graph
            .place_foundation(GridCoord::new(0, 0, 0), BuildMaterial::Wood)
            .unwrap();
        let w_a0 = graph
            .place_wall(
                GridCoord::new(0, 0, 0),
                CardinalDir::North,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let stairs_a = graph
            .place_stairs(
                GridCoord::new(0, 0, 0),
                CardinalDir::East,
                BuildMaterial::Wood,
            )
            .unwrap();
        let floor_a1 = graph
            .place_floor(GridCoord::new(0, 1, 0), BuildMaterial::Wood)
            .unwrap();
        let w_a1 = graph
            .place_wall(
                GridCoord::new(0, 1, 0),
                CardinalDir::South,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let roof_a2 = graph
            .place_roof(
                GridCoord::new(0, 2, 0),
                CardinalDir::North,
                BuildMaterial::Wood,
            )
            .unwrap();

        assert!((graph.piece(f_a).unwrap().stability - 1.0).abs() < 1e-6);
        assert!((graph.piece(w_a0).unwrap().stability - 0.80).abs() < 1e-6);
        assert!((graph.piece(stairs_a).unwrap().stability - 0.80).abs() < 1e-6);
        assert!((graph.piece(floor_a1).unwrap().stability - 0.60).abs() < 1e-6);
        assert!((graph.piece(w_a1).unwrap().stability - 0.40).abs() < 1e-6);
        assert!((graph.piece(roof_a2).unwrap().stability - 0.20).abs() < 1e-6);

        // Extending one more wood hop off Roof(0.20) hits 0.00 < 0.05 -> rejected!
        let over_limit = graph
            .place_roof(
                GridCoord::new(1, 2, 0),
                CardinalDir::North,
                BuildMaterial::Wood,
            )
            .unwrap_err();
        assert!(matches!(
            over_limit,
            BuildingSurvivalError::InsufficientStability { .. }
        ));

        // Build Wing B independently grounded at (3, 0, 0) using Stone (loss = 0.12) & Metal (loss = 0.08).
        let f_b = graph
            .place_foundation(GridCoord::new(3, 0, 0), BuildMaterial::Stone)
            .unwrap();
        let p_b = graph
            .place_corner_pillar(
                GridCoord::new(3, 0, 0),
                CornerDir::NorthWest,
                BuildMaterial::Stone,
                false,
            )
            .unwrap();
        let floor_b1 = graph
            .place_floor(GridCoord::new(3, 1, 0), BuildMaterial::Metal)
            .unwrap();
        assert!((graph.piece(p_b).unwrap().stability - 0.88).abs() < 1e-6);
        assert!((graph.piece(floor_b1).unwrap().stability - 0.80).abs() < 1e-6);

        // Destroy sole foundation of Wing A -> all 6 Wing A pieces collapse deterministically,
        // refunding salvage, while Wing B stays 100% intact.
        let report = graph.destroy_piece(f_a).unwrap();
        assert_eq!(report.directly_destroyed_id, Some(f_a));
        assert_eq!(report.collapsed_pieces.len(), 6);
        // Salvage: Foundation(3) + Wall0(2) + Stairs(2) + Floor1(2) + Wall1(2) + Roof2(2) = 13 wood_plank.
        assert_eq!(
            report.total_salvage,
            vec![ItemStack {
                item_id: "wood_plank".into(),
                quantity: 13
            }]
        );

        let mut inv = Inventory::new(10, 100.0);
        BuildGridGraph::collect_salvage_into(&report, &mut inv, &cat).unwrap();
        assert_eq!(inv.count("wood_plank"), 13);

        // Wing A is completely gone; Wing B survives intact.
        assert_eq!(graph.piece_count(), 3);
        assert!(graph.piece(f_a).is_none());
        assert!(graph.piece(floor_a1).is_none());
        assert!(graph.piece(roof_a2).is_none());
        assert!((graph.piece(f_b).unwrap().stability - 1.0).abs() < 1e-6);
        assert!((graph.piece(p_b).unwrap().stability - 0.88).abs() < 1e-6);
        assert!((graph.piece(floor_b1).unwrap().stability - 0.80).abs() < 1e-6);
    }

    #[test]
    fn building_pillar_reinforcement_and_upgrade_boosts_cantilever_stability() {
        let mut graph = BuildGridGraph::new();
        let _f0 = graph
            .place_foundation(GridCoord::new(0, 0, 0), BuildMaterial::Wood)
            .unwrap();
        let w0 = graph
            .place_wall(
                GridCoord::new(0, 0, 0),
                CardinalDir::West,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let c0 = graph
            .place_floor(GridCoord::new(0, 1, 0), BuildMaterial::Wood)
            .unwrap();
        let c1 = graph
            .place_floor(GridCoord::new(1, 1, 0), BuildMaterial::Wood)
            .unwrap();
        let c2 = graph
            .place_floor(GridCoord::new(2, 1, 0), BuildMaterial::Wood)
            .unwrap();
        assert!((graph.piece(c2).unwrap().stability - 0.20).abs() < 1e-6);

        // Upgrade wall w0 from Wood to Metal (loss 0.20 -> 0.08): c0 jumps 0.60 -> 0.72, c2 -> 0.32!
        graph.upgrade_piece(w0, BuildMaterial::Metal).unwrap();
        assert!((graph.piece(w0).unwrap().stability - 0.92).abs() < 1e-6);
        assert!((graph.piece(c0).unwrap().stability - 0.72).abs() < 1e-6);
        assert!((graph.piece(c2).unwrap().stability - 0.32).abs() < 1e-6);
        let c3 = graph
            .place_floor(GridCoord::new(3, 1, 0), BuildMaterial::Wood)
            .unwrap();
        assert!((graph.piece(c3).unwrap().stability - 0.12).abs() < 1e-6);

        // Add grounded foundation + Stone pillar directly supporting c2!
        let _f2 = graph
            .place_foundation(GridCoord::new(2, 0, 0), BuildMaterial::Stone)
            .unwrap();
        let _p2 = graph
            .place_center_pillar(GridCoord::new(2, 0, 0), BuildMaterial::Stone, false)
            .unwrap();
        assert!((graph.piece(c2).unwrap().stability - 0.68).abs() < 1e-6);
        assert!((graph.piece(c3).unwrap().stability - 0.48).abs() < 1e-6);
        assert!((graph.piece(c1).unwrap().stability - 0.52).abs() < 1e-6);
    }

    #[test]
    fn upgrade_piece_refreshes_cached_material_before_fallback_solve() {
        let mut graph = BuildGridGraph::new();
        let _f0 = graph
            .place_foundation(GridCoord::new(0, 0, 0), BuildMaterial::Wood)
            .unwrap();
        let floor = graph
            .place_floor(GridCoord::new(1, 0, 0), BuildMaterial::Wood)
            .unwrap();
        assert!((graph.piece(floor).unwrap().stability - 0.80).abs() < 1e-6);

        // Changing min_stability desyncs stability cache while keeping topology synced.
        graph.config.min_stability = 0.85;
        graph.upgrade_piece(floor, BuildMaterial::Metal).unwrap();

        let upgraded = graph
            .piece(floor)
            .expect("metal floor must survive at 0.92 >= 0.85 instead of collapsing at cached 0.80");
        assert_eq!(upgraded.material, BuildMaterial::Metal);
        assert!((upgraded.stability - 0.92).abs() < 1e-6);
    }

    #[test]
    fn survival_campfire_rescues_freezing_wet_character_and_syncs_gas() {
        let mut vitals = SurvivalVitals::new([0.0, 0.0, 0.0]);
        vitals.wetness = 90.0;

        let blizzard = WeatherExposure::from_weather(WeatherKind::Blizzard, -6.0, 9.0, 0.05, 0.0);
        let clothing = ClothingInsulation::none();

        // Exposed soaked character drops into hypothermia.
        vitals.tick(120.0, &blizzard, &clothing, &[]);
        assert!(
            vitals.is_hypothermic(),
            "expected hypothermia, got {}",
            vitals.core_temp_c
        );
        assert!(matches!(
            vitals.thermal_state(),
            ThermalState::Hypothermia | ThermalState::SevereHypothermia
        ));
        assert!(vitals.health < 100.0);

        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 100.0);
        attrs.define("Food", 100.0, 0.0, 100.0);
        attrs.define("Hydration", 100.0, 0.0, 100.0);
        attrs.define("Energy", 100.0, 0.0, 100.0);
        let mut asc = AbilitySystemComponent::new(attrs);
        vitals.sync_to_asc(&mut asc);
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new("State.Survival.Hypothermia"))
        );
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new("State.Survival.Wet"))
        );

        // Light a nearby campfire at 1.0m distance -> dries wetness and restores normothermia.
        let campfire = HeatSource::campfire("camp_1", [1.0, 0.0, 0.0]);
        vitals.tick(240.0, &blizzard, &clothing, &[campfire]);
        assert!(
            vitals.wetness < 5.0,
            "expected campfire to dry character, wetness={}",
            vitals.wetness
        );
        assert!(
            !vitals.is_hypothermic(),
            "expected rescue from hypothermia, temp={}",
            vitals.core_temp_c
        );
        assert_eq!(vitals.thermal_state(), ThermalState::Normal);

        // Hot desert + non-breathable armor induces hyperthermia and elevated thirst drain.
        let mut desert_vitals = SurvivalVitals::new([0.0, 0.0, 0.0]);
        let desert = WeatherExposure::from_weather(WeatherKind::Clear, 45.0, 1.0, 1.0, 0.0);
        desert_vitals.tick(240.0, &desert, &ClothingInsulation::winter_fur(), &[]);
        assert!(
            desert_vitals.is_hyperthermic(),
            "expected hyperthermia, got {}",
            desert_vitals.core_temp_c
        );
        assert!(desert_vitals.thirst > 15.0);
    }

    #[test]
    fn crop_plot_irrigation_sunlight_growth_harvest_and_perishable_spoilage() {
        let cat = test_catalog();
        let wheat = CropSpec::standard("wheat", "wheat_seed", "wheat_harvest", 3, 100.0);

        let mut plot = CropPlot::new("plot_01");
        plot.plant(&wheat).unwrap();
        plot.water(0.8);
        plot.fertilize(0.7);
        assert_eq!(plot.stage, CropStage::Seed);

        let o1 = plot.tick(40.0, 0.0, 1.0, 22.0, &wheat).unwrap();
        assert_eq!(o1.current_stage, CropStage::Sprout);

        let o2 = plot.tick(35.0, 0.2, 1.0, 22.0, &wheat).unwrap();
        assert_eq!(o2.current_stage, CropStage::Mature);

        let o3 = plot.tick(40.0, 0.2, 1.0, 22.0, &wheat).unwrap();
        assert_eq!(o3.current_stage, CropStage::Harvestable);

        let yield_stack = plot.harvest(&wheat).unwrap();
        assert_eq!(yield_stack.item_id, "wheat_harvest");
        assert!(yield_stack.quantity >= 4);
        assert_eq!(plot.stage, CropStage::Empty);

        // Drought withering: unwatered plot dries out and withers cleanly.
        let mut dry_plot = CropPlot::new("plot_dry");
        dry_plot.plant(&wheat).unwrap();
        dry_plot.tick(130.0, 0.0, 1.0, 30.0, &wheat).unwrap();
        assert_eq!(dry_plot.stage, CropStage::Withered);
        dry_plot.clear_withered().unwrap();
        assert_eq!(dry_plot.stage, CropStage::Empty);

        // PerishableTracker: Ambient spoils much faster than PoweredFreezer.
        let mut inv = Inventory::new(8, 50.0);
        inv.add_item("wheat_harvest", yield_stack.quantity, &cat)
            .unwrap();
        let mut ambient_tracker = PerishableTracker::new();
        ambient_tracker.register("wheat_harvest", yield_stack.quantity, 100.0);
        let mut freezer_tracker = PerishableTracker::new();
        let freezer_id = freezer_tracker.register("wheat_harvest", yield_stack.quantity, 100.0);

        let rep_amb = ambient_tracker.tick(120.0, 22.0, StoragePreservation::Ambient);
        assert_eq!(rep_amb.newly_spoiled.len(), 1);
        let rep_frz = freezer_tracker.tick(120.0, 22.0, StoragePreservation::PoweredFreezer);
        assert!(rep_frz.newly_spoiled.is_empty());
        assert_eq!(
            freezer_tracker.entries[&freezer_id].state,
            SpoilageState::Fresh
        );

        ambient_tracker
            .purge_spoiled_from_inventory(&mut inv, &cat, Some("spoiled_food"))
            .unwrap();
        assert_eq!(inv.count("wheat_harvest"), 0);
        assert_eq!(inv.count("spoiled_food"), yield_stack.quantity);
    }

    #[test]
    fn faction_spillover_vendor_scarcity_inflation_discount_and_buyback() {
        let cat = test_catalog();
        let mut standings = FactionStandingMatrix::new();
        standings.register_faction("Order", "Order of Dawn", 0);
        standings.register_faction("Merchants", "Market Guild", 0);
        standings.register_faction("Chaos", "Chaos Raiders", 0);
        standings.set_mutual_relation("Order", "Merchants", 0.50);
        standings.set_mutual_relation("Order", "Chaos", -0.60);

        // Helping Order (+1000) ripples +500 to Merchants and -600 to Chaos (now Hostile).
        let rep = standings.adjust_reputation("Order", 1000).unwrap();
        assert_eq!(rep.changes.len(), 3);
        assert_eq!(standings.standing("Order"), Some(1000));
        assert_eq!(standings.tier("Order"), ReputationTier::Honored);
        assert_eq!(standings.standing("Merchants"), Some(500));
        assert_eq!(standings.tier("Merchants"), ReputationTier::Friendly);
        assert_eq!(standings.standing("Chaos"), Some(-600));
        assert_eq!(standings.tier("Chaos"), ReputationTier::Hostile);

        // Hostile vendor refuses trade.
        let mut chaos_shop =
            DynamicVendorShop::new("chaos_smith", "Raider Smith", Some("Chaos".into()), 5000);
        chaos_shop.add_stock(VendorStockEntry::new("iron_sword", 100, 5, 5));
        assert!(matches!(
            chaos_shop.quote_buy_unit_price("iron_sword", &standings),
            Err(BuildingSurvivalError::HostileFaction(_))
        ));

        // Neutral vs Friendly vs Honored discount + scarcity inflation.
        let mut neutral_standings = FactionStandingMatrix::new();
        neutral_standings.register_faction("Merchants", "Market Guild", 0);

        let mut shop = DynamicVendorShop::new(
            "market_apothecary",
            "Quays Apothecary",
            Some("Merchants".into()),
            5000,
        );
        shop.add_stock(VendorStockEntry::new("health_potion", 100, 10, 10));

        let neutral_full_price = shop
            .quote_buy_unit_price("health_potion", &neutral_standings)
            .unwrap();
        let friendly_full_price = shop
            .quote_buy_unit_price("health_potion", &standings)
            .unwrap();
        assert_eq!(neutral_full_price, 100);
        assert_eq!(friendly_full_price, 90); // 100 * 1.0 * 0.90 (Friendly)

        // Buying 8 of 10 potions triggers scarcity inflation on remaining 2!
        let mut inv = Inventory::new(10, 50.0);
        let mut ledger = SaveLedger::new();
        ledger.gold = 5000;
        let gold_before = ledger.gold;
        let receipt = shop
            .buy_from_vendor("health_potion", 8, &mut inv, &mut ledger, &cat, &standings)
            .unwrap();
        assert_eq!(receipt.quantity, 8);
        assert_eq!(ledger.gold, gold_before - receipt.total_gold);
        let scarce_price = shop
            .quote_buy_unit_price("health_potion", &standings)
            .unwrap();
        assert!(
            scarce_price > friendly_full_price * 2,
            "expected strong scarcity inflation when 2/10 left, got {}",
            scarce_price
        );

        // Selling an iron sword records an exact-price buyback entry; player can buy back losslessly.
        inv.add_item("iron_sword", 1, &cat).unwrap();
        let sell_receipt = shop
            .sell_to_vendor("iron_sword", 1, &mut inv, &mut ledger, &cat, &standings)
            .unwrap();
        assert_eq!(inv.count("iron_sword"), 0);
        let entry_id = shop.buyback_ledger[0].entry_id;
        let buyback_receipt = shop
            .buyback(entry_id, 1, &mut inv, &mut ledger, &cat, &standings)
            .unwrap();
        assert_eq!(buyback_receipt.total_gold, sell_receipt.total_gold);
        assert_eq!(inv.count("iron_sword"), 1);
        assert!(shop.buyback_ledger.is_empty());
    }

    #[test]
    fn fast_travel_network_gates_discovery_combat_encumbrance_and_faction_and_serde_roundtrip() {
        let cat = test_catalog();
        let mut standings = FactionStandingMatrix::new();
        standings.register_faction("Order", "Order of Dawn", 300); // Friendly
        standings.register_faction("Chaos", "Chaos Raiders", -700); // Hostile

        let mut net = FastTravelNetwork::new();
        let mut citadel = FastTravelBeacon::new(
            "order_citadel",
            "Dawn Citadel",
            "Area.Highlands",
            [1000.0, 0.0, 0.0],
            false,
        );
        citadel.faction_id = Some("Order".into());
        citadel.min_reputation_tier = Some(ReputationTier::Friendly);
        net.register_beacon(citadel);

        let mut raider_camp = FastTravelBeacon::new(
            "raider_camp",
            "Ash Camp",
            "Area.Lowlands",
            [200.0, 0.0, 0.0],
            true,
        );
        raider_camp.faction_id = Some("Chaos".into());
        net.register_beacon(raider_camp);

        let mut inv = Inventory::new(4, 10.0);
        let mut ledger = SaveLedger::new();
        ledger.gold = 500;
        let ctx = TravelContext::default();

        // Undiscovered beacon blocked.
        assert_eq!(
            net.quote_travel("order_citadel", &ctx, &inv, &cat, &standings)
                .unwrap_err(),
            BuildingSurvivalError::BeaconUndiscovered("order_citadel".into())
        );
        net.discover_beacon("order_citadel").unwrap();

        // Hostile beacon blocked.
        assert_eq!(
            net.quote_travel("raider_camp", &ctx, &inv, &cat, &standings)
                .unwrap_err(),
            BuildingSurvivalError::HostileFaction("Chaos".into())
        );

        // Combat blocked.
        let combat_ctx = TravelContext {
            in_combat: true,
            ..ctx
        };
        assert_eq!(
            net.quote_travel("order_citadel", &combat_ctx, &inv, &cat, &standings)
                .unwrap_err(),
            BuildingSurvivalError::FastTravelBlockedInCombat
        );

        // Overencumbered blocked (simulate max_weight lowered below carried weight).
        inv.add_item("stone_block", 8, &cat).unwrap(); // 8.0 kg
        inv.max_weight = 5.0;
        assert!(matches!(
            net.quote_travel("order_citadel", &ctx, &inv, &cat, &standings),
            Err(BuildingSurvivalError::FastTravelOverencumbered { .. })
        ));

        // Perk override allows travel while overencumbered and deducts faction-discounted gold.
        let perk_ctx = TravelContext {
            perk_allow_overencumbered: true,
            ..ctx
        };
        let receipt = net
            .travel_to(
                "order_citadel",
                &perk_ctx,
                &inv,
                &mut ledger,
                &cat,
                &standings,
            )
            .unwrap();
        // Base 10 + 1000 * 0.05 = 60, times 0.90 Friendly discount = 54 gold.
        assert_eq!(receipt.gold_spent, 54);
        assert_eq!(ledger.gold, 446);
        assert_eq!(receipt.destination_position, [1000.0, 0.0, 0.0]);

        // Deterministic JSON serde round-trip on core subsystems.
        let graph = BuildGridGraph::new();
        let g_json = serde_json::to_string(&graph).unwrap();
        assert_eq!(
            serde_json::from_str::<BuildGridGraph>(&g_json).unwrap(),
            graph
        );
        let s_json = serde_json::to_string(&standings).unwrap();
        assert_eq!(
            serde_json::from_str::<FactionStandingMatrix>(&s_json).unwrap(),
            standings
        );
        let n_json = serde_json::to_string(&net).unwrap();
        assert_eq!(
            serde_json::from_str::<FastTravelNetwork>(&n_json).unwrap(),
            net
        );
    }

    #[test]
    fn building_damage_repair_rotate_and_shelter_coverage_coupling() {
        let mut graph = BuildGridGraph::new();
        let f0 = graph
            .place_foundation(GridCoord::new(0, 0, 0), BuildMaterial::Stone)
            .unwrap();
        let w_n = graph
            .place_wall(
                GridCoord::new(0, 0, 0),
                CardinalDir::North,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let _w_e = graph
            .place_wall(
                GridCoord::new(0, 0, 0),
                CardinalDir::East,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let _w_s = graph
            .place_wall(
                GridCoord::new(0, 0, 0),
                CardinalDir::South,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let _w_w = graph
            .place_wall(
                GridCoord::new(0, 0, 0),
                CardinalDir::West,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let roof = graph
            .place_roof(
                GridCoord::new(0, 1, 0),
                CardinalDir::North,
                BuildMaterial::Wood,
            )
            .unwrap();

        graph.rotate_piece(roof, CardinalDir::East).unwrap();
        assert_eq!(graph.piece(roof).unwrap().facing, CardinalDir::East);

        // Full 4-wall + roof enclosure grants 1.0 shelter coverage.
        let shelter = graph.shelter_coverage_at(GridCoord::new(0, 0, 0));
        assert!((shelter - 1.0).abs() < 1e-6);

        // Damage and repair wall w_n, then destroy f0 via structural damage -> collapses whole shelter.
        let partial = graph.damage_piece(w_n, 100.0).unwrap();
        assert!(!partial.destroyed);
        assert!((partial.remaining_hp - 150.0).abs() < 1e-6);
        let repaired = graph.repair_piece(w_n, 75.0).unwrap();
        assert!((repaired - 225.0).abs() < 1e-6);

        let lethal = graph.damage_piece(f0, 600.0).unwrap();
        assert!(lethal.destroyed);
        let collapse = lethal.collapse.unwrap();
        assert_eq!(collapse.collapsed_pieces.len(), 6);
        assert_eq!(graph.piece_count(), 0);
        assert!((graph.shelter_coverage_at(GridCoord::new(0, 0, 0))).abs() < 1e-6);
    }

    #[test]
    fn crop_overripe_wither_regrow_and_vendor_category_restock_partial_buyback() {
        let cat = test_catalog();
        let mut berry = CropSpec::standard("berry", "berry_seed", "wheat_harvest", 2, 50.0);
        berry.regrows_after_harvest = true;
        berry.harvest_window_seconds = 30.0;

        let mut plot = CropPlot::new("berry_bed");
        plot.plant(&berry).unwrap();
        plot.water(1.0);
        // Freezing temperature halts growth cleanly.
        let frozen = plot.tick(25.0, 0.0, 1.0, -2.0, &berry).unwrap();
        assert!(!frozen.grew_this_tick);
        assert_eq!(frozen.current_stage, CropStage::Seed);

        // Warm sun matures to Harvestable, then harvesting regrows from Mature.
        plot.water(1.0);
        plot.tick(60.0, 0.0, 1.0, 22.0, &berry).unwrap();
        assert_eq!(plot.stage, CropStage::Harvestable);
        let first_harvest = plot.harvest(&berry).unwrap();
        assert!(first_harvest.quantity >= 2);
        assert_eq!(plot.stage, CropStage::Mature);

        // Re-grow to Harvestable, then let harvest window expire -> Withered.
        plot.water(1.0);
        plot.tick(30.0, 0.0, 1.0, 22.0, &berry).unwrap();
        assert_eq!(plot.stage, CropStage::Harvestable);
        plot.tick(35.0, 0.0, 1.0, 22.0, &berry).unwrap();
        assert_eq!(plot.stage, CropStage::Withered);

        // Vendor category filtering, restock_cycle, and partial buyback + non-bouncing 1-hop spillover.
        let mut standings = FactionStandingMatrix::new();
        standings.register_faction("A", "Faction A", 0);
        standings.register_faction("B", "Faction B", 0);
        standings.set_mutual_relation("A", "B", 0.5);
        standings.adjust_reputation("A", 200).unwrap();
        // Verify A did NOT bounce back via B -> A!
        assert_eq!(standings.standing("A"), Some(200));
        assert_eq!(standings.standing("B"), Some(100));

        let mut shop = DynamicVendorShop::new("armorer", "Armorer", Some("A".into()), 10_000);
        shop.accepted_categories.insert(ItemCategory::Weapon);
        shop.add_stock(VendorStockEntry::new("iron_sword", 200, 2, 10));

        let mut inv = Inventory::new(10, 100.0);
        let mut ledger = SaveLedger::new();
        ledger.gold = 2000;
        inv.add_item("health_potion", 1, &cat).unwrap();
        assert!(matches!(
            shop.sell_to_vendor("health_potion", 1, &mut inv, &mut ledger, &cat, &standings),
            Err(BuildingSurvivalError::VendorItemRejected { .. })
        ));

        inv.add_item("iron_sword", 3, &cat).unwrap();
        shop.sell_to_vendor("iron_sword", 3, &mut inv, &mut ledger, &cat, &standings)
            .unwrap();
        let entry_id = shop.buyback_ledger[0].entry_id;
        shop.buyback(entry_id, 1, &mut inv, &mut ledger, &cat, &standings)
            .unwrap();
        assert_eq!(inv.count("iron_sword"), 1);
        assert_eq!(shop.buyback_ledger[0].quantity, 2);

        // Restock moves stock from current (4) toward target (10).
        let before_restock = shop.stock["iron_sword"].current_stock;
        shop.restock_cycle();
        assert!(shop.stock["iron_sword"].current_stock > before_restock);
    }

    fn quadratic_stability_oracle(graph: &BuildGridGraph) -> BTreeMap<u64, f64> {
        let mut best: BTreeMap<u64, f64> = BTreeMap::new();
        let mut heap: BinaryHeap<StabilityNode> = BinaryHeap::new();
        for (&id, piece) in &graph.pieces {
            if piece.is_grounded {
                best.insert(id, 1.0);
                heap.push(StabilityNode {
                    stability: 1.0,
                    piece_id: id,
                });
            }
        }
        while let Some(StabilityNode {
            stability,
            piece_id,
        }) = heap.pop()
        {
            if stability < best.get(&piece_id).copied().unwrap_or(0.0)
                || stability < graph.config.min_stability
            {
                continue;
            }
            let Some(supporter) = graph.pieces.get(&piece_id) else {
                continue;
            };
            for (&dep_id, dep_piece) in &graph.pieces {
                if dep_id == piece_id
                    || dep_piece.is_grounded
                    || !BuildGridGraph::can_support(supporter, dep_piece)
                {
                    continue;
                }
                let next_stab = (stability - dep_piece.material.stability_loss()).max(0.0);
                let cur_best = best.get(&dep_id).copied().unwrap_or(0.0);
                if next_stab > cur_best {
                    best.insert(dep_id, next_stab);
                    if next_stab >= graph.config.min_stability {
                        heap.push(StabilityNode {
                            stability: next_stab,
                            piece_id: dep_id,
                        });
                    }
                }
            }
        }
        best
    }

    #[test]
    fn stability_solver_matches_quadratic_oracle_across_all_slot_types() {
        let mut g = BuildGridGraph::new();
        for x in 0..4 {
            for z in 0..4 {
                let mat = match (x + z) % 3 {
                    0 => BuildMaterial::Metal,
                    1 => BuildMaterial::Stone,
                    _ => BuildMaterial::Wood,
                };
                g.place_foundation(GridCoord::new(x, 0, z), mat).unwrap();
            }
        }
        for x in 0..4 {
            for z in 0..4 {
                let _ = g.place_wall(
                    GridCoord::new(x, 0, z),
                    CardinalDir::North,
                    BuildMaterial::Stone,
                    false,
                );
                let _ = g.place_wall(
                    GridCoord::new(x, 0, z),
                    CardinalDir::West,
                    BuildMaterial::Wood,
                    false,
                );
                let _ = g.place_corner_pillar(
                    GridCoord::new(x, 0, z),
                    CornerDir::NorthWest,
                    BuildMaterial::Metal,
                    false,
                );
                let _ = g.place_center_pillar(
                    GridCoord::new(x, 0, z),
                    BuildMaterial::Stone,
                    false,
                );
                if (x + z) % 2 == 0 {
                    let _ = g.place_stairs(
                        GridCoord::new(x, 0, z),
                        CardinalDir::East,
                        BuildMaterial::Metal,
                    );
                }
            }
        }
        for x in 0..4 {
            for z in 0..4 {
                let _ = g.place_floor(GridCoord::new(x, 1, z), BuildMaterial::Stone);
            }
        }
        for x in 0..4 {
            for z in 0..4 {
                let _ = g.place_wall(
                    GridCoord::new(x, 1, z),
                    CardinalDir::South,
                    BuildMaterial::Wood,
                    false,
                );
                let _ = g.place_wall(
                    GridCoord::new(x, 1, z),
                    CardinalDir::East,
                    BuildMaterial::Metal,
                    false,
                );
                let _ = g.place_corner_pillar(
                    GridCoord::new(x, 1, z),
                    CornerDir::SouthEast,
                    BuildMaterial::Stone,
                    false,
                );
                let _ = g.place_center_pillar(
                    GridCoord::new(x, 1, z),
                    BuildMaterial::Metal,
                    false,
                );
                if (x + z) % 2 == 0 {
                    let _ = g.place_stairs(
                        GridCoord::new(x, 1, z),
                        CardinalDir::East,
                        BuildMaterial::Metal,
                    );
                }
                let _ = g.place_roof(
                    GridCoord::new(x, 2, z),
                    CardinalDir::North,
                    BuildMaterial::Wood,
                );
            }
        }
        // Also step a roof up to y=3 to exercise Roof(y) -> Roof(y+1) support.
        let _ = g.place_roof(
            GridCoord::new(0, 3, 0),
            CardinalDir::North,
            BuildMaterial::Metal,
        );

        // Verify bijectivity of both O(1) neighbor enumerators against `can_support`.
        for (&sid, sup) in &g.pieces {
            let mut out_set = BTreeSet::new();
            BuildGridGraph::for_each_supported_slot(sup.slot, sup.kind, |s| {
                if let Some(&did) = g.slot_index.get(&s)
                    && did != sid
                    && BuildGridGraph::can_support(sup, &g.pieces[&did])
                {
                    out_set.insert(did);
                }
            });
            for (&did, dep) in &g.pieces {
                let expected = sid != did && BuildGridGraph::can_support(sup, dep);
                assert_eq!(out_set.contains(&did), expected, "supported mismatch {sid}->{did}");
            }
        }
        for (&did, dep) in &g.pieces {
            let mut sup_set = BTreeSet::new();
            BuildGridGraph::for_each_supporter_slot(dep.slot, dep.kind, |s| {
                if let Some(&sid) = g.slot_index.get(&s)
                    && sid != did
                    && BuildGridGraph::can_support(&g.pieces[&sid], dep)
                {
                    sup_set.insert(sid);
                }
            });
            for (&sid, sup) in &g.pieces {
                let expected = sid != did && BuildGridGraph::can_support(sup, dep);
                assert_eq!(sup_set.contains(&sid), expected, "supporter mismatch {sid}->{did}");
            }
        }

        // Incremental place_piece stabilities AND fast solve_stability_map() must match oracle bit-for-bit.
        let oracle = quadratic_stability_oracle(&g);
        let fast = g.solve_stability_map();
        assert_eq!(oracle.len(), fast.len());
        for (&id, &expected) in &oracle {
            assert_eq!(fast[&id].to_bits(), expected.to_bits(), "fast mismatch on {id}");
            assert_eq!(
                g.piece(id).unwrap().stability.to_bits(),
                expected.to_bits(),
                "incremental mismatch on {id}"
            );
        }

        // Check extreme i32 coordinates do not panic from overflow.
        let edge_slot = SnapSlot::Floor(GridCoord::new(i32::MAX, i32::MIN, i32::MAX));
        let mut count = 0usize;
        BuildGridGraph::for_each_supported_slot(edge_slot, BuildPieceKind::Foundation, |_| {
            count += 1;
        });
        BuildGridGraph::for_each_supporter_slot(edge_slot, BuildPieceKind::FloorCeiling, |_| {
            count += 1;
        });
        assert!(count > 0);

        // Skipped cache keeps PartialEq true and refreshes cleanly on config.min_stability change.
        let mut decoded = g.clone();
        decoded.last_min_stability = CachedMinStability(None);
        assert_eq!(g, decoded);
        decoded.config.min_stability = 0.50;
        let _ = decoded.place_floor(GridCoord::new(4, 0, 0), BuildMaterial::Stone);
        let oracle2 = quadratic_stability_oracle(&decoded);
        for (&id, &expected) in &oracle2 {
            assert_eq!(
                decoded.piece(id).unwrap().stability.to_bits(),
                expected.to_bits()
            );
        }
    }

    /// Deterministic realistic multi-story base plan (foundations, pillars, walls, floors,
    /// bridges, cantilevers, stairs, and roofs) of exact size `target_n`.
    fn build_realistic_base_plan(target_n: usize) -> (Vec<BuildPiecePlacement>, Vec<SnapSlot>) {
        let mut plan = Vec::with_capacity(target_n + 64);
        let mut key_foundations = Vec::new();
        let mut occupied = BTreeSet::new();

        fn push_if_free(
            plan: &mut Vec<BuildPiecePlacement>,
            occupied: &mut BTreeSet<SnapSlot>,
            p: BuildPiecePlacement,
        ) {
            if occupied.insert(p.slot) {
                plan.push(p);
            }
        }

        let mut mod_idx = 0i32;
        while plan.len() < target_n {
            let bx = mod_idx * 4;
            let mat_primary = if mod_idx % 3 == 1 {
                BuildMaterial::Stone
            } else {
                BuildMaterial::Metal
            };
            let mat_upper = if mod_idx % 3 == 1 {
                BuildMaterial::Wood
            } else {
                BuildMaterial::Stone
            };

            // Ground foundations (y = 0) at x = bx..bx+3; x = bx+3 is a bridge span!
            for dx in 0..3 {
                for dz in 0..3 {
                    if dx == 1 && dz == 1 && mod_idx % 2 == 1 {
                        continue;
                    }
                    let slot = SnapSlot::floor(bx + dx, 0, dz);
                    if dx == 0 && dz == 0 {
                        key_foundations.push(slot);
                    }
                    push_if_free(
                        &mut plan,
                        &mut occupied,
                        BuildPiecePlacement::new(
                            BuildPieceKind::Foundation,
                            mat_primary,
                            slot,
                            true,
                        ),
                    );
                }
            }

            // Story 0 walls, corner pillars, center pillars, and stairs.
            for dx in 0..3 {
                for dz in 0..3 {
                    let c = GridCoord::new(bx + dx, 0, dz);
                    if dx == 0 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Wall,
                                mat_primary,
                                SnapSlot::wall(c, CardinalDir::West),
                                false,
                            )
                            .with_facing(CardinalDir::West),
                        );
                    }
                    if dx == 2 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Wall,
                                mat_primary,
                                SnapSlot::wall(c, CardinalDir::East),
                                false,
                            )
                            .with_facing(CardinalDir::East),
                        );
                    }
                    if dz == 0 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Wall,
                                mat_primary,
                                SnapSlot::wall(c, CardinalDir::North),
                                false,
                            )
                            .with_facing(CardinalDir::North),
                        );
                    }
                    if dz == 2 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Wall,
                                mat_primary,
                                SnapSlot::wall(c, CardinalDir::South),
                                false,
                            )
                            .with_facing(CardinalDir::South),
                        );
                    }
                    push_if_free(
                        &mut plan,
                        &mut occupied,
                        BuildPiecePlacement::new(
                            BuildPieceKind::Pillar,
                            mat_primary,
                            SnapSlot::corner_pillar(c, CornerDir::NorthWest),
                            false,
                        ),
                    );
                    if (dx + dz) % 2 == 0 && !(dx == 1 && dz == 1 && mod_idx % 2 == 1) {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Pillar,
                                mat_primary,
                                SnapSlot::CenterPillar(c),
                                false,
                            ),
                        );
                    } else if dx == 0 && dz == 1 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Stairs,
                                mat_primary,
                                SnapSlot::Interior(c),
                                false,
                            )
                            .with_facing(CardinalDir::East),
                        );
                    }
                }
            }

            // Story 1 floors, cantilevers, and bridge span at x = bx + 3.
            for dx in 0..3 {
                for dz in 0..3 {
                    push_if_free(
                        &mut plan,
                        &mut occupied,
                        BuildPiecePlacement::new(
                            BuildPieceKind::FloorCeiling,
                            mat_primary,
                            SnapSlot::floor(bx + dx, 1, dz),
                            false,
                        ),
                    );
                }
            }
            for dx in 0..2 {
                push_if_free(
                    &mut plan,
                    &mut occupied,
                    BuildPiecePlacement::new(
                        BuildPieceKind::FloorCeiling,
                        mat_upper,
                        SnapSlot::floor(bx + dx, 1, 3),
                        false,
                    ),
                );
                push_if_free(
                    &mut plan,
                    &mut occupied,
                    BuildPiecePlacement::new(
                        BuildPieceKind::FloorCeiling,
                        BuildMaterial::Wood,
                        SnapSlot::floor(bx + dx, 1, 4),
                        false,
                    ),
                );
            }
            for dz in 0..3 {
                push_if_free(
                    &mut plan,
                    &mut occupied,
                    BuildPiecePlacement::new(
                        BuildPieceKind::FloorCeiling,
                        BuildMaterial::Metal,
                        SnapSlot::floor(bx + 3, 1, dz),
                        false,
                    ),
                );
            }

            // Story 1 walls, pillars, stairs.
            for dx in 0..3 {
                for dz in 0..3 {
                    let c = GridCoord::new(bx + dx, 1, dz);
                    if dz == 0 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Wall,
                                mat_upper,
                                SnapSlot::wall(c, CardinalDir::North),
                                false,
                            )
                            .with_facing(CardinalDir::North),
                        );
                    }
                    if dz == 2 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Wall,
                                mat_upper,
                                SnapSlot::wall(c, CardinalDir::South),
                                false,
                            )
                            .with_facing(CardinalDir::South),
                        );
                    }
                    if dx == 0 && (dz == 0 || dz == 2) {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Pillar,
                                mat_primary,
                                SnapSlot::corner_pillar(c, CornerDir::NorthWest),
                                false,
                            ),
                        );
                    }
                    if dx == 1 && dz == 1 {
                        push_if_free(
                            &mut plan,
                            &mut occupied,
                            BuildPiecePlacement::new(
                                BuildPieceKind::Stairs,
                                mat_upper,
                                SnapSlot::Interior(c),
                                false,
                            )
                            .with_facing(CardinalDir::North),
                        );
                    }
                }
            }

            // Story 2 floors + roofs + roof cantilever eaves.
            for dx in 0..3 {
                for dz in 0..3 {
                    push_if_free(
                        &mut plan,
                        &mut occupied,
                        BuildPiecePlacement::new(
                            BuildPieceKind::FloorCeiling,
                            mat_upper,
                            SnapSlot::floor(bx + dx, 2, dz),
                            false,
                        ),
                    );
                    push_if_free(
                        &mut plan,
                        &mut occupied,
                        BuildPiecePlacement::new(
                            BuildPieceKind::Roof,
                            BuildMaterial::Wood,
                            SnapSlot::roof(bx + dx, 2, dz),
                            false,
                        )
                        .with_facing(CardinalDir::North),
                    );
                }
                push_if_free(
                    &mut plan,
                    &mut occupied,
                    BuildPiecePlacement::new(
                        BuildPieceKind::Roof,
                        BuildMaterial::Wood,
                        SnapSlot::roof(bx + dx, 2, 3),
                        false,
                    )
                    .with_facing(CardinalDir::South),
                );
            }

            mod_idx += 1;
        }

        plan.truncate(target_n);
        (plan, key_foundations)
    }

    /// Reference Bet R1 (`origin/master` #1323): BTreeMap lattice-neighbor lookup + BinaryHeap.
    fn bet_r1_btree_solve(graph: &BuildGridGraph) -> BTreeMap<u64, f64> {
        let mut best: BTreeMap<u64, f64> = BTreeMap::new();
        let mut heap: BinaryHeap<StabilityNode> = BinaryHeap::new();
        for (&id, piece) in &graph.pieces {
            if piece.is_grounded {
                best.insert(id, 1.0);
                heap.push(StabilityNode {
                    stability: 1.0,
                    piece_id: id,
                });
            }
        }
        let min_stability = graph.config.min_stability;
        while let Some(StabilityNode {
            stability,
            piece_id,
        }) = heap.pop()
        {
            if stability < best.get(&piece_id).copied().unwrap_or(0.0) || stability < min_stability {
                continue;
            }
            let Some(supporter) = graph.pieces.get(&piece_id) else {
                continue;
            };
            BuildGridGraph::for_each_supported_slot(supporter.slot, supporter.kind, |dep_slot| {
                let Some(&dep_id) = graph.slot_index.get(&dep_slot) else {
                    return;
                };
                if dep_id == piece_id {
                    return;
                }
                let Some(dep_piece) = graph.pieces.get(&dep_id) else {
                    return;
                };
                if dep_piece.is_grounded || !BuildGridGraph::can_support(supporter, dep_piece) {
                    return;
                }
                let next_stab = (stability - dep_piece.material.stability_loss()).max(0.0);
                let cur_best = best.get(&dep_id).copied().unwrap_or(0.0);
                if next_stab > cur_best {
                    best.insert(dep_id, next_stab);
                    if next_stab >= min_stability {
                        heap.push(StabilityNode {
                            stability: next_stab,
                            piece_id: dep_id,
                        });
                    }
                }
            });
        }
        best
    }

    /// Reference Bet R2 (Dense slab + open-addressed FxHash `SlotTable` + dense `BinaryHeap`,
    /// probing candidate lattice slots on the fly without maintained inline adjacency).
    fn bet_r2_dense_heap_solve(graph: &BuildGridGraph) -> Vec<f64> {
        #[derive(Clone, Copy, PartialEq)]
        struct DenseHeapEntry {
            stability: f64,
            idx: u32,
        }
        impl Eq for DenseHeapEntry {}
        impl Ord for DenseHeapEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.stability
                    .total_cmp(&other.stability)
                    .then_with(|| other.idx.cmp(&self.idx))
            }
        }
        impl PartialOrd for DenseHeapEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let n = graph.cache.nodes.len();
        let mut best = vec![0.0_f64; n];
        let mut heap: BinaryHeap<DenseHeapEntry> = BinaryHeap::new();
        for (i, node) in graph.cache.nodes.iter().enumerate() {
            if node.is_grounded {
                best[i] = 1.0;
                heap.push(DenseHeapEntry {
                    stability: 1.0,
                    idx: i as u32,
                });
            }
        }
        let min_stability = graph.config.min_stability;
        while let Some(DenseHeapEntry { stability, idx }) = heap.pop() {
            let u = idx as usize;
            if stability < best[u] || stability < min_stability {
                continue;
            }
            let sup = graph.cache.nodes[u];
            BuildGridGraph::for_each_supported_slot(sup.slot, sup.kind, |dep_slot| {
                let Some(dep_u32) = graph.cache.slot_to_idx.get(dep_slot) else {
                    return;
                };
                if dep_u32 == idx {
                    return;
                }
                let dep = dep_u32 as usize;
                let dep_node = graph.cache.nodes[dep];
                if dep_node.is_grounded
                    || !BuildGridGraph::can_support_meta(
                        sup.slot,
                        sup.kind,
                        dep_node.slot,
                        dep_node.kind,
                    )
                {
                    return;
                }
                let next_stab = (stability - dep_node.material.stability_loss()).max(0.0);
                if next_stab > best[dep] {
                    best[dep] = next_stab;
                    if next_stab >= min_stability {
                        heap.push(DenseHeapEntry {
                            stability: next_stab,
                            idx: dep_u32,
                        });
                    }
                }
            });
        }
        best
    }

    /// Reference `B0` quadratic oracle recompute & collapse (mutating a cloned reference graph).
    fn oracle_recompute_and_collapse(graph: &mut BuildGridGraph) -> CollapseReport {
        let stability_map = quadratic_stability_oracle(graph);
        let mut to_collapse: Vec<(u64, f64, i32)> = Vec::new();
        for (&id, piece) in &mut graph.pieces {
            let prev = piece.stability;
            let next = stability_map.get(&id).copied().unwrap_or(0.0);
            if next < graph.config.min_stability {
                to_collapse.push((id, prev, BuildGridGraph::slot_level(piece.slot)));
            } else {
                piece.stability = next;
            }
        }
        to_collapse.sort_by(|(id_a, stab_a, y_a), (id_b, stab_b, y_b)| {
            y_b.cmp(y_a)
                .then_with(|| stab_a.total_cmp(stab_b))
                .then_with(|| id_a.cmp(id_b))
        });
        let mut collapsed_pieces = Vec::with_capacity(to_collapse.len());
        for (id, prev_stab, _) in to_collapse {
            if let Some(piece) = graph.pieces.remove(&id) {
                graph.slot_index.remove(&piece.slot);
                let salvage = piece.salvage(graph.config.salvage_ratio);
                collapsed_pieces.push(CollapsedPiece {
                    id: piece.id,
                    kind: piece.kind,
                    material: piece.material,
                    slot: piece.slot,
                    previous_stability: prev_stab,
                    salvage,
                });
            }
        }
        let total_salvage = BuildGridGraph::aggregate_salvage(&collapsed_pieces);
        CollapseReport {
            directly_destroyed_id: None,
            collapsed_pieces,
            total_salvage,
        }
    }

    fn oracle_destroy_piece(
        graph: &mut BuildGridGraph,
        piece_id: u64,
    ) -> Result<CollapseReport, BuildingSurvivalError> {
        let removed = graph
            .pieces
            .remove(&piece_id)
            .ok_or(BuildingSurvivalError::UnknownBuildPiece(piece_id))?;
        graph.slot_index.remove(&removed.slot);
        let mut report = CollapseReport {
            directly_destroyed_id: Some(piece_id),
            ..CollapseReport::default()
        };
        let salvage = removed.salvage(graph.config.salvage_ratio);
        report.collapsed_pieces.push(CollapsedPiece {
            id: removed.id,
            kind: removed.kind,
            material: removed.material,
            slot: removed.slot,
            previous_stability: removed.stability,
            salvage,
        });
        let cascade = oracle_recompute_and_collapse(graph);
        report.collapsed_pieces.extend(cascade.collapsed_pieces);
        report.total_salvage = BuildGridGraph::aggregate_salvage(&report.collapsed_pieces);
        Ok(report)
    }

    #[test]
    fn slot_table_and_id_table_backward_shift_stress_parity() {
        let mut st = SlotTable::default();
        let mut st_ref: BTreeMap<SnapSlot, u32> = BTreeMap::new();
        let mut it = IdTable::default();
        let mut it_ref: BTreeMap<u64, u32> = BTreeMap::new();

        let mut rng = 0x5EED_CAFE_BABE_1234_u64;
        let mut next_u64 = || -> u64 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };

        for step in 0..4_000u32 {
            let r = next_u64();
            let x = ((r & 0x1F) as i32) - 16;
            let y = (((r >> 5) & 0x07) as i32) - 2;
            let z = (((r >> 8) & 0x1F) as i32) - 16;
            let slot = match (r >> 13) % 6 {
                0 => SnapSlot::floor(x, y, z),
                1 => SnapSlot::Wall {
                    x,
                    y,
                    z,
                    axis: EdgeAxis::AlongX,
                },
                2 => SnapSlot::Wall {
                    x,
                    y,
                    z,
                    axis: EdgeAxis::AlongZ,
                },
                3 => SnapSlot::CornerPillar { x, y, z },
                4 => SnapSlot::center_pillar(x, y, z),
                _ => SnapSlot::roof(x, y, z),
            };
            let id = (r >> 20) & 0x3FF;
            if (r >> 16) & 3 == 0 {
                assert_eq!(st.remove(slot), st_ref.remove(&slot));
                assert_eq!(it.remove(id), it_ref.remove(&id));
            } else {
                st.insert(slot, step);
                st_ref.insert(slot, step);
                it.insert(id, step);
                it_ref.insert(id, step);
            }
            assert_eq!(st.len, st_ref.len());
            assert_eq!(it.len, it_ref.len());
            assert_eq!(st.get(slot), st_ref.get(&slot).copied());
            assert_eq!(it.get(id), it_ref.get(&id).copied());
        }

        for (&k, &v) in &st_ref {
            assert_eq!(st.get(k), Some(v));
        }
        for (&k, &v) in &it_ref {
            assert_eq!(it.get(k), Some(v));
        }
    }

    #[test]
    fn randomized_multi_piece_operations_match_quadratic_oracle_bit_for_bit() {
        let (plan, _) = build_realistic_base_plan(220);
        let mut fast = BuildGridGraph::new();
        let mut oracle = BuildGridGraph::new();

        let assert_graphs_bit_exact = |a: &BuildGridGraph, b: &BuildGridGraph, ctx: &str| {
            assert_eq!(a.piece_count(), b.piece_count(), "{ctx}: piece_count");
            let oracle_map = quadratic_stability_oracle(b);
            let fast_map = a.solve_stability_map();
            assert_eq!(fast_map.len(), oracle_map.len(), "{ctx}: map len");
            for (&id, p_b) in &b.pieces {
                let p_a = a.piece(id).expect("piece missing in fast graph");
                assert_eq!(
                    p_a.stability.to_bits(),
                    p_b.stability.to_bits(),
                    "{ctx}: stability mismatch on piece {id}"
                );
                if let Some(&exp) = oracle_map.get(&id) {
                    assert_eq!(
                        p_a.stability.to_bits(),
                        exp.to_bits(),
                        "{ctx}: fast piece {id} vs oracle"
                    );
                    assert_eq!(
                        fast_map[&id].to_bits(),
                        exp.to_bits(),
                        "{ctx}: solve_stability_map {id} vs oracle"
                    );
                }
            }
        };

        // 1. Place all 220 pieces across towers, bridges, cantilevers, roofs, stairs.
        for (idx, req) in plan.into_iter().enumerate() {
            let id_fast = fast.place_piece(req.clone()).unwrap();
            // Oracle placement using quadratic oracle.
            let id_ora = oracle.next_piece_id;
            oracle.next_piece_id += 1;
            let max_hp = req.material.base_max_hp();
            let piece = BuildPiece {
                id: id_ora,
                kind: req.kind,
                material: req.material,
                slot: req.slot,
                facing: req.facing,
                is_grounded: req.is_grounded,
                stability: 0.0,
                hp: max_hp,
                max_hp,
                build_cost: req.build_cost.unwrap_or_else(|| {
                    vec![ItemStack {
                        item_id: req.material.default_resource_id().to_string(),
                        quantity: req.kind.default_cost_units(),
                    }]
                }),
            };
            oracle.slot_index.insert(piece.slot, id_ora);
            oracle.pieces.insert(id_ora, piece);
            let smap = quadratic_stability_oracle(&oracle);
            for (pid, stab) in smap {
                if let Some(p) = oracle.pieces.get_mut(&pid) {
                    p.stability = stab;
                }
            }
            assert_eq!(id_fast, id_ora);
            if idx % 25 == 0 {
                assert_graphs_bit_exact(&fast, &oracle, "incremental place");
            }
        }
        assert_graphs_bit_exact(&fast, &oracle, "after full 220-piece build");

        // 2. Deterministic pseudo-random mix of upgrades, leaf destroys, bridge destroys,
        // foundation collapses, serde round-trips, and config.min_stability mutations.
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_u64 = || -> u64 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };

        for step in 0..90 {
            if fast.piece_count() == 0 {
                break;
            }
            let ids: Vec<u64> = fast.pieces.keys().copied().collect();
            let pick = ids[(next_u64() as usize) % ids.len()];
            match step % 5 {
                0 => {
                    // Upgrade Wood -> Stone or Stone -> Metal.
                    let cur = fast.piece(pick).unwrap().material;
                    if let Some(next_mat) = cur.next_tier() {
                        fast.upgrade_piece(pick, next_mat).unwrap();
                        let p = oracle.pieces.get_mut(&pick).unwrap();
                        let ratio = (p.hp / p.max_hp).clamp(0.0, 1.0);
                        let new_max = next_mat.base_max_hp();
                        p.material = next_mat;
                        p.max_hp = new_max;
                        p.hp = new_max * ratio;
                        p.build_cost = vec![ItemStack {
                            item_id: next_mat.default_resource_id().to_string(),
                            quantity: p.kind.default_cost_units(),
                        }];
                        let _ = oracle_recompute_and_collapse(&mut oracle);
                        assert_graphs_bit_exact(&fast, &oracle, "after upgrade_piece");
                    }
                }
                1 | 2 => {
                    // Destroy random piece (leaf, wall, floor, or load-bearing foundation!).
                    let rep_fast = fast.destroy_piece(pick).unwrap();
                    let rep_ora = oracle_destroy_piece(&mut oracle, pick).unwrap();
                    assert_eq!(
                        rep_fast, rep_ora,
                        "step {step}: CollapseReport mismatch on destroy({pick})"
                    );
                    assert_graphs_bit_exact(&fast, &oracle, "after destroy_piece");
                }
                3 => {
                    // Simulate deserialization resetting #[serde(skip)] caches to Default, then verify PartialEq + parity.
                    let decoded = BuildGridGraph {
                        config: fast.config,
                        next_piece_id: fast.next_piece_id,
                        pieces: fast.pieces.clone(),
                        slot_index: fast.slot_index.clone(),
                        last_min_stability: CachedMinStability::default(),
                        cache: StabilityCache::default(),
                    };
                    assert_eq!(decoded, fast);
                    fast = decoded;
                    assert_graphs_bit_exact(&fast, &oracle, "after cache-reset decode");
                }
                _ => {
                    // Mutate min_stability upward slightly, then recompute.
                    if step == 44 {
                        fast.config.min_stability = 0.25;
                        oracle.config.min_stability = 0.25;
                        let rep_fast = fast.recompute_stability();
                        let rep_ora = oracle_recompute_and_collapse(&mut oracle);
                        assert_eq!(rep_fast, rep_ora, "recompute after min_stability raise");
                        assert_graphs_bit_exact(&fast, &oracle, "after min_stability raise");
                    } else {
                        // Destroy a foundation specifically to trigger cascade collapses.
                        if let Some(&fid) = fast
                            .pieces
                            .iter()
                            .find(|(_, p)| p.kind == BuildPieceKind::Foundation)
                            .map(|(id, _)| id)
                        {
                            let rep_fast = fast.destroy_piece(fid).unwrap();
                            let rep_ora = oracle_destroy_piece(&mut oracle, fid).unwrap();
                            assert_eq!(
                                rep_fast, rep_ora,
                                "step {step}: foundation cascade CollapseReport mismatch"
                            );
                            assert_graphs_bit_exact(&fast, &oracle, "after foundation destroy");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_i32_slot_coordinates_never_overflow_in_place_upgrade_destroy() {
        let mut g = BuildGridGraph::new();

        // Cluster 1: Upper extreme (i32::MAX, i32::MAX, i32::MAX) and (i32::MAX - 1, ...).
        let f_hi = g
            .place_foundation(GridCoord::new(i32::MAX, i32::MAX, i32::MAX), BuildMaterial::Wood)
            .unwrap();
        let fl_hi = g
            .place_floor(
                GridCoord::new(i32::MAX - 1, i32::MAX, i32::MAX),
                BuildMaterial::Wood,
            )
            .unwrap();
        let w_hi = g
            .place_piece(BuildPiecePlacement::new(
                BuildPieceKind::Wall,
                BuildMaterial::Wood,
                SnapSlot::Wall {
                    x: i32::MAX,
                    y: i32::MAX,
                    z: i32::MAX,
                    axis: EdgeAxis::AlongX,
                },
                false,
            ))
            .unwrap();
        let cp_hi = g
            .place_piece(BuildPiecePlacement::new(
                BuildPieceKind::Pillar,
                BuildMaterial::Wood,
                SnapSlot::CornerPillar {
                    x: i32::MAX,
                    y: i32::MAX,
                    z: i32::MAX,
                },
                false,
            ))
            .unwrap();
        let r_hi = g
            .place_roof(
                GridCoord::new(i32::MAX, i32::MAX, i32::MAX),
                CardinalDir::North,
                BuildMaterial::Wood,
            )
            .unwrap();

        // Cluster 2: Lower extreme (i32::MIN, i32::MIN, i32::MIN) and y = i32::MIN + 1.
        let f_lo = g
            .place_foundation(GridCoord::new(i32::MIN, i32::MIN, i32::MIN), BuildMaterial::Stone)
            .unwrap();
        let w_lo = g
            .place_wall(
                GridCoord::new(i32::MIN, i32::MIN, i32::MIN),
                CardinalDir::North,
                BuildMaterial::Wood,
                false,
            )
            .unwrap();
        let fl_lo1 = g
            .place_floor(
                GridCoord::new(i32::MIN, i32::MIN + 1, i32::MIN),
                BuildMaterial::Wood,
            )
            .unwrap();
        let r_lo1 = g
            .place_roof(
                GridCoord::new(i32::MIN, i32::MIN + 1, i32::MIN),
                CardinalDir::South,
                BuildMaterial::Wood,
            )
            .unwrap();

        // Upgrade, recompute, and verify bit-exact parity with quadratic oracle.
        g.upgrade_piece(w_lo, BuildMaterial::Metal).unwrap();
        g.upgrade_piece(fl_hi, BuildMaterial::Stone).unwrap();
        let oracle = quadratic_stability_oracle(&g);
        assert_eq!(oracle.len(), g.piece_count());
        for (&id, &expected) in &oracle {
            assert_eq!(g.piece(id).unwrap().stability.to_bits(), expected.to_bits());
        }

        // Destroy upper extreme foundation -> collapses all 5 upper-extreme pieces cleanly,
        // leaving all 4 lower-extreme pieces untouched!
        let rep = g.destroy_piece(f_hi).unwrap();
        assert_eq!(rep.collapsed_pieces.len(), 5);
        assert!(g.piece(fl_hi).is_none());
        assert!(g.piece(w_hi).is_none());
        assert!(g.piece(cp_hi).is_none());
        assert!(g.piece(r_hi).is_none());
        assert_eq!(g.piece_count(), 4);
        assert!(g.piece(f_lo).is_some());
        assert!(g.piece(fl_lo1).is_some());
        assert!(g.piece(r_lo1).is_some());
    }

    #[test]
    #[ignore = "manual --release microbenchmark for Wave 12A stability moonshot"]
    fn bench_building_stability_moonshot() {
        use std::hint::black_box;
        use std::time::Instant;

        let build_graph = |n: usize| -> (BuildGridGraph, Vec<SnapSlot>) {
            let (plan, foundations) = build_realistic_base_plan(n);
            let mut g = BuildGridGraph::new();
            for req in plan {
                g.place_piece(req).expect("plan placement must succeed");
            }
            assert_eq!(g.piece_count(), n);
            (g, foundations)
        };

        let (mut g200, _) = build_graph(200);
        let (mut g500, f500) = build_graph(500);
        let (mut g1500, f1500) = build_graph(1500);

        // Verify bit-exact parity of R1, R2, R3 against B0 quadratic oracle before timing!
        for g in [&g200, &g500, &g1500] {
            let b0 = quadratic_stability_oracle(g);
            let r1 = bet_r1_btree_solve(g);
            let r2 = bet_r2_dense_heap_solve(g);
            let r3 = g.solve_stability_map();
            assert_eq!(b0, r1);
            assert_eq!(b0, r3);
            for (i, node) in g.cache.nodes.iter().enumerate() {
                let exp = b0.get(&node.piece_id).copied().unwrap_or(0.0);
                assert_eq!(r2[i].to_bits(), exp.to_bits());
                assert_eq!(node.stability.to_bits(), exp.to_bits());
            }
        }

        // 1. Single solve head-to-head: B0_quad vs Bet R1 (BTreeMap) vs Bet R2 (Dense Heap) vs Bet R3 (Dial + Inline Adj)
        for (label, g, quad_iters, r1_iters, r2_iters, r3_iters) in [
            ("N=200", &mut g200, 15usize, 200usize, 500usize, 2000usize),
            ("N=500", &mut g500, 6usize, 80usize, 200usize, 1000usize),
            ("N=1500", &mut g1500, 2usize, 30usize, 80usize, 500usize),
        ] {
            let mut acc = 0.0_f64;

            let t_q = Instant::now();
            for _ in 0..quad_iters {
                acc += black_box(quadratic_stability_oracle(g)).len() as f64;
            }
            let quad_us = t_q.elapsed().as_secs_f64() * 1e6 / quad_iters as f64;

            let t_r1 = Instant::now();
            for _ in 0..r1_iters {
                acc += black_box(bet_r1_btree_solve(g)).len() as f64;
            }
            let r1_us = t_r1.elapsed().as_secs_f64() * 1e6 / r1_iters as f64;

            let t_r2 = Instant::now();
            for _ in 0..r2_iters {
                acc += black_box(bet_r2_dense_heap_solve(g)).len() as f64;
            }
            let r2_us = t_r2.elapsed().as_secs_f64() * 1e6 / r2_iters as f64;

            let t_r3_map = Instant::now();
            for _ in 0..r3_iters {
                acc += black_box(g.solve_stability_map()).len() as f64;
            }
            let r3_map_us = t_r3_map.elapsed().as_secs_f64() * 1e6 / r3_iters as f64;

            let t_r3_rec = Instant::now();
            for _ in 0..r3_iters {
                acc += black_box(g.recompute_stability()).collapsed_pieces.len() as f64;
            }
            let r3_rec_us = t_r3_rec.elapsed().as_secs_f64() * 1e6 / r3_iters as f64;

            black_box(acc);
            println!(
                "[RACE] single_solve {label}: B0_quad={quad_us:.2} us | R1_btree={r1_us:.2} us ({:.1}x) | R2_dense_heap={r2_us:.2} us ({:.1}x) | R3_solve_map={r3_map_us:.2} us ({:.1}x) | R3_recompute={r3_rec_us:.2} us ({:.1}x vs B0, {:.1}x vs R1)",
                quad_us / r1_us,
                quad_us / r2_us,
                quad_us / r3_map_us,
                quad_us / r3_rec_us,
                r1_us / r3_rec_us,
            );
        }

        // 2. Incremental base construction (place_piece loop building N=500 from scratch):
        //    B0_quad O(N^3) vs R3 live BuildGridGraph!
        let (plan500, _) = build_realistic_base_plan(500);

        let t_b0_build = Instant::now();
        {
            let mut g = BuildGridGraph::new();
            for req in &plan500 {
                let id = g.next_piece_id;
                g.next_piece_id += 1;
                let max_hp = req.material.base_max_hp();
                let cand = BuildPiece {
                    id,
                    kind: req.kind,
                    material: req.material,
                    slot: req.slot,
                    facing: req.facing,
                    is_grounded: req.is_grounded,
                    stability: 0.0,
                    hp: max_hp,
                    max_hp,
                    build_cost: vec![ItemStack {
                        item_id: req.material.default_resource_id().to_string(),
                        quantity: req.kind.default_cost_units(),
                    }],
                };
                let _has_sup = cand.is_grounded
                    || g.pieces
                        .values()
                        .any(|ex| BuildGridGraph::can_support(ex, &cand));
                g.slot_index.insert(cand.slot, id);
                g.pieces.insert(id, cand);
                let smap = quadratic_stability_oracle(&g);
                for (pid, stab) in smap {
                    if let Some(p) = g.pieces.get_mut(&pid) {
                        p.stability = stab;
                    }
                }
            }
            black_box(g.piece_count());
        }
        let b0_build_us = t_b0_build.elapsed().as_secs_f64() * 1e6;

        let t_r1_build = Instant::now();
        {
            for _ in 0..10usize {
                let mut g = BuildGridGraph::new();
                for req in &plan500 {
                    let id = g.next_piece_id;
                    g.next_piece_id += 1;
                    let max_hp = req.material.base_max_hp();
                    let min_req = g.config.min_stability;
                    let loss = req.material.stability_loss();
                    let mut initial: f64 = if req.is_grounded { 1.0 } else { 0.0 };
                    if !req.is_grounded {
                        BuildGridGraph::for_each_supporter_slot(req.slot, req.kind, |sup_slot| {
                            if let Some(&sup_id) = g.slot_index.get(&sup_slot)
                                && let Some(sup) = g.pieces.get(&sup_id)
                                && BuildGridGraph::can_support_meta(
                                    sup.slot, sup.kind, req.slot, req.kind,
                                )
                                && sup.stability >= min_req
                            {
                                initial = initial.max((sup.stability - loss).max(0.0));
                            }
                        });
                    }
                    let piece = BuildPiece {
                        id,
                        kind: req.kind,
                        material: req.material,
                        slot: req.slot,
                        facing: req.facing,
                        is_grounded: req.is_grounded,
                        stability: initial,
                        hp: max_hp,
                        max_hp,
                        build_cost: vec![ItemStack {
                            item_id: req.material.default_resource_id().to_string(),
                            quantity: req.kind.default_cost_units(),
                        }],
                    };
                    g.slot_index.insert(piece.slot, id);
                    g.pieces.insert(id, piece);
                    // R1 BTreeMap BinaryHeap forward propagation (exact origin/master #1323).
                    let mut heap: BinaryHeap<StabilityNode> = BinaryHeap::new();
                    if initial >= min_req {
                        heap.push(StabilityNode {
                            stability: initial,
                            piece_id: id,
                        });
                    }
                    while let Some(StabilityNode {
                        stability,
                        piece_id,
                    }) = heap.pop()
                    {
                        let Some(sup) = g.pieces.get(&piece_id) else {
                            continue;
                        };
                        if stability < sup.stability || stability < min_req {
                            continue;
                        }
                        let (sup_slot, sup_kind) = (sup.slot, sup.kind);
                        BuildGridGraph::for_each_supported_slot(sup_slot, sup_kind, |dep_slot| {
                            let Some(&dep_id) = g.slot_index.get(&dep_slot) else {
                                return;
                            };
                            if dep_id == piece_id {
                                return;
                            }
                            let Some(dep) = g.pieces.get_mut(&dep_id) else {
                                return;
                            };
                            if dep.is_grounded
                                || (matches!(sup_slot, SnapSlot::Floor(_))
                                    && matches!(dep_slot, SnapSlot::Floor(_))
                                    && dep.kind != BuildPieceKind::FloorCeiling)
                            {
                                return;
                            }
                            let next = (stability - dep.material.stability_loss()).max(0.0);
                            if next > dep.stability {
                                dep.stability = next;
                                if next >= min_req {
                                    heap.push(StabilityNode {
                                        stability: next,
                                        piece_id: dep_id,
                                    });
                                }
                            }
                        });
                    }
                }
                black_box(g.piece_count());
            }
        }
        let r1_build_us = t_r1_build.elapsed().as_secs_f64() * 1e6 / 10.0;

        let build_iters = 50usize;
        let t_r3_build = Instant::now();
        let mut built_count = 0usize;
        for _ in 0..build_iters {
            let mut g = BuildGridGraph::new();
            for req in &plan500 {
                g.place_piece(req.clone()).unwrap();
            }
            built_count += black_box(g.piece_count());
        }
        let r3_build_us = t_r3_build.elapsed().as_secs_f64() * 1e6 / build_iters as f64;
        black_box(built_count);
        println!(
            "[RACE] build_base_n500: B0_quad={:.2} us ({:.2} ms) | R1_btree={:.2} us ({:.1}x) | R3_live={:.2} us ({:.3} us/piece) | speedup={:.1}x vs B0, {:.2}x vs R1",
            b0_build_us,
            b0_build_us / 1e3,
            r1_build_us,
            b0_build_us / r1_build_us,
            r3_build_us,
            r3_build_us / 500.0,
            b0_build_us / r3_build_us,
            r1_build_us / r3_build_us
        );

        // 3. Destroy load-bearing foundation (N=500 & N=1500) + sole-wing cascade collapse inside N=1500
        for (label, base, fslots, iters) in [
            ("N=500", &g500, &f500, 100usize),
            ("N=1500", &g1500, &f1500, 60usize),
        ] {
            let target_id = base.piece_at_slot(fslots[0]).unwrap().id;
            let mut r3_ns = 0u128;
            let mut collapsed = 0usize;
            for _ in 0..iters {
                let mut g = base.clone();
                let t0 = Instant::now();
                let rep = black_box(g.destroy_piece(target_id).unwrap());
                r3_ns += t0.elapsed().as_nanos();
                collapsed = rep.collapsed_pieces.len();
            }
            let r3_us = (r3_ns as f64 / 1e3) / iters as f64;

            let mut b0_ns = 0u128;
            let b0_iters = 3usize;
            for _ in 0..b0_iters {
                let mut g = base.clone();
                let t0 = Instant::now();
                let rep = black_box(oracle_destroy_piece(&mut g, target_id).unwrap());
                b0_ns += t0.elapsed().as_nanos();
                assert_eq!(rep.collapsed_pieces.len(), collapsed);
            }
            let b0_us = (b0_ns as f64 / 1e3) / b0_iters as f64;

            println!(
                "[RACE] destroy_foundation {label}: B0_quad={b0_us:.2} us | R3_live={r3_us:.2} us ({:.1}x, collapsed={collapsed})",
                b0_us / r3_us
            );
        }

        // Attach a 12-piece sole-foundation cantilevered wing onto g1500 and knock out its foundation!
        let mut g1500_wing = g1500.clone();
        let wing_f = g1500_wing
            .place_foundation(GridCoord::new(-10, 0, 0), BuildMaterial::Metal)
            .unwrap();
        let _ = g1500_wing
            .place_wall(
                GridCoord::new(-10, 0, 0),
                CardinalDir::North,
                BuildMaterial::Metal,
                false,
            )
            .unwrap();
        let _ = g1500_wing
            .place_wall(
                GridCoord::new(-10, 0, 0),
                CardinalDir::South,
                BuildMaterial::Metal,
                false,
            )
            .unwrap();
        for dx in 0..3 {
            let _ = g1500_wing
                .place_floor(GridCoord::new(-10 + dx, 1, 0), BuildMaterial::Metal)
                .unwrap();
            let _ = g1500_wing
                .place_wall(
                    GridCoord::new(-10 + dx, 1, 0),
                    CardinalDir::North,
                    BuildMaterial::Stone,
                    false,
                )
                .unwrap();
            let _ = g1500_wing
                .place_roof(
                    GridCoord::new(-10 + dx, 2, 0),
                    CardinalDir::North,
                    BuildMaterial::Wood,
                )
                .unwrap();
        }
        let wing_iters = 60usize;
        let mut wing_r3_ns = 0u128;
        let mut wing_collapsed = 0usize;
        for _ in 0..wing_iters {
            let mut g = g1500_wing.clone();
            let t0 = Instant::now();
            let rep = black_box(g.destroy_piece(wing_f).unwrap());
            wing_r3_ns += t0.elapsed().as_nanos();
            wing_collapsed = rep.collapsed_pieces.len();
        }
        let wing_r3_us = (wing_r3_ns as f64 / 1e3) / wing_iters as f64;
        let mut wing_b0_ns = 0u128;
        for _ in 0..2 {
            let mut g = g1500_wing.clone();
            let t0 = Instant::now();
            let rep = black_box(oracle_destroy_piece(&mut g, wing_f).unwrap());
            wing_b0_ns += t0.elapsed().as_nanos();
            assert_eq!(rep.collapsed_pieces.len(), wing_collapsed);
        }
        let wing_b0_us = (wing_b0_ns as f64 / 1e3) / 2.0;
        println!(
            "[RACE] destroy_wing_collapse N=1512: B0_quad={wing_b0_us:.2} us | R3_live={wing_r3_us:.2} us ({:.1}x, collapsed={wing_collapsed})",
            wing_b0_us / wing_r3_us
        );

        // 4. Upgrade piece inside N=1500 base
        let wood_id = g1500
            .pieces()
            .find(|p| p.material == BuildMaterial::Wood)
            .unwrap()
            .id;
        let upg_iters = 100usize;
        let mut upg_ns = 0u128;
        for _ in 0..upg_iters {
            let mut g = g1500.clone();
            let t0 = Instant::now();
            black_box(g.upgrade_piece(wood_id, BuildMaterial::Metal).unwrap());
            upg_ns += t0.elapsed().as_nanos();
        }
        let upg_us = (upg_ns as f64 / 1e3) / upg_iters as f64;
        println!("[RACE] upgrade_piece N=1500: R3_live={upg_us:.2} us");
    }
}
