// SPDX-License-Identifier: MPL-2.0
//! Cohesive Fernbank World Encounter, Combat, Enemy AI, & Crafting/Gathering Loop Director.
//!
//! Unites `foreplay-sim`'s deterministic headless ECS subsystems (`combat_defense`,
//! `social_economy`, `inventory`, `crafting`, and `vitals`) into a single playable 120 Hz
//! action-RPG / survival encounter loop ready to wire directly into `foreplay-player`:
//! - **Hostile Enemy & Wildlife Archetypes** ([`EnemyArchetype`]): `BanditRaider`,
//!   `ShieldSentinel`, `WildWolf`, and `CoastalStalker`, each with real health, stamina,
//!   [`DefenseState`], [`WeaponCombatState`], 8 Hz [`PerceptionMemory`]
//!   (`Unaware -> Suspicious -> Alerted -> Combat`), patrol waypoints, attack telegraph
//!   windup ticks, and seeded loot tables.
//! - **Interactive Resource Nodes & Crafting Stations** ([`GatherNode`], [`WorkbenchStation`]):
//!   `TimberTree`, `IronVein`, and `HealingHerb` with stamina costs and respawn timers,
//!   feeding `foreplay_sim::crafting` bench/portable queues and equipment stat upgrades.
//! - **120 Hz Encounter Director** ([`FernbankEncounterDirector`]):
//!   `player_melee_combo_strike`, `player_guard_or_parry`, `step_120hz`, and canonical
//!   FNV-1a 64-bit `state_digest`.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::{Component, Resource};
use foreplay_rpg::inventory::EquipSlot;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SimError;
use crate::clock::{DEFAULT_SIM_HZ, SimClock, SimRng};
use crate::combat_defense::{
    AttackPhase, AttackWindow, CombatAttributes, CombatError, DefenseAttributes, DefenseOutcome,
    DefenseState, MeleeAttackKind, WeaponCombatState, WeaponSpec, resolve_attack_hit,
};
use crate::crafting::{CraftingQueue, RecipeCatalog, RecipeIngredient, SimRecipe};
use crate::digest::SimHasher;
use crate::events::{SimEventQueue, SimOutcome};
use crate::ids::{
    ItemId, MeterId, RecipeId, StableIdAllocator, StableSimId, StationId, StringInterner,
};
use crate::inventory::{SimInventory, SimItemCatalog, SimItemDef, SimItemStack};
use crate::social_economy::{
    AffiliationStanding, AlertnessTier, FactionId, FactionMatrix, PerceptionConfig,
    PerceptionEvent, PerceptionMemory, PerceptionStimulus, StimulusKind, Wallet,
    step_perception_8hz,
};
use crate::vitals::{ActiveStateEffects, MeterDef, SurvivalMeters, SurvivalSchema};

/// Canonical Fernbank player faction ID.
pub const FACTION_PLAYER: FactionId = FactionId(1);
/// Hostile bandit raider / sentinel faction ID.
pub const FACTION_BANDITS: FactionId = FactionId(2);
/// Hostile forest wildlife faction ID.
pub const FACTION_WILDLIFE: FactionId = FactionId(3);
/// Hostile coastal stalker faction ID.
pub const FACTION_COASTAL: FactionId = FactionId(4);

/// Player 3-hit melee combo chain retention window in 120 Hz ticks (`1.0 s`).
pub const COMBO_CHAIN_WINDOW_TICKS: u32 = 120;
/// Bonus counter-crit window added on top of enemy stagger after a perfect parry (`0.25 s`).
pub const COUNTER_CRIT_BONUS_TICKS: u32 = 30;
/// Multiplier applied on top of weapon critical damage during a post-parry counter-crit.
pub const COUNTER_CRIT_DAMAGE_MULT: f64 = 1.35;
/// Default player loot pickup radius in meters.
pub const DEFAULT_LOOT_PICKUP_RADIUS_M: f32 = 3.0;

// ============================================================================
// Errors
// ============================================================================

/// Deterministic errors returned by [`FernbankEncounterDirector`] operations.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum EncounterError {
    #[error("combat action rejected: {0}")]
    Combat(#[from] CombatError),
    #[error("simulation inventory/crafting error: {0}")]
    Sim(#[from] SimError),
    #[error("unknown resource node {0:?}")]
    UnknownResourceNode(StableSimId),
    #[error("unknown workbench station {0:?}")]
    UnknownWorkbench(StableSimId),
    #[error("target is out of interaction range ({distance_m:.2}m > {max_range_m:.2}m)")]
    OutOfRange { distance_m: f32, max_range_m: f32 },
    #[error("resource node {0:?} is depleted (respawns in {1} ticks)")]
    ResourceDepleted(StableSimId, u32),
    #[error("insufficient stamina (need {needed:.2}, have {available:.2})")]
    InsufficientStamina { needed: f64, available: f64 },
    #[error("player is currently staggered or unable to act")]
    PlayerStaggered,
    #[error("no healing tonic available in inventory")]
    NoConsumableAvailable,
}

// ============================================================================
// Interned Fernbank Catalog IDs
// ============================================================================

/// Pre-interned item, recipe, station, and vital meter IDs for the Fernbank encounter loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FernbankCatalogIds {
    // Raw materials & enemy drops
    pub item_timber_log: ItemId,
    pub item_iron_ore: ItemId,
    pub item_healing_herb: ItemId,
    pub item_wolf_pelt: ItemId,
    pub item_bandit_scrap: ItemId,
    // Equipment & consumables
    pub item_rusty_blade: ItemId,
    pub item_iron_longsword: ItemId,
    pub item_reinforced_brigandine: ItemId,
    pub item_coastal_buckler: ItemId,
    pub item_herbal_tonic: ItemId,
    // Stations & recipes
    pub station_workbench: StationId,
    pub recipe_iron_longsword: RecipeId,
    pub recipe_reinforced_brigandine: RecipeId,
    pub recipe_coastal_buckler: RecipeId,
    pub recipe_herbal_tonic: RecipeId,
    // Survival vital meters
    pub meter_health: MeterId,
    pub meter_stamina: MeterId,
    pub meter_hunger: MeterId,
    pub meter_thirst: MeterId,
}

// ============================================================================
// Hostile Enemy & Wildlife Archetypes
// ============================================================================

/// Hostile enemy and wildlife archetypes roaming Fernbank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EnemyArchetype {
    /// Agile melee raider with medium damage and bandit scrap / iron drops.
    BanditRaider = 0,
    /// Heavy shield-bearing guard that raises guard between attacks and drops iron/scrap.
    ShieldSentinel = 1,
    /// Fast forest predator with keen hearing and wolf pelt drops.
    WildWolf = 2,
    /// Ambush coastal hunter with high crit/bleed pressure and herb/scrap drops.
    CoastalStalker = 3,
}

impl EnemyArchetype {
    /// Stable numeric tag for canonical hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        self as u8
    }
}

/// Seeded loot table entry evaluated deterministically via [`SimRng`] on enemy defeat.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LootDropEntry {
    pub item: ItemId,
    pub min_qty: u32,
    pub max_qty: u32,
    pub drop_chance: f64,
}

/// Runtime AI state machine for a Fernbank hostile enemy or wildlife entity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EnemyAiBehavior {
    #[default]
    Patrolling,
    Investigating,
    Chasing,
    Telegraphing {
        ticks_remaining: u32,
    },
    Recovering,
    Staggered,
    Defeated,
}

impl EnemyAiBehavior {
    const fn tag(self) -> u8 {
        match self {
            Self::Patrolling => 0,
            Self::Investigating => 1,
            Self::Chasing => 2,
            Self::Telegraphing { .. } => 3,
            Self::Recovering => 4,
            Self::Staggered => 5,
            Self::Defeated => 6,
        }
    }
}

/// Complete combat, perception, patrol, and loot state for a spawned Fernbank enemy.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnemyEntity {
    pub id: StableSimId,
    pub archetype: EnemyArchetype,
    pub position: [f32; 3],
    pub facing: [f32; 3],
    pub health: f64,
    pub max_health: f64,
    pub stamina_regen_per_sec: f64,
    pub patrol_speed_mps: f32,
    pub chase_speed_mps: f32,
    pub attack_range_m: f32,
    pub uses_guard_stance: bool,
    pub defense: DefenseState,
    pub defense_attrs: DefenseAttributes,
    pub weapon_spec: WeaponSpec,
    pub weapon_state: WeaponCombatState,
    pub perception_cfg: PerceptionConfig,
    pub perception: PerceptionMemory,
    pub patrol_waypoints: Vec<[f32; 3]>,
    pub patrol_index: usize,
    pub behavior: EnemyAiBehavior,
    /// Remaining 120 Hz ticks during which a player strike triggers a guaranteed counter-crit.
    pub counter_crit_window_ticks: u32,
    pub loot_table: Vec<LootDropEntry>,
    pub xp_reward: u64,
    pub currency_min: u64,
    pub currency_max: u64,
}

impl EnemyEntity {
    /// Returns `true` while this enemy is alive (`health > 0.0` and not [`EnemyAiBehavior::Defeated`]).
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.health > 0.0 && self.behavior != EnemyAiBehavior::Defeated
    }

    /// Returns `true` when the enemy is currently in its pre-hit telegraph windup.
    #[must_use]
    pub const fn is_telegraphing(&self) -> bool {
        matches!(self.behavior, EnemyAiBehavior::Telegraphing { .. })
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        h.write_u8(self.archetype.tag());
        write_vec3(h, self.position);
        write_vec3(h, self.facing);
        h.write_f64(self.health);
        h.write_f64(self.max_health);
        hash_defense_state(h, &self.defense);
        hash_weapon_state(h, &self.weapon_state);
        self.perception.hash_into(h);
        h.write_u32(self.patrol_index as u32);
        h.write_u8(self.behavior.tag());
        if let EnemyAiBehavior::Telegraphing { ticks_remaining } = self.behavior {
            h.write_u32(ticks_remaining);
        }
        h.write_u32(self.counter_crit_window_ticks);
    }
}

// ============================================================================
// Interactive Resource Nodes, Workbenches & Dropped Loot
// ============================================================================

/// Interactive harvestable resource node categories in Fernbank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GatherNode {
    /// Yields `timber_log` for weapons, shields, and construction.
    TimberTree = 0,
    /// Yields `iron_ore` for forged weapons and armor.
    IronVein = 1,
    /// Yields `healing_herb` for restorative herbal tonics.
    HealingHerb = 2,
}

impl GatherNode {
    /// Stable numeric tag for canonical hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        self as u8
    }
}

/// Spawned interactive resource node with charges, stamina cost, and respawn timer.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourceNodeEntity {
    pub id: StableSimId,
    pub kind: GatherNode,
    pub position: [f32; 3],
    pub interact_radius_m: f32,
    pub charges: u32,
    pub max_charges: u32,
    pub stamina_cost: f64,
    pub yield_item: ItemId,
    pub yield_qty: u32,
    pub respawn_duration_ticks: u32,
    pub respawn_ticks_remaining: u32,
}

impl ResourceNodeEntity {
    /// Returns `true` when at least one harvest charge is available.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        self.charges > 0
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        h.write_u8(self.kind.tag());
        write_vec3(h, self.position);
        h.write_u32(self.charges);
        h.write_u32(self.max_charges);
        h.write_f64(self.stamina_cost);
        h.write_u32(self.yield_item.0);
        h.write_u32(self.yield_qty);
        h.write_u32(self.respawn_ticks_remaining);
    }
}

/// Interactive Fernbank crafting workbench station wrapping `foreplay_sim::crafting::CraftingQueue`.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkbenchStation {
    pub id: StableSimId,
    pub station_id: StationId,
    pub name: String,
    pub position: [f32; 3],
    pub interact_radius_m: f32,
    pub queue: CraftingQueue,
}

impl WorkbenchStation {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        h.write_u32(self.station_id.0);
        h.write_bytes(self.name.as_bytes());
        write_vec3(h, self.position);
        hash_crafting_queue(h, &self.queue);
    }
}

/// World-dropped loot container spawned when an enemy is defeated.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DroppedLootPile {
    pub id: u64,
    pub position: [f32; 3],
    pub items: Vec<SimItemStack>,
    pub currency: u64,
    pub collected: bool,
}

impl DroppedLootPile {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id);
        write_vec3(h, self.position);
        h.write_u64(self.currency);
        h.write_bool(self.collected);
        h.write_u32(self.items.len() as u32);
        for s in &self.items {
            h.write_u32(s.item.0);
            h.write_u32(s.quantity);
        }
    }
}

// ============================================================================
// Player Encounter State, Input & Frame Events
// ============================================================================

/// Player melee strike classification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrikeKind {
    #[default]
    Light,
    Heavy,
}

/// Per-tick player encounter input sampled by [`FernbankEncounterDirector::step_120hz`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EncounterInput {
    /// Request a melee combo strike on this tick (`Light` chains 1 -> 2 -> 3; `Heavy` executes a heavy blow).
    pub melee_strike: Option<StrikeKind>,
    /// True while the player holds guard/parry (`true` raises guard without resetting parry timestamp).
    pub guard_held: bool,
    /// Attempt to harvest the nearest in-range ready [`ResourceNodeEntity`].
    pub gather_nearest: bool,
    /// Collect all uncollected [`DroppedLootPile`]s within [`DEFAULT_LOOT_PICKUP_RADIUS_M`].
    pub collect_nearby_loot: bool,
    /// Drink an `herbal_tonic` if available in inventory.
    pub use_consumable: bool,
    /// Optional explicit facing direction `[x, y, z]`; otherwise derived from `player_vel`.
    pub aim_dir: Option<[f32; 3]>,
}

/// Complete player combat, defense, inventory, wallet, vitals, and crafting state.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerEncounterState {
    pub id: StableSimId,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub facing: [f32; 3],
    pub vitals: SurvivalMeters,
    pub active_effects: ActiveStateEffects,
    pub inventory: SimInventory,
    pub wallet: Wallet,
    pub base_weapon: WeaponSpec,
    pub effective_weapon: WeaponSpec,
    pub weapon_state: WeaponCombatState,
    pub base_defense_attrs: DefenseAttributes,
    pub effective_defense_attrs: DefenseAttributes,
    pub defense: DefenseState,
    pub effective_armor: f64,
    pub max_health_bonus: f64,
    /// Current 3-hit combo step (`0` = none, `1` = first hit, `2` = second hit, `3` = finisher).
    pub combo_step: u8,
    /// Remaining ticks in the combo chain window before `combo_step` resets to `0`.
    pub combo_window_remaining_ticks: u32,
    pub portable_crafting: CraftingQueue,
}

impl PlayerEncounterState {
    /// Returns the player's current health value from [`SurvivalMeters`].
    #[must_use]
    pub fn health(&self, ids: &FernbankCatalogIds) -> f64 {
        self.vitals.get(ids.meter_health).unwrap_or(0.0)
    }

    /// Returns the player's current stamina value.
    #[must_use]
    pub fn stamina(&self) -> f64 {
        self.defense.stamina
    }

    /// Returns `true` while player health is strictly positive.
    #[must_use]
    pub fn is_alive(&self, ids: &FernbankCatalogIds) -> bool {
        self.health(ids) > 0.0
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        write_vec3(h, self.position);
        write_vec3(h, self.velocity);
        write_vec3(h, self.facing);
        h.write_u64(self.vitals.disabled_mask);
        h.write_u32(self.vitals.meters.len() as u32);
        for m in &self.vitals.meters {
            h.write_u32(m.id.0);
            h.write_f64(m.value);
            h.write_bool(m.was_below_low);
            h.write_bool(m.was_above_high);
        }
        h.write_u32(self.inventory.slots.len() as u32);
        for s in &self.inventory.slots {
            h.write_u32(s.item.0);
            h.write_u32(s.quantity);
        }
        h.write_u32(self.inventory.equipped.len() as u32);
        for (slot, item) in &self.inventory.equipped {
            h.write_bytes(slot.as_str().as_bytes());
            h.write_u32(item.0);
        }
        self.wallet.hash_into(h);
        h.write_f64(self.effective_weapon.attributes.base_damage);
        h.write_f64(self.effective_weapon.attributes.crit_chance);
        h.write_f64(self.effective_weapon.attributes.armor_penetration);
        h.write_f64(self.effective_armor);
        h.write_f64(self.max_health_bonus);
        hash_defense_state(h, &self.defense);
        hash_weapon_state(h, &self.weapon_state);
        h.write_u8(self.combo_step);
        h.write_u32(self.combo_window_remaining_ticks);
        hash_crafting_queue(h, &self.portable_crafting);
    }
}

/// Typed encounter event emitted during a 120 Hz simulation frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EncounterEvent {
    EnemyAlertnessChanged {
        enemy_id: StableSimId,
        archetype: EnemyArchetype,
        previous: AlertnessTier,
        current: AlertnessTier,
        tick: u64,
    },
    EnemyTelegraphStarted {
        enemy_id: StableSimId,
        archetype: EnemyArchetype,
        windup_ticks: u32,
        tick: u64,
    },
    PlayerMeleeHit {
        enemy_id: StableSimId,
        combo_step: u8,
        strike_kind: StrikeKind,
        damage: f64,
        is_crit: bool,
        is_counter_crit: bool,
        defense_outcome: DefenseOutcome,
        enemy_remaining_hp: f64,
        tick: u64,
    },
    EnemyMeleeHit {
        enemy_id: StableSimId,
        damage: f64,
        defense_outcome: DefenseOutcome,
        player_remaining_hp: f64,
        tick: u64,
    },
    PerfectParryTriggered {
        enemy_id: StableSimId,
        reflected_damage: f64,
        stagger_ticks: u32,
        counter_crit_window_ticks: u32,
        tick: u64,
    },
    EnemyDefeated {
        enemy_id: StableSimId,
        archetype: EnemyArchetype,
        loot_pile_id: u64,
        xp_awarded: u64,
        currency_dropped: u64,
        items_dropped: Vec<SimItemStack>,
        tick: u64,
    },
    LootCollected {
        loot_pile_id: u64,
        currency: u64,
        items: Vec<SimItemStack>,
        tick: u64,
    },
    ResourceGathered {
        node_id: StableSimId,
        kind: GatherNode,
        item: ItemId,
        quantity: u32,
        stamina_spent: f64,
        remaining_charges: u32,
        tick: u64,
    },
    ResourceRespawned {
        node_id: StableSimId,
        kind: GatherNode,
        tick: u64,
    },
    CraftBatchCompleted {
        station_id: Option<StationId>,
        job_id: u64,
        recipe: RecipeId,
        outputs: Vec<RecipeIngredient>,
        tick: u64,
    },
    EquipmentChanged {
        slot: EquipSlot,
        item: ItemId,
        effective_damage: f64,
        effective_armor: f64,
        tick: u64,
    },
    ConsumableUsed {
        item: ItemId,
        health_restored: f64,
        stamina_restored: f64,
        tick: u64,
    },
}

struct DefeatedDrop {
    archetype: EnemyArchetype,
    position: [f32; 3],
    xp_reward: u64,
    currency: u64,
    items: Vec<SimItemStack>,
}

/// Complete per-tick output bundle returned by [`FernbankEncounterDirector::step_120hz`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EncounterFrameEvents {
    pub tick: u64,
    pub events: Vec<EncounterEvent>,
    pub perception_events: Vec<PerceptionEvent>,
    pub vitals_outcomes: Vec<SimOutcome>,
}

// ============================================================================
// FernbankEncounterDirector
// ============================================================================

/// Cohesive 120 Hz Fernbank encounter, combat, enemy AI, gathering, and crafting director.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FernbankEncounterDirector {
    pub clock: SimClock,
    pub rng: SimRng,
    pub id_alloc: StableIdAllocator,
    pub interner: StringInterner,
    pub ids: FernbankCatalogIds,
    pub item_catalog: SimItemCatalog,
    pub recipe_catalog: RecipeCatalog,
    pub survival_schema: SurvivalSchema,
    pub factions: FactionMatrix,
    pub player: PlayerEncounterState,
    pub enemies: BTreeMap<StableSimId, EnemyEntity>,
    pub resource_nodes: BTreeMap<StableSimId, ResourceNodeEntity>,
    pub workbenches: BTreeMap<StableSimId, WorkbenchStation>,
    pub loot_piles: BTreeMap<u64, DroppedLootPile>,
    pub next_loot_pile_id: u64,
}

impl FernbankEncounterDirector {
    /// Creates a fresh 120 Hz [`FernbankEncounterDirector`] with all Fernbank item, recipe,
    /// survival vital, and faction catalogs registered and an equipped starter player.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut id_alloc = StableIdAllocator::default();
        let mut interner = StringInterner::new();

        let ids = FernbankCatalogIds {
            item_timber_log: interner.intern_item("timber_log"),
            item_iron_ore: interner.intern_item("iron_ore"),
            item_healing_herb: interner.intern_item("healing_herb"),
            item_wolf_pelt: interner.intern_item("wolf_pelt"),
            item_bandit_scrap: interner.intern_item("bandit_scrap"),
            item_rusty_blade: interner.intern_item("rusty_blade"),
            item_iron_longsword: interner.intern_item("iron_longsword"),
            item_reinforced_brigandine: interner.intern_item("reinforced_brigandine"),
            item_coastal_buckler: interner.intern_item("coastal_buckler"),
            item_herbal_tonic: interner.intern_item("herbal_tonic"),
            station_workbench: interner.intern_station("fernbank_workbench"),
            recipe_iron_longsword: interner.intern_recipe("craft_iron_longsword"),
            recipe_reinforced_brigandine: interner.intern_recipe("craft_reinforced_brigandine"),
            recipe_coastal_buckler: interner.intern_recipe("craft_coastal_buckler"),
            recipe_herbal_tonic: interner.intern_recipe("craft_herbal_tonic"),
            meter_health: interner.intern_meter("health"),
            meter_stamina: interner.intern_meter("stamina"),
            meter_hunger: interner.intern_meter("hunger"),
            meter_thirst: interner.intern_meter("thirst"),
        };

        let mut item_catalog = SimItemCatalog::new();
        for def in [
            SimItemDef {
                id: ids.item_timber_log,
                max_stack: 50,
                weight: 1.0,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_iron_ore,
                max_stack: 50,
                weight: 1.5,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_healing_herb,
                max_stack: 50,
                weight: 0.2,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_wolf_pelt,
                max_stack: 25,
                weight: 1.0,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_bandit_scrap,
                max_stack: 50,
                weight: 0.5,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_rusty_blade,
                max_stack: 1,
                weight: 2.5,
                equip_slot: Some(EquipSlot::MainHand),
            },
            SimItemDef {
                id: ids.item_iron_longsword,
                max_stack: 1,
                weight: 3.5,
                equip_slot: Some(EquipSlot::MainHand),
            },
            SimItemDef {
                id: ids.item_reinforced_brigandine,
                max_stack: 1,
                weight: 8.0,
                equip_slot: Some(EquipSlot::Chest),
            },
            SimItemDef {
                id: ids.item_coastal_buckler,
                max_stack: 1,
                weight: 3.0,
                equip_slot: Some(EquipSlot::OffHand),
            },
            SimItemDef {
                id: ids.item_herbal_tonic,
                max_stack: 20,
                weight: 0.3,
                equip_slot: Some(EquipSlot::Consumable1),
            },
        ] {
            item_catalog.register(def);
        }

        let mut recipe_catalog = RecipeCatalog::new();
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_iron_longsword,
            station: Some(ids.station_workbench),
            inputs: vec![
                RecipeIngredient {
                    item: ids.item_timber_log,
                    quantity: 2,
                },
                RecipeIngredient {
                    item: ids.item_iron_ore,
                    quantity: 3,
                },
            ],
            outputs: vec![RecipeIngredient {
                item: ids.item_iron_longsword,
                quantity: 1,
            }],
            duration_ticks: 60, // 0.50 s @ 120 Hz
        });
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_reinforced_brigandine,
            station: Some(ids.station_workbench),
            inputs: vec![
                RecipeIngredient {
                    item: ids.item_wolf_pelt,
                    quantity: 2,
                },
                RecipeIngredient {
                    item: ids.item_iron_ore,
                    quantity: 2,
                },
            ],
            outputs: vec![RecipeIngredient {
                item: ids.item_reinforced_brigandine,
                quantity: 1,
            }],
            duration_ticks: 75,
        });
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_coastal_buckler,
            station: Some(ids.station_workbench),
            inputs: vec![
                RecipeIngredient {
                    item: ids.item_timber_log,
                    quantity: 2,
                },
                RecipeIngredient {
                    item: ids.item_iron_ore,
                    quantity: 1,
                },
            ],
            outputs: vec![RecipeIngredient {
                item: ids.item_coastal_buckler,
                quantity: 1,
            }],
            duration_ticks: 45,
        });
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_herbal_tonic,
            station: None, // Craftable both portably and at a workbench
            inputs: vec![RecipeIngredient {
                item: ids.item_healing_herb,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: ids.item_herbal_tonic,
                quantity: 1,
            }],
            duration_ticks: 30,
        });

        let mut survival_schema = SurvivalSchema::new();
        survival_schema.register_meter(MeterDef {
            id: ids.meter_health,
            min: 0.0,
            max: 120.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(25.0),
            high_threshold: None,
        });
        survival_schema.register_meter(MeterDef {
            id: ids.meter_stamina,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 16.0,
            low_threshold: Some(15.0),
            high_threshold: None,
        });
        survival_schema.register_meter(MeterDef {
            id: ids.meter_hunger,
            min: 0.0,
            max: 100.0,
            initial: 90.0,
            rate_per_sec: -0.05,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        survival_schema.register_meter(MeterDef {
            id: ids.meter_thirst,
            min: 0.0,
            max: 100.0,
            initial: 90.0,
            rate_per_sec: -0.08,
            low_threshold: Some(20.0),
            high_threshold: None,
        });

        let mut factions = FactionMatrix::new();
        factions.set_standing_symmetric(
            FACTION_PLAYER,
            FACTION_BANDITS,
            AffiliationStanding::Hostile,
        );
        factions.set_standing_symmetric(
            FACTION_PLAYER,
            FACTION_WILDLIFE,
            AffiliationStanding::Hostile,
        );
        factions.set_standing_symmetric(
            FACTION_PLAYER,
            FACTION_COASTAL,
            AffiliationStanding::Hostile,
        );

        let player_id = id_alloc.alloc();
        let mut player_inv = SimInventory::new(32, 250.0);
        let _ = player_inv.add(ids.item_rusty_blade, 1, &item_catalog);
        let _ = player_inv.equip(EquipSlot::MainHand, ids.item_rusty_blade, &item_catalog);

        let base_weapon = WeaponSpec {
            id: 1,
            kind: crate::combat_defense::WeaponKind::Melee(MeleeAttackKind::Light),
            attributes: CombatAttributes {
                base_damage: 24.0,
                armor: 0.0,
                armor_penetration: 2.0,
                crit_chance: 0.12,
                crit_multiplier: 1.6,
                stun_damage: 18.0,
                time_between_attacks_ticks: 24, // 0.20 s @ 120 Hz
                stamina_cost: 12.0,
            },
            max_mag_rounds: 0,
            reload_ticks: 0,
            shots_per_fire: 0,
            range_m: 2.6,
            accepted_fire_modes: 0,
            compatibility_mask: 0,
            attack_window: AttackWindow {
                windup_ticks: 6,
                active_ticks: 10,
                recovery_ticks: 8,
            },
        };
        let base_defense_attrs = DefenseAttributes::default();
        let player_defense = DefenseState::new(100.0, base_defense_attrs.max_poise);
        let weapon_state = WeaponCombatState::for_weapon(&base_weapon, 0);

        let player = PlayerEncounterState {
            id: player_id,
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            facing: [0.0, 0.0, 1.0],
            vitals: SurvivalMeters::from_schema(&survival_schema),
            active_effects: ActiveStateEffects::default(),
            inventory: player_inv,
            wallet: Wallet::new(25),
            effective_weapon: base_weapon.clone(),
            base_weapon,
            weapon_state,
            effective_defense_attrs: base_defense_attrs,
            base_defense_attrs,
            defense: player_defense,
            effective_armor: 5.0,
            max_health_bonus: 0.0,
            combo_step: 0,
            combo_window_remaining_ticks: 0,
            portable_crafting: CraftingQueue::portable(),
        };

        Self {
            clock: SimClock::new(DEFAULT_SIM_HZ),
            rng: SimRng::new(seed),
            id_alloc,
            interner,
            ids,
            item_catalog,
            recipe_catalog,
            survival_schema,
            factions,
            player,
            enemies: BTreeMap::new(),
            resource_nodes: BTreeMap::new(),
            workbenches: BTreeMap::new(),
            loot_piles: BTreeMap::new(),
            next_loot_pile_id: 1,
        }
    }

    /// Creates a pre-populated playable Fernbank encounter zone containing all 4 hostile
    /// archetypes, all 3 resource node types, and a central Fernbank workbench station.
    #[must_use]
    pub fn default_fernbank_zone(seed: u64) -> Self {
        let mut dir = Self::new(seed);

        // Central Fernbank camp workbench and nearby resource nodes.
        dir.spawn_workbench("Fernbank Outpost Bench", [2.0, 0.0, 0.0]);
        dir.spawn_gather_node(GatherNode::TimberTree, [6.0, 0.0, 2.0]);
        dir.spawn_gather_node(GatherNode::IronVein, [-5.0, 0.0, 3.0]);
        dir.spawn_gather_node(GatherNode::HealingHerb, [3.0, 0.0, -4.0]);

        // Hostile encounters around the perimeter.
        dir.spawn_enemy(
            EnemyArchetype::BanditRaider,
            [0.0, 0.0, 16.0],
            vec![[0.0, 0.0, 16.0], [6.0, 0.0, 16.0]],
        );
        dir.spawn_enemy(
            EnemyArchetype::ShieldSentinel,
            [18.0, 0.0, 10.0],
            vec![[18.0, 0.0, 10.0], [18.0, 0.0, 4.0]],
        );
        dir.spawn_enemy(
            EnemyArchetype::WildWolf,
            [-16.0, 0.0, 12.0],
            vec![[-16.0, 0.0, 12.0], [-12.0, 0.0, 18.0]],
        );
        dir.spawn_enemy(
            EnemyArchetype::CoastalStalker,
            [12.0, 0.0, -18.0],
            vec![[12.0, 0.0, -18.0], [4.0, 0.0, -20.0]],
        );

        dir
    }

    /// Spawns a hostile enemy or wildlife entity with archetype-tuned stats, perception, and loot.
    pub fn spawn_enemy(
        &mut self,
        archetype: EnemyArchetype,
        position: [f32; 3],
        patrol_waypoints: Vec<[f32; 3]>,
    ) -> StableSimId {
        let id = self.id_alloc.alloc();
        let facing = patrol_waypoints
            .first()
            .map(|&wp| normalize3_or(sub3(wp, position), [0.0, 0.0, -1.0]))
            .unwrap_or([0.0, 0.0, -1.0]);

        let (
            max_health,
            max_stamina,
            stamina_regen_per_sec,
            patrol_speed_mps,
            chase_speed_mps,
            attack_range_m,
            uses_guard_stance,
            combat_attrs,
            attack_window,
            defense_attrs,
            perception_cfg,
            faction,
            xp_reward,
            currency_min,
            currency_max,
            loot_table,
        ) = match archetype {
            EnemyArchetype::BanditRaider => (
                80.0,
                80.0,
                12.0,
                2.2,
                4.6,
                2.3,
                false,
                CombatAttributes {
                    base_damage: 16.0,
                    armor: 8.0,
                    armor_penetration: 2.0,
                    crit_chance: 0.08,
                    crit_multiplier: 1.4,
                    stun_damage: 14.0,
                    time_between_attacks_ticks: 84, // 0.70 s
                    stamina_cost: 12.0,
                },
                AttackWindow {
                    windup_ticks: 30, // 0.25 s telegraph
                    active_ticks: 12,
                    recovery_ticks: 30,
                },
                DefenseAttributes {
                    can_defend: false,
                    ..DefenseAttributes::default()
                },
                PerceptionConfig {
                    sight_range: 20.0,
                    sight_half_angle_cos: 0.45,
                    hearing_range: 14.0,
                    sight_threat_per_step: 40.0,
                    hearing_threat_scale: 30.0,
                    threat_decay_per_step: 12.0,
                    memory_expiry_steps: 4,
                    suspicious_threshold: 25.0,
                    alerted_threshold: 60.0,
                    combat_threshold: 100.0,
                },
                FACTION_BANDITS,
                45,
                8,
                18,
                vec![
                    LootDropEntry {
                        item: self.ids.item_bandit_scrap,
                        min_qty: 1,
                        max_qty: 3,
                        drop_chance: 1.0,
                    },
                    LootDropEntry {
                        item: self.ids.item_iron_ore,
                        min_qty: 1,
                        max_qty: 2,
                        drop_chance: 0.65,
                    },
                ],
            ),
            EnemyArchetype::ShieldSentinel => (
                130.0,
                110.0,
                10.0,
                1.6,
                3.4,
                2.5,
                true,
                CombatAttributes {
                    base_damage: 22.0,
                    armor: 24.0,
                    armor_penetration: 4.0,
                    crit_chance: 0.05,
                    crit_multiplier: 1.5,
                    stun_damage: 26.0,
                    time_between_attacks_ticks: 108, // 0.90 s
                    stamina_cost: 16.0,
                },
                AttackWindow {
                    windup_ticks: 42, // 0.35 s heavy telegraph
                    active_ticks: 14,
                    recovery_ticks: 36,
                },
                DefenseAttributes {
                    can_defend: true,
                    block_mitigation: 0.75,
                    guard_stamina_drain_per_damage: 0.75,
                    perfect_parry_window_ticks: 0, // Sentinel blocks, never auto-parries
                    max_poise: 30.0,
                    guard_break_recovery_ticks: 90,
                    ..DefenseAttributes::default()
                },
                PerceptionConfig {
                    sight_range: 18.0,
                    sight_half_angle_cos: 0.5,
                    hearing_range: 12.0,
                    sight_threat_per_step: 38.0,
                    hearing_threat_scale: 25.0,
                    threat_decay_per_step: 10.0,
                    memory_expiry_steps: 5,
                    suspicious_threshold: 25.0,
                    alerted_threshold: 60.0,
                    combat_threshold: 100.0,
                },
                FACTION_BANDITS,
                80,
                15,
                30,
                vec![
                    LootDropEntry {
                        item: self.ids.item_iron_ore,
                        min_qty: 2,
                        max_qty: 3,
                        drop_chance: 1.0,
                    },
                    LootDropEntry {
                        item: self.ids.item_bandit_scrap,
                        min_qty: 2,
                        max_qty: 4,
                        drop_chance: 1.0,
                    },
                ],
            ),
            EnemyArchetype::WildWolf => (
                60.0,
                95.0,
                18.0,
                3.0,
                6.2,
                2.0,
                false,
                CombatAttributes {
                    base_damage: 14.0,
                    armor: 2.0,
                    armor_penetration: 0.0,
                    crit_chance: 0.14,
                    crit_multiplier: 1.5,
                    stun_damage: 10.0,
                    time_between_attacks_ticks: 66, // 0.55 s
                    stamina_cost: 10.0,
                },
                AttackWindow {
                    windup_ticks: 22, // 0.18 s lunge telegraph
                    active_ticks: 10,
                    recovery_ticks: 24,
                },
                DefenseAttributes {
                    can_defend: false,
                    ..DefenseAttributes::default()
                },
                PerceptionConfig {
                    sight_range: 22.0,
                    sight_half_angle_cos: 0.35,
                    hearing_range: 18.0,
                    sight_threat_per_step: 45.0,
                    hearing_threat_scale: 40.0,
                    threat_decay_per_step: 14.0,
                    memory_expiry_steps: 4,
                    suspicious_threshold: 20.0,
                    alerted_threshold: 55.0,
                    combat_threshold: 95.0,
                },
                FACTION_WILDLIFE,
                35,
                0,
                0,
                vec![LootDropEntry {
                    item: self.ids.item_wolf_pelt,
                    min_qty: 1,
                    max_qty: 2,
                    drop_chance: 1.0,
                }],
            ),
            EnemyArchetype::CoastalStalker => (
                95.0,
                100.0,
                15.0,
                2.6,
                5.4,
                2.4,
                false,
                CombatAttributes {
                    base_damage: 19.0,
                    armor: 10.0,
                    armor_penetration: 6.0,
                    crit_chance: 0.18,
                    crit_multiplier: 1.65,
                    stun_damage: 18.0,
                    time_between_attacks_ticks: 78, // 0.65 s
                    stamina_cost: 14.0,
                },
                AttackWindow {
                    windup_ticks: 28,
                    active_ticks: 12,
                    recovery_ticks: 28,
                },
                DefenseAttributes {
                    can_defend: false,
                    ..DefenseAttributes::default()
                },
                PerceptionConfig {
                    sight_range: 24.0,
                    sight_half_angle_cos: 0.4,
                    hearing_range: 16.0,
                    sight_threat_per_step: 42.0,
                    hearing_threat_scale: 35.0,
                    threat_decay_per_step: 10.0,
                    memory_expiry_steps: 5,
                    suspicious_threshold: 25.0,
                    alerted_threshold: 60.0,
                    combat_threshold: 100.0,
                },
                FACTION_COASTAL,
                65,
                10,
                22,
                vec![
                    LootDropEntry {
                        item: self.ids.item_healing_herb,
                        min_qty: 1,
                        max_qty: 2,
                        drop_chance: 0.85,
                    },
                    LootDropEntry {
                        item: self.ids.item_bandit_scrap,
                        min_qty: 1,
                        max_qty: 3,
                        drop_chance: 1.0,
                    },
                ],
            ),
        };

        let mut weapon_spec = WeaponSpec::melee(
            100 + u32::from(archetype.tag()),
            MeleeAttackKind::Medium,
            combat_attrs,
        );
        weapon_spec.range_m = f64::from(attack_range_m);
        weapon_spec.attack_window = attack_window;

        let mut defense = DefenseState::new(max_stamina, defense_attrs.max_poise);
        if uses_guard_stance {
            defense.raise_guard(&defense_attrs, self.clock.tick);
        }
        let weapon_state = WeaponCombatState::for_weapon(&weapon_spec, 0);
        let perception = PerceptionMemory::new(position, facing, faction);

        let enemy = EnemyEntity {
            id,
            archetype,
            position,
            facing,
            health: max_health,
            max_health,
            stamina_regen_per_sec,
            patrol_speed_mps,
            chase_speed_mps,
            attack_range_m,
            uses_guard_stance,
            defense,
            defense_attrs,
            weapon_spec,
            weapon_state,
            perception_cfg,
            perception,
            patrol_waypoints,
            patrol_index: 0,
            behavior: EnemyAiBehavior::Patrolling,
            counter_crit_window_ticks: 0,
            loot_table,
            xp_reward,
            currency_min,
            currency_max,
        };
        self.enemies.insert(id, enemy);
        id
    }

    /// Spawns an interactive harvestable [`ResourceNodeEntity`].
    pub fn spawn_gather_node(&mut self, kind: GatherNode, position: [f32; 3]) -> StableSimId {
        let id = self.id_alloc.alloc();
        let (max_charges, stamina_cost, yield_item, yield_qty, respawn_duration_ticks) = match kind
        {
            GatherNode::TimberTree => (3, 12.0, self.ids.item_timber_log, 2, 600),
            GatherNode::IronVein => (3, 18.0, self.ids.item_iron_ore, 2, 720),
            GatherNode::HealingHerb => (2, 6.0, self.ids.item_healing_herb, 2, 480),
        };
        self.resource_nodes.insert(
            id,
            ResourceNodeEntity {
                id,
                kind,
                position,
                interact_radius_m: 3.0,
                charges: max_charges,
                max_charges,
                stamina_cost,
                yield_item,
                yield_qty,
                respawn_duration_ticks,
                respawn_ticks_remaining: 0,
            },
        );
        id
    }

    /// Spawns a Fernbank [`WorkbenchStation`] backed by `CraftingQueue::bench`.
    pub fn spawn_workbench(&mut self, name: impl Into<String>, position: [f32; 3]) -> StableSimId {
        let id = self.id_alloc.alloc();
        self.workbenches.insert(
            id,
            WorkbenchStation {
                id,
                station_id: self.ids.station_workbench,
                name: name.into(),
                position,
                interact_radius_m: 3.5,
                queue: CraftingQueue::bench(self.ids.station_workbench),
            },
        );
        id
    }

    /// Raises (`raise == true`) or lowers (`raise == false`) the player's guard/parry stance.
    ///
    /// Wired directly to [`DefenseState::raise_guard`] / [`DefenseState::lower_guard`] and
    /// resolved against incoming enemy strikes via `combat_defense::resolve_incoming_hit`.
    pub fn player_guard_or_parry(&mut self, raise: bool) -> bool {
        if raise {
            self.player
                .defense
                .raise_guard(&self.player.effective_defense_attrs, self.clock.tick)
        } else {
            self.player.defense.lower_guard();
            false
        }
    }

    /// Executes a player melee combo strike (3-hit light/heavy chain) with stamina validation,
    /// proximity/arc hit detection, counter-crit bonus against parried enemies, and loot drops.
    pub fn player_melee_combo_strike(
        &mut self,
        strike_kind: StrikeKind,
    ) -> Result<Vec<EncounterEvent>, EncounterError> {
        if self.player.defense.stagger_remaining_ticks > 0
            || self.player.defense.guard_broken_remaining_ticks > 0
        {
            return Err(EncounterError::PlayerStaggered);
        }

        // Determine next combo step (1 -> 2 -> 3) within the active combo chain window.
        let next_step =
            if self.player.combo_window_remaining_ticks > 0 && self.player.combo_step < 3 {
                self.player.combo_step + 1
            } else {
                1
            };

        let is_heavy_blow = strike_kind == StrikeKind::Heavy || next_step == 3;
        let (dmg_mult, stam_mult, stun_mult) = match (strike_kind, next_step) {
            (StrikeKind::Heavy, _) => (1.55, 1.35, 1.75),
            (StrikeKind::Light, 1) => (1.0, 1.0, 1.0),
            (StrikeKind::Light, 2) => (1.15, 1.0, 1.15),
            (StrikeKind::Light, _) => (1.50, 1.25, 1.65),
        };

        let mut swing_spec = self.player.effective_weapon.clone();
        swing_spec.attributes.base_damage *= dmg_mult;
        swing_spec.attributes.stamina_cost *= stam_mult;
        swing_spec.attributes.stun_damage *= stun_mult;

        // Dropping guard when swinging so the player cannot simultaneously block and attack.
        self.player.defense.lower_guard();
        let stamina_spent = self
            .player
            .weapon_state
            .try_start_attack(&swing_spec, &mut self.player.defense.stamina)?;
        self.sync_player_stamina_meter(-stamina_spent);

        self.player.combo_step = next_step;
        self.player.combo_window_remaining_ticks = if next_step >= 3 {
            0
        } else {
            COMBO_CHAIN_WINDOW_TICKS
        };

        let player_pos = self.player.position;
        let player_facing = normalize3_or(self.player.facing, [0.0, 0.0, 1.0]);
        let reach = swing_spec.range_m as f32;
        let tick = self.clock.tick;

        // Collect hit candidates in deterministic StableSimId order.
        let hit_ids: Vec<StableSimId> = self
            .enemies
            .iter()
            .filter_map(|(&enemy_id, enemy)| {
                if !enemy.is_alive() {
                    return None;
                }
                let delta = sub3(enemy.position, player_pos);
                let dist = len3(delta);
                if dist > reach {
                    return None;
                }
                // Close-range melee (<= 1.25m) always connects; otherwise require front hemisphere.
                if dist <= 1.25 {
                    return Some(enemy_id);
                }
                let dir = [delta[0] / dist, delta[1] / dist, delta[2] / dist];
                if dot3(dir, player_facing) >= 0.15 {
                    Some(enemy_id)
                } else {
                    None
                }
            })
            .collect();

        let mut events = Vec::new();
        for enemy_id in hit_ids {
            let mut defeated_loot: Option<DefeatedDrop> = None;

            if let Some(enemy) = self.enemies.get_mut(&enemy_id) {
                let is_counter_crit = enemy.counter_crit_window_ticks > 0;
                let mut strike_attrs = swing_spec.attributes;
                let crit_roll = if is_counter_crit {
                    strike_attrs.crit_chance = 1.0;
                    strike_attrs.crit_multiplier *= COUNTER_CRIT_DAMAGE_MULT;
                    enemy.counter_crit_window_ticks = 0;
                    0.0
                } else {
                    self.rng.next_f64()
                };

                let outcome = resolve_attack_hit(
                    &strike_attrs,
                    enemy.weapon_spec.attributes.armor,
                    &mut enemy.defense,
                    &enemy.defense_attrs,
                    tick,
                    crit_roll,
                );

                enemy.health = (enemy.health - outcome.final_damage).max(0.0);

                // Heavy or guard-breaking blows interrupt enemy telegraphing.
                if matches!(outcome.defense_outcome, DefenseOutcome::GuardBroken { .. })
                    || (is_heavy_blow && enemy.is_telegraphing() && outcome.final_damage > 0.0)
                {
                    enemy.weapon_state.attack_elapsed_ticks = None;
                    enemy.weapon_state.hit_applied_this_swing = false;
                    enemy.defense.stagger_remaining_ticks =
                        enemy.defense.stagger_remaining_ticks.max(36);
                    enemy.behavior = EnemyAiBehavior::Staggered;
                }

                // Taking a hit immediately escalates enemy perception to Combat if still alive.
                if enemy.health > 0.0 {
                    enemy.perception.alertness = AlertnessTier::Combat;
                    enemy.perception.primary_target = Some(self.player.id);
                }

                events.push(EncounterEvent::PlayerMeleeHit {
                    enemy_id,
                    combo_step: next_step,
                    strike_kind,
                    damage: outcome.final_damage,
                    is_crit: outcome.is_crit,
                    is_counter_crit,
                    defense_outcome: outcome.defense_outcome,
                    enemy_remaining_hp: enemy.health,
                    tick,
                });

                if enemy.health <= 0.0 {
                    enemy.behavior = EnemyAiBehavior::Defeated;
                    enemy.defense.lower_guard();
                    let (currency, items) = roll_enemy_loot(enemy, &mut self.rng);
                    defeated_loot = Some(DefeatedDrop {
                        archetype: enemy.archetype,
                        position: enemy.position,
                        xp_reward: enemy.xp_reward,
                        currency,
                        items,
                    });
                }
            }

            if let Some(drop) = defeated_loot {
                let loot_pile_id =
                    self.spawn_loot_pile(drop.position, drop.currency, drop.items.clone());
                self.player.wallet.experience =
                    self.player.wallet.experience.saturating_add(drop.xp_reward);
                events.push(EncounterEvent::EnemyDefeated {
                    enemy_id,
                    archetype: drop.archetype,
                    loot_pile_id,
                    xp_awarded: drop.xp_reward,
                    currency_dropped: drop.currency,
                    items_dropped: drop.items,
                    tick,
                });
            }
        }

        if !events.is_empty() {
            self.player.weapon_state.hit_applied_this_swing = true;
        }
        Ok(events)
    }

    /// Harvests one charge from `node_id`, spending player stamina and adding the yield to inventory.
    pub fn gather_resource_node(
        &mut self,
        node_id: StableSimId,
    ) -> Result<EncounterEvent, EncounterError> {
        let player_pos = self.player.position;
        let Some(node) = self.resource_nodes.get(&node_id) else {
            return Err(EncounterError::UnknownResourceNode(node_id));
        };
        let dist = len3(sub3(node.position, player_pos));
        if dist > node.interact_radius_m {
            return Err(EncounterError::OutOfRange {
                distance_m: dist,
                max_range_m: node.interact_radius_m,
            });
        }
        if node.charges == 0 {
            return Err(EncounterError::ResourceDepleted(
                node_id,
                node.respawn_ticks_remaining,
            ));
        }
        if self.player.defense.stamina < node.stamina_cost {
            return Err(EncounterError::InsufficientStamina {
                needed: node.stamina_cost,
                available: self.player.defense.stamina,
            });
        }

        let yield_item = node.yield_item;
        let yield_qty = node.yield_qty;
        let stamina_cost = node.stamina_cost;
        let kind = node.kind;

        // Validate inventory capacity before mutating stamina or node charges (atomic).
        self.player
            .inventory
            .add(yield_item, yield_qty, &self.item_catalog)?;

        self.player.defense.stamina = (self.player.defense.stamina - stamina_cost).max(0.0);
        self.sync_player_stamina_meter(-stamina_cost);

        let node_mut = self.resource_nodes.get_mut(&node_id).unwrap();
        node_mut.charges -= 1;
        if node_mut.charges == 0 {
            node_mut.respawn_ticks_remaining = node_mut.respawn_duration_ticks;
        }

        Ok(EncounterEvent::ResourceGathered {
            node_id,
            kind,
            item: yield_item,
            quantity: yield_qty,
            stamina_spent: stamina_cost,
            remaining_charges: node_mut.charges,
            tick: self.clock.tick,
        })
    }

    /// Enqueues a crafting job at a nearby [`WorkbenchStation`] using `foreplay_sim::crafting`.
    pub fn enqueue_craft_at_workbench(
        &mut self,
        workbench_id: StableSimId,
        recipe_id: RecipeId,
        batches: u32,
    ) -> Result<u64, EncounterError> {
        let player_pos = self.player.position;
        let Some(wb) = self.workbenches.get_mut(&workbench_id) else {
            return Err(EncounterError::UnknownWorkbench(workbench_id));
        };
        let dist = len3(sub3(wb.position, player_pos));
        if dist > wb.interact_radius_m {
            return Err(EncounterError::OutOfRange {
                distance_m: dist,
                max_range_m: wb.interact_radius_m,
            });
        }
        let job_id = wb.queue.enqueue(
            self.player.id,
            recipe_id,
            batches,
            &self.recipe_catalog,
            &mut self.player.inventory,
        )?;
        Ok(job_id)
    }

    /// Enqueues a portable hand-crafting job (e.g. `herbal_tonic`) on the player's queue.
    pub fn enqueue_portable_craft(
        &mut self,
        recipe_id: RecipeId,
        batches: u32,
    ) -> Result<u64, EncounterError> {
        let job_id = self.player.portable_crafting.enqueue(
            self.player.id,
            recipe_id,
            batches,
            &self.recipe_catalog,
            &mut self.player.inventory,
        )?;
        Ok(job_id)
    }

    /// Equips `item` from player inventory into `slot` and recalculates player combat/defense stats.
    pub fn equip_player_item(
        &mut self,
        slot: EquipSlot,
        item: ItemId,
    ) -> Result<EncounterEvent, EncounterError> {
        self.player
            .inventory
            .equip(slot, item, &self.item_catalog)?;
        self.recompute_player_equipment_stats();
        Ok(EncounterEvent::EquipmentChanged {
            slot,
            item,
            effective_damage: self.player.effective_weapon.attributes.base_damage,
            effective_armor: self.player.effective_armor,
            tick: self.clock.tick,
        })
    }

    /// Collects all uncollected [`DroppedLootPile`]s within `radius_m` of the player.
    pub fn collect_nearby_loot(&mut self, radius_m: f32) -> Vec<EncounterEvent> {
        let player_pos = self.player.position;
        let tick = self.clock.tick;
        let mut events = Vec::new();

        for pile in self.loot_piles.values_mut() {
            if pile.collected {
                continue;
            }
            if len3(sub3(pile.position, player_pos)) > radius_m {
                continue;
            }
            let mut collected_items = Vec::new();
            for stack in &pile.items {
                if self
                    .player
                    .inventory
                    .add(stack.item, stack.quantity, &self.item_catalog)
                    .is_ok()
                {
                    collected_items.push(*stack);
                }
            }
            self.player.wallet.currency = self.player.wallet.currency.saturating_add(pile.currency);
            pile.collected = true;
            events.push(EncounterEvent::LootCollected {
                loot_pile_id: pile.id,
                currency: pile.currency,
                items: collected_items,
                tick,
            });
        }
        events
    }

    /// Consumes one `herbal_tonic` from inventory to restore player health and stamina.
    pub fn use_healing_tonic(&mut self) -> Result<EncounterEvent, EncounterError> {
        let tonic = self.ids.item_herbal_tonic;
        if self.player.inventory.count(tonic) == 0 {
            return Err(EncounterError::NoConsumableAvailable);
        }
        self.player.inventory.remove(tonic, 1)?;

        let mut outcomes = SimEventQueue::new();
        let before_hp = self.player.health(&self.ids);
        let _ = self.player.vitals.apply_delta(
            self.player.id,
            self.ids.meter_health,
            35.0,
            &self.survival_schema,
            &mut outcomes,
        );
        let after_hp = self.player.health(&self.ids);

        let before_stam = self.player.defense.stamina;
        self.player.defense.stamina =
            (self.player.defense.stamina + 25.0).min(self.player.defense.max_stamina);
        let stam_delta = self.player.defense.stamina - before_stam;
        self.sync_player_stamina_meter(stam_delta);

        Ok(EncounterEvent::ConsumableUsed {
            item: tonic,
            health_restored: (after_hp - before_hp).max(0.0),
            stamina_restored: stam_delta.max(0.0),
            tick: self.clock.tick,
        })
    }

    /// Advances the entire Fernbank encounter simulation by one fixed 120 Hz tick.
    pub fn step_120hz(
        &mut self,
        player_pos: [f32; 3],
        player_vel: [f32; 3],
        input: EncounterInput,
    ) -> EncounterFrameEvents {
        self.clock.advance();
        let tick = self.clock.tick;
        let dt = self.clock.dt_secs() as f32;
        let dt_f64 = self.clock.dt_secs();

        let mut frame = EncounterFrameEvents {
            tick,
            events: Vec::new(),
            perception_events: Vec::new(),
            vitals_outcomes: Vec::new(),
        };

        // 1. Update player spatial state & facing.
        self.player.position = player_pos;
        self.player.velocity = player_vel;
        if let Some(aim) = input.aim_dir {
            self.player.facing = normalize3_or(aim, self.player.facing);
        } else if len3(player_vel) > 0.05 {
            self.player.facing = normalize3_or(player_vel, self.player.facing);
        }

        // 2. Step player weapon, defense, combo window, and 120 Hz survival vitals.
        self.player
            .weapon_state
            .step_tick(&self.player.effective_weapon);
        self.player
            .defense
            .step_tick(&self.player.effective_defense_attrs);
        if self.player.combo_window_remaining_ticks > 0 {
            self.player.combo_window_remaining_ticks -= 1;
            if self.player.combo_window_remaining_ticks == 0 {
                self.player.combo_step = 0;
            }
        }
        self.step_player_vitals(dt_f64, &mut frame.vitals_outcomes);

        // 3. Apply player encounter inputs (guard/parry, melee combo, gather, loot, consumable).
        if input.guard_held {
            self.player_guard_or_parry(true);
        } else {
            self.player_guard_or_parry(false);
        }

        if let Some(strike_kind) = input.melee_strike
            && let Ok(strike_events) = self.player_melee_combo_strike(strike_kind)
        {
            frame.events.extend(strike_events);
        }

        if input.gather_nearest
            && let Some(node_id) = self.find_nearest_ready_node(player_pos)
            && let Ok(ev) = self.gather_resource_node(node_id)
        {
            frame.events.push(ev);
        }

        if input.collect_nearby_loot {
            frame
                .events
                .extend(self.collect_nearby_loot(DEFAULT_LOOT_PICKUP_RADIUS_M));
        }

        if input.use_consumable
            && let Ok(ev) = self.use_healing_tonic()
        {
            frame.events.push(ev);
        }

        // 4. Step enemy AI (8 Hz perception, patrol/investigate/chase, telegraph & attack resolution).
        self.step_enemies(tick, dt, dt_f64, &mut frame);

        // 5. Step resource node respawn timers.
        for node in self.resource_nodes.values_mut() {
            if node.respawn_ticks_remaining > 0 {
                node.respawn_ticks_remaining -= 1;
                if node.respawn_ticks_remaining == 0 {
                    node.charges = node.max_charges;
                    frame.events.push(EncounterEvent::ResourceRespawned {
                        node_id: node.id,
                        kind: node.kind,
                        tick,
                    });
                }
            }
        }

        // 6. Step portable & workbench crafting queues.
        self.step_all_crafting_queues(tick, &mut frame.events);

        frame
    }

    /// Computes a canonical FNV-1a 64-bit digest of the entire encounter director state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u64(self.clock.tick);
        h.write_u32(self.clock.hz);
        h.write_u64(self.rng.state());
        self.factions.hash_into(&mut h);
        self.player.hash_into(&mut h);

        h.write_u32(self.enemies.len() as u32);
        for enemy in self.enemies.values() {
            enemy.hash_into(&mut h);
        }

        h.write_u32(self.resource_nodes.len() as u32);
        for node in self.resource_nodes.values() {
            node.hash_into(&mut h);
        }

        h.write_u32(self.workbenches.len() as u32);
        for wb in self.workbenches.values() {
            wb.hash_into(&mut h);
        }

        h.write_u32(self.loot_piles.len() as u32);
        for pile in self.loot_piles.values() {
            pile.hash_into(&mut h);
        }

        h.finish()
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    fn find_nearest_ready_node(&self, player_pos: [f32; 3]) -> Option<StableSimId> {
        let mut best: Option<(StableSimId, f32)> = None;
        for (&id, node) in &self.resource_nodes {
            if !node.is_ready() {
                continue;
            }
            let dist = len3(sub3(node.position, player_pos));
            if dist <= node.interact_radius_m {
                match best {
                    None => best = Some((id, dist)),
                    Some((_, best_dist)) if dist < best_dist => best = Some((id, dist)),
                    _ => {}
                }
            }
        }
        best.map(|(id, _)| id)
    }

    fn spawn_loot_pile(
        &mut self,
        position: [f32; 3],
        currency: u64,
        items: Vec<SimItemStack>,
    ) -> u64 {
        let id = self.next_loot_pile_id;
        self.next_loot_pile_id = self.next_loot_pile_id.wrapping_add(1);
        self.loot_piles.insert(
            id,
            DroppedLootPile {
                id,
                position,
                items,
                currency,
                collected: false,
            },
        );
        id
    }

    fn recompute_player_equipment_stats(&mut self) {
        let mut weapon = self.player.base_weapon.clone();
        let mut defense = self.player.base_defense_attrs;
        let mut armor = 5.0;
        let mut max_hp_bonus = 0.0;

        if self.player.inventory.equipped_in(EquipSlot::MainHand)
            == Some(self.ids.item_iron_longsword)
        {
            weapon.attributes.base_damage += 16.0;
            weapon.attributes.crit_chance = (weapon.attributes.crit_chance + 0.08).min(1.0);
            weapon.attributes.armor_penetration += 8.0;
            weapon.attributes.stun_damage += 6.0;
            weapon.range_m += 0.35;
        }
        if self.player.inventory.equipped_in(EquipSlot::Chest)
            == Some(self.ids.item_reinforced_brigandine)
        {
            armor += 25.0;
            max_hp_bonus += 20.0;
        }
        if self.player.inventory.equipped_in(EquipSlot::OffHand)
            == Some(self.ids.item_coastal_buckler)
        {
            defense.block_mitigation = (defense.block_mitigation + 0.10).min(0.95);
            defense.max_poise += 20.0;
            self.player.defense.poise = self.player.defense.poise.min(defense.max_poise);
        }

        self.player.effective_weapon = weapon;
        self.player.effective_defense_attrs = defense;
        self.player.effective_armor = armor;
        self.player.max_health_bonus = max_hp_bonus;
    }

    fn sync_player_stamina_meter(&mut self, delta: f64) {
        let mut ignored = SimEventQueue::new();
        let _ = self.player.vitals.apply_delta(
            self.player.id,
            self.ids.meter_stamina,
            delta,
            &self.survival_schema,
            &mut ignored,
        );
    }

    fn step_player_vitals(&mut self, dt_secs: f64, out_outcomes: &mut Vec<SimOutcome>) {
        let mut q = SimEventQueue::new();
        let regen_stamina = !self.player.defense.blocking
            && self.player.weapon_state.attack_elapsed_ticks.is_none();

        for meter_def in self.survival_schema.all_meters() {
            if self.player.vitals.is_disabled(meter_def.id) {
                continue;
            }
            if meter_def.id == self.ids.meter_stamina {
                if regen_stamina && meter_def.rate_per_sec > 0.0 {
                    let delta = meter_def.rate_per_sec * dt_secs;
                    self.player.defense.stamina =
                        (self.player.defense.stamina + delta).min(self.player.defense.max_stamina);
                    let _ = self.player.vitals.apply_delta(
                        self.player.id,
                        meter_def.id,
                        delta,
                        &self.survival_schema,
                        &mut q,
                    );
                }
            } else if meter_def.rate_per_sec != 0.0 {
                let delta = meter_def.rate_per_sec * dt_secs;
                let _ = self.player.vitals.apply_delta(
                    self.player.id,
                    meter_def.id,
                    delta,
                    &self.survival_schema,
                    &mut q,
                );
            }
        }
        out_outcomes.extend(q.drain());
    }

    fn step_enemies(&mut self, tick: u64, dt: f32, dt_f64: f64, frame: &mut EncounterFrameEvents) {
        let player_id = self.player.id;
        let player_pos = self.player.position;
        let player_speed = len3(self.player.velocity);
        let player_alive = self.player.is_alive(&self.ids);

        let enemy_ids: Vec<StableSimId> = self.enemies.keys().copied().collect();
        for enemy_id in enemy_ids {
            let mut incoming_strike: Option<(CombatAttributes, f64)> = None;
            let mut defeated_loot: Option<DefeatedDrop> = None;

            if let Some(enemy) = self.enemies.get_mut(&enemy_id) {
                if !enemy.is_alive() {
                    continue;
                }

                // 1. Tick enemy weapon, defense, stamina regen, and counter-crit window.
                enemy.weapon_state.step_tick(&enemy.weapon_spec);
                enemy.defense.step_tick(&enemy.defense_attrs);
                if enemy.counter_crit_window_ticks > 0 {
                    enemy.counter_crit_window_ticks -= 1;
                }
                if enemy.weapon_state.attack_elapsed_ticks.is_none()
                    && enemy.defense.stagger_remaining_ticks == 0
                {
                    enemy.defense.stamina = (enemy.defense.stamina
                        + enemy.stamina_regen_per_sec * dt_f64)
                        .min(enemy.defense.max_stamina);
                }

                // 2. Push sight + movement-noise stimuli strictly on the 8 Hz (15-tick) boundary
                //    so each 8 Hz step evaluates one clean perception sample rather than 15 duplicates.
                enemy.perception.observer_pos = enemy.position;
                enemy.perception.observer_forward = enemy.facing;
                if tick > 0 && tick.is_multiple_of(crate::social_economy::PERCEPTION_CADENCE_TICKS)
                {
                    if player_alive {
                        enemy.perception.push_stimulus(PerceptionStimulus {
                            target: player_id,
                            target_faction: FACTION_PLAYER,
                            position: player_pos,
                            kind: StimulusKind::Sight { occluded: false },
                        });
                        if player_speed > 0.25 {
                            enemy.perception.push_stimulus(PerceptionStimulus {
                                target: player_id,
                                target_faction: FACTION_PLAYER,
                                position: player_pos,
                                kind: StimulusKind::Sound {
                                    loudness: (player_speed / 4.0).clamp(0.25, 1.5),
                                },
                            });
                        }
                    }

                    let p_events = step_perception_8hz(
                        tick,
                        enemy.id,
                        &enemy.perception_cfg,
                        &mut enemy.perception,
                        &self.factions,
                    );
                    for pev in p_events {
                        if let PerceptionEvent::AlertnessChanged {
                            previous, current, ..
                        } = pev
                        {
                            frame.events.push(EncounterEvent::EnemyAlertnessChanged {
                                enemy_id: enemy.id,
                                archetype: enemy.archetype,
                                previous,
                                current,
                                tick,
                            });
                        }
                        frame.perception_events.push(pev);
                    }
                }

                // 3. Staggered or guard-broken enemies cannot move or attack.
                if enemy.defense.stagger_remaining_ticks > 0
                    || enemy.defense.guard_broken_remaining_ticks > 0
                {
                    enemy.behavior = EnemyAiBehavior::Staggered;
                    continue;
                }

                // 4. Advance active attack telegraph / active strike / recovery phases.
                let mut skip_ai_locomotion = false;
                match enemy.weapon_state.current_phase(&enemy.weapon_spec) {
                    AttackPhase::Windup => {
                        let elapsed = enemy.weapon_state.attack_elapsed_ticks.unwrap_or(0);
                        let remaining = enemy
                            .weapon_spec
                            .attack_window
                            .windup_ticks
                            .saturating_sub(elapsed);
                        enemy.behavior = EnemyAiBehavior::Telegraphing {
                            ticks_remaining: remaining,
                        };
                        // Track player direction during windup.
                        enemy.facing =
                            normalize3_or(sub3(player_pos, enemy.position), enemy.facing);
                        skip_ai_locomotion = true;
                    }
                    AttackPhase::Active => {
                        if !enemy.weapon_state.hit_applied_this_swing && player_alive {
                            enemy.weapon_state.hit_applied_this_swing = true;
                            let dist = len3(sub3(player_pos, enemy.position));
                            if dist <= enemy.attack_range_m + 0.35 {
                                let crit_roll = self.rng.next_f64();
                                incoming_strike = Some((enemy.weapon_spec.attributes, crit_roll));
                            }
                        }
                        enemy.behavior = EnemyAiBehavior::Recovering;
                        skip_ai_locomotion = true;
                    }
                    AttackPhase::Recovery => {
                        enemy.behavior = EnemyAiBehavior::Recovering;
                        skip_ai_locomotion = true;
                    }
                    AttackPhase::Idle => {}
                }

                // 5. High-level AI movement & attack initiation by alertness tier.
                if !skip_ai_locomotion {
                    match enemy.perception.alertness {
                        AlertnessTier::Combat if player_alive => {
                            let to_player = sub3(player_pos, enemy.position);
                            let dist = len3(to_player);
                            if dist > f32::EPSILON {
                                enemy.facing = [
                                    to_player[0] / dist,
                                    to_player[1] / dist,
                                    to_player[2] / dist,
                                ];
                            }

                            if dist <= enemy.attack_range_m {
                                // Try to start a telegraphed attack.
                                enemy.defense.lower_guard();
                                if enemy
                                    .weapon_state
                                    .try_start_attack(
                                        &enemy.weapon_spec,
                                        &mut enemy.defense.stamina,
                                    )
                                    .is_ok()
                                {
                                    let windup = enemy.weapon_spec.attack_window.windup_ticks;
                                    enemy.behavior = EnemyAiBehavior::Telegraphing {
                                        ticks_remaining: windup,
                                    };
                                    frame.events.push(EncounterEvent::EnemyTelegraphStarted {
                                        enemy_id: enemy.id,
                                        archetype: enemy.archetype,
                                        windup_ticks: windup,
                                        tick,
                                    });
                                } else {
                                    if enemy.uses_guard_stance {
                                        enemy.defense.raise_guard(&enemy.defense_attrs, tick);
                                    }
                                    enemy.behavior = EnemyAiBehavior::Chasing;
                                }
                            } else {
                                if enemy.uses_guard_stance {
                                    enemy.defense.raise_guard(&enemy.defense_attrs, tick);
                                }
                                let step = (enemy.chase_speed_mps * dt).min(dist);
                                enemy.position = [
                                    enemy.position[0] + enemy.facing[0] * step,
                                    enemy.position[1] + enemy.facing[1] * step,
                                    enemy.position[2] + enemy.facing[2] * step,
                                ];
                                enemy.behavior = EnemyAiBehavior::Chasing;
                            }
                        }
                        AlertnessTier::Suspicious | AlertnessTier::Alerted => {
                            if let Some(target_pos) =
                                enemy.perception.last_known_position(player_id)
                            {
                                let to_target = sub3(target_pos, enemy.position);
                                let dist = len3(to_target);
                                if dist > 0.35 {
                                    let dir = [
                                        to_target[0] / dist,
                                        to_target[1] / dist,
                                        to_target[2] / dist,
                                    ];
                                    enemy.facing = dir;
                                    let step = (enemy.patrol_speed_mps * 1.2 * dt).min(dist);
                                    enemy.position = [
                                        enemy.position[0] + dir[0] * step,
                                        enemy.position[1] + dir[1] * step,
                                        enemy.position[2] + dir[2] * step,
                                    ];
                                }
                            }
                            enemy.behavior = EnemyAiBehavior::Investigating;
                        }
                        _ => {
                            // Patrol along waypoints.
                            if !enemy.patrol_waypoints.is_empty() {
                                let wp = enemy.patrol_waypoints
                                    [enemy.patrol_index % enemy.patrol_waypoints.len()];
                                let to_wp = sub3(wp, enemy.position);
                                let dist = len3(to_wp);
                                if dist <= 0.25 {
                                    enemy.patrol_index =
                                        (enemy.patrol_index + 1) % enemy.patrol_waypoints.len();
                                } else {
                                    let dir = [to_wp[0] / dist, to_wp[1] / dist, to_wp[2] / dist];
                                    enemy.facing = dir;
                                    let step = (enemy.patrol_speed_mps * dt).min(dist);
                                    enemy.position = [
                                        enemy.position[0] + dir[0] * step,
                                        enemy.position[1] + dir[1] * step,
                                        enemy.position[2] + dir[2] * step,
                                    ];
                                }
                            }
                            enemy.behavior = EnemyAiBehavior::Patrolling;
                        }
                    }
                }
            }

            // 6. Resolve incoming enemy strike against player defense (block / perfect parry / guard break / unblocked).
            if let Some((enemy_attrs, crit_roll)) = incoming_strike {
                let before_stam = self.player.defense.stamina;
                let hit = resolve_attack_hit(
                    &enemy_attrs,
                    self.player.effective_armor,
                    &mut self.player.defense,
                    &self.player.effective_defense_attrs,
                    tick,
                    crit_roll,
                );
                let stam_delta = self.player.defense.stamina - before_stam;
                if stam_delta != 0.0 {
                    self.sync_player_stamina_meter(stam_delta);
                }

                if hit.final_damage > 0.0 {
                    let mut q = SimEventQueue::new();
                    let _ = self.player.vitals.apply_delta(
                        self.player.id,
                        self.ids.meter_health,
                        -hit.final_damage,
                        &self.survival_schema,
                        &mut q,
                    );
                    frame.vitals_outcomes.extend(q.drain());
                }

                let player_hp = self.player.health(&self.ids);
                frame.events.push(EncounterEvent::EnemyMeleeHit {
                    enemy_id,
                    damage: hit.final_damage,
                    defense_outcome: hit.defense_outcome,
                    player_remaining_hp: player_hp,
                    tick,
                });

                // On PerfectParry, stagger enemy, reflect damage, and open counter-crit window!
                if let DefenseOutcome::PerfectParry {
                    reflected_damage,
                    attacker_stagger_ticks,
                    ..
                } = hit.defense_outcome
                    && let Some(enemy) = self.enemies.get_mut(&enemy_id)
                {
                    let counter_window =
                        attacker_stagger_ticks.saturating_add(COUNTER_CRIT_BONUS_TICKS);
                    enemy.health = (enemy.health - reflected_damage).max(0.0);
                    enemy.defense.stagger_remaining_ticks = attacker_stagger_ticks;
                    enemy.weapon_state.attack_elapsed_ticks = None;
                    enemy.weapon_state.hit_applied_this_swing = false;
                    enemy.counter_crit_window_ticks = counter_window;
                    enemy.behavior = EnemyAiBehavior::Staggered;

                    frame.events.push(EncounterEvent::PerfectParryTriggered {
                        enemy_id,
                        reflected_damage,
                        stagger_ticks: attacker_stagger_ticks,
                        counter_crit_window_ticks: counter_window,
                        tick,
                    });

                    if enemy.health <= 0.0 {
                        enemy.behavior = EnemyAiBehavior::Defeated;
                        enemy.defense.lower_guard();
                        let (currency, items) = roll_enemy_loot(enemy, &mut self.rng);
                        defeated_loot = Some(DefeatedDrop {
                            archetype: enemy.archetype,
                            position: enemy.position,
                            xp_reward: enemy.xp_reward,
                            currency,
                            items,
                        });
                    }
                }
            }

            if let Some(drop) = defeated_loot {
                let loot_pile_id =
                    self.spawn_loot_pile(drop.position, drop.currency, drop.items.clone());
                self.player.wallet.experience =
                    self.player.wallet.experience.saturating_add(drop.xp_reward);
                frame.events.push(EncounterEvent::EnemyDefeated {
                    enemy_id,
                    archetype: drop.archetype,
                    loot_pile_id,
                    xp_awarded: drop.xp_reward,
                    currency_dropped: drop.currency,
                    items_dropped: drop.items,
                    tick,
                });
            }
        }
    }

    fn step_all_crafting_queues(&mut self, tick: u64, out_events: &mut Vec<EncounterEvent>) {
        // Step player portable crafting queue.
        step_single_crafting_queue(
            &mut self.player.portable_crafting,
            &self.recipe_catalog,
            &self.item_catalog,
            &mut self.player.inventory,
            tick,
            out_events,
        );

        // Step all workbench crafting queues in deterministic StableSimId order.
        for wb in self.workbenches.values_mut() {
            step_single_crafting_queue(
                &mut wb.queue,
                &self.recipe_catalog,
                &self.item_catalog,
                &mut self.player.inventory,
                tick,
                out_events,
            );
        }
    }
}

fn step_single_crafting_queue(
    queue: &mut CraftingQueue,
    recipes: &RecipeCatalog,
    items: &SimItemCatalog,
    player_inv: &mut SimInventory,
    tick: u64,
    out_events: &mut Vec<EncounterEvent>,
) {
    let mut job_done = false;
    if let Some(job) = queue.active.as_mut() {
        job.ticks_remaining_in_batch = job.ticks_remaining_in_batch.saturating_sub(1);
        if job.ticks_remaining_in_batch == 0 {
            if let Some(recipe) = recipes.get(job.recipe) {
                for out in &recipe.outputs {
                    let _ = player_inv.add(out.item, out.quantity, items);
                }
                out_events.push(EncounterEvent::CraftBatchCompleted {
                    station_id: queue.station_id,
                    job_id: job.job_id,
                    recipe: job.recipe,
                    outputs: recipe.outputs.clone(),
                    tick,
                });
                job.completed_batches += 1;
                if job.completed_batches >= job.total_batches {
                    job_done = true;
                } else {
                    job.ticks_remaining_in_batch = recipe.duration_ticks.max(1);
                }
            } else {
                job_done = true;
            }
        }
    }
    if job_done {
        queue.active = if queue.waiting.is_empty() {
            None
        } else {
            Some(queue.waiting.remove(0))
        };
    }
}

fn roll_enemy_loot(enemy: &EnemyEntity, rng: &mut SimRng) -> (u64, Vec<SimItemStack>) {
    let currency = if enemy.currency_max > enemy.currency_min {
        let span = (enemy.currency_max - enemy.currency_min + 1) as u32;
        enemy.currency_min + u64::from(rng.range_u32(0, span))
    } else {
        enemy.currency_min
    };

    let mut items = Vec::new();
    for entry in &enemy.loot_table {
        if rng.chance(entry.drop_chance) {
            let qty = if entry.max_qty > entry.min_qty {
                rng.range_u32(entry.min_qty, entry.max_qty + 1)
            } else {
                entry.min_qty
            };
            if qty > 0 {
                items.push(SimItemStack {
                    item: entry.item,
                    quantity: qty,
                });
            }
        }
    }
    (currency, items)
}

// ============================================================================
// Math & Canonical Hashing Helpers
// ============================================================================

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn normalize3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = len3(v);
    if len <= f32::EPSILON {
        fallback
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

fn write_vec3(h: &mut SimHasher, v: [f32; 3]) {
    for c in v {
        h.write_f32(c);
    }
}

fn hash_defense_state(h: &mut SimHasher, d: &DefenseState) {
    h.write_bool(d.blocking);
    h.write_bool(d.guard_raised_tick.is_some());
    if let Some(t) = d.guard_raised_tick {
        h.write_u64(t);
    }
    h.write_f64(d.stamina);
    h.write_f64(d.max_stamina);
    h.write_f64(d.poise);
    h.write_u32(d.guard_broken_remaining_ticks);
    h.write_u32(d.stagger_remaining_ticks);
}

fn hash_weapon_state(h: &mut SimHasher, w: &WeaponCombatState) {
    h.write_u32(w.cooldown_remaining_ticks);
    h.write_bool(w.attack_elapsed_ticks.is_some());
    if let Some(e) = w.attack_elapsed_ticks {
        h.write_u32(e);
    }
    h.write_u8(w.combo_index);
    h.write_bool(w.hit_applied_this_swing);
}

fn hash_crafting_queue(h: &mut SimHasher, q: &CraftingQueue) {
    h.write_bool(q.station_id.is_some());
    if let Some(sid) = q.station_id {
        h.write_u32(sid.0);
    }
    h.write_u64(q.next_job_id);
    h.write_bool(q.active.is_some());
    if let Some(job) = &q.active {
        h.write_u64(job.job_id);
        h.write_u32(job.recipe.0);
        h.write_u32(job.completed_batches);
        h.write_u32(job.ticks_remaining_in_batch);
    }
    h.write_u32(q.waiting.len() as u32);
    for job in &q.waiting {
        h.write_u64(job.job_id);
        h.write_u32(job.recipe.0);
        h.write_u32(job.total_batches);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enemy_8hz_detection_and_chase() {
        let mut dir = FernbankEncounterDirector::new(0x15C0_0001);
        // Spawn a bandit at z = 12.0 facing toward the player at origin (0, 0, 0).
        let bandit_id = dir.spawn_enemy(
            EnemyArchetype::BanditRaider,
            [0.0, 0.0, 12.0],
            vec![[0.0, 0.0, 0.0]],
        );

        let initial_z = dir.enemies[&bandit_id].position[2];
        assert_eq!(
            dir.enemies[&bandit_id].perception.alertness,
            AlertnessTier::Unaware
        );

        let mut tiers_seen = Vec::new();
        // Step 120 ticks (1.0 s = eight 8 Hz perception ticks).
        for _ in 0..120 {
            let frame = dir.step_120hz([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], EncounterInput::default());
            for ev in frame.events {
                if let EncounterEvent::EnemyAlertnessChanged { current, tick, .. } = ev {
                    // Perception transitions must occur strictly on 8 Hz (15-tick) boundaries.
                    assert_eq!(tick % 15, 0);
                    tiers_seen.push(current);
                }
            }
        }

        assert!(
            tiers_seen.contains(&AlertnessTier::Suspicious),
            "expected Suspicious tier transition, got {tiers_seen:?}"
        );
        assert!(
            tiers_seen.contains(&AlertnessTier::Alerted),
            "expected Alerted tier transition, got {tiers_seen:?}"
        );
        assert!(
            tiers_seen.contains(&AlertnessTier::Combat),
            "expected Combat tier transition, got {tiers_seen:?}"
        );

        let bandit = &dir.enemies[&bandit_id];
        assert_eq!(bandit.perception.alertness, AlertnessTier::Combat);
        assert!(
            bandit.position[2] < initial_z - 1.0,
            "bandit should have chased closer to player: initial={initial_z}, now={}",
            bandit.position[2]
        );
    }

    #[test]
    fn player_three_hit_melee_combo_defeats_enemy_and_drops_loot() {
        let mut dir = FernbankEncounterDirector::new(0x15C0_0002);
        let wolf_id = dir.spawn_enemy(EnemyArchetype::WildWolf, [0.0, 0.0, 1.8], vec![]);

        let mut combo_steps_hit = Vec::new();
        let mut defeated_pile_id = None;

        // Execute 3-hit melee combo spaced by weapon cooldown (24 ticks).
        for hit_num in 0..3 {
            let input = EncounterInput {
                melee_strike: Some(StrikeKind::Light),
                aim_dir: Some([0.0, 0.0, 1.0]),
                ..EncounterInput::default()
            };
            let frame = dir.step_120hz([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], input);
            for ev in frame.events {
                match ev {
                    EncounterEvent::PlayerMeleeHit {
                        combo_step,
                        enemy_id,
                        ..
                    } if enemy_id == wolf_id => combo_steps_hit.push(combo_step),
                    EncounterEvent::EnemyDefeated {
                        enemy_id,
                        loot_pile_id,
                        items_dropped,
                        xp_awarded,
                        ..
                    } if enemy_id == wolf_id => {
                        assert!(xp_awarded > 0);
                        assert!(!items_dropped.is_empty());
                        defeated_pile_id = Some(loot_pile_id);
                    }
                    _ => {}
                }
            }
            if hit_num < 2 {
                // Wait out attack cooldown + window while staying inside combo chain window (120 ticks).
                for _ in 0..26 {
                    dir.step_120hz([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], EncounterInput::default());
                }
            }
        }

        assert_eq!(combo_steps_hit, vec![1, 2, 3]);
        assert!(!dir.enemies[&wolf_id].is_alive());
        assert!(defeated_pile_id.is_some());
        assert!(dir.player.wallet.experience >= 35);

        // Collect dropped wolf pelt loot.
        let frame = dir.step_120hz(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            EncounterInput {
                collect_nearby_loot: true,
                ..EncounterInput::default()
            },
        );
        assert!(
            frame
                .events
                .iter()
                .any(|e| matches!(e, EncounterEvent::LootCollected { .. }))
        );
        assert!(dir.player.inventory.count(dir.ids.item_wolf_pelt) >= 1);
    }

    #[test]
    fn timed_perfect_parry_staggers_enemy_and_opens_counter_crit() {
        let mut dir = FernbankEncounterDirector::new(0x15C0_0003);
        let raider_id = dir.spawn_enemy(EnemyArchetype::BanditRaider, [0.0, 0.0, 2.0], vec![]);

        // Escalate raider to Combat so it initiates a telegraphed attack.
        dir.enemies
            .get_mut(&raider_id)
            .unwrap()
            .perception
            .alertness = AlertnessTier::Combat;
        dir.enemies
            .get_mut(&raider_id)
            .unwrap()
            .perception
            .primary_target = Some(dir.player.id);

        let mut parry_triggered = false;
        let mut saw_telegraph = false;

        // Run ticks until the raider telegraphs; raise guard near the end of windup for a perfect parry!
        for _ in 0..120 {
            let telegraph_rem = match dir.enemies[&raider_id].behavior {
                EnemyAiBehavior::Telegraphing { ticks_remaining } => Some(ticks_remaining),
                _ => None,
            };
            if telegraph_rem.is_some() {
                saw_telegraph = true;
            }
            // Raise guard when windup has <= 8 ticks left (well inside 18-tick perfect-parry window).
            let guard_held = telegraph_rem.is_some_and(|rem| rem <= 8);

            let frame = dir.step_120hz(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                EncounterInput {
                    guard_held,
                    aim_dir: Some([0.0, 0.0, 1.0]),
                    ..EncounterInput::default()
                },
            );
            for ev in frame.events {
                if let EncounterEvent::PerfectParryTriggered {
                    enemy_id,
                    reflected_damage,
                    stagger_ticks,
                    counter_crit_window_ticks,
                    ..
                } = ev
                    && enemy_id == raider_id
                {
                    assert!(reflected_damage > 0.0);
                    assert!(stagger_ticks > 0);
                    assert!(counter_crit_window_ticks > stagger_ticks);
                    parry_triggered = true;
                }
            }
            if parry_triggered {
                break;
            }
        }

        assert!(saw_telegraph, "enemy should have telegraphed its attack");
        assert!(parry_triggered, "timed guard should trigger PerfectParry");
        assert_eq!(dir.enemies[&raider_id].behavior, EnemyAiBehavior::Staggered);
        assert!(dir.enemies[&raider_id].counter_crit_window_ticks > 0);

        // Immediately execute a counter-strike and verify guaranteed counter-crit!
        let counter_events = dir
            .player_melee_combo_strike(StrikeKind::Heavy)
            .expect("counter strike succeeds");
        let counter_hit = counter_events.iter().find_map(|ev| match ev {
            EncounterEvent::PlayerMeleeHit {
                enemy_id,
                is_crit,
                is_counter_crit,
                damage,
                ..
            } if *enemy_id == raider_id => Some((*is_crit, *is_counter_crit, *damage)),
            _ => None,
        });
        let (is_crit, is_counter_crit, damage) =
            counter_hit.expect("counter strike must hit staggered raider");
        assert!(is_crit);
        assert!(is_counter_crit);
        assert!(
            damage > 50.0,
            "heavy counter-crit should deal heavy burst damage, got {damage}"
        );
    }

    #[test]
    fn resource_gather_bench_craft_and_equip_upgrade_loop() {
        let mut dir = FernbankEncounterDirector::new(0x15C0_0004);
        let tree_id = dir.spawn_gather_node(GatherNode::TimberTree, [1.5, 0.0, 0.0]);
        let vein_id = dir.spawn_gather_node(GatherNode::IronVein, [-1.5, 0.0, 0.0]);
        let bench_id = dir.spawn_workbench("Forge Bench", [0.0, 0.0, 1.5]);

        let base_damage_before = dir.player.effective_weapon.attributes.base_damage;

        // Gather timber (2 logs) and iron ore (4 ores across 2 harvests).
        dir.gather_resource_node(tree_id).expect("gather timber");
        dir.gather_resource_node(vein_id).expect("gather iron 1");
        dir.gather_resource_node(vein_id).expect("gather iron 2");
        assert_eq!(dir.player.inventory.count(dir.ids.item_timber_log), 2);
        assert_eq!(dir.player.inventory.count(dir.ids.item_iron_ore), 4);

        // Enqueue iron_longsword at the workbench (costs 2 timber + 3 iron, 60 ticks).
        let job_id = dir
            .enqueue_craft_at_workbench(bench_id, dir.ids.recipe_iron_longsword, 1)
            .expect("enqueue iron longsword");
        assert_eq!(job_id, 1);
        assert_eq!(dir.player.inventory.count(dir.ids.item_timber_log), 0);
        assert_eq!(dir.player.inventory.count(dir.ids.item_iron_ore), 1);

        // Step 60 ticks and observe CraftBatchCompleted.
        let mut crafted = false;
        for _ in 0..60 {
            let frame = dir.step_120hz([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], EncounterInput::default());
            if frame.events.iter().any(|e| {
                matches!(
                    e,
                    EncounterEvent::CraftBatchCompleted { recipe, .. }
                        if *recipe == dir.ids.recipe_iron_longsword
                )
            }) {
                crafted = true;
            }
        }
        assert!(
            crafted,
            "iron longsword craft should complete after 60 ticks"
        );
        assert_eq!(dir.player.inventory.count(dir.ids.item_iron_longsword), 1);

        // Equip the crafted iron_longsword and verify player combat damage increased.
        let equip_ev = dir
            .equip_player_item(EquipSlot::MainHand, dir.ids.item_iron_longsword)
            .expect("equip iron longsword");
        assert!(matches!(equip_ev, EncounterEvent::EquipmentChanged { .. }));
        assert!(dir.player.effective_weapon.attributes.base_damage >= base_damage_before + 16.0);
    }

    #[test]
    fn shield_sentinel_guard_break_and_consumable_healing() {
        let mut dir = FernbankEncounterDirector::new(0x15C0_0005);
        let sentinel_id = dir.spawn_enemy(EnemyArchetype::ShieldSentinel, [0.0, 0.0, 2.0], vec![]);
        let herb_id = dir.spawn_gather_node(GatherNode::HealingHerb, [1.0, 0.0, 0.0]);

        assert!(dir.enemies[&sentinel_id].defense.blocking);
        // Advance 1 tick so guard_raised_tick (0) is in the past relative to current_tick (1).
        dir.step_120hz([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], EncounterInput::default());

        // Deliver a heavy strike to break the sentinel's shield poise.
        let events = dir
            .player_melee_combo_strike(StrikeKind::Heavy)
            .expect("heavy strike");
        let broke_guard = events.iter().any(|e| {
            matches!(
                e,
                EncounterEvent::PlayerMeleeHit {
                    defense_outcome: DefenseOutcome::GuardBroken { .. },
                    ..
                }
            )
        });
        assert!(
            broke_guard,
            "heavy strike should break ShieldSentinel guard"
        );

        // Gather herbs, craft a portable herbal_tonic, injure player, and heal.
        dir.gather_resource_node(herb_id).expect("gather herb");
        dir.enqueue_portable_craft(dir.ids.recipe_herbal_tonic, 1)
            .expect("enqueue tonic");
        for _ in 0..35 {
            dir.step_120hz([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], EncounterInput::default());
        }
        assert_eq!(dir.player.inventory.count(dir.ids.item_herbal_tonic), 1);

        let mut q = SimEventQueue::new();
        let _ = dir.player.vitals.apply_delta(
            dir.player.id,
            dir.ids.meter_health,
            -40.0,
            &dir.survival_schema,
            &mut q,
        );
        let hp_low = dir.player.health(&dir.ids);
        let heal_ev = dir.use_healing_tonic().expect("drink herbal tonic");
        assert!(matches!(heal_ev, EncounterEvent::ConsumableUsed { .. }));
        assert!(dir.player.health(&dir.ids) >= hp_low + 34.0);
    }

    #[test]
    fn full_2400_tick_combat_gathering_and_crafting_playthrough() {
        let mut dir = FernbankEncounterDirector::default_fernbank_zone(0x15C0_2400);
        let bench_id = *dir.workbenches.keys().next().unwrap();

        let mut total_gathered = 0u32;
        let mut total_crafted = 0u32;
        let mut total_enemies_defeated = 0u32;
        let mut total_respawns = 0u32;
        let mut equipped_sword = false;

        let mut player_pos = [0.0_f32, 0.0, 0.0];
        let mut player_vel = [0.0_f32, 0.0, 0.0];

        for tick in 0..2_400_u64 {
            let mut input = EncounterInput::default();

            if tick < 200 {
                // Phase 1: Walk to timber tree at (6, 0, 2) and gather.
                player_pos = [5.5, 0.0, 2.0];
                player_vel = [2.0, 0.0, 0.0];
                if tick % 40 == 10 {
                    input.gather_nearest = true;
                }
            } else if tick < 420 {
                // Phase 2: Walk to iron vein at (-5, 0, 3) and gather.
                player_pos = [-4.5, 0.0, 3.0];
                player_vel = [-2.0, 0.0, 0.0];
                if tick % 45 == 10 {
                    input.gather_nearest = true;
                }
            } else if tick < 550 {
                // Phase 3: Return to workbench at (2, 0, 0) and craft iron_longsword.
                player_pos = [1.5, 0.0, 0.0];
                player_vel = [0.0, 0.0, 0.0];
                if tick == 430 {
                    let _ =
                        dir.enqueue_craft_at_workbench(bench_id, dir.ids.recipe_iron_longsword, 1);
                }
                if !equipped_sword && dir.player.inventory.count(dir.ids.item_iron_longsword) > 0 {
                    let _ = dir.equip_player_item(EquipSlot::MainHand, dir.ids.item_iron_longsword);
                    equipped_sword = true;
                }
            } else {
                // Phase 4: Engage nearest alive enemy in melee combat & collect dropped loot.
                let nearest_alive = dir
                    .enemies
                    .values()
                    .filter(|e| e.is_alive())
                    .min_by(|a, b| {
                        len3(sub3(a.position, player_pos))
                            .total_cmp(&len3(sub3(b.position, player_pos)))
                    })
                    .map(|e| (e.position, e.behavior));

                if let Some((enemy_pos, behavior)) = nearest_alive {
                    let to_enemy = sub3(enemy_pos, player_pos);
                    let dist = len3(to_enemy);
                    let dir_v = normalize3_or(to_enemy, [0.0, 0.0, 1.0]);
                    input.aim_dir = Some(dir_v);
                    if dist > 2.0 {
                        let step = (5.0_f32 / 120.0).min(dist - 1.8);
                        player_pos = [
                            player_pos[0] + dir_v[0] * step,
                            player_pos[1] + dir_v[1] * step,
                            player_pos[2] + dir_v[2] * step,
                        ];
                        player_vel = [dir_v[0] * 5.0, 0.0, dir_v[2] * 5.0];
                    } else {
                        player_vel = [0.0, 0.0, 0.0];
                        match behavior {
                            EnemyAiBehavior::Telegraphing { ticks_remaining }
                                if ticks_remaining <= 10 =>
                            {
                                input.guard_held = true;
                            }
                            _ => {
                                if dir.player.weapon_state.cooldown_remaining_ticks == 0
                                    && dir.player.weapon_state.attack_elapsed_ticks.is_none()
                                {
                                    input.melee_strike = Some(StrikeKind::Light);
                                }
                            }
                        }
                    }
                }
                if tick % 30 == 0 {
                    input.collect_nearby_loot = true;
                }
            }

            let frame = dir.step_120hz(player_pos, player_vel, input);
            for ev in frame.events {
                match ev {
                    EncounterEvent::ResourceGathered { .. } => total_gathered += 1,
                    EncounterEvent::ResourceRespawned { .. } => total_respawns += 1,
                    EncounterEvent::CraftBatchCompleted { .. } => total_crafted += 1,
                    EncounterEvent::EnemyDefeated { .. } => total_enemies_defeated += 1,
                    _ => {}
                }
            }
        }

        assert_eq!(dir.clock.tick, 2_400);
        assert!(
            total_gathered >= 4,
            "expected >= 4 gathers, got {total_gathered}"
        );
        assert!(
            total_respawns >= 1,
            "expected >= 1 node respawn, got {total_respawns}"
        );
        assert!(
            total_crafted >= 1,
            "expected >= 1 crafted item, got {total_crafted}"
        );
        assert!(
            equipped_sword,
            "expected crafted iron_longsword to be equipped"
        );
        assert!(
            total_enemies_defeated >= 2,
            "expected >= 2 enemies defeated over 2400 ticks, got {total_enemies_defeated}"
        );
        assert!(dir.player.wallet.experience > 0);
    }

    #[test]
    fn bit_exact_120hz_determinism_across_fresh_directors() {
        fn run_seeded_episode() -> (u64, Vec<u64>) {
            let mut dir = FernbankEncounterDirector::default_fernbank_zone(0xDEAD_BEEF_15C0);
            let mut checkpoints = Vec::new();
            let mut pos = [0.0_f32, 0.0, 0.0];
            for tick in 0..600_u64 {
                pos[2] += 0.025;
                let input = EncounterInput {
                    melee_strike: (tick % 40 == 0).then_some(StrikeKind::Light),
                    guard_held: (tick % 60) > 48,
                    gather_nearest: tick % 90 == 5,
                    collect_nearby_loot: tick % 50 == 0,
                    use_consumable: false,
                    aim_dir: Some([0.0, 0.0, 1.0]),
                };
                dir.step_120hz(pos, [0.0, 0.0, 3.0], input);
                if tick % 150 == 149 {
                    checkpoints.push(dir.state_digest());
                }
            }
            (dir.state_digest(), checkpoints)
        }

        let (digest_a, checkpoints_a) = run_seeded_episode();
        let (digest_b, checkpoints_b) = run_seeded_episode();
        assert_eq!(digest_a, digest_b);
        assert_eq!(checkpoints_a, checkpoints_b);
        assert_ne!(digest_a, 0);
    }
}
