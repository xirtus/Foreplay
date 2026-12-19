//! `foreplay-sim`: Headless, deterministic Bevy `0.20` ECS gameplay simulation substrate.
//!
//! Implements the first 5 core Hyper-extracted ECS systems with zero rendering and zero GPL
//! dependencies:
//! - **Inventory** (`SimInventory`, `SimItemCatalog`, `DirtyInventory`, `foreplay_rpg::Inventory` bridge)
//! - **Crafting** (`RecipeCatalog`, `CraftingQueue`, upfront reservation, per-batch delivery, exact cancel refunds)
//! - **Stat Modifiers** (`StatModifierStack`, `EffectiveStats`, `Changed<StatModifierStack>` dirty-flag recalculation)
//! - **Survival Vitals** (`SurvivalSchema`, `SurvivalMeters`, `ActiveStateEffects`, 120 Hz drain/regen, pulses, successors)
//! - **Building Snap Math** (`BuildGridGraph`, `SnapSurface`, 4-way rotation, slope/overlap/stability validation)
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

pub mod building;
pub mod clock;
pub mod combat_defense;
pub mod crafting;
pub mod digest;
pub mod events;
pub mod fernbank_encounter;
pub mod fluid_ecs;
pub mod ids;
pub mod inventory;
pub mod large_battle;
pub mod living_world;
pub mod modifiers;
pub mod narrative_orchestrator;
pub mod social_economy;
pub mod vitals;
pub use oxide_mst as mst;
pub use oxide_mst::{
    GlobalSaveManager, MstClient, MstRegistry, MstServer, MstWorld, MstWorldConfig,
    MstWorldSaveEnvelope,
};

use std::fmt;

use bevy_ecs::bundle::Bundle;
use bevy_ecs::prelude::{Entity, IntoScheduleConfigs, Schedule, SystemSet, World};
use foreplay_rpg::building_survival::BuildGridGraph;
use foreplay_rpg::inventory::EquipSlot;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use building::{
    BoxObstacleSnapSurface, BuildMaterial, BuildPieceKind, BuildPiecePlacement, BuildingSnapConfig,
    CardinalDir, FlatSnapSurface, GridCoord, PlacedStructure, SnapSlot, SnapSurface,
    grid_to_world, piece_half_extents, rotate_facing, snap_world_to_grid,
};
pub use clock::{
    DEFAULT_SIM_HZ, HYPER_LCG_INCREMENT, HYPER_LCG_MULTIPLIER, SimClock, SimRng, advance_clock,
};
pub use crafting::{
    CRAFT_QUEUE_CAP_BENCH, CRAFT_QUEUE_CAP_PORTABLE, CraftingJob, CraftingQueue, RecipeCatalog,
    RecipeIngredient, SimRecipe, step_crafting,
};
pub use digest::{
    FNV1A_OFFSET_BASIS, FNV1A_PRIME, SimEntitySnapshot, SimHasher, SimSnapshot,
    compute_world_digest,
};
pub use events::{
    BuildCmd, CraftCmd, InventoryCmd, ModifierCmd, SimEventQueue, SimOutcome, VitalsCmd,
};
pub use fluid_ecs::{
    AvatarFluidFeedback, BuoyancyBodyComponent, FluidEcsClock, FluidEcsPhase, FluidEcsWorld,
    FluidSurfaceResource, SwimmingActorComponent, SwimmingAvatarController, SwimmingMode,
    advance_fluid_ecs_clock, step_fluid_buoyancy_system, step_fluid_swimming_system,
};
pub use ids::{
    BlueprintId, EffectId, ItemId, MeterId, RecipeId, StableEntityIndex, StableIdAllocator,
    StableSimId, StatId, StationId, StringInterner, TagId,
};
pub use inventory::{
    DirtyInventory, SimInventory, SimItemCatalog, SimItemDef, SimItemStack,
    process_inventory_commands,
};
pub use modifiers::{
    EffectiveStats, StatModifier, StatModifierStack, process_modifier_commands,
    recalculate_dirty_stats,
};
pub use vitals::{
    ActiveStateEffect, ActiveStateEffects, EffectRules, EffectTickAges, MeterDef, MeterRules,
    MeterState, StateEffectDef, SurvivalMeters, SurvivalSchema, VitalsTickInput,
    activate_effect_in_world, apply_consumable_in_world, apply_meter_delta_in_world,
    duration_to_ticks, pulse_to_ticks, remove_effect_in_world, step_survival_vitals,
    step_vitals_authoritative_in_world, toggle_meter_enabled_in_world,
};

/// Canonical fixed execution phases inside [`SimWorld`]'s schedule.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimPhase {
    /// Advance `SimClock` and clear prior-tick outcomes.
    Clock,
    /// Reserved ingress hook for external command translation.
    Commands,
    /// Process inventory commands (add, remove, split, transfer, equip, unequip).
    Inventory,
    /// Process crafting commands and step active crafting queues.
    Crafting,
    /// Process stat modifier commands and recompute dirty `EffectiveStats`.
    Modifiers,
    /// Process vitals commands and advance 120 Hz meters & state effects.
    Vitals,
    /// Process building placement, rotation, and dismantle commands.
    Building,
    /// Post-tick bookkeeping & cleanup.
    Bookkeeping,
}

/// Configuration for initializing a headless [`SimWorld`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimConfig {
    /// Fixed tick rate in Hz (default `120`).
    pub hz: u32,
    /// Deterministic RNG seed.
    pub rng_seed: u64,
    /// Maximum terrain slope in degrees permitted for building placement.
    pub max_slope_deg: f32,
    /// Horizontal building grid cell size in meters.
    pub cell_size: f32,
    /// Vertical building story height in meters.
    pub story_height: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            hz: DEFAULT_SIM_HZ,
            rng_seed: 0x5eed_cafe_1234_5678,
            max_slope_deg: 35.0,
            cell_size: 4.0,
            story_height: 3.0,
        }
    }
}

/// Deterministic error type returned by `foreplay-sim` operations and rejected commands.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum SimError {
    #[error("unknown entity {0:?}")]
    UnknownEntity(StableSimId),
    #[error("unknown item {0:?}")]
    UnknownItem(ItemId),
    #[error("unknown recipe {0:?}")]
    UnknownRecipe(RecipeId),
    #[error("unknown survival meter {0:?}")]
    UnknownMeter(MeterId),
    #[error("unknown survival state effect {0:?}")]
    UnknownEffect(EffectId),
    #[error("unknown craft job {0}")]
    UnknownCraftJob(u64),
    #[error("unknown placed structure {0}")]
    UnknownStructure(u64),
    #[error("inventory full (max slots: {max_slots})")]
    InventoryFull { max_slots: usize },
    #[error("inventory weight exceeded ({current:.2} + {added:.2} > {max:.2})")]
    WeightExceeded { current: f64, added: f64, max: f64 },
    #[error("insufficient quantity of {item:?} (need {needed}, have {available})")]
    InsufficientItems {
        item: ItemId,
        needed: u32,
        available: u32,
    },
    #[error("invalid slot index {slot_index} (inventory has {len} stacks)")]
    InvalidSlotIndex { slot_index: usize, len: usize },
    #[error("invalid split quantity {requested} for stack of {available}")]
    InvalidSplitQuantity { requested: u32, available: u32 },
    #[error("item {item:?} cannot be equipped in slot {slot:?}")]
    InvalidEquipSlot { item: ItemId, slot: EquipSlot },
    #[error("crafting batch count must be >= 1")]
    InvalidBatchCount,
    #[error("crafting queue full (max len: {max_len})")]
    CraftQueueFull { max_len: usize },
    #[error("recipe requires station {required:?}, but queue is {actual:?}")]
    StationMismatch {
        required: StationId,
        actual: Option<StationId>,
    },
    #[error("terrain slope {slope_deg:.1} deg exceeds max {max_slope_deg:.1} deg")]
    SlopeTooSteep { slope_deg: f32, max_slope_deg: f32 },
    #[error("placement overlaps an existing obstacle")]
    PlacementOverlap,
    #[error("building placement error: {0}")]
    Building(String),
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Self-contained headless ECS simulation world owning `bevy_ecs::World` and a deterministic single-threaded `Schedule`.
pub struct SimWorld {
    world: World,
    schedule: Schedule,
}

impl fmt::Debug for SimWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SimWorld")
            .field("clock", &self.clock())
            .field("entities", &self.world.entities().len())
            .finish()
    }
}

impl Default for SimWorld {
    fn default() -> Self {
        Self::new(SimConfig::default())
    }
}

impl SimWorld {
    /// Creates a new headless [`SimWorld`] with all resources and fixed-phase systems registered.
    #[must_use]
    pub fn new(config: SimConfig) -> Self {
        let mut world = World::new();
        world.insert_resource(SimClock::new(config.hz));
        world.insert_resource(SimRng::new(config.rng_seed));
        world.insert_resource(StringInterner::new());
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimItemCatalog::new());
        world.insert_resource(RecipeCatalog::new());
        world.insert_resource(SurvivalSchema::new());
        world.insert_resource(BuildGridGraph::new());
        world.insert_resource(BuildingSnapConfig {
            max_slope_deg: config.max_slope_deg,
            cell_size: config.cell_size,
            story_height: config.story_height,
            surface: Box::new(FlatSnapSurface { height: 0.0 }),
        });

        world.insert_resource(SimEventQueue::<InventoryCmd>::new());
        world.insert_resource(SimEventQueue::<CraftCmd>::new());
        world.insert_resource(SimEventQueue::<VitalsCmd>::new());
        world.insert_resource(SimEventQueue::<ModifierCmd>::new());
        world.insert_resource(SimEventQueue::<BuildCmd>::new());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());

        let mut schedule = Schedule::default();
        schedule.configure_sets(
            (
                SimPhase::Clock,
                SimPhase::Commands,
                SimPhase::Inventory,
                SimPhase::Crafting,
                SimPhase::Modifiers,
                SimPhase::Vitals,
                SimPhase::Building,
                SimPhase::Bookkeeping,
            )
                .chain(),
        );
        schedule.add_systems(advance_clock.in_set(SimPhase::Clock));
        schedule.add_systems(process_inventory_commands.in_set(SimPhase::Inventory));
        schedule.add_systems(step_crafting.in_set(SimPhase::Crafting));
        schedule.add_systems(
            (process_modifier_commands, recalculate_dirty_stats)
                .chain()
                .in_set(SimPhase::Modifiers),
        );
        schedule.add_systems(step_survival_vitals.in_set(SimPhase::Vitals));
        schedule.add_systems(building::process_building_commands.in_set(SimPhase::Building));

        Self { world, schedule }
    }

    /// Read-only access to the underlying `bevy_ecs::World`.
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Mutable access to the underlying `bevy_ecs::World`.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Returns the current [`SimClock`].
    #[must_use]
    pub fn clock(&self) -> SimClock {
        *self.world.resource::<SimClock>()
    }

    /// Allocates the next monotonic [`StableSimId`].
    pub fn alloc_stable_id(&mut self) -> StableSimId {
        self.world.resource_mut::<StableIdAllocator>().alloc()
    }

    /// Spawns an entity with an automatically allocated [`StableSimId`] and registers it in [`StableEntityIndex`].
    pub fn spawn_sim_entity<B: Bundle>(&mut self, bundle: B) -> StableSimId {
        let stable_id = self.alloc_stable_id();
        let entity = self.world.spawn((stable_id, bundle)).id();
        self.world
            .resource_mut::<StableEntityIndex>()
            .register(stable_id, entity);
        stable_id
    }

    /// Looks up the live `bevy_ecs::Entity` for `stable_id`.
    #[must_use]
    pub fn entity_of(&self, stable_id: StableSimId) -> Option<Entity> {
        self.world.resource::<StableEntityIndex>().get(stable_id)
    }

    /// Enqueues an [`InventoryCmd`] for the next tick.
    pub fn push_inventory_cmd(&mut self, cmd: InventoryCmd) {
        self.world
            .resource_mut::<SimEventQueue<InventoryCmd>>()
            .push(cmd);
    }

    /// Enqueues a [`CraftCmd`] for the next tick.
    pub fn push_craft_cmd(&mut self, cmd: CraftCmd) {
        self.world
            .resource_mut::<SimEventQueue<CraftCmd>>()
            .push(cmd);
    }

    /// Enqueues a [`VitalsCmd`] for the next tick.
    pub fn push_vitals_cmd(&mut self, cmd: VitalsCmd) {
        self.world
            .resource_mut::<SimEventQueue<VitalsCmd>>()
            .push(cmd);
    }

    /// Enqueues a [`ModifierCmd`] for the next tick.
    pub fn push_modifier_cmd(&mut self, cmd: ModifierCmd) {
        self.world
            .resource_mut::<SimEventQueue<ModifierCmd>>()
            .push(cmd);
    }

    /// Enqueues a [`BuildCmd`] for the next tick.
    pub fn push_build_cmd(&mut self, cmd: BuildCmd) {
        self.world
            .resource_mut::<SimEventQueue<BuildCmd>>()
            .push(cmd);
    }

    /// Returns the outcomes emitted during the most recent tick.
    #[must_use]
    pub fn outcomes(&self) -> &[SimOutcome] {
        self.world
            .resource::<SimEventQueue<SimOutcome>>()
            .as_slice()
    }

    /// Drains and returns the outcomes emitted during the most recent tick.
    pub fn take_outcomes(&mut self) -> Vec<SimOutcome> {
        self.world
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .drain()
            .collect()
    }

    /// Advances the simulation by exactly one fixed tick.
    pub fn step_tick(&mut self) {
        self.schedule.run(&mut self.world);
    }

    /// Advances the simulation by `ticks` fixed ticks.
    pub fn step_n(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.schedule.run(&mut self.world);
        }
    }

    /// Authoritatively activates `effect` on `entity`, cancelling conflicts and resetting tick age.
    pub fn activate_effect_authoritative(&mut self, entity: StableSimId, effect: EffectId) -> bool {
        activate_effect_in_world(&mut self.world, entity, effect)
    }

    /// Authoritatively removes `effect` from `entity`, optionally activating successors.
    pub fn remove_effect_authoritative(
        &mut self,
        entity: StableSimId,
        effect: EffectId,
        trigger_successors: bool,
    ) -> Vec<EffectId> {
        remove_effect_in_world(&mut self.world, entity, effect, trigger_successors)
    }

    /// Authoritatively toggles `meter` in `entity`'s disabled-meter bitmask.
    pub fn toggle_meter_enabled_authoritative(
        &mut self,
        entity: StableSimId,
        meter: MeterId,
    ) -> Option<bool> {
        toggle_meter_enabled_in_world(&mut self.world, entity, meter)
    }

    /// Authoritatively adjusts `meter` by `delta` on `entity`, applying threshold crossings.
    pub fn apply_meter_delta_authoritative(
        &mut self,
        entity: StableSimId,
        meter: MeterId,
        delta: f64,
        respect_disabled: bool,
    ) -> (Option<f64>, Vec<EffectId>) {
        apply_meter_delta_in_world(&mut self.world, entity, meter, delta, respect_disabled)
    }

    /// Authoritatively applies a consumable's meter deltas and effect changes on `entity`.
    pub fn apply_consumable_authoritative(
        &mut self,
        entity: StableSimId,
        changes: &[(MeterId, f64)],
        end_effects: &[EffectId],
        start_effects: &[EffectId],
    ) -> Vec<EffectId> {
        apply_consumable_in_world(&mut self.world, entity, changes, end_effects, start_effects)
    }

    /// Authoritatively steps `entity`'s fixed-rate survival vitals by one tick.
    pub fn step_vitals_authoritative(
        &mut self,
        entity: StableSimId,
        input: &VitalsTickInput<'_>,
    ) -> Vec<EffectId> {
        step_vitals_authoritative_in_world(&mut self.world, entity, input)
    }

    /// Computes the canonical FNV-1a 64-bit simulation digest.
    pub fn digest(&mut self) -> u64 {
        compute_world_digest(&mut self.world)
    }

    /// Captures a canonical serializable [`SimSnapshot`].
    pub fn snapshot(&mut self) -> SimSnapshot {
        SimSnapshot::capture(&mut self.world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;
    use foreplay_abilities::ModifierOp;

    fn run_deterministic_scenario() -> (u64, SimSnapshot) {
        let mut world = SimWorld::new(SimConfig {
            hz: 120,
            rng_seed: 0x1234_5678_9abc_def0,
            ..SimConfig::default()
        });

        let (wood, plank, bench_station, plank_recipe, bp, hunger, thirst, poison, speed) = {
            let mut interner = world.world_mut().resource_mut::<StringInterner>();
            (
                interner.intern_item("wood_log"),
                interner.intern_item("wood_plank"),
                interner.intern_station("sawmill"),
                interner.intern_recipe("saw_planks"),
                interner.intern_blueprint("wood_foundation"),
                interner.intern_meter("hunger"),
                interner.intern_meter("thirst"),
                interner.intern_effect("dirty_water_sickness"),
                interner.intern_stat("move_speed"),
            )
        };

        {
            let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
            items.register(SimItemDef {
                id: wood,
                max_stack: 50,
                weight: 1.0,
                equip_slot: None,
            });
            items.register(SimItemDef {
                id: plank,
                max_stack: 50,
                weight: 0.5,
                equip_slot: None,
            });
        }

        {
            let mut recipes = world.world_mut().resource_mut::<RecipeCatalog>();
            recipes.register(SimRecipe {
                id: plank_recipe,
                station: Some(bench_station),
                inputs: vec![RecipeIngredient {
                    item: wood,
                    quantity: 2,
                }],
                outputs: vec![RecipeIngredient {
                    item: plank,
                    quantity: 4,
                }],
                duration_ticks: 30,
            });
        }

        {
            let mut schema = world.world_mut().resource_mut::<SurvivalSchema>();
            schema.register_meter(MeterDef {
                id: hunger,
                min: 0.0,
                max: 100.0,
                initial: 80.0,
                rate_per_sec: -0.5,
                low_threshold: Some(20.0),
                high_threshold: None,
            });
            schema.register_meter(MeterDef {
                id: thirst,
                min: 0.0,
                max: 100.0,
                initial: 70.0,
                rate_per_sec: -1.0,
                low_threshold: Some(20.0),
                high_threshold: None,
            });
            schema.register_effect(StateEffectDef {
                id: poison,
                duration_secs: 2.0,
                pulse_interval_secs: Some(0.5),
                pulse_meter: Some(hunger),
                pulse_delta: -2.0,
                cancels: vec![],
                successor: None,
            });
        }

        let schema_clone = world.world().resource::<SurvivalSchema>().clone();
        let mut base_stats = StatModifierStack::new();
        base_stats.set_base(speed, 5.0);

        let player = world.spawn_sim_entity((
            SimInventory::new(20, 200.0),
            SurvivalMeters::from_schema(&schema_clone),
            ActiveStateEffects::default(),
            base_stats,
            EffectiveStats::default(),
        ));
        let station = world.spawn_sim_entity(CraftingQueue::bench(bench_station));

        // Issue a mixed command stream across all 5 systems.
        world.push_inventory_cmd(InventoryCmd::Add {
            entity: player,
            item: wood,
            quantity: 10,
        });
        world.push_modifier_cmd(ModifierCmd::AddModifier {
            entity: player,
            modifier: StatModifier {
                source_id: 1,
                stat: speed,
                op: ModifierOp::Multiply,
                magnitude: 1.25,
            },
        });
        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Wood,
            slot: SnapSlot::floor(0, 0, 0),
            facing: CardinalDir::North,
            is_grounded: true,
            world_pos: Vec3::ZERO,
        });
        world.step_tick();

        world.push_craft_cmd(CraftCmd::Enqueue {
            station,
            actor: player,
            recipe: plank_recipe,
            batches: 2,
        });
        world.push_vitals_cmd(VitalsCmd::DrinkWater {
            entity: player,
            meter: thirst,
            hydration_gain: 15.0,
            dirty_chance: 0.5,
            dirty_effect: poison,
        });
        world.step_n(120);

        let digest = world.digest();
        let snapshot = world.snapshot();
        (digest, snapshot)
    }

    #[test]
    fn bit_exact_determinism_across_fresh_worlds() {
        let (digest_a, snap_a) = run_deterministic_scenario();
        let (digest_b, snap_b) = run_deterministic_scenario();
        assert_eq!(digest_a, digest_b);
        assert_eq!(snap_a, snap_b);

        let json = snap_a.to_json().expect("snapshot serializes");
        let parsed = SimSnapshot::from_json(&json).expect("snapshot deserializes");
        assert_eq!(parsed, snap_a);
    }
}
