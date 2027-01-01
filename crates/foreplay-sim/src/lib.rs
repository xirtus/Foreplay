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
pub mod causal_ecs;
pub mod clock;
pub mod combat_defense;
pub mod crafting;
pub mod digest;
pub mod direct_pipeline;
pub mod engine_ecs;
pub mod events;
pub mod exploration_media;
pub mod fernbank_encounter;
pub(crate) mod finite_math;
pub mod fluid_ecs;
pub mod hyper_demo;
pub mod ids;
pub mod inventory;
pub mod large_battle;
pub mod living_world;
pub mod modifiers;
pub mod multiplayer_ops;
pub mod narrative_orchestrator;
pub mod npc_society;
pub mod oxide_ride;
pub mod progression;
pub mod security;
pub mod social_economy;
pub mod vitals;
pub mod world_env;
pub mod world_interaction;
pub use oxide_mst as mst;
pub use oxide_mst::{
    GlobalSaveManager, MstClient, MstRegistry, MstServer, MstWorld, MstWorldConfig,
    MstWorldSaveEnvelope,
};

use std::fmt;

use bevy_ecs::bundle::Bundle;
use bevy_ecs::prelude::{
    Changed, Commands, Entity, Has, IntoScheduleConfigs, Local, Query, Res, ResMut, Schedule,
    SystemSet, World,
};
use foreplay_abilities::AbilitySystemComponent;
use foreplay_core::ForeplayTransform3D;
use foreplay_rpg::building_survival::BuildGridGraph;
use foreplay_rpg::inventory::EquipSlot;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::direct_pipeline::CachedSystemRunner;

pub use building::{
    BoxObstacleSnapSurface, BuildMaterial, BuildPieceKind, BuildPiecePlacement, BuildingSnapConfig,
    CardinalDir, FlatSnapSurface, GridCoord, PlacedStructure, SnapSlot, SnapSurface, grid_to_world,
    piece_half_extents, rotate_facing, snap_world_to_grid,
};
pub use causal_ecs::{
    CausalEcsPhase, CausalEcsWorld, CausalEnvResource, CausalFieldClockState,
    CausalSemanticCluster, CausalStepEvent, CausalWorldFieldResource, DEFAULT_CAUSAL_HZ,
    LangSplatDictResource, ResponsePaletteResource, SimAvbdWorldResource, SimBSplineCloth,
    SimSnowboarder, SnowpackFieldResource, compute_causal_ecs_digest, hash_causal_ecs_state,
    register_causal_ecs_systems, register_causal_resources, sample_causal_cell_response,
    step_avbd_system, step_bspline_cloth_system, step_causal_field_system,
    step_causal_physics_combined_system, step_causal_physics_world_system,
    step_causal_semantic_clusters_system, step_snowpack_causal_system,
};
pub use clock::{
    DEFAULT_SIM_HZ, HYPER_LCG_INCREMENT, HYPER_LCG_MULTIPLIER, SimClock, SimRng, advance_clock,
};
pub use combat_defense::{
    AttackPhase, AttackWindow, AttachmentError, AttachmentLoadout, AttachmentSlot,
    AttachmentStatDelta, AttachmentVisualOverride, CombatAttributes, CombatError,
    DEFAULT_BURST_ROUNDS, DefenseAttributes, DefenseOutcome, DefenseState, EffectiveWeaponStats,
    FireMode, HitOutcome, MAX_COMBAT_FINITE, MeleeAttackKind, ThrowableState,
    WeaponAttachmentSpec, WeaponCombatState, WeaponKind, WeaponSpec, resolve_attack_hit,
    resolve_incoming_hit,
};
pub use crafting::{
    CRAFT_BLOCKED_RETRY_TICKS, CRAFT_QUEUE_CAP_BENCH, CRAFT_QUEUE_CAP_PORTABLE, CraftingJob,
    CraftingQueue, FUEL_BURN_TICKS_COAL, FUEL_BURN_TICKS_LOG, FUEL_BURN_TICKS_PLANK,
    FUEL_BURN_TICKS_STICK, FuelBurner, RecipeCatalog, RecipeIngredient, RecipeKnowledge, SimRecipe,
    StationStorage, learn_recipe, step_crafting,
};
pub use digest::{
    FNV1A_OFFSET_BASIS, FNV1A_PRIME, SimEntitySnapshot, SimHasher, SimSnapshot,
    compute_world_digest,
};
pub use engine_ecs::{
    EngineEcsClock, EngineEcsPhase, EngineEcsWorld, SimCrowdResource, SimCurveFollower,
    SimNavCrowdAgent, SimSkeletonModifiers, SimTween, advance_engine_ecs_clock,
    compute_engine_world_digest, register_engine_ecs_systems, step_curve_followers_system,
    step_nav_crowd_system, step_sim_tweens_system, step_skeleton_modifiers_system,
};
pub use events::{
    BuildCmd, CraftCmd, InventoryCmd, ModifierCmd, SimEventQueue, SimOutcome, VitalsCmd,
};
pub use fluid_ecs::{
    AvatarFluidFeedback, BuoyancyBodyComponent, CausalFluidCouplingMode, FluidEcsClock,
    FluidEcsPhase, FluidEcsWorld, FluidSurfaceResource, SwimmingActorComponent,
    SwimmingAvatarController, SwimmingMode, advance_fluid_ecs_clock, step_fluid_buoyancy_system,
    step_fluid_coupled_system, step_fluid_swimming_system, step_fluid_wake_to_world_field_system,
};
pub use ids::{
    BlueprintId, EffectId, ItemId, MeterId, RecipeId, StableEntityIndex, StableIdAllocator,
    StableSimId, StatId, StationId, StringInterner, TagId,
};
pub use inventory::{
    DirtyInventory, HYPER_DECAY_BAG_TICKS, HYPER_DECAY_PRESERVING_TICKS, HYPER_PRESERVING_RATE,
    PerishableDef, SimInventory, SimItemCatalog, SimItemDef, SimItemStack,
    flush_dirty_inventories, process_inventory_commands, step_perishables,
};
pub use modifiers::{
    EffectiveStats, StatModifier, StatModifierStack, process_modifier_commands,
    recalculate_dirty_stats,
};
pub use multiplayer_ops::{
    CausalDeltaEncoding, CausalNetCheckpointPacket, CausalReplicationClient,
    CausalReplicationServer, ConvergenceCheckResult,
};
pub use narrative_orchestrator::{
    BeatChoice, BeatDef, BeatId, ChoiceId, DialogueId, EpisodeDef, EpisodeId, FlagId, GestureId,
    NarrativeEffect, NarrativeError, NarrativeEvent, NarrativeGate, NarrativeOrchestrator, QuestId,
    SpeakerId, TimedChoiceWindow, VisitBranch, step_narrative_orchestrators,
};
pub use vitals::{
    ActiveStateEffect, ActiveStateEffects, ActorHealth, AutoRecoveryPolicy, CausalVitalsConfig,
    CausalVitalsExposure, EffectRules, EffectTickAges, HYPER_BLEEDING_EARLY_TICKS,
    HYPER_BLEEDING_LATE_TICKS, HYPER_BLEEDING_RECOVERY_CHANCE, MeterDef, MeterRules, MeterState,
    RecoveryRngState, SimLivingSnapshot, StateEffectDef, SurvivalMeters, SurvivalSchema,
    VitalsScratch, VitalsTickInput, activate_effect_in_world, apply_consumable_in_world,
    apply_meter_delta_in_world, duration_to_ticks, pulse_to_ticks, remove_effect_in_world,
    step_causal_vitals_exposure_system, step_survival_vitals, step_vitals_authoritative_in_world,
    toggle_meter_enabled_in_world,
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
    #[error("nested container transfer rejected for {item:?}")]
    NestedContainerTransfer { item: ItemId },
    #[error("cannot merge incompatible item stacks ({dst_item:?} vs {src_item:?})")]
    IncompatibleStackMerge { dst_item: ItemId, src_item: ItemId },
    #[error("crafting batch count must be >= 1")]
    InvalidBatchCount,
    #[error("crafting queue full (max len: {max_len})")]
    CraftQueueFull { max_len: usize },
    #[error("recipe requires station {required:?}, but queue is {actual:?}")]
    StationMismatch {
        required: StationId,
        actual: Option<StationId>,
    },
    #[error("recipe {0:?} has no valid outputs")]
    InvalidRecipeOutput(RecipeId),
    #[error("recipe {0:?} is already known")]
    RecipeAlreadyKnown(RecipeId),
    #[error("recipe {0:?} has not been unlocked")]
    RecipeNotKnown(RecipeId),
    #[error("terrain slope {slope_deg:.1} deg exceeds max {max_slope_deg:.1} deg")]
    SlopeTooSteep { slope_deg: f32, max_slope_deg: f32 },
    #[error("placement overlaps an existing obstacle")]
    PlacementOverlap,
    #[error("non-finite modifier value {value} for stat {stat:?}")]
    NonFiniteStatValue { stat: StatId, value: f64 },
    #[error("non-finite vital value {value}")]
    NonFiniteVitalValue { value: f64 },
    #[error("building placement error: {0}")]
    Building(String),
    #[error("serialization error: {0}")]
    Serialization(String),
}

#[allow(clippy::type_complexity)]
type SimInventoryCmdParams = (
    Commands<'static, 'static>,
    ResMut<'static, SimEventQueue<InventoryCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Res<'static, SimItemCatalog>,
    Res<'static, StableEntityIndex>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SimInventory,
            Has<DirtyInventory>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimPerishablesParams = (
    Commands<'static, 'static>,
    Res<'static, SimItemCatalog>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SimInventory,
            Has<DirtyInventory>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimCraftingParams = (
    Commands<'static, 'static>,
    ResMut<'static, SimEventQueue<CraftCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Res<'static, RecipeCatalog>,
    Res<'static, SimItemCatalog>,
    Res<'static, StableEntityIndex>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut CraftingQueue,
            Option<&'static mut FuelBurner>,
            Option<&'static mut StationStorage>,
        ),
    >,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SimInventory,
            Has<DirtyInventory>,
            Option<&'static mut RecipeKnowledge>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimModifierCmdParams = (
    ResMut<'static, SimEventQueue<ModifierCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Res<'static, StableEntityIndex>,
    Query<'static, 'static, (Entity, &'static StableSimId, &'static mut StatModifierStack)>,
);

#[allow(clippy::type_complexity)]
type SimRecalcStatsParams = Query<
    'static,
    'static,
    (&'static StatModifierStack, &'static mut EffectiveStats),
    Changed<StatModifierStack>,
>;

#[allow(clippy::type_complexity)]
type SimCausalVitalsParams = (
    Res<'static, SimClock>,
    Res<'static, SurvivalSchema>,
    Option<Res<'static, CausalVitalsConfig>>,
    Option<Res<'static, CausalWorldFieldResource>>,
    Option<Res<'static, ResponsePaletteResource>>,
    Option<Res<'static, CausalEnvResource>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut SurvivalMeters,
            Option<&'static mut ActiveStateEffects>,
            Option<&'static ForeplayTransform3D>,
            Option<&'static world_env::RegionMembership>,
            Option<&'static mut CausalVitalsExposure>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimSurvivalVitalsParams = (
    Res<'static, SimClock>,
    Res<'static, SurvivalSchema>,
    Res<'static, StableEntityIndex>,
    ResMut<'static, SimRng>,
    ResMut<'static, SimEventQueue<VitalsCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Local<'static, VitalsScratch>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SurvivalMeters,
            Option<&'static mut ActiveStateEffects>,
            Option<&'static mut EffectTickAges>,
            Option<&'static mut RecoveryRngState>,
        ),
    >,
    Query<'static, 'static, (Entity, &'static StableSimId, &'static mut ActorHealth)>,
);

#[allow(clippy::type_complexity)]
type SimBuildingCmdParams = (
    Commands<'static, 'static>,
    ResMut<'static, SimEventQueue<BuildCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    ResMut<'static, BuildGridGraph>,
    ResMut<'static, StableIdAllocator>,
    ResMut<'static, StableEntityIndex>,
    Res<'static, BuildingSnapConfig>,
    Res<'static, StringInterner>,
    Res<'static, SimItemCatalog>,
    Local<'static, building::BuildingPieceIndexCache>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut PlacedStructure,
            Option<&'static CraftingQueue>,
        ),
    >,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SimInventory,
            Has<DirtyInventory>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimTweenParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    Query<'static, 'static, (&'static mut SimTween, Option<&'static mut ForeplayTransform3D>)>,
);

#[allow(clippy::type_complexity)]
type SimCurveParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    Query<
        'static,
        'static,
        (
            &'static mut SimCurveFollower,
            Option<&'static mut ForeplayTransform3D>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimCrowdParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    ResMut<'static, SimCrowdResource>,
    Query<
        'static,
        'static,
        (
            &'static mut SimNavCrowdAgent,
            Option<&'static mut ForeplayTransform3D>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimSkeletonParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    Query<
        'static,
        'static,
        (
            &'static mut SimSkeletonModifiers,
            Option<&'static mut ForeplayTransform3D>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type SimFluidCoupledParams = (
    Option<Res<'static, FluidEcsClock>>,
    Option<Res<'static, SimClock>>,
    Option<Res<'static, FluidSurfaceResource>>,
    Option<Res<'static, CausalFluidCouplingMode>>,
    Option<ResMut<'static, CausalWorldFieldResource>>,
    Option<Res<'static, ResponsePaletteResource>>,
    Option<Res<'static, CausalEnvResource>>,
    Query<'static, 'static, &'static mut BuoyancyBodyComponent>,
    Query<'static, 'static, &'static mut SwimmingActorComponent>,
);

const CORE_BIT_TWEENS: u8 = 1 << 0;
const CORE_BIT_CURVES: u8 = 1 << 1;
const CORE_BIT_CROWD: u8 = 1 << 2;
const CORE_BIT_SKELETON: u8 = 1 << 3;
const CORE_BIT_FLUID: u8 = 1 << 4;

struct SimCoreRunners {
    inventory_cmds: CachedSystemRunner<SimInventoryCmdParams>,
    perishables: CachedSystemRunner<SimPerishablesParams>,
    crafting: CachedSystemRunner<SimCraftingParams>,
    modifier_cmds: CachedSystemRunner<SimModifierCmdParams>,
    recalc_stats: CachedSystemRunner<SimRecalcStatsParams>,
    causal_vitals: CachedSystemRunner<SimCausalVitalsParams>,
    survival_vitals: CachedSystemRunner<SimSurvivalVitalsParams>,
    building_cmds: CachedSystemRunner<SimBuildingCmdParams>,
    tweens: CachedSystemRunner<SimTweenParams>,
    curves: CachedSystemRunner<SimCurveParams>,
    crowd: CachedSystemRunner<SimCrowdParams>,
    skeleton: CachedSystemRunner<SimSkeletonParams>,
    fluid_coupled: CachedSystemRunner<SimFluidCoupledParams>,
    cached_archetype_len: usize,
    present_mask: u8,
}

impl SimCoreRunners {
    fn new(world: &mut World) -> Self {
        Self {
            inventory_cmds: CachedSystemRunner::new(world),
            perishables: CachedSystemRunner::new(world),
            crafting: CachedSystemRunner::new(world),
            modifier_cmds: CachedSystemRunner::new(world),
            recalc_stats: CachedSystemRunner::new(world),
            causal_vitals: CachedSystemRunner::new(world),
            survival_vitals: CachedSystemRunner::new(world),
            building_cmds: CachedSystemRunner::new(world),
            tweens: CachedSystemRunner::new(world),
            curves: CachedSystemRunner::new(world),
            crowd: CachedSystemRunner::new(world),
            skeleton: CachedSystemRunner::new(world),
            fluid_coupled: CachedSystemRunner::new(world),
            cached_archetype_len: usize::MAX,
            present_mask: 0,
        }
    }

    #[inline]
    fn refresh_present_mask(&mut self, world: &World) -> u8 {
        let len = world.archetypes().len();
        if len != self.cached_archetype_len {
            let comps = world.components();
            let mut mask = 0u8;
            if comps.component_id::<SimTween>().is_some() {
                mask |= CORE_BIT_TWEENS;
            }
            if comps.component_id::<SimCurveFollower>().is_some() {
                mask |= CORE_BIT_CURVES;
            }
            if comps.component_id::<SimNavCrowdAgent>().is_some() {
                mask |= CORE_BIT_CROWD;
            }
            if comps.component_id::<SimSkeletonModifiers>().is_some() {
                mask |= CORE_BIT_SKELETON;
            }
            if comps.component_id::<BuoyancyBodyComponent>().is_some()
                || comps.component_id::<SwimmingActorComponent>().is_some()
            {
                mask |= CORE_BIT_FLUID;
            }
            self.cached_archetype_len = len;
            self.present_mask = mask;
        }
        self.present_mask
    }

    #[inline]
    fn step(&mut self, world: &mut World) {
        let present = self.refresh_present_mask(world);
        if world
            .get_resource::<SimEventQueue<InventoryCmd>>()
            .is_some_and(|q| !q.is_empty())
        {
            self.inventory_cmds
                .run(
                    world,
                    |(commands, queue, outcomes, catalog, index, inventories)| {
                        process_inventory_commands(
                            commands,
                            queue,
                            outcomes,
                            catalog,
                            index,
                            inventories,
                        );
                    },
                )
                .expect("process_inventory_commands params valid");
        }
        if world
            .get_resource::<SimItemCatalog>()
            .is_some_and(SimItemCatalog::has_perishables)
        {
            self.perishables
                .run(world, |(commands, catalog, outcomes, inventories)| {
                    step_perishables(commands, catalog, outcomes, inventories);
                })
                .expect("step_perishables params valid");
        }
        let crafting_dirty = self
            .crafting
            .run_deferred_manual(
                world,
                |(commands, cmd_queue, outcomes, recipes, items, index, queues, inventories)| {
                    crafting::step_crafting_tracked(
                        commands,
                        cmd_queue,
                        outcomes,
                        recipes,
                        items,
                        index,
                        queues,
                        inventories,
                    )
                },
            )
            .expect("step_crafting params valid");
        if crafting_dirty {
            self.crafting.apply(world);
        }
        if world
            .get_resource::<SimEventQueue<ModifierCmd>>()
            .is_some_and(|q| !q.is_empty())
        {
            self.modifier_cmds
                .run_deferred_manual(world, |(queue, outcomes, index, stacks)| {
                    process_modifier_commands(queue, outcomes, index, stacks);
                })
                .expect("process_modifier_commands params valid");
        }
        self.recalc_stats
            .run_deferred_manual(world, |query| {
                recalculate_dirty_stats(query);
            })
            .expect("recalculate_dirty_stats params valid");
        if world.get_resource::<CausalVitalsConfig>().is_some()
            && world.get_resource::<CausalWorldFieldResource>().is_some()
        {
            self.causal_vitals
                .run_deferred_manual(
                    world,
                    |(clock, schema, config, world_field, palette, causal_env, outcomes, query)| {
                        step_causal_vitals_exposure_system(
                            clock,
                            schema,
                            config,
                            world_field,
                            palette,
                            causal_env,
                            outcomes,
                            query,
                        );
                    },
                )
                .expect("step_causal_vitals_exposure_system params valid");
        }
        self.survival_vitals
            .run_deferred_manual(
                world,
                |(clock, schema, index, rng, cmd_queue, outcomes, local, query, actor_healths)| {
                    step_survival_vitals(
                        clock,
                        schema,
                        index,
                        rng,
                        cmd_queue,
                        outcomes,
                        local,
                        query,
                        actor_healths,
                    );
                },
            )
            .expect("step_survival_vitals params valid");
        if world
            .get_resource::<SimEventQueue<BuildCmd>>()
            .is_some_and(|q| !q.is_empty())
        {
            self.building_cmds
                .run(
                    world,
                    |(
                        commands,
                        cmd_queue,
                        outcomes,
                        graph,
                        allocator,
                        index,
                        snap_config,
                        interner,
                        item_catalog,
                        piece_cache,
                        structures,
                        inventories,
                    )| {
                        building::process_building_commands(
                            commands,
                            cmd_queue,
                            outcomes,
                            graph,
                            allocator,
                            index,
                            snap_config,
                            interner,
                            item_catalog,
                            piece_cache,
                            structures,
                            inventories,
                        );
                    },
                )
                .expect("process_building_commands params valid");
        }
        if (present & CORE_BIT_TWEENS) != 0 {
            self.tweens
                .run_deferred_manual(world, |(engine_clock, sim_clock, query)| {
                    step_sim_tweens_system(engine_clock, sim_clock, query);
                })
                .expect("step_sim_tweens_system params valid");
        }
        if (present & CORE_BIT_CURVES) != 0 {
            self.curves
                .run_deferred_manual(world, |(engine_clock, sim_clock, query)| {
                    step_curve_followers_system(engine_clock, sim_clock, query);
                })
                .expect("step_curve_followers_system params valid");
        }
        if (present & CORE_BIT_CROWD) != 0
            || world
                .get_resource::<SimCrowdResource>()
                .is_some_and(|c| !c.manager.agents.is_empty())
        {
            self.crowd
                .run_deferred_manual(world, |(engine_clock, sim_clock, crowd, query)| {
                    step_nav_crowd_system(engine_clock, sim_clock, crowd, query);
                })
                .expect("step_nav_crowd_system params valid");
        }
        if (present & CORE_BIT_SKELETON) != 0 {
            self.skeleton
                .run_deferred_manual(world, |(engine_clock, sim_clock, query)| {
                    step_skeleton_modifiers_system(engine_clock, sim_clock, query);
                })
                .expect("step_skeleton_modifiers_system params valid");
        }
        step_causal_physics_world_system(world);
        if (present & CORE_BIT_FLUID) != 0 {
            self.fluid_coupled
                .run_deferred_manual(
                    world,
                    |(
                        clock,
                        sim_clock,
                        fluid,
                        coupling,
                        world_field,
                        palette,
                        causal_env,
                        body_q,
                        swim_q,
                    )| {
                        step_fluid_coupled_system(
                            clock,
                            sim_clock,
                            fluid,
                            coupling,
                            world_field,
                            palette,
                            causal_env,
                            body_q,
                            swim_q,
                        );
                    },
                )
                .expect("step_fluid_coupled_system params valid");
        }
    }
}

#[allow(clippy::type_complexity)]
type AdvWorldEnvParams = (
    Res<'static, SimClock>,
    ResMut<'static, SimRng>,
    Res<'static, StableEntityIndex>,
    ResMut<'static, world_env::WorldCalendar>,
    Res<'static, world_env::BiomeWeatherCatalog>,
    ResMut<'static, world_env::WeatherState>,
    ResMut<'static, world_env::RegionRegistry>,
    ResMut<'static, SimEventQueue<world_env::WorldEnvCmd>>,
    ResMut<'static, SimEventQueue<world_env::WorldEnvEvent>>,
    Query<'static, 'static, (&'static StableSimId, &'static mut world_env::RegionMembership)>,
);

#[allow(clippy::type_complexity)]
type AdvSyncCausalEnvParams = (
    Option<Res<'static, world_env::WeatherState>>,
    Option<ResMut<'static, CausalEnvResource>>,
);

#[allow(clippy::type_complexity)]
type AdvSecurityParams = (
    Res<'static, SimClock>,
    ResMut<'static, SimRng>,
    Res<'static, StableEntityIndex>,
    ResMut<'static, SimEventQueue<security::SecurityCmd>>,
    ResMut<'static, SimEventQueue<security::SecurityEvent>>,
    Query<'static, 'static, &'static security::ActorCredentials>,
    Query<'static, 'static, &'static mut security::PermissionSet>,
    Query<'static, 'static, (&'static StableSimId, &'static mut security::LockState)>,
);

#[allow(clippy::type_complexity)]
type AdvProgressionCmdParams = (
    ResMut<'static, SimEventQueue<progression::ProgressionCmd>>,
    Res<'static, progression::AbilityCatalog>,
    Res<'static, progression::SkillTreeCatalog>,
    Res<'static, progression::ClassCatalog>,
    Option<Res<'static, SimItemCatalog>>,
    Option<Res<'static, SurvivalSchema>>,
    Res<'static, StableEntityIndex>,
    ResMut<'static, SimEventQueue<progression::AbilityCueEvent>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            Option<&'static mut progression::AbilityCasterState>,
            Option<&'static mut SurvivalMeters>,
            Option<&'static mut progression::AbilityResourcePool>,
            Option<&'static mut StatModifierStack>,
            Option<&'static mut AbilitySystemComponent>,
            Option<&'static mut progression::SkillTreeProgress>,
            Option<&'static mut progression::UnlockState>,
            Option<&'static mut progression::SelectedClass>,
            Option<&'static mut SimInventory>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type AdvAbilitiesParams = (
    Res<'static, progression::AbilityCatalog>,
    Res<'static, SimClock>,
    Option<Res<'static, SurvivalSchema>>,
    ResMut<'static, SimEventQueue<progression::AbilityCueEvent>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut progression::AbilityCasterState,
            Option<&'static mut SurvivalMeters>,
            Option<&'static mut progression::AbilityResourcePool>,
            Option<&'static mut StatModifierStack>,
            Option<&'static mut AbilitySystemComponent>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type AdvUnlocksParams = (
    Res<'static, progression::UnlockCatalog>,
    ResMut<'static, SimEventQueue<progression::UnlockGrantedEvent>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut progression::UnlockState,
            Option<&'static progression::UnlockEvalContext>,
            Option<&'static progression::SkillTreeProgress>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type AdvCorpsesParams = (
    Commands<'static, 'static>,
    Option<Res<'static, SimClock>>,
    Option<ResMut<'static, StableEntityIndex>>,
    Option<ResMut<'static, SimEventQueue<world_interaction::CorpseEvent>>>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static world_interaction::CorpseState,
        ),
    >,
    Local<'static, u64>,
);

#[allow(clippy::type_complexity)]
type AdvTreesParams = (
    Option<Res<'static, SimClock>>,
    Option<ResMut<'static, SimEventQueue<world_interaction::ChopAttempt>>>,
    Option<ResMut<'static, SimEventQueue<world_interaction::TreeEvent>>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut world_interaction::HarvestableTree,
        ),
    >,
    Local<'static, u64>,
);

#[allow(clippy::type_complexity)]
type AdvSurfaceMoversParams = (
    Option<Res<'static, SimClock>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut world_interaction::KinematicSurfaceMover,
        ),
    >,
    Query<'static, 'static, &'static mut world_interaction::SurfaceRider>,
);

#[allow(clippy::type_complexity)]
type AdvWaypointRoutesParams = (
    Option<Res<'static, SimClock>>,
    Option<Res<'static, world_interaction::WaypointRouteCatalog>>,
    Option<ResMut<'static, SimEventQueue<world_interaction::RouteEvent>>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut world_interaction::RouteFollower,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type AdvReputationParams = (
    Res<'static, SimClock>,
    ResMut<'static, npc_society::ReputationLedger>,
    ResMut<'static, SimEventQueue<npc_society::ReputationTierChanged>>,
);

#[allow(clippy::type_complexity)]
type AdvPerceptionParams = (
    Res<'static, SimClock>,
    Res<'static, social_economy::FactionMatrix>,
    ResMut<'static, SimEventQueue<social_economy::PerceptionEvent>>,
    ResMut<'static, SimEventQueue<npc_society::SquadAlertShared>>,
    Local<'static, npc_society::PerceptionBroadcastScratch>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut npc_society::EnhancedPerceptionAgent,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type AdvNpcRoutinesParams = (
    Res<'static, SimClock>,
    ResMut<'static, npc_society::SocietyWorldEnv>,
    ResMut<'static, npc_society::SocietySmartObjectRegistry>,
    ResMut<'static, SimEventQueue<npc_society::RoutineEvent>>,
    Query<'static, 'static, (&'static StableSimId, &'static mut npc_society::NpcRoutineAgent)>,
);

#[allow(clippy::type_complexity)]
type AdvCompanionsParams = (
    Res<'static, SimClock>,
    Res<'static, npc_society::LeaderActorState>,
    Res<'static, npc_society::CompanionRoster>,
    ResMut<'static, SimEventQueue<npc_society::CompanionEvent>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut npc_society::CompanionController,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type AdvExplorationMediaParams = (
    Res<'static, exploration_media::MusicDirectorInputResource>,
    ResMut<'static, exploration_media::MusicDirectorState>,
    ResMut<'static, exploration_media::VnSceneState>,
    ResMut<'static, SimEventQueue<exploration_media::MusicCueChanged>>,
);

#[allow(clippy::type_complexity)]
type AdvChatRouterParams = (
    Query<'static, 'static, &'static multiplayer_ops::ChatParticipantState>,
    Res<'static, SimClock>,
    ResMut<'static, multiplayer_ops::ChatRouter>,
    ResMut<'static, multiplayer_ops::ChatEventQueue>,
);

#[allow(clippy::type_complexity)]
type AdvEmotesParams = (
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut multiplayer_ops::EmoteState,
            Option<&'static multiplayer_ops::EmoteMotionState>,
        ),
    >,
    Query<'static, 'static, &'static mut multiplayer_ops::EmoteNpcListener>,
    Res<'static, multiplayer_ops::EmoteCatalog>,
    Res<'static, SimClock>,
    ResMut<'static, multiplayer_ops::EmoteEventQueue>,
);

struct SimAdvancedRunners {
    world_env: CachedSystemRunner<AdvWorldEnvParams>,
    sync_causal_env: CachedSystemRunner<AdvSyncCausalEnvParams>,
    security: CachedSystemRunner<AdvSecurityParams>,
    progression_cmds: CachedSystemRunner<AdvProgressionCmdParams>,
    abilities: CachedSystemRunner<AdvAbilitiesParams>,
    unlocks: CachedSystemRunner<AdvUnlocksParams>,
    corpses: CachedSystemRunner<AdvCorpsesParams>,
    trees: CachedSystemRunner<AdvTreesParams>,
    surface_movers: CachedSystemRunner<AdvSurfaceMoversParams>,
    waypoint_routes: CachedSystemRunner<AdvWaypointRoutesParams>,
    reputation: CachedSystemRunner<AdvReputationParams>,
    perception: CachedSystemRunner<AdvPerceptionParams>,
    npc_routines: CachedSystemRunner<AdvNpcRoutinesParams>,
    companions: CachedSystemRunner<AdvCompanionsParams>,
    exploration_media: CachedSystemRunner<AdvExplorationMediaParams>,
    chat_router: CachedSystemRunner<AdvChatRouterParams>,
    emotes: CachedSystemRunner<AdvEmotesParams>,
}

impl SimAdvancedRunners {
    fn new(world: &mut World) -> Self {
        Self {
            world_env: CachedSystemRunner::new(world),
            sync_causal_env: CachedSystemRunner::new(world),
            security: CachedSystemRunner::new(world),
            progression_cmds: CachedSystemRunner::new(world),
            abilities: CachedSystemRunner::new(world),
            unlocks: CachedSystemRunner::new(world),
            corpses: CachedSystemRunner::new(world),
            trees: CachedSystemRunner::new(world),
            surface_movers: CachedSystemRunner::new(world),
            waypoint_routes: CachedSystemRunner::new(world),
            reputation: CachedSystemRunner::new(world),
            perception: CachedSystemRunner::new(world),
            npc_routines: CachedSystemRunner::new(world),
            companions: CachedSystemRunner::new(world),
            exploration_media: CachedSystemRunner::new(world),
            chat_router: CachedSystemRunner::new(world),
            emotes: CachedSystemRunner::new(world),
        }
    }

    #[inline]
    fn step(&mut self, world: &mut World) {
        self.world_env
            .run_deferred_manual(
                world,
                |(
                    clock,
                    rng,
                    entity_index,
                    calendar,
                    biomes,
                    weather,
                    regions,
                    cmds,
                    events,
                    membership_query,
                )| {
                    world_env::step_world_env_system(
                        clock,
                        rng,
                        entity_index,
                        calendar,
                        biomes,
                        weather,
                        regions,
                        cmds,
                        events,
                        membership_query,
                    );
                },
            )
            .expect("step_world_env_system params valid");
        self.sync_causal_env
            .run_deferred_manual(world, |(weather, causal_env)| {
                world_env::sync_world_env_to_causal_env_system(weather, causal_env);
            })
            .expect("sync_world_env_to_causal_env_system params valid");
        self.security
            .run_deferred_manual(
                world,
                |(clock, rng, entity_index, cmds, events, creds_query, perm_query, lock_query)| {
                    security::step_security_system(
                        clock,
                        rng,
                        entity_index,
                        cmds,
                        events,
                        creds_query,
                        perm_query,
                        lock_query,
                    );
                },
            )
            .expect("step_security_system params valid");
        self.progression_cmds
            .run_deferred_manual(
                world,
                |(
                    queue,
                    ability_catalog,
                    skill_catalog,
                    class_catalog,
                    item_catalog,
                    survival_schema,
                    index,
                    cue_queue,
                    outcomes,
                    query,
                )| {
                    progression::process_progression_commands_system(
                        queue,
                        ability_catalog,
                        skill_catalog,
                        class_catalog,
                        item_catalog,
                        survival_schema,
                        index,
                        cue_queue,
                        outcomes,
                        query,
                    );
                },
            )
            .expect("process_progression_commands_system params valid");
        self.abilities
            .run_deferred_manual(
                world,
                |(catalog, clock, schema, cue_queue, outcomes, query)| {
                    progression::step_abilities_system(
                        catalog, clock, schema, cue_queue, outcomes, query,
                    );
                },
            )
            .expect("step_abilities_system params valid");
        self.unlocks
            .run_deferred_manual(world, |(catalog, granted_events, query)| {
                progression::evaluate_unlocks_system(catalog, granted_events, query);
            })
            .expect("evaluate_unlocks_system params valid");
        self.corpses
            .run(
                world,
                |(commands, clock, index, events, query, fallback_tick)| {
                    world_interaction::step_corpses_system(
                        commands,
                        clock,
                        index,
                        events,
                        query,
                        fallback_tick,
                    );
                },
            )
            .expect("step_corpses_system params valid");
        self.trees
            .run_deferred_manual(
                world,
                |(clock, chop_queue, events, trees, fallback_tick)| {
                    world_interaction::step_choppable_trees_system(
                        clock,
                        chop_queue,
                        events,
                        trees,
                        fallback_tick,
                    );
                },
            )
            .expect("step_choppable_trees_system params valid");
        self.surface_movers
            .run_deferred_manual(world, |(clock, movers, riders)| {
                world_interaction::step_surface_movers_system(clock, movers, riders);
            })
            .expect("step_surface_movers_system params valid");
        self.waypoint_routes
            .run_deferred_manual(world, |(clock, catalog, events, followers)| {
                world_interaction::step_waypoint_routes_system(clock, catalog, events, followers);
            })
            .expect("step_waypoint_routes_system params valid");
        self.reputation
            .run_deferred_manual(world, |(clock, ledger, events)| {
                npc_society::step_reputation_decay_system(clock, ledger, events);
            })
            .expect("step_reputation_decay_system params valid");
        self.perception
            .run_deferred_manual(
                world,
                |(clock, factions, perception_events, squad_events, scratch, observers)| {
                    npc_society::step_enhanced_perception_8hz_system(
                        clock,
                        factions,
                        perception_events,
                        squad_events,
                        scratch,
                        observers,
                    );
                },
            )
            .expect("step_enhanced_perception_8hz_system params valid");
        self.npc_routines
            .run_deferred_manual(world, |(clock, env, registry, events, agents)| {
                npc_society::step_npc_routines_system(clock, env, registry, events, agents);
            })
            .expect("step_npc_routines_system params valid");
        self.companions
            .run_deferred_manual(world, |(clock, leader, roster, events, companions)| {
                npc_society::step_companions_120hz_system(clock, leader, roster, events, companions);
            })
            .expect("step_companions_120hz_system params valid");
        self.exploration_media
            .run_deferred_manual(world, |(input, music, vn, cues)| {
                exploration_media::step_exploration_media_system(input, music, vn, cues);
            })
            .expect("step_exploration_media_system params valid");
        self.chat_router
            .run_deferred_manual(world, |(participants, clock, router, queue)| {
                multiplayer_ops::step_chat_router_system(participants, clock, router, queue);
            })
            .expect("step_chat_router_system params valid");
        self.emotes
            .run_deferred_manual(world, |(actors, npcs, catalog, clock, events)| {
                multiplayer_ops::step_emotes_system(actors, npcs, catalog, clock, events);
            })
            .expect("step_emotes_system params valid");
        let _ = world.resource_mut::<multiplayer_ops::WaveDirector>().tick();
    }
}

/// Self-contained headless ECS simulation world owning `bevy_ecs::World` and zero-overhead cached direct runners.
pub struct SimWorld {
    world: World,
    core_runners: Box<SimCoreRunners>,
    advanced_runners: Option<Box<SimAdvancedRunners>>,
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
        world.insert_resource(SimCrowdResource::default());
        world.insert_resource(FluidSurfaceResource::default());
        world.insert_resource(CausalFluidCouplingMode::WorldFieldWithFallback {
            base_ground_y: 0.0,
        });
        world.insert_resource(CausalVitalsConfig::default());
        register_causal_resources(&mut world);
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

        let core_runners = Box::new(SimCoreRunners::new(&mut world));

        Self {
            world,
            core_runners,
            advanced_runners: None,
        }
    }

    /// Registers the core [`SimWorld`] systems on a reference `bevy_ecs::Schedule` for parity tests.
    #[doc(hidden)]
    pub fn register_core_schedule(schedule: &mut Schedule) {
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
        schedule.add_systems(
            (process_inventory_commands, step_perishables)
                .chain()
                .in_set(SimPhase::Inventory),
        );
        schedule.add_systems(step_crafting.in_set(SimPhase::Crafting));
        schedule.add_systems(
            (process_modifier_commands, recalculate_dirty_stats)
                .chain()
                .in_set(SimPhase::Modifiers),
        );
        schedule.add_systems(
            (step_causal_vitals_exposure_system, step_survival_vitals)
                .chain()
                .in_set(SimPhase::Vitals),
        );
        schedule.add_systems(building::process_building_commands.in_set(SimPhase::Building));
        schedule.add_systems(
            (
                step_sim_tweens_system,
                step_curve_followers_system,
                step_nav_crowd_system,
                step_skeleton_modifiers_system,
                step_causal_physics_world_system,
                step_fluid_coupled_system,
            )
                .chain()
                .in_set(SimPhase::Bookkeeping),
        );
    }

    /// Registers the 18 Hyper-Advanced systems on a reference `bevy_ecs::Schedule` after core bookkeeping.
    #[doc(hidden)]
    pub fn register_advanced_schedule(schedule: &mut Schedule) {
        schedule.add_systems(
            (
                (
                    world_env::step_world_env_system,
                    world_env::sync_world_env_to_causal_env_system,
                    security::step_security_system,
                    progression::process_progression_commands_system,
                    progression::step_abilities_system,
                    progression::evaluate_unlocks_system,
                    world_interaction::step_corpses_system,
                    world_interaction::step_choppable_trees_system,
                    world_interaction::step_surface_movers_system,
                    world_interaction::step_waypoint_routes_system,
                )
                    .chain(),
                (
                    npc_society::step_reputation_decay_system,
                    npc_society::step_enhanced_perception_8hz_system,
                    npc_society::step_npc_routines_system,
                    npc_society::step_companions_120hz_system,
                    exploration_media::step_exploration_media_system,
                    multiplayer_ops::step_chat_router_system,
                    multiplayer_ops::step_emotes_system,
                    multiplayer_ops::step_wave_director_system,
                )
                    .chain(),
            )
                .chain()
                .after(step_fluid_coupled_system)
                .in_set(SimPhase::Bookkeeping),
        );
    }

    /// Creates a new headless [`SimWorld`] with all core and Hyper-Advanced systems registered.
    #[must_use]
    pub fn with_advanced_systems(config: SimConfig) -> Self {
        let mut sim = Self::new(config);
        sim.enable_advanced_systems();
        sim
    }

    /// Registers all 7 Hyper-Advanced ECS modules (`security`, `world_env`, `progression`,
    /// `world_interaction`, `npc_society`, `exploration_media`, `multiplayer_ops`) on this world.
    ///
    /// Safe and idempotent to call multiple times.
    pub fn enable_advanced_systems(&mut self) {
        if self.advanced_runners.is_some() {
            return;
        }
        let world = &mut self.world;
        let seed = world.resource::<SimClock>().tick ^ 0x4144_565F_5349_4D21;

        // 1. Security & Locks
        if !world.contains_resource::<SimEventQueue<security::SecurityCmd>>() {
            world.insert_resource(SimEventQueue::<security::SecurityCmd>::new());
        }
        if !world.contains_resource::<SimEventQueue<security::SecurityEvent>>() {
            world.insert_resource(SimEventQueue::<security::SecurityEvent>::new());
        }

        // 2. World Calendar, Day/Night, Weather & Regions
        if !world.contains_resource::<world_env::WorldCalendar>() {
            world.insert_resource(world_env::WorldCalendar::default());
        }
        if !world.contains_resource::<world_env::BiomeWeatherCatalog>() {
            world.insert_resource(world_env::BiomeWeatherCatalog::default());
        }
        if !world.contains_resource::<world_env::WeatherState>() {
            world.insert_resource(world_env::WeatherState::default());
        }
        if !world.contains_resource::<world_env::RegionRegistry>() {
            world.insert_resource(world_env::RegionRegistry::new());
        }
        if !world.contains_resource::<SimEventQueue<world_env::WorldEnvCmd>>() {
            world.insert_resource(SimEventQueue::<world_env::WorldEnvCmd>::new());
        }
        if !world.contains_resource::<SimEventQueue<world_env::WorldEnvEvent>>() {
            world.insert_resource(SimEventQueue::<world_env::WorldEnvEvent>::new());
        }

        // 3. Progression, Abilities, Skill Trees, Classes, Character Roster & Preview
        progression::register_progression_resources(world);

        // 4. World Interaction (Corpses, Choppable Trees, Mounts, Surface Movers, Waypoint Routes)
        if !world.contains_resource::<world_interaction::WaypointRouteCatalog>() {
            world.insert_resource(world_interaction::WaypointRouteCatalog::new());
        }
        if !world.contains_resource::<SimEventQueue<world_interaction::CorpseEvent>>() {
            world.insert_resource(SimEventQueue::<world_interaction::CorpseEvent>::new());
        }
        if !world.contains_resource::<SimEventQueue<world_interaction::ChopAttempt>>() {
            world.insert_resource(SimEventQueue::<world_interaction::ChopAttempt>::new());
        }
        if !world.contains_resource::<SimEventQueue<world_interaction::TreeEvent>>() {
            world.insert_resource(SimEventQueue::<world_interaction::TreeEvent>::new());
        }
        if !world.contains_resource::<SimEventQueue<world_interaction::RouteEvent>>() {
            world.insert_resource(SimEventQueue::<world_interaction::RouteEvent>::new());
        }

        // 5. NPC Society, Reputation, Perception, Routines & Companions
        if !world.contains_resource::<npc_society::ReputationLedger>() {
            world.insert_resource(npc_society::ReputationLedger::new());
        }
        if !world.contains_resource::<social_economy::FactionMatrix>() {
            world.insert_resource(social_economy::FactionMatrix::default());
        }
        if !world.contains_resource::<SimEventQueue<npc_society::ReputationTierChanged>>() {
            world.insert_resource(SimEventQueue::<npc_society::ReputationTierChanged>::new());
        }
        if !world.contains_resource::<SimEventQueue<social_economy::PerceptionEvent>>() {
            world.insert_resource(SimEventQueue::<social_economy::PerceptionEvent>::new());
        }
        if !world.contains_resource::<SimEventQueue<npc_society::SquadAlertShared>>() {
            world.insert_resource(SimEventQueue::<npc_society::SquadAlertShared>::new());
        }
        if !world.contains_resource::<npc_society::SocietyWorldEnv>() {
            world.insert_resource(npc_society::SocietyWorldEnv::default());
        }
        if !world.contains_resource::<npc_society::SocietySmartObjectRegistry>() {
            world.insert_resource(npc_society::SocietySmartObjectRegistry::default());
        }
        if !world.contains_resource::<SimEventQueue<npc_society::RoutineEvent>>() {
            world.insert_resource(SimEventQueue::<npc_society::RoutineEvent>::new());
        }
        if !world.contains_resource::<npc_society::LeaderActorState>() {
            world.insert_resource(npc_society::LeaderActorState::default());
        }
        if !world.contains_resource::<npc_society::CompanionRoster>() {
            world.insert_resource(npc_society::CompanionRoster::new());
        }
        if !world.contains_resource::<SimEventQueue<npc_society::CompanionEvent>>() {
            world.insert_resource(SimEventQueue::<npc_society::CompanionEvent>::new());
        }

        // 6. Exploration & Media (Inspection, Codex, Visual Novel, Music Director)
        exploration_media::register_exploration_media_resources(world);

        // 7. Multiplayer Ops & Wave Director
        if !world.contains_resource::<multiplayer_ops::ChatRouter>() {
            world.insert_resource(multiplayer_ops::ChatRouter::default());
        }
        if !world.contains_resource::<multiplayer_ops::ChatEventQueue>() {
            world.insert_resource(multiplayer_ops::ChatEventQueue::default());
        }
        if !world.contains_resource::<multiplayer_ops::ConsoleCommandRegistry>() {
            world.insert_resource(multiplayer_ops::ConsoleCommandRegistry::default());
        }
        if !world.contains_resource::<multiplayer_ops::EmoteCatalog>() {
            world.insert_resource(multiplayer_ops::EmoteCatalog::new());
        }
        if !world.contains_resource::<multiplayer_ops::EmoteEventQueue>() {
            world.insert_resource(multiplayer_ops::EmoteEventQueue::default());
        }
        if !world.contains_resource::<multiplayer_ops::GuildRegistry>() {
            world.insert_resource(multiplayer_ops::GuildRegistry::default());
        }
        if !world.contains_resource::<multiplayer_ops::WaveDirector>() {
            world.insert_resource(multiplayer_ops::WaveDirector::new(
                multiplayer_ops::WaveScheduleDef::default(),
                Vec::new(),
                1,
                100,
                seed,
            ));
        }
        if !world.contains_resource::<multiplayer_ops::ScoreTracker>() {
            world.insert_resource(multiplayer_ops::ScoreTracker::default());
        }

        self.advanced_runners = Some(Box::new(SimAdvancedRunners::new(&mut self.world)));
    }

    /// Computes a deterministic 64-bit FNV-1a digest combining core [`SimWorld`] state with
    /// all registered Hyper-Advanced modules (`security`, `world_env`, `progression`,
    /// `world_interaction`, `npc_society`, `exploration_media`, `multiplayer_ops`).
    pub fn advanced_digest(&mut self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u64(self.digest());
        h.write_u64(security::compute_security_digest(&mut self.world));
        h.write_u64(world_env::compute_world_env_digest(&mut self.world));
        h.write_u64(progression::compute_progression_digest(&mut self.world));
        h.write_u64(world_interaction::compute_world_interaction_digest(
            &mut self.world,
        ));
        h.write_u64(npc_society::compute_npc_society_digest(&mut self.world));
        h.write_u64(exploration_media::compute_exploration_media_digest(
            &self.world,
        ));
        if let Some(router) = self.world.get_resource::<multiplayer_ops::ChatRouter>() {
            h.write_u8(0xB0);
            h.write_u64(router.digest());
        }
        if let Some(console) = self
            .world
            .get_resource::<multiplayer_ops::ConsoleCommandRegistry>()
        {
            h.write_u8(0xB1);
            h.write_u64(console.digest());
        }
        if let Some(emotes) = self.world.get_resource::<multiplayer_ops::EmoteCatalog>() {
            h.write_u8(0xB2);
            h.write_u64(emotes.digest());
        }
        if let Some(guilds) = self.world.get_resource::<multiplayer_ops::GuildRegistry>() {
            h.write_u8(0xB3);
            h.write_u64(guilds.digest());
        }
        if let Some(waves) = self.world.get_resource::<multiplayer_ops::WaveDirector>() {
            h.write_u8(0xB4);
            h.write_u64(waves.digest());
        }
        if let Some(scores) = self.world.get_resource::<multiplayer_ops::ScoreTracker>() {
            h.write_u8(0xB5);
            h.write_u64(scores.digest());
        }
        let mut emote_states: Vec<(StableSimId, multiplayer_ops::EmoteState)> = {
            let mut q = self
                .world
                .query::<(&StableSimId, &multiplayer_ops::EmoteState)>();
            q.iter(&self.world).map(|(&id, &st)| (id, st)).collect()
        };
        emote_states.sort_by_key(|(id, _)| *id);
        h.write_u8(0xB6);
        h.write_u32(emote_states.len() as u32);
        for (id, st) in emote_states {
            h.write_u64(id.0);
            st.hash_into(&mut h);
        }
        h.finish()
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

    /// Enqueues a [`foreplay_core::causal_field::PhysTalkCommand`] intervention for the next tick.
    pub fn push_phys_talk_cmd(&mut self, cmd: foreplay_core::causal_field::PhysTalkCommand) {
        self.world
            .resource_mut::<SimEventQueue<foreplay_core::causal_field::PhysTalkCommand>>()
            .push(cmd);
    }

    /// Read-only access to the causal [`foreplay_core::causal_field::WorldField`] resource.
    #[must_use]
    pub fn world_field(&self) -> &foreplay_core::causal_field::WorldField {
        &self.world.resource::<CausalWorldFieldResource>().0
    }

    /// Mutable access to the causal [`foreplay_core::causal_field::WorldField`] resource.
    pub fn world_field_mut(&mut self) -> &mut foreplay_core::causal_field::WorldField {
        &mut self
            .world
            .resource_mut::<CausalWorldFieldResource>()
            .into_inner()
            .0
    }

    /// Read-only access to the [`foreplay_core::causal_field::ResponsePalette`] resource.
    #[must_use]
    pub fn response_palette(&self) -> &foreplay_core::causal_field::ResponsePalette {
        &self.world.resource::<ResponsePaletteResource>().palette
    }

    /// Read-only access to the [`foreplay_core::causal_field::LangSplatV2Dict`] resource.
    #[must_use]
    pub fn lang_splat_dict(&self) -> &foreplay_core::causal_field::LangSplatV2Dict {
        &self.world.resource::<LangSplatDictResource>().0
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
        self.world.increment_change_tick();
        if !self.world.resource::<SimEventQueue<SimOutcome>>().is_empty() {
            self.world
                .resource_mut::<SimEventQueue<SimOutcome>>()
                .clear();
        }
        let next_tick = {
            let mut clock = self.world.resource_mut::<SimClock>();
            clock.advance();
            clock.tick
        };
        if (next_tick & 0xFFFF) == 0 {
            self.world.check_change_ticks();
        }
        self.core_runners.step(&mut self.world);
        if let Some(ref mut advanced) = self.advanced_runners {
            advanced.step(&mut self.world);
        }
    }

    /// Advances the simulation by `ticks` fixed ticks.
    pub fn step_n(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.step_tick();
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

    #[test]
    fn unified_advanced_sim_world_steps_all_33_systems_deterministically() {
        fn run_once() -> u64 {
            let mut sim = SimWorld::with_advanced_systems(SimConfig {
                hz: 120,
                rng_seed: 0xfeed_face_cafe_babe,
                ..SimConfig::default()
            });
            let actor = sim.spawn_sim_entity((
                SimInventory::new(24, 500.0),
                security::ActorCredentials {
                    principal: security::PrincipalId(1),
                    party: None,
                    guild: None,
                    guild_rank: 0,
                    faction: None,
                    is_admin: false,
                    held_keys: vec![],
                },
                world_env::RegionMembership::default(),
            ));
            sim.world_mut()
                .resource_mut::<SimEventQueue<security::SecurityCmd>>()
                .push(security::SecurityCmd::Authorize {
                    actor,
                    target: actor,
                    action: security::PermissionAction::VIEW,
                });
            sim.step_n(30);
            sim.advanced_digest()
        }

        let d1 = run_once();
        let d2 = run_once();
        assert_eq!(d1, d2);
        assert_ne!(d1, 0);
    }
}
