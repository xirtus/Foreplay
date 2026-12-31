//! Deterministic crafting queue with upfront reservation, per-batch delivery, and exact cancel refunds.

use bevy_ecs::prelude::{Commands, Component, Entity, Has, Query, Res, ResMut, Resource};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::events::{CraftCmd, SimEventQueue, SimOutcome};
use crate::ids::{ItemId, RecipeId, StableEntityIndex, StableSimId, StationId};
use crate::inventory::{DirtyInventory, SimInventory, SimItemCatalog};

/// Default queue capacity for stationary crafting benches (active + waiting).
pub const CRAFT_QUEUE_CAP_BENCH: usize = 6;

/// Default queue capacity for portable / hand crafting (active + waiting).
pub const CRAFT_QUEUE_CAP_PORTABLE: usize = 4;

/// Retry delay in ticks when a completed crafting batch cannot fit in output storage (`1 s @ 120 Hz`).
pub const CRAFT_BLOCKED_RETRY_TICKS: u32 = 120;

/// Interned ingredient/output quantity pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeIngredient {
    pub item: ItemId,
    pub quantity: u32,
}

/// Static crafting recipe definition indexed by [`RecipeId`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRecipe {
    pub id: RecipeId,
    pub station: Option<StationId>,
    pub inputs: Vec<RecipeIngredient>,
    pub outputs: Vec<RecipeIngredient>,
    pub duration_ticks: u32,
}

/// O(1) array-backed recipe catalog indexed directly by `RecipeId.0`.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeCatalog {
    recipes: Vec<Option<SimRecipe>>,
}

impl RecipeCatalog {
    /// Creates an empty recipe catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a recipe at `recipe.id`.
    pub fn register(&mut self, recipe: SimRecipe) {
        let idx = recipe.id.index();
        if idx >= self.recipes.len() {
            self.recipes.resize(idx + 1, None);
        }
        self.recipes[idx] = Some(recipe);
    }

    /// Looks up a recipe in O(1).
    #[must_use]
    pub fn get(&self, id: RecipeId) -> Option<&SimRecipe> {
        self.recipes.get(id.index()).and_then(Option::as_ref)
    }
}

/// In-flight or queued crafting job with upfront-reserved per-batch inputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingJob {
    pub job_id: u64,
    pub recipe: RecipeId,
    pub owner: StableSimId,
    pub total_batches: u32,
    pub completed_batches: u32,
    pub ticks_remaining_in_batch: u32,
    pub reserved_per_batch: Vec<RecipeIngredient>,
}

/// ECS component holding a station's or player's active and waiting crafting jobs.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingQueue {
    pub station_id: Option<StationId>,
    pub is_bench: bool,
    pub max_queue_len: usize,
    pub next_job_id: u64,
    pub active: Option<CraftingJob>,
    pub waiting: Vec<CraftingJob>,
}

impl Default for CraftingQueue {
    fn default() -> Self {
        Self::portable()
    }
}

impl CraftingQueue {
    /// Creates a crafting bench queue (cap `6`).
    #[must_use]
    pub fn bench(station_id: StationId) -> Self {
        Self {
            station_id: Some(station_id),
            is_bench: true,
            max_queue_len: CRAFT_QUEUE_CAP_BENCH,
            next_job_id: 1,
            active: None,
            waiting: Vec::new(),
        }
    }

    /// Creates a portable hand-crafting queue (cap `4`).
    #[must_use]
    pub fn portable() -> Self {
        Self {
            station_id: None,
            is_bench: false,
            max_queue_len: CRAFT_QUEUE_CAP_PORTABLE,
            next_job_id: 1,
            active: None,
            waiting: Vec::new(),
        }
    }

    /// Total number of jobs (active + waiting).
    #[must_use]
    pub fn len(&self) -> usize {
        usize::from(self.active.is_some()) + self.waiting.len()
    }

    /// Returns `true` when there are no active or waiting jobs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active.is_none() && self.waiting.is_empty()
    }

    /// Returns `true` when the queue has reached its capacity.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len() >= self.max_queue_len
    }

    /// Atomically reserves inputs for `batches` from `actor_inv` and enqueues the crafting job.
    pub fn enqueue(
        &mut self,
        owner: StableSimId,
        recipe_id: RecipeId,
        batches: u32,
        recipes: &RecipeCatalog,
        actor_inv: &mut SimInventory,
    ) -> Result<u64, SimError> {
        if batches == 0 {
            return Err(SimError::InvalidBatchCount);
        }
        if self.is_full() {
            return Err(SimError::CraftQueueFull {
                max_len: self.max_queue_len,
            });
        }
        let recipe = recipes
            .get(recipe_id)
            .ok_or(SimError::UnknownRecipe(recipe_id))?;

        if let Some(req_station) = recipe.station
            && self.station_id != Some(req_station)
        {
            return Err(SimError::StationMismatch {
                required: req_station,
                actual: self.station_id,
            });
        }

        // Verify all ingredients upfront before removing any (atomic reservation).
        for ing in &recipe.inputs {
            let needed = ing.quantity.saturating_mul(batches);
            let available = actor_inv.count(ing.item);
            if available < needed {
                return Err(SimError::InsufficientItems {
                    item: ing.item,
                    needed,
                    available,
                });
            }
        }
        for ing in &recipe.inputs {
            let needed = ing.quantity.saturating_mul(batches);
            actor_inv.remove(ing.item, needed)?;
        }

        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1);
        let job = CraftingJob {
            job_id,
            recipe: recipe_id,
            owner,
            total_batches: batches,
            completed_batches: 0,
            ticks_remaining_in_batch: recipe.duration_ticks.max(1),
            reserved_per_batch: recipe.inputs.clone(),
        };

        if self.active.is_none() {
            self.active = Some(job);
        } else {
            self.waiting.push(job);
        }
        Ok(job_id)
    }

    /// Cancels `job_id`, refunding ONLY unfinished batches to `actor_inv`.
    /// Returns the number of unfinished batches refunded.
    pub fn cancel(
        &mut self,
        job_id: u64,
        actor_inv: &mut SimInventory,
        items: &SimItemCatalog,
    ) -> Result<u32, SimError> {
        let (job, was_active) = if self.active.as_ref().is_some_and(|j| j.job_id == job_id) {
            (self.active.take().unwrap(), true)
        } else if let Some(pos) = self.waiting.iter().position(|j| j.job_id == job_id) {
            (self.waiting.remove(pos), false)
        } else {
            return Err(SimError::UnknownCraftJob(job_id));
        };

        let unfinished = job.total_batches.saturating_sub(job.completed_batches);
        for ing in &job.reserved_per_batch {
            let refund_qty = ing.quantity.saturating_mul(unfinished);
            if refund_qty > 0 {
                // Best-effort refund; if weight/slots are tight, caller still gets error on overflow.
                if let Err(err) = actor_inv.add(ing.item, refund_qty, items) {
                    // Put job back if refund failed so cancel is atomic.
                    if was_active {
                        self.active = Some(job);
                    } else {
                        self.waiting.insert(0, job);
                    }
                    return Err(err);
                }
            }
        }

        if was_active && !self.waiting.is_empty() {
            self.active = Some(self.waiting.remove(0));
        }
        Ok(unfinished)
    }
}

fn find_entity_for_inv(
    stable: StableSimId,
    index: &StableEntityIndex,
    inventories: &Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && inventories.contains(e)
    {
        return Some(e);
    }
    inventories
        .iter()
        .find(|(_, id, _, _)| **id == stable)
        .map(|(e, _, _, _)| e)
}

fn find_entity_for_queue(
    stable: StableSimId,
    index: &StableEntityIndex,
    queues: &Query<(Entity, &StableSimId, &mut CraftingQueue)>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && queues.contains(e)
    {
        return Some(e);
    }
    queues
        .iter()
        .find(|(_, id, _)| **id == stable)
        .map(|(e, _, _)| e)
}

/// `SimPhase::Crafting` system: processes [`CraftCmd`]s and advances active [`CraftingQueue`]s.
#[allow(clippy::too_many_arguments)]
pub fn step_crafting(
    mut commands: Commands,
    mut cmd_queue: ResMut<SimEventQueue<CraftCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    recipes: Res<RecipeCatalog>,
    items: Res<SimItemCatalog>,
    index: Res<StableEntityIndex>,
    mut queues: Query<(Entity, &StableSimId, &mut CraftingQueue)>,
    mut inventories: Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) {
    if !cmd_queue.is_empty() {
        for cmd in cmd_queue.drain() {
            match cmd {
                CraftCmd::Enqueue {
                    station,
                    actor,
                    recipe,
                    batches,
                } => {
                    let Some(q_entity) = find_entity_for_queue(station, &index, &queues) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(station),
                        });
                        continue;
                    };
                    let Some(a_entity) = find_entity_for_inv(actor, &index, &inventories) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(actor),
                        });
                        continue;
                    };
                    if let (Ok((_, _, mut queue)), Ok((_, _, mut inv, is_dirty))) =
                        (queues.get_mut(q_entity), inventories.get_mut(a_entity))
                    {
                        match queue.enqueue(actor, recipe, batches, &recipes, &mut inv) {
                            Ok(job_id) => {
                                if !is_dirty {
                                    commands.entity(a_entity).insert(DirtyInventory);
                                }
                                outcomes.push(SimOutcome::CraftEnqueued {
                                    station,
                                    job_id,
                                    recipe,
                                    batches,
                                });
                            }
                            Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                        }
                    }
                }
                CraftCmd::Cancel {
                    station,
                    actor,
                    job_id,
                } => {
                    let Some(q_entity) = find_entity_for_queue(station, &index, &queues) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(station),
                        });
                        continue;
                    };
                    let Some(a_entity) = find_entity_for_inv(actor, &index, &inventories) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(actor),
                        });
                        continue;
                    };
                    if let (Ok((_, _, mut queue)), Ok((_, _, mut inv, is_dirty))) =
                        (queues.get_mut(q_entity), inventories.get_mut(a_entity))
                    {
                        match queue.cancel(job_id, &mut inv, &items) {
                            Ok(refunded_batches) => {
                                if !is_dirty {
                                    commands.entity(a_entity).insert(DirtyInventory);
                                }
                                outcomes.push(SimOutcome::CraftCancelled {
                                    station,
                                    job_id,
                                    refunded_batches,
                                });
                            }
                            Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                        }
                    }
                }
            }
        }
    }

    // Advance active jobs across all crafting stations.
    for (_, &station_id, mut queue) in &mut queues {
        let Some(job) = queue.active.as_mut() else {
            continue;
        };
        if job.ticks_remaining_in_batch > 1 {
            job.ticks_remaining_in_batch -= 1;
            continue;
        }

        // Batch completes on this tick.
        job.ticks_remaining_in_batch = 0;
        let recipe_id = job.recipe;
        let owner = job.owner;
        let job_id = job.job_id;
        let total_batches = job.total_batches;

        if let Some(recipe) = recipes.get(recipe_id) {
            let mut delivery_err = None;
            if !recipe.outputs.is_empty()
                && let Some(owner_entity) = find_entity_for_inv(owner, &index, &inventories)
                && let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(owner_entity)
            {
                if recipe.outputs.len() == 1 {
                    let out = recipe.outputs[0];
                    if let Err(err) = inv.add(out.item, out.quantity, &items) {
                        delivery_err = Some(err);
                    }
                } else {
                    let mut staged = inv.clone();
                    for out in &recipe.outputs {
                        if let Err(err) = staged.add(out.item, out.quantity, &items) {
                            delivery_err = Some(err);
                            break;
                        }
                    }
                    if delivery_err.is_none() {
                        *inv = staged;
                    }
                }
                if delivery_err.is_none() && !is_dirty {
                    commands.entity(owner_entity).insert(DirtyInventory);
                }
            }
            if let Some(error) = delivery_err {
                // Retain the batch intact and retry after CRAFT_BLOCKED_RETRY_TICKS (1 s @ 120 Hz).
                job.ticks_remaining_in_batch = CRAFT_BLOCKED_RETRY_TICKS;
                outcomes.push(SimOutcome::CommandRejected { error });
                continue;
            }
            job.completed_batches += 1;
            let completed_batches = job.completed_batches;
            outcomes.push(SimOutcome::CraftBatchCompleted {
                station: station_id,
                job_id,
                recipe: recipe_id,
                completed_batches,
                total_batches,
            });

            if completed_batches >= total_batches {
                queue.active = if queue.waiting.is_empty() {
                    None
                } else {
                    Some(queue.waiting.remove(0))
                };
            } else {
                job.ticks_remaining_in_batch = recipe.duration_ticks.max(1);
            }
        } else {
            queue.active = if queue.waiting.is_empty() {
                None
            } else {
                Some(queue.waiting.remove(0))
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::StringInterner;
    use crate::inventory::SimItemDef;

    #[test]
    fn crafting_reservation_partial_completion_and_exact_cancel_refund() {
        let mut interner = StringInterner::new();
        let ore = interner.intern_item("iron_ore");
        let ingot = interner.intern_item("iron_ingot");
        let smelter = interner.intern_station("smelter");
        let recipe_id = interner.intern_recipe("smelt_iron");

        let mut items = SimItemCatalog::new();
        items.register(SimItemDef {
            id: ore,
            max_stack: 50,
            weight: 1.0,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: ingot,
            max_stack: 50,
            weight: 1.0,
            equip_slot: None,
        });

        let mut recipes = RecipeCatalog::new();
        recipes.register(SimRecipe {
            id: recipe_id,
            station: Some(smelter),
            inputs: vec![RecipeIngredient {
                item: ore,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: ingot,
                quantity: 1,
            }],
            duration_ticks: 10,
        });

        let mut inv = SimInventory::new(10, 100.0);
        inv.add(ore, 10, &items).unwrap();

        let mut queue = CraftingQueue::bench(smelter);
        assert_eq!(queue.max_queue_len, CRAFT_QUEUE_CAP_BENCH);

        // Enqueue 3 batches (reserves 6 ore upfront -> 4 left).
        let job_id = queue
            .enqueue(StableSimId(1), recipe_id, 3, &recipes, &mut inv)
            .unwrap();
        assert_eq!(inv.count(ore), 4);

        // Simulate 1 batch completing manually, then cancel remaining 2 batches.
        if let Some(job) = queue.active.as_mut() {
            job.completed_batches = 1;
            inv.add(ingot, 1, &items).unwrap();
        }
        let refunded_batches = queue.cancel(job_id, &mut inv, &items).unwrap();
        assert_eq!(refunded_batches, 2);
        // 4 remaining + (2 batches * 2 ore) = 8 ore; 1 ingot kept from completed batch.
        assert_eq!(inv.count(ore), 8);
        assert_eq!(inv.count(ingot), 1);
        assert!(queue.is_empty());
    }

    #[test]
    fn portable_queue_enforces_cap_4() {
        let mut interner = StringInterner::new();
        let stick = interner.intern_item("stick");
        let torch = interner.intern_item("torch");
        let recipe_id = interner.intern_recipe("craft_torch");

        let mut items = SimItemCatalog::new();
        items.register(SimItemDef {
            id: stick,
            max_stack: 50,
            weight: 0.1,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: torch,
            max_stack: 50,
            weight: 0.1,
            equip_slot: None,
        });

        let mut recipes = RecipeCatalog::new();
        recipes.register(SimRecipe {
            id: recipe_id,
            station: None,
            inputs: vec![RecipeIngredient {
                item: stick,
                quantity: 1,
            }],
            outputs: vec![RecipeIngredient {
                item: torch,
                quantity: 1,
            }],
            duration_ticks: 5,
        });

        let mut inv = SimInventory::new(10, 100.0);
        inv.add(stick, 10, &items).unwrap();
        let mut queue = CraftingQueue::portable();
        assert_eq!(queue.max_queue_len, CRAFT_QUEUE_CAP_PORTABLE);

        for _ in 0..4 {
            queue
                .enqueue(StableSimId(1), recipe_id, 1, &recipes, &mut inv)
                .unwrap();
        }
        let err = queue
            .enqueue(StableSimId(1), recipe_id, 1, &recipes, &mut inv)
            .unwrap_err();
        assert_eq!(err, SimError::CraftQueueFull { max_len: 4 });
    }

    #[test]
    fn step_crafting_skips_dirty_reinsert_and_preserves_digest() {
        use bevy_ecs::prelude::Changed;

        use crate::{SimConfig, SimWorld};

        fn run_scenario(pre_dirty: bool) -> (u64, u32, u32, usize) {
            let mut world = SimWorld::new(SimConfig::default());
            let (ore, ingot, smelter, recipe_id) = {
                let mut interner = world.world_mut().resource_mut::<StringInterner>();
                (
                    interner.intern_item("iron_ore"),
                    interner.intern_item("iron_ingot"),
                    interner.intern_station("smelter"),
                    interner.intern_recipe("smelt_iron"),
                )
            };
            {
                let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
                items.register(SimItemDef {
                    id: ore,
                    max_stack: 50,
                    weight: 1.0,
                    equip_slot: None,
                });
                items.register(SimItemDef {
                    id: ingot,
                    max_stack: 50,
                    weight: 1.0,
                    equip_slot: None,
                });
            }
            world
                .world_mut()
                .resource_mut::<RecipeCatalog>()
                .register(SimRecipe {
                    id: recipe_id,
                    station: Some(smelter),
                    inputs: vec![RecipeIngredient {
                        item: ore,
                        quantity: 2,
                    }],
                    outputs: vec![RecipeIngredient {
                        item: ingot,
                        quantity: 1,
                    }],
                    duration_ticks: 2,
                });

            let mut inv = SimInventory::new(10, 100.0);
            inv.add(ore, 10, world.world().resource::<SimItemCatalog>())
                .unwrap();
            let actor = world.spawn_sim_entity(inv);
            let station = world.spawn_sim_entity(CraftingQueue::bench(smelter));
            let actor_ent = world.entity_of(actor).unwrap();

            if pre_dirty {
                world
                    .world_mut()
                    .entity_mut(actor_ent)
                    .insert(DirtyInventory);
            }
            world.world_mut().clear_trackers();

            // Enqueue 2 batches, let 1st batch complete (tick 2), then cancel remaining batch.
            world.push_craft_cmd(CraftCmd::Enqueue {
                station,
                actor,
                recipe: recipe_id,
                batches: 2,
            });
            world.step_tick();
            assert!(world.world().entity(actor_ent).contains::<DirtyInventory>());
            world.step_tick();
            let job_id = world
                .world()
                .get::<CraftingQueue>(world.entity_of(station).unwrap())
                .unwrap()
                .active
                .as_ref()
                .unwrap()
                .job_id;
            world.push_craft_cmd(CraftCmd::Cancel {
                station,
                actor,
                job_id,
            });
            world.step_tick();

            let mut changed_q = world
                .world_mut()
                .query_filtered::<Entity, Changed<DirtyInventory>>();
            let changed_count = changed_q.iter(world.world()).count();
            let (ore_count, ingot_count) = {
                let final_inv = world.world().get::<SimInventory>(actor_ent).unwrap();
                (final_inv.count(ore), final_inv.count(ingot))
            };
            (world.digest(), ore_count, ingot_count, changed_count)
        }

        let (digest_clean, ore_clean, ingot_clean, changed_clean) = run_scenario(false);
        let (digest_dirty, ore_dirty, ingot_dirty, changed_dirty) = run_scenario(true);

        assert_eq!(digest_clean, digest_dirty);
        assert_eq!((ore_clean, ingot_clean), (8, 1));
        assert_eq!((ore_dirty, ingot_dirty), (8, 1));
        assert_eq!(changed_clean, 1);
        assert_eq!(changed_dirty, 0);
    }
}
