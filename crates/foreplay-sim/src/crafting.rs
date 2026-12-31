//! Deterministic crafting queue with upfront reservation, per-batch delivery, and exact cancel refunds.

use std::collections::VecDeque;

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

/// Hyper fuel burn duration for wood logs (`60 s` at `120 Hz`).
pub const FUEL_BURN_TICKS_LOG: u32 = 7_200;

/// Hyper fuel burn duration for coal (`60 s` at `120 Hz`).
pub const FUEL_BURN_TICKS_COAL: u32 = 7_200;

/// Hyper fuel burn duration for wood planks (`35 s` at `120 Hz`).
pub const FUEL_BURN_TICKS_PLANK: u32 = 4_200;

/// Hyper fuel burn duration for sticks (`15 s` at `120 Hz`).
pub const FUEL_BURN_TICKS_STICK: u32 = 1_800;

/// Optional station-owned fuel burner component (`HYPER_SPEC.md` §2).
///
/// When `lit` is `true`, burns `remaining_burn_ticks` every tick even while the crafting queue is
/// idle, and auto-consumes the next eligible fuel unit from [`StationStorage`] when depleted.
/// When `requires_fuel` is `true` and the burner is unlit or out of fuel, active crafting pauses
/// without losing `ticks_remaining_in_batch`.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuelBurner {
    pub requires_fuel: bool,
    pub lit: bool,
    pub remaining_burn_ticks: u32,
    #[serde(default)]
    pub fuel_durations: Vec<(ItemId, u32)>,
}

impl FuelBurner {
    /// Creates a fuel burner component (initially unlit with 0 burn ticks remaining).
    #[must_use]
    pub fn new(requires_fuel: bool) -> Self {
        Self {
            requires_fuel,
            lit: false,
            remaining_burn_ticks: 0,
            fuel_durations: Vec::new(),
        }
    }

    /// Builder setting accepted `(fuel_item, burn_ticks)` pairs.
    #[must_use]
    pub fn with_fuel_durations(mut self, fuel_durations: Vec<(ItemId, u32)>) -> Self {
        self.fuel_durations = fuel_durations;
        self
    }

    /// Registers or updates the burn duration in ticks for `fuel_item`.
    pub fn register_fuel(&mut self, fuel_item: ItemId, burn_ticks: u32) {
        if let Some(entry) = self
            .fuel_durations
            .iter_mut()
            .find(|(item, _)| *item == fuel_item)
        {
            entry.1 = burn_ticks;
        } else {
            self.fuel_durations.push((fuel_item, burn_ticks));
        }
    }

    /// Returns the configured burn duration in ticks for `fuel_item`, if accepted.
    #[must_use]
    pub fn duration_for(&self, fuel_item: ItemId) -> Option<u32> {
        self.fuel_durations
            .iter()
            .find(|(item, _)| *item == fuel_item)
            .map(|(_, ticks)| *ticks)
    }

    /// Attempts to consume 1 eligible fuel unit from `storage` to refill `remaining_burn_ticks`.
    pub fn try_auto_refuel(&mut self, storage: &mut SimInventory) -> Option<(ItemId, u32)> {
        for &(fuel_item, burn_ticks) in &self.fuel_durations {
            if burn_ticks > 0 && storage.count(fuel_item) > 0 && storage.remove(fuel_item, 1).is_ok()
            {
                self.remaining_burn_ticks = self.remaining_burn_ticks.saturating_add(burn_ticks);
                return Some((fuel_item, burn_ticks));
            }
        }
        None
    }

    /// Advances fuel burning by 1 tick. Returns `(can_advance_craft, refueled_item_and_ticks)`.
    pub fn step_tick(
        &mut self,
        storage: Option<&mut SimInventory>,
    ) -> (bool, Option<(ItemId, u32)>) {
        if !self.lit {
            return (!self.requires_fuel, None);
        }
        let mut refueled = None;
        if self.remaining_burn_ticks == 0
            && let Some(inv) = storage
        {
            refueled = self.try_auto_refuel(inv);
        }
        if self.remaining_burn_ticks > 0 {
            self.remaining_burn_ticks -= 1;
            (true, refueled)
        } else {
            (!self.requires_fuel, refueled)
        }
    }
}

/// Optional station-local inventory component for station fuel, inputs, and finished outputs.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StationStorage(pub SimInventory);

/// Dense `u64` bitset component tracking unlocked crafting recipes per actor (`RecipeId(u32)`).
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeKnowledge {
    pub bits: Vec<u64>,
}

impl RecipeKnowledge {
    /// Creates an empty knowledge bitset.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if `recipe` is unlocked.
    #[must_use]
    pub fn is_known(&self, recipe: RecipeId) -> bool {
        let word = recipe.index() / 64;
        let bit = recipe.index() % 64;
        self.bits
            .get(word)
            .is_some_and(|w| (w & (1u64 << bit)) != 0)
    }

    /// Unlocks `recipe`, returning `true` if it was newly unlocked or `false` if already known.
    pub fn unlock(&mut self, recipe: RecipeId) -> bool {
        let word = recipe.index() / 64;
        let bit = recipe.index() % 64;
        if word >= self.bits.len() {
            self.bits.resize(word + 1, 0);
        }
        let mask = 1u64 << bit;
        let was_known = (self.bits[word] & mask) != 0;
        self.bits[word] |= mask;
        !was_known
    }

    /// Clears `recipe` from knowledge, returning `true` if it was previously known.
    pub fn forget(&mut self, recipe: RecipeId) -> bool {
        let word = recipe.index() / 64;
        let bit = recipe.index() % 64;
        let Some(slot) = self.bits.get_mut(word) else {
            return false;
        };
        let mask = 1u64 << bit;
        let was_known = (*slot & mask) != 0;
        *slot &= !mask;
        was_known
    }

    /// Returns total number of unlocked recipes.
    #[must_use]
    pub fn known_count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Atomically validates and unlocks `recipe_id` in `knowledge`, optionally consuming 1 unit of
/// `lesson_item` from `actor_inv`. Rejects already-known or output-less recipes (`outputs.is_empty()`,
/// e.g. Hyper `Sprinkler`) without consuming the lesson item.
pub fn learn_recipe(
    actor: StableSimId,
    recipe_id: RecipeId,
    lesson_item: Option<ItemId>,
    recipes: &RecipeCatalog,
    knowledge: &mut RecipeKnowledge,
    actor_inv: &mut SimInventory,
    outcomes: &mut SimEventQueue<SimOutcome>,
) -> Result<(), SimError> {
    let recipe = recipes
        .get(recipe_id)
        .ok_or(SimError::UnknownRecipe(recipe_id))?;
    if recipe.outputs.is_empty() {
        return Err(SimError::InvalidRecipeOutput(recipe_id));
    }
    if knowledge.is_known(recipe_id) {
        return Err(SimError::RecipeAlreadyKnown(recipe_id));
    }
    if let Some(item) = lesson_item {
        actor_inv.remove(item, 1)?;
    }
    knowledge.unlock(recipe_id);
    outcomes.push(SimOutcome::RecipeUnlocked {
        actor,
        recipe: recipe_id,
    });
    Ok(())
}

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
    #[serde(default)]
    recipe_xp: Vec<u32>,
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

    /// Registers crafting XP granted upon each delivered batch of `id`.
    pub fn register_xp(&mut self, id: RecipeId, xp: u32) {
        let idx = id.index();
        if idx >= self.recipe_xp.len() {
            self.recipe_xp.resize(idx + 1, 0);
        }
        self.recipe_xp[idx] = xp;
    }

    /// Returns crafting XP granted per delivered batch of `id` (`0` if unset).
    #[must_use]
    pub fn xp_of(&self, id: RecipeId) -> u32 {
        self.recipe_xp.get(id.index()).copied().unwrap_or(0)
    }

    /// Looks up a recipe in O(1).
    #[must_use]
    pub fn get(&self, id: RecipeId) -> Option<&SimRecipe> {
        self.recipes.get(id.index()).and_then(Option::as_ref)
    }
}

/// In-flight or queued crafting job with upfront-reserved (or deferred) per-batch inputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingJob {
    pub job_id: u64,
    pub recipe: RecipeId,
    pub owner: StableSimId,
    pub total_batches: u32,
    pub completed_batches: u32,
    pub ticks_remaining_in_batch: u32,
    pub reserved_per_batch: Vec<RecipeIngredient>,
    /// When `true` (carried/portable order), inputs are validated at enqueue and debited on batch delivery.
    #[serde(default)]
    pub deferred_debit: bool,
    /// When `true`, inputs/outputs/refunds target the station's [`StationStorage`] component.
    #[serde(default)]
    pub use_station_storage: bool,
}

/// ECS component holding a station's or player's active and waiting crafting jobs.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingQueue {
    pub station_id: Option<StationId>,
    pub is_bench: bool,
    pub max_queue_len: usize,
    pub next_job_id: u64,
    pub active: Option<CraftingJob>,
    pub waiting: VecDeque<CraftingJob>,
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
            waiting: VecDeque::new(),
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
            waiting: VecDeque::new(),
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
        self.enqueue_with_options(owner, recipe_id, batches, recipes, actor_inv, false, false)
    }

    /// Validates inputs for `batches` in `actor_inv` without reserving upfront; inputs are debited
    /// atomically at batch delivery (Hyper carried/portable crafting rule).
    pub fn enqueue_deferred(
        &mut self,
        owner: StableSimId,
        recipe_id: RecipeId,
        batches: u32,
        recipes: &RecipeCatalog,
        actor_inv: &mut SimInventory,
    ) -> Result<u64, SimError> {
        self.enqueue_with_options(owner, recipe_id, batches, recipes, actor_inv, true, false)
    }

    /// Enqueues a crafting job with explicit `deferred_debit` and `use_station_storage` flags.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_with_options(
        &mut self,
        owner: StableSimId,
        recipe_id: RecipeId,
        batches: u32,
        recipes: &RecipeCatalog,
        source_inv: &mut SimInventory,
        deferred_debit: bool,
        use_station_storage: bool,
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
        if recipe.outputs.is_empty() {
            return Err(SimError::InvalidRecipeOutput(recipe_id));
        }

        if let Some(req_station) = recipe.station
            && self.station_id != Some(req_station)
        {
            return Err(SimError::StationMismatch {
                required: req_station,
                actual: self.station_id,
            });
        }

        // Verify all ingredients upfront before removing any (atomic validation).
        for ing in &recipe.inputs {
            let needed = ing.quantity.saturating_mul(batches);
            let available = source_inv.count(ing.item);
            if available < needed {
                return Err(SimError::InsufficientItems {
                    item: ing.item,
                    needed,
                    available,
                });
            }
        }
        let reserved_per_batch = if deferred_debit {
            Vec::new()
        } else {
            for ing in &recipe.inputs {
                let needed = ing.quantity.saturating_mul(batches);
                source_inv.remove(ing.item, needed)?;
            }
            recipe.inputs.clone()
        };

        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1);
        let job = CraftingJob {
            job_id,
            recipe: recipe_id,
            owner,
            total_batches: batches,
            completed_batches: 0,
            ticks_remaining_in_batch: recipe.duration_ticks.max(1),
            reserved_per_batch,
            deferred_debit,
            use_station_storage,
        };

        if self.active.is_none() {
            self.active = Some(job);
        } else {
            self.waiting.push_back(job);
        }
        Ok(job_id)
    }

    /// Returns `true` if `job_id` is present and configured to use `StationStorage`.
    #[must_use]
    pub fn job_uses_station_storage(&self, job_id: u64) -> bool {
        if let Some(active) = &self.active
            && active.job_id == job_id
        {
            return active.use_station_storage;
        }
        self.waiting
            .iter()
            .find(|j| j.job_id == job_id)
            .is_some_and(|j| j.use_station_storage)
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
            (self.waiting.remove(pos).expect("position in bounds"), false)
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
                        self.waiting.push_front(job);
                    }
                    return Err(err);
                }
            }
        }

        if was_active {
            self.active = self.waiting.pop_front();
        }
        Ok(unfinished)
    }
}

#[allow(clippy::type_complexity)]
fn find_entity_for_inv(
    stable: StableSimId,
    index: &StableEntityIndex,
    inventories: &Query<(
        Entity,
        &StableSimId,
        &mut SimInventory,
        Has<DirtyInventory>,
        Option<&mut RecipeKnowledge>,
    )>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && inventories.contains(e)
    {
        return Some(e);
    }
    inventories
        .iter()
        .find(|(_, id, _, _, _)| **id == stable)
        .map(|(e, _, _, _, _)| e)
}

#[allow(clippy::type_complexity)]
fn find_entity_for_queue(
    stable: StableSimId,
    index: &StableEntityIndex,
    queues: &Query<(
        Entity,
        &StableSimId,
        &mut CraftingQueue,
        Option<&mut FuelBurner>,
        Option<&mut StationStorage>,
    )>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && queues.contains(e)
    {
        return Some(e);
    }
    queues
        .iter()
        .find(|(_, id, _, _, _)| **id == stable)
        .map(|(e, _, _, _, _)| e)
}

fn deliver_batch_to_inventory(
    inv: &mut SimInventory,
    recipe: &SimRecipe,
    deferred_debit: bool,
    items: &SimItemCatalog,
) -> Result<(), SimError> {
    if !deferred_debit && recipe.outputs.len() == 1 {
        let out = recipe.outputs[0];
        return inv.add(out.item, out.quantity, items);
    }
    let mut staged = inv.clone();
    if deferred_debit {
        for ing in &recipe.inputs {
            staged.remove(ing.item, ing.quantity)?;
        }
    }
    for out in &recipe.outputs {
        staged.add(out.item, out.quantity, items)?;
    }
    *inv = staged;
    Ok(())
}

/// `SimPhase::Crafting` system: processes [`CraftCmd`]s, steps [`FuelBurner`]s (including idle burn),
/// and advances active [`CraftingQueue`]s.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn step_crafting(
    commands: Commands,
    cmd_queue: ResMut<SimEventQueue<CraftCmd>>,
    outcomes: ResMut<SimEventQueue<SimOutcome>>,
    recipes: Res<RecipeCatalog>,
    items: Res<SimItemCatalog>,
    index: Res<StableEntityIndex>,
    queues: Query<(
        Entity,
        &StableSimId,
        &mut CraftingQueue,
        Option<&mut FuelBurner>,
        Option<&mut StationStorage>,
    )>,
    inventories: Query<(
        Entity,
        &StableSimId,
        &mut SimInventory,
        Has<DirtyInventory>,
        Option<&mut RecipeKnowledge>,
    )>,
) {
    let _ = step_crafting_tracked(
        commands,
        cmd_queue,
        outcomes,
        recipes,
        items,
        index,
        queues,
        inventories,
    );
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn step_crafting_tracked(
    mut commands: Commands,
    mut cmd_queue: ResMut<SimEventQueue<CraftCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    recipes: Res<RecipeCatalog>,
    items: Res<SimItemCatalog>,
    index: Res<StableEntityIndex>,
    mut queues: Query<(
        Entity,
        &StableSimId,
        &mut CraftingQueue,
        Option<&mut FuelBurner>,
        Option<&mut StationStorage>,
    )>,
    mut inventories: Query<(
        Entity,
        &StableSimId,
        &mut SimInventory,
        Has<DirtyInventory>,
        Option<&mut RecipeKnowledge>,
    )>,
) -> bool {
    let mut deferred_commands = false;
    if !cmd_queue.is_empty() {
        for cmd in cmd_queue.drain() {
            match cmd {
                CraftCmd::Enqueue {
                    station,
                    actor,
                    recipe,
                    batches,
                }
                | CraftCmd::EnqueueDeferred {
                    station,
                    actor,
                    recipe,
                    batches,
                } => {
                    let deferred = matches!(cmd, CraftCmd::EnqueueDeferred { .. });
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
                    if let (
                        Ok((_, _, mut queue, _, mut station_storage_opt)),
                        Ok((_, _, mut inv, is_dirty, knowledge_opt)),
                    ) = (queues.get_mut(q_entity), inventories.get_mut(a_entity))
                    {
                        if let Some(knowledge) = knowledge_opt
                            && !knowledge.is_known(recipe)
                        {
                            outcomes.push(SimOutcome::CommandRejected {
                                error: SimError::RecipeNotKnown(recipe),
                            });
                            continue;
                        }
                        let prefer_station_storage = !deferred
                            && station_storage_opt.as_ref().is_some_and(|st| {
                                recipes.get(recipe).is_some_and(|r| {
                                    !r.inputs.is_empty()
                                        && r.inputs.iter().all(|ing| {
                                            st.0.count(ing.item)
                                                >= ing.quantity.saturating_mul(batches)
                                        })
                                })
                            });
                        let res = if prefer_station_storage {
                            let st = station_storage_opt.as_deref_mut().unwrap();
                            queue.enqueue_with_options(
                                actor, recipe, batches, &recipes, &mut st.0, false, true,
                            )
                        } else {
                            queue.enqueue_with_options(
                                actor, recipe, batches, &recipes, &mut inv, deferred, false,
                            )
                        };
                        match res {
                            Ok(job_id) => {
                                if !prefer_station_storage && !deferred && !is_dirty {
                                    commands.entity(a_entity).insert(DirtyInventory);
                                    deferred_commands = true;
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
                    if let (
                        Ok((_, _, mut queue, _, mut station_storage_opt)),
                        Ok((_, _, mut inv, is_dirty, _)),
                    ) = (queues.get_mut(q_entity), inventories.get_mut(a_entity))
                    {
                        let use_station =
                            queue.job_uses_station_storage(job_id) && station_storage_opt.is_some();
                        let res = if use_station {
                            let st = station_storage_opt.as_deref_mut().unwrap();
                            queue.cancel(job_id, &mut st.0, &items)
                        } else {
                            queue.cancel(job_id, &mut inv, &items)
                        };
                        match res {
                            Ok(refunded_batches) => {
                                if !use_station && !is_dirty {
                                    commands.entity(a_entity).insert(DirtyInventory);
                                    deferred_commands = true;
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
                CraftCmd::ToggleBurner { station, lit } => {
                    let Some(q_entity) = find_entity_for_queue(station, &index, &queues) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(station),
                        });
                        continue;
                    };
                    if let Ok((_, _, _, Some(mut burner), _)) = queues.get_mut(q_entity) {
                        burner.lit = lit;
                    }
                }
                CraftCmd::LearnRecipe {
                    actor,
                    recipe,
                    lesson_item,
                } => {
                    let Some(a_entity) = find_entity_for_inv(actor, &index, &inventories) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(actor),
                        });
                        continue;
                    };
                    if let Ok((_, _, mut inv, is_dirty, Some(mut knowledge))) =
                        inventories.get_mut(a_entity)
                    {
                        match learn_recipe(
                            actor,
                            recipe,
                            lesson_item,
                            &recipes,
                            &mut knowledge,
                            &mut inv,
                            &mut outcomes,
                        ) {
                            Ok(()) => {
                                if lesson_item.is_some() && !is_dirty {
                                    commands.entity(a_entity).insert(DirtyInventory);
                                    deferred_commands = true;
                                }
                            }
                            Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                        }
                    } else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(actor),
                        });
                    }
                }
            }
        }
    }

    // Advance fuel burners (including idle lit stations) and active jobs across all crafting stations.
    for (_, &station_id, mut queue, burner_opt, mut station_storage_opt) in &mut queues {
        let can_craft = if let Some(mut burner) = burner_opt {
            let storage_inv = station_storage_opt.as_deref_mut().map(|s| &mut s.0);
            let (ok, refueled) = burner.step_tick(storage_inv);
            if let Some((fuel_item, _)) = refueled {
                outcomes.push(SimOutcome::FuelConsumed {
                    station: station_id,
                    item: fuel_item,
                    remaining_ticks: burner.remaining_burn_ticks,
                });
            }
            ok
        } else {
            true
        };
        if !can_craft {
            // Pause without losing `ticks_remaining_in_batch`.
            continue;
        }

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
        let deferred_debit = job.deferred_debit;
        let use_station_storage = job.use_station_storage;

        if let Some(recipe) = recipes.get(recipe_id) {
            let mut delivery_err = None;
            if use_station_storage
                && let Some(st) = station_storage_opt.as_deref_mut()
            {
                if let Err(err) =
                    deliver_batch_to_inventory(&mut st.0, recipe, deferred_debit, &items)
                {
                    delivery_err = Some(err);
                }
            } else if (!recipe.outputs.is_empty() || deferred_debit)
                && let Some(owner_entity) = find_entity_for_inv(owner, &index, &inventories)
                && let Ok((_, _, mut inv, is_dirty, _)) = inventories.get_mut(owner_entity)
            {
                if let Err(err) =
                    deliver_batch_to_inventory(&mut inv, recipe, deferred_debit, &items)
                {
                    delivery_err = Some(err);
                } else if !is_dirty {
                    commands.entity(owner_entity).insert(DirtyInventory);
                    deferred_commands = true;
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
            let xp = recipes.xp_of(recipe_id);
            if xp > 0 {
                outcomes.push(SimOutcome::CraftXpGranted {
                    actor: owner,
                    recipe: recipe_id,
                    xp,
                });
            }

            if completed_batches >= total_batches {
                queue.active = queue.waiting.pop_front();
            } else {
                job.ticks_remaining_in_batch = recipe.duration_ticks.max(1);
            }
        } else {
            queue.active = queue.waiting.pop_front();
        }
    }
    deferred_commands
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
