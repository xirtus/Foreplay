//! Typed FIFO event queues, simulation commands, and per-tick outcomes.

use bevy_ecs::prelude::Resource;
use bevy_math::Vec3;
use foreplay_rpg::building_survival::{BuildMaterial, BuildPieceKind, CardinalDir, SnapSlot};
use foreplay_rpg::inventory::EquipSlot;
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::ids::{BlueprintId, EffectId, ItemId, MeterId, RecipeId, StableSimId, StatId};
use crate::modifiers::StatModifier;

/// Deterministic FIFO event queue resource drained once per simulation tick.
#[derive(Resource, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimEventQueue<T> {
    events: Vec<T>,
}

impl<T> Default for SimEventQueue<T> {
    fn default() -> Self {
        Self { events: Vec::new() }
    }
}

impl<T> SimEventQueue<T> {
    /// Creates an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an event to the back of the FIFO queue.
    pub fn push(&mut self, event: T) {
        self.events.push(event);
    }

    /// Extends the queue with an iterator of events in order.
    pub fn extend(&mut self, iter: impl IntoIterator<Item = T>) {
        self.events.extend(iter);
    }

    /// Drains all queued events in FIFO order.
    pub fn drain(&mut self) -> std::vec::Drain<'_, T> {
        self.events.drain(..)
    }

    /// Returns a read-only slice of queued events.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.events
    }

    /// Returns the number of queued events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` if the queue is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Clears all queued events without releasing capacity.
    pub fn clear(&mut self) {
        self.events.clear();
    }
}

/// Deterministic command targeting [`crate::inventory::SimInventory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InventoryCmd {
    /// Add `quantity` of `item` to `entity`'s inventory.
    Add {
        entity: StableSimId,
        item: ItemId,
        quantity: u32,
    },
    /// Remove `quantity` of `item` from `entity`'s inventory.
    Remove {
        entity: StableSimId,
        item: ItemId,
        quantity: u32,
    },
    /// Atomically transfer `quantity` of `item` from `from` to `to`.
    Transfer {
        from: StableSimId,
        to: StableSimId,
        item: ItemId,
        quantity: u32,
    },
    /// Split `split_qty` off slot `slot_index` into a new stack within `entity`'s inventory.
    SplitStack {
        entity: StableSimId,
        slot_index: usize,
        split_qty: u32,
    },
    /// Merge compatible stack at `src` into `dst` within `entity`'s inventory, retaining older age.
    MergeStacks {
        entity: StableSimId,
        dst: usize,
        src: usize,
    },
    /// Equip `item` from `entity`'s inventory into `slot`.
    Equip {
        entity: StableSimId,
        slot: EquipSlot,
        item: ItemId,
    },
    /// Unequip `slot` on `entity` back into inventory.
    Unequip {
        entity: StableSimId,
        slot: EquipSlot,
    },
}

/// Deterministic command targeting [`crate::crafting::CraftingQueue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CraftCmd {
    /// Enqueue `batches` of `recipe` on `station`, reserving upfront inputs from `actor`.
    Enqueue {
        station: StableSimId,
        actor: StableSimId,
        recipe: RecipeId,
        batches: u32,
    },
    /// Enqueue `batches` of `recipe` on `station` with deferred input debit (validated now, debited at batch delivery).
    EnqueueDeferred {
        station: StableSimId,
        actor: StableSimId,
        recipe: RecipeId,
        batches: u32,
    },
    /// Cancel `job_id` on `station`, refunding unfinished batches to `actor`.
    Cancel {
        station: StableSimId,
        actor: StableSimId,
        job_id: u64,
    },
    /// Toggle a station's [`crate::crafting::FuelBurner`] lit state.
    ToggleBurner { station: StableSimId, lit: bool },
    /// Unlock `recipe` in `actor`'s [`crate::crafting::RecipeKnowledge`], optionally consuming `lesson_item`.
    LearnRecipe {
        actor: StableSimId,
        recipe: RecipeId,
        lesson_item: Option<ItemId>,
    },
}

/// Deterministic command targeting [`crate::vitals::SurvivalMeters`] and [`crate::vitals::ActiveStateEffects`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum VitalsCmd {
    /// Adjust `meter` by `delta` (clamped to `[min, max]`).
    ModifyMeter {
        entity: StableSimId,
        meter: MeterId,
        delta: f64,
    },
    /// Enable or disable periodic tick updates for `meter` via the disabled bitmask.
    SetMeterEnabled {
        entity: StableSimId,
        meter: MeterId,
        enabled: bool,
    },
    /// Apply `effect` to `entity` (cancelling conflicting effects).
    ApplyEffect {
        entity: StableSimId,
        effect: EffectId,
    },
    /// Explicitly remove `effect` from `entity`.
    RemoveEffect {
        entity: StableSimId,
        effect: EffectId,
    },
    /// Drink water: restore `hydration_gain` on `meter` and roll `dirty_chance` via `SimRng` for `dirty_effect`.
    DrinkWater {
        entity: StableSimId,
        meter: MeterId,
        hydration_gain: f64,
        dirty_chance: f64,
        dirty_effect: EffectId,
    },
    /// Apply `amount` damage to `entity`'s [`crate::vitals::ActorHealth`] (rejecting non-finite values).
    DamageActorHealth { entity: StableSimId, amount: f32 },
}

/// Deterministic command targeting [`crate::modifiers::StatModifierStack`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ModifierCmd {
    /// Set the base value of `stat` on `entity`.
    SetBase {
        entity: StableSimId,
        stat: StatId,
        base: f64,
    },
    /// Add a modifier to `entity`'s stack.
    AddModifier {
        entity: StableSimId,
        modifier: StatModifier,
    },
    /// Remove all modifiers matching `source_id` on `entity`.
    RemoveSource { entity: StableSimId, source_id: u64 },
    /// Clear all modifiers on `entity` while retaining base values.
    ClearModifiers { entity: StableSimId },
}

mod vec3_serde {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec3, D::Error> {
        let [x, y, z] = <[f32; 3]>::deserialize(deserializer)?;
        Ok(Vec3::new(x, y, z))
    }
}

/// Deterministic command targeting the headless building snap solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BuildCmd {
    /// Validate slope/overlap/support and place a modular building piece.
    Place {
        actor: StableSimId,
        blueprint: BlueprintId,
        kind: BuildPieceKind,
        material: BuildMaterial,
        slot: SnapSlot,
        facing: CardinalDir,
        is_grounded: bool,
        #[serde(with = "vec3_serde")]
        world_pos: Vec3,
    },
    /// Rotate an existing piece 90 degrees clockwise or counter-clockwise.
    Rotate { piece_id: u64, clockwise: bool },
    /// Dismantle `piece_id`, cascade-collapsing unsupported pieces and reclaiming salvage to `actor`.
    Dismantle { actor: StableSimId, piece_id: u64 },
}

/// Structured outcome emitted by simulation systems during a tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SimOutcome {
    /// An inventory command succeeded.
    InventoryApplied { entity: StableSimId },
    /// A perishable stack's front unit expired, optionally crediting `byproduct`.
    ItemExpired {
        entity: StableSimId,
        item: ItemId,
        byproduct: Option<ItemId>,
    },
    /// A crafting job was enqueued.
    CraftEnqueued {
        station: StableSimId,
        job_id: u64,
        recipe: RecipeId,
        batches: u32,
    },
    /// One crafting batch completed and delivered outputs.
    CraftBatchCompleted {
        station: StableSimId,
        job_id: u64,
        recipe: RecipeId,
        completed_batches: u32,
        total_batches: u32,
    },
    /// Crafting XP was granted to `actor` upon batch delivery.
    CraftXpGranted {
        actor: StableSimId,
        recipe: RecipeId,
        xp: u32,
    },
    /// A crafting station consumed a fuel unit to refill its burner.
    FuelConsumed {
        station: StableSimId,
        item: ItemId,
        remaining_ticks: u32,
    },
    /// A recipe was unlocked in `actor`'s [`crate::crafting::RecipeKnowledge`].
    RecipeUnlocked {
        actor: StableSimId,
        recipe: RecipeId,
    },
    /// A crafting job was cancelled with `refunded_batches` refunded.
    CraftCancelled {
        station: StableSimId,
        job_id: u64,
        refunded_batches: u32,
    },
    /// A survival meter crossed its low or high threshold edge.
    MeterThresholdCrossed {
        entity: StableSimId,
        meter: MeterId,
        crossed_low: bool,
        value: f64,
    },
    /// A survival state effect was applied (directly, via dirty drink, or as a successor).
    EffectApplied {
        entity: StableSimId,
        effect: EffectId,
    },
    /// A survival state effect expired.
    EffectExpired {
        entity: StableSimId,
        effect: EffectId,
    },
    /// An entity's [`crate::vitals::ActorHealth`] crossed down to zero.
    HealthZero { entity: StableSimId },
    /// A building piece was placed.
    StructurePlaced {
        piece_id: u64,
        entity: StableSimId,
        slot: SnapSlot,
        facing: CardinalDir,
    },
    /// A building piece was rotated.
    StructureRotated { piece_id: u64, facing: CardinalDir },
    /// A building piece was dismantled (with total collapsed count).
    StructureDismantled {
        piece_id: u64,
        collapsed_count: usize,
    },
    /// A command was rejected with a deterministic [`SimError`].
    CommandRejected { error: SimError },
}
