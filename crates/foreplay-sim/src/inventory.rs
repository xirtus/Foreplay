//! Slot- and weight-bounded ECS inventory with O(1) interned item lookups and `foreplay_rpg::Inventory` bridge.

use bevy_ecs::prelude::{Commands, Component, Entity, Has, Query, Res, ResMut, Resource, With, World};
use foreplay_rpg::inventory::{EquipSlot, Inventory as RpgInventory, ItemStack as RpgItemStack};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::events::{InventoryCmd, SimEventQueue, SimOutcome};
use crate::ids::{ItemId, StableEntityIndex, StableSimId, StringInterner};

/// Default perishable decay duration in a regular bag (`1,000 s` at `120 Hz`).
pub const HYPER_DECAY_BAG_TICKS: u32 = 120_000;

/// Default perishable decay duration in a preserving bin (`4,000 s` at `120 Hz`).
pub const HYPER_DECAY_PRESERVING_TICKS: u32 = 480_000;

/// Quarter-tick rate ratio between bag decay (`+4`/tick) and preserving bin decay (`+1`/tick).
pub const HYPER_PRESERVING_RATE: u32 = 4;

/// Static item definition indexed by [`ItemId`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimItemDef {
    pub id: ItemId,
    pub max_stack: u32,
    pub weight: f64,
    pub equip_slot: Option<EquipSlot>,
}

/// Companion perishable metadata stored on [`SimItemCatalog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerishableDef {
    /// Decay duration in regular bag ticks at `120 Hz` (default `120_000`; normalized limit is `* 4`).
    pub decay_limit_ticks: u32,
    /// Optional byproduct item credited when the front unit expires.
    pub byproduct: Option<ItemId>,
}

impl PerishableDef {
    /// Creates a perishable definition with explicit bag-tick decay limit and optional byproduct.
    #[must_use]
    pub const fn new(decay_limit_ticks: u32, byproduct: Option<ItemId>) -> Self {
        Self {
            decay_limit_ticks,
            byproduct,
        }
    }

    /// Creates a standard Hyper perishable (`120,000` ticks bag / `480,000` ticks preserving bin).
    #[must_use]
    pub const fn default_hyper(byproduct: Option<ItemId>) -> Self {
        Self {
            decay_limit_ticks: HYPER_DECAY_BAG_TICKS,
            byproduct,
        }
    }
}

/// O(1) array-backed item catalog indexed directly by `ItemId.0`.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimItemCatalog {
    defs: Vec<Option<SimItemDef>>,
    #[serde(default)]
    perishables: Vec<Option<PerishableDef>>,
    #[serde(default)]
    container_items: Vec<bool>,
}

impl SimItemCatalog {
    /// Creates an empty item catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an item definition at `def.id`.
    pub fn register(&mut self, def: SimItemDef) {
        let idx = def.id.index();
        if idx >= self.defs.len() {
            self.defs.resize(idx + 1, None);
        }
        self.defs[idx] = Some(def);
    }

    /// Registers perishable decay metadata for `id`.
    pub fn register_perishable(&mut self, id: ItemId, def: PerishableDef) {
        let idx = id.index();
        if idx >= self.perishables.len() {
            self.perishables.resize(idx + 1, None);
        }
        self.perishables[idx] = Some(def);
    }

    /// Looks up perishable metadata for `id` in O(1).
    #[must_use]
    pub fn perishable_of(&self, id: ItemId) -> Option<&PerishableDef> {
        self.perishables.get(id.index()).and_then(Option::as_ref)
    }

    /// Returns `true` if any perishable item has been registered.
    #[must_use]
    pub fn has_perishables(&self) -> bool {
        self.perishables.iter().any(Option::is_some)
    }

    /// Marks or unmarks `id` as a container item (rejected from nested container transfers).
    pub fn mark_container(&mut self, id: ItemId, is_container: bool) {
        let idx = id.index();
        if idx >= self.container_items.len() {
            self.container_items.resize(idx + 1, false);
        }
        self.container_items[idx] = is_container;
    }

    /// Returns `true` if `id` is registered as a container item.
    #[must_use]
    pub fn is_container(&self, id: ItemId) -> bool {
        self.container_items.get(id.index()).copied().unwrap_or(false)
    }

    /// Looks up an item definition in O(1).
    #[must_use]
    pub fn get(&self, id: ItemId) -> Option<&SimItemDef> {
        self.defs.get(id.index()).and_then(Option::as_ref)
    }
}

/// Compact stack of identical interned items.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimItemStack {
    pub item: ItemId,
    pub quantity: u32,
    /// Front-unit perishable clock in scaled quarter-ticks (`+4`/tick bag, `+1`/tick preserving).
    #[serde(default)]
    pub age_ticks: Option<u32>,
    /// Optional per-stack durability counter.
    #[serde(default)]
    pub durability: Option<u32>,
    /// Optional unique item instance identifier.
    #[serde(default)]
    pub instance_id: Option<u64>,
}

impl SimItemStack {
    /// Creates a plain stack with no perishable clock, durability, or instance ID.
    #[must_use]
    pub const fn new(item: ItemId, quantity: u32) -> Self {
        Self {
            item,
            quantity,
            age_ticks: None,
            durability: None,
            instance_id: None,
        }
    }
}

#[inline]
fn merge_older_age(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Marker component inserted whenever an entity's [`SimInventory`] mutates.
///
/// Re-insertion is skipped when the marker is already present to avoid steady-state command and
/// archetype churn. Consumers must `remove::<DirtyInventory>()` on flush rather than relying on
/// `Changed<DirtyInventory>` or `Added<DirtyInventory>` refreshes.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirtyInventory;

/// Drains [`DirtyInventory`] markers from every entity whose inventory mutated since the last
/// flush, returning their [`StableSimId`]s in ascending deterministic order.
pub fn flush_dirty_inventories(world: &mut World) -> Vec<StableSimId> {
    let mut query = world.query_filtered::<(Entity, &StableSimId), With<DirtyInventory>>();
    let mut dirty: Vec<(StableSimId, Entity)> =
        query.iter(world).map(|(entity, &id)| (id, entity)).collect();
    dirty.sort_by_key(|(id, _)| *id);
    let mut flushed = Vec::with_capacity(dirty.len());
    for (id, entity) in dirty {
        world.entity_mut(entity).remove::<DirtyInventory>();
        flushed.push(id);
    }
    flushed
}

/// Deterministic, slot-bounded and weight-bounded ECS inventory component.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimInventory {
    pub max_slots: usize,
    pub max_weight: f64,
    pub slots: Vec<SimItemStack>,
    pub equipped: Vec<(EquipSlot, ItemId)>,
    /// Preserving container (e.g. preserving bin): decays perishables at 1/4th regular bag rate.
    #[serde(default)]
    pub preserving: bool,
    /// Dynamic sizing: grows beyond `max_slots` and compacts empty gaps automatically.
    #[serde(default)]
    pub dynamic_sizing: bool,
    /// Vendor shelf container: exempt from perishable decay.
    #[serde(default)]
    pub is_vendor: bool,
}

impl SimInventory {
    /// Creates an empty inventory with slot and weight limits.
    #[must_use]
    pub fn new(max_slots: usize, max_weight: f64) -> Self {
        Self {
            max_slots,
            max_weight,
            slots: Vec::new(),
            equipped: Vec::new(),
            preserving: false,
            dynamic_sizing: false,
            is_vendor: false,
        }
    }

    /// Computes total carried weight across all stacks.
    #[must_use]
    pub fn current_weight(&self, catalog: &SimItemCatalog) -> f64 {
        self.slots
            .iter()
            .map(|s| {
                let unit = catalog.get(s.item).map_or(0.0, |d| d.weight);
                unit * f64::from(s.quantity)
            })
            .sum()
    }

    /// Returns total quantity of `item` across all slots.
    #[must_use]
    pub fn count(&self, item: ItemId) -> u32 {
        self.slots
            .iter()
            .filter(|s| s.item == item)
            .map(|s| s.quantity)
            .sum()
    }

    /// Returns the equipped item in `slot`, if any.
    #[must_use]
    pub fn equipped_in(&self, slot: EquipSlot) -> Option<ItemId> {
        self.equipped
            .iter()
            .find(|(s, _)| *s == slot)
            .map(|(_, item)| *item)
    }

    /// Checks whether `quantity` of `item` can be added without violating weight or slot limits.
    pub fn can_add(
        &self,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        if quantity == 0 {
            return Ok(());
        }
        let def = catalog.get(item).ok_or(SimError::UnknownItem(item))?;
        let current_w = self.current_weight(catalog);
        let added_w = def.weight * f64::from(quantity);
        if current_w + added_w > self.max_weight + 1e-9 {
            return Err(SimError::WeightExceeded {
                current: current_w,
                added: added_w,
                max: self.max_weight,
            });
        }

        let max_stack = def.max_stack.max(1);
        let mut remaining = quantity;
        for stack in &self.slots {
            if stack.item == item && stack.quantity < max_stack {
                let room = max_stack - stack.quantity;
                remaining = remaining.saturating_sub(room);
                if remaining == 0 {
                    return Ok(());
                }
            }
        }
        let needed_slots = remaining.div_ceil(max_stack) as usize;
        if !self.dynamic_sizing && self.slots.len() + needed_slots > self.max_slots {
            return Err(SimError::InventoryFull {
                max_slots: self.max_slots,
            });
        }
        Ok(())
    }

    /// Atomically adds `quantity` of `item`, respecting `max_stack`, `max_slots` (unless
    /// `dynamic_sizing`), and `max_weight`.
    pub fn add(
        &mut self,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        self.add_with_age(item, quantity, None, catalog)
    }

    /// Atomically adds `quantity` of `item` with an explicit perishable `age_ticks` (retaining
    /// older `max` age when merging into existing stacks).
    pub fn add_with_age(
        &mut self,
        item: ItemId,
        quantity: u32,
        age_ticks: Option<u32>,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        if quantity == 0 {
            return Ok(());
        }
        self.can_add(item, quantity, catalog)?;
        let max_stack = catalog
            .get(item)
            .ok_or(SimError::UnknownItem(item))?
            .max_stack
            .max(1);
        let incoming_age = age_ticks.or_else(|| catalog.perishable_of(item).map(|_| 0));

        let mut remaining = quantity;
        for stack in &mut self.slots {
            if stack.item == item && stack.quantity < max_stack {
                let room = max_stack - stack.quantity;
                let take = room.min(remaining);
                stack.quantity += take;
                stack.age_ticks = merge_older_age(stack.age_ticks, incoming_age);
                remaining -= take;
                if remaining == 0 {
                    break;
                }
            }
        }
        while remaining > 0 {
            let take = max_stack.min(remaining);
            self.slots.push(SimItemStack {
                item,
                quantity: take,
                age_ticks: incoming_age,
                durability: None,
                instance_id: None,
            });
            remaining -= take;
        }
        if self.dynamic_sizing {
            self.slots.retain(|s| s.quantity > 0);
        }
        Ok(())
    }

    /// Atomically removes `quantity` of `item`. Refuses overdraft without mutating state.
    pub fn remove(&mut self, item: ItemId, quantity: u32) -> Result<(), SimError> {
        if quantity == 0 {
            return Ok(());
        }
        let available = self.count(item);
        if available < quantity {
            return Err(SimError::InsufficientItems {
                item,
                needed: quantity,
                available,
            });
        }

        let mut remaining = quantity;
        for stack in self.slots.iter_mut().rev() {
            if stack.item == item {
                let take = stack.quantity.min(remaining);
                stack.quantity -= take;
                remaining -= take;
                if remaining == 0 {
                    break;
                }
            }
        }
        self.slots.retain(|s| s.quantity > 0);
        Ok(())
    }

    /// Splits `split_qty` off slot `slot_index` into a new stack if a free slot is available,
    /// inheriting perishable `age_ticks` and `durability`.
    pub fn split_stack(&mut self, slot_index: usize, split_qty: u32) -> Result<(), SimError> {
        let Some(stack) = self.slots.get(slot_index).copied() else {
            return Err(SimError::InvalidSlotIndex {
                slot_index,
                len: self.slots.len(),
            });
        };
        if split_qty == 0 || split_qty >= stack.quantity {
            return Err(SimError::InvalidSplitQuantity {
                requested: split_qty,
                available: stack.quantity,
            });
        }
        if !self.dynamic_sizing && self.slots.len() >= self.max_slots {
            return Err(SimError::InventoryFull {
                max_slots: self.max_slots,
            });
        }
        self.slots[slot_index].quantity -= split_qty;
        self.slots.push(SimItemStack {
            item: stack.item,
            quantity: split_qty,
            age_ticks: stack.age_ticks,
            durability: stack.durability,
            instance_id: None,
        });
        Ok(())
    }

    /// Merges compatible stack `src` into `dst` up to `max_stack`, retaining the **older (`max`)**
    /// perishable `age_ticks` and compacting away `src` if emptied.
    pub fn merge_stacks(
        &mut self,
        dst: usize,
        src: usize,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        let len = self.slots.len();
        if dst >= len {
            return Err(SimError::InvalidSlotIndex {
                slot_index: dst,
                len,
            });
        }
        if src >= len {
            return Err(SimError::InvalidSlotIndex {
                slot_index: src,
                len,
            });
        }
        if dst == src {
            return Ok(());
        }
        let dst_item = self.slots[dst].item;
        let src_item = self.slots[src].item;
        if dst_item != src_item {
            return Err(SimError::IncompatibleStackMerge { dst_item, src_item });
        }
        let max_stack = catalog
            .get(dst_item)
            .ok_or(SimError::UnknownItem(dst_item))?
            .max_stack
            .max(1);
        let room = max_stack.saturating_sub(self.slots[dst].quantity);
        let moved = room.min(self.slots[src].quantity);
        if moved > 0 {
            let older_age = merge_older_age(self.slots[dst].age_ticks, self.slots[src].age_ticks);
            self.slots[dst].quantity += moved;
            self.slots[dst].age_ticks = older_age;
            self.slots[src].quantity -= moved;
            if self.slots[src].quantity == 0 {
                self.slots.remove(src);
            }
        }
        Ok(())
    }

    /// Atomically transfers `quantity` of `item` from `self` into `target`, rejecting nested
    /// containers and preserving / max-merging perishable `age_ticks`.
    pub fn transfer(
        &mut self,
        target: &mut SimInventory,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        if catalog.is_container(item) {
            return Err(SimError::NestedContainerTransfer { item });
        }
        let available = self.count(item);
        if available < quantity {
            return Err(SimError::InsufficientItems {
                item,
                needed: quantity,
                available,
            });
        }
        if quantity == 0 {
            return Ok(());
        }
        // Compute oldest age among source stacks that will be drained (back-to-front matching remove()).
        let mut remaining = quantity;
        let mut transferred_age: Option<u32> = None;
        for stack in self.slots.iter().rev() {
            if stack.item == item {
                let take = stack.quantity.min(remaining);
                if take > 0 {
                    transferred_age = merge_older_age(transferred_age, stack.age_ticks);
                    remaining -= take;
                    if remaining == 0 {
                        break;
                    }
                }
            }
        }
        target.add_with_age(item, quantity, transferred_age, catalog)?;
        self.remove(item, quantity)?;
        Ok(())
    }

    /// Advances perishable front-unit decay clocks by one tick (`+4` bag / `+1` preserving against
    /// `decay_limit_ticks * 4`). Vendor shelves skip decay. Returns `true` if any stack mutated.
    pub fn step_perishables_for(
        &mut self,
        entity: StableSimId,
        catalog: &SimItemCatalog,
        outcomes: &mut SimEventQueue<SimOutcome>,
    ) -> bool {
        if self.is_vendor || self.slots.is_empty() {
            return false;
        }
        let step_rate = if self.preserving {
            1
        } else {
            HYPER_PRESERVING_RATE
        };
        let mut mutated = false;
        let mut expired: Vec<(ItemId, Option<ItemId>)> = Vec::new();
        for stack in &mut self.slots {
            let Some(perishable) = catalog.perishable_of(stack.item) else {
                continue;
            };
            let limit = perishable
                .decay_limit_ticks
                .saturating_mul(HYPER_PRESERVING_RATE);
            if limit == 0 {
                continue;
            }
            let next_age = stack.age_ticks.unwrap_or(0).saturating_add(step_rate);
            mutated = true;
            if next_age >= limit {
                stack.quantity = stack.quantity.saturating_sub(1);
                stack.age_ticks = if stack.quantity > 0 { Some(0) } else { None };
                expired.push((stack.item, perishable.byproduct));
            } else {
                stack.age_ticks = Some(next_age);
            }
        }
        if !expired.is_empty() {
            self.slots.retain(|s| s.quantity > 0);
            for (item, byproduct) in expired {
                if let Some(byprod) = byproduct {
                    let _ = self.add(byprod, 1, catalog);
                }
                outcomes.push(SimOutcome::ItemExpired {
                    entity,
                    item,
                    byproduct,
                });
            }
        }
        mutated
    }

    /// Atomically equips `item` from inventory into `slot`, returning any previously equipped item to inventory.
    pub fn equip(
        &mut self,
        slot: EquipSlot,
        item: ItemId,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        let def = catalog.get(item).ok_or(SimError::UnknownItem(item))?;
        if def.equip_slot != Some(slot) {
            return Err(SimError::InvalidEquipSlot { item, slot });
        }
        if self.count(item) < 1 {
            return Err(SimError::InsufficientItems {
                item,
                needed: 1,
                available: 0,
            });
        }

        let prev = self.equipped_in(slot);
        self.remove(item, 1)?;
        if let Some(prev_item) = prev
            && let Err(err) = self.add(prev_item, 1, catalog)
        {
            // Roll back removal so equip remains atomic.
            let _ = self.add(item, 1, catalog);
            return Err(err);
        }
        if let Some(entry) = self.equipped.iter_mut().find(|(s, _)| *s == slot) {
            entry.1 = item;
        } else {
            self.equipped.push((slot, item));
            self.equipped.sort_by_key(|(s, _)| *s);
        }
        Ok(())
    }

    /// Atomically unequips `slot` back into inventory.
    pub fn unequip(
        &mut self,
        slot: EquipSlot,
        catalog: &SimItemCatalog,
    ) -> Result<Option<ItemId>, SimError> {
        let Some(pos) = self.equipped.iter().position(|(s, _)| *s == slot) else {
            return Ok(None);
        };
        let item = self.equipped[pos].1;
        self.add(item, 1, catalog)?;
        self.equipped.remove(pos);
        Ok(Some(item))
    }

    /// Converts this interned `SimInventory` into a string-keyed [`foreplay_rpg::Inventory`].
    #[must_use]
    pub fn to_rpg_inventory(&self, interner: &StringInterner) -> RpgInventory {
        let slots = self
            .slots
            .iter()
            .map(|s| RpgItemStack {
                item_id: interner
                    .resolve(s.item.0)
                    .map_or_else(|| format!("item_{}", s.item.0), str::to_owned),
                quantity: s.quantity,
            })
            .collect();
        RpgInventory {
            max_slots: self.max_slots,
            max_weight: self.max_weight,
            slots,
        }
    }

    /// Hydrates a [`SimInventory`] from a [`foreplay_rpg::Inventory`], interning all item IDs.
    #[must_use]
    pub fn from_rpg_inventory(inv: &RpgInventory, interner: &mut StringInterner) -> Self {
        let slots = inv
            .slots
            .iter()
            .map(|s| SimItemStack::new(interner.intern_item(&s.item_id), s.quantity))
            .collect();
        Self {
            max_slots: inv.max_slots,
            max_weight: inv.max_weight,
            slots,
            equipped: Vec::new(),
            preserving: false,
            dynamic_sizing: false,
            is_vendor: false,
        }
    }
}

fn resolve_entity(
    stable: StableSimId,
    index: &StableEntityIndex,
    inventories: &Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) -> Option<Entity> {
    if let Some(entity) = index.get(stable)
        && inventories.contains(entity)
    {
        return Some(entity);
    }
    inventories
        .iter()
        .find(|(_, id, _, _)| **id == stable)
        .map(|(e, _, _, _)| e)
}

/// `SimPhase::Inventory` system draining [`SimEventQueue<InventoryCmd>`].
pub fn process_inventory_commands(
    mut commands: Commands,
    mut queue: ResMut<SimEventQueue<InventoryCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    catalog: Res<SimItemCatalog>,
    index: Res<StableEntityIndex>,
    mut inventories: Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) {
    if queue.is_empty() {
        return;
    }
    for cmd in queue.drain() {
        match cmd {
            InventoryCmd::Add {
                entity,
                item,
                quantity,
            } => {
                let Some(e) = resolve_entity(entity, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(entity),
                    });
                    continue;
                };
                if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e) {
                    match inv.add(item, quantity, &catalog) {
                        Ok(()) => {
                            if !is_dirty {
                                commands.entity(e).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    }
                }
            }
            InventoryCmd::Remove {
                entity,
                item,
                quantity,
            } => {
                let Some(e) = resolve_entity(entity, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(entity),
                    });
                    continue;
                };
                if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e) {
                    match inv.remove(item, quantity) {
                        Ok(()) => {
                            if !is_dirty {
                                commands.entity(e).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    }
                }
            }
            InventoryCmd::SplitStack {
                entity,
                slot_index,
                split_qty,
            } => {
                let Some(e) = resolve_entity(entity, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(entity),
                    });
                    continue;
                };
                if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e) {
                    match inv.split_stack(slot_index, split_qty) {
                        Ok(()) => {
                            if !is_dirty {
                                commands.entity(e).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    }
                }
            }
            InventoryCmd::MergeStacks { entity, dst, src } => {
                let Some(e) = resolve_entity(entity, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(entity),
                    });
                    continue;
                };
                if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e) {
                    match inv.merge_stacks(dst, src, &catalog) {
                        Ok(()) => {
                            if !is_dirty {
                                commands.entity(e).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    }
                }
            }
            InventoryCmd::Transfer {
                from,
                to,
                item,
                quantity,
            } => {
                if from == to {
                    outcomes.push(SimOutcome::InventoryApplied { entity: from });
                    continue;
                }
                let Some(e_from) = resolve_entity(from, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(from),
                    });
                    continue;
                };
                let Some(e_to) = resolve_entity(to, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(to),
                    });
                    continue;
                };
                match inventories.get_many_mut([e_from, e_to]) {
                    Ok([
                        (_, _, mut inv_from, is_dirty_from),
                        (_, _, mut inv_to, is_dirty_to),
                    ]) => match inv_from.transfer(&mut inv_to, item, quantity, &catalog) {
                        Ok(()) => {
                            if !is_dirty_from {
                                commands.entity(e_from).insert(DirtyInventory);
                            }
                            if !is_dirty_to {
                                commands.entity(e_to).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity: to });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    },
                    Err(_) => {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(from),
                        });
                    }
                }
            }
            InventoryCmd::Equip { entity, slot, item } => {
                let Some(e) = resolve_entity(entity, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(entity),
                    });
                    continue;
                };
                if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e) {
                    match inv.equip(slot, item, &catalog) {
                        Ok(()) => {
                            if !is_dirty {
                                commands.entity(e).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    }
                }
            }
            InventoryCmd::Unequip { entity, slot } => {
                let Some(e) = resolve_entity(entity, &index, &inventories) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownEntity(entity),
                    });
                    continue;
                };
                if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e) {
                    match inv.unequip(slot, &catalog) {
                        Ok(_) => {
                            if !is_dirty {
                                commands.entity(e).insert(DirtyInventory);
                            }
                            outcomes.push(SimOutcome::InventoryApplied { entity });
                        }
                        Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                    }
                }
            }
        }
    }
}

/// `SimPhase::Inventory` system advancing perishable front-unit decay clocks deterministically.
pub fn step_perishables(
    mut commands: Commands,
    catalog: Res<SimItemCatalog>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut inventories: Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) {
    if !catalog.has_perishables() {
        return;
    }
    let mut order: Vec<(StableSimId, Entity)> = inventories
        .iter()
        .filter(|(_, _, inv, _)| !inv.is_vendor && !inv.slots.is_empty())
        .map(|(e, &id, _, _)| (id, e))
        .collect();
    order.sort_by_key(|(id, _)| *id);
    for (stable_id, e) in order {
        if let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(e)
            && inv.step_perishables_for(stable_id, &catalog, &mut outcomes)
            && !is_dirty
        {
            commands.entity(e).insert(DirtyInventory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_catalog() -> (StringInterner, SimItemCatalog, ItemId, ItemId, ItemId) {
        let mut interner = StringInterner::new();
        let wood = interner.intern_item("wood_plank");
        let stone = interner.intern_item("stone_block");
        let axe = interner.intern_item("iron_axe");
        let mut catalog = SimItemCatalog::new();
        catalog.register(SimItemDef {
            id: wood,
            max_stack: 10,
            weight: 1.0,
            equip_slot: None,
        });
        catalog.register(SimItemDef {
            id: stone,
            max_stack: 5,
            weight: 4.0,
            equip_slot: None,
        });
        catalog.register(SimItemDef {
            id: axe,
            max_stack: 1,
            weight: 3.0,
            equip_slot: Some(EquipSlot::MainHand),
        });
        (interner, catalog, wood, stone, axe)
    }

    #[test]
    fn weight_and_slot_caps_and_overdraft_refusal() {
        let (_, catalog, wood, stone, _) = test_catalog();
        let mut inv = SimInventory::new(2, 15.0);

        inv.add(wood, 12, &catalog)
            .expect("12 wood fits in 2 slots");
        assert_eq!(inv.slots.len(), 2);
        assert_eq!(inv.count(wood), 12);

        // Exceeds weight cap (12 + 4 > 15) -> atomic refusal
        let err = inv.add(stone, 1, &catalog).unwrap_err();
        assert!(matches!(err, SimError::WeightExceeded { .. }));
        assert_eq!(inv.count(wood), 12);

        // Exceeds slot cap (only 2 slots, both occupied by wood)
        let mut roomy_weight = SimInventory::new(2, 100.0);
        roomy_weight.add(wood, 20, &catalog).unwrap();
        let err = roomy_weight.add(wood, 1, &catalog).unwrap_err();
        assert_eq!(err, SimError::InventoryFull { max_slots: 2 });

        // Overdraft refusal
        let err = inv.remove(wood, 13).unwrap_err();
        assert_eq!(
            err,
            SimError::InsufficientItems {
                item: wood,
                needed: 13,
                available: 12,
            }
        );
        assert_eq!(inv.count(wood), 12);
    }

    #[test]
    fn atomic_chest_to_chest_split_and_transfer() {
        let (_, catalog, wood, _, axe) = test_catalog();
        let mut chest_a = SimInventory::new(4, 50.0);
        let mut chest_b = SimInventory::new(1, 5.0);

        chest_a.add(wood, 10, &catalog).unwrap();
        chest_a.split_stack(0, 4).unwrap();
        assert_eq!(chest_a.slots.len(), 2);
        assert_eq!(chest_a.slots[0].quantity, 6);
        assert_eq!(chest_a.slots[1].quantity, 4);

        // Transfer exceeding chest_b weight cap must fail atomically
        assert!(chest_a.transfer(&mut chest_b, wood, 6, &catalog).is_err());
        assert_eq!(chest_a.count(wood), 10);
        assert_eq!(chest_b.count(wood), 0);

        // Valid transfer succeeds
        chest_a.transfer(&mut chest_b, wood, 5, &catalog).unwrap();
        assert_eq!(chest_a.count(wood), 5);
        assert_eq!(chest_b.count(wood), 5);

        // Equip & unequip
        chest_a.add(axe, 1, &catalog).unwrap();
        chest_a.equip(EquipSlot::MainHand, axe, &catalog).unwrap();
        assert_eq!(chest_a.equipped_in(EquipSlot::MainHand), Some(axe));
        assert_eq!(chest_a.count(axe), 0);
        assert_eq!(
            chest_a.unequip(EquipSlot::MainHand, &catalog).unwrap(),
            Some(axe)
        );
        assert_eq!(chest_a.count(axe), 1);
    }

    #[test]
    fn rpg_inventory_round_trip() {
        let (mut interner, catalog, wood, stone, _) = test_catalog();
        let mut sim_inv = SimInventory::new(8, 100.0);
        sim_inv.add(wood, 15, &catalog).unwrap();
        sim_inv.add(stone, 3, &catalog).unwrap();

        let rpg_inv = sim_inv.to_rpg_inventory(&interner);
        assert_eq!(rpg_inv.count("wood_plank"), 15);
        assert_eq!(rpg_inv.count("stone_block"), 3);

        let hydrated = SimInventory::from_rpg_inventory(&rpg_inv, &mut interner);
        assert_eq!(hydrated.max_slots, sim_inv.max_slots);
        assert_eq!(hydrated.slots, sim_inv.slots);
    }
}
