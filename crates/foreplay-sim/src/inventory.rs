//! Slot- and weight-bounded ECS inventory with O(1) interned item lookups and `foreplay_rpg::Inventory` bridge.

use bevy_ecs::prelude::{Commands, Component, Entity, Has, Query, Res, ResMut, Resource};
use foreplay_rpg::inventory::{EquipSlot, Inventory as RpgInventory, ItemStack as RpgItemStack};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::events::{InventoryCmd, SimEventQueue, SimOutcome};
use crate::ids::{ItemId, StableEntityIndex, StableSimId, StringInterner};

/// Static item definition indexed by [`ItemId`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimItemDef {
    pub id: ItemId,
    pub max_stack: u32,
    pub weight: f64,
    pub equip_slot: Option<EquipSlot>,
}

/// O(1) array-backed item catalog indexed directly by `ItemId.0`.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimItemCatalog {
    defs: Vec<Option<SimItemDef>>,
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
}

/// Marker component inserted whenever an entity's [`SimInventory`] mutates.
///
/// Re-insertion is skipped when the marker is already present to avoid steady-state command and
/// archetype churn. Consumers must `remove::<DirtyInventory>()` on flush rather than relying on
/// `Changed<DirtyInventory>` or `Added<DirtyInventory>` refreshes.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirtyInventory;

/// Deterministic, slot-bounded and weight-bounded ECS inventory component.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimInventory {
    pub max_slots: usize,
    pub max_weight: f64,
    pub slots: Vec<SimItemStack>,
    pub equipped: Vec<(EquipSlot, ItemId)>,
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
        if self.slots.len() + needed_slots > self.max_slots {
            return Err(SimError::InventoryFull {
                max_slots: self.max_slots,
            });
        }
        Ok(())
    }

    /// Atomically adds `quantity` of `item`, respecting `max_stack`, `max_slots`, and `max_weight`.
    pub fn add(
        &mut self,
        item: ItemId,
        quantity: u32,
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

        let mut remaining = quantity;
        for stack in &mut self.slots {
            if stack.item == item && stack.quantity < max_stack {
                let room = max_stack - stack.quantity;
                let take = room.min(remaining);
                stack.quantity += take;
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
            });
            remaining -= take;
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

    /// Splits `split_qty` off slot `slot_index` into a new stack if a free slot is available.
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
        if self.slots.len() >= self.max_slots {
            return Err(SimError::InventoryFull {
                max_slots: self.max_slots,
            });
        }
        self.slots[slot_index].quantity -= split_qty;
        self.slots.push(SimItemStack {
            item: stack.item,
            quantity: split_qty,
        });
        Ok(())
    }

    /// Atomically transfers `quantity` of `item` from `self` into `target`.
    pub fn transfer(
        &mut self,
        target: &mut SimInventory,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
    ) -> Result<(), SimError> {
        let available = self.count(item);
        if available < quantity {
            return Err(SimError::InsufficientItems {
                item,
                needed: quantity,
                available,
            });
        }
        target.add(item, quantity, catalog)?;
        self.remove(item, quantity)?;
        Ok(())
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
            .map(|s| SimItemStack {
                item: interner.intern_item(&s.item_id),
                quantity: s.quantity,
            })
            .collect();
        Self {
            max_slots: inv.max_slots,
            max_weight: inv.max_weight,
            slots,
            equipped: Vec::new(),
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
