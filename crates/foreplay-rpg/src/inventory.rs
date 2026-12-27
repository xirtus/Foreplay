use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use foreplay_abilities::{AbilitySystemComponent, EffectContext};
use serde::{Deserialize, Serialize};

use crate::digest::Fnv1a64;
use crate::{ItemCatalog, RpgError};

/// Stack of identical items inside an `Inventory`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemStack {
    pub item_id: String,
    pub quantity: u32,
}

/// Deterministic, slot- and weight-bounded RPG inventory component.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Inventory {
    pub max_slots: usize,
    pub max_weight: f64,
    pub slots: Vec<ItemStack>,
}

impl Inventory {
    pub fn new(max_slots: usize, max_weight: f64) -> Self {
        Self {
            max_slots,
            max_weight,
            slots: Vec::new(),
        }
    }

    /// Computes total carried weight across all stacks.
    ///
    /// Non-finite or negative item weights in the catalog are treated defensively as `0.0`
    /// here so queries remain finite; [`Self::add_item`] explicitly rejects invalid weights.
    pub fn current_weight(&self, catalog: &ItemCatalog) -> f64 {
        self.slots
            .iter()
            .map(|s| {
                let unit = catalog
                    .get(&s.item_id)
                    .map_or(0.0, |d| if d.weight.is_finite() && d.weight >= 0.0 { d.weight } else { 0.0 });
                unit * f64::from(s.quantity)
            })
            .sum()
    }

    /// Returns total quantity of `item_id` across all stacks (saturating on overflow).
    pub fn count(&self, item_id: &str) -> u32 {
        self.slots
            .iter()
            .filter(|s| s.item_id == item_id)
            .fold(0u32, |acc, s| acc.saturating_add(s.quantity))
    }

    /// Computes a deterministic 64-bit FNV-1a digest over inventory capacity and slots.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("Inventory");
        h.write_usize(self.max_slots);
        h.write_f64(self.max_weight);
        h.write_usize(self.slots.len());
        for stack in &self.slots {
            h.write_str(&stack.item_id);
            h.write_u32(stack.quantity);
        }
        h.finish()
    }

    /// Atomically adds `quantity` of `item_id`, respecting `max_stack`, `max_slots`, and `max_weight`.
    pub fn add_item(
        &mut self,
        item_id: &str,
        quantity: u32,
        catalog: &ItemCatalog,
    ) -> Result<(), RpgError> {
        if quantity == 0 {
            return Ok(());
        }
        let def = catalog
            .get(item_id)
            .ok_or_else(|| RpgError::UnknownItem(item_id.to_string()))?;

        let current_w = self.current_weight(catalog);
        if !def.weight.is_finite() || def.weight < 0.0 {
            return Err(RpgError::WeightExceeded {
                current: current_w,
                added: def.weight,
                max: self.max_weight,
            });
        }
        let added_w = def.weight * f64::from(quantity);
        if !self.max_weight.is_finite()
            || self.max_weight < 0.0
            || !current_w.is_finite()
            || !added_w.is_finite()
            || !(current_w + added_w <= self.max_weight + 1e-9)
        {
            return Err(RpgError::WeightExceeded {
                current: current_w,
                added: added_w,
                max: self.max_weight,
            });
        }

        let max_stack = def.max_stack.max(1);
        let mut simulated = self.slots.clone();
        let mut remaining = quantity;

        for stack in &mut simulated {
            if stack.item_id == item_id && stack.quantity < max_stack {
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
            if simulated.len() >= self.max_slots {
                return Err(RpgError::InventoryFull(self.max_slots));
            }
            let take = max_stack.min(remaining);
            simulated.push(ItemStack {
                item_id: item_id.to_string(),
                quantity: take,
            });
            remaining -= take;
        }

        self.slots = simulated;
        Ok(())
    }

    /// Atomically removes `quantity` of `item_id`.
    pub fn remove_item(&mut self, item_id: &str, quantity: u32) -> Result<(), RpgError> {
        if quantity == 0 {
            return Ok(());
        }
        let available = self.count(item_id);
        if available < quantity {
            return Err(RpgError::InsufficientItems {
                item_id: item_id.to_string(),
                needed: quantity,
                available,
            });
        }

        let mut remaining = quantity;
        // Consume from the back so partial trailing stacks drain first.
        for stack in self.slots.iter_mut().rev() {
            if stack.item_id == item_id {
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

    /// Compacts partial stacks and sorts deterministically by `(category, rarity desc, item_id asc)`.
    pub fn sort_deterministic(&mut self, catalog: &ItemCatalog) {
        let mut totals: BTreeMap<String, u32> = BTreeMap::new();
        for s in &self.slots {
            let entry = totals.entry(s.item_id.clone()).or_insert(0);
            *entry = entry.saturating_add(s.quantity);
        }

        let mut keys: Vec<String> = totals.keys().cloned().collect();
        keys.sort_by(|a, b| {
            let da = catalog.get(a);
            let db = catalog.get(b);
            match (da, db) {
                (Some(da), Some(db)) => da
                    .category
                    .cmp(&db.category)
                    .then_with(|| db.rarity.cmp(&da.rarity))
                    .then_with(|| a.cmp(b)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.cmp(b),
            }
        });

        let mut compacted = Vec::new();
        for item_id in keys {
            let mut rem = totals[&item_id];
            let max_stack = catalog.get(&item_id).map_or(1, |d| d.max_stack.max(1));
            while rem > 0 {
                let take = rem.min(max_stack);
                compacted.push(ItemStack {
                    item_id: item_id.clone(),
                    quantity: take,
                });
                rem -= take;
            }
        }
        self.slots = compacted;
    }

    /// Atomically transfers `quantity` of `item_id` from `self` into `target`.
    pub fn transfer(
        &mut self,
        target: &mut Inventory,
        item_id: &str,
        quantity: u32,
        catalog: &ItemCatalog,
    ) -> Result<(), RpgError> {
        let available = self.count(item_id);
        if available < quantity {
            return Err(RpgError::InsufficientItems {
                item_id: item_id.to_string(),
                needed: quantity,
                available,
            });
        }
        target.add_item(item_id, quantity, catalog)?;
        self.remove_item(item_id, quantity)?;
        Ok(())
    }
}

/// Named equipment / quickbar slots (15 Hyper `E_Equipment_Slots`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EquipSlot {
    MainHand,
    OffHand,
    Head,
    Chest,
    Legs,
    Feet,
    Accessory1,
    Accessory2,
    Consumable1,
    Consumable2,
    Hands,
    Necklace,
    Throwable,
    Backpack,
    Ammo,
}

impl EquipSlot {
    /// All 15 canonical equipment slots matching Hyper `E_Equipment_Slots`.
    pub const ALL: [Self; 15] = [
        Self::MainHand,
        Self::OffHand,
        Self::Head,
        Self::Chest,
        Self::Legs,
        Self::Feet,
        Self::Accessory1,
        Self::Accessory2,
        Self::Consumable1,
        Self::Consumable2,
        Self::Hands,
        Self::Necklace,
        Self::Throwable,
        Self::Backpack,
        Self::Ammo,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MainHand => "MainHand",
            Self::OffHand => "OffHand",
            Self::Head => "Head",
            Self::Chest => "Chest",
            Self::Legs => "Legs",
            Self::Feet => "Feet",
            Self::Accessory1 => "Accessory1",
            Self::Accessory2 => "Accessory2",
            Self::Consumable1 => "Consumable1",
            Self::Consumable2 => "Consumable2",
            Self::Hands => "Hands",
            Self::Necklace => "Necklace",
            Self::Throwable => "Throwable",
            Self::Backpack => "Backpack",
            Self::Ammo => "Ammo",
        }
    }

    fn source_key(&self) -> String {
        format!("equipment:{}", self.as_str())
    }
}

/// Equipment component bridging equipped items to `foreplay-abilities` `GameplayEffect`s and slotted abilities.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquipmentSlots {
    pub equipped: BTreeMap<EquipSlot, String>,
}

impl EquipmentSlots {
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all equipped slots.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("EquipmentSlots");
        h.write_usize(self.equipped.len());
        for (slot, item_id) in &self.equipped {
            h.write_str(slot.as_str());
            h.write_str(item_id);
        }
        h.finish()
    }

    /// Atomically equips `item_id` from `inventory` into `slot`, applying its `GameplayEffect`
    /// buffs and slotted ability. If removing `item_id` or returning a previously equipped item
    /// fails (`WeightExceeded`, `InventoryFull`, `UnknownItem`, etc.), `inventory`, `self`, and
    /// `asc` remain completely unchanged.
    pub fn equip(
        &mut self,
        slot: EquipSlot,
        item_id: &str,
        inventory: &mut Inventory,
        asc: &mut AbilitySystemComponent,
        catalog: &ItemCatalog,
    ) -> Result<Option<String>, RpgError> {
        let def = catalog
            .get(item_id)
            .ok_or_else(|| RpgError::UnknownItem(item_id.to_string()))?;

        if def.equip_slot != Some(slot) {
            return Err(RpgError::InvalidEquipSlot {
                item_id: item_id.to_string(),
                slot,
            });
        }

        // Simulate the full inventory swap on a clone before committing any state mutation.
        let mut next_inv = inventory.clone();
        next_inv.remove_item(item_id, 1)?;
        if let Some(prev_id) = self.equipped.get(&slot) {
            next_inv.add_item(prev_id, 1, catalog)?;
        }

        // All fallible inventory checks succeeded; commit atomically.
        *inventory = next_inv;
        let previous = self.equipped.remove(&slot);
        if previous.is_some() {
            asc.remove_effects_by_source(&slot.source_key());
            if let Some(bound_ability) = asc.unbind_slot_ability(slot.as_str()) {
                asc.revoke_ability(&bound_ability);
            }
        }

        let src_key = slot.source_key();
        let ctx = EffectContext {
            source_id: Some(src_key),
            ..EffectContext::default()
        };
        for eff in &def.equip_effects {
            asc.apply_effect_with_context(eff.clone(), &ctx);
        }
        if let Some(ability) = &def.granted_ability {
            let ab_id = ability.id.clone();
            asc.grant_ability(ability.clone());
            asc.bind_slot_ability(slot.as_str(), ab_id);
        }

        self.equipped.insert(slot, item_id.to_string());
        Ok(previous)
    }

    /// Unequips whatever is in `slot`, removing its GAS effects/ability and returning it to `inventory`.
    pub fn unequip(
        &mut self,
        slot: EquipSlot,
        inventory: &mut Inventory,
        asc: &mut AbilitySystemComponent,
        catalog: &ItemCatalog,
    ) -> Result<Option<String>, RpgError> {
        let Some(prev_id) = self.equipped.remove(&slot) else {
            return Ok(None);
        };

        if let Err(err) = inventory.add_item(&prev_id, 1, catalog) {
            self.equipped.insert(slot, prev_id);
            return Err(err);
        }

        asc.remove_effects_by_source(&slot.source_key());
        if let Some(bound_ability) = asc.unbind_slot_ability(slot.as_str()) {
            asc.revoke_ability(&bound_ability);
        }

        Ok(Some(prev_id))
    }
}
