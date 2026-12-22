// SPDX-License-Identifier: MPL-2.0
//! Import private, normalized data from scripts/ue_hyper_items.py.
//! Mirrors the data roles of F_Item and F_Crafting_Recipe (Hyper Core
//! Inventory and Crafting Datamodel tables). See docs/ports/hyper-gamedev-suite/items.md.
//! The engine embeds no project data. Host owns recipe knowledge and elapsed time.

pub mod play;

use crate::{
    CraftingRecipe, CraftingRegistry, Inventory, ItemCatalog, ItemCategory, ItemDef, ItemRarity,
    RecipeIngredient,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Deserialize)]
pub struct Amount {
    pub id: Option<String>,
    pub quantity: u32,
}
#[derive(Debug, Deserialize)]
pub struct Item {
    pub stack: u32,
    pub weight: f64,
    pub tags: Vec<String>,
    pub equipment: bool,
    pub consumable: bool,
    pub actions: Vec<String>,
    pub container_slots: Option<u32>,
    pub durable: bool,
    pub decay: Option<f64>,
    pub repairable: bool,
    pub repair: Vec<Amount>,
    pub consume_outputs: Vec<Amount>,
    pub trade: BTreeMap<String, Amount>,
}

#[derive(Debug, Deserialize)]
pub struct Award {
    pub tag: String,
    pub value: f64,
}

#[derive(Debug, Deserialize)]
pub struct Recipe {
    pub tag: String,
    pub known: bool,
    pub seconds: f64,
    pub queue: u32,
    pub inputs: Vec<Amount>,
    pub output: Amount,
    pub stations: Vec<String>,
    pub xp: Vec<Award>,
}

#[derive(Debug, Deserialize)]
pub struct Stock {
    pub item: String,
    #[serde(rename = "MinimalAmounttorestock")]
    pub min: u32,
    #[serde(rename = "MaximumAmounttorestock")]
    pub max: u32,
    #[serde(rename = "MaximumStock")]
    pub capacity: u32,
    #[serde(rename = "Chanceofspawinginvendorinventory")]
    pub probability: f64,
}

#[derive(Debug, Deserialize)]
pub struct Workshop {
    schema: String,
    pub items: BTreeMap<String, Item>,
    pub recipes: BTreeMap<String, Recipe>,
    pub building: BTreeMap<String, Vec<Amount>>,
    pub vendor: BTreeMap<String, Vec<Stock>>,
    pub loot: BTreeMap<String, Vec<Stock>>,
    #[serde(skip)]
    pub catalog: ItemCatalog,
    #[serde(skip)]
    registry: CraftingRegistry,
}

#[derive(Debug, Clone, Copy)]
pub struct Order<'a> {
    pub learned: bool,
    pub station: Option<&'a str>,
    pub batches: u32,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Default, Serialize, PartialEq)]
pub struct Verification {
    pub items: usize,
    pub equipment: usize,
    pub stack_splits: usize,
    pub recipes: usize,
    pub crafted: usize,
    pub output_units: u32,
    pub consumed_units: u32,
    pub missing_output: usize,
    pub empty_or_zero_yield: usize,
    pub insufficient_checks: usize,
    pub xp: f64,
    pub stock_lines: usize,
    pub building_lines: usize,
    pub repair_lines: usize,
    pub trade_prices: usize,
}

fn check(valid: bool, msg: &str) -> Result<(), String> {
    if valid { Ok(()) } else { Err(msg.into()) }
}
fn valid_id(s: &str) -> bool {
    s.len() == 24 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

impl Workshop {
    pub fn from_json(input: &str) -> Result<Self, String> {
        check(input.len() <= 16 << 20, "catalog too large")?;
        let mut w: Self = serde_json::from_str(input).map_err(|e| e.to_string())?;
        check(
            w.schema == "foreplay.hyper_items/1" && !w.items.is_empty() && !w.recipes.is_empty(),
            "invalid or empty workshop",
        )?;
        for (id, item) in &w.items {
            check(
                valid_id(id)
                    && (1..=100000).contains(&item.stack)
                    && (0.0..=1e6).contains(&item.weight),
                "invalid item",
            )?;
            w.catalog.register(ItemDef {
                id: id.clone(),
                name: id.clone(),
                max_stack: item.stack,
                weight: item.weight,
                category: if item.consumable {
                    ItemCategory::Consumable
                } else {
                    ItemCategory::Material
                },
                rarity: ItemRarity::Common,
                equip_slot: None,
                equip_effects: vec![],
                granted_ability: None,
            });
        }
        let linked = |line: &Amount| {
            line.id.as_ref().is_some_and(|id| w.items.contains_key(id))
                && (1..=10000).contains(&line.quantity)
        };
        for item in w.items.values() {
            check(
                item.repair
                    .iter()
                    .chain(&item.consume_outputs)
                    .chain(item.trade.values())
                    .all(linked),
                "invalid item reference",
            )?;
        }
        check(
            w.building.values().flatten().all(linked),
            "invalid building input",
        )?;
        for s in w.vendor.values().chain(w.loot.values()).flatten() {
            check(
                w.items.contains_key(&s.item)
                    && s.min <= s.max
                    && s.max <= s.capacity
                    && (0.0..=1.).contains(&s.probability),
                "invalid restock rule",
            )?;
        }
        for (id, r) in &w.recipes {
            check(
                valid_id(id)
                    && r.seconds.is_finite()
                    && r.seconds > 0.
                    && r.seconds <= 86400.
                    && (1..=100).contains(&r.queue)
                    && r.inputs.len() <= 64
                    && r.stations.iter().all(|tag| valid_id(tag))
                    && r.xp
                        .iter()
                        .all(|a| valid_id(&a.tag) && (0.0..=1e9).contains(&a.value)),
                "invalid recipe metadata",
            )?;
            check(r.inputs.iter().all(linked), "unknown ingredient")?;
            let Some(out) = &r.output.id else { continue };
            check(w.items.contains_key(out), "unknown output")?;
            if r.inputs.is_empty() || r.output.quantity == 0 {
                continue;
            }
            check(linked(&r.output), "invalid output amount")?;
            let mut merged = BTreeMap::<String, u32>::new();
            for i in &r.inputs {
                *merged
                    .entry(i.id.clone().ok_or("missing ingredient")?)
                    .or_default() += i.quantity;
            }
            w.registry.register(CraftingRecipe {
                id: id.clone(),
                output_item_id: out.clone(),
                output_quantity: r.output.quantity,
                ingredients: merged
                    .into_iter()
                    .map(|(item_id, quantity)| RecipeIngredient { item_id, quantity })
                    .collect(),
                required_tags: Default::default(),
            });
        }
        Ok(w)
    }

    /// Apply a completed queue atomically. Return XP by track only after all
    /// batches fit. An empty station list is treated as portable.
    pub fn craft(
        &self,
        id: &str,
        bag: &mut Inventory,
        order: Order<'_>,
    ) -> Result<BTreeMap<String, f64>, String> {
        let r = self.recipes.get(id).ok_or("unknown recipe")?;
        check(self.registry.recipes.contains_key(id), "unresolved recipe")?;
        check(r.known || order.learned, "recipe not learned")?;
        check(
            r.stations.is_empty()
                || order
                    .station
                    .is_some_and(|s| r.stations.iter().any(|v| v == s)),
            "wrong station",
        )?;
        check(order.batches > 0 && order.batches <= r.queue, "queue limit")?;
        check(
            order.elapsed_seconds.is_finite()
                && order.elapsed_seconds >= r.seconds * f64::from(order.batches),
            "unfinished order",
        )?;
        let mut candidate = bag.clone();
        for _ in 0..order.batches {
            self.registry
                .craft(id, &mut candidate, &Default::default(), &self.catalog)
                .map_err(|e| e.to_string())?;
        }
        let mut xp = BTreeMap::<String, f64>::new();
        for reward in &r.xp {
            *xp.entry(reward.tag.clone()).or_default() += reward.value * f64::from(order.batches);
        }
        *bag = candidate;
        Ok(xp)
    }

    /// Exercise every item and every resolvable recipe with one isolated bag
    /// per case. A failed operation must leave the previous inventory intact.
    pub fn verify_all(&self) -> Result<Verification, String> {
        let mut report = Verification {
            items: self.items.len(),
            recipes: self.recipes.len(),
            stock_lines: self
                .vendor
                .values()
                .chain(self.loot.values())
                .map(Vec::len)
                .sum(),
            building_lines: self.building.values().map(Vec::len).sum(),
            ..Default::default()
        };
        for (id, item) in &self.items {
            let mut bag = Inventory::new(2, 1e12);
            bag.add_item(id, item.stack + 1, &self.catalog)
                .map_err(|e| e.to_string())?;
            check(
                bag.slots.len() == 2
                    && bag.slots[0].quantity == item.stack
                    && bag.slots[1].quantity == 1,
                "bad stack split",
            )?;
            report.stack_splits += 1;
            report.equipment += usize::from(item.equipment);
            report.repair_lines += item.repair.len();
            report.trade_prices += item.trade.len();
            let before = bag.clone();
            check(
                bag.add_item(id, item.stack, &self.catalog).is_err() && bag == before,
                "capacity rollback",
            )?;
        }
        for (id, r) in &self.recipes {
            let mut bag = Inventory::new(8192, 1e12);
            let order = Order {
                learned: true,
                station: r.stations.first().map(String::as_str),
                batches: 1,
                elapsed_seconds: r.seconds,
            };
            let before = bag.clone();
            check(
                self.craft(id, &mut bag, order).is_err() && bag == before,
                "empty input accepted",
            )?;
            if r.output.id.is_none() {
                report.missing_output += 1;
                continue;
            }
            if !self.registry.recipes.contains_key(id) {
                report.empty_or_zero_yield += 1;
                continue;
            }
            report.insufficient_checks += 1;
            let raw = &self.registry.recipes[id];
            for i in &raw.ingredients {
                bag.add_item(&i.item_id, i.quantity, &self.catalog)
                    .map_err(|e| e.to_string())?;
                report.consumed_units = report
                    .consumed_units
                    .checked_add(i.quantity)
                    .ok_or("quantity overflow")?;
            }
            let before = bag.clone();
            check(
                self.craft(
                    id,
                    &mut bag,
                    Order {
                        elapsed_seconds: 0.,
                        ..order
                    },
                )
                .is_err()
                    && bag == before,
                "early craft",
            )?;
            if !r.known {
                check(
                    self.craft(
                        id,
                        &mut bag,
                        Order {
                            learned: false,
                            ..order
                        },
                    )
                    .is_err()
                        && bag == before,
                    "unknown recipe accepted",
                )?;
            }
            if !r.stations.is_empty() {
                check(
                    self.craft(
                        id,
                        &mut bag,
                        Order {
                            station: None,
                            ..order
                        },
                    )
                    .is_err()
                        && bag == before,
                    "station bypass",
                )?;
            }
            let xp = self.craft(id, &mut bag, order)?;
            report.xp += xp.values().sum::<f64>();
            check(
                bag.count(&raw.output_item_id) == raw.output_quantity
                    && bag.slots.iter().all(|s| s.item_id == raw.output_item_id),
                "incorrect output",
            )?;
            report.output_units = report
                .output_units
                .checked_add(raw.output_quantity)
                .ok_or("output overflow")?;
            report.crafted += 1;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    const A: &str = "111111111111111111111111";
    const B: &str = "222222222222222222222222";
    const TAG: &str = "bbbbbbbbbbbbbbbbbbbbbbbb";

    fn sample() -> serde_json::Value {
        let item = json!({"stack":5,"weight":0.5,"tags":[TAG],"equipment":false,"consumable":false,
            "actions":[],"durable":false,"repairable":false,"repair":[],"consume_outputs":[],"trade":{}});
        json!({"schema":"foreplay.hyper_items/1","items":{(A):item,(B):item},
            "recipes":{(B):{"tag":TAG,"known":false,"seconds":3.5,"queue":2,
                "inputs":[{"id":A,"quantity":1},{"id":A,"quantity":2}],
                "output":{"id":B,"quantity":2},"stations":[TAG],"xp":[{"tag":TAG,"value":1.5}]}},
            "building":{},"loot":{},"vendor":{}})
    }

    #[test]
    fn queue_failure_preserves_spent_inputs_and_xp() {
        let w = Workshop::from_json(&sample().to_string()).unwrap();
        let mut bag = Inventory::new(2, 8.);
        bag.add_item(A, 5, &w.catalog).unwrap();
        let initial = bag.clone();
        let order = Order {
            learned: true,
            station: Some(TAG),
            batches: 2,
            elapsed_seconds: 7.,
        };
        assert!(w.craft(B, &mut bag, order).is_err());
        assert_eq!(bag, initial);
        bag.add_item(A, 1, &w.catalog).unwrap();
        let full = bag.clone();
        for invalid in [
            Order {
                elapsed_seconds: 6.99,
                ..order
            },
            Order {
                batches: 3,
                ..order
            },
            Order {
                learned: false,
                ..order
            },
            Order {
                station: None,
                ..order
            },
        ] {
            assert!(w.craft(B, &mut bag, invalid).is_err());
            assert_eq!(bag, full);
        }
        let xp = w.craft(B, &mut bag, order).unwrap();
        assert_eq!((bag.count(A), bag.count(B), xp[TAG]), (0, 4, 3.));
    }

    #[test]
    fn invalid_items_are_errors_and_missing_output_is_quarantined() {
        let mut v = sample();
        v["items"][A]["weight"] = json!(-1);
        assert!(Workshop::from_json(&v.to_string()).is_err());
        let mut v = sample();
        v["recipes"][B]["output"]["id"] = serde_json::Value::Null;
        let w = Workshop::from_json(&v.to_string()).unwrap();
        let report = w.verify_all().unwrap();
        assert_eq!((report.missing_output, report.crafted), (1, 0));
    }

    fn policy() -> serde_json::Value {
        let item = json!({"categories":[TAG],"equip":true,"consume":true,"sell":true,
            "levels":{},"repair_at":[]});
        json!({"schema":"foreplay.hyper_play/1","items":{(A):item,(B):item},
            "benches":{},"quests":{(TAG):{"required":[],"levels":{},"recommended":{},
            "abandon":true,"stages":[{"ordered_markers":false,
            "objectives":[{"kind":"deliver","source":TAG,"target":TAG,"amount":2,"optional":false,"marker":true}],
            "rewards":[{"kind":"xp","id":TAG,"amount":5.0},{"kind":"item","id":B,"amount":6}]}]}}})
    }

    #[test]
    fn delivery_and_rewards_are_atomic_on_capacity_failure() {
        use play::{Event, Hero, Play, Task};
        let w = Workshop::from_json(&sample().to_string()).unwrap();
        let mut v = policy();
        v["quests"][TAG]["required"] = json!([TAG]);
        assert!(Play::from_json(&w, &v.to_string()).is_err());
        let p = Play::from_json(&w, &policy().to_string()).unwrap();
        let mut h = Hero::new(Inventory::new(1, 100.));
        h.bag.add_item(A, 2, &w.catalog).unwrap();
        p.start(&mut h, TAG).unwrap();
        let e = Event {
            kind: Task::Deliver,
            source: Some(A),
            target: TAG,
            amount: 1,
        };
        p.event(&w, &mut h, TAG, e).unwrap();
        let before = h.clone();
        assert!(p.event(&w, &mut h, TAG, e).is_err());
        assert_eq!(h, before);
        h.bag.max_slots = 2;
        p.event(&w, &mut h, TAG, e).unwrap();
        assert_eq!((h.bag.count(A), h.bag.count(B), h.xp[TAG]), (0, 6, 5.));
        let after = h.clone();
        assert!(p.event(&w, &mut h, TAG, e).is_err());
        assert_eq!(h, after);
    }

    #[test]
    fn full_buyer_and_wrong_category_preserve_both_inventories() {
        use play::{Hero, Play, Trade};
        let mut v = sample();
        v["items"][B]["equipment"] = json!(true);
        v["items"][B]["trade"] = json!({"buy":{"id":A,"quantity":2}});
        let w = Workshop::from_json(&v.to_string()).unwrap();
        let p = Play::from_json(&w, &policy().to_string()).unwrap();
        let mut h = Hero::new(Inventory::new(1, 100.));
        h.bag.add_item(A, 3, &w.catalog).unwrap();
        let mut m = Inventory::new(2, 100.);
        m.add_item(B, 1, &w.catalog).unwrap();
        let before = (h.clone(), m.clone());
        assert!(h.trade(&w, &p, &mut m, B, Trade::Buy, 1).is_err());
        assert_eq!((&h, &m), (&before.0, &before.1));
        h.bag.max_slots = 2;
        h.trade(&w, &p, &mut m, B, Trade::Buy, 1).unwrap();
        assert_eq!((h.bag.count(A), h.bag.count(B), m.count(A)), (1, 1, 2));
        let slots = BTreeMap::from([(99, [A.to_string()].into())]);
        assert!(
            h.outfit(&w, &p, &slots, &BTreeMap::from([(99, B.to_string())]))
                .is_err()
        );
        assert_eq!(h.bag.count(B), 1);
    }
}
