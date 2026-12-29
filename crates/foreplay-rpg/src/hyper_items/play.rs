// SPDX-License-Identifier: MPL-2.0
//! Mirrors data roles of AC_Crafting (Hyper/Crafting/Components/AC_Crafting.uasset)
//! and F_Quest, F_Quest_Stage, F_Quest_Objective in Hyper/Core/QuestManager.
//! Source joins and assumptions are documented in docs/ports/hyper-gamedev-suite/items.md.
//! Offline deterministic rules. All content, categories, slot policies and events come from the host.
use super::{Inventory, Order, Workshop, check, valid_id};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

type Levels = BTreeMap<String, u32>;

#[derive(Debug, Deserialize)]
pub struct Policy {
    pub categories: Vec<String>,
    pub equip: bool,
    pub consume: bool,
    pub sell: bool,
    pub learn: Option<String>,
    pub levels: Levels,
    pub repair_at: Vec<String>,
}

#[derive(Debug, Deserialize, Copy, Clone, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Deliver,
    Interact,
    Collect,
    Craft,
    Action,
    Discover,
    Equip,
}

#[derive(Debug, Deserialize)]
pub struct Objective {
    pub kind: Task,
    pub target: String,
    pub source: Option<String>,
    pub amount: u32,
    pub optional: bool,
    pub marker: bool,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Reward {
    Item {
        id: String,
        amount: u32,
    },
    Xp {
        id: String,
        #[serde(deserialize_with = "xp_amount")]
        amount: f64,
    },
}

// Internally tagged enums buffer numeric literals through deserialize_any.
// With serde_json arbitrary_precision a decimal arrives as a Number token.
fn xp_amount<'de, D: serde::Deserializer<'de>>(de: D) -> Result<f64, D::Error> {
    serde_json::Number::deserialize(de)?
        .as_f64()
        .ok_or_else(|| serde::de::Error::custom("invalid XP amount"))
}

#[test]
fn mounted_decimal_xp_preserves_item_integer_contract() {
    let reward: Reward = serde_json::from_str(r#"{"amount":100.50,"id":"x","kind":"xp"}"#).unwrap();
    assert!(matches!(reward, Reward::Xp { amount: 100.5, .. }));
    assert!(serde_json::from_str::<Reward>(r#"{"amount":1.5,"id":"x","kind":"item"}"#).is_err());
}

#[derive(Debug, Deserialize)]
pub struct Stage {
    pub objectives: Vec<Objective>,
    pub rewards: Vec<Reward>,
    pub ordered_markers: bool,
}

#[derive(Debug, Deserialize)]
pub struct Quest {
    pub stages: Vec<Stage>,
    pub required: Vec<String>,
    pub levels: Levels,
    pub recommended: Levels,
    pub abandon: bool,
}

#[derive(Debug, Deserialize)]
pub struct Play {
    schema: String,
    pub items: BTreeMap<String, Policy>,
    pub quests: BTreeMap<String, Quest>,
    pub benches: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Copy)]
pub enum Quantity {
    One,
    Five,
    Ten,
    All,
    Custom(u32),
}

#[derive(Debug, Clone, Copy)]
pub enum Trade {
    Buy,
    Sell,
}

/// Mirrors AC_CH_Vendor::Calculate Sell Cost Of Single Item. Durability is
/// current/max in the seller's inventory, or 1 for a non-durable good.
#[derive(Debug, Clone, Copy)]
pub struct TradeRate(f64);

impl TradeRate {
    pub const BASE: Self = Self(1.0);

    pub fn new(multiplier: f64, condition: f64, floor: f64) -> Result<Self, String> {
        check(
            (0.0..=1.0).contains(&condition)
                && (0.0..=1.0).contains(&floor)
                && multiplier > 0.0
                && multiplier <= 10000.0,
            "invalid merchant terms",
        )?;
        Ok(Self(multiplier * condition.max(floor)))
    }

    /// Round per item *before* multiplying by order quantity. Zero denotes
    /// a quote the finite-stock checkout refuses, never a free purchase.
    pub fn unit(self, base: u32) -> u32 {
        (f64::from(base) * self.0).round() as u32
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Event<'a> {
    pub kind: Task,
    pub target: &'a str,
    /// Delivery uses the actual bag item ID. Other events carry an optional source tag.
    pub source: Option<&'a str>,
    pub amount: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    pub stage: usize,
    pub counts: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hero {
    pub bag: Inventory,
    pub levels: Levels,
    pub xp: BTreeMap<String, f64>,
    equipped: BTreeMap<u32, String>,
    learned: BTreeSet<String>,
    active: BTreeMap<String, Progress>,
    completed: BTreeSet<String>,
}

fn meets(actual: &Levels, required: &Levels) -> bool {
    required
        .iter()
        .all(|(k, v)| actual.get(k).copied().unwrap_or_default() >= *v)
}

fn take(bag: &mut Inventory, id: &str, n: u32) -> Result<(), String> {
    bag.remove_item(id, n).map_err(|e| e.to_string())
}
fn give(w: &Workshop, bag: &mut Inventory, id: &str, n: u32) -> Result<(), String> {
    bag.add_item(id, n, &w.catalog).map_err(|e| e.to_string())
}
fn credit(hero: &mut Hero, id: &str, amount: f64) -> Result<(), String> {
    let value = hero.xp.entry(id.into()).or_default();
    check((*value + amount).is_finite(), "xp overflow")?;
    *value += amount;
    Ok(())
}

impl Hero {
    pub fn new(bag: Inventory) -> Self {
        Self {
            bag,
            levels: Levels::new(),
            xp: BTreeMap::new(),
            equipped: BTreeMap::new(),
            learned: BTreeSet::new(),
            active: BTreeMap::new(),
            completed: BTreeSet::new(),
        }
    }
    /// Check private progression records before accepting a mounted save.
    /// Caller verifies inventory dimensions, XP tracks and the slot policy.
    pub fn validate_progress(&self, w: &Workshop, p: &Play) -> Result<(), String> {
        for id in self.completed.iter().chain(self.active.keys()) {
            let q = p.quests.get(id).ok_or("unknown saved quest")?;
            check(
                q.required.iter().all(|k| self.completed(k)) && meets(&self.levels, &q.levels),
                "saved prerequisite",
            )?;
            if let Some(v) = self.active.get(id) {
                let stage = q.stages.get(v.stage).ok_or("unknown saved stage")?;
                check(
                    !self.completed(id)
                        && stage.objectives.len() == v.counts.len()
                        && stage
                            .objectives
                            .iter()
                            .zip(&v.counts)
                            .all(|(o, n)| *n <= o.amount.max(1))
                        && stage
                            .objectives
                            .iter()
                            .zip(&v.counts)
                            .any(|(o, n)| !o.optional && *n < o.amount.max(1)),
                    "saved objective counters",
                )?;
            }
        }
        for id in &self.learned {
            let recipe = w.registry.recipes.get(id).ok_or("invalid learned recipe")?;
            check(
                !w.recipes[id].known
                    && p.items
                        .values()
                        .any(|entry| entry.learn.as_ref() == Some(&recipe.output_item_id)),
                "saved lesson",
            )?;
        }
        for id in self.equipped.values() {
            let r = p.items.get(id).ok_or("unknown equipped item")?;
            check(
                r.equip
                    && w.items.get(id).is_some_and(|v| v.equipment)
                    && meets(&self.levels, &r.levels),
                "invalid equipped item",
            )?;
        }
        Ok(())
    }
    pub fn equipped(&self) -> &BTreeMap<u32, String> {
        &self.equipped
    }
    pub fn progress(&self, id: &str) -> Option<&Progress> {
        self.active.get(id)
    }
    pub fn completed(&self, id: &str) -> bool {
        self.completed.contains(id)
    }
    pub fn knows(&self, w: &Workshop, id: &str) -> bool {
        w.registry.recipes.contains_key(id) && (w.recipes[id].known || self.learned.contains(id))
    }
    /// Only spend a lesson when it unlocks a unique, currently unknown recipe.
    pub fn learn(&mut self, w: &Workshop, p: &Play, lesson: &str) -> Result<String, String> {
        let target = p
            .items
            .get(lesson)
            .and_then(|r| r.learn.as_deref())
            .ok_or("no lesson")?;
        let mut matching = w
            .registry
            .recipes
            .iter()
            .filter(|(_, r)| r.output_item_id == target);
        let (id, _) = matching.next().ok_or("missing recipe")?;
        check(
            matching.next().is_none() && !self.knows(w, id),
            "ambiguous or known recipe",
        )?;
        take(&mut self.bag, lesson, 1)?;
        self.learned.insert(id.clone());
        Ok(id.clone())
    }

    /// Compute All against the current bag and the authored per-queue limit.
    /// Fixed counts never silently shrink. Elapsed time is supplied by the world clock.
    pub fn craft(
        &mut self,
        w: &Workshop,
        id: &str,
        q: Quantity,
        station: Option<&str>,
        elapsed: f64,
    ) -> Result<u32, String> {
        let recipe = w.registry.recipes.get(id).ok_or("unresolved recipe")?;
        let batches = match q {
            Quantity::One => 1,
            Quantity::Five => 5,
            Quantity::Ten => 10,
            Quantity::Custom(n) => n,
            Quantity::All => recipe.ingredients.iter().fold(w.recipes[id].queue, |n, i| {
                n.min(self.bag.count(&i.item_id) / i.quantity)
            }),
        };
        let mut candidate = self.clone();
        let xp = w.craft(
            id,
            &mut candidate.bag,
            Order {
                batches,
                station,
                elapsed_seconds: elapsed,
                learned: self.knows(w, id),
            },
        )?;
        for (track, v) in xp {
            credit(&mut candidate, &track, v)?;
        }
        *self = candidate;
        Ok(batches)
    }

    /// Replace a complete loadout. Each physical unit moves between bag and
    /// active slots once. A host can supply any number of category-filtered slots.
    pub fn outfit(
        &mut self,
        w: &Workshop,
        p: &Play,
        slots: &BTreeMap<u32, BTreeSet<String>>,
        desired: &BTreeMap<u32, String>,
    ) -> Result<(), String> {
        let mut bag = self.bag.clone();
        let mut returned = BTreeMap::<&str, u32>::new();
        for id in self.equipped.values() {
            *returned.entry(id).or_default() += 1;
        }
        for (slot, id) in desired {
            let filter = slots.get(slot).ok_or("slot absent")?;
            let r = p.items.get(id).ok_or("item absent")?;
            check(
                r.equip
                    && w.items.get(id).is_some_and(|v| v.equipment)
                    && meets(&self.levels, &r.levels)
                    && (filter.is_empty() || r.categories.iter().any(|c| filter.contains(c))),
                "slot or skill mismatch",
            )?;
            let retained = returned.entry(id).or_default();
            if *retained > 0 {
                *retained -= 1;
            } else {
                take(&mut bag, id, 1)?;
            }
        }
        for (id, n) in returned {
            give(w, &mut bag, id, n)?;
        }
        self.bag = bag;
        self.equipped = desired.clone();
        Ok(())
    }

    pub fn consume(&mut self, w: &Workshop, p: &Play, id: &str) -> Result<(), String> {
        let rule = p.items.get(id).ok_or("unknown item")?;
        check(
            rule.consume && meets(&self.levels, &rule.levels),
            "cannot consume",
        )?;
        let mut bag = self.bag.clone();
        take(&mut bag, id, 1)?;
        for output in &w.items.get(id).ok_or("missing definition")?.consume_outputs {
            give(
                w,
                &mut bag,
                output.id.as_deref().ok_or("unknown byproduct")?,
                output.quantity,
            )?;
        }
        self.bag = bag;
        Ok(())
    }

    /// Trade against finite merchant stock and funds. Both inventories commit together.
    pub fn trade(
        &mut self,
        w: &Workshop,
        p: &Play,
        merchant: &mut Inventory,
        id: &str,
        side: Trade,
        n: u32,
    ) -> Result<(), String> {
        self.trade_at(w, p, merchant, id, (side, n), TradeRate::BASE)
    }

    /// Recalculate the payable amount from verified item data. Quotes never
    /// supply arbitrary currency, stock or totals to the transaction.
    pub fn trade_at(
        &mut self,
        w: &Workshop,
        p: &Play,
        merchant: &mut Inventory,
        id: &str,
        (side, n): (Trade, u32),
        rate: TradeRate,
    ) -> Result<(), String> {
        check(
            n > 0 && n <= 10000 && p.items.get(id).is_some_and(|r| r.sell),
            "not for sale",
        )?;
        let (label, mut buyer, mut seller) = match side {
            Trade::Buy => ("buy", self.bag.clone(), merchant.clone()),
            Trade::Sell => ("sell", merchant.clone(), self.bag.clone()),
        };
        let price = w
            .items
            .get(id)
            .and_then(|v| v.trade.get(label))
            .ok_or("price missing")?;
        let currency = price.id.as_deref().ok_or("currency missing")?;
        check(id != currency, "cannot self-trade")?;
        check((1..=10000).contains(&price.quantity), "invalid base price")?;
        let cost = rate
            .unit(price.quantity)
            .checked_mul(n)
            .ok_or("price overflow")?;
        check(cost > 0, "no payable offer")?;
        take(&mut buyer, currency, cost)?;
        take(&mut seller, id, n)?;
        give(w, &mut buyer, id, n)?;
        give(w, &mut seller, currency, cost)?;
        (self.bag, *merchant) = match side {
            Trade::Buy => (buyer, seller),
            Trade::Sell => (seller, buyer),
        };
        Ok(())
    }
}

impl Play {
    pub fn from_json(w: &Workshop, input: &str) -> Result<Self, String> {
        check(input.len() <= 16 << 20, "overlay too large")?;
        let p: Self = serde_json::from_str(input).map_err(|e| e.to_string())?;
        check(
            p.schema == "foreplay.hyper_play/1"
                && p.items.keys().eq(w.items.keys())
                && !p.quests.is_empty(),
            "overlay mismatch",
        )?;
        for item in p.items.values() {
            check(
                item.learn.as_ref().is_none_or(|k| w.items.contains_key(k))
                    && item
                        .categories
                        .iter()
                        .chain(item.levels.keys())
                        .chain(&item.repair_at)
                        .all(|t| valid_id(t)),
                "bad action references",
            )?;
        }
        for (id, q) in &p.quests {
            check(
                valid_id(id)
                    && !q.stages.is_empty()
                    && q.required.iter().all(|k| p.quests.contains_key(k))
                    && q.levels
                        .keys()
                        .chain(q.recommended.keys())
                        .all(|t| valid_id(t)),
                "invalid quest",
            )?;
            for stage in &q.stages {
                check(
                    stage.objectives.iter().any(|o| !o.optional)
                        && stage.objectives.iter().all(|o| {
                            valid_id(&o.target)
                                && o.source.as_deref().is_none_or(valid_id)
                                && (o.kind != Task::Deliver || o.source.is_some())
                        }),
                    "invalid objective",
                )?;
                for reward in &stage.rewards {
                    match reward {
                        Reward::Item { id, amount } => check(
                            w.items.contains_key(id) && (1..=100000).contains(amount),
                            "unknown reward",
                        )?,
                        Reward::Xp { id, amount } => {
                            check(valid_id(id) && (0.0..=1e9).contains(amount), "bad xp")?
                        }
                    }
                }
            }
        }
        let mut open = BTreeSet::new();
        while open.len() < p.quests.len() {
            let n = open.len();
            for (id, q) in &p.quests {
                if q.required.iter().all(|k| open.contains(k)) {
                    open.insert(id.clone());
                }
            }
            check(open.len() > n, "quest cycle")?;
        }
        Ok(p)
    }

    pub fn start(&self, h: &mut Hero, id: &str) -> Result<(), String> {
        let q = self.quests.get(id).ok_or("unknown quest")?;
        check(
            !h.completed(id) && !h.active.contains_key(id),
            "already accepted",
        )?;
        check(
            meets(&h.levels, &q.levels) && q.required.iter().all(|k| h.completed(k)),
            "prerequisite missing",
        )?;
        h.active.insert(
            id.into(),
            Progress {
                stage: 0,
                counts: vec![0; q.stages[0].objectives.len()],
            },
        );
        Ok(())
    }
    pub fn abandon(&self, h: &mut Hero, id: &str) -> Result<(), String> {
        check(
            self.quests.get(id).is_some_and(|q| q.abandon),
            "cannot abandon",
        )?;
        h.active.remove(id).ok_or("not active")?;
        Ok(())
    }
    /// Process a trusted world event at most once, for the first matching unsatisfied objective.
    /// Delivery transfers physical units. Other task events attest to changes made by the host.
    /// An implicit zero amount means a single event. Marker order does not block progression.
    pub fn event(&self, w: &Workshop, h: &mut Hero, id: &str, e: Event<'_>) -> Result<(), String> {
        let q = self.quests.get(id).ok_or("unknown quest")?;
        let mut pos = h.progress(id).ok_or("not active")?.clone();
        let stage = q.stages.get(pos.stage).ok_or("invalid stage")?;
        check(
            e.amount > 0 && pos.counts.len() == stage.objectives.len(),
            "event shape",
        )?;
        let (i, o) = stage
            .objectives
            .iter()
            .enumerate()
            .find(|(i, o)| {
                o.kind == e.kind
                    && o.target == e.target
                    && pos.counts[*i] < o.amount.max(1)
                    && if e.kind == Task::Deliver {
                        e.source.and_then(|k| w.items.get(k)).is_some_and(|v| {
                            o.source.as_ref().is_some_and(|tag| v.tags.contains(tag))
                        })
                    } else {
                        o.source.as_deref() == e.source
                    }
            })
            .ok_or("event does not match")?;
        let used = e.amount.min(o.amount.max(1) - pos.counts[i]);
        let mut next = h.clone();
        if e.kind == Task::Deliver {
            take(
                &mut next.bag,
                e.source.ok_or("delivery item missing")?,
                used,
            )?;
        }
        pos.counts[i] += used;
        if stage
            .objectives
            .iter()
            .zip(&pos.counts)
            .all(|(o, n)| o.optional || *n >= o.amount.max(1))
        {
            for reward in &stage.rewards {
                match reward {
                    Reward::Item { id, amount } => give(w, &mut next.bag, id, *amount)?,
                    Reward::Xp { id, amount } => credit(&mut next, id, *amount)?,
                }
            }
            pos.stage += 1;
            if let Some(s) = q.stages.get(pos.stage) {
                pos.counts = vec![0; s.objectives.len()];
            } else {
                next.active.remove(id);
                next.completed.insert(id.into());
                *h = next;
                return Ok(());
            }
        }
        next.active.insert(id.into(), pos);
        *h = next;
        Ok(())
    }
}

#[test]
fn vendor_rounds_before_count_and_checks_market_bounds() {
    let rate = TradeRate::new(1.5, 1., 0.05).unwrap();
    assert_eq!(rate.unit(89) * 2, 268);
    assert_eq!(TradeRate::BASE.unit(89), 89);
    assert_eq!(TradeRate::new(0.75, 0., 0.05).unwrap().unit(100), 4);
    assert_eq!(TradeRate::new(0.75, 0.5, 0.05).unwrap().unit(100), 38);
    assert_eq!(TradeRate::new(0.75, 0.01, 0.05).unwrap().unit(1), 0);
    for v in [f64::INFINITY, f64::NAN, -1.0, 1.01] {
        assert!(TradeRate::new(1., v, 0.05).is_err());
        assert!(TradeRate::new(1., 1., v).is_err());
    }
    assert!(TradeRate::new(f64::NAN, 1., 0.05).is_err());
    assert!(TradeRate::new(0., 1., 0.05).is_err());
}
