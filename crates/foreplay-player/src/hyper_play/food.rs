// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_Inventory::Calculate Durability Values and Item Decayed.
//! Native deterministic cadence is the midpoint of Decay Timer's 0.9–1.1 s.
//! One logical stack per owner and item, one unit expires at a time. A split
//! carries the source age and a merge keeps the older age. Only carried food
//! and opened stores age, not uncollected world placements or vendor shelves.
use super::*;

const VERSION: u8 = 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    version: u8,
    ticks: u32,
    preserved_rate: u32,
    items: BTreeMap<String, Option<String>>,
}

#[derive(Clone, Debug, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    store: Option<NodeId>,
    id: String,
    elapsed: u32,
}

#[derive(Clone, Debug, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    version: u8,
    source: u64,
    clocks: Vec<Clock>,
}

#[derive(Default, Debug)]
pub(super) struct Food {
    source: u64,
    /// Quarter-ticks prevent repeated transfers from rounding ages down.
    limit: u32,
    normal: u32,
    rules: BTreeMap<String, Option<String>>,
    clocks: Vec<Clock>,
    pub(super) suspended: bool,
}
impl Food {
    pub(super) fn load(root: &Path, properties: &str, book: &Workshop) -> Result<Self, String> {
        match root.join("food-aging.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "food-aging.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.version != VERSION
            || f.ticks != 120000
            || f.preserved_rate != 4
            || f.property_sha256 != properties
            || f.items.len() != 39
            || f.items.values().flatten().count() != 6
            || f.items.iter().any(|(id, product)| {
                !book.items.contains_key(id)
                    || product
                        .as_ref()
                        .is_some_and(|k| k == id || !matches!(f.items.get(k), Some(None)))
            })
        {
            return Err("Invalid inventory aging rules".into());
        }
        Ok(Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            limit: f.ticks * f.preserved_rate,
            normal: f.preserved_rate,
            rules: f.items,
            ..Self::default()
        })
    }
    /// Fraction of full durability, without the inventory badge's rounding.
    pub(super) fn carried_condition(&self, id: &str) -> f64 {
        self.clocks
            .iter()
            .find(|c| c.store.is_none() && c.id == id)
            .map_or(1.0, |c| {
                f64::from(self.limit - c.elapsed) / f64::from(self.limit)
            })
    }

    pub(super) fn stored_age(&self, owner: NodeId, id: &str) -> u32 {
        self.clocks
            .iter()
            .find(|c| c.store == Some(owner) && c.id == id)
            .map_or(0, |c| c.elapsed)
    }
    pub(super) fn valid_held_age(&self, id: &str, elapsed: u32) -> bool {
        elapsed == 0 || self.rules.contains_key(id) && elapsed < self.limit
    }
    pub(super) fn prune_bag(&mut self, bag: &Inventory) {
        self.clocks
            .retain(|c| c.store.is_some() || bag.count(&c.id) > 0);
    }
    pub(super) fn prune_store(&mut self, owner: NodeId, bag: &Inventory) {
        self.clocks
            .retain(|c| c.store != Some(owner) || bag.count(&c.id) > 0);
    }
    pub(super) fn enroll(&mut self, owner: Option<NodeId>, id: &str, elapsed: u32) {
        if self.suspended || !self.rules.contains_key(id) {
            return;
        }
        if let Some(c) = self
            .clocks
            .iter_mut()
            .find(|c| c.store == owner && c.id == id)
        {
            c.elapsed = c.elapsed.max(elapsed);
        } else {
            self.clocks.push(Clock {
                store: owner,
                id: id.into(),
                elapsed,
            });
        }
    }
    pub(super) fn watch(&mut self, owner: Option<NodeId>, bag: &Inventory) {
        if self.suspended || self.rules.is_empty() {
            return;
        }
        for slot in &bag.slots {
            self.enroll(owner, &slot.item_id, 0);
        }
    }
    pub(super) fn transfer(&mut self, id: &str, node: NodeId, deposit: bool, from_empty: bool) {
        if self.suspended || !self.rules.contains_key(id) {
            return;
        }
        let (from, to) = if deposit {
            (None, Some(node))
        } else {
            (Some(node), None)
        };
        let elapsed = self
            .clocks
            .iter()
            .find(|c| c.store == from && c.id == id)
            .map_or(0, |c| c.elapsed);
        if from_empty {
            self.clocks.retain(|c| c.store != from || c.id != id);
        }
        self.enroll(to, id, elapsed);
    }
    pub(super) fn snapshot(&self) -> Option<Journal> {
        (!self.clocks.is_empty()).then(|| Journal {
            source: self.source,
            version: VERSION,
            clocks: self.clocks.clone(),
        })
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        if self.clocks.is_empty() {
            return seed;
        }
        let mut h = social::mix(seed, &self.source.to_le_bytes());
        for c in &self.clocks {
            let owner = c.store.map_or(0, |v| {
                (u64::from(v.generation.get()) << 32) | u64::from(v.index)
            });
            h = social::mix(h, &owner.to_le_bytes());
            h = social::mix(h, c.id.as_bytes());
            h = social::mix(h, &c.elapsed.to_le_bytes());
        }
        h
    }
    pub(super) fn freshness(&self, store: Option<NodeId>, id: &str) -> Option<u32> {
        let c = self
            .clocks
            .iter()
            .find(|c| c.store == store && c.id == id)?;
        Some(((self.limit - c.elapsed) * 100).div_ceil(self.limit))
    }
}
impl PlayState {
    pub(crate) fn suspend_aging(&mut self, suspended: bool) {
        self.food.suspended = suspended;
    }
    pub(crate) fn aging_source(&self) -> u64 {
        self.food.source
    }
    fn food_owner(&self, owner: NodeId) -> Option<usize> {
        self.chests
            .keys()
            .copied()
            .find(|i| self.objects[*i].node == owner)
    }
    pub(super) fn restore_food(&mut self, saved: Option<Journal>) -> Result<(), String> {
        // Legacy V3 checkpoints have no clock field and no historical clock
        // bytes in their digest. Fresh carrier clocks begin on the next tick.
        // A pre-pack checkpoint may omit its journal. A newly stored
        // perishable always has a clock, even on its first tick.
        if self.pack.stock.slots.iter().any(|s| {
            self.food.rules.contains_key(&s.item_id)
                && !saved.as_ref().is_some_and(|j| {
                    j.clocks
                        .iter()
                        .any(|c| c.store == Some(backpack::OWNER) && c.id == s.item_id)
                })
        }) {
            return Err("Missing backpack food clock".into());
        }
        let Some(j) = saved else { return Ok(()) };
        if j.version != VERSION || j.source != self.food.source || j.clocks.is_empty() {
            return Err("Incompatible food journal".into());
        }
        let mut seen = BTreeSet::new();
        for c in &j.clocks {
            let bag = match c.store {
                Some(backpack::OWNER) => &self.pack.stock,
                None => &self.hero.bag,
                Some(node) => &self.chests[&self.food_owner(node).ok_or("Missing food owner")?],
            };
            if !self.food.rules.contains_key(&c.id)
                || c.elapsed >= self.food.limit
                || bag.count(&c.id) == 0
                || !seen.insert((c.store, &c.id))
            {
                return Err("Invalid food clock".into());
            }
        }
        self.food.clocks = j.clocks;
        Ok(())
    }
    pub(super) fn age_products(&mut self) {
        if self.food.suspended || self.food.rules.is_empty() {
            return;
        }
        // Remove spent items before scheduling a possible return of the same type.
        self.food
            .clocks
            .retain(|c| c.store.is_some() || self.hero.bag.count(&c.id) > 0);
        self.food.watch(None, &self.hero.bag);
        self.food.watch(Some(backpack::OWNER), &self.pack.stock);
        let mut due = vec![];
        for c in &mut self.food.clocks {
            c.elapsed += if c.store.is_some_and(|node| self.supplies.is_bin(node)) {
                1
            } else {
                self.food.normal
            };
            if c.elapsed >= self.food.limit {
                due.push((c.store, c.id.clone()))
            }
        }
        if due.is_empty() {
            return;
        }
        for (owner, id) in due {
            let target = owner.and_then(|node| self.food_owner(node));
            let packed = owner == Some(backpack::OWNER);
            let allowance = self.hero.bag.max_weight + self.pack.reserved(&self.book);
            let carried = self.hero.bag.current_weight(&self.book.catalog);
            let store = match target {
                None if packed => &mut self.pack.stock,
                Some(i) => self.chests.get_mut(&i).expect("resolved store"),
                None if owner.is_none() => &mut self.hero.bag,
                _ => continue,
            };
            let mut next = store.clone();
            let product = self.food.rules[&id].as_deref();
            let mut success = next.remove_item(&id, 1).is_ok()
                && product.is_none_or(|k| next.add_item(k, 1, &self.book.catalog).is_ok());
            let mut new_limit = None;
            if success && packed {
                let limit = allowance
                    - next
                        .current_weight(&self.book.catalog)
                        .ceil()
                        .min(next.max_weight);
                success = carried <= limit + 1e-6;
                if success {
                    new_limit = Some(limit);
                }
            }
            if success {
                *store = next;
                if let Some(k) = product.map(str::to_owned) {
                    self.food.enroll(owner, &k, 0);
                }
            }
            if let Some(clock) = self
                .food
                .clocks
                .iter_mut()
                .find(|c| c.store == owner && c.id == id)
            {
                // No space for the byproduct: retain both the original unit and
                // an imminent expiry. Retry at the next one-second pulse.
                clock.elapsed = if success {
                    0
                } else {
                    self.food.limit
                        - 120
                            * if owner.is_some_and(|v| self.supplies.is_bin(v)) {
                                1
                            } else {
                                self.food.normal
                            }
                };
            }
            if store.count(&id) == 0 {
                self.food.clocks.retain(|c| c.store != owner || c.id != id);
            }
            if let Some(limit) = new_limit {
                self.hero.bag.max_weight = limit;
            }
            if owner.is_none() || packed {
                self.message(if success {
                    format!("{} spoiled", self.label(&id))
                } else {
                    "Make room for spoiled food".into()
                });
            }
        }
        if let Menu::Order(o) = self.menu
            && !o.valid(self)
        {
            self.menu(Menu::Walk);
        }
        if matches!(
            self.menu,
            Menu::Bag | Menu::Pack(_) | Menu::Storage(..) | Menu::Market(..)
        ) {
            self.cursor = self.cursor.min(self.choices().len().saturating_sub(1));
        }
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_food_rates_split_merge_expiry_and_rejection() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = crate::hyper::Project::mount(&dir)?;
    let scene = p.instantiate(p.showcase)?.scene;
    let mut s = PlayState::load(&dir, &scene)?;
    let id = s
        .food
        .rules
        .keys()
        .find(|id| s.label(id) == "Raw Meat")
        .ok_or("No raw meat rule")?
        .clone();
    let product = s.food.rules[&id].clone().ok_or("No byproduct")?;
    let i = s
        .objects
        .iter()
        .position(|o| s.supplies.is_bin(o.node))
        .ok_or("No preserving bin")?;
    let bin = Some(s.objects[i].node);
    s.open_store(i);
    s.hero.bag.add_item(&id, 3, &s.book.catalog).unwrap();
    for _ in 0..12000 {
        s.age_products();
    }
    s.move_stock(i, true, &id, 1)?;
    for _ in 0..60000 {
        s.age_products();
    }
    assert_eq!(s.food.freshness(None, &id), Some(40));
    assert_eq!(s.food.freshness(bin, &id), Some(78));
    let mut j = s.food.snapshot().unwrap();
    j.clocks.push(j.clocks[0].clone());
    assert!(s.restore_food(Some(j)).is_err());
    let mut j = s.food.snapshot().unwrap();
    j.clocks[0].elapsed = s.food.limit;
    assert!(s.restore_food(Some(j)).is_err());
    let mut r = PlayState::load(&dir, &scene)?;
    r.restore(s.snapshot())?;
    assert_eq!(s.digest(), r.digest());
    s.move_stock(i, false, &id, 1)?;
    assert_eq!(s.chests[&i].count(&id), 1); // the bin began with one portion
    assert_eq!(s.food.freshness(bin, &id), Some(78));
    assert_eq!(s.food.freshness(None, &id), Some(40));
    for _ in 0..47999 {
        s.age_products();
    }
    assert_eq!(s.hero.bag.count(&id), 3);
    s.hero.bag.max_slots = 1;
    s.age_products();
    assert_eq!(s.hero.bag.count(&id), 3);
    assert_eq!(s.hero.bag.count(&product), 0);
    s.hero.bag.max_slots = 2;
    for _ in 0..120 {
        s.age_products();
    }
    assert_eq!(s.hero.bag.count(&id), 2);
    assert_eq!(s.hero.bag.count(&product), 1);
    assert_eq!(s.food.freshness(None, &id), Some(100));
    Ok(())
}

impl Journal {
    /// Store clocks stay with their owning map. A crossing moves only the
    /// clocks for items carried by the same character.
    pub(super) fn crossing(here: Option<Self>, from: Option<Self>) -> Result<Option<Self>, String> {
        let Some(mut merged) = here.clone().or_else(|| from.clone()) else {
            return Ok(None);
        };
        merged.clocks.clear();
        if let Some(s) = here {
            merged.clocks.extend(
                s.clocks
                    .into_iter()
                    .filter(|v| v.store.is_some_and(|id| id != backpack::OWNER)),
            );
        }
        if let Some(s) = from {
            if s.source != merged.source || s.version != merged.version {
                return Err("Map inventory revisions differ".into());
            }
            merged.clocks.extend(
                s.clocks
                    .into_iter()
                    .filter(|v| v.store.is_none_or(|id| id == backpack::OWNER)),
            );
        }
        merged
            .clocks
            .sort_by(|a, b| (&a.store, &a.id).cmp(&(&b.store, &b.id)));
        Ok((!merged.clocks.is_empty()).then_some(merged))
    }
}
