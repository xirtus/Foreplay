// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Inventory_Action_Open and F_Attributes_Container. The local
//! character has one worn pack slot. Only a worn pack may own contents.
use super::*;

/// Reserved only inside the food clock journal. Reject scenes with this key.
pub(super) const OWNER: NodeId = NodeId::new(u32::MAX, u32::MAX).unwrap();
const LIMIT: f64 = 100.;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    version: u8,
    property_sha256: String,
    item: String,
    width: usize,
    slots: usize,
    allowed: BTreeSet<String>,
}

#[derive(Debug)]
pub(super) struct Pack {
    policy: Option<Policy>,
    source: u64,
    suspended: bool,
    pub(super) stock: Inventory,
}
impl Pack {
    pub(super) fn load(
        root: &Path,
        properties: &str,
        gear: &accessories::Accessories,
        book: &Workshop,
    ) -> Result<Self, String> {
        let mut pack = Self {
            policy: None,
            source: 0,
            suspended: false,
            stock: Inventory::new(16, LIMIT),
        };
        match root.join("backpack.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(pack),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "backpack.json")?;
        let p: Policy = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if p.version != 1
            || p.property_sha256 != properties
            || (p.width, p.slots) != (4, 16)
            || !gear
                .get(&p.item)
                .is_some_and(|a| a.group == 6 && a.weight == LIMIT)
            || p.allowed.is_empty()
            || p.allowed.contains(&p.item)
            || p.allowed.iter().any(|k| !book.items.contains_key(k))
        {
            return Err("incompatible pack policy".into());
        }
        pack.policy = Some(p);
        pack.source = social::mix(0xcbf29ce484222325, raw.as_bytes());
        Ok(pack)
    }
    pub(super) fn worn(&self, worn: &BTreeMap<u32, String>) -> bool {
        !self.suspended
            && self
                .policy
                .as_ref()
                .is_some_and(|p| worn.values().any(|id| *id == p.item))
    }
    pub(super) fn allows(&self, id: &str) -> bool {
        self.policy.as_ref().is_some_and(|p| p.allowed.contains(id))
    }
    pub(super) fn packed(&self) -> bool {
        !self.stock.slots.is_empty()
    }
    pub(super) fn save(&self) -> Option<(u64, Inventory)> {
        self.packed().then(|| (self.source, self.stock.clone()))
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        if self.packed() {
            social::mix(
                h,
                &serde_json::to_vec(&(self.source, &self.stock)).expect("validated pack"),
            )
        } else {
            h
        }
    }
    pub(super) fn restore(
        &mut self,
        saved: Option<(u64, Inventory)>,
        book: &Workshop,
        hero: &Hero,
    ) -> Result<(), String> {
        let Some((source, stock)) = saved else {
            return Ok(());
        };
        snapshot::bag(book, &self.stock, &stock)?;
        if source != self.source
            || stock.slots.is_empty()
            || !self.worn(hero.equipped())
            || stock.slots.iter().any(|s| !self.allows(&s.item_id))
        {
            return Err("invalid backpack contents".into());
        }
        self.stock = stock;
        Ok(())
    }
    /// Reserve whole units from the worn pack's +100 allowance. Recompute
    /// from all stacks to avoid fractional drift on repeated split/merge.
    pub(super) fn reserved(&self, book: &Workshop) -> f64 {
        self.stock.current_weight(&book.catalog).ceil().min(LIMIT)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackpackCell {
    pub label: String,
    pub icon: Option<u32>,
    pub count: u32,
    pub freshness: Option<u32>,
    pub selected: bool,
    /// Index in the sorted transfer list. Several stacks may resolve to the
    /// same choice. The source order of the physical slots is independent.
    pub choice: Option<usize>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct BackpackPanel {
    pub deposit: bool,
    pub weight: f32,
    pub cells: Vec<BackpackCell>,
}

impl PlayState {
    pub(crate) fn pack_source(&self) -> u64 {
        self.pack.source
    }
    pub(crate) fn suspend_pack(&mut self, suspend: bool) {
        self.pack.suspended = suspend;
    }
    pub fn backpack_panel(&self) -> Option<BackpackPanel> {
        let Menu::Pack(deposit) = self.menu else {
            return None;
        };
        let choices = self.choices();
        let selected = choices.get(self.cursor);
        let mut seen = false;
        let cells = self
            .pack
            .stock
            .slots
            .iter()
            .map(|slot| {
                let id = &slot.item_id;
                let current = !seen && selected == Some(id);
                seen |= current;
                BackpackCell {
                    label: self.label(id),
                    icon: self.survival.icons.get(id).copied(),
                    count: slot.quantity,
                    freshness: self.food.freshness(Some(OWNER), id),
                    selected: current,
                    choice: (!deposit)
                        .then(|| choices.iter().position(|k| k == id))
                        .flatten(),
                }
            })
            .collect();
        Some(BackpackPanel {
            deposit,
            weight: self.pack.stock.current_weight(&self.book.catalog) as f32,
            cells,
        })
    }
    pub(super) fn pack_item(&self, id: &str) -> bool {
        !self.pack.suspended && self.pack.policy.as_ref().is_some_and(|p| p.item == id)
    }
    pub(super) fn move_pack(
        &mut self,
        deposit: bool,
        id: &str,
        single: bool,
    ) -> Result<(), String> {
        if !self.pack.worn(self.hero.equipped()) || !self.pack.allows(id) {
            return Err("Not available for storage".into());
        }
        let mut stock = self.pack.stock.clone();
        let mut bag = self.hero.bag.clone();
        let limit = bag.max_weight + self.pack.reserved(&self.book);
        let from = if deposit { &mut bag } else { &mut stock };
        let n = from
            .count(id)
            .min(if single { 1 } else { self.book.items[id].stack });
        if n == 0 {
            return Err("Empty slot".into());
        }
        from.remove_item(id, n).map_err(|e| e.to_string())?;
        let empty = from.count(id) == 0;
        if deposit {
            stock
                .add_item(id, n, &self.book.catalog)
                .map_err(|e| e.to_string())?;
        }
        bag.max_weight = limit - stock.current_weight(&self.book.catalog).ceil().min(LIMIT);
        if !deposit {
            bag.add_item(id, n, &self.book.catalog)
                .map_err(|e| e.to_string())?;
        }
        if bag.current_weight(&self.book.catalog) > bag.max_weight + 1e-6 {
            return Err("No carrying capacity".into());
        }
        self.hero.bag = bag;
        self.pack.stock = stock;
        self.food.transfer(id, OWNER, deposit, empty);
        self.message(format!(
            "{} {n} × {}",
            if deposit { "Packed" } else { "Took" },
            self.label(id)
        ));
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn pack_persists_across_levels_and_ages_food() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = crate::hyper::Project::mount(&dir)?;
    let level = p.instantiate(p.resolve("LI_Vendors")?)?.scene;
    let open = || PlayState::load(&dir, &level);
    let mut s = open()?;
    let id = |name: &str| {
        s.bindings
            .labels
            .iter()
            .find(|(_, label)| *label == name)
            .unwrap()
            .0
            .clone()
    };
    let pack = id("Backpack");
    let other = id("BackpackExtraSlots");
    let fish = id("Raw_Fish");
    let base = s.hero.bag.max_weight;
    for (id, n) in [(&pack, 1), (&other, 1), (&fish, 2)] {
        s.hero.bag.add_item(id, n, &s.book.catalog).unwrap();
    }
    assert!(s.move_pack(true, &fish, true).is_err());
    s.use_item(&pack, false)?;
    assert!(s.move_pack(true, &pack, true).is_err());
    for _ in 0..12000 {
        s.age_products();
    }
    s.move_pack(true, &fish, true)?;
    assert_eq!(s.food.freshness(Some(OWNER), &fish), Some(90));
    assert_eq!(s.food.freshness(None, &fish), Some(90));
    let before = s.digest();
    assert!(s.use_item(&other, false).is_err());
    assert!(s.use_item(&pack, false).is_err());
    assert_eq!(s.digest(), before);
    let saved = serde_json::to_value(s.snapshot()).unwrap();
    for (path, value) in [
        ("/food", serde_json::Value::Null),
        ("/pack/0", serde_json::json!(0)),
        ("/pack/1/max_slots", serde_json::json!(17)),
        ("/pack/1/slots/0/quantity", serde_json::json!(0)),
        ("/pack/1/slots/0/item_id", serde_json::json!(pack)),
        ("/hero/bag/max_weight", serde_json::json!(base + 1000.)),
    ] {
        let mut bad = saved.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            open()?
                .restore(serde_json::from_value(bad).unwrap())
                .is_err(),
            "{path}"
        );
    }
    let next = p.instantiate(p.resolve("LI_Crafting")?)?.scene;
    let mut here = PlayState::load(&dir, &next)?;
    here.restore(here.crossing_snapshot(&s)?)?;
    assert_eq!(here.food.freshness(Some(OWNER), &fish), Some(90));
    assert_eq!(here.pack.stock.count(&fish), 1);
    for _ in 0..108000 {
        here.age_products();
    }
    assert_eq!(here.pack.stock.count(&fish), 0);
    assert_eq!(here.hero.bag.count(&fish), 0);
    let product = here.pack.stock.slots.first().unwrap().item_id.clone();
    assert_eq!(here.hero.bag.count(&product), 1);
    let mut resume = PlayState::load(&dir, &next)?;
    resume.restore(here.snapshot())?;
    resume.move_pack(false, &product, false)?;
    assert_eq!(resume.hero.bag.count(&product), 2);
    resume.use_item(&pack, false)?;
    assert_eq!(resume.hero.bag.max_weight, base);
    Ok(())
}
