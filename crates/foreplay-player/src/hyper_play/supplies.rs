// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_Inventory::Create Container With Starting Items and the dynamic
//! branch of Can All Items Be Added. See scripts/ue_hyper_stores.py.
//! Opening an authored store materializes its stock exactly once. Before then
//! the previous empty chest journal remains valid, including old saves.
use super::*;
use serde::Serialize;

// Local save bound, well above authored fixed containers. The source dynamic
// branch skips the fixed-size check and the inventory compacts empty slots.
const DYNAMIC_LIMIT: usize = 4096;
// Mirrors BP_Interact_Location_Item_Allocator_Base (1898/1).
const LOOT_SLOTS: usize = 24;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    stores: BTreeMap<String, Definition>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Definition {
    role: String,
    items: Vec<(String, u32)>,
    size: usize,
    dynamic: bool,
}
#[derive(Debug)]
struct Stock {
    bit: u16,
    initial: Inventory,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    opened: u16,
}
#[derive(Debug, Default)]
pub(super) struct Supplies {
    source: u64,
    opened: u16,
    stores: BTreeMap<NodeId, Stock>,
    extra: Option<NodeId>,
    inherited_bin: Option<NodeId>,
    tier: BTreeMap<NodeId, &'static str>,
    pub(super) built_bins: BTreeSet<NodeId>,
}
impl Supplies {
    pub(super) fn load(
        root: &Path,
        scene: &IrScene,
        objects: &mut Vec<Object>,
        book: &Workshop,
        properties: &str,
    ) -> Result<Self, String> {
        match root.join("stores.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "stores.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.property_sha256 != properties || f.stores.len() != 15 {
            return Err("Invalid mounted storage".into());
        }
        let mut out = Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            ..Self::default()
        };
        let mut used = 0;
        for (&node, n) in &scene.nodes {
            let p = &n.properties;
            if p.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            let (Some(IrValue::I64(i)), Some(IrValue::I64(j))) =
                (p.get("package_id"), p.get("export_id"))
            else {
                continue;
            };
            if !matches!(i, 1867..=1869 | 1872) {
                continue;
            }
            let address = format!("{i}/{j}");
            let Some(d) = f.stores.get(&address) else {
                continue;
            };
            let bit = 1u16
                << f.stores
                    .keys()
                    .position(|s| *s == address)
                    .ok_or("storage identity")?;
            if used & bit != 0
                || n.class_name != d.role
                || !(1..=36).contains(&d.size)
                || d.items.len() > d.size
            {
                return Err("Invalid storage owner".into());
            }
            used |= bit;
            let mut bag = Inventory::new(if d.dynamic { DYNAMIC_LIMIT } else { d.size }, 1e9);
            for (id, q) in &d.items {
                if *q == 0 || *q > 100000 {
                    return Err("Invalid starting stock".into());
                }
                bag.add_item(id, *q, &book.catalog)
                    .map_err(|e| e.to_string())?;
            }
            if d.role == "BP_Interact_Location_Child_preserving_bin_C" {
                let Some(IrValue::Vec3(pos)) = p.get("position") else {
                    return Err("Missing bin position".into());
                };
                if out.extra.replace(node).is_some() || objects.iter().any(|o| o.node == node) {
                    return Err("Duplicate bin".into());
                }
                objects.push(Object {
                    node,
                    pos: Vec3::from_array(*pos),
                    kind: Kind::Chest,
                });
            } else if !objects
                .iter()
                .any(|o| o.node == node && matches!(o.kind, Kind::Chest | Kind::Bench(_)))
            {
                return Err("Missing store interaction".into());
            }
            out.stores.insert(node, Stock { bit, initial: bag });
        }
        Ok(out)
    }
    // LI_Storage 48 has no level inventory override, unlike the stocked
    // comparison bin 49. Append after indexed actors, including gatherables.
    pub(super) fn inventory_bays(
        &mut self,
        scene: &IrScene,
        objects: &mut Vec<Object>,
    ) -> Result<(), String> {
        for (&node, n) in &scene.nodes {
            let props = &n.properties;
            let (Some(IrValue::I64(pkg)), Some(IrValue::I64(export)), Some(IrValue::Vec3(v))) = (
                props.get("package_id"),
                props.get("export_id"),
                props.get("position"),
            ) else {
                continue;
            };
            if props.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            if (*pkg, *export) == (1872, 48)
                && n.class_name == "BP_Interact_Location_Child_preserving_bin_C"
            {
                let pos = Vec3::from_array(*v);
                if self.inherited_bin.replace(node).is_some()
                    || !pos.is_finite()
                    || objects.iter().any(|o| o.node == node)
                {
                    return Err("Invalid inherited preserving bin".into());
                }
                objects.push(Object {
                    node,
                    pos,
                    kind: Kind::Chest,
                });
            }
            if *pkg == 1870 {
                let label = match n.class_name.as_str() {
                    "BP_Interact_Location_Child_Loot_Chest_Generic_C" => "Low quality loot",
                    "BP_Interact_Location_Child_Loot_Chest_Medium_Quality_C" => {
                        "Medium quality loot"
                    }
                    "BP_Interact_Location_Child_Loot_Chest_High_Quality_C" => "High quality loot",
                    _ => continue,
                };
                self.tier.insert(node, label);
            }
        }
        Ok(())
    }
    pub(super) fn title(&self, node: NodeId) -> Option<&'static str> {
        if self.is_bin(node) {
            Some("Preserving bin")
        } else {
            self.tier.get(&node).copied()
        }
    }
    pub(super) fn inherited_count(&self) -> usize {
        usize::from(self.inherited_bin.is_some())
    }
    pub(super) fn snapshot(&self) -> Option<Journal> {
        (self.opened != 0).then_some(Journal {
            source: self.source,
            opened: self.opened,
        })
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        self.snapshot().map_or(h, |s| {
            social::mix(
                social::mix(h, &s.source.to_le_bytes()),
                &s.opened.to_le_bytes(),
            )
        })
    }
    pub(super) fn is_bin(&self, node: NodeId) -> bool {
        self.extra == Some(node)
            || self.inherited_bin == Some(node)
            || self.built_bins.contains(&node)
    }
    pub(super) fn contains(&self, node: NodeId) -> bool {
        self.stores.contains_key(&node)
    }
}
impl PlayState {
    pub(super) fn restore_supplies(&mut self, state: Option<Journal>) -> Result<(), String> {
        let Some(saved) = state else { return Ok(()) };
        if saved.source != self.supplies.source || saved.opened == 0 {
            return Err("Invalid store journal".into());
        }
        for (i, obj) in self.objects.iter().enumerate() {
            if let Some(cfg) = self.supplies.stores.get(&obj.node)
                && saved.opened & cfg.bit != 0
            {
                self.chests.insert(i, cfg.initial.clone());
                self.supplies.opened |= cfg.bit;
            }
        }
        if self.supplies.opened != saved.opened {
            return Err("Missing saved store".into());
        }
        Ok(())
    }
    // Mirrors BP_Interact_Location_Base's AC_Inventory component template.
    // Create lazily so untouched stations preserve existing checkpoint hashes.
    fn base_inventory(&mut self, i: usize) {
        if let Some(obj) = self.objects.get(i)
            && !self.supplies.contains(obj.node)
            && (matches!(obj.kind, Kind::Bench(_)) || self.supplies.is_bin(obj.node))
        {
            self.chests
                .entry(i)
                .or_insert_with(|| Inventory::new(6, 1e9));
        }
    }
    pub(super) fn restore_base_stores(&mut self, saved: &BTreeMap<usize, Inventory>) {
        for (&i, old) in saved {
            self.base_inventory(i);
            // Older saves used the hero's 36-slot default for loot.
            // Never truncate their contents or change an untouched digest.
            if old.max_slots == LOOT_SLOTS {
                self.limit_loot(i);
            }
        }
    }
    fn limit_loot(&mut self, i: usize) {
        if let Some(obj) = self.objects.get(i)
            && self.supplies.tier.contains_key(&obj.node)
            && let Some(b) = self.chests.get_mut(&i)
            && b.slots.len() <= LOOT_SLOTS
        {
            b.max_slots = LOOT_SLOTS;
        }
    }
    pub(super) fn materialize_store(&mut self, i: usize) {
        self.limit_loot(i);
        self.base_inventory(i);
        if let Some(stock) = self.supplies.stores.get(&self.objects[i].node)
            && self.supplies.opened & stock.bit == 0
        {
            match self.chests.get_mut(&i) {
                // Existing player deposits in a legacy save take precedence.
                Some(old) if !old.slots.is_empty() => old.max_slots = stock.initial.max_slots,
                _ => {
                    self.chests.insert(i, stock.initial.clone());
                }
            }
            self.supplies.opened |= stock.bit;
        }
        self.food
            .watch(Some(self.objects[i].node), &self.chests[&i]);
    }
    pub(super) fn open_store(&mut self, i: usize) {
        self.materialize_store(i);
        self.menu(Menu::Storage(i, self.chests[&i].slots.is_empty()));
    }
    /// Read stock without opening or journal changes. Old deposited stacks
    /// have priority over uninitialized stock, just as in open_store.
    pub(super) fn store_stock(&self, i: usize) -> Option<&Inventory> {
        let existing = self.chests.get(&i);
        if let Some(stock) = self.supplies.stores.get(&self.objects[i].node)
            && self.supplies.opened & stock.bit == 0
            && existing.is_none_or(|bag| bag.slots.is_empty())
        {
            return Some(&stock.initial);
        }
        existing
    }
    pub(super) fn capacity(&self, i: usize) -> String {
        let bag = &self.chests[&i];
        let node = self.objects[i].node;
        if let Some(name) = self.supplies.title(node) {
            return format!("{name} · {}/{}", bag.slots.len(), bag.max_slots);
        }
        if bag.max_slots == DYNAMIC_LIMIT {
            format!("{} dynamic", bag.slots.len())
        } else {
            format!("{}/{} slots", bag.slots.len(), bag.max_slots)
        }
    }
}

#[test]
#[ignore = "requires private Hyper mount"]
fn mounted_supplies_bind_every_override_and_restore_once() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.showcase)?.scene;
    let mut s = PlayState::load(&dir, &scene)?;
    let stores = s
        .objects
        .iter()
        .enumerate()
        .filter(|(_, o)| s.supplies.contains(o.node))
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    assert_eq!(stores.len(), 15);
    assert!(s.supplies.snapshot().is_none());
    let mut totals = (0, 0, 0);
    for &i in &stores {
        s.open_store(i);
        let bag = &s.chests[&i];
        totals.0 += bag.slots.len();
        totals.1 += bag.slots.iter().map(|item| item.quantity).sum::<u32>();
        totals.2 += usize::from(bag.max_slots == DYNAMIC_LIMIT);
    }
    assert_eq!(totals, (18, 159, 2));
    for &i in &stores {
        if !s.chests[&i].slots.is_empty() {
            s.menu(Menu::Storage(i, false));
            let item = s.choices()[0].clone();
            s.confirm_quantity(&item, false, true)?;
        }
    }
    let mut restored = PlayState::load(&dir, &scene)?;
    restored.restore(s.snapshot())?;
    assert_eq!(restored.digest(), s.digest());
    for i in stores {
        restored.open_store(i);
        assert_eq!(restored.chests[&i], s.chests[&i]);
    }
    // The journal must bind to these exact supplies.
    let mut bad = s.supplies.snapshot().unwrap();
    bad.source ^= 1;
    assert!(s.restore_supplies(Some(bad)).is_err());
    Ok(())
}

#[test]
#[ignore = "requires private Hyper mount"]
fn legacy_chest_deposit_survives_supplies_upgrade() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.showcase)?.scene;
    let mut old = PlayState::load(&dir, &scene)?;
    let i = old
        .objects
        .iter()
        .position(|obj| {
            let props = &scene.nodes[&obj.node].properties;
            props.get("package_id") == Some(&IrValue::I64(1869))
                && props.get("export_id") == Some(&IrValue::I64(51))
        })
        .ok_or("Missing legacy chest")?;
    let id = &old.supplies.stores[&old.objects[i].node].initial.slots[0].item_id;
    let mut existing = old.chests[&i].clone();
    existing
        .add_item(id, 7, &old.book.catalog)
        .map_err(|e| e.to_string())?;
    old.chests.insert(i, existing.clone());
    let snapshot = serde_json::to_value(old.snapshot()).map_err(|e| e.to_string())?;
    assert!(snapshot.get("supplies").is_none() && snapshot.get("avatar").is_none());
    let mut new = PlayState::load(&dir, &scene)?;
    new.restore(serde_json::from_value(snapshot).map_err(|e| e.to_string())?)?;
    assert_eq!(new.digest(), old.digest());
    new.open_store(i);
    assert_eq!(existing, new.chests[&i]);
    new.confirm(id, false)?;
    new.open_store(i);
    assert!(new.chests[&i].slots.is_empty());
    assert_eq!(new.hero.bag.count(id), 7);
    Ok(())
}

#[test]
#[ignore = "requires private Hyper mount"]
fn inventory_bays_legacy_loot_bounds_and_dynamic_creation() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.showcase)?.scene;
    let fresh = || PlayState::load(&dir, &scene);
    let mut s = fresh()?;
    let find = |pkg, exp| {
        s.objects
            .iter()
            .position(|o| {
                let props = &scene.nodes[&o.node].properties;
                props.get("package_id") == Some(&IrValue::I64(pkg))
                    && props.get("export_id") == Some(&IrValue::I64(exp))
            })
            .ok_or_else(|| format!("Missing {pkg}/{exp}"))
    };
    let loot = find(1870, 45)?;
    let extra = find(1872, 48)?;
    let dynamic = find(1872, 55)?;
    assert_eq!(s.supplies.tier.len(), 9);
    assert_eq!(s.chests[&loot].max_slots, 36);
    let id = s
        .bindings
        .labels
        .iter()
        .find_map(|(k, v)| (v == "Thatch").then(|| k.clone()))
        .ok_or("Missing straw")?;
    let count = s.book.items[&id].stack * 25;
    let add = |bag: &mut Inventory, n| {
        bag.add_item(&id, n, &s.book.catalog)
            .map_err(|e| e.to_string())
    };
    let mut legacy = Inventory::new(36, 1e9);
    add(&mut legacy, count)?;
    s.chests.insert(loot, legacy.clone());
    let mut resumed = fresh()?;
    resumed.restore(s.snapshot())?;
    resumed.open_store(loot);
    assert_eq!(resumed.chests[&loot], legacy);
    let stack = resumed.chests.get_mut(&loot).unwrap().slots.pop().unwrap();
    assert_eq!(stack.quantity, s.book.items[&id].stack);
    resumed.open_store(loot);
    let full = resumed.chests.get_mut(&loot).unwrap();
    assert_eq!(full.max_slots, 24);
    assert!(add(full, 1).is_err());
    assert_eq!(full.count(&id), count - stack.quantity);
    resumed.open_store(dynamic);
    add(resumed.chests.get_mut(&dynamic).unwrap(), count)?;
    assert_eq!(resumed.chests[&dynamic].slots.len(), 25);
    resumed.open_store(extra);
    assert_eq!(resumed.chests[&extra].max_slots, 6);
    assert!(resumed.supplies.is_bin(resumed.objects[extra].node));
    let mut checked = fresh()?;
    checked.restore(resumed.snapshot())?;
    assert_eq!(checked.digest(), resumed.digest());
    checked.chests.get_mut(&loot).unwrap().max_slots = 25;
    assert!(fresh()?.restore(checked.snapshot()).is_err());
    Ok(())
}

#[test]
#[ignore = "requires private Hyper mount"]
fn inventory_bays_sign_and_station_overlap() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.showcase)?.scene;
    let mut s = PlayState::load(&dir, &scene)?;
    let bench = s
        .objects
        .iter()
        .position(|o| {
            let props = &scene.nodes[&o.node].properties;
            props.get("package_id") == Some(&IrValue::I64(1867))
                && props.get("export_id") == Some(&IrValue::I64(127))
        })
        .ok_or("No furnace")?;
    // A real north-west yard approach reaches both use radii at once.
    let feet = s.objects[bench].pos + Vec3::new(-1.45, -0.075, -1.26);
    let alt = || PlayInput {
        alternate: true,
        ..Default::default()
    };
    s.step(feet, PlayInput::default());
    assert_eq!(s.near, Some(bench));
    assert!(s.action().contains("Shift+E"));
    s.step(feet, alt());
    assert!(s.narrative_panel().is_some());
    s.step(
        feet,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    assert!(s.walking());
    s.step(
        feet,
        PlayInput {
            single: true,
            ..alt()
        },
    );
    assert_eq!(s.menu, Menu::Storage(bench, true));
    assert!(s.narrative_panel().is_none());
    Ok(())
}
