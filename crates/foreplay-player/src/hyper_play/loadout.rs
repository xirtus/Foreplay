// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_PC_LoadoutManager_Abstract::Get Loadouts and its selection
//! notifications (650). This mount supplies declarations and an empty perks
//! table. Four user presets of worn items and hotbar references are Foreplay
//! policy. Presets never contain inventory, quantities, clocks or rewards.
use super::*;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct LoadoutPanel {
    pub cursor: usize,
    pub active: Option<usize>,
    pub rows: [LoadoutRow; 4],
}
#[derive(Debug, Clone)]
pub struct LoadoutRow {
    pub title: String,
    pub saved: bool,
    pub gear: Vec<String>,
    pub shortcuts: Vec<(u8, String)>,
    pub missing: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Set {
    gear: [Option<String>; 9],
    bar: [Option<String>; 9],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    sets: [Option<Set>; 4],
}
impl Journal {
    pub(super) fn empty(&self) -> bool {
        self.sets.iter().all(Option::is_none)
    }
    pub(super) fn validate(&self, s: &PlayState) -> Result<(), String> {
        for (i, set) in self.sets.iter().enumerate() {
            if let Some(set) = set {
                set.validate(s)?;
                if self.sets[..i].iter().flatten().any(|other| other == set) {
                    return Err("Duplicate loadout".into());
                }
            }
        }
        Ok(())
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        if self.empty() {
            return h;
        }
        social::mix(
            social::mix(h, b"loadout1"),
            &serde_json::to_vec(self).expect("bounded string slots"),
        )
    }
}

impl Set {
    fn current(s: &PlayState) -> Self {
        Self {
            gear: std::array::from_fn(|i| s.hero.equipped().get(&(i as u32)).cloned()),
            bar: std::array::from_fn(|i| s.shortcuts.get(&(i as u8 + 1)).cloned()),
        }
    }
    fn validate(&self, s: &PlayState) -> Result<(), String> {
        let mut categories = BTreeSet::new();
        for id in self.gear.iter().flatten() {
            if !s.play.items.get(id).is_some_and(|r| r.equip)
                || !s.book.items.get(id).is_some_and(|r| r.equipment)
                || !s.slot_group(id).is_some_and(|k| categories.insert(k))
            {
                return Err("Use clothing, accessories and field tools only".into());
            }
        }
        let mut seen = BTreeSet::new();
        for id in self.bar.iter().flatten() {
            if !seen.insert(id)
                || !s.play.items.get(id).is_some_and(|r| {
                    r.consume || r.learn.is_some() || (r.equip && s.slot_group(id).is_some())
                })
            {
                return Err("Unsupported or duplicate shortcut".into());
            }
        }
        Ok(())
    }
    fn missing(&self, s: &PlayState) -> Vec<String> {
        self.gear
            .iter()
            .chain(&self.bar)
            .flatten()
            .filter(|id| s.hero.bag.count(id) == 0 && !s.hero.equipped().values().any(|w| w == *id))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| s.label(id))
            .collect()
    }
    fn apply(&self, s: &mut PlayState) -> Result<(), String> {
        self.validate(s)?;
        if let Some(name) = self.missing(s).first() {
            return Err(format!("Missing {name}"));
        }
        if s.hero
            .equipped()
            .values()
            .any(|id| s.slot_group(id).is_none())
        {
            return Err("Remove ungrouped gear before switching".into());
        }
        let slots = (0..9).map(|n| (n, BTreeSet::new())).collect();
        let wanted: BTreeMap<_, _> = self
            .gear
            .iter()
            .enumerate()
            .filter_map(|(slot, v)| Some((slot as u32, v.clone()?)))
            .collect();
        // The existing outfit transaction validates skills, backpack contents,
        // weight, available units and all returned slots on the candidate.
        let candidate = s.change_outfit(&slots, &wanted)?;
        let original = std::mem::replace(&mut s.hero, candidate);
        for id in wanted
            .values()
            .filter(|id| !original.equipped().values().any(|w| w == *id))
        {
            if let Err(err) = s.item_event(Task::Equip, id, 1) {
                s.hero = original;
                return Err(err);
            }
        }
        s.shortcuts = self
            .bar
            .iter()
            .enumerate()
            .filter_map(|(slot, v)| Some((slot as u8 + 1, v.clone()?)))
            .collect();
        Ok(())
    }
}

impl PlayState {
    pub fn active_loadout(&self) -> Option<usize> {
        if self.loadouts.empty() {
            return None;
        }
        let current = Set::current(self);
        self.loadouts
            .sets
            .iter()
            .position(|set| set.as_ref() == Some(&current))
    }
    pub fn loadout_panel(&self) -> Option<LoadoutPanel> {
        if self.menu != Menu::Loadouts {
            return None;
        }
        let rows = std::array::from_fn(|i| {
            let saved = self.loadouts.sets[i].as_ref();
            let gear = saved
                .into_iter()
                .flat_map(|s| s.gear.iter().flatten())
                .map(|k| self.label(k))
                .collect::<Vec<_>>();
            let shortcuts = saved
                .into_iter()
                .flat_map(|s| s.bar.iter().enumerate())
                .filter_map(|(i, k)| Some((i as u8 + 1, self.label(k.as_ref()?))))
                .collect::<Vec<_>>();
            let title = gear
                .first()
                .or_else(|| shortcuts.first().map(|(_, name)| name))
                .cloned()
                .unwrap_or_else(|| {
                    if saved.is_some() {
                        "No equipment".into()
                    } else {
                        "Empty slot".into()
                    }
                });
            LoadoutRow {
                title,
                saved: saved.is_some(),
                gear,
                shortcuts,
                missing: saved.map(|s| s.missing(self)).unwrap_or_default(),
            }
        });
        Some(LoadoutPanel {
            cursor: self.cursor,
            active: self.active_loadout(),
            rows,
        })
    }
    pub(super) fn loadout_rows(&self) -> Vec<(String, String)> {
        let p = self.loadout_panel().expect("loadout menu");
        let mut out = vec![(
            "Loadouts".into(),
            format!("{} / 4 saved", p.rows.iter().filter(|r| r.saved).count()),
        )];
        for (i, row) in p.rows.iter().enumerate() {
            let detail = if !row.saved {
                "E save".to_string()
            } else if !row.missing.is_empty() {
                format!("Missing {}", row.missing.len())
            } else if p.active == Some(i) {
                "Equipped".into()
            } else {
                format!("{} gear · {} pinned", row.gear.len(), row.shortcuts.len())
            };
            out.push((
                format!(
                    "{}{} {}",
                    if p.cursor == i { ">" } else { " " },
                    i + 1,
                    row.title
                ),
                detail,
            ));
        }
        out
    }
    pub(super) fn loadout_input(&mut self, input: PlayInput) -> Result<(), String> {
        if let Some(n @ 1..=4) = input.selected {
            self.cursor = usize::from(n - 1)
        } else if input.next != input.previous {
            self.cursor = (self.cursor + if input.next { 1 } else { 3 }) % 4;
        }
        let i = self.cursor;
        if input.alternate {
            if input.single {
                self.loadouts.sets[i] = None;
                self.message(format!("Cleared loadout {}", i + 1));
            } else {
                let set = Set::current(self);
                set.validate(self)?;
                if let Some(other) = self.active_loadout().filter(|v| *v != i) {
                    return Err(format!("Already saved in slot {}", other + 1));
                }
                self.loadouts.sets[i] = Some(set);
                self.message(format!("Saved loadout {}", i + 1));
            }
        } else if input.confirm || input.use_object {
            let set = self.loadouts.sets[i]
                .clone()
                .ok_or("Save a loadout first")?;
            if self.active_loadout() != Some(i) {
                set.apply(self)?;
            }
            self.message(format!("Equipped loadout {}", i + 1));
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn loadout_inventory_safety_and_travel() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let world = p.instantiate(p.resolve("LI_Vendors")?)?;
    let fresh = || PlayState::load(&dir, &world.scene);
    let mut s = fresh()?;
    let key = |name: &str| {
        s.bindings
            .labels
            .iter()
            .find_map(|(k, v)| (name == v).then(|| k.clone()))
            .unwrap()
    };
    let pack = key("Backpack");
    let water = key("Watering_Can");
    let other = key("Fishing_Rod");
    let fish = key("Raw_Fish");
    let legacy = serde_json::to_value(s.snapshot()).unwrap();
    assert!(legacy.get("loadouts").is_none());
    fresh()?.restore(serde_json::from_value(legacy).unwrap())?;
    let empty = Set::current(&s);
    for id in [&water, &pack, &fish, &other] {
        s.hero.bag.add_item(id, 1, &s.book.catalog).unwrap();
    }
    s.use_item(&water, false)?;
    s.shortcuts.insert(1, water.clone());
    let garden = Set::current(&s);
    s.loadouts.sets[0] = Some(garden.clone());
    s.use_item(&pack, false)?;
    s.move_pack(true, &fish, true)?;
    let before = s.digest();
    assert!(garden.apply(&mut s).is_err());
    assert_eq!(before, s.digest());
    s.move_pack(false, &fish, true)?;
    s.use_item(&other, false)?;
    let inlet = Set::current(&s);
    s.loadouts.sets[1] = Some(inlet.clone());
    assert_eq!(s.active_loadout(), Some(1));
    // Refuse to unequip into a full bag without changing shortcuts, XP or ownership.
    let cap = s.hero.bag.max_slots;
    s.hero.bag.max_slots = s.hero.bag.slots.len();
    let before = s.digest();
    assert!(empty.apply(&mut s).is_err());
    assert_eq!(before, s.digest());
    s.hero.bag.max_slots = cap;
    s.hero.bag.remove_item(&water, 1).unwrap();
    s.shortcuts.clear();
    let before = s.digest();
    assert!(garden.apply(&mut s).is_err());
    assert_eq!(before, s.digest());
    assert_eq!(garden.missing(&s).len(), 1);
    // Sold or consumed references persist without recreating the item.
    let mut away = PlayState::load(&dir, &p.instantiate(p.resolve("LI_Crafting")?)?.scene)?;
    away.restore(away.crossing_snapshot(&s)?)?;
    assert_eq!(away.hero.bag.count(&water), 0);
    assert!(away.loadouts.sets[0].is_some());
    away.hero
        .bag
        .add_item(&water, 1, &away.book.catalog)
        .unwrap();
    garden.apply(&mut away)?;
    assert_eq!(away.active_loadout(), Some(0));
    assert_eq!(away.shortcuts.get(&1), Some(&water));
    assert_eq!(away.hero.bag.count(&other), 1);
    let mut bad = garden.clone();
    bad.gear[2] = Some(other.clone());
    assert!(bad.validate(&away).is_err());
    let mut bad = garden.clone();
    bad.bar[7] = Some(water.clone());
    assert!(bad.validate(&away).is_err());
    let mut bad = s.loadouts.clone();
    bad.sets[3] = Some(garden.clone());
    assert!(bad.validate(&s).is_err());
    let mut json = serde_json::to_value(s.snapshot()).unwrap();
    json["loadouts"]["sets"][0]["gear"][0] = serde_json::json!("unknown");
    assert!(
        fresh()?
            .restore(serde_json::from_value(json).unwrap())
            .is_err()
    );
    Ok(())
}
