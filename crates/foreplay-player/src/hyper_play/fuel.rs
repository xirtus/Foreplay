// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_Crafting::Execute on Off Logic, Check To Start Fuel Timer,
//! Fuel Timer and Pause Crafting And Fuel Timers. See ue_hyper_fuel.py.
//! Burn in campaign ticks instead of resampling the 100 Hz source timer.
//! A lit station consumes its own stock, including when its queue is empty.
use super::*;
use serde::Serialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    property_sha256: String,
    version: u8,
    stations: [String; 4],
    fuels: [(String, u32); 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Burn {
    node: NodeId,
    kind: u8,
    ticks: u32,
    lit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    entries: BTreeMap<usize, Burn>,
}

#[derive(Debug, Default)]
pub(super) struct Fuel {
    policy: Option<Policy>,
    source: u64,
    suspended: bool,
    entries: BTreeMap<usize, Burn>,
}

impl Fuel {
    pub(super) fn load(
        root: &Path,
        properties: &str,
        bindings: &Bindings,
        book: &Workshop,
    ) -> Result<Self, String> {
        match root.join("fuel.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "fuel.json")?;
        let p: Policy = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let valid_stations = ["Forge", "Campfire", "Cooking_Pot", "Smelter"]
            .iter()
            .zip(&p.stations)
            .all(|(name, id)| {
                bindings
                    .benches
                    .get(&format!("BP_Interact_Location_Child_{name}_C"))
                    == Some(id)
            });
        let valid_rates = [
            ("Coal_Ore", 60),
            ("Wooden_Log", 60),
            ("Stick", 15),
            ("Wooden_Plank", 35),
        ]
        .iter()
        .zip(&p.fuels)
        .all(|(&(name, duration), (id, ticks))| {
            bindings.labels.get(id).map(String::as_str) == Some(name)
                && book.items.contains_key(id)
                && *ticks == 120 * duration
        });
        if p.version != 1 || p.property_sha256 != properties || !valid_stations || !valid_rates {
            return Err("Invalid station fuel contract".into());
        }
        Ok(Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            policy: Some(p),
            ..Self::default()
        })
    }

    pub(super) fn snapshot(&self) -> Option<Journal> {
        (!self.entries.is_empty()).then(|| Journal {
            source: self.source,
            entries: self.entries.clone(),
        })
    }

    pub(super) fn digest(&self, mut hash: u64) -> u64 {
        if self.entries.is_empty() {
            return hash;
        }
        hash = social::mix(hash, &self.source.to_le_bytes());
        for (&i, burn) in &self.entries {
            hash = social::mix(hash, &(i as u64).to_le_bytes());
            hash = social::mix(hash, &burn.ticks.to_le_bytes());
            hash = social::mix(hash, &[burn.kind, u8::from(burn.lit)]);
        }
        hash
    }

    pub(super) fn removed(&mut self, removed: usize) {
        self.entries = std::mem::take(&mut self.entries)
            .into_iter()
            .filter(|(i, _)| *i != removed)
            .map(|(i, b)| (if i > removed { i - 1 } else { i }, b))
            .collect();
    }
}

impl PlayState {
    pub(super) fn stock_enabled(&self) -> bool {
        !self.fuel.suspended && self.fuel.policy.is_some()
    }
    pub(crate) fn fuel_source(&self) -> u64 {
        self.fuel.source
    }
    pub(crate) fn suspend_fuel(&mut self, legacy: bool) {
        self.fuel.suspended = legacy
    }

    pub(super) fn requires_fuel(&self, i: usize) -> bool {
        !self.fuel.suspended
            && self.fuel.policy.as_ref().is_some_and(|p| {
                self.objects.get(i).is_some_and(
                    |obj| matches!(&obj.kind,Kind::Bench(tag) if p.stations.contains(tag)),
                )
            })
    }

    pub(super) fn restore_fuel(&mut self, journal: Option<Journal>) -> Result<(), String> {
        let Some(journal) = journal else {
            return Ok(());
        };
        let policy = self.fuel.policy.as_ref().ok_or("Station terms missing")?;
        if journal.source != self.fuel.source
            || journal.entries.is_empty()
            || journal.entries.iter().any(|(&i, b)| {
                !self.requires_fuel(i)
                    || self.objects[i].node != b.node
                    || !self.chests.contains_key(&i)
                    || policy
                        .fuels
                        .get(usize::from(b.kind))
                        .is_none_or(|(_, total)| !(1..=*total).contains(&b.ticks))
            })
        {
            return Err("Invalid station fuel state".into());
        }
        self.fuel.entries = journal.entries;
        Ok(())
    }

    pub fn lit_stations(&self) -> impl Iterator<Item = (NodeId, Vec3)> + '_ {
        self.fuel
            .entries
            .iter()
            .filter(|(_, b)| b.lit)
            .map(|(&i, b)| (b.node, self.objects[i].pos))
    }

    /// Lit, remaining fraction and seconds for the *current* unit at the
    /// selected station. More unspent units remain in station storage.
    pub fn station_fuel(&self) -> Option<(bool, f32, f32)> {
        let i = match self.menu {
            Menu::Craft(i) => i?,
            Menu::Storage(i, _) => i,
            Menu::Queue(_) => self.work.as_ref()?.bench?,
            _ => self.near?,
        };
        if !self.requires_fuel(i) {
            return None;
        }
        let Some(b) = self.fuel.entries.get(&i) else {
            return Some((false, 0., 0.));
        };
        let ticks = self.fuel.policy.as_ref()?.fuels[usize::from(b.kind)].1;
        Some((b.lit, b.ticks as f32 / ticks as f32, b.ticks as f32 / 120.))
    }

    fn next_fuel(&self, i: usize) -> Option<usize> {
        let stock = self.store_stock(i)?;
        self.fuel
            .policy
            .as_ref()?
            .fuels
            .iter()
            .position(|(id, _)| stock.count(id) > 0)
    }

    pub(super) fn burner_label(&self, i: usize) -> String {
        if let Some(b) = self.fuel.entries.get(&i) {
            format!(
                "K {} · {:.1}s",
                if b.lit { "stop" } else { "resume" },
                b.ticks as f32 / 120.
            )
        } else if let Some(kind) = self.next_fuel(i) {
            format!(
                "K ignite · {}",
                self.label(&self.fuel.policy.as_ref().unwrap().fuels[kind].0)
            )
        } else {
            "Off · Esc, E to load fuel".into()
        }
    }

    pub(super) fn unlit(&self, bench: Option<usize>) -> bool {
        bench.is_some_and(|i| {
            self.requires_fuel(i) && !self.fuel.entries.get(&i).is_some_and(|b| b.lit)
        })
    }

    fn ignite(&mut self, i: usize) -> Result<(), String> {
        let kind = self
            .next_fuel(i)
            .ok_or("Esc, E to store coal, log, stick or plank")?;
        self.materialize_store(i);
        let (item, ticks) = &self.fuel.policy.as_ref().unwrap().fuels[kind];
        self.chests
            .get_mut(&i)
            .ok_or("No station storage")?
            .remove_item(item, 1)
            .map_err(|e| e.to_string())?;
        if self.menu == Menu::Storage(i, false) {
            self.cursor = self.cursor.min(self.choices().len().saturating_sub(1));
        }
        self.fuel.entries.insert(
            i,
            Burn {
                node: self.objects[i].node,
                kind: kind as u8,
                ticks: *ticks,
                lit: true,
            },
        );
        Ok(())
    }

    pub(super) fn toggle_burner(&mut self, i: usize) {
        if let Some(b) = self.fuel.entries.get_mut(&i) {
            b.lit = !b.lit;
        } else if let Err(e) = self.ignite(i) {
            self.message(e);
            return;
        }
        self.message(if self.unlit(Some(i)) {
            "Station off / remaining fuel saved"
        } else {
            "Station on"
        });
    }

    /// Charge elapsed time after work advances, before any new input.
    /// The final paid tick still counts toward the current order.
    pub(super) fn tick_fuel(&mut self) {
        let mut spent = Vec::new();
        for (&i, b) in &mut self.fuel.entries {
            if b.lit {
                b.ticks -= 1;
                if b.ticks == 0 {
                    spent.push(i);
                }
            }
        }
        for i in spent {
            self.fuel.entries.remove(&i);
            if self.ignite(i).is_err() && self.work.as_ref().is_some_and(|w| w.bench == Some(i)) {
                self.message("Paused / load fuel then K to resume");
            }
        }
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn fuel_stock_priority_pause_exhaustion_and_bad_journals() -> Result<(), String> {
    use crate::hyper::Project;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&root)?;
    let scene = p.instantiate(p.resolve("LI_Crafting")?)?.scene;
    let open = || PlayState::load(&root, &scene);
    let mut s = open()?;
    let station = |e| {
        s.objects
            .iter()
            .position(|o| scene.nodes[&o.node].properties["export_id"] == IrValue::I64(e))
            .unwrap()
    };
    let (i, j) = (station(118), station(119));
    let feet = s.objects[i].pos;
    let name = |label: &str| {
        s.bindings
            .labels
            .iter()
            .find(|(_, v)| v.as_str() == label)
            .unwrap()
            .0
            .clone()
    };
    let raw = name("Raw_Fish");
    let cooked = name("Cooked_Fish");
    let pallet = name("Wooden_Pallet");
    let [(coal, _), (log, _), (stick, _), (plank, _)] =
        s.fuel.policy.as_ref().unwrap().fuels.clone();
    let recipe = s
        .book
        .recipes
        .iter()
        .find(|(_, r)| r.output.id.as_ref() == Some(&cooked))
        .unwrap()
        .0
        .clone();
    let toggle = PlayInput {
        craft: true,
        ..Default::default()
    };
    s.interact(i)?;
    let before = s.digest();
    s.toggle_burner(i);
    assert_eq!(before, s.digest());
    assert!(s.start_work(Some(i), &recipe, Quantity::One).is_err());
    assert_eq!(s.lit_stations().count(), 0);

    // Isolate fuel rules with exact mounted goods. A pallet is combustible
    // in the item table but absent from the station's allowlist.
    s.materialize_store(i);
    for id in [&raw, &pallet, &plank, &log, &coal, &stick] {
        s.hero.bag.add_item(id, 1, &s.book.catalog).unwrap();
    }
    s.move_stock(i, true, &pallet, 1)?;
    s.toggle_burner(i);
    assert!(s.unlit(Some(i)));
    assert_eq!(s.chests[&i].count(&pallet), 1);
    // Deposit in reverse preference to test rule order instead of slot order.
    for id in [&plank, &stick, &log, &coal] {
        s.move_stock(i, true, id, 1)?;
    }
    s.step(feet, toggle);
    assert_eq!(s.station_fuel(), Some((true, 1., 60.)));
    assert_eq!(s.chests[&i].count(&coal), 0);
    assert_eq!(s.chests[&i].count(&log), 1);
    s.start_work(Some(i), &recipe, Quantity::One)?;
    s.step(feet, toggle);
    assert_eq!(s.work.as_ref().unwrap().ticks, 599);
    assert_eq!(s.fuel.entries[&i].ticks, 7199);
    assert_eq!(s.lit_stations().count(), 0);
    let mut reloaded = open()?;
    reloaded.restore(s.snapshot())?;
    assert_eq!(reloaded.digest(), s.digest());
    for _ in 0..100 {
        reloaded.step(feet, PlayInput::default());
    }
    s = reloaded;
    assert_eq!(s.work.as_ref().unwrap().ticks, 599);
    assert_eq!(s.fuel.entries[&i].ticks, 7199);
    s.step(feet, toggle);
    assert_eq!(s.chests[&i].count(&log), 1);
    // Burn without an order. Cancelling the recipe never refunds ignited fuel.
    s.menu(Menu::Queue(false));
    s.step(
        feet,
        PlayInput {
            confirm: true,
            ..Default::default()
        },
    );
    assert!(s.work.is_none());
    assert_eq!(s.hero.bag.count(&raw), 1);
    let mut bad = s.fuel.snapshot().unwrap();
    for (kind, ticks) in [(0, 0), (0, 7201), (4, 1)] {
        let entry = bad.entries.get_mut(&i).unwrap();
        entry.kind = kind;
        entry.ticks = ticks;
        assert!(s.restore_fuel(Some(bad.clone())).is_err());
    }
    let mut bad = s.fuel.snapshot().unwrap();
    bad.entries.get_mut(&i).unwrap().node = s.objects[j].node;
    assert!(s.restore_fuel(Some(bad)).is_err());
    for (kind, ticks) in [(1, 7200), (2, 1800), (3, 4200)] {
        for _ in 0..s.fuel.entries[&i].ticks {
            s.tick_fuel();
        }
        let next = &s.fuel.entries[&i];
        assert_eq!((next.kind, next.ticks), (kind, ticks));
    }
    // The last paid tick still advances the job. No unpaid time advances it.
    for _ in 0..4199 {
        s.tick_fuel();
    }
    s.start_work(Some(i), &recipe, Quantity::One)?;
    for _ in 0..100 {
        s.step(feet, PlayInput::default());
    }
    assert!(s.unlit(Some(i)));
    assert_eq!(s.work.as_ref().unwrap().ticks, 599);
    assert_eq!(s.chests[&i].count(&pallet), 1);
    s.toggle_burner(j);
    assert_eq!(s.chests[&j].count(&log), 9);
    assert!(s.unlit(Some(i)));
    s.move_stock(j, false, &log, 1)?;
    s.move_stock(i, true, &log, 1)?;
    s.toggle_burner(i);
    assert_eq!(s.lit_stations().count(), 2);
    for _ in 0..598 {
        s.step(feet, PlayInput::default());
    }
    assert_eq!(s.hero.bag.count(&cooked), 0);
    s.step(feet, PlayInput::default());
    assert_eq!(s.hero.bag.count(&raw), 0);
    assert_eq!(s.hero.bag.count(&cooked), 1);
    assert_eq!(s.chests[&j].count(&log), 8);
    Ok(())
}
