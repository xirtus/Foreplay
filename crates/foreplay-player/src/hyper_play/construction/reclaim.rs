// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_CH_BuildingSystem_Base::Add buildable items stored to
//! inventory based on refurbish rate (Hyper, graph 4). Completed builds
//! use the ordinary per-unit chance path, never the full-refund override.
use super::*;

impl PlayState {
    fn closest_build(&self, feet: Vec3) -> Option<usize> {
        let point = feet + Vec3::Y;
        self.construction
            .placed
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let d = ((point - Vec3::from_array(b.center)).abs() - Vec3::from_array(b.extent))
                    .max(Vec3::ZERO)
                    .length_squared();
                (d < 9.).then_some((d, i))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, i)| i)
    }

    /// Stable replay draws for each unit already paid. Keying by
    /// material and transform keeps cancellation and save/load from rerolling.
    pub(in crate::hyper_play) fn refund(&self, i: usize) -> Result<Vec<(&str, u32)>, String> {
        let b = self
            .construction
            .placed
            .get(i)
            .ok_or("No nearby construction")?;
        let rate = self.construction.records[&b.blueprint]
            .reclaim
            .ok_or("Cannot reclaim this structure")?;
        if self.lit_stations().any(|(id, _)| id == b.node(i)) {
            return Err("Turn off the station first".into());
        }
        if self.work.is_some() {
            return Err("Finish crafting first".into());
        }
        if self
            .chests
            .iter()
            .any(|(&k, bag)| self.objects[k].node == b.node(i) && !bag.slots.is_empty())
        {
            return Err("Empty this storage first".into());
        }
        let mut state = 0xcbf29ce484222325u64;
        for byte in b
            .blueprint
            .bytes()
            .chain(b.transform.iter().flat_map(|v| v.to_le_bytes()))
        {
            state = (state ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        let mut returns = vec![];
        for cost in &self.book.building[&b.blueprint] {
            let id = cost.id.as_deref().ok_or("unresolved construction cost")?;
            let mut kept = 0;
            for _ in 0..cost.quantity {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut bits = state;
                bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
                bits ^= bits >> 31;
                let sample = (bits >> 11) as f64 / (1u64 << 53) as f64;
                kept += u32::from(sample < rate);
            }
            if kept > 0 {
                returns.push((id, kept));
            }
        }
        Ok(returns)
    }

    pub(in crate::hyper_play) fn reclaim_rows(&self, i: usize) -> Vec<(String, String)> {
        let b = &self.construction.placed[i];
        let name = self.construction.records[&b.blueprint]
            .name
            .replace('_', " ");
        let mut rows = vec![
            ("Construction".into(), "Reclaim".into()),
            (format!("> {name}"), "Remove".into()),
        ];
        match self.refund(i) {
            Ok(v) if v.is_empty() => rows.push(("No materials returned".into(), String::new())),
            Ok(v) => rows.extend(
                v.into_iter()
                    .map(|(id, n)| (self.label(id), format!("+{n}"))),
            ),
            Err(e) => rows.push((e, String::new())),
        }
        rows.push(("Interact again".into(), "Back cancels".into()));
        rows
    }
    pub(in crate::hyper_play) fn reclaim_input(&mut self, feet: Vec3, input: PlayInput) -> bool {
        match self.menu {
            Menu::Build if input.use_object => {
                let Some(i) = self.closest_build(feet) else {
                    self.message("Move within 3 m of your construction");
                    return true;
                };
                if let Err(e) = self.refund(i) {
                    self.message(e);
                } else {
                    self.menu(Menu::Reclaim(i, false));
                }
            }
            Menu::Reclaim(i, armed) => {
                if self.closest_build(feet) != Some(i) || input.build {
                    self.menu(Menu::Walk);
                    self.message("Reclaim cancelled");
                } else if !input.use_object {
                    self.menu(Menu::Reclaim(i, true));
                } else if armed && let Err(e) = self.reclaim(i) {
                    self.menu(Menu::Build);
                    self.message(e);
                }
            }
            _ => return false,
        }
        true
    }

    fn reclaim(&mut self, i: usize) -> Result<(), String> {
        let mut bag = self.hero.bag.clone();
        let mut count = 0;
        for (id, n) in self.refund(i)? {
            bag.add_item(id, n, &self.book.catalog)
                .map_err(|_| "Make room in inventory first")?;
            count += n;
        }
        // All checks have passed. Only generated benches, chests and wells
        // follow this index. No active order or other menu can own one here.
        let placed = &mut self.construction.placed;
        for (idx, b) in placed.iter_mut().enumerate() {
            b.slot.get_or_insert(idx as u8);
        }
        let node = placed.remove(i).node(i);
        self.supplies.built_bins.remove(&node);
        if let Some(removed) = self.objects.iter().position(|o| o.node == node) {
            self.objects.remove(removed);
            self.cycle.removed(removed);
            self.fuel.removed(removed);
            let shift = |old: usize| match old.cmp(&removed) {
                std::cmp::Ordering::Less => Some(old),
                std::cmp::Ordering::Equal => None,
                std::cmp::Ordering::Greater => Some(old - 1),
            };
            self.stock_bench = self.stock_bench.and_then(shift);
            self.near = self.near.and_then(shift);
            self.chests = std::mem::take(&mut self.chests)
                .into_iter()
                .filter_map(|(k, v)| Some((shift(k)?, v)))
                .collect();
        }
        self.construction.candidates.clear();
        self.hero.bag = bag;
        self.menu(Menu::Walk);
        self.message(format!("Reclaimed {count} units"));
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn reclaim_preserves_other_store_ids_and_rejects_invalid_state() {
    use crate::hyper::{Project, session::Campaign};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    let mut c = Campaign::open(&dir, &p, p.showcase, Some("1867")).unwrap();
    let s = &mut c.play;
    let key = s
        .build_choices()
        .into_iter()
        .find(|k| s.build_row(k).0 == "Storage Chest Small")
        .unwrap();
    let material = s.book.building[&key][0].id.clone().unwrap();
    let initial = s.generated_index();
    let bin = s
        .objects
        .iter()
        .position(|o| s.supplies.is_bin(o.node))
        .unwrap();
    s.open_store(bin);
    let bin_contents = s.chests[&bin].clone();
    assert!(!bin_contents.slots.is_empty());
    // Isolate index compaction on real terrain with exactly three fixture
    // costs. The continuous workshop replay earns its materials in-game.
    for line in &s.book.building[&key] {
        s.hero
            .bag
            .add_item(
                line.id.as_ref().unwrap(),
                line.quantity * 3,
                &s.book.catalog,
            )
            .unwrap();
    }
    let place = |s: &mut PlayState| {
        s.menu(Menu::Build);
        for n in 0..36 {
            s.build_focus(
                c.player.position,
                Quat::from_rotation_y(n as f32 * std::f32::consts::TAU / 36.) * Vec3::X,
                &c.floor,
            );
            if s.place(&key).is_ok() {
                return;
            }
        }
        panic!("no supported chest site");
    };
    place(s);
    place(s);
    let first = s.objects[initial].node;
    let second = s.objects[initial + 1].node;
    let pos = s.objects[initial].pos;
    s.menu(Menu::Bag);
    let (id, label) = s.inspection().unwrap();
    assert_eq!(label, s.label(&id));
    assert_eq!(s.choices()[0], id);
    s.menu(Menu::Storage(initial + 1, true));
    s.confirm(&material, false).unwrap();
    assert_eq!(s.inspection(), None);
    let contents = s.chests[&(initial + 1)].clone();
    assert!(!contents.slots.is_empty());
    assert!(s.refund(1).is_err());
    let use_key = PlayInput {
        use_object: true,
        ..Default::default()
    };
    s.menu(Menu::Build);
    s.step(pos, use_key);
    let preview = s.rows();
    assert_eq!(s.menu, Menu::Reclaim(0, false));
    s.step(
        pos,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    assert!(s.walking() && s.build_draws().len() == 2);
    s.menu(Menu::Build);
    s.step(pos, use_key);
    assert_eq!(s.rows(), preview);
    s.step(pos + Vec3::X * 10., PlayInput::default());
    assert!(s.walking() && s.build_draws().len() == 2);
    let mut bad = serde_json::to_value(s.snapshot()).unwrap();
    bad["buildings"][0][1]["slot"] = serde_json::json!(0);
    assert!(
        PlayState::load(&dir, &c.world.scene)
            .unwrap()
            .restore(serde_json::from_value(bad).unwrap())
            .is_err()
    );
    let bag = s.hero.bag.clone();
    s.hero.bag = Inventory::new(0, 0.);
    assert!(!s.refund(0).unwrap().is_empty());
    assert!(s.reclaim(0).is_err());
    assert_eq!(s.objects[initial].node, first);
    assert_eq!(s.chests[&(initial + 1)], contents);
    s.hero.bag = bag;
    s.reclaim(0).unwrap();
    // The optional renewable pickup sits after every generated station.
    // Freezing an active timer must preserve its original actor placement.
    let plant = s.gathering_nodes().find(|id| {
        c.world.scene.nodes[id].class_name == "BP_Pickup_Child_FlowersAndPlants_Mushrooms_C"
    });
    if let Some(node) = plant {
        let eligible = s.start_cycle_tick(false, Some(&c.floor));
        s.taken.insert(node);
        s.finish_cycle_tick(eligible);
        assert_eq!(s.pickup_seconds(node), Some(120.));
        assert_eq!(s.pickup_offset(node), Vec3::ZERO);
        s.freeze_pickups();
    }
    assert_eq!(s.objects[initial].node, second);
    assert_eq!(s.chests[&initial], contents);
    s.menu(Menu::Storage(initial, false));
    s.confirm(&material, false).unwrap();
    place(s);
    assert_eq!(s.objects[initial].node, second);
    assert_ne!(s.objects[initial + 1].node, second);
    let mut restored = PlayState::load(&dir, &c.world.scene).unwrap();
    restored.restore(s.snapshot()).unwrap();
    assert_eq!(restored.digest(), s.digest());
    assert_eq!(restored.objects[initial].node, second);
    assert!(restored.supplies.is_bin(restored.objects[bin + 2].node));
    assert_eq!(restored.chests[&(bin + 2)], bin_contents);
}
