// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_Crafting::Craft Item by Action Type, Add Item to Output and
//! Remove Item Or Slot From Queue On Slot Index. Station stock is debited at
//! enqueue. Jobs hold exact inputs until delivery or successful cancellation.
use super::*;

#[derive(Clone, Debug, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Held {
    id: String,
    amount: u32,
    age: u32,
}

impl Work {
    // Keep the public countdown in total ticks. The next delivery is due
    // just before the remaining time reaches the cost of the trailing batches.
    pub(super) fn next_delivery(&self, seconds: f64) -> u32 {
        if !self.per_batch {
            return self.ticks;
        }
        let tail = (seconds * 120. * f64::from(self.batches.saturating_sub(1))).ceil() as u32;
        self.ticks.saturating_sub(tail)
    }
}

impl PlayState {
    pub(super) fn station_stock(&self, bench: Option<usize>) -> bool {
        bench.is_some() && self.stock_bench == bench
    }

    pub(super) fn craft_bag(&self, bench: Option<usize>) -> &Inventory {
        match bench {
            Some(i) if self.station_stock(bench) => &self.chests[&i],
            _ => &self.hero.bag,
        }
    }

    pub(super) fn toggle_stock(&mut self, i: usize) {
        if self.work.is_some() {
            self.message("Finish or cancel all orders to switch supplies");
            return;
        }
        if self.stock_bench == Some(i) {
            self.stock_bench = None;
            self.message("Use carried ingredients and collect in bag");
        } else {
            self.materialize_store(i);
            self.stock_bench = Some(i);
            self.message("Use station supplies / E outside to collect");
        }
        self.cursor = 0;
    }

    pub(super) fn reserve_stock(&mut self, job: &mut Work) -> Result<(), String> {
        if !self.station_stock(job.bench) {
            return Ok(());
        }
        let i = job.bench.ok_or("Missing station")?;
        let owner = self.objects[i].node;
        let mut bag = self.chests[&i].clone();
        for (id, n) in guidance::requirements(&self.book.recipes[&job.recipe]) {
            let amount = n.checked_mul(job.batches).ok_or("Ingredient overflow")?;
            bag.remove_item(id, amount)
                .map_err(|_| "Missing station supplies")?;
            job.held.push(Held {
                id: id.to_owned(),
                amount,
                age: self.food.stored_age(owner, id),
            });
        }
        if job.held.is_empty() {
            return Err("No payable ingredients".into());
        }
        self.food.prune_store(owner, &bag);
        self.chests.insert(i, bag);
        Ok(())
    }

    pub(super) fn validate_stock(&self, job: &Work) -> bool {
        if !self.station_stock(job.bench) {
            return job.held.is_empty();
        }
        let costs = guidance::requirements(&self.book.recipes[&job.recipe]);
        !job.held.is_empty()
            && costs.len() == job.held.len()
            && costs.into_iter().zip(&job.held).all(|((id, n), held)| {
                id == held.id
                    && n.checked_mul(job.batches) == Some(held.amount)
                    && self.food.valid_held_age(id, held.age)
            })
    }

    /// Refund only if every reserved input fits, even when clearing the full queue.
    pub(super) fn refund_stock(&mut self, which: Option<usize>) -> Result<(), String> {
        let Some(i) = self
            .work
            .as_ref()
            .and_then(|w| w.bench)
            .filter(|i| self.stock_bench == Some(*i))
        else {
            return Ok(());
        };
        let mut bag = self.chests[&i].clone();
        let mut ages = Vec::new();
        for (index, w) in self.work_slots().enumerate() {
            if which.is_some_and(|v| v != index) {
                continue;
            }
            for h in &w.held {
                bag.add_item(&h.id, h.amount, &self.book.catalog)
                    .map_err(|_| "Clear station space for refund")?;
                ages.push((h.id.clone(), h.age));
            }
        }
        self.chests.insert(i, bag);
        for (id, age) in ages {
            self.food.enroll(Some(self.objects[i].node), &id, age);
        }
        Ok(())
    }

    /// Run the same recipe and XP rules on a private bag containing only
    /// paid ingredients. A blocked delivery leaves the job and XP untouched.
    fn deliver_stock(&mut self, work: &Work) -> Result<(), String> {
        let i = work.bench.ok_or("Missing station")?;
        let mut next = self.hero.clone();
        let held_bag = Inventory::new(4096, 1e9);
        let carried = std::mem::replace(&mut next.bag, held_bag);
        for h in &work.held {
            next.bag
                .add_item(&h.id, h.amount, &self.book.catalog)
                .map_err(|e| e.to_string())?;
        }
        let row = &self.book.recipes[&work.recipe];
        next.craft(
            &self.book,
            &work.recipe,
            Quantity::Custom(work.batches),
            Some(self.station(Some(i))),
            row.seconds * f64::from(work.batches),
        )?;
        let mut stock = self.chests[&i].clone();
        let product = row.output.id.as_deref().ok_or("Missing output")?.to_owned();
        let count = row
            .output
            .quantity
            .checked_mul(work.batches)
            .ok_or("Output overflow")?;
        if next.bag.count(&product) != count
            || next.bag.slots.iter().any(|slot| slot.item_id != product)
        {
            return Err("Unexpected station output".into());
        }
        stock
            .add_item(&product, count, &self.book.catalog)
            .map_err(|_| "Clear station space for output")?;
        next.bag = carried;
        let old = std::mem::replace(&mut self.hero, next);
        if let Err(e) = self.item_event(Task::Craft, &product, work.batches) {
            self.hero = old;
            return Err(e);
        }
        // Collection events are issued by the withdrawal, once per paid unit.
        self.food.watch(Some(self.objects[i].node), &stock);
        self.chests.insert(i, stock);
        self.message(format!("Stored {count} x {}", self.label(&product)));
        Ok(())
    }

    pub(super) fn tick_stock(&mut self, mut w: Work) {
        if self.unlit(w.bench) {
            self.work = Some(w);
            return;
        }
        if w.retry > 0 {
            w.retry -= 1;
            self.work = Some(w);
            return;
        }
        let seconds = self.book.recipes[&w.recipe].seconds;
        if w.next_delivery(seconds) > 1 {
            w.ticks -= 1;
            self.work = Some(w);
            return;
        }
        // One indivisible delivery. Never change the held inputs or count
        // before the product, craft event and XP have committed together.
        let mut due = w.clone();
        if w.per_batch {
            due.batches = 1;
            for h in &mut due.held {
                h.amount /= w.batches;
            }
        }
        if let Err(e) = self.deliver_stock(&due) {
            // Retain the order on the final tick. Throttle retries after failure.
            w.retry = 119;
            self.work = Some(w);
            self.message(e);
            return;
        }
        let bench = w.bench;
        let recipe = &due.recipe;
        if w.per_batch {
            for (held, paid) in w.held.iter_mut().zip(&due.held) {
                held.amount -= paid.amount;
            }
            w.batches -= 1;
            w.ticks -= 1;
            w.per_batch = w.batches > 1;
            self.work = Some(w);
        }
        if self.menu == Menu::Craft(bench) {
            self.cursor = self
                .choices()
                .iter()
                .position(|id| id == recipe)
                .unwrap_or(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::Project;

    fn open() -> Result<PlayState, String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&root)?;
        let scene = p.instantiate(p.resolve("LI_Crafting")?)?.scene;
        PlayState::load(&root, &scene)
    }

    #[test]
    #[ignore = "requires mounted Hyper"]
    fn delayed_output_refund_shortage_and_forged_reservations() -> Result<(), String> {
        let mut s = open()?;
        let log = s
            .bindings
            .labels
            .iter()
            .find(|(_, v)| *v == "Wooden_Log")
            .unwrap()
            .0
            .clone();
        let i = s
            .objects
            .iter()
            .enumerate()
            .find(|(i, o)| {
                matches!(o.kind, Kind::Bench(_))
                    && s.store_stock(*i).is_some_and(|b| b.count(&log) == 10)
                    && !s.requires_fuel(*i)
            })
            .unwrap()
            .0;
        s.interact(i)?;
        s.toggle_stock(i);
        let recipe = s
            .choices()
            .into_iter()
            .find(|k| s.label(s.book.recipes[k].output.id.as_deref().unwrap()) == "Wooden Plank")
            .unwrap();
        let output = s.book.recipes[&recipe].output.id.clone().unwrap();
        let stone = s.chests[&i]
            .slots
            .iter()
            .find(|v| v.item_id != log)
            .unwrap()
            .item_id
            .clone();
        let before = s.hero.clone();
        s.start_work(Some(i), &recipe, Quantity::All)?;
        assert_eq!(s.chests[&i].count(&log), 0);
        let saved = s.snapshot();
        assert!(s.work.as_ref().unwrap().per_batch);
        for flag in 0..6 {
            let mut json = serde_json::to_value(&saved).unwrap();
            match flag {
                0 => json["work"]["held"][0]["amount"] = 0.into(),
                1 => json["work"]["held"][0]["age"] = 1.into(),
                2 => json["work"]["held"][0]["id"] = stone.clone().into(),
                3 => json["stock_bench"] = serde_json::Value::Null,
                4 => json["work"]["ticks"] = 2400.into(),
                _ => json["work"]["retry"] = 1.into(),
            }
            let mut candidate = open()?;
            assert!(
                candidate
                    .restore(serde_json::from_value(json).unwrap())
                    .is_err()
            );
        }
        // Checkpoints written before per-batch delivery finish the
        // in-flight transaction on their original, single deadline.
        let mut prior = serde_json::to_value(&saved).unwrap();
        prior["work"].as_object_mut().unwrap().remove("per_batch");
        let mut legacy = open()?;
        legacy.restore(serde_json::from_value(prior).unwrap())?;
        for _ in 0..2999 {
            legacy.tick_queue(Vec3::ZERO);
        }
        assert_eq!(legacy.chests[&i].count(&output), 0);
        assert_eq!(legacy.hero, before);
        legacy.tick_queue(Vec3::ZERO);
        assert_eq!(legacy.chests[&i].count(&output), 20);
        s.toggle_stock(i);
        assert!(s.station_stock(Some(i)));
        // Simulate a packed destination after a paid job starts.
        let normal = s.chests[&i].max_slots;
        s.chests.get_mut(&i).unwrap().max_slots = 1;
        for _ in 0..3000 {
            s.tick_queue(Vec3::ZERO);
        }
        assert_eq!(s.hero, before);
        assert_eq!(s.work.as_ref().unwrap().retry, 119);
        assert_eq!(s.work.as_ref().unwrap().ticks, 2401);
        assert_eq!(s.chests[&i].count(&output), 0);
        s.menu(Menu::Queue(true));
        s.queue_input(PlayInput {
            confirm: true,
            ..Default::default()
        });
        assert!(s.work.is_some());
        assert_eq!(s.chests[&i].count(&log), 0);
        s.chests.get_mut(&i).unwrap().max_slots = normal;
        s = snapshot::roundtrip(&s, "LI_Crafting");
        for _ in 0..120 {
            s.tick_queue(Vec3::ZERO);
        }
        assert_eq!(s.chests[&i].count(&output), 4);
        assert_eq!(s.work.as_ref().unwrap().batches, 4);
        for _ in 0..2400 {
            s.tick_queue(Vec3::ZERO);
        }
        assert_eq!(s.chests[&i].count(&output), 20);
        assert_eq!(s.hero.bag, before.bag);
        assert_ne!(s.hero.xp, before.xp);
        assert_eq!(s.hero.xp, legacy.hero.xp);
        assert!(s.work.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires mounted Hyper"]
    fn station_fuel_ui_restore_exhausted_resume_and_cancel() -> Result<(), String> {
        let mut s = open()?;
        let name = |label: &str| {
            s.bindings
                .labels
                .iter()
                .find(|(_, n)| n.as_str() == label)
                .unwrap()
                .0
                .clone()
        };
        let stick = name("Stick");
        let fish = name("Raw_Fish");
        let meal = name("Cooked_Fish");
        let recipe = s
            .book
            .recipes
            .iter()
            .find(|(_, r)| r.output.id.as_ref() == Some(&meal))
            .unwrap()
            .0
            .clone();
        let i = s
            .objects
            .iter()
            .enumerate()
            .find(|(i, o)| {
                matches!(&o.kind,Kind::Bench(tag)
            if s.book.recipes[&recipe].stations.contains(tag))
                    && s.requires_fuel(*i)
                    && s.store_stock(*i).is_none()
            })
            .unwrap()
            .0;
        let feet = s.objects[i].pos;
        s.hero.bag.add_item(&stick, 2, &s.book.catalog).unwrap();
        s.hero.bag.add_item(&fish, 1, &s.book.catalog).unwrap();
        let transfer = |s: &mut PlayState, id: &str| -> Result<(), String> {
            s.step(
                feet,
                PlayInput {
                    alternate: true,
                    ..Default::default()
                },
            );
            if s.menu == Menu::Storage(i, false) {
                s.step(
                    feet,
                    PlayInput {
                        alternate: true,
                        ..Default::default()
                    },
                );
            }
            assert_eq!(s.menu, Menu::Storage(i, true));
            let row = s.choices().iter().position(|k| k == id).ok_or("No stack")?;
            s.step(
                feet,
                PlayInput {
                    single: true,
                    confirm: true,
                    selected: Some((row + 1) as u8),
                    ..Default::default()
                },
            );
            s.step(
                feet,
                PlayInput {
                    back: true,
                    ..Default::default()
                },
            );
            Ok(())
        };
        transfer(&mut s, &stick)?;
        transfer(&mut s, &fish)?;
        let use_key = PlayInput {
            use_object: true,
            ..Default::default()
        };
        let power = PlayInput {
            craft: true,
            ..Default::default()
        };
        let stock = PlayInput {
            single: true,
            ..power
        };
        s.step(feet, use_key);
        s.step(feet, stock);
        assert!(s.rows()[0].1.starts_with("Store · K ignite · Stick"));
        s.step(feet, power);
        assert_eq!(s.station_fuel(), Some((true, 1., 15.)));
        for _ in 0..1700 {
            s.step(feet, PlayInput::default());
        }
        let owner = s.objects[i].node;
        let age = s.food.stored_age(owner, &fish);
        assert!(age > 0);
        s.start_work(Some(i), &recipe, Quantity::One)?;
        s = snapshot::roundtrip(&s, "LI_Crafting");
        assert!(s.rows()[0].1.contains("K stop"));
        for _ in 0..150 {
            s.step(feet, PlayInput::default());
        }
        assert_eq!(s.station_fuel(), Some((false, 0., 0.)));
        s = snapshot::roundtrip(&s, "LI_Crafting");
        assert!(s.rows()[0].1.contains("Off"));
        assert_eq!(s.work.as_ref().unwrap().ticks, 500);
        assert_eq!(s.chests[&i].count(&fish), 0);
        s.step(
            feet,
            PlayInput {
                back: true,
                ..Default::default()
            },
        );
        transfer(&mut s, &stick)?;
        s.step(feet, use_key);
        s.step(feet, power);
        s.step(
            feet,
            PlayInput {
                single: true,
                alternate: true,
                ..Default::default()
            },
        );
        s.step(
            feet,
            PlayInput {
                confirm: true,
                ..Default::default()
            },
        );
        assert!(s.work.is_none());
        assert_eq!(s.chests[&i].count(&fish), 1);
        assert!(s.food.stored_age(owner, &fish) >= age);
        assert_eq!(s.chests[&i].count(&meal), 0);
        assert_eq!(s.chests[&i].count(&stick), 0);
        assert!(s.hero.bag.slots.is_empty());
        Ok(())
    }
}
