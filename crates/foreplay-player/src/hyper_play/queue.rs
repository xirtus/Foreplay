// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_Crafting::Add Item To Crafting Queue, Queue Tick,
//! Remove Item Or Slot From Queue On Slot Index and Remove All Items From Queue.
//! Carried orders project ahead and commit on the last tick. Station-owned
//! orders reserve inputs before work and refund them through production.rs.
use super::*;

// AC_Crafting_Abstract defaults to six slots. CH_GDS-C's AC_Crafting_GEN_VARIABLE
// overrides its own inventory to four. See scripts/ue_hyper_queue.py.
pub(super) fn capacity(bench: Option<usize>) -> usize {
    if bench.is_some() { 6 } else { 4 }
}

#[derive(Debug, Default)]
pub(super) struct Queue {
    pub(super) waiting: Vec<Work>,
    pub(super) legacy: bool,
    pub(super) aggregate_stock: bool,
}

impl PlayState {
    pub(crate) fn suspend_batch_delivery(&mut self, legacy: bool) {
        self.queue.aggregate_stock = legacy;
    }
    pub(crate) fn suspend_queue(&mut self, legacy: bool) {
        self.queue.legacy = legacy;
    }
    pub(super) fn work_slots(&self) -> impl Iterator<Item = &Work> {
        self.work.iter().chain(&self.queue.waiting)
    }
    pub(super) fn queue_digest(&self, mut h: u64) -> u64 {
        if let Some(owner) = self.stock_bench {
            h = social::mix(social::mix(h, b"station"), &(owner as u64).to_le_bytes());
            for job in self.work_slots().filter(|w| !w.held.is_empty()) {
                if job.per_batch {
                    h = social::mix(h, b"incremental");
                }
                h = social::mix(h, &serde_json::to_vec(&(&job.held, job.retry)).unwrap());
            }
        }
        for job in &self.queue.waiting {
            h = social::mix(h, b"queue");
            h = social::mix(h, job.recipe.as_bytes());
            h = social::mix(h, &job.ticks.to_le_bytes());
            h = social::mix(h, &job.batches.to_le_bytes());
        }
        h
    }
    pub(super) fn queue_available(&self, bench: Option<usize>) -> Result<(), String> {
        if let Some(head) = &self.work {
            if self.queue.legacy {
                return Err("Already crafting".into());
            }
            if head.bench != bench {
                return Err("Finish work at the other station".into());
            }
            if self.queue.waiting.len() + 1 >= capacity(bench) {
                return Err("Crafting queue full".into());
            }
        }
        Ok(())
    }
    pub(super) fn after_orders(&self, bench: Option<usize>) -> Result<Hero, String> {
        self.queue_available(bench)?;
        let mut preview = self.hero.clone();
        if self.station_stock(bench) {
            preview.bag = self.craft_bag(bench).clone();
            return Ok(preview);
        }
        for item in self.work_slots() {
            let r = &self.book.recipes[&item.recipe];
            preview
                .craft(
                    &self.book,
                    &item.recipe,
                    Quantity::Custom(item.batches),
                    Some(self.station(bench)),
                    r.seconds * f64::from(item.batches),
                )
                .map_err(|_| "Earlier order needs supplies")?;
        }
        Ok(preview)
    }
    pub(super) fn queue_rows(&self, armed: bool) -> Vec<(String, String)> {
        let Some(head) = &self.work else {
            return vec![];
        };
        let count = 1 + self.queue.waiting.len();
        let mut rows = vec![(
            if armed {
                "Clear queue?"
            } else {
                "Crafting queue"
            }
            .into(),
            format!("{count}/{} slots", capacity(head.bench)),
        )];
        for (index, job) in self.work_slots().enumerate() {
            let row = &self.book.recipes[&job.recipe];
            let output = &row.output;
            let name = self.label(output.id.as_deref().unwrap_or_default());
            let qty = output.quantity.saturating_mul(job.batches);
            rows.push((
                format!(
                    "{}{} {name}",
                    if index == self.cursor { ">" } else { " " },
                    index + 1
                ),
                if job.retry > 0 {
                    format!("x{qty} · Retrying")
                } else if job.per_batch && index == 0 {
                    format!(
                        "x{qty} · next {:.1}s",
                        job.next_delivery(row.seconds) as f32 / 120.
                    )
                } else {
                    format!(
                        "x{qty} · {:.1}s{}",
                        job.ticks as f32 / 120.,
                        if index == 0 { " now" } else { "" }
                    )
                },
            ));
        }
        rows
    }
    fn promote(&mut self) {
        self.work = if self.queue.waiting.is_empty() {
            None
        } else {
            Some(self.queue.waiting.remove(0))
        };
    }
    fn return_to_recipe(&mut self, bench: Option<usize>, key: &str) {
        self.menu(Menu::Craft(bench));
        self.cursor = self.choices().iter().position(|id| id == key).unwrap_or(0);
    }
    // A timer can finish while Clear is armed. Consume that input frame and
    // disarm the prompt so it can never confirm against a different head.
    pub(super) fn tick_queue(&mut self, feet: Vec3) -> bool {
        let Some(head) = &self.work else {
            return false;
        };
        let station = head.bench;
        let managing = matches!(self.menu, Menu::Queue(_));
        let key = managing.then(|| head.recipe.clone());
        if let Err(e) = self.tick_work(feet) {
            self.queue.waiting.clear();
            if managing {
                self.menu(Menu::Walk);
            }
            self.message(e);
            return managing;
        }
        if self.work.is_some() {
            return false;
        }
        self.promote();
        if let Some(key) = key {
            if self.work.is_none() {
                self.return_to_recipe(station, &key);
            } else {
                self.menu = Menu::Queue(false);
                self.cursor = self.cursor.saturating_sub(1);
            }
        }
        managing
    }
    pub(super) fn queue_input(&mut self, input: PlayInput) -> bool {
        if let Menu::Craft(i) = self.menu
            && input.alternate
            && input.single
            && !self.queue.legacy
        {
            if self.work.as_ref().is_some_and(|w| w.bench == i) {
                self.menu(Menu::Queue(false));
            } else {
                self.message("No orders here");
            }
            return true;
        }
        let Menu::Queue(armed) = self.menu else {
            return false;
        };
        let Some(head) = self.work.as_ref() else {
            self.menu(Menu::Walk);
            return true;
        };
        let bench = head.bench;
        if input.back {
            if armed {
                self.menu = Menu::Queue(false);
            } else {
                let key = head.recipe.clone();
                self.return_to_recipe(bench, &key);
            }
            return true;
        }
        if armed {
            if input.confirm && !input.single {
                let key = head.recipe.clone();
                if let Err(e) = self.refund_stock(None) {
                    self.menu = Menu::Queue(false);
                    self.message(e);
                    return true;
                }
                self.work = None;
                self.queue.waiting.clear();
                self.return_to_recipe(bench, &key);
                self.message("Queue cleared");
            }
            return true;
        }
        let len = 1 + self.queue.waiting.len();
        if input.next {
            self.cursor = (self.cursor + 1) % len;
        }
        if input.previous {
            self.cursor = (self.cursor + len - 1) % len;
        }
        if let Some(slot) = input.selected {
            if !(1..=len).contains(&usize::from(slot)) {
                return true;
            }
            self.cursor = usize::from(slot - 1);
        }
        if input.confirm {
            if input.single {
                self.menu = Menu::Queue(true);
                return true;
            }
            let key = head.recipe.clone();
            if let Err(e) = self.refund_stock(Some(self.cursor)) {
                self.message(e);
                return true;
            }
            if self.cursor == 0 {
                self.promote();
                if self.work.is_none() {
                    self.return_to_recipe(bench, &key);
                }
            } else {
                self.queue.waiting.remove(self.cursor - 1);
                self.cursor = self.cursor.min(self.queue.waiting.len());
            }
            self.message("Order cancelled");
        }
        true
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_personal_queue_atomic_cancel_and_transition() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = crate::hyper::Project::mount(&dir)?;
    let map = project.instantiate(project.showcase)?;
    let mut s = PlayState::load(&dir, &map.scene)?;
    s.menu(Menu::Craft(None));
    let recipe = s
        .choices()
        .into_iter()
        .find(|k| {
            s.book.recipes[k]
                .output
                .id
                .as_ref()
                .is_some_and(|id| s.label(id) == "Minor Stamina Potion")
        })
        .ok_or("Missing personal recipe")?;
    let output = s.book.recipes[&recipe]
        .output
        .id
        .clone()
        .ok_or("No output")?;
    let id = s.book.recipes[&recipe].inputs[0]
        .id
        .clone()
        .ok_or("Missing input")?;
    s.hero.bag.add_item(&id, 4, &s.book.catalog).unwrap();
    let before = s.hero.bag.clone();
    let xp = s.hero.xp.clone();
    for _ in 0..4 {
        s.start_work(None, &recipe, Quantity::One)?;
    }
    assert!(s.start_work(None, &recipe, Quantity::One).is_err());
    assert!(s.queue_available(Some(0)).is_err());
    let confirm = PlayInput {
        confirm: true,
        ..Default::default()
    };
    let clear = PlayInput {
        single: true,
        ..confirm
    };
    s.menu(Menu::Queue(false));
    assert!(s.queue_input(clear));
    assert!(s.queue_input(clear));
    assert_eq!(s.work_slots().count(), 4);
    assert!(s.queue_input(confirm));
    assert_eq!(s.work_slots().count(), 0);
    assert_eq!(s.hero.bag, before);
    assert_eq!(s.hero.xp, xp);
    s.start_work(None, &recipe, Quantity::Custom(3))?;
    assert!(s.start_work(None, &recipe, Quantity::Custom(2)).is_err());
    s.start_work(None, &recipe, Quantity::One)?;
    s.menu(Menu::Queue(true));
    s.work.as_mut().unwrap().ticks = 1;
    s.step(Vec3::ZERO, confirm);
    assert_eq!(s.menu, Menu::Queue(false));
    assert_eq!(s.hero.bag.count(&output), 3);
    assert_eq!(s.work_slots().count(), 1);
    s.hero.bag.remove_item(&id, 1).unwrap();
    s.work.as_mut().unwrap().ticks = 1;
    let xp = s.hero.xp.clone();
    s.step(Vec3::ZERO, PlayInput::default());
    assert!(s.work.is_none());
    assert_eq!(s.hero.xp, xp);
    assert_eq!(s.hero.bag.count(&output), 3);
    Ok(())
}
