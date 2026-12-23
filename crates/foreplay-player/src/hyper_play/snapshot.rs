// SPDX-License-Identifier: MPL-2.0
//! Campaign V3. Compact mutable state only. Actor indices are valid under the
//! campaign's exact content fingerprint. Rebuild generated interactables before
//! restoring their inventories. The loader supplies a fresh, disposable mount.
use super::*;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlaySnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wayfarer: Option<wayfarer::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cinema: Option<cinema::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    roster: Option<roster::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    social: Option<social::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    avatar: Option<avatar::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    arena: Option<arena::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    food: Option<food::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pack: Option<(u64, Inventory)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fuel: Option<fuel::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stock_bench: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guides: Option<guides::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    markers: Option<markers::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    places: Option<places::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompts: Option<prompts::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cycle: Option<pickup_cycle::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    supplies: Option<supplies::Journal>,
    hero: Hero,
    #[serde(default, skip_serializing_if = "false_value")]
    guest_quests: bool,
    #[serde(default, skip_serializing_if = "progress::Display::empty")]
    level_display: progress::Display,
    character: String,
    pad_ticks: u32,
    spent: BTreeMap<String, u32>,
    circuit: (Vec<fixtures::State>, Option<f32>),
    story: (narrative::Journal, Option<usize>),
    survival: (survival::State, [f64; 3]),
    buildings: (Vec<construction::Built>, u8),
    used: BTreeSet<(NodeId, String, usize)>,
    chests: BTreeMap<usize, Inventory>,
    shops: BTreeMap<usize, Inventory>,
    taken: BTreeSet<NodeId>,
    near: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focus: Option<NodeId>,
    inside: BTreeSet<usize>,
    menu: Menu,
    cursor: usize,
    work: Option<Work>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    waiting: Vec<Work>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base_class: Option<classes::Selection>,
    #[serde(default, skip_serializing_if = "loadout::Journal::empty")]
    loadouts: loadout::Journal,
    shortcuts: BTreeMap<u8, String>,
    feedback: String,
    age: u16,
}

fn false_value(value: &bool) -> bool {
    !*value
}

impl PlaySnapshot {
    pub(crate) fn total_xp(&self) -> f64 {
        self.hero.xp.values().sum()
    }
    pub(crate) fn character_level(&self) -> u32 {
        self.hero
            .levels
            .get(&self.character)
            .copied()
            .unwrap_or_default()
    }
}

pub(super) fn bag(book: &Workshop, original: &Inventory, saved: &Inventory) -> Result<(), String> {
    if original.max_slots != saved.max_slots
        || original.max_weight != saved.max_weight
        || saved.slots.len() > saved.max_slots
        || saved.slots.iter().any(|v| {
            book.items
                .get(&v.item_id)
                .is_none_or(|item| v.quantity == 0 || v.quantity > item.stack)
        })
        || saved.current_weight(&book.catalog) > saved.max_weight + 1e-6
    {
        return Err("saved inventory bounds".into());
    }
    Ok(())
}
fn stores(
    book: &Workshop,
    current: &BTreeMap<usize, Inventory>,
    saved: &BTreeMap<usize, Inventory>,
) -> Result<(), String> {
    if !current.keys().eq(saved.keys()) {
        return Err("saved container identities".into());
    }
    for (i, v) in saved {
        bag(book, &current[i], v)?;
    }
    Ok(())
}

impl PlayState {
    pub(crate) fn snapshot(&self) -> PlaySnapshot {
        PlaySnapshot {
            wayfarer: self.wayfarer.as_ref().map(|v| v.state),
            cinema: self.cinema.snapshot(),
            roster: self.roster.snapshot(),
            social: self.social.snapshot(),
            avatar: self.avatar.state.clone(),
            arena: self.arena.state,
            food: self.food.snapshot(),
            pack: self.pack.save(),
            fuel: self.fuel.snapshot(),
            stock_bench: self.stock_bench,
            markers: self.markers.state,
            guides: self.guides.state,
            places: self.places.state,
            prompts: self.prompts.state,
            cycle: self.cycle.state,
            supplies: self.supplies.snapshot(),
            hero: self.hero.clone(),
            guest_quests: self.guest_quests,
            level_display: self.progression.display.clone(),
            character: self.progression.character.clone(),
            pad_ticks: self.pad_ticks,
            spent: self.profile.spent.clone(),
            circuit: self.circuit.snapshot(),
            story: self.story.snapshot(),
            survival: self.survival.snapshot(),
            buildings: self.construction.snapshot(),
            used: self.used.clone(),
            chests: self.chests.clone(),
            shops: self.shops.clone(),
            taken: self.taken.clone(),
            near: self.near,
            focus: self
                .near
                .filter(|_| self.focus.manual)
                .map(|i| self.objects[i].node),
            inside: self.inside.clone(),
            menu: self.menu,
            cursor: self.cursor,
            work: self.work.clone(),
            waiting: self.queue.waiting.clone(),
            base_class: self.base_class,
            loadouts: self.loadouts.clone(),
            shortcuts: self.shortcuts.clone(),
            feedback: self.feedback.clone(),
            age: self.age,
        }
    }
    /// Use exclusively on a fresh campaign. Discard the candidate on error.
    pub(crate) fn restore(&mut self, s: PlaySnapshot) -> Result<(), String> {
        self.restore_wayfarer(s.wayfarer)?;
        if s.pad_ticks >= self.practice.interval()
            || s.character != self.progression.character
            || !self.hero.levels.keys().eq(s.hero.levels.keys())
            || s.hero
                .xp
                .iter()
                .any(|(k, v)| !self.hero.levels.contains_key(k) || !v.is_finite() || *v < 0.)
            || !s.total_xp().is_finite()
            || s.character_level() == 0
        {
            return Err("saved level tracks".into());
        }

        self.cinema.restore(s.cinema)?;
        self.roster.restore(s.roster)?;
        self.social.restore(s.social.clone())?;
        self.avatar.restore(s.avatar.clone())?;
        self.arena.restore(s.arena)?;
        self.markers.restore(s.markers)?;
        self.guides.restore(s.guides)?;
        self.places.restore(s.places)?;
        self.prompts.restore(s.prompts)?;
        s.hero.validate_progress(&self.book, &self.play)?;
        let mut slots = BTreeSet::new();
        let mut ids = BTreeSet::new();
        if s.hero.equipped().iter().any(|(k, id)| {
            *k >= 9 || !ids.insert(id) || self.slot_group(id).is_some_and(|v| !slots.insert(v))
        }) {
            return Err("saved equipment slots".into());
        }
        if s.shortcuts.iter().any(|(k, id)| {
            !(1..=9).contains(k)
                || self.play.items.get(id).is_none_or(|p| {
                    !(p.consume || p.equip || p.learn.is_some())
                        || s.hero.bag.count(id) == 0 && !ids.contains(id)
                })
        }) || s.shortcuts.values().collect::<BTreeSet<_>>().len() != s.shortcuts.len()
        {
            return Err("saved shortcut".into());
        }
        // Recompute levels and scaled meter bounds from cumulative XP.
        self.hero.xp = s.hero.xp.clone();
        self.progression.restore_display(s.level_display, &s.hero)?;
        self.settle();
        if self.hero.levels != s.hero.levels {
            return Err("saved level projection".into());
        }
        for (id, amount) in s.spent {
            self.spend_attribute(&id, amount)?;
        }
        let (slots, weight) = self.pack_bonus(s.hero.equipped());
        self.hero.bag.max_slots += slots;
        self.pack.restore(s.pack, &self.book, &s.hero)?;
        self.hero.bag.max_weight += weight - self.pack.reserved(&self.book);
        bag(&self.book, &self.hero.bag, &s.hero.bag)?;
        self.pad_ticks = s.pad_ticks;
        self.hero = s.hero;
        self.guest_quests = s.guest_quests;
        self.room_quests = None;
        self.survival.restore(s.survival)?;
        self.circuit.restore(s.circuit)?;
        self.story.restore(s.story)?;
        self.restore_buildings(s.buildings)?;
        self.restore_supplies(s.supplies)?;
        self.restore_base_stores(&s.chests);
        stores(&self.book, &self.shops, &s.shops)?;
        stores(&self.book, &self.chests, &s.chests)?;
        self.shops = s.shops;
        self.chests = s.chests;
        self.restore_food(s.food)?;
        self.restore_fuel(s.fuel)?;
        if s.stock_bench.is_some_and(|i| {
            !self.stock_enabled()
                || !self.chests.contains_key(&i)
                || !self
                    .objects
                    .get(i)
                    .is_some_and(|o| matches!(o.kind, Kind::Bench(_)))
        }) {
            return Err("Invalid station inventory owner".into());
        }
        self.stock_bench = s.stock_bench;
        for node in &s.taken {
            self.pickup_index(*node)?;
        }
        self.taken = s.taken;
        self.restore_cycle(s.cycle)?;
        if s.used.iter().any(|(node, q, stage)| {
            !self.routes.iter().any(|(i, links)| {
                self.objects[*i].node == *node
                    && links.iter().any(|l| l.quest == *q && l.stage == *stage)
            })
        }) || s
            .near
            .is_some_and(|i| self.objects.get(i).is_none_or(|o| self.taken(o.node)))
            || s.inside.iter().any(|i| {
                !matches!(
                    self.objects.get(*i).map(|o| &o.kind),
                    Some(Kind::Area(_) | Kind::Discover(_))
                )
            })
        {
            return Err("saved actor references".into());
        }
        let bench = |i: usize| matches!(self.objects.get(i).map(|o| &o.kind), Some(Kind::Bench(_)));
        let valid = match s.menu {
            Menu::Market(i, _) => self.shops.contains_key(&i),
            Menu::Queue(_) => s.work.is_some(),
            Menu::Order(o) => o.valid(self),
            Menu::Pack(_) => self.pack.worn(self.hero.equipped()),
            Menu::Storage(i, _) => self.chests.contains_key(&i),
            Menu::Craft(Some(i)) => bench(i),
            Menu::Reclaim(i, _) => s.work.is_none() && self.refund(i).is_ok(),
            _ => true,
        };
        if !valid
            || self.story.active() && s.menu != Menu::Walk
            || self.respawn_seconds().is_some() && (self.story.active() || s.menu != Menu::Walk)
        {
            return Err("saved menu owner".into());
        }
        if !s.waiting.is_empty()
            && s.work.as_ref().is_none_or(|w| {
                s.waiting.len() >= queue::capacity(w.bench)
                    || s.waiting.iter().any(|q| q.bench != w.bench)
            })
        {
            return Err("Invalid crafting queue".into());
        }
        for (i, job) in s.work.iter().chain(&s.waiting).enumerate() {
            let row = self.book.recipes.get(&job.recipe).ok_or("saved recipe")?;
            let cap = ((row.seconds * 120. * f64::from(job.batches)).ceil() as u32).max(1);
            if job.bench.is_some_and(|i| !bench(i))
                || job.retry > 119
                || job.per_batch
                    && (job.batches < 2
                        || job.held.is_empty()
                        || job.next_delivery(row.seconds) == 0)
                || job.retry > 0
                    && (job.held.is_empty() || job.next_delivery(row.seconds) != 1 || i != 0)
                || !self.validate_stock(job)
                || job.batches == 0
                || job.batches > row.queue
                || job.ticks == 0
                || job.ticks > cap
                || i != 0 && job.ticks != cap
                || row.output.id.is_none()
                || row.inputs.iter().any(|v| v.id.is_none())
                || !self.hero.knows(&self.book, &job.recipe)
                || !row.stations.is_empty()
                    && !row.stations.iter().any(|v| v == self.station(job.bench))
            {
                return Err("saved work order".into());
            }
        }
        if let Some(id) = s.focus
            && s.near.is_none_or(|i| self.objects[i].node != id)
        {
            return Err("Invalid focus actor".into());
        }
        self.focus.manual = s.focus.is_some();
        self.focus.choices.clear();
        self.near = s.near;
        self.used = s.used;
        self.inside = s.inside;
        self.menu = s.menu;
        self.work = s.work;
        self.queue.waiting = s.waiting;
        if let Menu::Order(o) = self.menu
            && !o.valid(self)
        {
            return Err("Invalid order context".into());
        }
        if s.cursor >= self.choices().len().max(1) || s.age > 360 || s.feedback.len() > 4096 {
            return Err("saved menu bounds".into());
        }
        self.cursor = s.cursor;
        if s.base_class.is_some_and(|v| !v.valid(self))
            || (s.menu == Menu::Classes && !classes::available(self))
        {
            return Err("Invalid class selection or catalog".into());
        }
        self.base_class = s.base_class;
        s.loadouts.validate(self)?;
        self.loadouts = s.loadouts;
        self.shortcuts = s.shortcuts;
        self.feedback = s.feedback;
        self.age = s.age;
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn roundtrip(s: &PlayState, name: &str) -> PlayState {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = crate::hyper::Project::mount(&path).unwrap();
    let w = project.instantiate(project.resolve(name).unwrap()).unwrap();
    let bytes = serde_json::to_vec(&s.snapshot()).unwrap();
    let mut restored = PlayState::load(&path, &w.scene).unwrap();
    restored
        .restore(serde_json::from_slice(&bytes).unwrap())
        .unwrap();
    assert_eq!(restored.digest(), s.digest());
    assert_eq!(restored.rows(), s.rows());
    assert_eq!(restored.status(), s.status());
    restored
}

#[test]
#[ignore = "requires mounted Hyper"]
fn reject_stale_saved_references_and_impossible_balances() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = crate::hyper::Project::mount(&path).unwrap();
    let w = project
        .instantiate(project.resolve("LI_Interaction").unwrap())
        .unwrap();
    let fresh = || PlayState::load(&path, &w.scene).unwrap();
    let baseline = fresh().snapshot();
    let bad = |edit: fn(&mut PlaySnapshot)| {
        let mut state = baseline.clone();
        edit(&mut state);
        assert!(fresh().restore(state).is_err());
    };
    bad(|v| v.hero.bag.max_slots += 1);
    bad(|v| {
        v.spent.insert("Mana".into(), 1);
    });
    bad(|v| v.menu = Menu::Craft(Some(usize::MAX)));
    bad(|v| v.menu = Menu::Queue(true));
    bad(|v| v.circuit.0.clear());
    bad(|v| v.story.1 = Some(usize::MAX));
    bad(|v| v.survival.1[0] += 0.1);
    bad(|v| v.buildings.1 = 4);
    bad(|v| {
        v.hero.levels.insert(v.character.clone(), 99);
    });
    bad(|v| {
        v.hero.xp.insert(v.character.clone(), -1.);
    });
    bad(|v| {
        v.taken.insert(NodeId::new(u32::MAX, 1).unwrap());
    });
    bad(|v| {
        v.shortcuts.insert(1, "unknown".into());
    });
    let mut raw = serde_json::to_value(&baseline).unwrap();
    raw["unknown"] = true.into();
    assert!(serde_json::from_value::<PlaySnapshot>(raw).is_err());
}

#[test]
#[ignore = "requires mounted Hyper"]
fn reject_forged_queue_waiting_slots() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = crate::hyper::Project::mount(&root)?;
    let world = project.instantiate(project.resolve("LI_Crafting")?)?;
    let fresh = || PlayState::load(&root, &world.scene);
    let mut s = fresh()?;
    s.menu(Menu::Craft(None));
    let key = s
        .choices()
        .into_iter()
        .find(|k| {
            s.book.recipes[k]
                .output
                .id
                .as_ref()
                .is_some_and(|id| s.label(id) == "Minor Stamina Potion")
        })
        .ok_or("Personal recipe")?;
    let input = s.book.recipes[&key].inputs[0]
        .id
        .clone()
        .ok_or("Missing ingredient")?;
    s.hero.bag.add_item(&input, 3, &s.book.catalog).unwrap();
    s.start_work(None, &key, Quantity::One)?;
    assert!(
        serde_json::to_value(s.snapshot())
            .unwrap()
            .get("waiting")
            .is_none()
    );
    fresh()?.restore(s.snapshot())?;
    s.start_work(None, &key, Quantity::One)?;
    fresh()?.restore(s.snapshot())?;
    let bad = |edit: fn(&mut PlaySnapshot)| {
        let mut invalid = s.snapshot();
        edit(&mut invalid);
        assert!(fresh().unwrap().restore(invalid).is_err());
    };
    bad(|v| v.work = None);
    bad(|v| v.waiting[0].ticks -= 1);
    bad(|v| v.waiting[0].bench = Some(0));
    bad(|v| v.waiting.resize(4, v.waiting[0].clone()));
    bad(|v| v.waiting[0].batches = 0);
    Ok(())
}

impl PlayState {
    pub(crate) fn can_paint(&self) -> bool {
        self.can_transfer() && self.near.is_none()
    }
    pub(crate) fn can_transfer(&self) -> bool {
        self.walking()
            && !self.in_room
            && self.wayfarer.is_none()
            && self.work.is_none()
            && self.respawn_seconds().is_none()
            && self.cinematic().is_none()
    }

    /// Prepare a disposable candidate for a tagged transfer. Never transfer
    /// world-specific object indices, station timers or the other map's shops.
    pub(crate) fn crossing_snapshot(&self, from: &Self) -> Result<PlaySnapshot, String> {
        if !self.can_transfer() || !from.can_transfer() {
            return Err("Finish current activity before travel".into());
        }
        let mut here = self.snapshot();
        let source = from.snapshot();
        here.hero = source.hero;
        here.level_display = source.level_display;
        here.pack = source.pack;
        here.spent = source.spent;
        here.base_class = source.base_class;
        here.loadouts = source.loadouts;
        here.shortcuts = source.shortcuts;
        here.survival = source.survival;
        here.food = food::Journal::crossing(here.food, source.food)?;
        here.near = None;
        here.focus = None;
        here.inside.clear();
        here.cursor = 0;
        here.feedback.clear();
        here.age = 0;
        Ok(here)
    }
}
