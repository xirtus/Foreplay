// SPDX-License-Identifier: MPL-2.0
//! Local, deterministic interaction layer over the mounted IR. Mirrors the data
//! contracts of AC_Crafting_C, AC_CH_Vendor_C and BP_QuestArea_C. See
//! scripts/ue_hyper_interactions.py and docs/ports/hyper-gamedev-suite/items.md.
mod accessories;
mod backpack;
pub use backpack::{BackpackCell, BackpackPanel};
mod arena;
mod food;
mod fuel;
pub mod guild;
mod loadout;
mod market;
pub use classes::ClassPanel;
use wayfarer::classes;
mod rarity;
pub use loadout::{LoadoutPanel, LoadoutRow};
pub use rarity::Rarity;
mod footsteps;
pub use footsteps::{Footing, StepSurface};
mod guides;
mod markers;
pub use guides::GuidePrompt;
mod orders;
mod pickup_cycle;
mod production;
mod queue;
pub use markers::QuestMarker;
mod places;
pub mod wayfarer;
pub use places::DiscoveredPlace;
mod prompts;
pub use prompts::InformationPrompt;
mod avatar;
mod construction;
mod field;
mod field_tools;
pub use field::{FieldHint, FieldKind, FieldSite};
pub use field_tools::FieldTool;
mod fixtures;
mod focus;
mod presentation;
pub use presentation::ActionView;
mod guidance;
pub use fixtures::{FixtureRole, FixtureState};
pub use guidance::{Guidance, RecipeInspection};
mod narrative;
pub use narrative::{InformationBeacon, NarrativePanel};
pub mod navigation;
mod profile;
mod progress;
pub use progress::LevelTransition;
mod routes;
mod shared_quests;
pub use shared_quests::{ROOM_QUEST_LIMIT, RoomQuestAction, RoomQuestJournal};
mod cinema;
mod snapshot;
pub use cinema::Cinematic;
mod loading;
mod perspective;
mod roster;
pub(crate) mod social;
mod supplies;
mod survival;
mod water;
use bevy_math::Vec3;
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_rpg::{
    Inventory,
    hyper_items::{
        Workshop,
        play::{Event, Hero, Play, Quantity, Task, Trade},
    },
};
use serde::Deserialize;
pub(crate) use snapshot::PlaySnapshot;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
pub use survival::ConditionView;
use survival::{Pad, Survival};

#[derive(Debug, Default, Clone, Copy)]
pub struct PlayInput {
    pub use_object: bool,
    pub alternate: bool,
    pub previous: bool,
    pub next: bool,
    pub confirm: bool,
    pub single: bool,
    pub back: bool,
    pub inventory: bool,
    pub quests: bool,
    pub craft: bool,
    pub build: bool,
    pub guest: bool,
    pub profile: bool,
    pub selected: Option<u8>,
}

type Labels = BTreeMap<String, String>;
#[derive(Debug, Deserialize)]
struct Bindings {
    schema: String,
    benches: Labels,
    vendors: Labels,
    triggers: Labels,
    labels: Labels,
    tags: BTreeMap<String, Vec<String>>,
    stock: BTreeMap<String, BTreeMap<String, u32>>,
    portable: String,
}

#[derive(Debug, Clone)]
enum Kind {
    Pickup(String, u32),
    Bench(String),
    Shop,
    Well(bool),
    Chest,
    Objective,
    Fixture(usize),
    Experience(String, f64),
    Pad(Pad),
    Area(String),
    Discover(String),
}
#[derive(Debug)]
struct Object {
    node: NodeId,
    pos: Vec3,
    kind: Kind,
}
#[derive(Debug, Clone, Copy, Eq, PartialEq, serde::Serialize, Deserialize)]
enum Menu {
    Walk,
    Bag,
    Profile(bool),
    Build,
    Reclaim(usize, bool),
    Quests,
    Craft(Option<usize>),
    Market(usize, bool),
    Order(orders::Order),
    Queue(bool),
    Storage(usize, bool),
    Pack(bool),
    Loadouts,
    Classes,
}
#[derive(Debug, Clone, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Work {
    bench: Option<usize>,
    recipe: String,
    ticks: u32,
    batches: u32,
    // Old checkpoints retain aggregate delivery for existing orders only.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    per_batch: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    held: Vec<production::Held>,
    #[serde(default, skip_serializing_if = "is_zero_retry")]
    retry: u8,
}

fn is_zero_retry(value: &u8) -> bool {
    *value == 0
}

#[derive(Debug)]
pub struct PlayState {
    wayfarer: Option<wayfarer::Wayfarer>,
    book: Workshop,
    circuit: fixtures::Circuit,
    cycle: pickup_cycle::Cycle,
    fuel: fuel::Fuel,
    food: food::Food,
    pack: backpack::Pack,
    market: market::Market,
    walkway: footsteps::Walkway,
    markers: markers::Markers,
    guides: guides::Guides,
    places: places::Places,
    prompts: prompts::Prompts,
    arena: arena::Arena,
    avatar: avatar::Exhibits,
    supplies: supplies::Supplies,
    cinema: cinema::Cinema,
    perspective: perspective::Control,
    portal: loading::Portal,
    roster: roster::Roster,
    social: social::Social,
    wearables: BTreeMap<String, u8>,
    fitting_pads: BTreeSet<NodeId>,
    in_room: bool,
    field_tools: field_tools::Tools,
    accessories: accessories::Accessories,
    story: narrative::Story,
    play: Play,
    room_quests: Option<RoomQuestJournal>,
    guest_quests: bool,
    bindings: Bindings,
    hero: Hero,
    profile: profile::Profile,
    practice: profile::Practice,
    pad_ticks: u32,
    survival: Survival,
    progression: progress::Progression,
    scaling: progress::Scaling,
    construction: construction::Construction,
    routes: BTreeMap<usize, Vec<routes::Route>>,
    callbacks: Labels,
    used: BTreeSet<(NodeId, String, usize)>,
    chests: BTreeMap<usize, Inventory>,
    objects: Vec<Object>,
    shops: BTreeMap<usize, Inventory>,
    taken: BTreeSet<NodeId>,
    near: Option<usize>,
    focus: focus::Focus,
    reach: Option<(u8, Vec3, bool)>,
    inside: BTreeSet<usize>,
    menu: Menu,
    cursor: usize,
    work: Option<Work>,
    queue: queue::Queue,
    stock_bench: Option<usize>,
    shortcuts: BTreeMap<u8, String>,
    base_class: Option<classes::Selection>,
    loadouts: loadout::Journal,
    rarity: rarity::Palette,
    feedback: String,
    age: u16,
}

fn read(root: &Path, file: &str) -> Result<String, String> {
    let path = root.join(file);
    let meta = path
        .symlink_metadata()
        .map_err(|_| format!("missing {file}"))?;
    if !meta.is_file() || meta.len() > 16 << 20 {
        return Err(format!("invalid {file}"));
    }
    std::fs::read_to_string(path).map_err(|_| format!("cannot read {file}"))
}

impl PlayState {
    pub fn load(archive: &Path, scene: &IrScene) -> Result<Self, String> {
        let book = Workshop::from_json(&read(archive, "items.json")?)?;
        let rarity = rarity::Palette::load(archive, &book)?;
        let play = Play::from_json(&book, &read(archive, "play.json")?)?;
        let bindings: Bindings = serde_json::from_str(&read(archive, "interactions.json")?)
            .map_err(|e| e.to_string())?;
        if bindings.schema != "foreplay.hyper_interactions/1"
            || !book.items.keys().eq(bindings.labels.keys())
            || !book.items.keys().eq(bindings.tags.keys())
        {
            return Err("incompatible gameplay bindings".into());
        }
        let mut survival = Survival::load(&read(archive, "survival.json")?, &book)?;
        let links: routes::Links =
            serde_json::from_str(&read(archive, "routes.json")?).map_err(|e| e.to_string())?;
        if links.schema != "foreplay.hyper_routes/1"
            || !["Traverse", "Swim"]
                .iter()
                .all(|k| links.traversal.contains_key(*k))
            || links.routes.values().flatten().any(|r| {
                play.quests
                    .get(&r.quest)
                    .is_none_or(|q| r.stage >= q.stages.len())
            })
        {
            return Err("incompatible quest routes".into());
        }
        let mut hero = Hero::new(Inventory::new(survival.capacity, survival.weight));
        let progression = progress::Progression::load(&read(archive, "progress.json")?, &mut hero)?;
        let mut practice = profile::Practice::load(archive, &hero)?;
        let mut routes = BTreeMap::new();
        let mut chests = BTreeMap::new();
        let construction = construction::Construction::load(archive, &book)?;
        let circuit = fixtures::Circuit::load(archive, scene)?;
        survival.mount_recovery(archive, circuit.properties())?;
        let attached = circuit
            .interactions()
            .map(|(i, node, _)| (node, i))
            .collect::<BTreeMap<_, _>>();
        let wearables: BTreeMap<String, u8> =
            serde_json::from_str(&read(archive, "motion/wearable-slots.json")?)
                .map_err(|e| e.to_string())?;
        if wearables
            .iter()
            .any(|(k, v)| *v >= 5 || !book.items.contains_key(k))
        {
            return Err("Invalid wearable slot mapping".into());
        }
        let mut shops = BTreeMap::new();
        let mut objects = Vec::new();
        let mut wells = Vec::new();
        let mut fitting_pads = BTreeSet::new();
        for (node, n) in &scene.nodes {
            let Some(IrValue::Vec3(position)) = n.properties.get("position") else {
                continue;
            };
            let pos = Vec3::from_array(*position);
            if !pos.is_finite() {
                return Err("invalid gameplay position".into());
            }
            if n.properties.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            if let Some(kind) = water::well(&n.class_name) {
                wells.push(Object {
                    node: *node,
                    pos,
                    kind,
                });
                continue;
            }
            let identity = match (
                n.properties.get("package_id"),
                n.properties.get("export_id"),
            ) {
                (Some(IrValue::I64(p)), Some(IrValue::I64(e))) => Some((*p, *e)),
                _ => None,
            };
            let key = identity.map(|(p, e)| format!("{p}/{e}"));
            let link = key.as_ref().and_then(|key| links.routes.get(key));
            let cls = &n.class_name;
            let kind = if let Some(IrValue::String(id)) = n.properties.get("item_id") {
                if !book.items.contains_key(id) {
                    continue;
                }
                let quantity = match n.properties.get("quantity") {
                    Some(IrValue::I64(n @ 1..=100000)) => *n as u32,
                    None => 1,
                    _ => return Err("invalid pickup quantity".into()),
                };
                if cls == "BP_Pickup_AndEquip_Pad_C"
                    && identity.is_some_and(|(p, _)| p == 1635)
                    && quantity == 1
                {
                    fitting_pads.insert(*node);
                }
                Kind::Pickup(id.clone(), quantity)
            } else if let Some(kind) = practice.bind(key.as_ref(), *node, pos, cls)? {
                kind
            } else if cls == "BP_Pickup_Experience_C" {
                let (tag, value) = key
                    .as_ref()
                    .and_then(|key| progression.pickups.get(key))
                    .ok_or("missing experience pickup")?;
                Kind::Experience(tag.clone(), *value)
            } else if let Some(bag) = survival.chest(cls, *node, &book)? {
                chests.insert(objects.len(), bag);
                Kind::Chest
            } else if let Some(IrValue::String(s)) = n.properties.get("fields")
                && let Some(pad) = survival.pad(cls, s, identity)?
            {
                Kind::Pad(pad)
            } else if let Some(tag) = bindings.benches.get(cls) {
                Kind::Bench(tag.clone())
            } else if let Some(v) = bindings.vendors.get(cls) {
                let mut bag = Inventory::new(512, 1e9);
                for (id, n) in bindings.stock.get(v).ok_or("missing trade list")? {
                    bag.add_item(id, *n, &book.catalog)
                        .map_err(|e| e.to_string())?;
                }
                shops.insert(objects.len(), bag);
                Kind::Shop
            } else if cls == "BP_QuestArea_C" || cls == "BP_Trigger_DiscoverArea_C" {
                let Some(IrValue::String(s)) = n.properties.get("fields") else {
                    continue;
                };
                let props: serde_json::Value =
                    serde_json::from_str(s).map_err(|e| e.to_string())?;
                let area = cls == "BP_QuestArea_C";
                let field = if area { "Quest Tag" } else { "Area Tag" };
                let Some(id) = props[field]["tag"]
                    .as_str()
                    .and_then(|t| bindings.triggers.get(t))
                else {
                    continue;
                };
                if area {
                    Kind::Area(id.clone())
                } else {
                    Kind::Discover(id.clone())
                }
            } else if let Some(i) = attached.get(node) {
                Kind::Fixture(*i)
            } else if link.is_some() {
                Kind::Objective
            } else {
                continue;
            };
            if let Some(link) = link {
                routes.insert(objects.len(), link.clone());
            }
            objects.push(Object {
                node: *node,
                pos,
                kind,
            });
        }
        // Append new water roles after legacy, index-addressed actors.
        objects.extend(wells);
        let mut supplies =
            supplies::Supplies::load(archive, scene, &mut objects, &book, circuit.properties())?;
        let mut cycle = pickup_cycle::Cycle::load(archive, scene, &objects, circuit.properties())?;
        cycle.gather(
            archive,
            scene,
            &mut objects,
            &book,
            &bindings,
            circuit.properties(),
        )?;
        supplies.inventory_bays(scene, &mut objects)?;
        let accessories = accessories::load(archive, &book, &play)?;
        if scene.nodes.contains_key(&backpack::OWNER) {
            return Err("Reserved portable container clock key".into());
        }
        let pack = backpack::Pack::load(archive, circuit.properties(), &accessories, &book)?;
        let story = narrative::Story::load(archive, scene)?;
        let guides = guides::Guides::load(archive, scene, circuit.properties(), &story)?;
        Ok(Self {
            story,
            guides,
            supplies,
            wayfarer: None,
            cycle,
            walkway: footsteps::Walkway::load(archive, scene, circuit.properties())?,
            market: market::Market::load(archive, circuit.properties())?,
            fuel: fuel::Fuel::load(archive, circuit.properties(), &bindings, &book)?,
            food: food::Food::load(archive, circuit.properties(), &book)?,
            markers: markers::Markers::load(archive, scene, circuit.properties())?,
            places: places::Places::load(archive, scene, circuit.properties())?,
            prompts: prompts::Prompts::load(archive, scene, circuit.properties())?,
            arena: arena::Arena::load(archive, scene, circuit.properties())?,
            avatar: avatar::Exhibits::load(archive, scene, circuit.properties())?,
            cinema: cinema::Cinema::load(archive, scene, circuit.properties())?,
            perspective: perspective::Control::load(scene)?,
            portal: loading::Portal::load(scene)?,
            roster: roster::Roster::load(archive, scene, circuit.properties())?,
            social: social::Social::load(archive, scene, circuit.properties())?,
            circuit,
            wearables,
            fitting_pads,
            in_room: false,
            field_tools: field_tools::load(archive, &book, &play)?,
            accessories,
            pack,
            book,
            play,
            room_quests: None,
            guest_quests: false,
            bindings,
            routes,
            callbacks: links.traversal,
            used: BTreeSet::new(),
            profile: profile::Profile::load(archive, &hero, &survival)?,
            practice,
            pad_ticks: 0,
            hero,
            progression,
            scaling: progress::Scaling::load(&read(archive, "skill-scaling.json")?)?,
            construction,
            survival,
            chests,
            objects,
            shops,
            taken: BTreeSet::new(),
            menu: Menu::Walk,
            near: None,
            reach: None,
            focus: focus::Focus::default(),
            inside: BTreeSet::new(),
            cursor: 0,
            work: None,
            queue: queue::Queue::default(),
            stock_bench: None,
            shortcuts: BTreeMap::new(),
            base_class: None,
            loadouts: loadout::Journal::default(),
            rarity,
            feedback: String::new(),
            age: 0,
        })
    }

    pub fn taken(&self, node: NodeId) -> bool {
        self.taken.contains(&node)
    }
    /// Stable order. Shared-room claims remain monotonic.
    pub fn taken_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.taken.iter().copied()
    }

    /// Mirror the local interaction radius and scene-order tie break, even
    /// when the closest usable object is a non-pickup. Host supplies feet.
    pub fn pickup_claim(&self, feet: Vec3) -> Option<NodeId> {
        let obj = &self.objects[self.nearest_room_object(feet)?];
        matches!(obj.kind, Kind::Pickup(..) | Kind::Experience(..)).then_some(obj.node)
    }
    fn nearest_room_object(&self, feet: Vec3) -> Option<usize> {
        let mut radius = 9.;
        let mut nearest = None;
        for (i, obj) in self.objects.iter().enumerate() {
            let d = feet.distance_squared(obj.pos);
            if d < radius && !self.taken(obj.node) {
                radius = d;
                nearest = Some(i)
            }
        }
        nearest
    }
    fn pickup_index(&self, node: NodeId) -> Result<usize, String> {
        self.objects
            .iter()
            .position(|o| {
                o.node == node && matches!(o.kind, Kind::Pickup(..) | Kind::Experience(..))
            })
            .ok_or_else(|| "Unknown pickup".into())
    }
    /// Mirror a remote owner's successful claim, with no local payout.
    pub fn mark_taken(&mut self, node: NodeId) -> Result<(), String> {
        let i = self.pickup_index(node)?;
        self.freeze_pickups();
        self.taken.insert(node);
        if self.near == Some(i) {
            self.near = None;
        }
        Ok(())
    }
    /// Apply a trusted grant, including collection objectives. The first
    /// claim wins, even if subsequent packets disagree about ownership.
    pub fn award_pickup(&mut self, node: NodeId) -> Result<(), String> {
        let i = self.pickup_index(node)?;
        if !self.taken(node) {
            let near = self.near.filter(|v| *v != i);
            self.interact(i)?;
            self.near = near;
            self.settle();
        }
        self.freeze_pickups();
        Ok(())
    }
    pub fn hero(&self) -> &Hero {
        &self.hero
    }
    pub fn workshop(&self) -> &Workshop {
        &self.book
    }
    fn label(&self, id: &str) -> String {
        self.bindings
            .labels
            .get(id)
            .map(|s| {
                s.replace('_', " ")
                    .chars()
                    .filter(|c| !c.is_control())
                    .take(28)
                    .collect()
            })
            .unwrap_or_else(|| "Unknown".into())
    }
    fn station(&self, bench: Option<usize>) -> &str {
        if let Some(i) = bench
            && let Kind::Bench(t) = &self.objects[i].kind
        {
            return t;
        }
        &self.bindings.portable
    }
    fn message(&mut self, s: impl Into<String>) {
        self.feedback = s.into();
        self.age = 360;
    }
    fn menu(&mut self, next: Menu) {
        self.menu = next;
        self.cursor = 0;
    }
    fn update(&mut self, kind: Task, tag: &str, amount: u32) -> Result<usize, String> {
        if self.guest_quests {
            return Ok(0);
        }
        let ids = self
            .play
            .quests
            .keys()
            .filter(|id| self.hero.progress(id).is_some())
            .cloned()
            .collect::<Vec<_>>();
        let mut advanced = 0;
        for id in ids {
            let pos = self.hero.progress(&id).ok_or("inactive")?;
            let stage = &self.play.quests[&id].stages[pos.stage];
            if stage.objectives.iter().zip(&pos.counts).any(|(o, n)| {
                o.kind == kind && *n < o.amount.max(1) && o.target == tag && o.source.is_none()
            }) {
                self.play.event(
                    &self.book,
                    &mut self.hero,
                    &id,
                    Event {
                        kind,
                        target: tag,
                        source: None,
                        amount,
                    },
                )?;
                advanced += 1;
            }
        }
        Ok(advanced)
    }

    fn item_event(&mut self, kind: Task, id: &str, n: u32) -> Result<(), String> {
        for t in self.bindings.tags[id].clone() {
            self.update(kind, &t, n)?;
        }
        Ok(())
    }
    // Mirrors BP_Pickup_AndEquip_Pad's add and equip actions for the
    // clothing display. Multiplayer claims always use the standard reward path.
    fn fitting(&self, i: usize) -> bool {
        if self.in_room || !self.fitting_pads.contains(&self.objects[i].node) {
            return false;
        }
        let Kind::Pickup(id, 1) = &self.objects[i].kind else {
            return false;
        };
        (self.wearables.contains_key(id) || self.accessories.contains_key(id))
            && self.play.items[id].equip
            && self.book.items[id].equipment
            && !self.hero.equipped().values().any(|k| k == id)
    }
    fn interact(&mut self, i: usize) -> Result<(), String> {
        self.apply_interaction(i, false)
    }
    fn apply_interaction(&mut self, i: usize, wear: bool) -> Result<(), String> {
        let node = self.objects[i].node;
        match self.objects[i].kind.clone() {
            Kind::Pickup(id, n) => {
                if self.taken(node) {
                    return Err("Already collected".into());
                }
                let before = self.hero.clone();
                self.hero
                    .bag
                    .add_item(&id, n, &self.book.catalog)
                    .map_err(|e| e.to_string())?;
                if let Err(e) = self
                    .item_event(Task::Collect, &id, n)
                    .and_then(|_| {
                        if wear {
                            self.use_item(&id, false)
                        } else {
                            Ok(())
                        }
                    })
                    .and_then(|_| self.route(i).map(|_| ()))
                {
                    self.hero = before;
                    return Err(e);
                }
                self.taken.insert(node);
                self.near = None;
                if !wear {
                    self.message(format!("Collected {n} x {}", self.label(&id)));
                }
            }
            Kind::Experience(tag, value) => {
                if !self.taken.insert(node) {
                    return Err("Already collected".into());
                }
                *self.hero.xp.entry(tag).or_default() += value;
                self.near = None;
                self.message(format!("+{value} XP"));
            }
            Kind::Bench(_) => self.menu(Menu::Craft(Some(i))),
            Kind::Chest => {
                self.route(i)?;
                self.open_store(i);
            }
            Kind::Fixture(f) => self.operate(i, f)?,
            Kind::Objective => {
                if !self.route(i)? {
                    self.message("No matching active objective");
                }
            }
            Kind::Pad(pad) => {
                self.survival.touch(&pad);
                self.message(pad.title());
            }
            Kind::Well(dirty) => self.drink_at_well(dirty)?,
            Kind::Shop => self.menu(Menu::Market(i, false)),
            Kind::Area(q) => {
                if !self.hero.completed(&q) && self.hero.progress(&q).is_none() {
                    self.play.start(&mut self.hero, &q)?;
                }
                self.message("Quest area");
                self.menu(Menu::Quests);
            }
            Kind::Discover(tag) => {
                let n = self.update(Task::Discover, &tag, 1)?;
                if n > 0 {
                    self.message("Area discovered");
                } else {
                    self.message("Discovery requires an active objective");
                }
            }
        }
        self.action_success(i);
        Ok(())
    }
    fn choices(&self) -> Vec<String> {
        let mut ids: Vec<String> = match self.menu {
            Menu::Walk | Menu::Reclaim(..) => return Vec::new(),
            Menu::Queue(_) => return self.work_slots().map(|w| w.recipe.clone()).collect(),
            Menu::Order(o) => return (1..=o.len()).map(|n| n.to_string()).collect(),
            Menu::Classes => return (1..=3).map(|i| i.to_string()).collect(),
            Menu::Loadouts => return (1..=4).map(|i| i.to_string()).collect(),
            Menu::Profile(skills) => return self.profile_choices(skills),
            Menu::Quests => return self.play.quests.keys().cloned().collect(),
            Menu::Build => return self.build_choices(),
            Menu::Pack(deposit) => {
                let source = if deposit {
                    &self.hero.bag
                } else {
                    &self.pack.stock
                };
                source
                    .slots
                    .iter()
                    .filter(|s| self.pack.allows(&s.item_id))
                    .map(|s| s.item_id.clone())
                    .collect()
            }
            Menu::Bag => self
                .hero
                .bag
                .slots
                .iter()
                .map(|s| s.item_id.clone())
                .chain(self.hero.equipped().values().cloned())
                .collect(),
            Menu::Craft(i) => self
                .book
                .recipes
                .iter()
                .filter(|(k, r)| {
                    self.hero.knows(&self.book, k)
                        && (r.stations.is_empty()
                            || r.stations.iter().any(|t| t == self.station(i)))
                })
                .map(|(k, _)| k.clone())
                .collect(),
            Menu::Storage(i, deposit) => {
                let bag = if deposit {
                    &self.hero.bag
                } else {
                    &self.chests[&i]
                };
                bag.slots.iter().map(|s| s.item_id.clone()).collect()
            }
            Menu::Market(i, sell) => {
                let bag = if sell {
                    &self.hero.bag
                } else {
                    &self.shops[&i]
                };
                bag.slots
                    .iter()
                    .filter(|s| {
                        self.play.items[&s.item_id].sell
                            && self.book.items[&s.item_id].trade.contains_key(if sell {
                                "sell"
                            } else {
                                "buy"
                            })
                    })
                    .map(|s| s.item_id.clone())
                    .collect()
            }
        };
        ids.sort_by_key(|k| {
            let ready = if let Menu::Craft(bench) = self.menu {
                self.book.recipes[k].inputs.iter().all(|v| {
                    v.id.as_ref()
                        .is_some_and(|id| self.craft_bag(bench).count(id) >= v.quantity)
                })
            } else {
                true
            };
            (
                !ready,
                self.bindings
                    .labels
                    .get(k)
                    .map(String::as_str)
                    .unwrap_or("")
                    .to_owned(),
                k.clone(),
            )
        });
        ids.dedup();
        ids
    }
    fn use_item(&mut self, id: &str, alternate: bool) -> Result<(), String> {
        let p = &self.play.items[id];
        let w = &self.book;
        let name = self.label(id);
        let msg = if p.learn.is_some() {
            self.hero.learn(w, &self.play, id)?;
            "Learned"
        } else if p.consume && (!alternate || !w.items[id].equipment) {
            let before = self.hero.clone();
            self.hero.consume(w, &self.play, id)?;
            let outputs = self.book.items[id]
                .consume_outputs
                .iter()
                .filter_map(|v| Some((v.id.clone()?, v.quantity)))
                .collect::<Vec<_>>();
            for (target, n) in outputs {
                if let Err(e) = self.item_event(Task::Collect, &target, n) {
                    self.hero = before;
                    return Err(e);
                }
            }
            self.survival.food(id);
            "Consumed"
        } else if p.equip && w.items[id].equipment {
            let mut desired = self.hero.equipped().clone();
            let slots = (0..9)
                .map(|n| (n, BTreeSet::new()))
                .collect::<BTreeMap<_, _>>();
            let worn = desired.iter().find_map(|(i, k)| (k == id).then_some(*i));
            if let Some(i) = worn {
                desired.remove(&i);
            } else {
                if let Some(category) = self.slot_group(id) {
                    desired.retain(|_, v| self.slot_group(v) != Some(category));
                }
                let slot = slots
                    .keys()
                    .find(|n| !desired.contains_key(*n))
                    .ok_or("Loadout full")?;
                desired.insert(*slot, id.to_owned());
            }
            let candidate = self.change_outfit(&slots, &desired)?;
            let before = std::mem::replace(&mut self.hero, candidate);
            if worn.is_none() {
                if let Err(e) = self.item_event(Task::Equip, id, 1) {
                    self.hero = before;
                    return Err(e);
                }
                "Equipped"
            } else {
                "Returned"
            }
        } else {
            return Err("Material for crafting or trade".into());
        };
        self.message(format!("{msg} {name}"));
        Ok(())
    }

    fn shortcut(&self, id: &str) -> Option<u8> {
        self.shortcuts
            .iter()
            .find_map(|(i, k)| (k == id).then_some(*i))
    }
    /// Occupied slots only, sorted 1-9. No additional item ownership.
    pub fn quick_slots(&self) -> Vec<(u8, String, Option<u32>)> {
        self.shortcuts
            .iter()
            .map(|(slot, id)| (*slot, self.label(id), self.survival.icons.get(id).copied()))
            .collect()
    }
    /// The number available for use in the linked stack. A pinned item
    /// can remain usable from the worn slots even when the bag is empty.
    pub fn shortcut_stock(&self, slot: u8) -> Option<(u32, bool)> {
        let id = self.shortcuts.get(&slot)?;
        Some((
            self.hero.bag.count(id),
            self.hero.equipped().values().any(|w| w == id),
        ))
    }
    fn confirm(&mut self, id: &str, alternate: bool) -> Result<(), String> {
        self.confirm_quantity(id, alternate, false)
    }
    fn confirm_quantity(&mut self, id: &str, alternate: bool, single: bool) -> Result<(), String> {
        match self.menu {
            Menu::Walk | Menu::Reclaim(..) | Menu::Loadouts | Menu::Classes => {}
            Menu::Build => self.place(id)?,
            Menu::Profile(false) => {
                self.spend_attribute(id, 1)?;
                self.message(format!("{id} maximum increased"));
            }
            Menu::Profile(true) => self.message("Gain XP to advance this skill"),
            Menu::Bag if alternate => {
                let p = &self.play.items[id];
                if !p.consume && !p.equip && p.learn.is_none() {
                    return Err("Choose a usable item".into());
                }
                if let Some(slot) = self.shortcut(id) {
                    self.shortcuts.remove(&slot);
                    self.message(format!("Unpinned {slot}"));
                } else {
                    let slot = (1..=9)
                        .find(|n| !self.shortcuts.contains_key(n))
                        .ok_or("Unpin an item first")?;
                    self.shortcuts.insert(slot, id.to_owned());
                    self.message(format!("Pinned {slot} / {}", self.label(id)));
                }
            }
            Menu::Bag => self.use_item(id, false)?,
            Menu::Pack(deposit) => self.move_pack(deposit, id, single)?,

            Menu::Storage(i, deposit) => {
                let from = if deposit {
                    &self.hero.bag
                } else {
                    &self.chests[&i]
                };
                let amount = from
                    .count(id)
                    .min(if single { 1 } else { self.book.items[id].stack });
                self.move_stock(i, deposit, id, amount)?;
            }
            Menu::Craft(i) => {
                self.queue_available(i)?;
                if single {
                    self.batch_order(i, id)?;
                } else {
                    self.start_work(
                        i,
                        id,
                        if alternate {
                            Quantity::All
                        } else {
                            Quantity::One
                        },
                    )?;
                }
            }
            Menu::Market(i, sell) => self.merchant(i, sell, id, single)?,
            Menu::Order(_) | Menu::Queue(_) => return Err("Use the order panel".into()),
            Menu::Quests => {
                if self.guest_quests {
                    return Ok(());
                }
                if alternate {
                    self.play.abandon(&mut self.hero, id)?;
                    self.used.retain(|(_, quest, _)| quest != id);
                    self.message("Quest abandoned");
                } else if self.hero.progress(id).is_none() {
                    self.play.start(&mut self.hero, id)?;
                    self.message("Quest started");
                } else {
                    self.message("Quest active");
                }
            }
        }
        Ok(())
    }

    fn tick_work(&mut self, feet: Vec3) -> Result<(), String> {
        let Some(mut work) = self.work.take() else {
            return Ok(());
        };
        if !work.held.is_empty() {
            self.tick_stock(work);
            return Ok(());
        }
        if work
            .bench
            .is_some_and(|i| feet.distance_squared(self.objects[i].pos) > 9.)
        {
            return Err("Left station / cancelled".into());
        }
        if self.unlit(work.bench) {
            self.work = Some(work);
            return Ok(());
        }
        work.ticks -= 1;
        if work.ticks > 0 {
            self.work = Some(work);
            return Ok(());
        }
        let station = self.station(work.bench).to_owned();
        let r = &self.book.recipes[&work.recipe];
        let id = r.output.id.clone().ok_or("unknown output")?;
        let n = r
            .output
            .quantity
            .checked_mul(work.batches)
            .ok_or("Output overflow")?;
        let before = self.hero.clone();
        self.hero.craft(
            &self.book,
            &work.recipe,
            Quantity::Custom(work.batches),
            Some(&station),
            r.seconds * f64::from(work.batches),
        )?;
        if let Err(e) = self
            .item_event(Task::Craft, &id, work.batches)
            .and_then(|_| self.item_event(Task::Collect, &id, n))
        {
            self.hero = before;
            return Err(e);
        }
        // Readiness sorting may move a completed order to another page.
        // Follow the recipe identity, never the obsolete row number.
        if self.menu == Menu::Craft(work.bench)
            && let Some(cursor) = self.choices().iter().position(|id| id == &work.recipe)
        {
            self.cursor = cursor;
        }
        self.message(format!("Crafted {n} x {}", self.label(&id)));
        Ok(())
    }
    pub fn step(&mut self, feet: Vec3, input: PlayInput) {
        let eligible = self.start_cycle_tick(input.guest, None);
        let _ = self.step_room(feet, input, 0, false);
        self.finish_cycle_tick(eligible);
    }
    pub(crate) fn step_room(
        &mut self,
        feet: Vec3,
        input: PlayInput,
        peer: u8,
        mirror: bool,
    ) -> Option<f32> {
        self.step_room_at_depth(feet, input, peer, mirror, false)
    }
    pub(crate) fn step_room_at_depth(
        &mut self,
        feet: Vec3,
        input: PlayInput,
        peer: u8,
        mirror: bool,
        submerged: bool,
    ) -> Option<f32> {
        self.level_peer(input.guest);
        self.camera_focus(feet);
        let pending = self.respawn_seconds().is_some();
        let notice = self.arena.update(feet, input, self.walking());
        let available = self.walking() && !pending && self.respawn_seconds().is_none();
        let viewing = self.cinema.step(feet, input.confirm, available);
        let input = if viewing || pending || self.respawn_seconds().is_some() {
            PlayInput {
                guest: input.guest,
                ..Default::default()
            }
        } else {
            input
        };
        self.advance(feet, input, peer, mirror, submerged);
        self.age_products();
        if let Some(msg) = notice {
            self.message(msg)
        }
        self.shortcuts.retain(|_, id| {
            self.hero.bag.count(id) > 0 || self.hero.equipped().values().any(|v| v == id)
        });
        self.settle();
        self.advance_level_display();
        self.level_peer(false);
        if let Some(msg) = self.avatar.step(feet) {
            self.message(msg)
        }
        if let Some(msg) = self.places.step(feet) {
            self.message(msg)
        }
        if let Some(msg) = self.markers.step(feet) {
            self.message(msg)
        }
        self.prompts.step(feet);
        if let Some(text) = self.roster.step(feet) {
            self.message(text);
        }
        self.step_social(feet, input)
    }
    fn advance(&mut self, feet: Vec3, input: PlayInput, peer: u8, mirror: bool, submerged: bool) {
        if !feet.is_finite() {
            return;
        }
        self.advance_action();
        self.age = self.age.saturating_sub(1);
        let input = if self.tick_queue(feet) {
            PlayInput {
                guest: input.guest,
                ..Default::default()
            }
        } else {
            input
        };
        self.tick_fuel();
        let mut radius = 9.;
        let old = self.near.take();
        self.focus.choices.clear();
        for i in 0..self.objects.len() {
            let obj = &self.objects[i];
            let d = feet.distance_squared(obj.pos);
            if d > 9. {
                self.inside.remove(&i);
                continue;
            }
            if self.taken(obj.node) {
                continue;
            }
            if d < 9. && !input.guest {
                self.focus.choices.push(i);
            }
            if d < radius {
                self.near = Some(i);
                radius = d;
            }
            if matches!(obj.kind, Kind::Area(_) | Kind::Discover(_))
                && self.inside.insert(i)
                && !self.guest_quests
            {
                let prev = (self.menu, self.cursor);
                if let Err(e) = self.interact(i) {
                    self.message(e);
                }
                (self.menu, self.cursor) = prev;
            }
        }
        let drain = self.near.and_then(|i| match &self.objects[i].kind {
            Kind::Pad(Pad::Consume(t)) => Some(t.as_str()),
            _ => None,
        });
        let exposure = self.wayfarer.as_ref().map_or_else(
            || {
                self.base_class
                    .as_ref()
                    .map_or(1., classes::Selection::exposure)
            },
            wayfarer::Wayfarer::exposure,
        );
        // AC_CH_Swimming::In And Underwater Binds sets ConsumeOxygen
        // on the underwater transition, independently of entering water.
        self.survival.tick(
            if submerged { Some("Oxygen") } else { drain },
            self.practice.pulse(feet, &mut self.pad_ticks),
            exposure,
        );
        if let Some(mode) = &mut self.wayfarer {
            mode.tick(&mut self.survival);
        } else if let Some(c) = &mut self.base_class {
            c.tick(&mut self.survival);
        }
        self.circuit.tick(feet, peer, mirror);
        self.cycle_focus(old, input);
        let walking = self.walking();
        if self.guides.step(feet, walking, input, &mut self.story) {
            return;
        }
        if self.narrative_input(feet, input) {
            return;
        }
        if self.queue_input(input) || self.order_input(feet, input) {
            return;
        }
        if let Menu::Craft(Some(i)) | Menu::Market(i, _) | Menu::Storage(i, _) = self.menu
            && feet.distance_squared(self.objects[i].pos) > 9.
        {
            self.menu(Menu::Walk);
        }
        if input.back {
            self.menu(Menu::Walk);
            return;
        }
        if self.class_input(input) {
            return;
        }
        if self.menu == Menu::Loadouts {
            if input.inventory {
                self.menu(Menu::Walk);
            } else if let Err(e) = self.loadout_input(input) {
                self.message(e);
            }
            return;
        }
        if input.inventory && input.single && matches!(self.menu, Menu::Walk | Menu::Bag) {
            self.menu(Menu::Loadouts);
            self.cursor = self.active_loadout().unwrap_or(0);
            return;
        }
        if self.reclaim_input(feet, input) {
            return;
        }
        if input.profile {
            self.menu(if matches!(self.menu, Menu::Profile(_)) {
                Menu::Walk
            } else {
                Menu::Profile(false)
            });
            return;
        }
        if input.alternate
            && let Menu::Profile(skills) = self.menu
        {
            self.menu(Menu::Profile(!skills));
            return;
        }
        if input.build {
            self.menu(if self.menu == Menu::Build {
                Menu::Walk
            } else {
                Menu::Build
            });
            return;
        }
        if input.alternate && self.menu == Menu::Build {
            self.construction.rotate();
            return;
        }
        if input.inventory {
            self.menu(if self.menu == Menu::Bag {
                Menu::Walk
            } else {
                Menu::Bag
            });
            return;
        }
        if input.quests {
            self.menu(if self.menu == Menu::Quests {
                Menu::Walk
            } else {
                Menu::Quests
            });
            return;
        }
        if input.craft
            && input.single
            && self.stock_enabled()
            && let Menu::Craft(Some(i)) = self.menu
        {
            self.toggle_stock(i);
            return;
        }
        if input.craft
            && let Menu::Craft(Some(i)) = self.menu
            && self.requires_fuel(i)
        {
            self.toggle_burner(i);
            return;
        }
        if input.craft {
            let bench = self
                .near
                .filter(|i| matches!(self.objects[*i].kind, Kind::Bench(_)));
            self.menu(Menu::Craft(bench));
            return;
        }
        if self.menu == Menu::Walk {
            if input.alternate
                && !input.guest
                && !mirror
                && peer == 0
                && let Some(i) = self.near
                && self.fitting(i)
            {
                if let Err(e) = self.apply_interaction(i, true) {
                    self.message(e);
                }
                return;
            }
            if input.alternate
                && let Some(i) = self.near
                && matches!(self.objects[i].kind, Kind::Bench(_))
            {
                self.open_store(i);
                return;
            }
            if let Some(slot @ 1..=9) = input.selected {
                if let Some(id) = self.shortcuts.get(&slot).cloned() {
                    if let Err(e) = self.use_item(&id, false) {
                        self.message(e);
                    }
                } else {
                    self.message(format!("Slot {slot} empty / pin in inventory"));
                }
                return;
            }
            if (input.use_object || input.confirm)
                && let Some(i) = self.near
                && !(mirror && matches!(self.objects[i].kind, Kind::Fixture(_)))
                && !(self.guest_quests
                    && matches!(
                        self.objects[i].kind,
                        Kind::Area(_) | Kind::Objective | Kind::Discover(_)
                    ))
                && !(input.guest
                    && matches!(
                        self.objects[i].kind,
                        Kind::Pickup(..) | Kind::Experience(..)
                    ))
                && let Err(e) = self.interact(i)
            {
                self.message(e);
            }
            return;
        }
        if input.alternate
            && let Menu::Pack(deposit) = self.menu
        {
            self.menu(Menu::Pack(!deposit));
            return;
        }
        if input.alternate
            && let Menu::Storage(i, deposit) = self.menu
        {
            self.menu(Menu::Storage(i, !deposit));
            return;
        }
        if input.alternate
            && let Menu::Market(i, sell) = self.menu
        {
            self.menu(Menu::Market(i, !sell));
            return;
        }
        if !(input.next
            || input.previous
            || input.confirm
            || input.use_object
            || input.alternate
            || input.selected.is_some())
        {
            return;
        }
        let choices = self.choices();
        if choices.is_empty() {
            self.message("No available entries");
            return;
        }
        self.cursor = self.cursor.min(choices.len() - 1);
        if input.next {
            self.cursor = (self.cursor + 1) % choices.len();
        }
        if input.previous {
            self.cursor = (self.cursor + choices.len() - 1) % choices.len();
        }
        if let Some(n) = input.selected {
            if !(1..=9).contains(&n) {
                return;
            }
            let next = self.cursor / 9 * 9 + usize::from(n) - 1;
            if next >= choices.len() {
                return;
            }
            self.cursor = next;
        }
        if self.menu == Menu::Bag
            && input.single
            && input.alternate
            && self.pack_item(&choices[self.cursor])
        {
            if self.pack.worn(self.hero.equipped()) {
                self.menu(Menu::Pack(!self.pack.packed()));
            } else {
                self.message("Equip the backpack first");
            }
            return;
        }
        if input.single
            && input.use_object
            && let Menu::Storage(i, deposit) = self.menu
        {
            if let Err(e) = self.transfer_order(i, deposit, &choices[self.cursor]) {
                self.message(e)
            }
            return;
        }
        if (input.confirm || input.use_object || input.alternate || input.selected.is_some())
            && let Err(e) = if input.single && input.confirm {
                self.confirm_quantity(&choices[self.cursor], input.alternate, true)
            } else {
                self.confirm(&choices[self.cursor], input.alternate)
            }
        {
            self.message(e);
        }
        self.cursor = self.cursor.min(self.choices().len().saturating_sub(1));
    }
    pub fn walking(&self) -> bool {
        self.menu == Menu::Walk && !self.story.active()
    }
    pub fn page(&self) -> usize {
        self.cursor / 9 + 1
    }
    /// Local item key and display label for the highlighted inventory row.
    pub fn inspection(&self) -> Option<(String, String)> {
        if self.menu != Menu::Bag {
            return None;
        }
        let id = self.choices().into_iter().nth(self.cursor)?;
        let label = self.label(&id);
        Some((id, label))
    }
    pub fn in_storage(&self) -> bool {
        matches!(self.menu, Menu::Storage(_, _))
            || matches!(self.menu, Menu::Order(o) if o.storage())
    }
    // Translate opaque inventory and recipe keys at presentation time. Older
    // checkpoint messages must display cleanly without changing their digest.
    fn feedback_text(&self) -> String {
        let mut text = String::new();
        let mut tail = self.feedback.as_str();
        while let Some(start) = tail.find(|c: char| c.is_ascii_hexdigit()) {
            let (before, token) = tail.split_at(start);
            text.push_str(before);
            let n = token.bytes().take_while(u8::is_ascii_hexdigit).count();
            let (id, rest) = token.split_at(n);
            if n == 24 {
                let label = self
                    .book
                    .recipes
                    .get(id)
                    .and_then(|r| r.output.id.as_deref())
                    .unwrap_or(id);
                text.push_str(&self.label(label));
            } else {
                text.push_str(id);
            }
            tail = rest;
        }
        text.push_str(tail);
        text.replace('`', "")
    }
    pub fn status(&self) -> String {
        let bag = &self.hero.bag;
        let suffix = if let Some(w) = &self.work {
            let state = if self.unlit(w.bench) {
                "Fuel paused"
            } else {
                "Craft"
            };
            let mut text = format!("  {state} {:.1}s", w.ticks as f32 / 120.);
            if self.age > 180
                && matches!(self.menu, Menu::Craft(_) | Menu::Queue(_) | Menu::Order(_))
            {
                text.push_str("  ");
                text.extend(self.feedback_text().chars().take(30));
            }
            text
        } else if self.age > 0 {
            format!(
                "  {}",
                self.feedback_text().chars().take(50).collect::<String>()
            )
        } else {
            String::new()
        };
        format!(
            "Lv {}  Bag {}/{}  Gear {}  XP {:.1}{}",
            self.character_level(),
            bag.slots.len(),
            bag.max_slots,
            self.hero.equipped().len(),
            self.hero.xp.values().fold(0.0, |sum, v| sum + v),
            suffix
        )
    }
    pub fn action(&self) -> String {
        if self.walking() && self.near_treasure() {
            return "Check chest   /   R  Inspect animation".into();
        }
        if let Some(cue) = self.arena_prompt() {
            return cue;
        }
        if self.story.active() {
            return "Confirm continue / Back close".into();
        }
        if self.menu == Menu::Walk
            && let Some(prompt) = self.story.prompt()
        {
            if self.near.is_none() {
                return prompt.into();
            }
            if self
                .near
                .is_some_and(|j| matches!(self.objects[j].kind, Kind::Bench(_)))
            {
                return format!("Craft / E {prompt} / Shift+E supplies");
            }
            if prompt == "Talk" {
                return "Use objective / Alternate talk".into();
            }
        }
        if self.menu != Menu::Walk {
            return match self.menu {
                Menu::Classes => "1–3 choose / Enter apply / Shift+E clear / Esc back",
                Menu::Loadouts => "Enter equip / E save / Shift+E clear / Esc back",
                Menu::Storage(_, _) => "Enter stack / Shift+Enter one / Shift+Use split / E switch",
                Menu::Market(_, _) => "Enter one / Shift+Enter quantity / E switch",
                Menu::Queue(true) => "Enter clear all / Esc keep orders",
                Menu::Queue(false) => "Enter cancel order / Shift+Enter clear / Esc back",
                Menu::Order(_) => "Shift + arrows custom / Enter confirm / Esc back",
                Menu::Build => "Confirm build / Alt rotate / Interact reclaim",
                Menu::Reclaim(..) => "Interact again to reclaim / Back to cancel",
                Menu::Pack(_) => "Enter stack / Shift+Enter one / E switch",
                Menu::Bag
                    if self
                        .choices()
                        .get(self.cursor)
                        .is_some_and(|k| self.pack_item(k)) =>
                {
                    "Enter equip / Shift+E open worn backpack / E pin"
                }
                Menu::Bag => "Confirm use / Alternate pin or unpin 1-9",
                Menu::Profile(false) => "Confirm spend one / Alternate view skills",
                Menu::Profile(true) => "Next or previous / Alternate attributes",
                Menu::Quests => "Confirm start / Alternate abandon",
                Menu::Craft(Some(i)) if self.requires_fuel(i) => {
                    "K on/off / Shift+K stock / Shift+Enter qty / Shift+E queue"
                }
                Menu::Craft(Some(_)) if self.stock_enabled() => {
                    "Shift+K bag/store / Enter craft / Shift+Enter qty / Shift+E queue"
                }
                _ => "Enter one / Shift+Enter quantity / E all / Shift+E queue",
            }
            .into();
        }
        let Some(i) = self.near else {
            if self.ragdoll_focus() {
                return if self.ragdoll_age().is_some() {
                    "Stand up"
                } else {
                    "Toggle ragdoll"
                }
                .into();
            }
            if self.at_camera_switch() {
                return "Switch camera / V view / Q shoulder / B rear".into();
            }
            if let Some(score) = self.roster.contact() {
                return score;
            }
            if let Some(group) = self.social.affiliation_label() {
                return format!("Check affiliation · {group}");
            }
            if self.tracking_avatar() {
                return format!(
                    "Local player / Walking avatar / Level {}",
                    self.character_level()
                );
            }
            return String::new();
        };
        match &self.objects[i].kind {
            Kind::Well(true) => "Drink untreated water / sickness risk".into(),
            Kind::Well(false) => "Drink and refill empty bottles".into(),
            Kind::Pickup(id, _) if self.fitting(i) => {
                format!("Collect {} / E wear now", self.label(id))
            }
            Kind::Pickup(id, n) => format!("Collect {n} x {}", self.label(id)),
            Kind::Experience(_, xp) if self.practice_target(self.objects[i].node) => {
                format!("Complete practice / {xp} XP")
            }
            Kind::Experience(_, xp) => format!("Collect {xp} XP"),
            Kind::Bench(_) => "Open crafting station / E supplies".into(),
            Kind::Objective => "Quest interaction".into(),
            Kind::Fixture(k) => self.fixture_prompt(*k),
            Kind::Chest => self
                .supplies
                .title(self.objects[i].node)
                .map_or_else(|| "Open chest".into(), |name| format!("Open {name}")),
            Kind::Pad(p) => p.title(),
            Kind::Shop => "Trade with vendor".into(),
            Kind::Area(_) => "Inspect quest".into(),
            Kind::Discover(_) => "Discover area".into(),
        }
    }
    pub fn rows(&self) -> Vec<(String, String)> {
        if let Some(p) = self.narrative_panel() {
            let mut rows = vec![(p.title, p.body)];
            rows.extend(p.options.into_iter().enumerate().map(|(i, s)| {
                (
                    format!("{} {}", if i == p.cursor { ">" } else { " " }, i + 1),
                    s,
                )
            }));
            return rows;
        }
        let name = match self.menu {
            Menu::Walk => return vec![],
            Menu::Build => "Construction",
            Menu::Reclaim(index, _) => return self.reclaim_rows(index),
            Menu::Classes => return self.class_rows(),
            Menu::Loadouts => return self.loadout_rows(),
            Menu::Profile(true) => "Skills",
            Menu::Profile(false) => "Attributes",
            Menu::Pack(true) => "Backpack · Store",
            Menu::Pack(false) => "Backpack · Take",
            Menu::Bag => "Inventory",
            Menu::Quests => "Quests",
            Menu::Craft(None) => "Personal crafting",
            Menu::Craft(Some(_)) => "Station crafting",
            Menu::Storage(_, true) => "Store",
            Menu::Storage(_, false) => "Withdraw",
            Menu::Queue(armed) => return self.queue_rows(armed),
            Menu::Order(o) => return o.rows(self),
            Menu::Market(_, true) => "Sell",
            Menu::Market(_, false) => "Buy",
        };
        let choices = self.choices();
        let first = self.cursor / 9 * 9;
        let detail = match self.menu {
            Menu::Profile(false) => format!("{} points / Alt skills", self.available_points()[0]),
            Menu::Profile(true) => format!(
                "{} skill / {} tech",
                self.available_points()[1],
                self.available_points()[2]
            ),
            Menu::Craft(Some(i)) if self.stock_enabled() => {
                let owner = if self.station_stock(Some(i)) {
                    "Store"
                } else {
                    "Bag"
                };
                if self.requires_fuel(i) {
                    format!("{owner} · {}", self.burner_label(i))
                } else {
                    format!("{owner} · Shift+K switch")
                }
            }
            Menu::Pack(_) => format!(
                "{} / 16 slots · {:.1} wt",
                self.pack.stock.slots.len(),
                self.pack.stock.current_weight(&self.book.catalog)
            ),
            Menu::Storage(i, _) => format!("{} · {}", choices.len(), self.capacity(i)),
            Menu::Bag => format!(
                "{} · {:.1}/{:.0} wt",
                choices.len(),
                self.hero.bag.current_weight(&self.book.catalog),
                self.hero.bag.max_weight
            ),
            _ => format!("{} entries", choices.len()),
        };
        let projection = match self.menu {
            Menu::Craft(i) if self.work.is_some() => Some(self.after_orders(i)),
            _ => None,
        };
        let mut result = vec![(name.into(), detail)];
        for (index, id) in choices.iter().enumerate().skip(first).take(9) {
            let (label, detail) = match self.menu {
                Menu::Walk | Menu::Reclaim(..) | Menu::Loadouts | Menu::Classes => unreachable!(),
                Menu::Profile(skills) => self.profile_row(id, skills),
                Menu::Storage(i, deposit) => {
                    let bag = if deposit {
                        &self.hero.bag
                    } else {
                        &self.chests[&i]
                    };
                    (self.label(id), format!("x{} · Shift+Enter", bag.count(id)))
                }
                Menu::Pack(deposit) => {
                    let from = if deposit {
                        &self.hero.bag
                    } else {
                        &self.pack.stock
                    };
                    (self.label(id), format!("x{} · Shift+Enter", from.count(id)))
                }
                Menu::Build => self.build_row(id),
                Menu::Bag => (
                    self.label(id),
                    format!(
                        "x{} {}{}",
                        self.hero.bag.count(id),
                        self.shortcut(id)
                            .map_or(String::new(), |i| format!("[{i}] ")),
                        if self.hero.equipped().values().any(|v| v == id) {
                            "worn"
                        } else {
                            ""
                        }
                    ),
                ),
                Menu::Quests => {
                    let detail = if let Some(pos) = self.quest_progress(id) {
                        let stage = &self.play.quests[id].stages[pos.stage];
                        let task = stage
                            .objectives
                            .iter()
                            .zip(&pos.counts)
                            .find(|(o, n)| **n < o.amount.max(1));
                        task.map_or("Active".into(), |(o, n)| {
                            format!("{} {:?} {n}/{}", pos.stage + 1, o.kind, o.amount.max(1))
                        })
                    } else if self.quest_complete(id) {
                        "Complete".into()
                    } else if self.play.quests[id]
                        .required
                        .iter()
                        .any(|k| !self.quest_complete(k))
                    {
                        "Prerequisite".into()
                    } else if self.play.quests[id]
                        .levels
                        .iter()
                        .any(|(k, n)| self.hero.levels.get(k).copied().unwrap_or(0) < *n)
                    {
                        "Level required".into()
                    } else {
                        "Start".into()
                    };
                    (self.description(id), detail)
                }
                Menu::Craft(bench) => {
                    let r = &self.book.recipes[id];
                    let bag = projection
                        .as_ref()
                        .and_then(|p| p.as_ref().ok())
                        .map_or(self.craft_bag(bench), |h| &h.bag);
                    let missing = r
                        .inputs
                        .iter()
                        .find(|v| v.id.as_ref().is_some_and(|k| bag.count(k) < v.quantity));
                    let cost = missing.map_or_else(
                        || {
                            format!(
                                "{} {:.1}s",
                                if self.unlit(bench) {
                                    "Off"
                                } else if projection.is_some() {
                                    "Next"
                                } else {
                                    "Ready"
                                },
                                r.seconds
                            )
                        },
                        |v| {
                            format!(
                                "Need {} {}",
                                v.quantity,
                                self.label(v.id.as_deref().unwrap_or(""))
                            )
                        },
                    );
                    let cost = if let Some(Err(reason)) = &projection {
                        reason.clone()
                    } else {
                        cost
                    };
                    (self.label(r.output.id.as_deref().unwrap_or("")), cost)
                }
                Menu::Queue(armed) => return self.queue_rows(armed),
                Menu::Order(o) => return o.rows(self),
                Menu::Market(i, sell) => {
                    let bag = if sell {
                        &self.hero.bag
                    } else {
                        &self.shops[&i]
                    };
                    let price = &self.book.items[id].trade[if sell { "sell" } else { "buy" }];
                    let unit = self.unit_price(id, sell);
                    let offer = if unit == 0 {
                        "No payable offer".into()
                    } else {
                        format!("{unit} {}", self.label(price.id.as_deref().unwrap_or("")))
                    };
                    (self.label(id), format!("x{} / {offer}", bag.count(id)))
                }
            };
            let freshness = match self.menu {
                Menu::Pack(false) => self.food.freshness(Some(backpack::OWNER), id),
                Menu::Bag | Menu::Pack(true) | Menu::Storage(_, true) => {
                    self.food.freshness(None, id)
                }
                Menu::Storage(i, false) => self.food.freshness(Some(self.objects[i].node), id),
                _ => None,
            };
            let detail = if let Some(pct) = freshness {
                format!(
                    "x{} · {pct}% fresh",
                    match self.menu {
                        Menu::Pack(false) => self.pack.stock.count(id),
                        Menu::Storage(i, false) => self.chests[&i].count(id),
                        _ => self.hero.bag.count(id),
                    }
                )
            } else if matches!(self.menu, Menu::Market(_, _) | Menu::Bag)
                && let Some(state) = self.lesson_status(id)
            {
                format!("{detail} / {state}")
            } else {
                detail
            };
            result.push((
                format!(
                    "{}{} {label}",
                    if self.cursor == index { ">" } else { " " },
                    index - first + 1
                ),
                detail,
            ));
        }
        result
    }
    pub fn movement_scale(&self) -> f32 {
        self.survival.scale() * self.wayfarer.as_ref().map_or(1., wayfarer::Wayfarer::speed)
    }
    pub fn survival_rows(&self) -> Vec<(String, f32)> {
        self.survival.rows()
    }
    pub fn item_icons(&self) -> Vec<Option<u32>> {
        if self.menu == Menu::Walk {
            return Vec::new();
        }
        let mut ids = vec![None];
        for k in self.choices().into_iter().skip(self.cursor / 9 * 9).take(9) {
            let id = if matches!(self.menu, Menu::Craft(_) | Menu::Queue(_)) {
                self.book.recipes[&k].output.id.as_deref()
            } else {
                Some(k.as_str())
            };
            ids.push(id.and_then(|id| self.survival.icons.get(id)).copied());
        }
        ids
    }
    pub fn digest(&self) -> u64 {
        // Serialize ordered maps as values, without host-specific pointers or platform clocks.
        let mut h = 0xcbf29ce484222325u64;
        let data = serde_json::to_vec(&(
            (&self.hero, &self.profile.spent, self.pad_ticks),
            &self.shops,
            &self.chests,
            self.survival.state(),
            self.story.state(),
            self.circuit.state(),
            &self.taken,
            &self.used,
            self.construction.state(),
            &self.inside,
            self.cursor,
            self.near,
            format!("{:?}", self.menu),
            &self.shortcuts,
            self.work
                .as_ref()
                .map(|w| (w.bench, &w.recipe, w.ticks, w.batches)),
        ))
        .expect("finite gameplay state");
        for b in data {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        if self.focus.manual && self.near.is_some() {
            h = social::mix(h, b"focus")
        }
        if self.guest_quests {
            h = social::mix(h, b"shared-quests-guest");
        }
        let h = self.base_class.as_ref().map_or(h, |c| c.digest(h));
        let h = self.level_digest(h);
        let h = self.loadouts.digest(h);
        let h = self.wayfarer.as_ref().map_or(h, |mode| mode.digest(h));
        let h = self.pack.digest(self.fuel.digest(self.queue_digest(h)));
        let h = self.cinema.digest(self.roster.digest(self.food.digest(h)));
        let h = self
            .guides
            .digest(self.markers.digest(self.places.digest(h)));
        self.cycle.digest(
            self.supplies.digest(
                self.prompts
                    .digest(self.arena.digest(self.avatar.digest(self.social.digest(h)))),
            ),
        )
    }
}

#[cfg(test)]
mod tests;
