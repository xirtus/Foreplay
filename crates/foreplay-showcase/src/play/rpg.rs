//! Town life: townsfolk with daily routines, cinematic conversations, quests,
//! inventory, crafting and world pickups, on top of `foreplay_rpg`
//! (`QuestLog`, `DialogueGraph`, `CinematicDlgSession`, `Inventory`,
//! `CraftingRegistry`, `SaveLedger`) and the hero's character pipeline for
//! the people themselves.
//!
//! Content (people, lines, quests) is in [`content`]. The pattern of a
//! headless RPG state machine stepped from the game loop mirrors
//! `BeaconRpg` (foreplay-player/src/showcase/beacon.rs).

pub mod content;
pub mod nav;
pub mod npc;
pub mod pickups;
pub mod talk;
mod ui;

use crate::layout::Layout;
use crate::mesh::Mesh;
use crate::play::hero::build::Detail;
use crate::play::hero::skin::Character;
use crate::play::hero::Hero;
use crate::play::people::{Clothed, GamePerson, FAR_HAIR, STORY};
use crate::play::wardrobe;
use crate::play::{DynDraw, PlayInput};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use content::{Effect, NpcDef, COINS, TAG_WORKBENCH};
pub use content::Unlock;
use foreplay_abilities::{GameplayTag, GameplayTagContainer};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use foreplay_motion::database::Database;
use foreplay_people::Style;
use foreplay_rpg::{CinematicDlgSession, CraftingRegistry, Inventory, ItemCatalog, KotorSkill, QuestDef, QuestLog, SaveLedger};
use nav::NavGraph;
use npc::{NpcState, Places};
use pickups::Pickup;
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::sync::Arc;
use talk::{Dialogue, World};

const DT: f32 = 1.0 / 120.0;
/// How close the player must be to talk (m).
const TALK_RANGE: f32 = 2.8;
/// Conversations end when the player walks this far away.
const TALK_BREAK: f32 = 6.5;

/// What happened during one RPG step (for the game state machine and HUD).
#[derive(Clone, Debug, Default)]
pub struct RpgEvents {
    /// Items gained this step (pickups, rewards, purchases, crafts).
    pub items: Vec<(String, u32)>,
    /// Unlocks granted this step.
    pub unlocks: Vec<Unlock>,
    /// Quest ids completed this step.
    pub quests_completed: Vec<String>,
    /// A conversation is running: the game should hold the player still and
    /// use [`Rpg::camera_override`].
    pub in_dialogue: bool,
    /// The inventory / crafting panel is open (choice keys belong to it).
    pub inventory_open: bool,
    /// Eaten out of the pack this step: how much of a full day's food it is.
    pub ate: f32,
}

/// Start-up options.
#[derive(Clone, Copy, Debug)]
pub struct RpgConfig {
    /// Townsfolk mesh detail; `None` runs the simulation without meshes
    /// (tests, servers).
    pub detail: Option<Detail>,
    /// Game clock at start (hours).
    pub start_hour: f32,
    /// Real minutes per game day.
    pub day_minutes: f32,
}

impl Default for RpgConfig {
    fn default() -> Self {
        Self { detail: Some(Detail::Npc), start_hour: 9.0, day_minutes: 48.0 }
    }
}

struct Talking {
    npc: usize,
    session: CinematicDlgSession,
    t0: f32,
}

/// Distance-based animation level of detail for a townsperson.
struct Lod {
    draws: Vec<DynDraw>,
    textured: Vec<crate::play::TexturedDraw>,
    at: (Vec3, f32),
}

/// A finished townsperson body from the loader thread.
enum Built {
    /// SupraSurfer Meshy model (see [`NPC_MODELS`]).
    Model(Arc<crate::play::models::CharacterAsset>),
    /// Procedural SDF stand-in (no local assets).
    Sdf(Character),
    /// One of [`STORY`], for everybody's sake the same way of walking.
    Person(Box<GamePerson>, Arc<Database>),
    Clothes(Box<Clothed>),
}

/// Model file per roster entry (same order as `content::roster`): swimwear
/// on the surf beach and harbour boardwalk, Hawaiian / casual / senior in town.
pub const NPC_MODELS: [&str; 14] = [
    "npcs/Rigged Woman in Swimsuit.glb",                          // eleni, surf shop / beach
    "npcs/Rigged Man in Hawaiian Tank Top.glb",                   // stavros, harbour mechanic
    "npcs/Casual Woman Rigged.glb",                               // kyra, cliff guide
    "npcs/Athletic Man Rigged.glb",                               // nikos, diver (bare-chested, trunks)
    "npcs/hawaiian_shirt_man_rigged.glb",                         // yannis, bartender
    "npcs/Rigged Tropical Shirt Man.glb",                         // ilias, priest
    "npcs/Meshy_AI_Beach_Mom_30k_Rigged_v2_20261217_animate.glb", // despina, baker
    "npcs/Rigged Man in Swim Shorts.glb",                         // marco, fisherman (harbour boardwalk)
    "npcs/SwimmerRigged.glb",                                     // sofia, painter (boardwalk)
    "npcs/Rigged Senior Man.glb",                                 // lefteris, retired captain
    "npcs/Rigged Man in Swim Trunks.glb",                         // thanos, lifeguard
    "npcs/tropical_girl_rigged.glb",                              // anna, visitor
    "npcs/Athletic Man Rigged.glb",                               // petros, dock worker (shares nikos's model)
    "npcs/summer_girl_rigged.glb",                                // maria, fruit seller
];

/// Idle clips (retargeted surf_anims) townsfolk play while chatting.
const CHAT_CLIPS: [&str; 4] = ["surf/wave", "surf/joyful", "surf/fistpump", "surf/dance"];

pub struct Rpg {
    roads: super::hero::ground::RoadIndex,
    cfg: RpgConfig,
    defs: Vec<NpcDef>,
    dialogues: Vec<Dialogue>,
    npcs: Vec<NpcState>,
    heroes: Vec<Option<Hero>>,
    /// Physical reactions per townsperson (cars, blasts): `play::ragdoll`.
    pub phys: Vec<crate::play::ragdoll::Physique>,
    lods: Vec<Option<Lod>>,
    ground_n: Vec<Vec3>,
    /// Skin and clothes are laid beside the game, and seen a picture later.
    pub aside: bool,
    /// Whoever hangs clothes for them stops when nobody holds this any more.
    waits: Arc<()>,
    build_rx: Option<mpsc::Receiver<(usize, Built)>>,
    /// Imported-model draws of the last `draws` call.
    textured: Vec<crate::play::TexturedDraw>,
    /// Camera position for the animation LOD (defaults to the player).
    cam: Option<Vec3>,
    nav: Arc<NavGraph>,
    places: Arc<Places>,
    catalog: ItemCatalog,
    inv: Inventory,
    quests: QuestLog,
    quest_defs: BTreeMap<String, QuestDef>,
    crafting: CraftingRegistry,
    recipe_names: Vec<(String, &'static str)>,
    ledger: SaveLedger,
    tags: GameplayTagContainer,
    pickups: Vec<Pickup>,
    pickup_meshes: BTreeMap<&'static str, Arc<Mesh>>,
    talking: Option<Talking>,
    inv_open: bool,
    prev: PlayInput,
    toasts: Vec<(String, f32)>,
    /// E is meant for a thing beside the player ([`super::stands`]), not for talk.
    pub hands_first: bool,
    prompt: Option<usize>,
    hour: f32,
    t: f32,
    player: AnimState,
    wingsuit: bool,
    cars: [bool; 2],
    board_tier: u8,
    frame: u64,
    xp: u64,
}

impl std::fmt::Debug for Rpg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rpg")
            .field("hour", &self.hour)
            .field("npcs", &self.npcs.len())
            .field("talking", &self.talking.as_ref().map(|t| t.npc))
            .field("inventory", &self.inv.slots)
            .finish()
    }
}

/// Shared by the named cast and the passers-by on this particular map.
pub(super) type TownRoutes = (Arc<NavGraph>, Arc<Places>);

impl Rpg {
    pub(super) fn town_routes(&self) -> TownRoutes {
        (Arc::clone(&self.nav), Arc::clone(&self.places))
    }

    /// Town life for the island with default settings (townsfolk meshes are
    /// built on a background thread and appear as they finish).
    pub fn new(lay: &Layout) -> Self {
        Self::with_config(lay, RpgConfig::default())
    }

    pub fn with_config(lay: &Layout, cfg: RpgConfig) -> Self {
        Self::for_start(lay, cfg, false)
    }

    pub(super) fn for_start(lay: &Layout, cfg: RpgConfig, persona_follows: bool) -> Self {
        let defs = content::roster();
        let nav = Arc::new(NavGraph::build(lay));
        let places = Arc::new(Places::new(lay));
        let world = crate::play::world::IslandWorld::new(lay);
        let npcs: Vec<NpcState> = defs.iter().enumerate().map(|(i, d)| NpcState::new(d, i, cfg.start_hour, &places, &nav, &world)).collect();
        let dialogues = defs.iter().map(|d| Dialogue::compile(d.script.clone(), d.key)).collect();
        let mut catalog = ItemCatalog::new();
        for it in content::items() {
            catalog.register(it);
        }
        let mut crafting = CraftingRegistry::new();
        let mut recipe_names = Vec::new();
        for (r, name) in content::recipes() {
            recipe_names.push((r.id.clone(), name));
            crafting.register(r);
        }
        let mut inv = Inventory::new(24, 60.0);
        let _ = inv.add_item(COINS, 40, &catalog);
        let pickups = pickups::place(lay, &places, |p| nav.deck_height(p));
        let mut pickup_meshes = BTreeMap::new();
        for p in &pickups {
            pickup_meshes.entry(p.item).or_insert_with(|| Arc::new(pickups::mesh_for(p.item)));
        }
        // Keep cfg.detail intact. The Persona worker uses it to distinguish
        // a real game from a simulation that should never request bodies.
        let build_rx = cfg.detail.filter(|_| !persona_follows).map(|detail| {
            let (tx, rx) = mpsc::channel();
            let presets: Vec<_> = defs.iter().map(|d| d.preset).collect();
            let order = Self::build_order(&npcs);
            let models = crate::play::asset_root().is_some();
            std::thread::Builder::new()
                .name("townsfolk-meshes".into())
                .spawn(move || {
                    // one load per file (two people may share a model)
                    let mut loaded: BTreeMap<&str, Arc<crate::play::models::CharacterAsset>> = BTreeMap::new();
                    for i in order {
                        let b = models
                            .then(|| {
                                let f = *NPC_MODELS.get(i)?;
                                if let Some(a) = loaded.get(f) {
                                    return Some(a.clone());
                                }
                                let a = crate::play::models::npc_asset(f)?;
                                loaded.insert(f, a.clone());
                                Some(a)
                            })
                            .flatten()
                            .map(Built::Model)
                            .unwrap_or_else(|| Built::Sdf(Hero::build(&presets[i], detail)));
                        if tx.send((i, b)).is_err() {
                            break;
                        }
                    }
                })
                .ok();
            rx
        });
        let n = defs.len();
        Self {
            cfg,
            defs,
            dialogues,
            npcs,
            heroes: (0..n).map(|_| None).collect(),
            phys: (0..n).map(|_| crate::play::ragdoll::Physique::default()).collect(),
            lods: (0..n).map(|_| None).collect(),
            ground_n: vec![Vec3::Y; n],
            roads: super::hero::ground::island_roads(lay).clone(),
            aside: false,
            waits: Arc::new(()),
            build_rx,
            textured: Vec::new(),
            cam: None,
            nav,
            places,
            catalog,
            inv,
            quests: QuestLog::new(),
            quest_defs: content::quests().into_iter().map(|q| (q.id.clone(), q)).collect(),
            crafting,
            recipe_names,
            ledger: SaveLedger::new(),
            tags: GameplayTagContainer::new(),
            pickups,
            pickup_meshes,
            talking: None,
            inv_open: false,
            prev: PlayInput::default(),
            toasts: Vec::new(),
            hands_first: false,
            prompt: None,
            hour: cfg.start_hour,
            t: 0.0,
            player: AnimState::default(),
            wingsuit: false,
            cars: [false; 2],
            board_tier: 0,
            frame: 0,
            xp: 0,
        }
    }

    /// Quest givers first, then the rest (so the important people appear first).
    fn build_order(npcs: &[NpcState]) -> Vec<usize> {
        (0..npcs.len()).collect()
    }

    // ------------------------------------------------------------------ queries

    pub fn wingsuit_licence(&self) -> bool {
        self.wingsuit
    }
    /// Harbour car `i` (0 roadster, 1 buggy) may be driven.
    pub fn car_unlocked(&self, i: usize) -> bool {
        self.cars.get(i).copied().unwrap_or(false)
    }
    /// Surfboard tier (0 rental soft-top, 1 shortboard, 2 heirloom longboard).
    pub fn board_tier(&self) -> u8 {
        self.board_tier
    }
    pub fn hour(&self) -> f32 {
        self.hour
    }
    pub fn set_hour(&mut self, h: f32) {
        self.hour = h.rem_euclid(24.0);
    }
    pub fn in_dialogue(&self) -> bool {
        self.talking.is_some()
    }
    pub fn inventory(&self) -> &Inventory {
        &self.inv
    }
    pub fn quests(&self) -> &QuestLog {
        &self.quests
    }
    pub fn ledger(&self) -> &SaveLedger {
        &self.ledger
    }
    pub fn xp(&self) -> u64 {
        self.xp
    }
    pub fn npc_count(&self) -> usize {
        self.npcs.len()
    }
    /// (name, feet position, drawn) of townsperson `i`.
    pub fn npc(&self, i: usize) -> (&'static str, Vec3, bool) {
        (self.defs[i].name, self.npcs[i].pos, !self.npcs[i].indoors)
    }
    pub fn npc_state(&self, i: usize) -> &NpcState {
        &self.npcs[i]
    }
    /// Index of a townsperson by key (`"eleni"`, `"stavros"`, ...).
    pub fn npc_index(&self, key: &str) -> Option<usize> {
        self.defs.iter().position(|d| d.key == key)
    }
    /// Townsfolk whose meshes have been built so far.
    pub fn meshes_ready(&mut self) -> usize {
        self.poll_builds();
        self.heroes.iter().filter(|h| h.is_some()).count()
    }
    /// The player's current talk partner.
    pub fn talking_to(&self) -> Option<usize> {
        self.talking.as_ref().map(|t| t.npc)
    }
    pub fn pickups(&self) -> &[Pickup] {
        &self.pickups
    }

    fn world(&self) -> World<'_> {
        World { tags: &self.tags, inv: &self.inv, quests: &self.quests, ledger: &self.ledger }
    }

    /// Skill ranks from what the player has done: persuasion grows with
    /// finished favours, awareness with rumours heard, repair with the cars.
    pub fn skill_ranks(&self) -> BTreeMap<KotorSkill, i32> {
        let mut m = BTreeMap::new();
        m.insert(KotorSkill::Persuade, 1 + self.quests.completed_ids.len() as i32);
        let rumours = ["rumour_ridge", "rumour_tunnel", "rumour_surf"].iter().filter(|f| self.ledger.has_granted(f)).count() as i32;
        m.insert(KotorSkill::Awareness, rumours);
        m.insert(KotorSkill::Repair, 1 + self.quests.is_completed("engine_trouble") as i32 + self.quests.is_completed("roll_cage") as i32);
        m
    }

    fn toast(&mut self, s: impl Into<String>) {
        self.toasts.push((s.into(), 4.0));
        if self.toasts.len() > 4 {
            self.toasts.remove(0);
        }
    }

    fn item_name(&self, id: &str) -> String {
        self.catalog.get(id).map_or_else(|| id.to_string(), |d| d.name.clone())
    }

    fn give(&mut self, id: &str, n: u32, ev: &mut RpgEvents) {
        if self.inv.add_item(id, n, &self.catalog).is_ok() {
            ev.items.push((id.to_string(), n));
            let name = self.item_name(id);
            self.toast(if n > 1 { format!("+{n} {name}") } else { format!("+ {name}") });
        } else {
            self.toast("Your pack is full");
        }
    }

    fn unlock(&mut self, u: Unlock, ev: &mut RpgEvents) {
        let msg = match u {
            Unlock::WingsuitLicence => {
                self.wingsuit = true;
                "Wingsuit licence granted: press G while falling".to_string()
            }
            Unlock::Car(i) => {
                if let Some(c) = self.cars.get_mut(i as usize) {
                    *c = true;
                }
                format!("{} unlocked at the harbour", if i == 0 { "Roadster" } else { "Buggy" })
            }
            Unlock::BoardTier(k) => {
                self.board_tier = self.board_tier.max(k);
                format!("New board: {}", if k >= 2 { "the cypress longboard" } else { "Eleni's shortboard" })
            }
        };
        ev.unlocks.push(u);
        self.toast(msg);
    }

    fn apply(&mut self, fx: &[Effect], ev: &mut RpgEvents) {
        for e in fx {
            match e {
                Effect::Give(i, n) => self.give(i, *n, ev),
                Effect::Take(i, n) => {
                    let _ = self.inv.remove_item(i, *n);
                }
                Effect::Accept(q) => {
                    if let Some(def) = self.quest_defs.get(*q).cloned() {
                        let title = def.title.clone();
                        if self.quests.accept(def).is_ok() {
                            self.toast(format!("New quest: {title}"));
                            self.sync_objectives();
                        }
                    }
                }
                Effect::Advance(q, o) => {
                    let _ = self.quests.advance_objective(q, o, 1);
                }
                Effect::Complete(q) => {
                    self.sync_objectives();
                    if let Ok(rew) = self.quests.complete(q) {
                        self.xp += rew.xp;
                        let title = self.quest_defs.get(*q).map_or(q.to_string(), |d| d.title.clone());
                        self.toast(format!("Quest complete: {title}  (+{} XP)", rew.xp));
                        ev.quests_completed.push(q.to_string());
                    }
                }
                Effect::Set(f) => {
                    self.ledger.grant_once(*f);
                }
                Effect::Unlock(u) => self.unlock(*u, ev),
            }
        }
    }

    /// Objectives named `item:<id>` follow the inventory (never backwards).
    fn sync_objectives(&mut self) {
        let mut adv = Vec::new();
        for (qid, st) in &self.quests.quests {
            if !self.quests.is_active(qid) {
                continue;
            }
            for o in &st.def.objectives {
                if let Some(item) = o.id.strip_prefix("item:") {
                    let have = self.inv.count(item).min(o.required_count);
                    if have > o.current_count {
                        adv.push((qid.clone(), o.id.clone(), have - o.current_count));
                    }
                }
            }
        }
        for (q, o, d) in adv {
            let _ = self.quests.advance_objective(&q, &o, d);
        }
    }

    fn pickup_visible(&self, p: &Pickup) -> bool {
        !p.taken && p.when.as_ref().is_none_or(|c| self.world().holds(c))
    }

    // ------------------------------------------------------------------ step

    /// Advance town life one fixed 120 Hz step.
    pub fn step_120hz(&mut self, input: &PlayInput, player: &AnimState, world: &dyn WorldQuery, t: f32) -> RpgEvents {
        let mut ev = RpgEvents::default();
        let interact = input.interact && !self.prev.interact;
        let inv_key = input.inventory && !self.prev.inventory;
        let choice = if input.choice != 0 && input.choice != self.prev.choice { input.choice } else { 0 };
        self.prev = *input;
        self.t = t;
        self.frame += 1;
        self.player = *player;
        self.hour = (self.hour + DT * 24.0 / (self.cfg.day_minutes * 60.0)).rem_euclid(24.0);

        // workbench station tag
        let at_bench = (Vec2::new(player.pos.x, player.pos.z) - self.places.workshop).length() < 8.0;
        let bench = GameplayTag::new(TAG_WORKBENCH);
        if at_bench {
            self.tags.insert(bench);
        } else {
            self.tags.remove(&bench);
        }

        // townsfolk
        let talking_to = self.talking.as_ref().map(|t| t.npc);
        for (i, n) in self.npcs.iter_mut().enumerate() {
            let posed = self.heroes[i].as_ref().map(|h| (h.ch.sk.clone(), h.drawn_globals(), h.model()));
            let fwd = Vec3::new(n.yaw.sin(), 0.0, n.yaw.cos());
            let o = self.phys[i].step(n.pos, fwd * n.speed, n.yaw, world, t, posed.as_ref().map(|(s, g, m)| (s, g, *m)), false);
            if o.down || o.stood_up {
                // knocked over: the routine waits until they are back up
                if let Some((p, y)) = o.feet {
                    n.pos = p;
                    n.yaw = y;
                }
                n.speed = 0.0;
                continue;
            }
            n.step(DT, self.hour, t, player, talking_to == Some(i), &self.places, &self.nav, world);
            if o.push != Vec3::ZERO {
                let q = n.pos + o.push * DT;
                if !world.blocked(q, 0.3) {
                    n.pos = q;
                }
            }
        }
        for i in 0..self.npcs.len() {
            let (a, b) = self.npcs.split_at_mut(i + 1);
            for other in b.iter_mut() {
                NpcState::separate(&mut a[i], other);
            }
        }
        for (n, gn) in self.npcs.iter_mut().zip(self.ground_n.iter_mut()) {
            let p = Vec2::new(n.pos.x, n.pos.z);
            n.pos.y = self.nav.stand_height(world, p);
            *gn = if self.nav.deck_height(p).is_some() { Vec3::Y } else { world.normal(p.x, p.y) };
        }

        // pickups
        for k in 0..self.pickups.len() {
            if !self.pickup_visible(&self.pickups[k]) {
                continue;
            }
            let p = &self.pickups[k];
            let reach = if p.underwater { 2.2 } else { 1.3 };
            let body = player.pos + Vec3::Y * if p.underwater { 0.4 } else { 0.3 };
            let d = if p.underwater { (body - p.pos).length() } else { (Vec2::new(body.x, body.z) - Vec2::new(p.pos.x, p.pos.z)).length() + 0.5 * (body.y - p.pos.y).abs().max(0.0) };
            if d < reach && player.mode != AvatarMode::Driving {
                let item = p.item;
                self.pickups[k].taken = true;
                self.give(item, 1, &mut ev);
            }
        }
        // riding a wave counts for the glass-off
        if player.mode == AvatarMode::Surf && player.mode_time >= 5.0 && self.quests.is_active("glass_off") {
            let done = self.quests.quests.get("glass_off").is_some_and(|s| s.def.objectives.iter().any(|o| o.id == "ride" && o.is_complete()));
            if !done {
                let _ = self.quests.advance_objective("glass_off", "ride", 1);
                self.toast("Wave ridden! Tell Eleni.");
            }
        }
        self.sync_objectives();

        // conversation / prompt / inventory
        if let Some(tk) = self.talking.as_mut() {
            tk.session.advance_time(DT);
            let npc = tk.npc;
            let far = (self.npcs[npc].pos - player.pos).length() > TALK_BREAK;
            if far || tk.session.finished {
                self.talking = None;
            } else {
                if interact {
                    tk.session.skip_current_entry();
                }
                if choice > 0 {
                    self.choose(choice as usize, &mut ev);
                }
            }
        } else {
            self.prompt = self.nearest_talkable(player).filter(|_| !self.hands_first);
            if inv_key {
                self.inv_open = !self.inv_open;
            }
            if interact && !self.inv_open {
                if let Some(i) = self.prompt {
                    self.start_talk(i, t);
                }
            }
            if interact && self.inv_open {
                if let Some((id, name, fills)) = self.next_bite() {
                    if self.inv.remove_item(&id, 1).is_ok() {
                        ev.ate = fills;
                        self.toasts.push((format!("{name}, eaten"), 2.5));
                    }
                }
            }
            if self.inv_open && choice > 0 {
                self.craft(choice as usize - 1, &mut ev);
            }
        }
        for tst in &mut self.toasts {
            tst.1 -= DT;
        }
        self.toasts.retain(|t| t.1 > 0.0);
        ev.in_dialogue = self.talking.is_some();
        ev.inventory_open = self.inv_open;
        ev
    }

    /// What the player would eat next, the more filling first: item, name, share of a day's food.
    #[must_use]
    pub fn next_bite(&self) -> Option<(String, String, f32)> {
        content::FILLS.iter().find(|(id, _)| self.inv.count(id) > 0).map(|(id, f)| ((*id).to_string(), self.catalog.get(id).map_or_else(|| (*id).to_string(), |d| d.name.clone()), *f))
    }

    fn nearest_talkable(&self, player: &AnimState) -> Option<usize> {
        if !matches!(player.mode, AvatarMode::Walk | AvatarMode::Crouch | AvatarMode::Sprint) {
            return None;
        }
        let fwd = Vec2::new(player.yaw.sin(), player.yaw.cos());
        let pp = Vec2::new(player.pos.x, player.pos.z);
        let mut best: Option<(usize, f32)> = None;
        for (i, n) in self.npcs.iter().enumerate() {
            if n.indoors || (n.pos.y - player.pos.y).abs() > 1.5 {
                continue;
            }
            let d = Vec2::new(n.pos.x, n.pos.z) - pp;
            let l = d.length();
            if l > TALK_RANGE {
                continue;
            }
            // prefer whoever is in front of the player
            let score = l - 1.2 * fwd.dot(d / l.max(1e-3));
            if best.is_none_or(|b| score < b.1) {
                best = Some((i, score));
            }
        }
        best.map(|b| b.0)
    }

    /// How far the townsperson is whom the player would talk to now.
    pub fn talks_from(&self, player: &AnimState) -> Option<f32> {
        let n = &self.npcs[self.nearest_talkable(player)?];
        Some(n.pos.with_y(0.0).distance(player.pos.with_y(0.0)))
    }

    /// Begin talking to townsperson `i` (also used by scripted runs).
    pub fn start_talk(&mut self, i: usize, t: f32) -> bool {
        let Some(root) = self.dialogues[i].opener(&self.world()) else {
            return false;
        };
        let Some(session) = self.dialogues[i].session(root) else {
            return false;
        };
        self.talking = Some(Talking { npc: i, session, t0: t });
        self.inv_open = false;
        self.prompt = None;
        true
    }

    /// Replies on screen now: (number shown, text).
    pub fn replies(&self) -> Vec<(usize, String)> {
        let Some(tk) = &self.talking else {
            return Vec::new();
        };
        let ranks = self.skill_ranks();
        self.dialogues[tk.npc].available(&tk.session, &ranks, &self.world()).into_iter().enumerate().map(|(k, r)| (k + 1, r.text.clone())).collect()
    }

    /// Current line: (speaker name, text, finished reading).
    pub fn current_line(&self) -> Option<(&'static str, String, bool)> {
        let tk = self.talking.as_ref()?;
        let e = tk.session.current_entry()?;
        Some((self.defs[tk.npc].name, e.text.clone(), tk.session.entry_finished))
    }

    /// Pick reply `n` (1-based) of the running conversation.
    pub fn choose(&mut self, n: usize, ev: &mut RpgEvents) -> bool {
        let Some(tk) = self.talking.as_ref() else {
            return false;
        };
        let npc = tk.npc;
        let ranks = self.skill_ranks();
        let dlg = &self.dialogues[npc];
        let avail = dlg.available(&tk.session, &ranks, &self.world());
        let Some(rep) = avail.get(n.wrapping_sub(1)) else {
            return false;
        };
        let rid = rep.id.clone();
        let node = tk.session.current_entry_id.clone().unwrap_or_default();
        let fx = dlg.reply(&node, &rid).map(|r| r.fx.clone()).unwrap_or_default();
        // the generic graph validates the choice and records it in the ledger
        if dlg.graph.select_choice(&node, &rid, &self.tags, &self.inv, &self.quests, &mut self.ledger).is_err() {
            return false;
        }
        let tk = self.talking.as_mut().expect("checked above");
        if tk.session.cast_vote(talk::PLAYER, &rid, &ranks).is_err() {
            return false;
        }
        let _ = tk.session.resolve_votes(true);
        let finished = tk.session.finished;
        self.apply(&fx, ev);
        if finished {
            self.talking = None;
        }
        true
    }

    /// Craft recipe `k` (0-based, in the panel's order).
    pub fn craft(&mut self, k: usize, ev: &mut RpgEvents) -> bool {
        let Some((id, _)) = self.recipe_names.get(k).cloned() else {
            return false;
        };
        match self.crafting.craft(&id, &mut self.inv, &self.tags, &self.catalog) {
            Ok(()) => {
                let out = self.crafting.recipes[&id].output_item_id.clone();
                let name = self.item_name(&out);
                ev.items.push((out, 1));
                self.toast(format!("Crafted: {name}"));
                self.sync_objectives();
                true
            }
            Err(e) => {
                let msg = match e {
                    foreplay_rpg::RpgError::MissingRequiredTag(..) => "Needs Stavros' workbench at the harbour".to_string(),
                    foreplay_rpg::RpgError::InsufficientItems { item_id, needed, available } => {
                        format!("Need {} {} (have {available})", needed, self.item_name(&item_id))
                    }
                    other => format!("Cannot craft: {other}"),
                };
                self.toast(msg);
                false
            }
        }
    }

    // ------------------------------------------------------------------ drawing

    /// Real people play the townsfolk instead of the figures of the [`Preset`](content::NpcDef)s.
    pub fn use_persona_people(&mut self) {
        if self.cfg.detail.is_none() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let (order, waits) = (Self::build_order(&self.npcs), Arc::downgrade(&self.waits));
        let work = move || {
            let moves = super::people::shared_motion(&Style::default()).database();
            let mut undressed = Vec::new();
            for i in order {
                let Some(name) = STORY.get(i) else { continue };
                let Some(body) = GamePerson::named_in(name, FAR_HAIR, |o| wardrobe::painted(name, o)) else { continue };
                undressed.push((i, *name, name.to_string(), body.fitting()));
                if tx.send((i, Built::Person(Box::new(body), moves.clone()))).is_err() {
                    return;
                }
            }
            // Tests have better things to do.
            if !cfg!(test) {
                wardrobe::keep_dressed(&undressed, &|| waits.strong_count() > 0, |i, c| tx.send((i, Built::Clothes(Box::new(c)))).is_ok());
            }
        };
        std::thread::Builder::new().name("story-people".into()).spawn(work).ok();
        self.heroes.iter_mut().for_each(|h| *h = None);
        self.lods.iter_mut().for_each(|l| *l = None);
        self.textured.clear();
        self.build_rx = Some(rx);
    }

    fn poll_builds(&mut self) {
        let Some(rx) = &self.build_rx else {
            return;
        };
        // headless captures (FP_WAIT_MODELS=1) wait for every body so shots are complete
        let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
        loop {
            let got = if wait { rx.recv().ok() } else { rx.try_recv().ok() };
            let Some((i, b)) = got else { break };
            let mut h = match b {
                Built::Model(a) => {
                    let pre = self.defs[i].preset;
                    let mut h = Hero::from_model(a, pre.prop, self.defs[i].gait, pre.prop.height);
                    h.set_idle_clip(None);
                    h
                }
                Built::Sdf(ch) => Hero::from_character(Arc::new(ch), self.defs[i].gait),
                Built::Person(body, moves) => {
                    let Some(h) = Hero::of_person(*body, moves) else { continue };
                    h
                }
                Built::Clothes(c) => {
                    if let Some(h) = &mut self.heroes[i] {
                        h.change_into(*c);
                    }
                    continue;
                }
            };
            h.set_board_tier(0);
            h.set_idle_style(idle_style(self.defs[i].key, i as u32));
            self.heroes[i] = Some(h);
        }
    }

    /// Camera position this frame (the animation LOD is measured from it).
    pub fn set_camera(&mut self, eye: Vec3) {
        self.cam = Some(eye);
    }

    /// Imported-model townsfolk drawn by the last [`Self::draws`] call.
    pub fn textured(&self) -> Vec<crate::play::TexturedDraw> {
        self.textured.clone()
    }

    /// Townsfolk and pickups for this frame. People are skinned every frame
    /// within 30 m of the camera, every third frame to 80 m, frozen (moved
    /// rigidly) beyond, and hidden past 160 m. Imported bodies land in
    /// [`Self::textured`].
    pub fn draws(&mut self, t: f32) -> Vec<DynDraw> {
        self.poll_builds();
        let mut out = Vec::new();
        self.textured.clear();
        let world_t = t;
        let eye = self.cam.unwrap_or(self.player.pos);
        let talking_to = self.talking.as_ref().map(|tk| (tk.npc, tk.session.entry_finished));
        let (npcs, ground_n, frame, aside) = (&self.npcs, &self.ground_n, self.frame, self.aside);
        let roads = &self.roads;
        // everybody has a body of their own, so they can take their poses side by side
        let mut town: Vec<_> = self.heroes.iter_mut().zip(&mut self.phys).zip(&mut self.lods).collect();
        let posed = crate::workers::each_mut(&mut town, |i, ((hero, phys), lod)| -> (Vec<DynDraw>, Vec<crate::play::TexturedDraw>) {
            let n = &npcs[i];
            let d = (n.pos - eye).length();
            let Some(hero) = hero.as_mut().filter(|_| !n.indoors && d <= 160.0) else { return Default::default() };
            let speaking = talking_to.is_some_and(|(k, fin)| k == i && !fin);
            hero.set_talk(if speaking { 0.85 } else { n.talk });
            hero.set_look_at(n.look_at);
            // imported bodies: chatting plays a retargeted surf_anims idle, a
            // conversation with the player the procedural talk gestures
            let with_player = talking_to.is_some_and(|(k, _)| k == i);
            hero.set_talking(with_player);
            let chat = n.activity() == content::Act::Chat && !with_player;
            hero.set_idle_clip(chat.then_some(CHAT_CLIPS[i % CHAT_CLIPS.len()]));
            if let Some(p) = &mut hero.person {
                // whoever still takes a pose beside the game is told with the next one
                if let Some(b) = p.body.here() {
                    b.seen_from(d);
                }
                p.from = d;
                (p.aside, p.steady) = (aside && !phys.active(), d < 30.0);
            }
            let every = if d < 30.0 || with_player { 1 } else if d < 80.0 { 3 } else { u64::MAX };
            let a = n.anim_state();
            if let Some(l) = lod.as_ref().filter(|_| every != 1 && (every == u64::MAX || (frame + i as u64) % every != 0) && !(phys.active() && d < 80.0)) {
                // move the cached pose rigidly to the current position
                let old = Mat4::from_rotation_translation(Quat::from_rotation_y(l.at.1), l.at.0);
                let new = Mat4::from_rotation_translation(Quat::from_rotation_y(a.yaw), a.pos);
                let dm = new * old.inverse();
                return (
                    l.draws.iter().map(|dd| DynDraw { model: dm * dd.model, ..dd.clone() }).collect(),
                    l.textured.iter().map(|td| crate::play::TexturedDraw { model: dm * td.model, ..td.clone() }).collect(),
                );
            }
            // standing on a road: the plane through the drawn ribbon top
            let mut at = a.pos;
            if let Some(top) = roads.top(at.x, at.z) {
                if top > at.y && top - at.y < 0.45 {
                    at.y = top;
                }
            }
            let ground = PlaneWorld { at, n: ground_n[i] };
            let draws = if phys.active() { hero.pose_with(&a, &ground, world_t, Some(&mut **phys)) } else { hero.pose(&a, &ground, world_t) };
            let tex = hero.textured();
            **lod = Some(Lod { draws: draws.clone(), textured: tex.clone(), at: (a.pos, a.yaw) });
            (draws, tex)
        });
        for (draws, tex) in posed {
            out.extend(draws);
            self.textured.extend(tex);
        }
        for p in &self.pickups {
            if !(self.pickup_visible(p) || !pickups::WATCHED.is_empty()) || (p.pos - eye).length() > 220.0 {
                continue;
            }
            if let Some(m) = self.pickup_meshes.get(p.item) {
                out.push(DynDraw { skin: None, mesh: m.clone(), model: pickups::model(p, t) });
            }
        }
        out
    }

    /// Where pickup `n` lies, for a look at it.
    pub fn pickup_at(&self, n: usize) -> Option<Vec3> {
        Some(self.pickups.get(n)?.pos)
    }

    /// Cinematic camera while talking: (eye, target, vertical fov radians).
    pub fn camera_override(&self) -> Option<(Vec3, Vec3, f32)> {
        let tk = self.talking.as_ref()?;
        let n = &self.npcs[tk.npc];
        // the posed head once the person has been drawn, else from their height
        let posed = self.lods[tk.npc].is_some();
        let speaker = match self.heroes[tk.npc].as_ref() {
            Some(h) if posed => h.head_pos(),
            _ => n.head_guess(self.defs[tk.npc].preset.prop.height),
        };
        let listener = self.player.pos + Vec3::Y * 1.66;
        let cam = tk.session.active_camera.clone().unwrap_or_default();
        // once the line has been read, cut to the player for the reply
        let preset = if tk.session.entry_finished {
            match cam.preset {
                foreplay_rpg::CameraShotPreset::ListenerOverShoulder => foreplay_rpg::CameraShotPreset::SpeakerOverShoulder,
                _ => foreplay_rpg::CameraShotPreset::ListenerOverShoulder,
            }
        } else {
            cam.preset.clone()
        };
        Some(talk::shot(&preset, cam.fov_deg, speaker, listener, self.t - tk.t0))
    }

    /// Prompts, dialogue panel, inventory / crafting, quest tracker, toasts.
    pub fn show(&self, s: &mut super::screen::Screen) {
        ui::show(self, s);
    }
}

/// Ground under one townsperson as a plane (their position and the slope
/// sampled at the last step), so `draws` can run foot IK without the world.
/// Each townsperson's standing idle: a stance that suits the role, knobs
/// varied per person.
fn idle_style(key: &str, seed: u32) -> crate::play::hero::idle::IdleStyle {
    use crate::play::hero::idle::{IdleStyle, Stance};
    let stance = match key {
        "thanos" | "despina" => Stance::HandsOnHips,
        "stavros" | "nikos" => Stance::ArmsCrossed,
        "ilias" | "lefteris" => Stance::HandsBehind,
        "eleni" | "kyra" | "sofia" => Stance::Contrapposto,
        "yannis" | "marco" | "anna" => Stance::Relaxed,
        _ => return IdleStyle::varied(seed),
    };
    let mut s = IdleStyle::townsfolk(stance, seed);
    match key {
        // the lifeguard scans the water, the lost visitor looks about
        "thanos" | "anna" => s.look_around = 0.95,
        "lefteris" => s.fidget = 0.15,
        _ => {}
    }
    s
}

struct PlaneWorld {
    at: Vec3,
    n: Vec3,
}

impl WorldQuery for PlaneWorld {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.at.y - (self.n.x * (x - self.at.x) + self.n.z * (z - self.at.z)) / self.n.y.max(0.2)
    }
    fn blocked(&self, _p: Vec3, _r: f32) -> bool {
        false
    }
    fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
        Vec2::ZERO
    }
    fn surface(&self, _x: f32, _z: f32) -> foreplay_gameplay::Surface {
        foreplay_gameplay::Surface::Cobble
    }
    fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<foreplay_gameplay::WaterSample> {
        None
    }
}

#[cfg(test)]
mod tests;

