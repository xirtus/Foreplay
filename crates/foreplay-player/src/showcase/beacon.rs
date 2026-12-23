// SPDX-License-Identifier: MPL-2.0
//! The Last Beacon. Independent IR-authored coastal RPG for the Hyper capability
//! benchmark. Mirrors the *lifecycle* of objectives gated by event, source and
//! target (GameplayTagContainer.h, Hyper quest data) and the participant replay
//! boundary in HyperSaveStoreTests.cpp. All story, tuning and content are local.
//! The replay is a controller. It cannot bypass proximity, travel or item cost.

use super::{Game, adventure::ability, api::*, terrain, village};
use bevy_math::{Quat, Vec2, Vec3, vec3};
use foreplay_abilities::{
    AbilitySystemComponent, AttributeModifier, AttributeSet, EffectDuration, GameplayEffect,
    GameplayTagContainer, ModifierOp, ResourceCost,
    duel::{DuelState, IncomingAttack},
};
use foreplay_core::{
    experience::GameplayTagContainer as Facts,
    gameplay_query::{Objective, Pulse, Query, Registry, Route, Router},
};
use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_physics::expedition::{Expedition, Input, Mode};
use foreplay_rpg::{
    CraftingRecipe, CraftingRegistry, DialogueChoice, DialogueCondition, DialogueGraph,
    DialogueNode, EquipSlot, EquipmentSlots, Inventory, ItemCatalog, ItemCategory, ItemDef,
    ItemRarity, ItemStack, QuestDef, QuestLog, QuestObjective, QuestReward, RecipeIngredient,
    SaveLedger,
    settlement::{Activity, CropStage, Region, Settlement, Status},
};

pub const SCENE: &str = include_str!("../../../../templates/hyper-rpg/last_beacon.fscn");

pub mod keys {
    pub const JUMP: u16 = 1;
    pub const SPRINT: u16 = 2;
    pub const MOUNT: u16 = 4;
    pub const CAMERA: u16 = 8;
    pub const LEFT: u16 = 16;
    pub const RIGHT: u16 = 32;
    pub const UP: u16 = 64;
    pub const DOWN: u16 = 128;
    pub const CLASS: u16 = 256;
    pub const PACK: u16 = 512;
    pub const JOURNAL: u16 = 1024;
    pub const SKILL: u16 = 2048;
    pub const CHART: u16 = 4096;
    pub const VAULT: u16 = 8192;
    pub const TONIC: u16 = 16384;
    pub const CALL: u16 = 32768;
}
const TREATY: &str = "treaty";
const GLASS: &str = "glass";
const ORE: &str = "ore";
const RING: &str = "signet";
const STONE: &str = "sunstone";
const TONIC: &str = "tea";
const BASE_HEADING: Vec3 = Vec3::NEG_Z;
const TIDE: f32 = -1.45;
const NORTH: f32 = -62.;
const SOUTH: f32 = 34.;
const EAST: f32 = 42.;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Quay,
    Grove,
    Farm,
    Pier,
    Light,
    Forge,
    Guild,
}
use Place::*;
const PLACES: [Place; 7] = [Quay, Grove, Farm, Pier, Light, Forge, Guild];
impl Place {
    fn tag(self) -> &'static str {
        [
            "harbor", "grove", "garden", "pier", "beacon", "workshop", "guild",
        ][self as usize]
    }
    fn region(self) -> Option<Region> {
        Region::ALL.get(self as usize).copied()
    }
}
struct Station {
    name: String,
    p: Vec3,
}
struct Spirit {
    at: Vec3,
    life: DuelState,
    known: bool,
    flare: u16,
    cast: u16,
    color: u32,
    mist: bool,
}
struct QuestTags {
    event: String,
    source: String,
    item: String,
    progress: Objective,
    graph: Router,
}
struct Schedule {
    grant: QuestDef,
    radius: f32,
    reach: f32,
    mana: f64,
    ore_cost: u64,
    ore_qty: u32,
}
pub(super) struct Beacon {
    player: Expedition,
    companion: Vec3,
    facing: f32,
    hero: DuelState,
    magic: AbilitySystemComponent,
    places: Vec<Station>,
    spirits: Vec<Spirit>,
    clock: u64,
    rules: Schedule,
    quest: QuestTags,
    log: QuestLog,
    ledger: SaveLedger,
    dialogue: DialogueGraph,
    village: Settlement,
    inventory: Inventory,
    items: ItemCatalog,
    recipes: CraftingRegistry,
    equipment: EquipmentSlots,
    branch: u8,
    guild: bool,
    tide: bool,
    signet: bool,
    harvest: bool,
    cast: u16,
    pulse: u16,
    hurt: u16,
    heals: u16,
    beam: Option<(Vec3, Vec3, u16)>,
    note: String,
    noted_at: u64,
    panel: u16,
    trees: Vec<Item>,
    audit: u64,
}
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn height(x: f32, z: f32) -> f32 {
    terrain::offset(Game::Hyper, x, z)
}
fn ground(p: Vec3) -> Vec3 {
    p.with_y(height(p.x, p.z))
}
fn horizontal(p: Vec3) -> Vec3 {
    p.with_y(0.)
}
fn positive(n: &IrNode, k: &str) -> Result<u32, String> {
    match n.properties.get(k) {
        Some(IrValue::I64(v)) if (1..=1_000_000).contains(v) => Ok(*v as u32),
        _ => Err(format!("{}.{} needs a positive integer", n.name, k)),
    }
}
fn real(n: &IrNode, k: &str) -> Result<f32, String> {
    match n.properties.get(k) {
        Some(IrValue::F64(v)) if (0.05..=100.).contains(v) => Ok(*v as f32),
        _ => Err(format!("{}.{} needs a positive distance", n.name, k)),
    }
}
fn label(n: &IrNode, k: &str) -> Result<String, String> {
    match n.properties.get(k) {
        Some(IrValue::String(v)) if !v.trim().is_empty() => Ok(v.clone()),
        _ => Err(format!("{}.{} needs text", n.name, k)),
    }
}
fn point(n: &IrNode) -> Result<Vec3, String> {
    if let Some(IrValue::Vec3(v)) = n.properties.get("position") {
        let p = Vec3::from_array(*v);
        if p.is_finite() && !blocked(p, 0.35) {
            return Ok(ground(p));
        }
    }
    Err(format!("{} needs a walkable position", n.name))
}
fn blocked(p: Vec3, r: f32) -> bool {
    p.x.abs() + r >= EAST || p.z - r <= NORTH || p.z + r >= SOUTH || village::blocked(p, r)
}
fn effect(key: &str, attr: &str, amount: f64, duration: EffectDuration) -> GameplayEffect {
    GameplayEffect {
        id: key.into(),
        duration,
        modifiers: vec![AttributeModifier {
            attribute: attr.into(),
            op: ModifierOp::Add,
            magnitude: amount,
        }],
        granted_tags: Default::default(),
        max_stacks: 1,
        period_ticks: None,
    }
}
fn gear(required: u32) -> (ItemCatalog, CraftingRegistry) {
    let mut catalog = ItemCatalog::new();
    for (id, name, category, rarity, weight) in [
        (
            ORE,
            "Cobalt",
            ItemCategory::Material,
            ItemRarity::Common,
            1.,
        ),
        (
            GLASS,
            "Tide glass",
            ItemCategory::Quest,
            ItemRarity::Rare,
            0.25,
        ),
        (
            RING,
            "Gale signet",
            ItemCategory::Armor,
            ItemRarity::Rare,
            0.2,
        ),
        (
            STONE,
            "Sunstone",
            ItemCategory::Quest,
            ItemRarity::Legendary,
            0.5,
        ),
        (
            TONIC,
            "Starroot tea",
            ItemCategory::Consumable,
            ItemRarity::Uncommon,
            0.1,
        ),
    ] {
        let mut def = ItemDef {
            id: id.into(),
            name: name.into(),
            category,
            rarity,
            weight,
            max_stack: 16,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        };
        if id == RING {
            def.equip_slot = Some(EquipSlot::Accessory1);
            def.equip_effects
                .push(effect("gale", "Focus", 8., EffectDuration::Infinite));
        }
        catalog.register(def);
    }
    let mut recipes = CraftingRegistry::new();
    recipes.register(CraftingRecipe {
        id: RING.into(),
        output_item_id: RING.into(),
        output_quantity: 1,
        ingredients: vec![RecipeIngredient {
            item_id: ORE.into(),
            quantity: required,
        }],
        required_tags: GameplayTagContainer::from_strs(&["Guild.Apprentice"]),
    });
    (catalog, recipes)
}
fn treaty() -> DialogueGraph {
    let mut graph = DialogueGraph::new();
    graph.add_node(DialogueNode {
        id: "quay".into(),
        speaker: "Mara".into(),
        text: "The north light is dark. Will you bring our fleet home?".into(),
        choices: [
            ("rescue", "Bring the fleet home"),
            ("study", "Study the old lenses"),
        ]
        .into_iter()
        .map(|(id, text)| DialogueChoice {
            id: id.into(),
            text: text.into(),
            next_node: None,
            conditions: vec![DialogueCondition::QuestActive(TREATY.into())],
            set_ledger_key: Some(id.into()),
        })
        .collect(),
    });
    graph
}

impl Beacon {
    pub const TICKS: u64 = 9600;
    pub const CONTROLS: &'static str =
        "WASD Move | G Use | E Q Options | F Cast | Space Pulse | I Pack | J Log | H Map";
    pub fn new() -> Result<Self, String> {
        Self::load(SCENE)
    }
    fn load(src: &str) -> Result<Self, String> {
        let scene = IrScene::from_fscn_str(src).map_err(err)?;
        let find = |tag: &str| {
            let mut it = scene
                .nodes
                .values()
                .filter(|n| n.groups.iter().any(|g| g == tag));
            let node = it.next().ok_or_else(|| format!("Missing {tag}"))?;
            if it.next().is_some() {
                return Err(format!("Duplicate {tag}"));
            }
            Ok(node)
        };
        let world = find("campaign")?;
        let hero = find("hero")?;
        let book = find("spellbook")?;
        let task = find("quest")?;
        let shop = find("workshop")?;
        let seed = u64::from(positive(world, "seed")?);
        let player = Expedition::new(point(hero)?);
        let mut places = Vec::new();
        for place in PLACES {
            let n = find(place.tag())?;
            places.push(Station {
                name: n.name.clone(),
                p: point(n)?,
            });
        }
        let mut spirits = vec![];
        for n in scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|g| g == "wisp"))
        {
            let Some(IrValue::I64(color @ 0..=0xffffff)) = n.properties.get("color") else {
                return Err("Need wisp color".into());
            };
            let mist = match &*label(n, "affinity")? {
                "Mist" => true,
                "Sun" => false,
                _ => return Err("Unknown affinity".into()),
            };
            spirits.push(Spirit {
                at: point(n)?,
                life: DuelState::new(
                    positive(n, "gas_health")?.into(),
                    Default::default(),
                    Default::default(),
                ),
                known: false,
                flare: 0,
                cast: 72,
                color: *color as u32,
                mist,
            });
        }
        spirits.sort_by(|a, b| b.at.z.total_cmp(&a.at.z));
        let required = positive(task, "required")?;
        if required as usize != spirits.len() || required > 16 {
            return Err("Quest stock mismatch".into());
        }
        let item = label(task, "objective_tag")?;
        let event = label(task, "event_tag")?;
        let source = label(task, "source_tag")?;
        let reg = Registry::new(&[&item, &event, &source, "Quest.Active"], &[]).map_err(err)?;
        let graph = Router::new(
            reg,
            vec![Route {
                id: 1,
                condition: Query::Has("Quest.Active".into()),
                opened: None,
                closed: None,
            }],
        )
        .map_err(err)?;
        let progress = Objective::new(1, &event, &item, Some(&source), required).map_err(err)?;
        let mana = positive(hero, "gas_mana")?.into();
        let mut attrs = AttributeSet::new();
        attrs.define("Mana", mana, 0., mana);
        attrs.define("Focus", 0., 0., 50.);
        let mut magic = AbilitySystemComponent::new(attrs);
        for (key, cd, costs) in [
            ("pulse", "pulse_cooldown_ticks", vec![]),
            (
                "tide",
                "spell_cooldown_ticks",
                vec![ResourceCost {
                    attribute: "Mana".into(),
                    amount: positive(book, "spell_cost")?.into(),
                }],
            ),
        ] {
            let mut spec = ability(key, positive(book, cd)?, costs);
            spec.ability_tags = GameplayTagContainer::from_strs(&["Ability.Tide"]);
            magic.grant_ability(spec);
        }
        let ore_qty = positive(shop, "ore_required")?;
        let ore_cost = u64::from(positive(shop, "ore_cost")?);
        if ore_qty > 10 || ore_cost * u64::from(ore_qty) > 18 {
            return Err("Guild stipend cannot fund the recipe".into());
        }
        let (mut items, recipes) = gear(ore_qty);
        items.items.get_mut(STONE).unwrap().name = label(task, "reward")?;
        let grant = QuestDef {
            id: TREATY.into(),
            title: label(find("harbor")?, "quest")?,
            prerequisites: vec![],
            objectives: [(GLASS, required), ("garden", 1), ("light", 1)]
                .into_iter()
                .map(|(id, required_count)| QuestObjective {
                    id: id.into(),
                    description: id.into(),
                    required_count,
                    current_count: 0,
                })
                .collect(),
            reward: QuestReward {
                xp: positive(world, "reward_xp")?.into(),
                gold: positive(world, "reward_gold")?.into(),
                items: vec![ItemStack {
                    item_id: STONE.into(),
                    quantity: 1,
                }],
                grant_tags: vec!["Story.Northlight".into()],
            },
        };
        let rules = Schedule {
            grant,
            radius: real(hero, "interact_radius")?,
            reach: real(book, "range")?,
            mana,
            ore_cost,
            ore_qty,
        };
        let trees = grow(seed, &places);
        let village = Settlement::new(seed);
        let companion = places[Quay as usize].p;
        Ok(Self {
            player,
            companion,
            hero: DuelState::new(
                positive(hero, "gas_health")?.into(),
                Default::default(),
                Default::default(),
            ),
            facing: 0.,
            magic,
            spirits,
            places,
            rules,
            quest: QuestTags {
                graph,
                progress,
                event,
                source,
                item,
            },
            log: QuestLog::new(),
            ledger: SaveLedger::new(),
            dialogue: treaty(),
            village,
            inventory: Inventory::new(12, 24.),
            items,
            recipes,
            equipment: EquipmentSlots::new(),
            branch: 0,
            guild: false,
            tide: false,
            signet: false,
            harvest: false,
            cast: 0,
            pulse: 0,
            hurt: 0,
            heals: 0,
            beam: None,
            note: String::new(),
            noted_at: 0,
            panel: 0,
            trees,
            clock: 0,
            audit: seed,
        })
    }
    fn at(&self, p: Place) -> &Station {
        &self.places[p as usize]
    }
    fn distance(&self, p: Vec3) -> f32 {
        self.player.position.distance(p)
    }
    fn here(&self) -> Option<Place> {
        PLACES
            .into_iter()
            .find(|p| self.distance(self.at(*p).p) <= self.rules.radius)
    }
    fn say(&mut self, word: impl Into<String>) {
        self.note = word.into();
        self.noted_at = self.clock
    }
    fn action(&mut self, a: Activity) -> Result<(), String> {
        let result = self.village.interact(a).map_err(err)?;
        self.say(result.message);
        Ok(())
    }
    fn mana(&self) -> f64 {
        self.magic.attributes.current("Mana").unwrap_or_default()
    }
    fn current(&self) -> &'static str {
        if self.tide { "Mist" } else { "Sun" }
    }
    fn choose(&mut self, study: bool) -> Result<(), String> {
        if self.branch != 0 {
            return self.action(Activity::Talk);
        }
        self.log.accept(self.rules.grant.clone()).map_err(err)?;
        self.dialogue
            .select_choice(
                "quay",
                if study { "study" } else { "rescue" },
                &Default::default(),
                &self.inventory,
                &self.log,
                &mut self.ledger,
            )
            .map_err(err)?;
        self.quest
            .graph
            .replace(&Facts::from_strs(&["Quest.Active"]))
            .map_err(err)?;
        self.branch = if study { 2 } else { 1 };
        self.tide = study;
        self.magic.apply_effect(effect(
            "path",
            "Focus",
            if study { 5. } else { 2. },
            EffectDuration::Infinite,
        ));
        if !study {
            self.hero.max_hp += 20.;
            self.hero.hp = self.hero.max_hp;
        }
        self.say(if study {
            "Scholar path   +5 focus"
        } else {
            "Rescuer path   +20 life"
        });
        Ok(())
    }
    fn workshop(&mut self, option: i8) -> Result<(), String> {
        if !self.guild {
            return Err("First join the Tide Guild".into());
        }
        let stock = self.inventory.count(ORE);
        if option < 0 {
            self.inventory.remove_item(ORE, 1).map_err(err)?;
            self.ledger.gold += self.rules.ore_cost;
            self.say("Cobalt order refunded");
        } else if stock < self.rules.ore_qty && !self.signet {
            let qty = if option > 0 {
                1
            } else {
                self.rules.ore_qty - stock
            };
            let cost = self.rules.ore_cost * u64::from(qty);
            if self.ledger.gold < cost {
                return Err("Need more gold".into());
            }
            self.inventory
                .add_item(ORE, qty, &self.items)
                .map_err(err)?;
            self.ledger.gold -= cost;
            self.say(format!("Bought {qty} cobalt for {cost} gold"));
        } else if !self.signet {
            let tags = GameplayTagContainer::from_strs(&["Guild.Apprentice"]);
            self.recipes
                .craft(RING, &mut self.inventory, &tags, &self.items)
                .map_err(err)?;
            self.equipment
                .equip(
                    EquipSlot::Accessory1,
                    RING,
                    &mut self.inventory,
                    &mut self.magic,
                    &self.items,
                )
                .map_err(err)?;
            self.signet = true;
            self.say("Forged and equipped a rare gale signet");
        } else {
            if self.ledger.gold < 3 {
                return Err("A tonic costs 3 gold".into());
            }
            self.inventory
                .add_item(TONIC, 1, &self.items)
                .map_err(err)?;
            self.ledger.gold -= 3;
            self.say("Bought starroot tea    6 to drink");
        }
        Ok(())
    }
    fn recover(&mut self, i: usize) -> Result<(), String> {
        if self.branch == 0 {
            return Err("Ask Mara about the fleet first".into());
        }
        let q = &mut self.quest;
        let tags = Facts::from_strs(&[&q.item]);
        let old = q.progress.count();
        q.graph
            .progress(
                &mut q.progress,
                Pulse::item(&q.event, Some(&q.source), &q.item, &tags, 1),
            )
            .map_err(err)?;
        if q.progress.count() != old + 1 {
            return Err("Glass rejected by objective".into());
        }
        self.inventory
            .add_item(GLASS, 1, &self.items)
            .map_err(err)?;
        self.log.advance_objective(TREATY, GLASS, 1).map_err(err)?;
        self.spirits[i].known = true;
        self.say("Recovered a shard of tide glass");
        Ok(())
    }
    fn relight(&mut self, s: Status) -> Result<(), String> {
        if !self.signet || !self.quest.progress.complete() || !self.harvest || !s.companion {
            return Err("Complete the guild, orchard, glass and crew tasks first".into());
        }
        if !s.built {
            return self.action(Activity::Build);
        }
        if !s.powered {
            return self.action(Activity::TogglePower);
        }
        self.action(Activity::Unlock)?;
        self.log
            .advance_objective(TREATY, "light", 1)
            .map_err(err)?;
        let reward = self.log.complete(TREATY).map_err(err)?;
        if !self.ledger.grant_once(TREATY) {
            return Err("Already paid".into());
        }
        self.inventory
            .remove_item(GLASS, self.quest.progress.goal())
            .map_err(err)?;
        for x in reward.items {
            self.inventory
                .add_item(&x.item_id, x.quantity, &self.items)
                .map_err(err)?
        }
        self.ledger.xp += reward.xp;
        self.ledger.gold += reward.gold;
        self.say("Northlight burns again");
        Ok(())
    }

    fn use_item(&mut self, option: i8) -> Result<(), String> {
        use Activity::*;
        if let Some(i) = self
            .spirits
            .iter()
            .position(|w| !w.known && w.life.hp <= 0. && self.distance(w.at) < 2.25)
        {
            return self.recover(i);
        }
        let place = self.here().ok_or("Move closer to a marker")?;
        let s = self.village.status();
        if option < 0 && !matches!(place, Forge | Pier) {
            return self.action(Wait);
        }
        match place {
            Quay if self.branch == 0 => self.choose(option > 0),
            Quay if option > 0 && s.harvest > 0 => self.action(DonateHarvest),
            Quay if s.trust < 20 && s.fish > 0 => self.action(DonateFish),
            Quay if s.trust < 20 && s.harvest > 0 => self.action(DonateHarvest),
            Quay if s.trust >= 20 && !s.companion => self.action(Recruit),
            Quay => self.action(Talk),
            Grove => self.action(GatherWood),
            Farm if self.branch == 0 => Err("Agree to help Mara first".into()),
            Farm if s.crop == CropStage::Empty || s.crop == CropStage::Withered => {
                self.action(Plant)
            }
            Farm if s.crop == CropStage::Harvestable => {
                self.action(Harvest)?;
                if !self.harvest {
                    self.harvest = true;
                    self.log
                        .advance_objective(TREATY, "garden", 1)
                        .map_err(err)?;
                }
                Ok(())
            }
            Farm if s.soil < 0.6 => self.action(Water),
            Farm => self.action(Wait),
            Pier if option < 0 && s.fishing => self.action(CancelFishing),
            Pier if option > 0 && s.fishing => self.action(Wait),
            Pier if s.fishing => self.action(Reel),
            Pier => self.action(Cast),
            Forge => self.workshop(option),
            Guild if !self.guild => {
                self.guild = true;
                self.ledger.gold += 18;
                self.say("Tide Guild    Apprentice stipend +18 gold");
                Ok(())
            }
            Guild => {
                self.tide = !self.tide;
                self.say(format!("{} attunement", self.current()));
                Ok(())
            }
            Light => self.relight(s),
        }
    }

    fn encounter(&mut self, input: LabInput) {
        let target = self
            .spirits
            .iter()
            .enumerate()
            .filter(|(_, w)| w.life.hp > 0.)
            .min_by(|(_, a), (_, b)| self.distance(a.at).total_cmp(&self.distance(b.at)))
            .map(|(i, _)| i);
        let spell = input.secondary;
        if let Some(i) = target
            && (spell || input.primary)
            && !input.modifier
            && self.distance(self.spirits[i].at) <= if spell { self.rules.reach } else { 2.7 }
            && self
                .magic
                .try_activate(if spell { "tide" } else { "pulse" })
                .is_ok()
        {
            let w = &mut self.spirits[i];
            let bonus = self.magic.attributes.current("Focus").unwrap_or_default();
            let damage = if spell {
                self.cast += 1;
                if w.mist == self.tide { 34. } else { 24. }
            } else {
                self.pulse += 1;
                self.magic
                    .apply_effect(effect("return", "Mana", 14., EffectDuration::Instant));
                19.
            } + bonus;
            w.life.resolve_incoming_attack(
                &IncomingAttack {
                    hp_damage: damage,
                    posture_damage: 15.,
                    ..Default::default()
                },
                None,
            );
            w.flare = 25;
            let d = w.at - self.player.position;
            self.facing = (-d.x).atan2(-d.z);
            self.beam = Some((
                self.player.position + Vec3::Y * 1.15,
                w.at + Vec3::Y * 1.2,
                21,
            ));
        }
        for w in &mut self.spirits {
            w.flare = w.flare.saturating_sub(1);
            w.life.step_tick();
            if w.life.hp <= 0. || self.player.position.distance(w.at) > 5.5 {
                continue;
            }
            w.cast -= 1;
            if w.cast == 0 {
                w.cast = 135;
                let before = self.hero.hp;
                self.hero.resolve_incoming_attack(
                    &IncomingAttack {
                        hp_damage: 19.,
                        block_chip_ratio: 0.1,
                        ..Default::default()
                    },
                    Some(&mut w.life.posture),
                );
                if self.hero.hp < before {
                    self.hurt = 28
                }
            }
        }
    }
    fn destination(&self) -> (Vec3, &'static str) {
        let s = self.village.status();
        let (p, name) = if self.branch == 0 {
            (Quay, "Meet Mara on the quay")
        } else if !self.guild {
            (Guild, "Join the Tide Guild")
        } else if !self.signet {
            (Forge, "Forge a gale signet")
        } else if s.wood < 3 && !s.built {
            (Grove, "Gather three logs")
        } else if s.trust < 20 && s.fish == 0 && s.harvest == 0 {
            (Pier, "Fish for the quay kitchen")
        } else if !s.companion {
            (Quay, "Feed the crew and recruit Mara")
        } else if let Some(w) = self
            .spirits
            .iter()
            .find(|w| !w.known && (w.at.z > -17. || self.harvest))
        {
            return (
                w.at,
                if w.life.hp <= 0. {
                    "Recover the tide glass"
                } else {
                    "Free the lantern wisp"
                },
            );
        } else if !self.harvest {
            (Farm, "Grow starroot for the crew")
        } else if !s.built {
            (Light, "Rebuild the beacon")
        } else if !s.powered {
            (Light, "Connect the wind grid")
        } else {
            (Light, "Open the lamp gallery")
        };
        (self.at(p).p, name)
    }
    fn prompt(&self, s: Status) -> &'static str {
        if self
            .spirits
            .iter()
            .any(|w| !w.known && w.life.hp <= 0. && self.distance(w.at) < 2.25)
        {
            return "G   Gather tide glass";
        }
        match self.here() {
            Some(Quay) if self.branch == 0 => "G   Rescue the fleet     E   Study the lenses",
            Some(Quay) if s.trust < 20 && (s.fish > 0 || s.harvest > 0) => "G   Donate food",
            Some(Quay) if s.trust >= 20 && !s.companion => "G   Recruit Mara",
            Some(Quay) => "G   Talk to Mara",
            Some(Guild) if !self.guild => "G   Join the guild and collect 18 gold",
            Some(Guild) => "G   Switch attunement",
            Some(Forge) if !self.guild => "Visit the Tide Guild first",
            Some(Forge) if self.signet => "G   Buy starroot tea for 3 gold",
            Some(Forge) if self.inventory.count(ORE) < self.rules.ore_qty => {
                "G   Buy cobalt set    E   Buy one    Q   Refund"
            }
            Some(Forge) => "G   Forge and equip signet     Q   Refund ore",
            Some(Grove) => "G   Gather three logs",
            Some(Pier) if s.bite => "G   Reel now",
            Some(Pier) if s.fishing => "Waiting for a bite     E   Wait     Q   Stow",
            Some(Pier) => "G   Cast your line",
            Some(Farm) if matches!(s.crop, CropStage::Empty | CropStage::Withered) => {
                "G   Sow starroot"
            }
            Some(Farm) if s.crop == CropStage::Harvestable => "G   Harvest starroot",
            Some(Farm) if s.soil < 0.6 => "G   Water the roots",
            Some(Farm) => "G   Wait two hours for growth",
            Some(Light) if !s.built => "G   Raise the mast",
            Some(Light) if !s.powered => "G   Connect the wind grid",
            Some(Light) => "G   Unlock the gallery",
            None if self
                .spirits
                .iter()
                .any(|w| w.life.hp > 0. && self.distance(w.at) <= self.rules.reach) =>
            {
                "F   Cast    Space   Pulse    Shift   Guard"
            }
            None => "J   Journal    H   Map    K   Skills    I   Pack",
        }
    }
}
fn grow(mut seed: u64, places: &[Station]) -> Vec<Item> {
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 40) as f32) / 16777216.
    };
    let mut trees: Vec<Item> = vec![Item::new(
        Shape::Box,
        vec3(0., -0.2, -14.),
        vec3(64., 0.4, 76.),
        0x31695a,
    )];
    for _ in 0..420 {
        let x = rand() * 61. - 30.5;
        let z = rand() * 73. - 50.5;
        let at = vec3(x, 0., z);
        let h = 3.7 + rand() * 5.5;
        if terrain::village_clearance(x, z) < 2.6
            || blocked(at, 2.3)
            || height(x, z) < -0.6
            || places.iter().any(|s| s.p.distance(at) < 3.6)
            || trees
                .iter()
                .any(|t| horizontal(t.position - at).length() < 2.9)
        {
            continue;
        }
        let color = [0xbc7740, 0x458354, 0x66904a, 0xb8bb53, 0x40826b][(rand() * 5.) as usize];
        trees.push(Item::new(
            Shape::Tree,
            at + Vec3::Y * h * 0.5,
            vec3(h * 0.62, h, h * 0.62),
            color,
        ));
    }
    trees
}
fn angle(f: Vec3, d: Vec3) -> f32 {
    (f.x * d.z - f.z * d.x).atan2(horizontal(f).dot(horizontal(d)))
}

impl Trial for Beacon {
    fn finished(&self) -> bool {
        self.log.is_completed(TREATY) || self.hero.hp <= 0.
    }
    fn step(&mut self, i: LabInput) {
        if self.finished() {
            return;
        }
        self.clock += 1;
        let held = |k: u16| i.buttons & k != 0;
        for k in [keys::PACK, keys::JOURNAL, keys::CHART, keys::SKILL] {
            if held(k) {
                self.panel = if self.panel == k { 0 } else { k }
            }
        }
        self.hurt = self.hurt.saturating_sub(1);
        if let Some((_, _, ref mut ttl)) = self.beam {
            *ttl -= 1;
            if *ttl == 0 {
                self.beam = None
            }
        }
        self.village.advance(1);
        self.hero.step_tick();
        self.magic.step_tick();
        self.magic.events.clear();
        if i.modifier && !self.hero.posture.is_guarding() {
            self.hero.posture.start_guard();
        }
        if !i.modifier {
            self.hero.posture.release_guard();
        }
        if held(keys::CLASS) {
            self.tide = !self.tide;
            self.say(format!("Attuned to {}", self.current()));
        }
        if held(keys::TONIC)
            && self.hero.hp < self.hero.max_hp
            && self.inventory.remove_item(TONIC, 1).is_ok()
        {
            self.hero.hp = (self.hero.hp + 42.).min(self.hero.max_hp);
            self.heals += 1;
            self.say("Starroot tea    Restored life");
        }
        let forward = horizontal(self.player.forward()).normalize_or(BASE_HEADING);
        let axis = |a, b| f32::from(u8::from(held(a))) - f32::from(u8::from(held(b)));
        let mut movement = forward * i.forward + forward.cross(Vec3::Y) * i.right;
        if self.player.mode == Mode::Swimming {
            movement.y = i.lift;
        }
        if i.modifier {
            movement *= 0.45;
        }
        self.player.step(
            Input {
                movement,
                look: Vec2::new(
                    axis(keys::RIGHT, keys::LEFT) * 0.018,
                    axis(keys::UP, keys::DOWN) * 0.011,
                ),
                sprint: held(keys::SPRINT),
                jump: held(keys::JUMP),
                vault: held(keys::VAULT),
                toggle_mount: held(keys::MOUNT),
                toggle_view: held(keys::CAMERA),
                water: Some(TIDE),
                ..Default::default()
            },
            height,
            blocked,
        );
        if horizontal(movement).length_squared() > 0.01 && self.beam.is_none() {
            self.facing = (-movement.x).atan2(-movement.z)
        }
        if let Some(region) = self.here().and_then(Place::region)
            && self.village.status().region != region
        {
            let _ = self.village.interact(Activity::Travel(region));
        }
        if held(keys::CALL)
            && let Err(e) = self.action(if self.village.status().following {
                Activity::WaitHere
            } else {
                Activity::Follow
            })
        {
            self.say(e)
        }
        if self.village.status().following {
            let delta = horizontal(self.player.position - self.companion);
            let next = ground(
                self.companion
                    + delta.normalize_or_zero() * (delta.length() - 1.6).clamp(0., 0.078),
            );
            if !blocked(next, 0.22) {
                self.companion = next
            }
        }
        self.encounter(i);
        if self.hero.hp > 0.
            && (i.interact || (i.lift != 0. && self.player.mode != Mode::Swimming))
            && let Err(e) = self.use_item(i.lift as i8)
        {
            self.say(e)
        }
        self.audit = [
            i.forward.to_bits(),
            i.right.to_bits(),
            i.lift.to_bits(),
            u32::from(i.buttons),
            i.primary as u32
                | (i.secondary as u32) << 1
                | (i.interact as u32) << 2
                | (i.modifier as u32) << 3,
        ]
        .into_iter()
        .fold(self.audit, |h, a| {
            (h ^ u64::from(a)).wrapping_mul(0x100000001b3)
        });
    }

    fn script(&self, tick: u64) -> LabInput {
        let mut out = LabInput::default();
        if self.finished() || tick < 45 {
            return out;
        }
        let s = self.village.status();
        let (goal, _) = self.destination();
        let p = self.player.position;
        // The same two intersections a player uses to get around the houses.
        let mut next = goal;
        if goal.z <= -9.0 {
            if p.z > 6. && p.x.abs() > 0.5 {
                next = vec3(0., 0., 6.)
            } else if goal.x > 5. && p.z > (goal.z + 0.24) {
                next = goal.with_x(0.)
            } else if goal.x.abs() < 0.2 && p.x > 0.28 {
                next = vec3(0., 0., -17.)
            }
        } else if goal == self.at(Quay).p {
            if p.x > 0.25 {
                next = vec3(0., 0., 4.)
            }
        } else if goal == self.at(Grove).p {
            if p.x > goal.x + 0.24 {
                next = goal.with_z(4.)
            }
        } else if (p.z - 4.).abs() > 0.24 {
            next = if p.x < -16. {
                vec3(-20., 0., 4.)
            } else {
                vec3(0., 0., 4.)
            };
        }
        let d = horizontal(next - p);
        if d.length() > 0.26 {
            let vel = d.normalize_or_zero();
            out.right = vel.x;
            out.forward = -vel.z;
            if d.length() > 1.2 {
                out.buttons = keys::SPRINT;
            }
        } else if (!s.fishing || s.bite) && tick.is_multiple_of(28) {
            out.interact = true;
        }
        if let Some(w) = self.spirits.iter().find(|w| !w.known && w.life.hp > 0.)
            && self.distance(w.at) <= self.rules.reach
        {
            out.secondary = self.distance(w.at) > 2.4;
            out.primary = !out.secondary;
            out.interact = false;
        }
        out
    }
    fn bearing(&self) -> Option<f32> {
        (!self.finished()).then(|| {
            angle(
                self.player.forward(),
                self.destination().0 - self.player.position,
            )
        })
    }
    fn journal(&self) -> Option<Vec<(String, String)>> {
        let s = self.village.status();
        let row = |key: &str, v: String| (key.to_owned(), v);
        let title = |name: &str, v: &str| row(name, v.into());
        let state = |ok| String::from(if ok { "Complete" } else { "Open" });
        Some(match self.panel {
            keys::PACK => vec![
                row(
                    "Satchel",
                    format!("{:.1} / 24 kg", self.inventory.current_weight(&self.items)),
                ),
                row("Purse", format!("{} gold", self.ledger.gold)),
                row(
                    "Cobalt",
                    format!("{} / {}", self.inventory.count(ORE), self.rules.ore_qty),
                ),
                row(
                    "Ring",
                    String::from(if self.signet {
                        "Gale signet   +8"
                    } else {
                        "Empty"
                    }),
                ),
                row("Tide glass", self.inventory.count(GLASS).to_string()),
                row(
                    "Provisions",
                    format!("{} bream   {} roots", s.fish, s.harvest),
                ),
                row("Lumber", format!("{} logs", s.wood)),
                row(
                    "6   Drink tea",
                    format!("{} left", self.inventory.count(TONIC)),
                ),
            ],
            keys::SKILL => vec![
                row(
                    "Attunement",
                    format!("{}   /   X to change", self.current()),
                ),
                row(
                    "Focus",
                    format!(
                        "{:.0}",
                        self.magic.attributes.current("Focus").unwrap_or_default()
                    ),
                ),
                title("Space   Pulse", "+14 mana"),
                row("F   Current", format!("{:.1} m", self.rules.reach)),
                title("Shift", "Guard and deflect"),
                title("C / Y", "Jump / vault"),
                title("Z / N", "Sprint / mount"),
                title("V / Arrows", "View / look"),
            ],
            keys::CHART => {
                let mut rows = vec![title("Brinehaven", "Distance / bearing")];
                for t in &self.places {
                    let d = t.p - self.player.position;
                    let a = angle(Vec3::NEG_Z, d);
                    let dir = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
                        [((a * 4. / std::f32::consts::PI).round() as i32).rem_euclid(8) as usize];
                    rows.push(row(&t.name, format!("{:.0} m  {dir}", d.length())));
                }
                rows
            }
            keys::JOURNAL => vec![
                row(&self.rules.grant.title, format!("{} XP", self.ledger.xp)),
                row(
                    "Mara",
                    String::from(match self.branch {
                        1 => "Rescuer",
                        2 => "Scholar",
                        _ => "Meet on quay",
                    }),
                ),
                row("Tide Guild", state(self.guild)),
                row("Forge signet", state(self.signet)),
                row("Mara   O to call", format!("{} trust", s.trust)),
                row(
                    "Starroot",
                    if self.harvest {
                        state(true)
                    } else {
                        s.crop_name().into()
                    },
                ),
                row(
                    "Glass",
                    format!(
                        "{} / {}",
                        self.quest.progress.count(),
                        self.quest.progress.goal()
                    ),
                ),
                row("Northlight", state(s.unlocked)),
            ],
            _ => return None,
        })
    }
    fn view(&self) -> LabView {
        use Shape::*;
        let p = self.player.position;
        let s = self.village.status();
        let mut items = self.trees.clone();
        let clock = self.clock as f32 / 120.;
        let (objective, name) = self.destination();
        let mut prop = |at: Vec3, offset: Vec3, id, h| {
            items.push(Item::new(
                Crystal,
                ground(at + offset),
                vec3(0.8, h, 0.8),
                id,
            ))
        };
        for (where_, id) in [
            (Guild, 0xffda61),
            (Grove, 0xd8a864),
            (Pier, 0x51becc),
            (Forge, if self.signet { 0xf6bf52 } else { 0xad6035 }),
            (Light, if s.unlocked { 0x416356 } else { 0x765747 }),
        ] {
            prop(self.at(where_).p, vec3(-1.1, 0., -0.9), id, 1.);
        }
        prop(
            self.at(Light).p,
            vec3(1.2, 0., -0.9),
            if s.powered { 0xff9c38 } else { 0x608499 },
            1.,
        );
        for i in -1..=1 {
            prop(
                self.at(Farm).p,
                vec3(0.72 * i as f32, 0., -1.3),
                0x68bf57,
                s.growth.clamp(0.05, 1.),
            );
        }
        prop(self.companion, Vec3::ZERO, 0xffda61, 1.);
        for w in &self.spirits {
            if w.known {
                continue;
            }
            let live = w.life.hp > 0.;
            let center = w.at
                + Vec3::Y * (if live { 1.22 } else { 0.54 } + 0.1 * (clock * 3.2 + w.at.z).sin());
            let color = if w.flare > 0 {
                0xffffff
            } else if !live {
                0x7de7eb
            } else if w.cast < 32 {
                0xff483f
            } else {
                w.color
            };
            items.push(
                Item::new(
                    if live { Rival } else { Crystal },
                    center,
                    if live {
                        vec3(1., 1.8, 0.8)
                    } else {
                        vec3(0.36, 0.8, 0.36)
                    },
                    color,
                )
                .rotated(Quat::from_rotation_y(0.3 * clock)),
            );
        }
        if !self.finished() {
            items.push(Item::new(
                Crystal,
                objective + Vec3::Y * (2.95 + 0.15 * clock.sin()),
                vec3(0.3, 0.59, 0.3),
                0xffdd83,
            ));
        }
        if let Some((start, end, t)) = self.beam {
            for j in 0..5 {
                let u = (1. - (t as f32 + j as f32) / 21.).clamp(0., 1.);
                let pt = start.lerp(end, u) + Vec3::Y * (1.7 * u * (1. - u));
                items.push(Item::new(
                    Sphere,
                    pt,
                    Vec3::splat(0.22 - j as f32 * 0.026),
                    if self.tide { 0x85e0ff } else { 0xffb653 },
                ));
            }
        }
        let mounted = self.player.mounted;
        let center = p + Vec3::Y * if mounted { 1.51 } else { 0.90 };
        if !self.player.first_person {
            let q = Quat::from_rotation_y(self.facing);
            if mounted {
                items.push(
                    Item::new(Glider, p + Vec3::Y * 0.52, vec3(1.85, 0.42, 2.65), 0xc59646)
                        .rotated(q),
                );
            }
            items.push(
                Item::new(
                    Hero,
                    center,
                    vec3(0.85, 1.8, 0.65),
                    if self.hurt > 0 { 0xfc6c48 } else { 0x48d8eb },
                )
                .rotated(q)
                .gesturing(if self.hero.posture.is_guarding() {
                    Gesture::Guard
                } else if self.beam.is_some() {
                    Gesture::Cast
                } else {
                    Gesture::Moving
                }),
            );
        }
        let completed = self.log.is_completed(TREATY);
        let failed = self.hero.hp <= 0.;
        let objective = if completed {
            format!("Fleet returned    +{} XP", self.ledger.xp)
        } else if failed {
            "Lost at sea    R to retry".into()
        } else {
            format!("{name}    {:.0} m", self.distance(objective))
        };
        let prompt = if !self.note.is_empty() && self.clock - self.noted_at < 125 {
            &self.note
        } else {
            self.prompt(s)
        };
        let status = format!(
            "{:02}:{:02}   {}   /   {}",
            s.hour,
            s.minute,
            s.weather_name(),
            prompt
        );
        LabView {
            focus: if self.player.first_person {
                self.player.camera().0
            } else {
                center
            },
            forward: self.player.forward(),
            distance: if self.player.first_person { 0.01 } else { 6.8 },
            items,
            objective,
            status,
            bars: [
                (
                    "Life",
                    (self.hero.hp / self.hero.max_hp).clamp(0., 1.) as f32,
                ),
                ("Mana", (self.mana() / self.rules.mana).clamp(0., 1.) as f32),
            ],
            completed,
            failed,
        }
    }
    fn state_hash(&self) -> u64 {
        let s = self.village.status();
        let mut h = self.audit;
        let mut put = |a: u64| h = (h ^ a).wrapping_mul(0x100000001b3);
        for a in self
            .player
            .position
            .to_array()
            .into_iter()
            .chain(self.player.velocity.to_array())
            .chain(self.companion.to_array())
            .chain([
                self.player.yaw,
                self.player.pitch,
                self.player.stamina,
                self.player.oxygen,
                s.soil,
                s.growth,
            ])
        {
            put(u64::from(a.to_bits()))
        }
        for v in [
            self.clock,
            self.hero.hp.to_bits(),
            self.mana().to_bits(),
            self.ledger.xp,
            self.ledger.gold,
            s.ticks,
            s.trust as u64,
            s.wood as u64,
            s.fish as u64,
            s.harvest as u64,
            s.crop as u64,
            s.discovered as u64,
            self.quest.progress.count() as u64,
            self.branch as u64,
            self.panel as u64,
            self.pulse as u64,
            self.cast as u64,
            self.heals as u64,
        ] {
            put(v)
        }
        for flag in [
            s.companion,
            s.following,
            s.built,
            s.powered,
            s.unlocked,
            s.fishing,
            self.guild,
            self.signet,
            self.harvest,
            self.tide,
            self.player.first_person,
            self.player.mounted,
            self.hero.posture.is_guarding(),
        ] {
            put(u64::from(flag))
        }
        for item in [GLASS, ORE, RING, STONE, TONIC] {
            put(self.inventory.count(item).into());
        }
        for w in &self.spirits {
            put(w.life.hp.to_bits());
            put(w.cast.into());
            put(w.known.into());
        }
        h
    }
    fn verify(&self) -> Result<String, String> {
        let s = self.village.status();
        if !self.ledger.has_granted(TREATY)
            || !self.log.is_completed(TREATY)
            || !self.quest.progress.complete()
            || !self.signet
            || self.inventory.count(STONE) != 1
            || !self.harvest
            || !s.unlocked
            || !s.companion
            || self.hero.hp <= 0.
            || s.discovered < 5
            || self.cast + self.pulse == 0
        {
            return Err("Fleet did not return".into());
        }
        Ok(format!(
            "Tide Guild / signet / crew / starroot / {} glass / grid lit / {} XP / {} gold",
            self.quest.progress.count(),
            self.ledger.xp,
            self.ledger.gold
        ))
    }
}
