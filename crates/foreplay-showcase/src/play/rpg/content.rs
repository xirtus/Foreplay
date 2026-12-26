//! Island RPG content: items, recipes, quests, the townsfolk roster with their
//! looks and daily routines, and every conversation. All original writing.
//!
//! Conversations are authored once here as [`Script`]s and compiled at
//! start-up into a `foreplay_rpg::DialogueGraph` (conditions, ledger keys)
//! and per-talk `CinematicDlgSession`s (line timing, camera cuts, skill
//! gates) by `rpg::talk`.

use crate::play::hero::anim::Gait;
use crate::play::hero::body::Build;
use crate::play::hero::build::Preset;
use crate::play::hero::look::{Beard, Bottom, Hair, Hat, Look, Shoes, Top};
use crate::play::hero::rig::Proportions;
use foreplay_rpg::{
    CameraShotPreset, CraftingRecipe, ItemCategory, ItemDef, ItemRarity, KotorSkill, QuestDef, QuestObjective, QuestReward,
    RecipeIngredient,
};
use foreplay_abilities::GameplayTagContainer;

/// Coins are an inventory item so dialogue conditions can test them.
/// What can be eaten, and how much of a day's food (2,000 kcal) it is: a ring of sesame bread of
/// 100 g has some 300 kcal, a fresh fig of 50 g has 37.
pub const FILLS: &[(&str, f32)] = &[("koulouri", 0.15), ("fig", 0.019)];
pub const COINS: &str = "coins";
/// Tag the player carries while standing at Stavros' workbench.
pub const TAG_WORKBENCH: &str = "station.workbench";

/// Something a quest or a choice unlocks for the rest of the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unlock {
    WingsuitLicence,
    /// Harbour car index (0 roadster, 1 buggy).
    Car(u8),
    /// Surfboard tier (1 shortboard, 2 heirloom longboard).
    BoardTier(u8),
}

/// Condition on the player's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cond {
    Has(&'static str, u32),
    Flag(&'static str),
    Active(&'static str),
    Done(&'static str),
    /// Quest active and every objective met.
    Ready(&'static str),
    Not(Box<Cond>),
}

pub fn not(c: Cond) -> Cond {
    Cond::Not(Box::new(c))
}

/// What a reply does when chosen (applied after the graph accepts it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Give(&'static str, u32),
    Take(&'static str, u32),
    Accept(&'static str),
    Advance(&'static str, &'static str),
    Complete(&'static str),
    Set(&'static str),
    Unlock(Unlock),
}

#[derive(Clone, Debug)]
pub struct Reply {
    pub id: String,
    pub text: &'static str,
    pub next: Option<&'static str>,
    pub conds: Vec<Cond>,
    pub gate: Option<(KotorSkill, i32)>,
    pub fx: Vec<Effect>,
}

impl Reply {
    pub fn when(mut self, c: Cond) -> Self {
        self.conds.push(c);
        self
    }
    pub fn gate(mut self, s: KotorSkill, rank: i32) -> Self {
        self.gate = Some((s, rank));
        self
    }
    pub fn fx(mut self, e: Effect) -> Self {
        self.fx.push(e);
        self
    }
}

pub fn r(text: &'static str, next: Option<&'static str>) -> Reply {
    Reply { id: String::new(), text, next, conds: Vec::new(), gate: None, fx: Vec::new() }
}

fn leave() -> Reply {
    r("[Leave]", None)
}

#[derive(Clone, Debug)]
pub struct Line {
    pub id: &'static str,
    pub cam: CameraShotPreset,
    pub text: &'static str,
    pub replies: Vec<Reply>,
}

fn l(id: &'static str, cam: CameraShotPreset, text: &'static str, replies: Vec<Reply>) -> Line {
    Line { id, cam, text, replies }
}

/// One character's conversation: entry points tried in order, then lines.
#[derive(Clone, Debug, Default)]
pub struct Script {
    pub openers: Vec<(&'static str, Vec<Cond>)>,
    pub lines: Vec<Line>,
}

impl Script {
    fn new(openers: Vec<(&'static str, Vec<Cond>)>, mut lines: Vec<Line>) -> Self {
        for line in &mut lines {
            for (k, rep) in line.replies.iter_mut().enumerate() {
                rep.id = format!("{}.{}", line.id, k + 1);
            }
        }
        Self { openers, lines }
    }
}

/// Where a routine step happens (resolved against the layout by `rpg::npc`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    /// Plaza at angle (rad) and fraction of its radius.
    Plaza(f32, f32),
    Church,
    Bar,
    Bakery,
    HarbourPlaza,
    /// Along the boardwalk 0..1.
    Boardwalk(f32),
    /// Pier index, 0 shore .. 1 sea end.
    Pier(usize, f32),
    SurfShop,
    /// Surf beach, metres along the shore.
    Beach(f32),
    /// Lookout, metres off to the side.
    Lookout(f32),
    TunnelShore,
    /// Home near town gate i.
    Home(usize),
    Workshop,
}

/// What a townsperson does on arrival.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Stand,
    /// Gesturing as if chatting.
    Chat,
    /// Working low (crouched).
    Crouch,
    /// Strolling around the spot within the radius.
    Wander(f32),
    /// Inside a house (not drawn).
    Indoors,
}

#[derive(Debug)]
pub struct NpcDef {
    pub key: &'static str,
    pub name: &'static str,
    pub role: &'static str,
    pub preset: Preset,
    pub gait: Gait,
    /// Walking speed factor.
    pub pace: f32,
    /// (game hour, place, activity), sorted by hour.
    pub routine: Vec<(f32, Place, Act)>,
    pub script: Script,
}

// ---------------------------------------------------------------------------
// items, recipes, quests

pub fn items() -> Vec<ItemDef> {
    let it = |id: &str, name: &str, cat: ItemCategory, rar: ItemRarity, stack: u32, w: f64| ItemDef {
        id: id.into(),
        name: name.into(),
        category: cat,
        rarity: rar,
        max_stack: stack,
        weight: w,
        equip_slot: None,
        equip_effects: Vec::new(),
        granted_ability: None,
    };
    use ItemCategory::*;
    use ItemRarity::*;
    vec![
        it(COINS, "Coins", Currency, Common, 99_999, 0.0),
        it("sea_glass", "Sea glass", Material, Uncommon, 20, 0.02),
        it("copper_wire", "Copper wire", Material, Common, 10, 0.3),
        it("spark_plug", "Spark plug", Material, Common, 4, 0.1),
        it("ignition_kit", "Ignition kit", Quest, Uncommon, 1, 0.6),
        it("fuel_can", "Fuel can", Quest, Common, 1, 6.0),
        it("scrap_steel", "Scrap steel", Material, Common, 10, 2.5),
        it("roll_bar", "Roll bar", Quest, Rare, 1, 9.0),
        it("wind_ribbon", "Wind ribbon", Quest, Common, 3, 0.05),
        it("dive_watch", "Old dive watch", Quest, Rare, 1, 0.15),
        it("dive_mask", "Dive mask", Material, Rare, 1, 0.4),
        it("altimeter", "Wrist altimeter", Material, Epic, 1, 0.1),
        it("old_longboard", "Cypress longboard", Quest, Legendary, 1, 9.5),
        it("sea_glass_lure", "Sea-glass lure", Material, Uncommon, 5, 0.05),
        it("koulouri", "Sesame koulouri", Consumable, Common, 10, 0.1),
        it("fig", "Fig", Consumable, Common, 20, 0.05),
    ]
}

pub fn recipes() -> Vec<(CraftingRecipe, &'static str)> {
    let ing = |id: &str, q: u32| RecipeIngredient { item_id: id.into(), quantity: q };
    vec![
        (
            CraftingRecipe {
                id: "ignition_kit".into(),
                output_item_id: "ignition_kit".into(),
                output_quantity: 1,
                ingredients: vec![ing("copper_wire", 2), ing("spark_plug", 1)],
                required_tags: GameplayTagContainer::new(),
            },
            "Ignition kit",
        ),
        (
            CraftingRecipe {
                id: "roll_bar".into(),
                output_item_id: "roll_bar".into(),
                output_quantity: 1,
                ingredients: vec![ing("scrap_steel", 3)],
                required_tags: GameplayTagContainer::from_strs(&[TAG_WORKBENCH]),
            },
            "Roll bar (at the harbour workbench)",
        ),
        (
            CraftingRecipe {
                id: "sea_glass_lure".into(),
                output_item_id: "sea_glass_lure".into(),
                output_quantity: 1,
                ingredients: vec![ing("sea_glass", 1), ing("copper_wire", 1)],
                required_tags: GameplayTagContainer::new(),
            },
            "Sea-glass lure",
        ),
    ]
}

/// Objectives whose id is `item:<id>` track the inventory count of that item.
pub fn quests() -> Vec<QuestDef> {
    let ob = |id: &str, d: &str, n: u32| QuestObjective { id: id.into(), description: d.into(), required_count: n, current_count: 0 };
    let q = |id: &str, title: &str, pre: &[&str], obs: Vec<QuestObjective>, xp: u64| QuestDef {
        id: id.into(),
        title: title.into(),
        prerequisites: pre.iter().map(|s| s.to_string()).collect(),
        objectives: obs,
        reward: QuestReward { xp, ..Default::default() },
    };
    vec![
        q(
            "glass_off",
            "The Glass-Off",
            &[],
            vec![ob("item:sea_glass", "Collect sea glass on the surf beach", 3), ob("ride", "Ride a wave standing for five seconds", 1)],
            150,
        ),
        q("heirloom", "Cypress and Salt", &["glass_off"], vec![ob("item:old_longboard", "Find the old longboard near the tunnel spur", 1)], 300),
        q(
            "engine_trouble",
            "Engine Trouble",
            &[],
            vec![ob("item:ignition_kit", "Craft an ignition kit (Tab)", 1), ob("item:fuel_can", "Fetch the fuel can from the long pier", 1)],
            200,
        ),
        q("roll_cage", "Roll Cage", &["engine_trouble"], vec![ob("item:roll_bar", "Weld a roll bar at Stavros' workbench", 1)], 200),
        q(
            "first_flight",
            "First Flight",
            &[],
            vec![ob("item:wind_ribbon", "Collect Kyra's wind ribbons along the ridge", 3), ob("quiz", "Answer Kyra's safety questions", 1)],
            250,
        ),
        q("lost_watch", "Grandfather's Watch", &[], vec![ob("item:dive_watch", "Dive for Nikos' watch by the tunnel spur", 1)], 150),
    ]
}

// ---------------------------------------------------------------------------
// people

fn prop(h: f32, shoulder: f32, hip: f32) -> Proportions {
    let s = h / 1.82;
    Proportions { height: h, shoulder_half: shoulder * s, hip_half: hip * s, leg: 1.0, arm: 1.0 }
}

const M_HIP: f32 = 0.5 * 0.115 * 1.82 * 0.9;
const F_HIP: f32 = 0.5 * 0.13 * 1.82 * 0.9;

#[allow(clippy::too_many_arguments)]
fn look(skin: u32, hair: Hair, hair_c: u32, beard: Beard, hat: (Hat, u32), top: (Top, u32, u32), bottom: (Bottom, u32), shoes: (Shoes, u32)) -> Look {
    Look {
        skin,
        hair_color: hair_c,
        eye_color: 0x5a3b22,
        hair,
        beard,
        hat: hat.0,
        hat_color: hat.1,
        top: top.0,
        top_color: top.1,
        accent: top.2,
        bottom: bottom.0,
        bottom_color: bottom.1,
        shoes: shoes.0,
        shoe_color: shoes.1,
    }
}

fn build(female: bool, mass: f32, muscle: f32, age: f32, seed: u32) -> Build {
    Build { female, mass, muscle, age, face_seed: seed }
}

use CameraShotPreset::{SpeakerCloseUp as Sc, SpeakerOverShoulder as So, TwoShotBoth as Two};
use Cond::*;
use Effect::*;
use KotorSkill::{Awareness, Persuade};

pub fn roster() -> Vec<NpcDef> {
    use std::f32::consts::PI;
    vec![
        NpcDef {
            key: "eleni",
            name: "Eleni Marou",
            role: "Surf shop",
            preset: Preset {
                prop: prop(1.68, 0.150, F_HIP),
                build: build(true, -0.15, 0.7, 0.3, 21),
                look: look(0xc0906e, Hair::Long, 0x3a2416, Beard::None, (Hat::None, 0), (Top::Tank, 0x1f8a8a, 0xf2efe6), (Bottom::Shorts, 0x30445e), (Shoes::Sandals, 0x6b4a2e)),
                pattern: 0,
            },
            gait: Gait::NEUTRAL,
            pace: 1.05,
            routine: vec![(6.5, Place::Beach(-10.0), Act::Wander(6.0)), (9.0, Place::SurfShop, Act::Stand), (13.0, Place::Bar, Act::Chat), (14.5, Place::SurfShop, Act::Stand), (19.0, Place::Beach(6.0), Act::Stand), (21.5, Place::Home(0), Act::Indoors)],
            script: eleni(),
        },
        NpcDef {
            key: "stavros",
            name: "Stavros Pappas",
            role: "Harbour mechanic",
            preset: Preset {
                prop: prop(1.76, 0.180, M_HIP * 1.08),
                build: build(false, 0.6, 0.4, 0.55, 33),
                look: look(0xb0846a, Hair::Buzz, 0x6a6560, Beard::Full, (Hat::Cap, 0x9a2a22), (Top::TShirt, 0x6d6f6a, 0x6d6f6a), (Bottom::Trousers, 0x2c3a52), (Shoes::Boots, 0x3b2a1e)),
                pattern: 0,
            },
            gait: Gait::BRAWLER,
            pace: 0.9,
            routine: vec![(7.0, Place::Workshop, Act::Crouch), (12.0, Place::HarbourPlaza, Act::Chat), (13.0, Place::Workshop, Act::Crouch), (17.0, Place::Workshop, Act::Stand), (20.0, Place::Bar, Act::Chat), (22.5, Place::Home(1), Act::Indoors)],
            script: stavros(),
        },
        NpcDef {
            key: "kyra",
            name: "Kyra Andoni",
            role: "Cliff guide",
            preset: Preset {
                prop: prop(1.72, 0.158, F_HIP * 0.95),
                build: build(true, -0.25, 0.9, 0.3, 45),
                look: look(0xd2a88c, Hair::Bun, 0x17120f, Beard::None, (Hat::None, 0), (Top::Jacket, 0xd8642a, 0x20262e), (Bottom::Trousers, 0x6b6248), (Shoes::Boots, 0x4a3a2a)),
                pattern: 0,
            },
            gait: Gait::NEUTRAL,
            pace: 1.15,
            routine: vec![(6.0, Place::Lookout(4.0), Act::Stand), (12.5, Place::Lookout(-6.0), Act::Wander(5.0)), (14.0, Place::Lookout(4.0), Act::Stand), (19.5, Place::Bar, Act::Chat), (22.0, Place::Home(2), Act::Indoors)],
            script: kyra(),
        },
        NpcDef {
            key: "nikos",
            name: "Nikos Varela",
            role: "Diver",
            preset: Preset {
                prop: prop(1.80, 0.170, M_HIP),
                build: build(false, -0.2, 0.8, 0.35, 57),
                look: look(0xa0765a, Hair::Curly, 0x1c1512, Beard::Stubble, (Hat::None, 0), (Top::Wetsuit, 0x15181c, 0x2a8fb8), (Bottom::None, 0x15181c), (Shoes::Barefoot, 0)),
                pattern: 0,
            },
            gait: Gait::NEUTRAL,
            pace: 1.0,
            routine: vec![(7.0, Place::TunnelShore, Act::Stand), (11.0, Place::TunnelShore, Act::Crouch), (13.0, Place::HarbourPlaza, Act::Chat), (15.0, Place::TunnelShore, Act::Stand), (20.0, Place::Home(3), Act::Indoors)],
            script: nikos(),
        },
        NpcDef {
            key: "yannis",
            name: "Yannis Kostas",
            role: "Bartender",
            preset: Preset {
                prop: prop(1.74, 0.168, M_HIP * 1.04),
                build: build(false, 0.3, 0.4, 0.4, 69),
                look: look(0xc09278, Hair::Textured, 0x2a211c, Beard::Short, (Hat::None, 0), (Top::Shirt, 0xe8e4da, 0x1b1b1b), (Bottom::Trousers, 0x1d1d20), (Shoes::Sneakers, 0x2a1d16)),
                pattern: 0,
            },
            gait: Gait::NEUTRAL,
            pace: 0.95,
            routine: vec![(8.0, Place::Bar, Act::Stand), (16.0, Place::Plaza(0.3, 0.6), Act::Wander(4.0)), (16.5, Place::Bar, Act::Chat), (24.0, Place::Bar, Act::Stand), (1.5, Place::Home(4), Act::Indoors)],
            script: yannis(),
        },
        ambient("ilias", "Father Ilias", "Priest", Preset {
            prop: prop(1.70, 0.160, M_HIP),
            build: build(false, 0.2, 0.2, 0.85, 81),
            look: look(0xd4ae94, Hair::Bald, 0xd8d4cc, Beard::Full, (Hat::None, 0), (Top::Dress, 0x141416, 0x141416), (Bottom::None, 0x141416), (Shoes::Boots, 0x16120f)),
            pattern: 0,
        }, 0.75, vec![(6.0, Place::Church, Act::Stand), (11.5, Place::Plaza(PI, 0.4), Act::Wander(6.0)), (13.0, Place::Church, Act::Stand), (18.0, Place::Plaza(PI * 0.8, 0.6), Act::Chat), (20.5, Place::Church, Act::Indoors)],
            "Peace be with you, traveller. The bells ring at noon and at six. If you're late for supper, blame them, not me.",
            vec![r("Thank you, Father.", None), r("Who keeps the bells?", Some("ilias_bells"))],
            vec![l("ilias_bells", So, "I do, and my knees complain about every step of that tower. The view of the bay is worth it. The view of the tourists' sunburn is a penance.", vec![leave()])]),
        ambient("despina", "Despina Lazarou", "Baker", Preset {
            prop: prop(1.62, 0.150, F_HIP * 1.08),
            build: build(true, 0.5, 0.2, 0.6, 93),
            look: look(0xd8b29a, Hair::Bun, 0x8c8780, Beard::None, (Hat::None, 0), (Top::Dress, 0x9a3b3b, 0xf2e6d0), (Bottom::None, 0), (Shoes::Sandals, 0x5a3a24)),
            pattern: 2,
        }, 0.85, vec![(5.5, Place::Bakery, Act::Crouch), (9.0, Place::Bakery, Act::Stand), (12.0, Place::Plaza(1.2, 0.7), Act::Chat), (14.0, Place::Bakery, Act::Stand), (19.0, Place::Home(5), Act::Indoors)],
            "Fresh koulouri! Sesame from my cousin's farm on the north slope. You look like you could use three.",
            vec![r("I'll take one. (2 coins)", Some("despina_thanks")).when(Has(COINS, 2)).fx(Take(COINS, 2)).fx(Give("koulouri", 1)), r("Next time.", None)],
            vec![l("despina_thanks", Sc, "Kali orexi! Eat it warm, and don't tell Yannis I gave you the crispy one.", vec![leave()])]),
        ambient("marco", "Marco Rigas", "Fisherman", Preset {
            prop: prop(1.78, 0.172, M_HIP),
            build: build(false, 0.1, 0.5, 0.7, 105),
            look: look(0x98705a, Hair::Textured, 0x5b5652, Beard::Full, (Hat::Beanie, 0x223355), (Top::Shirt, 0x3a6ea8, 0xe8e4da), (Bottom::Trousers, 0x3e4a3a), (Shoes::Boots, 0x2b2b2b)),
            pattern: 3,
        }, 0.9, vec![(5.0, Place::Pier(0, 0.9), Act::Crouch), (10.0, Place::Boardwalk(0.35), Act::Chat), (12.0, Place::Pier(1, 0.85), Act::Stand), (17.0, Place::Bar, Act::Chat), (21.0, Place::Home(1), Act::Indoors)],
            "Fish aren't biting. They're smarter than the tourists, and better dressed.",
            vec![
                r("I made you a sea-glass lure.", Some("marco_lure")).when(Has("sea_glass_lure", 1)).fx(Take("sea_glass_lure", 1)).fx(Give(COINS, 25)),
                r("Any advice for a newcomer?", Some("marco_tip")),
                leave(),
            ],
            vec![
                l("marco_lure", Sc, "Look at that flash! The bream will think it's the moon. Here, twenty-five, and don't tell my wife I paid more for a lure than for her birthday.", vec![leave()]),
                l("marco_tip", So, "Copper wire on the net sheds, fuel on the long pier, and never ask Stavros how old his roadster is. Twist a lure from glass and wire and I'll buy it.", vec![leave()]),
            ]),
        ambient("sofia", "Sofia Bell", "Painter", Preset {
            prop: prop(1.66, 0.150, F_HIP),
            build: build(true, -0.1, 0.4, 0.15, 117),
            look: look(0xe6c6b0, Hair::Curly, 0x7a3a1e, Beard::None, (Hat::None, 0), (Top::TShirt, 0x1e2e5a, 0xeeeeee), (Bottom::Shorts, 0x4a6a9a), (Shoes::Sneakers, 0xe8e8e8)),
            pattern: 1,
        }, 0.95, vec![(8.0, Place::Boardwalk(0.6), Act::Stand), (12.5, Place::HarbourPlaza, Act::Wander(5.0)), (15.0, Place::Plaza(2.4, 0.8), Act::Stand), (18.5, Place::Boardwalk(0.6), Act::Stand), (21.0, Place::Home(2), Act::Indoors)],
            "Hold still. No, keep walking, you're blocking the light. Sorry. I'm painting the harbour at golden hour and the sun refuses to cooperate.",
            vec![r("Can I see it?", Some("sofia_canvas")), leave()],
            vec![l("sofia_canvas", Sc, "It's mostly blue. Seven blues, actually. The island has more blues than I have tubes. Come back at sunset, it'll be eight.", vec![leave()])]),
        ambient("lefteris", "Lefteris Doukas", "Retired captain", Preset {
            prop: prop(1.68, 0.160, M_HIP),
            build: build(false, -0.1, 0.1, 0.95, 129),
            look: look(0xc89c84, Hair::Buzz, 0xcfcac2, Beard::Short, (Hat::Cap, 0x2a2e3a), (Top::Shirt, 0xd8d0b8, 0x8a7a60), (Bottom::Trousers, 0x4a4238), (Shoes::Boots, 0x2a1e16)),
            pattern: 0,
        }, 0.6, vec![(7.0, Place::Plaza(-1.0, 0.85), Act::Stand), (12.0, Place::Bar, Act::Chat), (15.0, Place::Plaza(-1.0, 0.85), Act::Stand), (20.0, Place::Home(4), Act::Indoors)],
            "In my day the tunnel was a fishing cave and the cliff was just a cliff. Now people jump off it in pyjamas with wings.",
            vec![r("[Awareness] You've seen someone fly it?", Some("lefteris_fly")).gate(Awareness, 1), r("Things change.", None)],
            vec![l("lefteris_fly", Sc, "Kyra. Every afternoon when the north wind turns. She hangs off the ridge like a gull, then drops toward the surf beach. Never the harbour. The harbour eats flyers.", vec![leave()])]),
        ambient("thanos", "Thanos Mavros", "Lifeguard", Preset {
            prop: prop(1.86, 0.182, M_HIP),
            build: build(false, -0.1, 0.95, 0.2, 141),
            look: look(0xa87e62, Hair::Buzz, 0x1a1410, Beard::None, (Hat::None, 0), (Top::Tank, 0xc8302a, 0xf2efe6), (Bottom::SwimShorts, 0xe0b020), (Shoes::Barefoot, 0)),
            pattern: 0,
        }, 1.05, vec![(8.0, Place::Beach(0.0), Act::Stand), (12.0, Place::Beach(-14.0), Act::Wander(8.0)), (13.0, Place::Beach(0.0), Act::Stand), (18.5, Place::Bar, Act::Chat), (21.0, Place::Home(0), Act::Indoors)],
            "Red flag means stay out. Yellow means stay close. No flag means I'm on lunch.",
            vec![r("Seen any sea glass?", Some("thanos_glass")), leave()],
            vec![l("thanos_glass", So, "Along the tideline, where the backwash drops the pebbles. Eleni sends every kid on the island looking for it. Must be a ritual.", vec![leave()])]),
        ambient("anna", "Anna Lindqvist", "Visitor", Preset {
            prop: prop(1.70, 0.152, F_HIP),
            build: build(true, 0.0, 0.3, 0.2, 153),
            look: look(0xeccab6, Hair::Long, 0xc9a35a, Beard::None, (Hat::SunHat, 0xd8c08a), (Top::TShirt, 0xf2f0ea, 0xf2f0ea), (Bottom::Shorts, 0x7a8a5a), (Shoes::Sneakers, 0xd0d0d0)),
            pattern: 0,
        }, 0.9, vec![(9.0, Place::Plaza(0.8, 0.5), Act::Wander(10.0)), (11.0, Place::Beach(12.0), Act::Wander(10.0)), (15.0, Place::HarbourPlaza, Act::Wander(8.0)), (19.0, Place::Bar, Act::Chat), (22.0, Place::Home(3), Act::Indoors)],
            "Do you know where the glass tunnel starts? My map is upside down. Or I am.",
            vec![r("Out past the rocks near the spur. Ask Nikos.", Some("anna_thanks")), r("No idea, sorry.", None)],
            vec![l("anna_thanks", Sc, "The diver with the sad eyes? He keeps staring at the water like it owes him money. Thank you!", vec![leave()])]),
        ambient("petros", "Petros Galanis", "Dock worker", Preset {
            prop: prop(1.83, 0.188, M_HIP * 1.05),
            build: build(false, 0.7, 0.7, 0.4, 165),
            look: look(0x84604c, Hair::Buzz, 0x1a1410, Beard::Stubble, (Hat::Beanie, 0x5a2a1a), (Top::Tank, 0x7a7a72, 0x7a7a72), (Bottom::Trousers, 0x3a3a34), (Shoes::Boots, 0x2a2018)),
            pattern: 0,
        }, 0.95, vec![(6.0, Place::Pier(1, 0.4), Act::Crouch), (11.0, Place::Boardwalk(0.15), Act::Crouch), (13.0, Place::HarbourPlaza, Act::Chat), (14.0, Place::Pier(0, 0.5), Act::Crouch), (19.0, Place::Bar, Act::Chat), (22.0, Place::Home(5), Act::Indoors)],
            "Copper wire? There are spools rotting by the net sheds on the boardwalk. Take them. They're a trip hazard.",
            vec![r("Thanks, Petros.", None)],
            vec![]),
        ambient("maria", "Maria Zervou", "Fruit seller", Preset {
            prop: prop(1.60, 0.148, F_HIP * 1.05),
            build: build(true, 0.4, 0.3, 0.45, 177),
            look: look(0xc49678, Hair::Long, 0x120e0c, Beard::None, (Hat::None, 0), (Top::Dress, 0x3f7a3a, 0xe8d8a0), (Bottom::None, 0), (Shoes::Sandals, 0x6a4a2a)),
            pattern: 0,
        }, 0.85, vec![(7.0, Place::Plaza(2.0, 0.85), Act::Stand), (13.5, Place::Plaza(2.0, 0.85), Act::Crouch), (15.0, Place::HarbourPlaza, Act::Stand), (19.5, Place::Home(2), Act::Indoors)],
            "Figs, apricots, the last of the cherries. A coin each, two for you because you smile.",
            vec![r("Two figs, please. (1 coin)", Some("maria_figs")).when(Has(COINS, 1)).fx(Take(COINS, 1)).fx(Give("fig", 2)), r("Just looking.", None)],
            vec![l("maria_figs", Sc, "From my own tree. If they're not the best you've had, tell me and I'll pretend to be offended.", vec![leave()])]),
    ]
}

#[allow(clippy::too_many_arguments)]
fn ambient(
    key: &'static str,
    name: &'static str,
    role: &'static str,
    preset: Preset,
    pace: f32,
    routine: Vec<(f32, Place, Act)>,
    hello: &'static str,
    replies: Vec<Reply>,
    mut more: Vec<Line>,
) -> NpcDef {
    // each character's lines form their own graph, so ids only need to be unique per character
    more.insert(0, l("hello", So, hello, replies));
    NpcDef { key, name, role, preset, gait: Gait::NEUTRAL, pace, routine, script: Script::new(vec![("hello", vec![])], more) }
}

fn eleni() -> Script {
    Script::new(
        vec![
            ("eleni_cold", vec![Flag("eleni_cold")]),
            ("eleni_proud", vec![Done("heirloom")]),
            ("eleni_found", vec![Active("heirloom"), Has("old_longboard", 1)]),
            ("eleni_waiting", vec![Active("heirloom")]),
            ("eleni_after", vec![Done("glass_off")]),
            ("eleni_turnin", vec![Ready("glass_off")]),
            ("eleni_progress", vec![Active("glass_off")]),
            ("eleni_hello", vec![]),
        ],
        vec![
            l("eleni_hello", So, "Kalimera! You're the one who came in on the morning ferry. Andreas, right? The board under your arm says rental. Your face says you've never surfed the south reef.", vec![
                r("I'm here to learn. What does it take?", Some("eleni_offer")),
                r("Just looking around.", None),
            ]),
            l("eleni_offer", Sc, "The glass-off. The evening wind drops and the swell lines up like corduroy. Bring me three pieces of sea glass from the tideline, I set them into the fins of every board I shape, and show me you can stand up on one wave. Then I'll shape you something real.", vec![
                r("Deal.", Some("eleni_go")).fx(Accept("glass_off")),
                r("Sea glass? Seriously?", Some("eleni_why")),
                r("Maybe later.", None),
            ]),
            l("eleni_why", Sc, "Old island rule: a board made with something the sea gave back always finds its way home. Humour me.", vec![
                r("Fine. Three pieces and one wave.", Some("eleni_go")).fx(Accept("glass_off")),
                r("Later.", None),
            ]),
            l("eleni_go", Two, "The tideline is west of Thanos' tower. Paddle out with B once you're in the water and pop up when the face steepens.", vec![leave()]),
            l("eleni_progress", So, "Still hunting? Look where the foam leaves a line of pebbles. And I haven't seen you stand up yet. Five seconds, Andreas. Five.", vec![leave()]),
            l("eleni_turnin", Sc, "Three pieces, and I watched you take that left almost to the rocks. Not pretty. But you stayed on.", vec![
                r("So... about that board?", Some("eleni_board")).fx(Take("sea_glass", 3)).fx(Complete("glass_off")).fx(Unlock(Unlock::BoardTier(1))),
            ]),
            l("eleni_board", Two, "Five-ten, single concave, ember rails, your sea glass in the fins. She's yours. Keep her away from the sea stacks.", vec![r("Thank you, Eleni.", None)]),
            l("eleni_after", So, "My grandfather shaped a longboard from cypress before they built the tunnel. He lost it the winter the spur flooded. Nikos swears he's seen it on the bottom. If you ever find it...", vec![
                r("I'll look for it.", Some("eleni_hope")).fx(Accept("heirloom")),
                r("Sounds like a ghost story.", None),
            ]),
            l("eleni_hope", Sc, "Thank you. Ask Nikos where. He knows that water better than his own kitchen.", vec![leave()]),
            l("eleni_waiting", So, "Any sign of the longboard? Nikos says the spur's collars catch everything the current drags.", vec![leave()]),
            l("eleni_found", Sc, "That's... that's his board. The cypress has gone silver. Where did you...", vec![
                r("It belongs with you. Can you restore it?", Some("eleni_restore")).fx(Take("old_longboard", 1)).fx(Complete("heirloom")).fx(Unlock(Unlock::BoardTier(2))),
                r("Nikos offered me a lot of money for it.", Some("eleni_plead")),
            ]),
            l("eleni_plead", Sc, "Then go and take his money. I won't stop you. I just won't forget it.", vec![
                r("No. It's yours.", Some("eleni_restore")).fx(Take("old_longboard", 1)).fx(Complete("heirloom")).fx(Unlock(Unlock::BoardTier(2))),
                r("I'll think about it.", None),
            ]),
            l("eleni_restore", Two, "Give me tonight. New glass, new wax, his old fin. Come back and ride it at the glass-off. He'd have liked you.", vec![leave()]),
            l("eleni_cold", So, "Shop's closed. For you, anyway.", vec![leave()]),
            l("eleni_proud", So, "Every time that longboard trims across the bay, my grandmother cries at her window. Happy tears. Mostly.", vec![leave()]),
        ],
    )
}

fn stavros() -> Script {
    Script::new(
        vec![
            ("stavros_done", vec![Done("roll_cage")]),
            ("stavros_cage_turnin", vec![Ready("roll_cage")]),
            ("stavros_cage_progress", vec![Active("roll_cage")]),
            ("stavros_after", vec![Done("engine_trouble")]),
            ("stavros_turnin", vec![Ready("engine_trouble")]),
            ("stavros_progress", vec![Active("engine_trouble")]),
            ("stavros_hello", vec![]),
        ],
        vec![
            l("stavros_hello", So, "Mind the oil. You want the old roadster? She hasn't turned over since the storm. Ignition's cooked and the tank's dry.", vec![
                r("What do you need?", Some("stavros_job")),
                r("Just passing.", None),
            ]),
            l("stavros_job", Sc, "An ignition kit: two lengths of copper wire and a spark plug, twisted right. And the fuel can at the end of the long pier, if the gulls haven't drunk it. Plus a thirty-coin deposit, because the last visitor drove her into the harbour.", vec![
                r("Here's thirty.", Some("stavros_go")).when(Has(COINS, 30)).fx(Take(COINS, 30)).fx(Accept("engine_trouble")),
                r("[Persuade] I'll bring her back with a full tank. Waive the deposit.", Some("stavros_trust")).gate(Persuade, 2).fx(Accept("engine_trouble")),
                r("I'll work it off. Whatever you need.", Some("stavros_go")).fx(Accept("engine_trouble")).fx(Set("owes_stavros")),
                r("Too rich for me.", None),
            ]),
            l("stavros_go", Two, "Wire's lying about the boardwalk, the fishermen strip it from old nets. For a plug, ask Yannis at the bar, he hoards everything. Twist the kit together from your pack (Tab).", vec![leave()]),
            l("stavros_trust", Sc, "Hah. Fine, smooth talker. Wire's on the boardwalk, Yannis sells plugs. Don't make me regret it.", vec![leave()]),
            l("stavros_progress", So, "No kit, no fuel, no roadster. That's the whole law of the harbour.", vec![leave()]),
            l("stavros_turnin", Sc, "Let's see... clean twist on the leads, and the can's still sloshing. You've done this before.", vec![
                r("Fire her up.", Some("stavros_keys")).fx(Take("ignition_kit", 1)).fx(Take("fuel_can", 1)).fx(Complete("engine_trouble")).fx(Unlock(Unlock::Car(0))),
            ]),
            l("stavros_keys", Two, "Listen to that. Keys are in her and the roads are yours. Bring her back scratched and I'll know.", vec![leave()]),
            l("stavros_after", So, "She runs sweet. Fancy something meaner? The buggy in the shed needs a roll bar before I let anyone near the cliff road.", vec![
                r("Now you can call in that favour.", Some("stavros_cage")).when(Flag("owes_stavros")).fx(Accept("roll_cage")),
                r("What do you need?", Some("stavros_cage")).when(not(Flag("owes_stavros"))).fx(Accept("roll_cage")),
                r("Another time.", None),
            ]),
            l("stavros_cage", Sc, "Three pieces of scrap steel. The old bunker by the north road is full of it. Weld them into a bar at my bench here, nowhere else, I'm not having it done with a campfire.", vec![leave()]),
            l("stavros_cage_progress", So, "Three pieces of steel from the bunker, welded at my bench. The buggy isn't getting any younger.", vec![leave()]),
            l("stavros_cage_turnin", Sc, "Straight bar, full penetration on the welds. I'd ride in that.", vec![
                r("Then we're square.", Some("stavros_buggy")).when(Flag("owes_stavros")).fx(Take("roll_bar", 1)).fx(Complete("roll_cage")).fx(Unlock(Unlock::Car(1))),
                r("Here's your roll bar.", Some("stavros_paid")).when(not(Flag("owes_stavros"))).fx(Take("roll_bar", 1)).fx(Complete("roll_cage")).fx(Unlock(Unlock::Car(1))).fx(Give(COINS, 40)),
            ]),
            l("stavros_buggy", Two, "Square. The buggy's yours whenever you want her. Debt paid.", vec![leave()]),
            l("stavros_paid", Two, "Forty for your trouble, and the buggy's yours whenever you want her.", vec![leave()]),
            l("stavros_done", So, "Both of them running. Best month I've had since the storm.", vec![leave()]),
        ],
    )
}

fn kyra() -> Script {
    let q2 = |pass: &'static str| {
        vec![
            r("The beach on the surf side.", Some(pass)),
            r("The harbour, onto the boats.", Some("kyra_fail")).fx(Set("quiz_failed")),
            r("The town plaza.", Some("kyra_fail")).fx(Set("quiz_failed")),
        ]
    };
    let finish = |bonus: bool| {
        let mut rep = r("Thank you, Kyra.", None).fx(Take("wind_ribbon", 3)).fx(Advance("first_flight", "quiz")).fx(Complete("first_flight")).fx(Unlock(Unlock::WingsuitLicence));
        if bonus {
            rep = rep.fx(Give("altimeter", 1));
        }
        rep
    };
    Script::new(
        vec![
            ("kyra_done", vec![Done("first_flight")]),
            ("kyra_quiz", vec![Active("first_flight"), Has("wind_ribbon", 3)]),
            ("kyra_progress", vec![Active("first_flight")]),
            ("kyra_hello", vec![]),
        ],
        vec![
            l("kyra_hello", So, "Wind's north-west at twelve knots. Perfect day to fall off a cliff on purpose. You fly?", vec![
                r("I want to.", Some("kyra_offer")),
                r("Not today.", None),
            ]),
            l("kyra_offer", Sc, "Nobody jumps from my lookout without a licence. Two parts. First, walk the ridge and fetch the three wind ribbons I staked out. You'll learn where the air lifts and where it bites. Second, you answer my questions.", vec![
                r("I'm in.", Some("kyra_go")).fx(Accept("first_flight")),
                r("Sounds like school.", None),
            ]),
            l("kyra_go", Two, "Ribbons are along the ridge, orange, you can't miss them. Watch how they stream.", vec![leave()]),
            l("kyra_progress", So, "Ribbons first. Watch how they stream, that's your lift.", vec![leave()]),
            l("kyra_quiz", Sc, "Three ribbons, and the north one was snapping like a flag. Question one: you're gliding and the ground is coming up faster than you planned. What do you do?", vec![
                r("Pull the chute. High, early, every time.", Some("kyra_q2")),
                r("Dive to build speed, then flare.", Some("kyra_fail")).fx(Set("quiz_failed")),
                r("[Awareness] Turn back toward the ridge, where the ribbons were lifting.", Some("kyra_q2b")).gate(Awareness, 2),
            ]),
            l("kyra_q2", Sc, "Good. Question two: where is the only safe place to land below the lookout?", q2("kyra_pass")),
            l("kyra_q2b", Sc, "You've been listening to the old men at the bar. It's true, the ridge lifts in the afternoon. Question two: where is the only safe place to land below the lookout?", q2("kyra_passb")),
            l("kyra_fail", So, "Wrong. On the mountain, wrong is the last thing you get to be. Come back when you've thought about it.", vec![leave()]),
            l("kyra_pass", Two, "Then here's your licence. G opens the suit once you're falling. Pull high.", vec![
                finish(false).when(Flag("quiz_failed")),
                finish(true).when(not(Flag("quiz_failed"))),
            ]),
            l("kyra_passb", Two, "First try, and you know the ridge. Take my spare altimeter too. G opens the suit once you're falling. Pull high.", vec![finish(true)]),
            l("kyra_done", So, "See you in the sky. Not too close.", vec![leave()]),
        ],
    )
}

fn nikos() -> Script {
    Script::new(
        vec![
            ("nikos_buy", vec![Active("heirloom"), Has("old_longboard", 1), not(Flag("nikos_refused"))]),
            ("nikos_turnin", vec![Ready("lost_watch")]),
            ("nikos_progress", vec![Active("lost_watch")]),
            ("nikos_done", vec![Done("lost_watch")]),
            ("nikos_hello", vec![]),
        ],
        vec![
            l("nikos_hello", So, "Careful on the rocks. I lost my grandfather's dive watch out by the tunnel spur yesterday. The strap snapped on the glass. It's sitting in the sand down there.", vec![
                r("I'll find it.", Some("nikos_go")).fx(Accept("lost_watch")),
                r("Can't you dive for it yourself?", Some("nikos_ear")),
            ]),
            l("nikos_ear", Sc, "Ear's blown. The doctor says a month. The tide says sooner.", vec![
                r("Fine, I'll go.", Some("nikos_go")).fx(Accept("lost_watch")),
                r("Good luck with that.", None),
            ]),
            l("nikos_go", Two, "Swim out, then crouch to dive. Look along the spur's support collars, the current piles everything there.", vec![leave()]),
            l("nikos_progress", So, "Along the spur's collars. Take a big breath first.", vec![leave()]),
            l("nikos_turnin", Sc, "You found it! Still ticking. Seventy years and still ticking.", vec![
                r("Here you go.", Some("nikos_tip")).fx(Take("dive_watch", 1)).fx(Complete("lost_watch")).fx(Give("dive_mask", 1)).fx(Set("longboard_location")),
                r("[Persuade] Worth a finder's fee, surely?", Some("nikos_fee")).gate(Persuade, 2).fx(Take("dive_watch", 1)).fx(Complete("lost_watch")).fx(Give("dive_mask", 1)).fx(Give(COINS, 30)).fx(Set("longboard_location")),
            ]),
            l("nikos_fee", Sc, "Ha! Thirty, and my old mask. And a secret, because I like you.", vec![r("A secret?", Some("nikos_tip"))]),
            l("nikos_tip", Two, "Take my old mask, better eyes underwater. And past the third collar there's a long shape in the sand. Wood. Eleni will want to know.", vec![leave()]),
            l("nikos_buy", Sc, "Is that cypress? Collectors on the mainland would pay a fortune for that. A hundred and twenty coins, right now.", vec![
                r("Sold.", Some("nikos_sold")).fx(Take("old_longboard", 1)).fx(Give(COINS, 120)).fx(Complete("heirloom")).fx(Set("eleni_cold")),
                r("It's Eleni's.", Some("nikos_respect")).fx(Set("nikos_refused")),
            ]),
            l("nikos_sold", Two, "Pleasure. Maybe don't walk past the surf shop for a while.", vec![leave()]),
            l("nikos_respect", Sc, "Ha. Good answer. Go on then, she'll cry, and pretend she didn't.", vec![leave()]),
            l("nikos_done", So, "The sea gives back to those who go looking.", vec![leave()]),
        ],
    )
}

fn yannis() -> Script {
    let menu = || {
        vec![
            r("A spark plug, if you have one. (15 coins)", Some("yannis_plug"))
                .when(Active("engine_trouble"))
                .when(Has(COINS, 15))
                .when(not(Has("spark_plug", 1)))
                .when(not(Has("ignition_kit", 1)))
                .fx(Take(COINS, 15))
                .fx(Give("spark_plug", 1)),
            r("Tell me about the ridge. (5 coins)", Some("yannis_ridge")).when(Has(COINS, 5)).when(not(Flag("rumour_ridge"))).fx(Take(COINS, 5)).fx(Set("rumour_ridge")),
            r("What's the story with the tunnel? (5 coins)", Some("yannis_tunnel")).when(Has(COINS, 5)).when(not(Flag("rumour_tunnel"))).fx(Take(COINS, 5)).fx(Set("rumour_tunnel")),
            r("Who's the best surfer here? (5 coins)", Some("yannis_surf")).when(Has(COINS, 5)).when(not(Flag("rumour_surf"))).fx(Take(COINS, 5)).fx(Set("rumour_surf")),
            r("Just a coffee. (2 coins)", Some("yannis_coffee")).when(Has(COINS, 2)).fx(Take(COINS, 2)),
            leave(),
        ]
    };
    Script::new(
        vec![("yannis_hello", vec![])],
        vec![
            l("yannis_hello", So, "What'll it be? Ouzo, coffee or gossip? Gossip costs more.", menu()),
            l("yannis_menu", So, "Anything else?", menu()),
            l("yannis_plug", Sc, "Stavros sent you? He owes me for the last three. Here. Tell him the price went up.", vec![r("Thanks.", Some("yannis_menu"))]),
            l("yannis_ridge", Sc, "Kyra won't tell you this, but the north ridge lifts in the afternoon. Hang your turns on it and you'll float past the church spire.", vec![r("Good to know.", Some("yannis_menu"))]),
            l("yannis_tunnel", Sc, "They built the glass ring to show visitors the reef, and the spur flooded the first winter. Old Marou's longboard went down with the storage room. Nobody's brought it up.", vec![r("Interesting.", Some("yannis_menu"))]),
            l("yannis_surf", Sc, "Thanos thinks it's him. It's Eleni. Has been for twenty years. Don't tell Thanos.", vec![r("My lips are sealed.", Some("yannis_menu"))]),
            l("yannis_coffee", Two, "Greek coffee, sweet. Let the grounds settle, it's not a race.", vec![r("Efcharistó.", Some("yannis_menu"))]),
        ],
    )
}
