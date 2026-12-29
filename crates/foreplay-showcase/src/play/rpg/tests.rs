//! Deterministic 120 Hz tests of the town RPG (no meshes).

use super::content::{Act, Unlock, COINS};
use super::*;
use crate::play::world::IslandWorld;
use std::sync::OnceLock;

fn layout() -> &'static Layout {
    static L: OnceLock<Layout> = OnceLock::new();
    L.get_or_init(Layout::new)
}

fn rpg() -> Rpg {
    Rpg::with_config(layout(), RpgConfig { detail: None, start_hour: 9.0, day_minutes: 48.0 })
}

fn player_at(w: &dyn WorldQuery, p: Vec3) -> AnimState {
    AnimState { mode: AvatarMode::Walk, pos: Vec3::new(p.x, w.height(p.x, p.z), p.z), grounded: true, action: -1.0, ..Default::default() }
}

/// Stand next to a townsperson and step until the routine has settled.
fn beside(r: &mut Rpg, w: &dyn WorldQuery, key: &str) -> AnimState {
    let i = r.npc_index(key).unwrap();
    let mut pl = AnimState::default();
    for _ in 0..4 {
        let n = r.npc_state(i).pos;
        pl = player_at(w, n + Vec3::new(1.2, 0.0, 0.0));
        pl.yaw = npc::yaw_of(Vec2::new(n.x - pl.pos.x, n.z - pl.pos.z));
        for _ in 0..30 {
            r.step_120hz(&PlayInput::default(), &pl, w, r.t + DT);
        }
    }
    pl
}

fn press(r: &mut Rpg, w: &dyn WorldQuery, pl: &AnimState, input: PlayInput) -> RpgEvents {
    let mut ev = r.step_120hz(&input, pl, w, r.t + DT);
    let e2 = r.step_120hz(&PlayInput::default(), pl, w, r.t + DT);
    ev.items.extend(e2.items);
    ev.unlocks.extend(e2.unlocks);
    ev
}

fn talk(r: &mut Rpg, w: &dyn WorldQuery, pl: &AnimState) {
    press(r, w, pl, PlayInput { interact: true, ..Default::default() });
    assert!(r.in_dialogue(), "conversation should start");
}

fn pick(r: &mut Rpg, w: &dyn WorldQuery, pl: &AnimState, text: &str) -> RpgEvents {
    let reps = r.replies();
    let n = reps.iter().find(|(_, t)| t.contains(text)).unwrap_or_else(|| panic!("no reply containing {text:?} in {reps:?}")).0;
    press(r, w, pl, PlayInput { choice: n as u8, ..Default::default() })
}

fn collect(r: &mut Rpg, w: &dyn WorldQuery, item: &str) {
    let spots: Vec<Vec3> = r.pickups().iter().filter(|p| p.item == item && !p.taken).map(|p| p.pos).collect();
    assert!(!spots.is_empty(), "no visible {item}");
    for p in spots {
        let mut pl = player_at(w, p);
        pl.pos.y = p.y;
        if r.pickups().iter().any(|q| q.item == item && q.underwater) {
            pl.mode = AvatarMode::Dive;
        }
        r.step_120hz(&PlayInput::default(), &pl, w, r.t + DT);
    }
}

#[test]
fn persona_start_only_builds_the_requested_town_roster() {
    let lay = layout();
    let ordinary = Rpg::new(lay);
    assert!(ordinary.build_rx.is_some());
    let mut persona = Rpg::for_start(lay, RpgConfig::default(), true);
    assert_eq!(persona.npc_count(), ordinary.npc_count());
    drop(ordinary);
    assert!(persona.build_rx.is_none());
    assert!(persona.cfg.detail.is_some());
    persona.use_persona_people();
    let (_, first) = persona.build_rx.as_ref().unwrap().recv().unwrap();
    assert!(matches!(first, Built::Person(..)));

    let mut simulation = Rpg::for_start(lay, RpgConfig { detail: None, ..Default::default() }, true);
    simulation.use_persona_people();
    assert!(simulation.build_rx.is_none());
}

#[test]
fn dialogue_graph_walk_accepts_quest_and_records_ledger() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let mut r = rpg();
    let pl = beside(&mut r, &w, "eleni");
    talk(&mut r, &w, &pl);
    let (name, line, _) = r.current_line().unwrap();
    assert_eq!(name, "Eleni Marou");
    assert!(line.contains("ferry"));
    // skipping the line keeps the replies
    press(&mut r, &w, &pl, PlayInput { interact: true, ..Default::default() });
    assert!(r.current_line().unwrap().2, "line marked read after skip");
    pick(&mut r, &w, &pl, "here to learn");
    assert!(r.current_line().unwrap().1.contains("glass-off"));
    pick(&mut r, &w, &pl, "Deal");
    assert!(r.quests().is_active("glass_off"));
    assert!(r.ledger().has_granted("said.eleni.eleni_offer.1"));
    pick(&mut r, &w, &pl, "[Leave]");
    assert!(!r.in_dialogue());
    // a second talk opens on the progress line
    talk(&mut r, &w, &pl);
    assert!(r.current_line().unwrap().1.contains("Still hunting"));
}

#[test]
fn surf_quest_completes_and_unlocks_board() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let mut r = rpg();
    let pl = beside(&mut r, &w, "eleni");
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "here to learn");
    pick(&mut r, &w, &pl, "Deal");
    pick(&mut r, &w, &pl, "[Leave]");
    collect(&mut r, &w, "sea_glass");
    assert!(r.inventory().count("sea_glass") >= 3);
    // ride a wave for five seconds
    let mut surf = pl;
    surf.mode = AvatarMode::Surf;
    for k in 0..(6 * 120) {
        surf.mode_time = k as f32 * DT;
        r.step_120hz(&PlayInput::default(), &surf, &w, r.t + DT);
    }
    let pl = beside(&mut r, &w, "eleni");
    talk(&mut r, &w, &pl);
    let ev = pick(&mut r, &w, &pl, "about that board");
    assert!(r.quests().is_completed("glass_off"));
    assert_eq!(r.board_tier(), 1);
    assert!(ev.unlocks.contains(&Unlock::BoardTier(1)));
    assert_eq!(r.inventory().count("sea_glass"), 1, "three pieces handed over");
}

#[test]
fn crafting_recipe_needs_ingredients_and_workbench() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let mut r = rpg();
    let far = player_at(&w, lay.town.plaza);
    r.step_120hz(&PlayInput::default(), &far, &w, DT);
    let mut ev = RpgEvents::default();
    assert!(!r.craft(1, &mut ev), "no steel yet");
    let _ = r.inv.add_item("scrap_steel", 3, &r.catalog);
    assert!(!r.craft(1, &mut ev), "roll bar needs the workbench");
    assert_eq!(r.inventory().count("scrap_steel"), 3, "failed craft consumes nothing");
    let ws = r.places.workshop;
    let bench = player_at(&w, Vec3::new(ws.x, 0.0, ws.y));
    r.step_120hz(&PlayInput::default(), &bench, &w, r.t + DT);
    // open the pack and press 2
    press(&mut r, &w, &bench, PlayInput { inventory: true, ..Default::default() });
    let ev = press(&mut r, &w, &bench, PlayInput { choice: 2, ..Default::default() });
    assert_eq!(r.inventory().count("roll_bar"), 1);
    assert_eq!(r.inventory().count("scrap_steel"), 0);
    assert!(ev.items.iter().any(|(i, _)| i == "roll_bar"));
}

#[test]
fn harbour_car_unlock_full_chain() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let mut r = rpg();
    let pl = beside(&mut r, &w, "stavros");
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "What do you need");
    // no [Persuade] at rank 1
    assert!(!r.replies().iter().any(|(_, t)| t.contains("[Persuade]")));
    pick(&mut r, &w, &pl, "Here's thirty");
    assert_eq!(r.inventory().count(COINS), 10);
    pick(&mut r, &w, &pl, "[Leave]");
    collect(&mut r, &w, "copper_wire");
    collect(&mut r, &w, "fuel_can");
    // buy a plug from Yannis
    let pl = beside(&mut r, &w, "yannis");
    talk(&mut r, &w, &pl);
    assert!(!r.replies().iter().any(|(_, t)| t.contains("spark plug")), "10 coins is not enough");
    let _ = r.inv.add_item(COINS, 20, &r.catalog);
    pick(&mut r, &w, &pl, "[Leave]");
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "spark plug");
    pick(&mut r, &w, &pl, "Thanks");
    pick(&mut r, &w, &pl, "[Leave]");
    // craft the kit anywhere
    press(&mut r, &w, &pl, PlayInput { inventory: true, ..Default::default() });
    press(&mut r, &w, &pl, PlayInput { choice: 1, ..Default::default() });
    press(&mut r, &w, &pl, PlayInput { inventory: true, ..Default::default() });
    assert_eq!(r.inventory().count("ignition_kit"), 1);
    let st = &r.quests().quests["engine_trouble"];
    assert!(st.def.objectives.iter().all(|o| o.is_complete()));
    let pl = beside(&mut r, &w, "stavros");
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "Fire her up");
    assert!(r.car_unlocked(0));
    assert!(!r.car_unlocked(1));
    assert!(r.quests().is_completed("engine_trouble"));
}

#[test]
fn quiz_mistake_costs_the_altimeter() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let mut r = rpg();
    let pl = beside(&mut r, &w, "kyra");
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "I want to");
    pick(&mut r, &w, &pl, "I'm in");
    pick(&mut r, &w, &pl, "[Leave]");
    collect(&mut r, &w, "wind_ribbon");
    assert_eq!(r.inventory().count("wind_ribbon"), 3);
    let pl = beside(&mut r, &w, "kyra");
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "Dive to build speed");
    assert!(r.current_line().unwrap().1.starts_with("Wrong"));
    pick(&mut r, &w, &pl, "[Leave]");
    assert!(!r.wingsuit_licence());
    talk(&mut r, &w, &pl);
    pick(&mut r, &w, &pl, "Pull the chute");
    pick(&mut r, &w, &pl, "surf side");
    pick(&mut r, &w, &pl, "Thank you");
    assert!(r.wingsuit_licence());
    assert_eq!(r.inventory().count("altimeter"), 0, "no first-try bonus");
}

#[test]
fn townsfolk_routines_stay_on_the_ground_and_move() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    // fast clock: a game day in two real minutes
    let mut r = Rpg::with_config(lay, RpgConfig { detail: None, start_hour: 6.0, day_minutes: 2.0 });
    let far = player_at(&w, Vec3::new(lay.lookout.x, 0.0, lay.lookout.z) + Vec3::new(400.0, 0.0, 400.0));
    let start: Vec<Vec3> = (0..r.npc_count()).map(|i| r.npc(i).1).collect();
    let mut moved = vec![0.0f32; r.npc_count()];
    let mut last = start.clone();
    let mut indoors_seen = 0;
    let steps = 120 * 100; // 20 game hours
    for k in 0..steps {
        r.step_120hz(&PlayInput::default(), &far, &w, k as f32 * DT);
        for i in 0..r.npc_count() {
            let (name, p, _) = r.npc(i);
            let g = w.height(p.x, p.z);
            let deck = r.nav.deck_height(Vec2::new(p.x, p.z));
            assert!(p.is_finite(), "{name} position finite");
            assert!(p.y >= g - 1e-3, "{name} below ground at {p} (ground {g})");
            let top = deck.map_or(g, |d| d.max(g));
            assert!((p.y - top).abs() < 1e-3, "{name} floating at {p} (stand {top})");
            assert!(g > -0.6 || deck.is_some(), "{name} walked into the sea at {p}");
            moved[i] += (p - last[i]).length();
            last[i] = p;
            let s = r.npc_state(i);
            assert!(s.speed <= 1.6, "{name} walking too fast");
            if s.indoors {
                assert_eq!(s.activity(), Act::Indoors);
            }
        }
        if k % 600 == 0 {
            indoors_seen += (0..r.npc_count()).filter(|&i| !r.npc(i).2).count();
        }
    }
    let walkers = moved.iter().filter(|&&m| m > 30.0).count();
    assert!(walkers >= 10, "most townsfolk follow their routines (moved: {moved:?})");
    assert!(indoors_seen > 0, "people go home at night");
}

#[test]
fn simulation_is_deterministic() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let run = || {
        let mut r = Rpg::with_config(lay, RpgConfig { detail: None, start_hour: 11.9, day_minutes: 4.0 });
        let pl = player_at(&w, lay.town.plaza);
        for k in 0..1200 {
            r.step_120hz(&PlayInput::default(), &pl, &w, k as f32 * DT);
        }
        (0..r.npc_count()).map(|i| r.npc(i).1).collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn townsfolk_face_a_nearby_player() {
    let lay = layout();
    let w = IslandWorld::new(lay);
    let mut r = rpg();
    let i = r.npc_index("yannis").unwrap();
    let pl = beside(&mut r, &w, "yannis");
    for _ in 0..240 {
        r.step_120hz(&PlayInput::default(), &pl, &w, r.t + DT);
    }
    let s = r.npc_state(i);
    let to = Vec2::new(pl.pos.x - s.pos.x, pl.pos.z - s.pos.z).normalize();
    let fwd = Vec2::new(s.yaw.sin(), s.yaw.cos());
    assert!(fwd.dot(to) > 0.9, "Yannis turns to the player");
    assert!(s.look_at.is_some());
    let mut s = crate::play::screen::Screen::default();
    r.show(&mut s);
    let said = |t: &str| s.marks.iter().any(|m| matches!(&m.shape, crate::play::screen::Shape::Text { text, .. } if text.contains(t)));
    assert!(said("E") && said("Talk to Yannis"));
}
