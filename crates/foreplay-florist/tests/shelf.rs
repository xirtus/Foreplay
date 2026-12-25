// SPDX-License-Identifier: MPL-2.0
//! Everything on the shelf grows, and the world keeps its promises.

use bevy_math::Vec2;
use foreplay_bouquet::{Edit, Family, Ground, LandChange, Matter, OnLine, Pick, Plan, SettingKind, Settings, Shape, Spot, Stroke, Value};
use foreplay_florist::map::Map;
use foreplay_florist::stock::shelf;
use foreplay_florist::world::{Grower, Job, World};
use std::sync::Arc;

fn hills() -> Arc<Map> {
    let n = 129;
    let mut m = Map::level(128.0, n);
    m.change(&LandChange {
        width: n,
        depth: n,
        origin_xz: [-64.0; 2],
        cell: 1.0,
        height: (0..n * n).map(|i| [((i % n) as f32 * 0.09).sin() * 2.0 + ((i / n) as f32 * 0.07).cos() * 2.0, 1.0]).collect(),
        matter: vec![Some(Matter::Soil); n * n],
        colour: None,
    });
    Arc::new(m)
}

fn painted(at: [f32; 2], radius: f32) -> Shape {
    Shape::Painted(vec![Stroke { points: vec![at.into()], radius, amount: 1.0, erase: false }])
}

fn one() -> Shape {
    Shape::Spots(vec![Spot { at: Vec2::ZERO, yaw: None, scale: 1.0 }])
}

fn grow(g: &mut Grower, plan: &Plan, map: &Arc<Map>) -> World {
    g.grow(&Job { plan: plan.clone(), map: map.clone(), held: None })
}

fn spots(w: &World, i: usize) -> Vec<(u64, [i32; 2])> {
    let mut all: Vec<_> = w.planted[i].stands.iter().map(|s| (s.place.key, [(s.place.at.x * 100.0) as i32, (s.place.at.z * 100.0) as i32])).collect();
    all.sort_unstable();
    all
}

#[test]
fn a_swap_keeps_every_place_and_change_by_hand() {
    let (map, shelf) = (hills(), shelf());
    let mut g = Grower::new(shelf.clone());
    let mut plan = Plan::default();
    let mut pick = Pick::new("plant.corn_poppy");
    pick.settings.0.insert("height".into(), Value::Number(40.0));
    let id = plan.add("flowers", painted([0.0, 0.0], 3.0), vec![pick]);
    let first = grow(&mut g, &plan, &map);
    let key = first.planted[0].stands[3].place.key;
    plan.patches[0].edits.insert(key, Edit { at: Some(Vec2::new(9.0, 9.0)), ..Edit::default() });
    let before = grow(&mut g, &plan, &map);
    assert!(before.planted[0].stands.len() > 20);

    assert_eq!(plan.swap(&shelf, "plant.corn_poppy", "plant.oxeye_daisy"), 1);
    let after = grow(&mut g, &plan, &map);
    assert_eq!(spots(&before, 0), spots(&after, 0));
    assert_eq!(plan.get(id).unwrap().mix[0].settings.0.get("height"), Some(&Value::Number(40.0)), "both have a height");
    assert_ne!(before.planted[0].models[0].grown.parts[0].lods[0].vertices.len(), after.planted[0].models[0].grown.parts[0].lods[0].vertices.len());
    // and it is all in the file
    let text = serde_json::to_string(&plan).unwrap();
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan);
}

#[test]
fn a_retired_kind_grows_as_its_heir() {
    let mut shelf = shelf();
    shelf.retire("plant.corn_poppy", "plant.daffodil");
    assert_eq!(shelf.get("plant.corn_poppy").unwrap().card().id, "plant.daffodil");
    assert!(shelf.get("plant.no_such").is_none());
}

#[test]
fn things_make_room_and_a_house_stands_level() {
    let map = hills();
    let mut g = Grower::new(shelf());
    let mut plan = Plan::default();
    plan.add("flowers", painted([0.0, 0.0], 14.0), vec![Pick::new("plant.bluebell")]);
    let alone = grow(&mut g, &plan, &map).planted[0].stands.len();
    plan.add("house", one(), vec![Pick::new("house.ranch")]);
    plan.add("road", Shape::Line { points: vec![Vec2::new(-30.0, 12.0), Vec2::new(30.0, 12.0)], width: 5.0 }, vec![Pick::new("way.asphalt")]);
    let w = grow(&mut g, &plan, &map);
    assert!(w.planted.iter().all(|p| p.trouble.is_empty()));
    let left = w.planted[0].stands.len();
    assert!(left > 0 && left < alone * 4 / 5, "{left} of {alone} flowers left");
    let h = [(-3.0, 0.0), (3.0, 0.0), (0.0, 3.0), (0.0, -3.0)].map(|(x, z)| w.map.height(x, z));
    assert!(h.iter().all(|a| (a - h[0]).abs() < 0.02), "the house stands on {h:?}");
    assert_eq!(w.map.matter(0.0, 12.0), Matter::Way);
    assert!(map.matter(0.0, 12.0) == Matter::Soil, "the map itself is not touched");
}

#[test]
fn all_can_face_one_way() {
    let mut plan = Plan::default();
    plan.add("flowers", painted([0.0, 0.0], 3.0), vec![Pick::new("plant.daffodil")]);
    plan.patches[0].rules.facing = Some(90.0);
    let w = grow(&mut Grower::new(shelf()), &plan, &hills());
    assert!(w.planted[0].stands.iter().all(|s| (s.place.turn * bevy_math::Vec3::Z).x > 0.9));
}

/// The ends of every dial, each choice and each switch, quickly grown.
fn try_all(family: Family, both: bool) {
    let shelf = shelf();
    let map = hills();
    let mut bad = Vec::new();
    for k in shelf.iter().filter(|k| k.card().family == family && !k.card().id.starts_with("landmark.")) {
        let mut all = vec![Settings::default()];
        for s in k.settings() {
            let mut add = |v: Value| {
                let mut set = Settings::default();
                set.set(&s, &v);
                all.push(set);
            };
            match &s.kind {
                SettingKind::Dial(d) => {
                    add(Value::Number(d.lowest));
                    if both {
                        add(Value::Number(d.highest));
                    }
                }
                SettingKind::Choice { options, .. } => options.iter().for_each(|o| add(Value::Choice(o.0.into()))),
                SettingKind::Switch { usual } => add(Value::Switch(!usual)),
                SettingKind::Colour { .. } => add(Value::Colour(Some([0.5, 0.1, 0.3]))),
            }
        }
        for settings in all {
            let shape = if k.habits(&settings).on_line == OnLine::Along {
                Shape::Line { points: vec![Vec2::new(-12.0, 0.0), Vec2::new(0.0, 3.0), Vec2::new(12.0, 0.0)], width: 5.0 }
            } else if family == Family::Land {
                painted([0.0, 0.0], 9.0)
            } else {
                one()
            };
            let mut plan = Plan::default();
            let what = format!("{} with {:?}", k.card().id, settings.0);
            let id = plan.add("one", shape, vec![Pick { settings, ..Pick::new(k.card().id.clone()) }]);
            plan.patches[0].rules.anywhere = true;
            let w = Grower::new(shelf.clone()).grow(&Job { plan, map: map.clone(), held: Some(id) });
            let p = &w.planted[0];
            if p.stands.is_empty() || !p.trouble.is_empty() {
                bad.push(format!("{what}: {} stands, {:?}", p.stands.len(), p.trouble));
                continue;
            }
            let mut points = p.models.iter().flat_map(|m| &m.grown.parts).flat_map(|p| &p.lods).flat_map(|l| &l.vertices);
            if !points.all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())) {
                bad.push(format!("{what}: has points that are nowhere"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn every_land_kind_works_at_both_ends() {
    try_all(Family::Land, true);
}

#[test]
fn every_way_works_at_both_ends() {
    try_all(Family::Ways, true);
}

#[test]
fn every_plant_works() {
    try_all(Family::Plants, false);
}

#[test]
#[ignore = "takes minutes"]
fn every_house_and_animal_works() {
    try_all(Family::Buildings, true);
    try_all(Family::Animals, false);
}

#[test]
fn every_tree_works() {
    try_all(Family::Trees, false);
}
