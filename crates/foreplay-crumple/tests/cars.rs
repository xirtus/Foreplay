// SPDX-License-Identifier: MPL-2.0
//! Every car in the garage: built, held together, and driven into a wall for a moment.

use bevy_math::Vec3;
use foreplay_crumple::kit::Car;
use foreplay_crumple::CARS;
use foreplay_crumple::rig::{Item, Rig};
use foreplay_crumple::solver::Wall;

fn wall(at: Vec3, normal: Vec3, friction: f32) -> Wall {
    Wall { at, normal, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction }
}

/// Building a rig checks that every weld and bolt finds metal at both its ends.
fn drive(car: &Car) {
    let name = car.name;
    let (pieces, fixes) = (car.make)();
    let kg: f64 = pieces.iter().map(|p| f64::from(p.mass)).sum();
    let want = f64::from(car.weighs);
    assert!((kg / want - 1.0).abs() < 0.08, "{name} weighs {kg:.0} kg, not {want:.0}");
    let items: Vec<Item> = pieces.into_iter().map(Item::from).collect();
    let nose = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.z).fold(f32::MIN, f32::max);
    let road = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.y).fold(f32::MAX, f32::min);
    let walls = vec![wall(Vec3::Y * (road - 0.001), Vec3::Y, 0.7), wall(Vec3::Z * (nose + 0.002), Vec3::NEG_Z, 0.4)];
    let mut r = Rig::new(items, &fixes, walls, Vec3::Z * 15.65, 0.05, 5.0e-6);
    let before = r.crash.energy().moving;
    r.run(0.004);
    // a deep soft nose on a heavy car takes a little longer to pass the push on
    for _ in 0..4 {
        if r.crash.drift().z < 15.6 {
            break;
        }
        r.run(0.001);
    }
    let e = r.crash.energy();
    let kept = (e.moving + e.crushed + e.rubbed) / before;
    assert!((0.93..1.01).contains(&kept), "{name} has {kept:.3} of its energy after a few ms");
    assert!(e.crushed > 200.0, "{name} has not begun to fold: {:.0} J", e.crushed);
    assert!(r.crash.drift().z < 15.6, "{name} has not felt the wall");
}

/// Every panel and lump hangs on something that hangs on the rest.
fn nothing_loose(car: &Car) {
    use foreplay_crumple::rig::{Fix, Role};
    let (pieces, fixes) = (car.make)();
    let key = |n: &str| pieces.iter().find(|p| p.name == n).map(|p| if let Role::Lump(g, _) = &p.role { format!("lump {g}") } else { n.to_owned() }).expect("a part of that name");
    let mut group: std::collections::BTreeMap<String, String> = pieces.iter().filter(|p| !matches!(p.role, Role::Rides(_))).map(|p| (key(&p.name), key(&p.name))).collect();
    for f in &fixes {
        let (Fix::Seam { a, b, .. } | Fix::Pin { a, b, .. }) = f;
        let (from, to) = (group[&key(a)].clone(), group[&key(b)].clone());
        group.values_mut().filter(|g| **g == from).for_each(|g| g.clone_from(&to));
    }
    let mut size = std::collections::BTreeMap::new();
    group.values().for_each(|g| *size.entry(g).or_insert(0) += 1);
    let main = size.iter().max_by_key(|s| s.1).map(|s| (*s.0).clone()).unwrap_or_default();
    let loose: Vec<_> = group.iter().filter(|g| *g.1 != main).map(|g| g.0).collect();
    assert!(loose.is_empty(), "{} has loose parts: {loose:?}", car.name);
}

#[test]
fn every_part_is_fixed_to_the_car() {
    let one = std::env::var("CAR").ok();
    let bad: Vec<_> = CARS.iter().filter(|c| one.as_ref().is_none_or(|n| n == c.name)).filter(|c| std::panic::catch_unwind(|| nothing_loose(c)).is_err()).map(|c| c.name).collect();
    assert!(bad.is_empty(), "see above: {bad:?}");
}

#[test]
fn every_car_holds_together_until_it_hits() {
    let bad: Vec<_> = CARS.iter().filter(|c| std::panic::catch_unwind(|| drive(c)).is_err()).map(|c| c.name).collect();
    assert!(bad.is_empty(), "see above: {bad:?}");
}

/// One car, while it is being made: `CAR=twill cargo test --release -p foreplay-crumple --test cars one`
#[test]
fn one_car_holds_together_until_it_hits() {
    if let Ok(name) = std::env::var("CAR") {
        drive(CARS.iter().find(|c| c.name == name).expect("in the garage"));
    }
}
