// SPDX-License-Identifier: MPL-2.0
//! Every car in the garage: built, held together, and driven into a wall for a moment.

use bevy_math::Vec3;
use foreplay_crumple::CARS;
use foreplay_crumple::rig::{Item, Rig};
use foreplay_crumple::solver::Wall;

/// Curb weight each one ought to have, kilograms.
const WEIGH: [(&str, f64); 7] = [("sateen", 1100.0), ("brocade", 2310.0), ("corduroy", 2170.0), ("taffeta", 1230.0), ("poplin", 1560.0), ("calico", 1140.0), ("twill", 1400.0)];

fn wall(at: Vec3, normal: Vec3, friction: f32) -> Wall {
    Wall { at, normal, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction }
}

/// Building a rig checks that every weld and bolt finds metal at both its ends.
fn drive(name: &str) {
    let car = CARS.into_iter().find(|c| c.name == name).expect("in the garage");
    let (pieces, fixes) = (car.make)();
    let kg: f64 = pieces.iter().map(|p| f64::from(p.mass)).sum();
    let want = WEIGH.iter().find(|w| w.0 == name).expect("weighed").1;
    assert!((kg / want - 1.0).abs() < 0.08, "{name} weighs {kg:.0} kg, not {want:.0}");
    let items: Vec<Item> = pieces.into_iter().map(Item::from).collect();
    let nose = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.z).fold(f32::MIN, f32::max);
    let road = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.y).fold(f32::MAX, f32::min);
    let walls = vec![wall(Vec3::Y * (road - 0.001), Vec3::Y, 0.7), wall(Vec3::Z * (nose + 0.002), Vec3::NEG_Z, 0.4)];
    let mut r = Rig::new(items, &fixes, walls, Vec3::Z * 15.65, 0.05, 5.0e-6);
    let before = r.crash.energy().moving;
    r.run(0.004);
    let e = r.crash.energy();
    let kept = (e.moving + e.crushed + e.rubbed) / before;
    assert!((0.93..1.01).contains(&kept), "{name} has {kept:.3} of its energy after 4 ms");
    assert!(e.crushed > 200.0, "{name} has not begun to fold");
    assert!(r.crash.drift().z < 15.6, "{name} has not felt the wall");
}

#[test]
fn the_roadster_holds_together_until_it_hits() {
    drive("sateen");
}

#[test]
fn the_saloon_holds_together_until_it_hits() {
    drive("brocade");
}

#[test]
fn the_pickup_holds_together_until_it_hits() {
    drive("corduroy");
}

#[test]
fn the_red_car_holds_together_until_it_hits() {
    drive("taffeta");
}

#[test]
fn the_family_car_holds_together_until_it_hits() {
    drive("poplin");
}

#[test]
fn the_little_bus_holds_together_until_it_hits() {
    drive("calico");
}

#[test]
fn the_people_carrier_holds_together_until_it_hits() {
    drive("twill");
}
