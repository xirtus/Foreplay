//! Finding a way and walking it with the hero's body, by the player's rules.

use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::pilot::{Move, Pilot, Route, Want};
use foreplay_gameplay::testworld::{Pool, SolidBox, TestWorld};
use foreplay_gameplay::{Avatar, AvatarMode, SIM_DT};
use std::collections::BTreeSet;

struct Trip {
    body: Avatar,
    time: f32,
    modes: BTreeSet<String>,
    there: bool,
    least: f32,
}

fn trip(w: &TestWorld, from: Vec3, to: Vec3, speed: f32, stamina: f32) -> Trip {
    let mut a = Avatar::new(from, 0.0);
    a.stamina = stamina;
    let mut pilot = Pilot::default();
    let (mut modes, mut least) = (BTreeSet::new(), 1.0f32);
    for i in 0..(120 * 60) {
        let t = i as f32 * SIM_DT;
        let want = Want { go: Some(to), speed, spare: 0.2, ..Want::default() };
        let input = pilot.drive(&a, w, &want, t);
        a.step_120hz(&input, w, t);
        modes.insert(format!("{:?}", a.mode));
        least = least.min(a.stamina);
        if a.pos.distance(to) < 0.7 {
            return Trip { body: a, time: t, modes, there: true, least };
        }
    }
    Trip { body: a, time: 60.0, modes, there: false, least }
}

fn solid(x: [f32; 2], y: f32, z: [f32; 2]) -> SolidBox {
    SolidBox { min: Vec3::new(x[0], -1.0, z[0]), max: Vec3::new(x[1], y, z[1]) }
}

#[test]
fn it_goes_round_a_house_too_high_to_climb() {
    let mut w = TestWorld::flat();
    w.boxes.push(solid([-6.0, 6.0], 12.0, [5.0, 12.0]));
    let t = trip(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 18.0), 4.2, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    assert!(t.time < 10.0, "{}", t.time);
    assert!(!t.modes.contains("Climb"));
}

#[test]
fn it_vaults_a_low_wall_without_stopping() {
    let mut w = TestWorld::flat();
    w.boxes.push(solid([-30.0, 30.0], 0.9, [6.0, 7.5]));
    let t = trip(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 14.0), 4.2, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    assert!(t.time < 5.0, "{}", t.time);
}

#[test]
fn the_fresh_climb_and_the_tired_go_round() {
    let mut w = TestWorld::flat();
    w.boxes.push(solid([-14.0, 14.0], 3.0, [5.0, 9.0]));
    let to = Vec3::new(0.0, 0.0, 14.0);
    let fresh = trip(&w, Vec3::ZERO, to, 4.2, 1.0);
    assert!(fresh.there, "stopped at {} {:?}", fresh.body.pos, fresh.modes);
    assert!(fresh.modes.contains("Climb"), "{:?}", fresh.modes);
    let tired = Route::find(&w, Vec3::ZERO, to, 0.25, &[], 0.0);
    assert!(tired.whole && !tired.has(Move::Climb), "{tired:?}");
    let t = trip(&w, Vec3::ZERO, to, 4.2, 0.02);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
}

#[test]
fn it_climbs_to_somebody_on_a_roof_and_comes_down_again() {
    let mut w = TestWorld::flat();
    w.boxes.push(solid([-4.0, 4.0], 4.0, [5.0, 12.0]));
    let up = Vec3::new(0.0, 4.0, 9.0);
    let t = trip(&w, Vec3::ZERO, up, 4.2, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    let t = trip(&w, up, Vec3::new(0.0, 0.0, 18.0), 7.0, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    assert!(t.body.health > 99.0, "hurt itself: {}", t.body.health);
    assert!(t.modes.contains("Roll"), "{:?}", t.modes);
}

#[test]
fn it_swims_a_lake_too_wide_to_go_round() {
    let mut w = TestWorld::with_ground(|_, z| -((z - 5.0).min(17.0 - z) * 0.5).clamp(0.0, 2.5));
    w.pools.push(Pool { min: Vec2::new(-200.0, 4.0), max: Vec2::new(200.0, 18.0), level: -0.1, flow: Vec2::ZERO });
    let t = trip(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 22.0), 4.2, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    assert!(t.modes.contains("Swim"));
}

#[test]
fn it_pulls_itself_out_of_a_pool() {
    let mut w = TestWorld::with_ground(|_, z| if (4.0..12.0).contains(&z) { -3.0 } else { 0.0 });
    w.pools.push(Pool { min: Vec2::new(-90.0, 4.0), max: Vec2::new(90.0, 12.0), level: -0.3, flow: Vec2::ZERO });
    let t = trip(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 16.0), 4.2, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    assert!(t.modes.contains("Swim"));
}

#[test]
fn it_leaps_a_ditch() {
    let w = TestWorld::with_ground(|_, z| if (6.0..7.8).contains(&z) { -5.0 } else { 0.0 });
    let t = trip(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 14.0), 4.2, 1.0);
    assert!(t.there, "stopped at {} {:?}", t.body.pos, t.modes);
    assert!(t.modes.contains("Air") && t.time < 6.0, "{:?} {}", t.modes, t.time);
}

#[test]
fn a_sprinter_keeps_the_breath_it_was_told_to_keep() {
    let w = TestWorld::flat();
    let t = trip(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 120.0), 7.4, 1.0);
    assert!(t.there && t.modes.contains("Sprint"));
    assert!(t.least > 0.17, "{}", t.least);
    assert!(t.time < 120.0 / 4.6, "{}", t.time);
}

#[test]
fn it_rolls_when_told() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut pilot = Pilot::default();
    let mut rolled = false;
    for i in 0..60 {
        let want = Want { roll: (i < 2).then_some(Vec2::X), ..Want::default() };
        let input = pilot.drive(&a, &w, &want, i as f32 * SIM_DT);
        a.step_120hz(&input, &w, i as f32 * SIM_DT);
        rolled |= a.mode == AvatarMode::Roll;
    }
    assert!(rolled && a.pos.x > 1.0);
}

#[test]
fn a_sprinter_falls_into_a_pool_and_gets_out() {
    let mut w = TestWorld::with_ground(|_, z| if (5.0..11.0).contains(&z) { -3.0 } else { 0.0 });
    w.pools.push(Pool { min: Vec2::new(-40.0, 5.0), max: Vec2::new(40.0, 11.0), level: -0.2, flow: Vec2::ZERO });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut pilot = Pilot::default();
    for i in 0..120 * 12 {
        let t = i as f32 * SIM_DT;
        let input = pilot.drive(&a, &w, &Want { go: Some(Vec3::Z * 16.0), speed: 7.4, spare: 0.2, ..Want::default() }, t);
        a.step_120hz(&input, &w, t);
    }
    assert!(a.pos.z > 14.5, "stopped at {}", a.pos);
}
