// SPDX-License-Identifier: MPL-2.0
//! The two-wheelers: built, held together, ridden into a wall, and a place for the rider.

use bevy_math::{Quat, Vec3};
use foreplay_crumple::cycles::{CYCLES, Cycle};
use foreplay_crumple::live::{Face, Pattern, STEP, Whose, Wreck};
use foreplay_crumple::rig::{Item, Rig};
use foreplay_crumple::solver::Wall;
use std::sync::Arc;

/// Run a check on all of them and name the ones that fail. `BIKE=burlap` tries only one.
fn each(check: impl Fn(&Cycle) + std::panic::RefUnwindSafe) {
    let only = std::env::var("BIKE").ok();
    let bad: Vec<_> = CYCLES.iter().filter(|c| only.as_deref().is_none_or(|o| o == c.car.name)).filter(|c| std::panic::catch_unwind(|| check(c)).is_err()).map(|c| c.car.name).collect();
    assert!(bad.is_empty(), "see above: {bad:?}");
}

fn wall(at: Vec3, normal: Vec3, friction: f32) -> Wall {
    Wall { at, normal, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction }
}

#[test]
fn every_cycle_holds_together_until_it_hits() {
    each(|c| {
        let name = c.car.name;
        let (pieces, fixes) = (c.car.make)();
        let kg: f64 = pieces.iter().map(|p| f64::from(p.mass)).sum();
        let want = f64::from(c.car.weighs);
        assert!((kg / want - 1.0).abs() < 0.08, "{name} weighs {kg:.1} kg, not {want:.1}");
        let items: Vec<Item> = pieces.into_iter().map(Item::from).collect();
        let nose = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.z).fold(f32::MIN, f32::max);
        let road = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.y).fold(f32::MAX, f32::min);
        assert!(road.abs() < 0.02, "{name} stands {road} m off the road");
        let walls = vec![wall(Vec3::Y * (road - 0.001), Vec3::Y, 0.7), wall(Vec3::Z * (nose + 0.002), Vec3::NEG_Z, 0.4)];
        let mut r = Rig::new(items, &fixes, walls, Vec3::Z * 13.0, 0.04, 5.0e-6);
        let before = r.crash.energy().moving;
        r.run(0.004);
        let e = r.crash.energy();
        let kept = (e.moving + e.crushed + e.rubbed) / before;
        println!("{name}: kept {kept:.3}, crushed {:.1} of {before:.0} J, drift {:.2}", e.crushed, r.crash.drift().z);
        assert!((0.90..1.02).contains(&kept), "{name} has {kept:.3} of its energy after 4 ms");
        assert!(e.crushed > 0.001 * before, "{name} has not begun to fold");
    });
}

#[test]
fn every_cycle_rolls_whole_and_breaks_at_a_wall() {
    each(|c| {
        let p = Pattern::new(&c.car);
        assert!(p.hubs[0].distance(p.hubs[1]) < 1e-6 && p.hubs[2].distance(p.hubs[3]) < 1e-6, "one wheel ahead, one behind");
        assert!(p.parts.iter().filter(|q| q.name.ends_with("wheel hub")).all(|q| q.wheel.is_some()), "hubs turn");
        let front = p.bounds.1.z;
        // first through the air: nothing may come loose by itself
        let p = Arc::new(p);
        let mut w = Wreck::new(p.clone());
        w.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 13.0, Vec3::ZERO);
        for _ in 0..(0.05 / STEP) as usize {
            w.step(&[]);
        }
        assert!((w.cabin() - Vec3::Z * 13.0).length() < 0.8, "{} came apart in the air: {}", c.car.name, w.cabin());
        let mut w = Wreck::new(p.clone());
        w.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 13.0, Vec3::ZERO);
        let wall = Face { whose: Whose::World, at: Vec3::Z * front, normal: Vec3::NEG_Z, velocity: Vec3::ZERO, friction: 0.5 };
        let faces: Vec<_> = (0..w.at.len() as u32).map(|i| (i, wall)).collect();
        let mut far = 0.0f32;
        for _ in 0..(0.15 / STEP) as usize {
            w.step(&faces);
            far = far.max(w.pose().0.z);
        }
        w.sort_out();
        let back = w.cabin().z;
        println!("{}: crushed {far:.2} m, then {back:.2} m/s", c.car.name);
        // the wheel is driven back against the engine; a long fork leaves it a long way to go
        let base = p.hubs[0].z - p.hubs[2].z;
        assert!((0.15 * base..0.75 * base).contains(&far), "{} crushed by {far} m", c.car.name);
        assert!((-7.0..1.5).contains(&back), "{} left the wall at {back} m/s", c.car.name);
        assert!(w.skin().0.iter().all(|x| x.is_finite()));
        // what came off came off the bike, not the bike off its fairing
        let kept: f32 = (0..p.parts.len()).filter(|i| w.holds(*i)).map(|i| p.parts[i].mass).sum();
        println!("  {kept:.0} of {:.0} kg still on it", p.mass);
        assert!(kept > 0.5 * p.mass, "{} lost {} kg", c.car.name, p.mass - kept);
        let (a, b) = (w.wheel(0), w.wheel(1));
        assert!(a.0.distance(b.0) < 1e-6);
    });
}

/// How far a point is from a triangle, to a few millimetres.
fn to_face(p: Vec3, c: [Vec3; 3]) -> f32 {
    const N: usize = 12;
    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    if p.clamp(lo, hi).distance(p) > 0.1 {
        return 0.1;
    }
    (0..=N).flat_map(|i| (0..=N - i).map(move |j| (i as f32 / N as f32, j as f32 / N as f32))).map(|(s, t)| (c[0] + s * (c[1] - c[0]) + t * (c[2] - c[0])).distance(p)).fold(f32::MAX, f32::min)
}

/// Hands on the grips, feet on the pegs, and a grown person's arms and legs long enough.
#[test]
fn a_rider_fits() {
    each(|c| {
        let (name, f) = (c.car.name, c.fit);
        let (pieces, _) = (c.car.make)();
        let near = |place: Vec3, words: &[&str]| pieces.iter().filter(|p| words.iter().any(|w| p.name.contains(w))).flat_map(|p| p.mesh.tris.iter().map(|t| to_face(place, t.map(|i| p.mesh.points[i as usize])))).fold(f32::MAX, f32::min);
        let grip = near(f.grip, &["bar grip left", "bar tape left", "bar brake hood left"]);
        let peg = near(f.peg, &["foot peg left", "pedals", "foot board left", "floor", "pedal pins"]);
        let seat = near(f.seat, &["seat", "saddle"]);
        // a man of 1.78 m leaning on straight arms: hip to shoulder 0.50, arm 0.62, leg 0.90
        let hip = f.seat + Vec3::Y * 0.09;
        let arms = f.grip.distance(hip);
        let leg = f.peg.distance(hip);
        println!("{name}: grip {grip:.3} peg {peg:.3} seat {seat:.3}, hip to hand {arms:.2}, hip to foot {leg:.2}");
        assert!(grip < 0.035, "{name}: the hand is {grip} m off its grip");
        assert!(peg < 0.05, "{name}: the foot is {peg} m off its peg");
        assert!(seat < 0.035, "{name}: the seat is {seat} m away");
        assert!((0.35..1.02).contains(&arms) && (0.35..0.98).contains(&leg), "{name} fits nobody");
        assert!((f.up.length() - 1.0).abs() < 1e-3);
        // the steering line runs through the head
        let head = near(f.head, &["head tube", "stem", "fork steerer", "fork column"]);
        assert!(head < 0.05, "{name}: the steering line misses the head by {head} m");
    });
}

/// Things are fetched by name, so a car and a motorcycle may not share one.
#[test]
fn every_name_is_used_once() {
    let mut names: Vec<_> = foreplay_crumple::CARS.iter().map(|c| c.name).chain(CYCLES.iter().map(|c| c.car.name)).collect();
    names.sort_unstable();
    let twice: Vec<_> = names.windows(2).filter(|w| w[0] == w[1]).map(|w| w[0]).collect();
    assert!(twice.is_empty(), "used twice: {twice:?}");
}
