// SPDX-License-Identifier: MPL-2.0
//! The light cars: they fold as far as the big solver says, and come back from a file unchanged.

use bevy_math::{Quat, Vec3};
use foreplay_crumple::live::{Face, Pattern, STEP, Whose, Wreck};
use rayon::prelude::*;
use std::sync::Arc;

#[test]
fn a_car_from_a_file_folds_the_same_way_against_a_wall() {
    let made = Pattern::new(&foreplay_crumple::poplin::CAR);
    let bytes = made.to_bytes();
    let read = Pattern::from_bytes(&bytes).expect("reads back");
    assert!(Pattern::from_bytes(&bytes[..bytes.len() - 1]).is_none(), "half a file is no car");

    let crash = |p: Pattern| {
        let front = p.bounds.1.z;
        let mut w = Wreck::new(Arc::new(p));
        w.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 15.6, Vec3::ZERO);
        let wall = Face { whose: Whose::World, at: Vec3::Z * front, normal: Vec3::NEG_Z, velocity: Vec3::ZERO, friction: 0.5 };
        let faces: Vec<_> = (0..w.at.len() as u32).map(|i| (i, wall)).collect();
        let mut far = 0.0f32;
        for _ in 0..(0.12 / STEP) as usize {
            w.step(&faces);
            far = far.max(w.pose().0.z);
        }
        w.sort_out();
        (far, w.cabin().z, w)
    };
    let (far, back, w) = crash(made);
    assert!((0.35..0.8).contains(&far), "crushed by {far} m");
    assert!((-4.5..0.5).contains(&back), "left the wall at {back} m/s");
    let (p, n) = w.skin();
    assert!(p.iter().chain(&n).all(|x| x.is_finite()));
    let (again, ..) = crash(read);
    assert!((again - far).abs() < 1e-6, "{again} and {far}");
}

/// With the people sitting over the wheels there is less nose to fold, but there is some, and the
/// cab must not come back like a ball.
#[test]
fn the_vans_fold_at_the_nose_and_stay_there() {
    for car in [foreplay_crumple::calico::CAR, foreplay_crumple::twill::CAR] {
        let p = Pattern::new(&car);
        let front = p.bounds.1.z;
        let mut w = Wreck::new(Arc::new(p));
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
        println!("{}: crushed {far:.2} m, then {back:.2} m/s", car.name);
        assert!((0.15..0.75).contains(&far), "{} crushed by {far} m", car.name);
        assert!((-3.5..0.5).contains(&back), "{} left the wall at {back} m/s", car.name);
        assert!(w.skin().0.iter().all(|x| x.is_finite()));
    }
}

/// Opening everything on a car moves the panels and nothing else, and shutting it puts it back. `CAR=NAME` tries one car.
#[test]
fn every_car_opens_and_shuts() {
    let one = std::env::var("CAR").ok();
    foreplay_crumple::CARS.par_iter().with_max_len(1).filter(|c| one.as_ref().is_none_or(|n| n == c.name)).for_each(|car| {
        let mut w = Wreck::new(Arc::new(Pattern::new(car)));
        let p = w.pattern.clone();
        assert!(p.doors.len() >= 2, "{} has only {} things that open", car.name, p.doors.len());
        let was = w.at.clone();
        for k in 0..p.doors.len() {
            assert!(w.swing(k, 1.0));
            let d = &p.doors[k];
            let mass: f32 = p.parts.iter().filter(|x| d.bodies.contains(&x.body)).map(|x| x.mass).sum();
            assert!((0.5..160.0).contains(&mass), "{}: {} weighs {mass} kg", car.name, d.name);
            let far = w.at.iter().zip(&was).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max);
            // a folding seat's leg is only as long as the floor is low
            let least = if d.name.contains(" leg ") { 0.1 } else { 0.2 };
            assert!((least..3.5).contains(&far), "{}: {} moved {far} m", car.name, d.name);
            w.sort_out();
            assert!((0..p.parts.len()).all(|x| w.holds(x)), "{}: something fell off with {} open", car.name, d.name);
            assert!(w.swing(k, 0.0));
            assert!(w.at.iter().zip(&was).all(|(a, b)| a.distance(*b) < 1e-4), "{}: {} does not shut", car.name, d.name);
            assert_eq!(w.hold(d.bodies[0]), foreplay_crumple::live::Hold::Fast);
        }
    });
}

/// Two front wheels on one axle of iron do not make a motorcycle: the cabin is the floor and the
/// sills, not the engine, and after a wall the body still counts as the car.
#[test]
fn a_solid_front_axle_leaves_the_cabin_where_it_is() {
    for car in [foreplay_crumple::corduroy::CAR, foreplay_crumple::loden::CAR] {
        let p = Pattern::new(&car);
        let front = p.bounds.1.z;
        let mut w = Wreck::new(Arc::new(p));
        w.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 14.0, Vec3::ZERO);
        let wall = Face { whose: Whose::World, at: Vec3::Z * front, normal: Vec3::NEG_Z, velocity: Vec3::ZERO, friction: 0.5 };
        let faces: Vec<_> = (0..w.at.len() as u32).map(|i| (i, wall)).collect();
        for _ in 0..(0.10 / STEP) as usize {
            w.step(&faces);
        }
        w.sort_out();
        for name in ["roof", "bulkhead", "hinge post left", "hinge post right", "roof rail left"] {
            let i = w.pattern.parts.iter().position(|p| p.name == name).expect(name);
            assert!(w.holds(i), "{}: {name} counts as come off", car.name);
        }
    }
}

/// Hoods fold, and ride up the windscreen; what gets into the cabin in the blow does not stay there.
/// `CAR=NAME` tries another car, `CAR=all` every one.
#[test]
fn no_hood_stays_in_the_cabin() {
    let which = std::env::var("CAR").unwrap_or_else(|_| "poplin challis twill madras".into());
    let one = |n: &str| which == "all" || which.split(' ').any(|w| w == n);
    let deep: Vec<(&str, f32, f32)> = foreplay_crumple::CARS.par_iter().with_max_len(1).filter(|c| one(c.name)).map(|car| {
        let p = Pattern::new(car);
        let front = p.bounds.1.z;
        let mut w = Wreck::new(Arc::new(p));
        w.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 17.9, Vec3::ZERO);
        let wall = Face { whose: Whose::World, at: Vec3::Z * front, normal: Vec3::NEG_Z, velocity: Vec3::ZERO, friction: 0.5 };
        let faces: Vec<_> = (0..w.at.len() as u32).map(|i| (i, wall)).collect();
        for _ in 0..(0.25 / STEP) as usize {
            w.step(&faces);
        }
        let deep = w.hood_in_cabin();
        (car.name, deep, w.pose().0.z)
    }).collect();
    println!("{deep:.3?}");
    assert!(deep.iter().all(|d| d.1 < 0.05), "{deep:.3?}");
}
