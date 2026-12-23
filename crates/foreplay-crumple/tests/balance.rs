// SPDX-License-Identifier: MPL-2.0
//! Weight, balance and inertia added up from the parts are those of a real car.
//! `CAR=NAME cargo test -p foreplay-crumple --test balance -- --nocapture` prints one car's numbers.

use bevy_math::{Quat, Vec3};
use foreplay_crumple::live::{Pattern, Wreck};
use rayon::prelude::*;
use std::sync::Arc;

fn look(p: &Pattern) -> Result<String, String> {
    let b = p.balance();
    let base = p.hubs[0].z - p.hubs[2].z;
    let front = (b.middle.z - p.hubs[2].z) / base;
    let long = p.bounds.1.z - p.bounds.0.z;
    let i = b.inertia;
    // radius of gyration against length: 0.25 for most cars, within a tenth or so
    let yaw = (i.y_axis.y / b.mass).sqrt() / long;
    let own: f32 = b.unsprung.iter().sum();
    let line = format!(
        "{:<14} {:5.0} kg, {:2.0}% front, centre {:.2} m up, pitch {:5.0} yaw {:5.0} roll {:5.0} kg m2, unsprung {:.0?} kg, tyre {:.0}/{:.0}-{:.1} and {:.0}/{:.0}-{:.1}, {} pivots",
        p.name, b.mass, front * 100.0, b.middle.y, i.x_axis.x, i.y_axis.y, i.z_axis.z, b.unsprung,
        p.corners[0].wide * 1e3, p.corners[0].aspect() * 100.0, p.corners[0].rim * 2.0 / 0.0254, p.corners[2].wide * 1e3, p.corners[2].aspect() * 100.0, p.corners[2].rim * 2.0 / 0.0254, p.pivots.len()
    );
    let ok = (b.mass - p.mass).abs() < 0.01 * p.mass
        && (0.30..0.68).contains(&front)
        && (0.30..1.45).contains(&b.middle.y)
        && b.middle.x.abs() < 0.06
        && (0.18..0.34).contains(&yaw)
        && i.z_axis.z < i.x_axis.x
        && (0.04..0.35).contains(&(own / b.mass))
        && b.unsprung.iter().all(|u| *u > 8.0)
        && (b.unsprung[0] - b.unsprung[1]).abs() < 0.15 * b.unsprung[0]
        && (b.unsprung[2] - b.unsprung[3]).abs() < 0.15 * b.unsprung[2];
    if ok { Ok(line) } else { Err(line) }
}

#[test]
fn every_car_weighs_and_balances_like_one() {
    let one = std::env::var("CAR").ok();
    let all: Vec<_> = foreplay_crumple::CARS.par_iter().filter(|c| one.as_ref().is_none_or(|n| n == c.name)).map(|c| {
        let l = look(&Pattern::new(c));
        println!("{}{}", l.as_ref().unwrap_or_else(|e| e), if l.is_ok() { "" } else { "  <-- odd" });
        l
    }).collect();
    let odd: Vec<_> = all.iter().filter_map(|l| l.as_ref().err()).collect();
    assert!(odd.is_empty(), "{odd:#?}");
}

#[test]
fn a_car_without_its_hood_sits_back_and_weighs_less() {
    let p = Arc::new(Pattern::new(&foreplay_crumple::poplin::CAR));
    let new = p.balance();
    let mut w = Wreck::new(p.clone());
    // wherever it is and however it is turned
    w.place(Vec3::new(30.0, 2.0, -7.0), Quat::from_rotation_y(1.1), Vec3::ZERO, Vec3::ZERO);
    let same = w.balance();
    assert!(same.middle.distance(new.middle) < 1e-3 && (same.mass - new.mass).abs() < 1e-2);
    assert!((same.inertia.y_axis.y / new.inertia.y_axis.y - 1.0).abs() < 1e-3);
    let hood = p.body(&["hood"]).expect("has one");
    w.tear(hood);
    let _ = w.settle(true);
    let bare = w.balance();
    assert!((8.0..40.0).contains(&(new.mass - bare.mass)), "{} kg came off", new.mass - bare.mass);
    assert!(bare.middle.z < new.middle.z - 0.005 && bare.inertia.y_axis.y < new.inertia.y_axis.y);
}
