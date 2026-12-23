// SPDX-License-Identifier: MPL-2.0
//! Tests of [`crate::iron_glass`] and [`crate::iron_glass_landmarks`].

use crate::building_model::{BuildingModel, Stuff};
use crate::iron_glass::*;
use crate::iron_glass_landmarks::*;
use bevy_math::{DMat3, DVec3};
use std::time::Instant;

fn sound(m: &BuildingModel) {
    assert!(!m.pieces.is_empty());
    for s in &m.shapes {
        for l in &s.lods {
            assert!(l.mesh.indices.len() % 3 == 0);
            for v in &l.mesh.vertices {
                assert!(v.pos.iter().chain(&v.normal).all(|x| x.is_finite()));
            }
        }
    }
    assert!(
        m.pieces
            .iter()
            .all(|p| p.m.iter().flatten().all(|x| x.is_finite())
                && (p.storey as usize) < m.storeys.len().max(1))
    );
    let loose = loose_contacts(m, 0.02);
    assert!(
        loose.is_empty(),
        "{} loose, first {:?}",
        loose.len(),
        loose[0]
    );
}

fn near(what: &str, got: f64, want: f64, share: f64) {
    assert!(
        (got / want - 1.0).abs() <= share,
        "{what}: {got:.1}, wanted {want:.1}"
    );
}

#[test]
fn iron_glass_sutro_holds_to_published_numbers() {
    let t = Instant::now();
    let (m, f) = sutro_baths(&SutroSpec::default()).unwrap();
    println!(
        "sutro: {} pieces, {} triangles, {:.2} s; glass {:.0} m2, water {:.0} m3, {} seats",
        m.pieces.len(),
        m.triangles(0),
        t.elapsed().as_secs_f64(),
        f.hall.glass_area,
        f.water,
        f.seats
    );
    sound(&m);
    // en.wikipedia.org/wiki/Sutro_Baths, after an article of 1912: 499.5 ft by 254.1 ft, 100,000
    // sq ft of glass, 1.805 million US gallons, 2,700 seats, six saltwater pools and one fresh
    near("length", f.hall.length, 152.25, 0.002);
    near("width", f.hall.width, 77.45, 0.002);
    near("glass", f.hall.glass_area, 9290.3, 0.05);
    near("water", f.water, 1.805e6 * 0.003_785_41, 0.05);
    near("seats", f.seats as f64, 2700.0, 0.05);
    // the main pool is an L of two rectangles that touch
    assert_eq!(f.pools.len(), 1 + 7);
    assert_eq!(f.pools[0].z[1], f.pools[1].z[0]);
    assert!(m.pieces.len() < 40_000);
    // every pane is a slab of its own
    let panes = m
        .pieces
        .iter()
        .filter(|p| m.shapes[p.shape as usize].stuff == Stuff::Glass)
        .count();
    assert!(panes > 6000, "{panes}");
}

#[test]
fn iron_glass_same_input_same_model() {
    let s = SutroSpec::default();
    assert!(sutro_baths(&s).unwrap() == sutro_baths(&s).unwrap());
}

#[test]
fn iron_glass_sizes_change_counts() {
    let base = SutroSpec::default();
    let count = |k: f64| {
        let s = SutroSpec {
            length: base.length * k,
            width: base.width * k,
            ..base.clone()
        };
        let (m, f) = sutro_baths(&s).unwrap();
        sound(&m);
        near("length", f.hall.length, s.length, 1e-6);
        f.hall.length / 7.6
    };
    assert!(count(0.6) < count(1.4));
    for k in [0.6, 1.4] {
        let d = FairSpec::default();
        let s = FairSpec {
            length: d.length * k,
            width: d.width * k,
            span: d.span * k,
            shown: 4,
            ..d
        };
        let (m, f) = exposition_hall(&s).unwrap();
        sound(&m);
        near("width", f.width, s.width, 1e-6);
    }
}

#[test]
fn iron_glass_fair_hall_full_size() {
    let t = Instant::now();
    let (m, f) = exposition_hall(&FairSpec::default()).unwrap();
    println!(
        "fair: {} pieces, {} triangles, {:.2} s",
        m.pieces.len(),
        m.triangles(0),
        t.elapsed().as_secs_f64()
    );
    sound(&m);
    // 1,687 ft by 787 ft, arches of 375 ft: sites.google.com/site/1893expo
    near("length", f.length, 514.2, 0.02);
    near("width", f.width, 239.9, 0.02);
    near("span", f.lines[1] - f.lines[0], 114.3, 0.02);
    assert!(m.pieces.len() < 40_000, "{}", m.pieces.len());
}

#[test]
fn iron_glass_bad_input_is_refused() {
    let bad = |f: &dyn Fn(&mut SutroSpec)| {
        let mut s = SutroSpec::default();
        f(&mut s);
        assert!(sutro_baths(&s).is_err());
    };
    bad(&|s| s.length = f64::NAN);
    bad(&|s| s.width = -3.0);
    bad(&|s| s.bay = 0.0);
    bad(&|s| s.tanks = 0);
    bad(&|s| s.slides = 1000);
    assert!(
        exposition_hall(&FairSpec {
            span: f64::INFINITY,
            ..Default::default()
        })
        .is_err()
    );
    let mut m = BuildingModel::default();
    assert!(half_dome(&mut m, 0.0, 1.0, 8, 4, DVec3::ZERO, DMat3::IDENTITY).is_err());
}

#[test]
fn iron_glass_dome_closes_over_half_a_circle() {
    let mut m = BuildingModel::default();
    let a = half_dome(&mut m, 10.0, 10.0, 24, 12, DVec3::ZERO, DMat3::IDENTITY).unwrap();
    // a quarter of a ball
    near("dome", a, std::f64::consts::PI * 100.0, 0.02);
    sound(&m);
    let (lo, hi) = m.bounds().unwrap();
    assert!(lo.x > -0.3 && hi.x < 10.4 && hi.y < 10.4, "{lo} {hi}");
}
