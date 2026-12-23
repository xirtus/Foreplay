// SPDX-License-Identifier: MPL-2.0
//! Tests of the Gothic kit.

use crate::building_model::{BuildingModel, Stuff};
use crate::classical::{v2, v3};
use crate::gothic::*;
use crate::gothic_landmarks::*;
use crate::roman_arch::{Cell, volume6};
use bevy_math::DVec3;

fn sound(name: &str, m: &BuildingModel) {
    for s in &m.shapes {
        for l in &s.lods {
            assert!(
                l.mesh.vertices.iter().all(|v| v
                    .pos
                    .iter()
                    .chain(&v.normal)
                    .all(|x| x.is_finite())),
                "{name}: NaN"
            );
            let n = l.mesh.vertices.len() as u32;
            assert!(l.mesh.indices.iter().all(|i| *i < n), "{name}: index");
        }
    }
    let k = m.pieces.len() as u32;
    assert!(
        m.pieces.iter().all(|p| (p.shape as usize) < m.shapes.len()),
        "{name}: shape number"
    );
    for c in &m.contacts {
        assert!(c.a < k && c.b < k && c.a != c.b, "{name}: contact");
        assert!(
            c.point.is_finite() && (c.normal.length() - 1.0).abs() < 1e-3 && c.area > 0.0,
            "{name}: {c:?}"
        );
    }
    for s in &m.storeys {
        let twice: f64 = (0..s.outline.len())
            .map(|i| s.outline[i].perp_dot(s.outline[(i + 1) % s.outline.len()]))
            .sum();
        assert!(twice > 0.0, "{name}: floor outline runs clockwise");
    }
}
/// Contacts must lie in both boxes.
fn touch(name: &str, m: &BuildingModel) {
    let b = m.boxes();
    let mut bad = 0;
    for c in &m.contacts {
        for id in [c.a, c.b] {
            let q = &b[id as usize];
            let d = c.point - q.center;
            if (0..3).any(|k| d.dot(q.axes[k]).abs() - q.half[k] > 0.06) {
                bad += 1;
                if bad < 5 {
                    println!("{name}: contact {c:?} outside {q:?}");
                }
            }
        }
    }
    assert!(bad == 0, "{name}: {bad} contacts lie outside their pieces");
}
fn solid(name: &str, m: &BuildingModel) {
    for (i, s) in m.shapes.iter().enumerate() {
        assert!(
            volume6(&s.lods[0].mesh) > 0.0,
            "{name}: shape {i} is inside out: {:?} {} {}",
            s.stuff,
            s.lo,
            s.hi
        );
    }
}
fn near(what: &str, got: f64, want: f64) {
    println!("{what}: {got:.2} m, published {want}");
    assert!(
        (got - want).abs() <= want.abs() * 0.02,
        "{what}: {got}, should be {want}"
    );
}

#[test]
fn gothic_arch_follows_its_circles() {
    // an equilateral arch rises span * sqrt(3) / 2
    let a = Pointed::equilateral(4.0);
    assert!((a.rise(0.0) - 12f64.sqrt()).abs() < 1e-12);
    assert!((a.at(1.0, 0.0).x).abs() < 1e-9 && (a.at(1.0, 0.0).y - a.rise(0.0)).abs() < 1e-9);
    assert!((Pointed::rising(4.0, 5.0).rise(0.0) - 5.0).abs() < 1e-9);
    assert!((Pointed::new(4.0, 0.5).rise(0.0) - 2.0).abs() < 1e-9);
    let mut m = BuildingModel::default();
    let cell = Cell::flat(DVec3::ZERO, v3(6.0, 0.0, 0.0));
    let ids = pointed_ring(
        &mut m,
        &cell,
        3.0,
        5.0,
        &a,
        &[v2(0.0, -1.0), v2(0.0, 0.0), v2(0.5, 0.0), v2(0.5, -1.0)],
        6,
        Stuff::Limestone,
    );
    assert_eq!((ids.len(), m.contacts.len()), (12, 11));
    solid("ring", &m);
    touch("ring", &m);
    // area between the arcs of 4 m and 4.5 m, both sides, 1 m deep
    let area = |d: f64| {
        let (r, c) = (4.0 + d, 2.0f64);
        r * r * (c / r).acos() - c * (r * r - c * c).sqrt()
    };
    let v: f64 = m
        .shapes
        .iter()
        .map(|s| volume6(&s.lods[0].mesh) / 6.0)
        .sum();
    assert!(
        (v / (area(0.5) - area(0.0)) - 1.0).abs() < 0.02,
        "{v} {}",
        area(0.5) - area(0.0)
    );
}

#[test]
fn gothic_wall_leaves_room_for_the_arch() {
    let mut m = BuildingModel::default();
    let cell = Cell::flat(DVec3::ZERO, v3(8.0, 0.0, 0.0));
    let arch = Pointed::equilateral(3.0);
    let gaps = [
        Gap::Arch {
            u: 2.5,
            sill: 1.0,
            spring: 4.0,
            arch,
            d: 0.3,
        },
        Gap::Round {
            u: 6.2,
            y: 5.0,
            r: 1.2,
        },
    ];
    wall_round(
        &mut m,
        &cell,
        [0.0, 8.0],
        [0.0, 9.0],
        [-1.0, 0.0],
        v2(1.0, 0.5),
        &gaps,
        0.0,
        Stuff::Limestone,
    );
    solid("wall", &m);
    let (r, c) = (3.3f64, 1.5f64);
    let head = r * r * (c / r).acos() - c * (r * r - c * c).sqrt();
    let want = 72.0 - 3.6 * 3.0 - head - std::f64::consts::PI * 1.44;
    let v: f64 = m
        .shapes
        .iter()
        .map(|s| volume6(&s.lods[0].mesh) / 6.0)
        .sum();
    assert!((v / want - 1.0).abs() < 0.01, "{v} {want}");
}

#[test]
fn gothic_tracery_circles_touch() {
    // the great circle of a two-light window: a quarter of the span in an equilateral arch
    let mut l = Vec::new();
    window_lights(0.0, 0.0, 6.0, Pointed::equilateral(4.0), 2, 0.0, &mut l);
    let Light::Foil { c, r, .. } = l[0] else {
        panic!("no circle")
    };
    assert!(
        (r - 1.0).abs() < 1e-9 && (c.y - 6.0 - 5f64.sqrt()).abs() < 1e-9,
        "{c} {r}"
    );
    for n in [1, 2, 3, 4, 8] {
        for span in [1.6, 4.0, 7.0] {
            let mut m = BuildingModel::default();
            let s = WindowSpec {
                sill: 0.0,
                spring: span * 1.5,
                arch: Pointed::equilateral(span),
                lights: n,
                bar: 0.16,
                z: [-0.15, 0.15],
                glazed: true,
                stuff: Stuff::Limestone,
            };
            window(&mut m, &Cell::flat(DVec3::ZERO, DVec3::X), 0.0, &s);
            sound("window", &m);
            assert!(
                volume6(&m.shapes[0].lods[0].mesh) > 0.0,
                "{n} lights, {span} m"
            );
        }
    }
    let mut m = BuildingModel::default();
    rose(
        &mut m,
        &Cell::flat(DVec3::ZERO, DVec3::X),
        0.0,
        0.0,
        &RoseSpec {
            radius: 6.0,
            petals: 12,
            rings: 3,
            z: [-0.2, 0.2],
            bar: 0.2,
            stuff: Stuff::Limestone,
        },
    );
    sound("rose", &m);
    solid("rose", &m);
    // two small round lights fit beside each petal of the two inner rings
    assert_eq!(m.pieces.len(), 2 * (1 + 12 + 24 + 48) + 2 * (12 + 24));
}

#[test]
fn gothic_vaults_meet_at_the_crown() {
    for n in [4, 6] {
        let mut m = BuildingModel::default();
        let p = |x: f64, z: f64| v3(x, 10.0, z);
        let (supports, sides) = if n == 4 {
            (
                vec![p(-6.0, 3.0), p(6.0, 3.0), p(6.0, -3.0), p(-6.0, -3.0)],
                vec![[6.6, 0.0], [6.4, 2.0], [6.6, 0.0], [6.4, 2.0]],
            )
        } else {
            (
                vec![
                    p(-6.0, 6.0),
                    p(6.0, 6.0),
                    p(6.0, 0.0),
                    p(6.0, -6.0),
                    p(-6.0, -6.0),
                    p(-6.0, 0.0),
                ],
                vec![
                    [8.3, 0.0],
                    [8.0, 3.0],
                    [8.0, 3.0],
                    [8.3, 0.0],
                    [8.0, 3.0],
                    [8.0, 3.0],
                ],
            )
        };
        let top = if n == 4 { 16.7 } else { 18.5 };
        let spec = VaultSpec {
            supports,
            sides,
            crown: v3(0.0, top, 0.0),
            rib: v2(0.4, 0.4),
            thick: 0.25,
            rows: 8,
            swell: 0.2,
            closed: true,
            stuff: Stuff::Limestone,
        };
        rib_vault(&mut m, &spec);
        // every web has a flat plan, and its vertices carry places on it
        let webs = spec.webs();
        assert_eq!(webs.len(), 2 * n);
        for w in &webs {
            let twice: f64 = (0..w.outline.len())
                .map(|i| w.outline[i].perp_dot(w.outline[(i + 1) % w.outline.len()]))
                .sum();
            assert!(twice > 10.0 && w.boss.y > 7.0, "{w:?}");
            let (mut top, mut wide) = (0.0f32, 0.0f32);
            for p in m
                .pieces
                .iter()
                .filter(|p| p.tint == WEB_TINT + w.number as f32)
            {
                for v in &m.shapes[p.shape as usize].lods[0].mesh.vertices {
                    (wide, top) = (wide.max(v.uv[0]), top.max(v.uv[1]));
                }
            }
            assert!((f64::from(top) - w.boss.y).abs() < 0.05, "{top} {}", w.boss);
            assert!(
                (f64::from(wide) - w.outline.iter().map(|p| p.x).fold(0.0, f64::max)).abs() < 0.15,
                "{wide} {}",
                w.boss
            );
        }
        sound("vault", &m);
        touch("vault", &m);
        let (lo, hi) = m.bounds().unwrap();
        assert!(
            (hi.y - top - 0.4).abs() < 0.35 && (lo.y - 10.0).abs() < 0.4,
            "{lo} {hi}"
        );
    }
}

#[test]
fn gothic_carving_is_the_right_way_out() {
    for (n, m) in [
        ("leaf", leaf()),
        ("capital", leaf_capital(2.2, 8)),
        ("base", shaft_base(1.5)),
        ("finial", finial()),
        ("spire", spirelet(5)),
        ("statue", statue(1, false)),
        ("king", statue(2, true)),
        ("gargoyle", gargoyle()),
        ("canopy", canopy()),
    ] {
        assert!(volume6(&m) > 0.0, "{n}");
        assert!(
            m.vertices
                .iter()
                .all(|v| v.pos.iter().all(|x| x.is_finite())),
            "{n}"
        );
    }
}

#[test]
fn gothic_notre_dame_measures() {
    // friendsofnotredamedeparis.org, "Layout": length 128, width 48, vaults 33, under the nave roof 43, transept 48 by 14,
    // front 43.5 wide and 45 high without towers, towers 69, west rose 9.7, transept roses 13.1. The spire: 96 m, widely given.
    let s = CathedralSpec::default();
    let t = std::time::Instant::now();
    let m = notre_dame(&s).unwrap();
    println!(
        "notre_dame: {} pieces, {} shapes, {} triangles, {} contacts, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        m.contacts.len(),
        t.elapsed().as_secs_f64()
    );
    let (lo, hi) = m.bounds().unwrap();
    println!("{lo} {hi}");
    near("length", s.length(), 128.0);
    near("length from the pieces", hi.z.min(0.0) - lo.z, 128.0);
    near("width", s.width(), 48.0);
    near("top of the spire", hi.y, 96.0);
    assert!(m.pieces.len() <= 66_000);
    sound("notre_dame", &m);
    touch("notre_dame", &m);
    let tower = m
        .boxes()
        .iter()
        .filter(|b| {
            b.center.x.abs() > 10.0 && b.center.z > -s.tower_depth && b.stuff == Stuff::Limestone
        })
        .map(|b| b.center.y + b.half.y)
        .fold(0.0, f64::max);
    println!("highest stone of the towers {tower:.2}");
    assert!((69.0..73.0).contains(&tower));
    assert_eq!(notre_dame(&s).unwrap(), m, "two runs differ");
}

#[test]
fn gothic_twin_spires_measures() {
    // en.wikipedia.org/wiki/Cologne_Cathedral: length 144.58, width 86.25, front 61.54, nave with aisles 45.19 inside, vault 43.35, towers 157.3
    let s = CathedralSpec::twin_spires();
    let m = notre_dame(&s).unwrap();
    println!(
        "twin spires: {} pieces, {} shapes, {} triangles",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0)
    );
    let (_, hi) = m.bounds().unwrap();
    near("length", s.length(), 144.58);
    near("nave with aisles", s.nave + 4.0 * s.aisle, 45.19);
    near("top", hi.y, 157.3);
    assert!(m.pieces.len() <= 66_000);
    sound("twin spires", &m);
    touch("twin spires", &m);
}

#[test]
fn gothic_sizes_can_change() {
    let d = CathedralSpec::default();
    for k in [0.6, 1.4] {
        let s = CathedralSpec {
            bay: d.bay * if k < 1.0 { 0.7 } else { k },
            nave: d.nave * k,
            aisle: d.aisle * k,
            chapel: d.chapel * k,
            aisle_height: d.aisle_height * k,
            tribune: d.tribune * k,
            vault: d.vault * k,
            ridge: d.ridge * k,
            transept: d.transept * k,
            transept_length: d.transept_length * k,
            front: d.front * k,
            front_height: d.front_height * k,
            tower_depth: d.tower_depth * k,
            tower: d.tower * k,
            fleche: d.fleche * k,
            west_rose: d.west_rose * k,
            transept_rose: d.transept_rose * k,
            nave_bays: (f64::from(d.nave_bays) * k) as u32,
            choir_bays: (f64::from(d.choir_bays) * k) as u32,
            ..d
        };
        let m = notre_dame(&s).unwrap();
        println!("x{k}: {} pieces", m.pieces.len());
        sound("resized", &m);
    }
    for s in [
        CathedralSpec { nave_bays: 0, ..d },
        CathedralSpec {
            vault: f64::NAN,
            ..d
        },
        CathedralSpec { tower: 20.0, ..d },
        CathedralSpec {
            tower_spire: 10.0,
            ..d
        },
    ] {
        assert!(notre_dame(&s).is_err());
    }
}
