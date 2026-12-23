// SPDX-License-Identifier: MPL-2.0
//! Checks of the classical kit and its buildings against published sizes.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::*;
use crate::classical_wall::*;
use crate::temple::*;
use crate::white_house::*;
use bevy_math::DVec3;
use std::time::Instant;

fn near(a: f64, b: f64, share: f64) -> bool {
    (a - b).abs() <= b.abs() * share
}
fn volume(m: &PieceMesh) -> f64 {
    m.indices
        .chunks_exact(3)
        .map(|t| {
            let p = [0, 1, 2].map(|i| DVec3::from(m.vertices[t[i] as usize].pos.map(f64::from)));
            p[0].dot(p[1].cross(p[2])) / 6.0
        })
        .sum()
}
fn sound(m: &BuildingModel, what: &str) {
    for (i, s) in m.shapes.iter().enumerate() {
        assert!(!s.lods.is_empty(), "{what}: shape {i} is empty");
        for l in &s.lods {
            assert!(
                !l.mesh.indices.is_empty(),
                "{what}: shape {i} ({:?}) has an empty level",
                s.stuff
            );
            assert!(
                l.mesh
                    .indices
                    .iter()
                    .all(|k| (*k as usize) < l.mesh.vertices.len())
            );
            assert!(
                l.mesh.vertices.iter().all(|v| v
                    .pos
                    .iter()
                    .chain(&v.normal)
                    .chain(&v.uv)
                    .all(|x| x.is_finite())),
                "{what}: shape {i}"
            );
        }
    }
    let n = m.storeys.len();
    for (i, p) in m.pieces.iter().enumerate() {
        assert!(
            p.m.iter().flatten().all(|x| x.is_finite()),
            "{what}: piece {i}"
        );
        assert!((p.storey as usize) < n, "{what}: piece {i}");
    }
    for c in &m.contacts {
        assert!(c.area > 0.0 && c.point.is_finite() && (c.normal.length() - 1.0).abs() < 1e-6);
        assert!((c.a as usize) < m.pieces.len() && (c.b as usize) < m.pieces.len() && c.a != c.b);
    }
    assert!(m.pieces.len() < 40_000, "{what}: {} pieces", m.pieces.len());
}

#[test]
fn orders_follow_the_canon() {
    // Vignola's column heights; Vitruvius' 5.5 diameters or less for the early Doric
    for (o, h) in [
        (Order::Tuscan, 7.0),
        (Order::Doric, 8.0),
        (Order::Ionic, 9.0),
        (Order::Corinthian, 10.0),
        (Order::Composite, 10.0),
        (Order::GreekDoric, 5.475),
    ] {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        let spec = ColumnSpec::new(o, 1.0, Stuff::Marble);
        let c = column_shapes(&mut m, &spec);
        stand_column(&mut m, &c, DVec3::ZERO, 0.0, DVec3::ONE);
        m.storeys.push(crate::building_model::Storey {
            outline: vec![],
            holes: vec![],
            elevation: 0.0,
            height: h,
        });
        sound(&m, "column");
        let (lo, hi) = m.bounds().unwrap();
        assert!(near(hi.y - lo.y, h, 0.01), "{o:?}: {}", hi.y - lo.y);
        // stones stand on each other
        let b = m.boxes();
        for w in b.windows(2) {
            let gap = (w[1].center.y - w[1].half.y) - (w[0].center.y + w[0].half.y);
            assert!(gap.abs() < 0.003, "{o:?}: {gap}");
        }
        for s in &m.shapes {
            for l in &s.lods {
                assert!(volume(&l.mesh) > 0.0, "{o:?} is inside out");
            }
        }
        let e = o.canon().entablature() / o.canon().height;
        // a quarter of the column in Vignola; three tenths on the Parthenon
        assert!(
            near(
                e,
                if o == Order::GreekDoric {
                    3.29 / 10.43
                } else {
                    0.25
                },
                0.01
            ),
            "{o:?}: {e}"
        );
        println!(
            "{o:?}: {} parts, {} triangles",
            m.pieces.len(),
            m.triangles(0)
        );
    }
    assert!(
        (entasis(Order::Ionic, 0.0) - 1.0).abs() < 1e-12
            && (entasis(Order::Ionic, 1.0) - 5.0 / 6.0).abs() < 1e-12
    );
    // the shaft bulges over the straight line from foot to neck
    assert!((1..20).all(|i| {
        let t = f64::from(i) / 20.0;
        entasis(Order::GreekDoric, t) > 1.0 - 0.2226 * t
    }));
    // three turns take the volute from 9 parts to 1
    assert!((volute_radius(3.0 * std::f64::consts::TAU) - 1.0 / 9.0).abs() < 1e-12);
}

#[test]
fn white_house_has_the_published_size() {
    let t = Instant::now();
    let s = WhiteHouseSpec::default();
    let m = white_house(&s).unwrap();
    println!(
        "white house: {} pieces, {} shapes, {} contacts, {} triangles, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.contacts.len(),
        m.triangles(0),
        t.elapsed().as_secs_f32()
    );
    sound(&m, "white house");
    let b = m.boxes();
    let span = |f: &dyn Fn(&crate::building_model::ModelBox) -> bool, a: usize| {
        b.iter()
            .filter(|q| f(q))
            .fold((f64::MAX, f64::MIN), |(l, h), q| {
                let r = (0..3).map(|k| q.axes[k][a].abs() * q.half[k]).sum::<f64>();
                (l.min(q.center[a] - r), h.max(q.center[a] + r))
            })
    };
    // whitehousehistory.org: 168 ft long, 85 ft 6 in wide, 152 ft with porticoes
    let wall = |q: &crate::building_model::ModelBox| {
        q.bears
            && q.stuff == Stuff::Stucco
            && (q.half.y - 0.25).abs() < 0.03
            && q.center.y > 5.0
            && q.center.y < 14.0
            && (q.half.z - 0.3).abs() < 0.01
    };
    let (x0, x1) = span(&wall, 0);
    assert!(near(x1 - x0, 51.206, 0.02), "{}", x1 - x0);
    let drums = |q: &crate::building_model::ModelBox| {
        q.bears
            && q.half.x > 0.4
            && (q.half.x - q.half.z).abs() < 0.02
            && q.center.y > 6.0
            && q.center.y < 13.0
    };
    let (z0, z1) = span(&drums, 2);
    // plinths stand out by 0.195 diameters at each end
    let porticoes = z1 - z0 + 0.39 * s.plan().diameter;
    assert!(near(porticoes, 46.33, 0.02), "{porticoes}");
    let slates = |q: &crate::building_model::ModelBox| q.stuff == Stuff::Slate;
    assert!(
        near(span(&slates, 1).1, 21.336, 0.02),
        "{}",
        span(&slates, 1).1
    );
    // 60 ft from the south lawn, 50 ft 4 in from the north lawn
    let rail = b
        .iter()
        .filter(|q| {
            !q.bears
                && q.stuff == Stuff::Stucco
                && q.half.y > 0.06
                && q.half.y < 0.2
                && q.center.y > 17.9
                && q.center.y < 18.29
                && q.center.z > 13.0
        })
        .fold(f64::MIN, |h, q| h.max(q.center.y + q.half.y));
    assert!(near(rail, 18.288, 0.02), "{rail}");
    assert!(near(rail - s.plan().north_lawn, 15.342, 0.02));
    assert_eq!(s.bays(), 11);
}

#[test]
fn white_house_can_change_size() {
    let d = WhiteHouseSpec::default();
    assert_eq!(white_house(&d).unwrap(), white_house(&d).unwrap());
    let mut bays = Vec::new();
    for k in [0.6, 1.4] {
        let s = WhiteHouseSpec {
            length: d.length * k,
            width: d.width * k,
            width_with_porticoes: d.width_with_porticoes * k,
            ..d
        };
        let m = white_house(&s).unwrap();
        sound(&m, "resized");
        bays.push(s.bays());
        let s = WhiteHouseSpec {
            parapet_south: d.parapet_south * k,
            parapet_north: d.parapet_north * k,
            roof_south: d.roof_south * k,
            ..d
        };
        sound(&white_house(&s).unwrap(), "taller");
    }
    assert!(bays[0] < 11 && bays[1] > 11, "{bays:?}");
    assert!(
        white_house(&WhiteHouseSpec {
            length: f64::NAN,
            ..d
        })
        .is_err()
    );
    assert!(white_house(&WhiteHouseSpec { bay: 0.0, ..d }).is_err());
}

#[test]
fn temple_has_the_published_size() {
    let t = Instant::now();
    let s = TempleSpec::default();
    let m = temple(&s).unwrap();
    println!(
        "temple: {} pieces, {} shapes, {} triangles, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        t.elapsed().as_secs_f32()
    );
    sound(&m, "temple");
    assert_eq!(m, temple(&s).unwrap());
    // normal spacing of the axes 4.29 m, corner spacing 3.68 m (Balanos)
    let a = column_axes(8, 2.0 * s.half_axes().x, s.contraction);
    assert!(
        near(a[2] - a[1], 4.29, 0.02) && near(a[1] - a[0], 3.68, 0.02),
        "{a:?}"
    );
    let a = column_axes(17, 2.0 * s.half_axes().y, s.contraction);
    assert!(near(a[2] - a[1], 4.29, 0.02), "{a:?}");
    // two rings of capitals: 46 outside, 12 in the porches
    let caps = m
        .pieces
        .iter()
        .filter(|p| {
            let q = &m.shapes[p.shape as usize];
            near(q.hi.y - q.lo.y, 0.86, 0.02) && near(q.hi.x, 1.02, 0.02)
        })
        .count();
    assert_eq!(caps, 46);
    assert!(near(s.cornice_top() - s.base, 10.43 + 3.29, 0.01));
    for k in [0.6, 1.4] {
        let n = |v: u32| ((f64::from(v) * k).round() as u32).max(4);
        let s = TempleSpec {
            width: s.width * k,
            length: s.length * k,
            front: n(s.front),
            flank: n(s.flank),
            ..s
        };
        sound(&temple(&s).unwrap(), "resized temple");
    }
    let r = TempleSpec::roman();
    let m = temple(&r).unwrap();
    println!(
        "roman temple: {} pieces, {} triangles",
        m.pieces.len(),
        m.triangles(0)
    );
    sound(&m, "roman temple");
    assert!(temple(&TempleSpec { front: 2, ..r }).is_err());
    assert!(temple(&TempleSpec { width: 4.0, ..r }).is_err());
}

#[test]
fn colonnades_bend_and_corner_triglyphs_reach_the_edge() {
    let face = 0.74;
    let t = triglyph_places(&[0.0, 3.68, 7.97, 11.65], face, 0.845, 1, true);
    assert_eq!(t.len(), 7);
    assert!(
        (t[0] - 0.4225 + face).abs() < 1e-12,
        "corner triglyph ends at the frieze corner"
    );
    let t = triglyph_places(&[0.0, 4.0, 8.0], face, 0.5, 1, false);
    assert_eq!(t[0], 0.0);
    // a half ring of six Doric columns
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    m.storeys.push(crate::building_model::Storey {
        outline: vec![],
        holes: vec![],
        elevation: 0.0,
        height: 8.0,
    });
    let run = Run::new(
        (0..=40)
            .map(|i| {
                let a = 0.075 * (f64::from(i) - 20.0);
                DVec3::new(8.0 * a.sin(), 0.0, 8.0 * a.cos())
            })
            .collect(),
        false,
    );
    let l = run.length();
    let spec = ColonnadeSpec {
        column: ColumnSpec::new(Order::Doric, 0.8, Stuff::Marble),
        axes: (0..6)
            .map(|i| 0.5 + (l - 1.0) * f64::from(i) / 5.0)
            .collect(),
        triglyphs_between: 1,
        tall: 1.0,
        back: 0.33,
        stone: 1.5,
        crown: true,
    };
    let top = colonnade(&mut m, &run, &spec);
    assert!((top - 0.8 * 10.0).abs() < 1e-9, "{top}");
    let mut b = Blocks::default();
    let arc = Face::Arc {
        centre: DVec3::ZERO,
        radius: 6.0,
        start: 0.0,
    };
    ashlar(
        &mut m,
        &mut b,
        &arc,
        [-4.0, 4.0],
        [0.0, 3.0],
        &[Hole {
            u: [-0.6, 0.6],
            y: [0.0, 2.2],
        }],
        &AshlarSpec {
            thick: 0.4,
            course: 0.4,
            length: 1.0,
            edge: 0.004,
            stuff: Stuff::Marble,
        },
    );
    quoins(&mut m, DVec3::ZERO, 0.0, 3.0, 0.3, Stuff::Limestone);
    let pil = pilaster_shapes(
        &mut m,
        &ColumnSpec::new(Order::Corinthian, 0.5, Stuff::Marble),
        0.5,
        0.1,
    );
    stand_column(&mut m, &pil, DVec3::ZERO, 0.0, DVec3::ONE);
    sound(&m, "curved colonnade");
}
