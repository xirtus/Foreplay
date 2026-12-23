// SPDX-License-Identifier: MPL-2.0
//! Tests of the Roman kit.

use crate::building_model::{BuildingModel, Stuff};
use crate::classical::v3;
use crate::roman_arch::*;
use crate::roman_landmarks::*;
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
    for c in &m.contacts {
        assert!(c.a < k && c.b < k && c.a != c.b, "{name}: contact");
        assert!(
            c.point.is_finite() && (c.normal.length() - 1.0).abs() < 1e-3 && c.area > 0.0,
            "{name}: {c:?}"
        );
    }
    assert!(k <= 40_000, "{name}: {k} pieces");
    for s in &m.storeys {
        assert!(s.outline.len() > 2 && s.height > 0.0, "{name}: storey");
        let twice: f64 = (0..s.outline.len())
            .map(|i| s.outline[i].perp_dot(s.outline[(i + 1) % s.outline.len()]))
            .sum();
        assert!(twice > 0.0, "{name}: floor outline runs clockwise");
    }
}
/// Contacts must lie in both boxes.
fn touch(name: &str, m: &BuildingModel) {
    let b = m.boxes();
    for c in &m.contacts {
        for id in [c.a, c.b] {
            let q = &b[id as usize];
            let d = c.point - q.center;
            for k in 0..3 {
                let over = d.dot(q.axes[k]).abs() - q.half[k];
                assert!(over < 0.05, "{name}: contact {c:?} {over} outside {q:?}");
            }
        }
    }
}
fn near(what: &str, got: f64, want: f64) {
    assert!(
        (got - want).abs() <= want.abs() * 0.02,
        "{what}: {got}, should be {want}"
    );
}
fn solid(m: &BuildingModel) {
    for (i, s) in m.shapes.iter().enumerate() {
        let l = &s.lods[0].mesh;
        assert!(
            volume6(l) > 0.0,
            "shape {i} is inside out: {:?} {} {}",
            s.stuff,
            s.lo,
            s.hi
        );
    }
}

#[test]
fn roman_arch_stones_close_the_ring() {
    let mut m = BuildingModel::default();
    let cell = Cell::flat(DVec3::ZERO, v3(6.0, 0.0, 0.0));
    let ring = ArchRing::new(4.0, 0.7, 11);
    let ids = arch_ring(
        &mut m,
        &cell,
        3.0,
        5.0,
        [-2.0, 0.0],
        &ring,
        Stuff::Travertine,
    );
    assert_eq!(ids.len(), 11);
    assert_eq!(m.contacts.len(), 10);
    solid(&m);
    touch("ring", &m);
    let (lo, hi) = m.bounds().unwrap();
    assert!(
        (hi.y - 7.7).abs() < 0.02 && (lo.y - 5.0).abs() < 0.02,
        "{lo} {hi}"
    );
    // stones fill the half ring: 2 m deep, radii 2.0 and 2.7
    let v: f64 = m
        .shapes
        .iter()
        .map(|s| volume6(&s.lods[0].mesh) / 6.0)
        .sum();
    near(
        "volume",
        v,
        std::f64::consts::FRAC_PI_2 * (2.7 * 2.7 - 4.0) * 2.0,
    );
    // segmental: same span, rise 1 m
    let mut m = BuildingModel::default();
    let ring = ArchRing {
        rise: Rise::Segment(1.0),
        ..ring
    };
    arch_ring(
        &mut m,
        &cell,
        3.0,
        5.0,
        [-2.0, 0.0],
        &ring,
        Stuff::Travertine,
    );
    assert!((ring.height() - 1.0).abs() < 1e-9);
    let top = m.bounds().unwrap().1.y;
    assert!((top - 6.7).abs() < 0.02, "{top}");
    solid(&m);
}

#[test]
fn roman_arcade_bay_fills_its_wall() {
    let mut m = BuildingModel::default();
    let cell = Cell::flat(DVec3::ZERO, v3(7.0, 0.0, 0.0));
    let s = ArcadeSpec {
        height: 9.0,
        spring: 4.5,
        ring: ArchRing {
            wear: 0.0,
            ..ArchRing::new(4.0, 0.7, 11)
        },
        thick: 2.0,
        course: 0.9,
        length: 1.5,
        wear: 0.0,
        impost: 0.0,
        rings: 1,
        stuff: Stuff::Travertine,
    };
    arcade_bay(&mut m, &cell, &s, &|_| true);
    solid(&m);
    let v: f64 = m
        .shapes
        .iter()
        .map(|s| volume6(&s.lods[0].mesh) / 6.0)
        .sum();
    let want = (63.0 - 4.0 * 4.5 - std::f64::consts::PI * 2.0) * 2.0;
    assert!((v - want).abs() < want * 0.01, "{v} {want}");
}

#[test]
fn roman_vaults_and_domes_are_solid() {
    let coffer = Some(Coffer {
        steps: 3,
        rib: 0.12,
        deep: 0.4,
        lean: 0.03,
    });
    let cell = Cell::flat(DVec3::ZERO, v3(6.0, 0.0, 0.0));
    let mut m = BuildingModel::default();
    barrel_vault(
        &mut m,
        &cell,
        [0.0, 6.0],
        [-5.0, 0.0],
        3.0,
        &BarrelSpec {
            along: true,
            thick: 0.7,
            panels: [7, 4],
            coffer,
            stuff: Stuff::Marble,
        },
    );
    assert_eq!(m.pieces.len(), 28);
    assert_eq!(m.contacts.len(), 6 * 4 + 7 * 3);
    solid(&m);
    touch("barrel", &m);
    let mut m = BuildingModel::default();
    groin_vault(&mut m, DVec3::ZERO, 2.5, 0.4, 3, 5, Stuff::Concrete);
    solid(&m);
    let mut m = BuildingModel::default();
    let s = DomeSpec {
        radius: 10.0,
        rings: vec![0.0, 0.3, 0.6, 0.9, 1.2],
        around: 20,
        coffers: vec![coffer; 3],
        thick: [1.0, 0.5],
        stuff: Stuff::Concrete,
    };
    let r = dome(&mut m, DVec3::ZERO, &s);
    assert_eq!((r.len(), r[0].len()), (4, 20));
    assert_eq!(m.contacts.len(), 4 * 20 + 3 * 20);
    solid(&m);
    touch("dome", &m);
}

#[test]
fn roman_colosseum_measures() {
    // 188 m by 156 m, 48.5 m high, 80 arches, arena 76 m by 44 m: the-colosseum.net/wp/en/numbers/
    for state in [State::Ruin, State::Whole] {
        let s = ColosseumSpec {
            state,
            ..Default::default()
        };
        let t = std::time::Instant::now();
        let m = colosseum(&s).unwrap();
        println!(
            "colosseum {state:?}: {} pieces, {} shapes, {} triangles, {} contacts, {:.2} s",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0),
            m.contacts.len(),
            t.elapsed().as_secs_f64()
        );
        sound("colosseum", &m);
        touch("colosseum", &m);
        let (lo, hi) = m.bounds().unwrap();
        near("height", hi.y, 48.5);
        if state == State::Whole {
            near("length", hi.x - lo.x, 188.0 + 2.0);
            near("width", hi.z - lo.z, 156.0 + 2.0);
        }
        let hole = &m.storeys[0].holes[0];
        near(
            "arena",
            hole.iter().map(|p| p.x).fold(0.0, f64::max) * 2.0,
            76.0,
        );
        near(
            "arena",
            hole.iter().map(|p| p.y).fold(0.0, f64::max) * 2.0,
            44.0,
        );
        if state == State::Ruin {
            assert_eq!(m, colosseum(&s).unwrap());
        }
    }
    for k in [0.6, 1.4] {
        let d = ColosseumSpec::default();
        let s = ColosseumSpec {
            half: d.half * k,
            depth: d.depth * k,
            bays: (80.0 * k) as u32 / 4 * 4,
            ..d
        };
        sound("colosseum", &colosseum(&s).unwrap());
    }
    assert!(
        colosseum(&ColosseumSpec {
            span: f64::NAN,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        colosseum(&ColosseumSpec {
            bays: 3,
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn roman_pantheon_measures() {
    // hall 43.3 m across and high, oculus 9.1 m, five rings of 28 coffers, 16 columns: en.wikipedia.org/wiki/Pantheon,_Rome
    let s = PantheonSpec::default();
    let t = std::time::Instant::now();
    let m = pantheon(&s).unwrap();
    println!(
        "pantheon: {} pieces, {} shapes, {} triangles, {} contacts, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        m.contacts.len(),
        t.elapsed().as_secs_f64()
    );
    sound("pantheon", &m);
    touch("pantheon", &m);
    near(
        "hall",
        m.storeys[0].outline.iter().map(|p| p.x).fold(0.0, f64::max) * 2.0,
        43.3,
    );
    // nothing hangs into the round of the dome or its opening
    let b = m.boxes();
    let up = b
        .iter()
        .filter(|q| q.stuff == Stuff::Concrete && q.center.y > 40.0)
        .map(|q| v3(q.center.x, 0.0, q.center.z).length() - q.half.min_element())
        .fold(f64::MAX, f64::min);
    assert!(up > 4.5, "{up}");
    assert_eq!(m, pantheon(&s).unwrap());
    for k in [0.6, 1.4] {
        let q = PantheonSpec {
            diameter: s.diameter * k,
            wall: s.wall * k,
            oculus: s.oculus * k,
            coffers: [(28.0 * k) as u32, 5],
            front: if k > 1.0 { 10 } else { 6 },
            ..s
        };
        sound("pantheon", &pantheon(&q).unwrap());
    }
    assert!(pantheon(&PantheonSpec { front: 7, ..s }).is_err());
    assert!(
        pantheon(&PantheonSpec {
            diameter: f64::INFINITY,
            ..s
        })
        .is_err()
    );
}

#[test]
fn roman_aqueduct_measures() {
    // tiers of 22, 20 and 7 m, 11 arches on 242 m, 35 small arches, 48.8 m high: en.wikipedia.org/wiki/Pont_du_Gard
    let s = AqueductSpec::default();
    let t = std::time::Instant::now();
    let m = aqueduct(&s).unwrap();
    println!(
        "aqueduct: {} pieces, {} shapes, {} triangles, {} contacts, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        m.contacts.len(),
        t.elapsed().as_secs_f64()
    );
    sound("aqueduct", &m);
    touch("aqueduct", &m);
    let b = s.bays();
    assert_eq!(b.len(), 11);
    near("middle tier", b[10].1 - b[0].0, 242.0);
    assert_eq!(s.small[0] + 10 * s.small[1], 34); // one of the 35 stands beyond the big bays
    near("height", m.bounds().unwrap().1.y, 48.8);
    // piers stand on the slope: their feet lie at different heights
    let low = |x: f64| {
        m.boxes()
            .iter()
            .filter(|q| (q.center.x - x).abs() < 1.5 && q.center.y < 22.0)
            .map(|q| q.center.y - q.half.y)
            .fold(f64::MAX, f64::min)
    };
    assert!(low(-34.0) > low(14.0) + 4.0, "{} {}", low(-34.0), low(14.0));
    assert_eq!(m, aqueduct(&s).unwrap());
    for k in [0.6, 1.4] {
        let q = AqueductSpec {
            spans: s.spans.map(|x| x * k),
            pier: s.pier * k,
            tiers: [s.tiers[0] * k, s.tiers[1] * k, 7.0],
            small: [4, 3].map(|n| (f64::from(n) * k).round() as u32),
            ground: s.ground.iter().map(|p| *p * k).collect(),
            ..s.clone()
        };
        sound("aqueduct", &aqueduct(&q).unwrap());
    }
    assert!(
        aqueduct(&AqueductSpec {
            ground: vec![],
            ..s.clone()
        })
        .is_err()
    );
    assert!(
        aqueduct(&AqueductSpec {
            pier: f64::NAN,
            ..s
        })
        .is_err()
    );
}

#[test]
fn roman_triumphal_arch_measures() {
    // Constantine 21 x 25.9 x 7.4 m, Titus 15.4 x 13.5 x 4.75 m: en.wikipedia.org
    for (s, w, h) in [
        (TriumphSpec::default(), 25.9, 21.0),
        (TriumphSpec::titus(), 13.5, 15.4),
    ] {
        let m = triumphal_arch(&s).unwrap();
        println!(
            "arch: {} pieces, {} shapes, {} triangles, {} contacts",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0),
            m.contacts.len()
        );
        sound("arch", &m);
        touch("arch", &m);
        let (_, hi) = m.bounds().unwrap();
        near("height", hi.y, h);
        // cornices stand out a little over the published width of the body
        assert!(
            hi.x * 2.0 > w * 0.97 && hi.x * 2.0 < w * 1.09,
            "{}",
            hi.x * 2.0
        );
        assert_eq!(m, triumphal_arch(&s).unwrap());
        for k in [0.6, 1.4] {
            let q = TriumphSpec {
                width: s.width * k,
                height: s.height * k,
                depth: s.depth * k,
                middle: s.middle * k,
                side: s.side.map(|x| x * k),
                column: s.column * k,
                pedestal: s.pedestal * k,
                ..s.clone()
            };
            sound("arch", &triumphal_arch(&q).unwrap());
        }
    }
    assert!(
        triumphal_arch(&TriumphSpec {
            height: 9.0,
            ..Default::default()
        })
        .is_err()
    );
}
