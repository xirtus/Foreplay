// SPDX-License-Identifier: MPL-2.0
//! Checks of the dome kit and the great domes against published sizes.

use crate::building_model::{BuildingModel, Stuff};
use crate::classical::Order;
use crate::classical_column::ColumnSpec;
use crate::dome_kit::*;
use crate::dome_landmarks::*;
use crate::roman_arch::{Coffer, volume6};
use bevy_math::DVec3;

fn near(a: f64, b: f64, share: f64) -> bool {
    (a - b).abs() <= b.abs() * share
}

fn sound(m: &BuildingModel, what: &str) {
    for (i, s) in m.shapes.iter().enumerate() {
        for l in &s.lods {
            assert!(
                !l.mesh.indices.is_empty(),
                "{what}: shape {i} ({:?}) is empty",
                s.stuff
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
    for (i, p) in m.pieces.iter().enumerate() {
        assert!(
            p.m.iter().flatten().all(|x| x.is_finite()),
            "{what}: piece {i}"
        );
        assert!(
            m.storeys.is_empty() || (p.storey as usize) < m.storeys.len(),
            "{what}: piece {i}"
        );
    }
    for c in &m.contacts {
        assert!(c.area >= 0.0 && c.point.is_finite() && (c.normal.length() - 1.0).abs() < 1e-6);
        assert!((c.a as usize) < m.pieces.len() && (c.b as usize) < m.pieces.len() && c.a != c.b);
    }
}

#[test]
fn dome_profiles_have_their_known_heights() {
    // hemisphere: as high as its radius; a pointed fifth rises sqrt(1.6^2 - 0.6^2) = 1.4832 radii
    let h = |p| DomeForm::round(10.0, p).height();
    assert!(near(h(DomeProfile::Round { rise: 1.0 }), 10.0, 1e-9));
    assert!(near(h(DomeProfile::Pointed { arc: 0.5 }), 10.0, 1e-9));
    assert!(near(h(DomeProfile::Pointed { arc: 0.8 }), 14.832, 1e-4));
    assert!(near(
        h(DomeProfile::Bulb {
            swell: 0.2,
            rise: 2.0
        }),
        20.0,
        1e-9
    ));
    // the eye cuts a hemisphere at sqrt(r^2 - e^2)
    let f = DomeForm::round(10.0, DomeProfile::Round { rise: 1.0 }).with_eye(6.0);
    assert!(near(f.height(), 8.0, 1e-6) && near(f.line(1.0).x, 6.0, 1e-6));
    // sides of an octagon lie cos(22.5 degrees) as far out as its corners
    let o = DomeForm::octagon(10.0, DomeProfile::Pointed { arc: 0.8 });
    assert!(near(o.point(0.0, 0.0, 0.0).z, 9.2388, 1e-4));
    assert!(near(o.point(o.turn, 0.0, 0.0).length(), 10.0, 1e-9));
    // thickness is kept at right angles to a flat side
    assert!(near(
        o.point(0.0, 0.0, 1.0).z - o.point(0.0, 0.0, 0.0).z,
        0.9239,
        1e-3
    ));
}

#[test]
fn dome_shells_stand_in_every_cover_and_shape() {
    let ribs = RibSpec {
        count: 8,
        width: [0.8, 0.4],
        height: 0.3,
        rolled: false,
        stuff: Stuff::Marble,
    };
    let luc = Lucarne {
        t: 0.3,
        count: 8,
        shift: 0.5,
        width: 0.9,
        height: 1.4,
        head: Opening::Arched,
        stuff: Stuff::Marble,
    };
    for r in [1.2, 6.0, 26.0] {
        for p in [
            DomeProfile::Round { rise: 1.0 },
            DomeProfile::Pointed { arc: 0.8 },
            DomeProfile::Bulb {
                swell: 0.15,
                rise: 1.7,
            },
            DomeProfile::Cone { rise: 1.2 },
            DomeProfile::Bell { rise: 1.5 },
        ] {
            for c in [
                Cover::Lead,
                Cover::Copper,
                Cover::Tiles,
                Cover::CastIron,
                Cover::Stone(Stuff::Limestone),
            ] {
                for form in [DomeForm::round(r, p), DomeForm::octagon(r, p)] {
                    let s = ShellSpec {
                        ribs: Some(ribs),
                        lucarnes: vec![luc],
                        ..ShellSpec::new(form.with_eye(r * 0.15), c)
                    };
                    s.check().unwrap();
                    let mut m = BuildingModel::default();
                    let top = shell(&mut m, DVec3::ZERO, &s);
                    sound(&m, "shell");
                    let (lo, hi) = m.bounds().unwrap();
                    assert!(
                        hi.y > top - 0.1 && hi.y < top + 0.7,
                        "{c:?} {p:?} {r}: {} {top}",
                        hi.y
                    );
                    assert!(
                        lo.y > -0.8 && hi.x < r * 1.2 + 1.9,
                        "{c:?} {p:?} {r}: {lo} {hi}"
                    );
                    for sh in &m.shapes {
                        assert!(
                            volume6(&sh.lods[0].mesh) > 0.0,
                            "inside out: {c:?} {:?}",
                            sh.stuff
                        );
                    }
                }
            }
        }
    }
    assert!(
        ShellSpec::new(
            DomeForm::round(f64::NAN, DomeProfile::Round { rise: 1.0 }),
            Cover::Lead
        )
        .check()
        .is_err()
    );
}

#[test]
fn dome_drum_ring_and_lantern_stack_up() {
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let win = DrumWindow {
        width: 1.4,
        height: 3.2,
        sill: 1.0,
        head: Opening::Arched,
        every: 1,
    };
    let h = drum(
        &mut m,
        DVec3::ZERO,
        &DrumSpec {
            window: Some(win),
            pilaster: Some((Order::Corinthian, 0.5)),
            ..DrumSpec::new(9.0, 8.0, 16, Stuff::Limestone)
        },
    );
    assert_eq!(h, 8.0);
    let ring = PeristyleSpec {
        radius: 11.5,
        wall: 9.0,
        count: 32,
        column: ColumnSpec::new(Order::Corinthian, 0.62, Stuff::Limestone),
        solid_every: 4,
        pedestal: 0.4,
        balustrade: 1.0,
    };
    ring.check().unwrap();
    let t = peristyle(&mut m, DVec3::ZERO, &ring);
    assert!(near(t, 0.4 + 12.5 * 0.62, 1e-9));
    for head in [Opening::Flat, Opening::Round] {
        let s = DrumSpec {
            sides: 8,
            turn: std::f64::consts::PI / 8.0,
            window: Some(DrumWindow { head, ..win }),
            pilaster: Some((Order::Corinthian, 0.5)),
            ..DrumSpec::new(9.0, 8.0, 8, Stuff::Marble)
        };
        s.check().unwrap();
        drum(&mut m, DVec3::Y * 20.0, &s);
    }
    assert!(
        DrumSpec {
            sides: 8,
            ..DrumSpec::new(9.0, 8.0, 12, Stuff::Marble)
        }
        .check()
        .is_err()
    );
    for columns in 0..3 {
        for f in [
            Finial::BallCross,
            Finial::Crescent,
            Finial::Pineapple,
            Finial::Spike,
            Finial::Ball,
            Finial::Cross,
            Finial::None,
        ] {
            let s = LanternSpec {
                columns,
                finial: f,
                ..LanternSpec::new(2.4, 11.0)
            };
            s.check().unwrap();
            let mut l = BuildingModel::default();
            let top = lantern(&mut l, DVec3::ZERO, &s);
            sound(&l, "lantern");
            assert!(near(top, 11.0 + s.finial_height, 0.01), "{top}");
        }
    }
    let r = 7.0;
    let up = pendentives(&mut m, DVec3::Y * 40.0, r, 0.6, [6, 5], Stuff::Plaster);
    assert_eq!(up, r);
    let c = Coffer {
        steps: 2,
        rib: 0.18,
        deep: 0.3,
        lean: 0.05,
    };
    inner_shell(
        &mut m,
        DVec3::Y * (40.0 + r),
        &InnerSpec {
            form: DomeForm::round(r, DomeProfile::Round { rise: 1.0 }).with_eye(1.0),
            stones: [24, 8],
            thick: 0.5,
            coffer: Some(c),
            stuff: Stuff::Plaster,
        },
    );
    sound(&m, "stack");
    let mut again = BuildingModel::default();
    let mut once = BuildingModel::default();
    for q in [&mut again, &mut once] {
        lantern(q, DVec3::ZERO, &LanternSpec::new(2.0, 9.0));
        q.once(statue(2.0, 2), Stuff::Marble);
        q.once(swag(1.5), Stuff::Marble);
    }
    assert_eq!(again, once);
    println!("drum, ring, lantern: {} pieces", m.pieces.len());
}

#[test]
fn st_pauls_has_the_published_size() {
    let t = std::time::Instant::now();
    let s = StPaulsSpec::default();
    let m = st_pauls(&s).unwrap();
    println!(
        "st_pauls: {} pieces, {} shapes, {} triangles, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        t.elapsed().as_secs_f64()
    );
    sound(&m, "st_pauls");
    assert!(m.pieces.len() < 50_000);
    let (lo, hi) = m.bounds().unwrap();
    // 365 ft to the top of the cross (Wikipedia, St Paul's Cathedral)
    assert!(near(hi.y, 111.25, 0.02), "{}", hi.y);
    assert!(lo.y > -0.1, "{}", lo.y);
    // west towers 221 ft ("London and its Environs", 1927): highest gilt or stone piece over a tower
    let over = |f: &dyn Fn(DVec3) -> bool| {
        m.boxes()
            .iter()
            .filter(|b| f(b.center))
            .map(|b| b.center.y + b.half.y)
            .fold(0.0, f64::max)
    };
    let tower = over(&|c| c.x.abs() > 15.0 && c.z > s.west() - 14.0);
    assert!(near(tower, 67.36, 0.02), "{tower}");
    // lead dome 112 ft across (Thornbury): widest lead over the attic
    let lead = m
        .boxes()
        .iter()
        .filter(|b| {
            b.stuff == Stuff::Lead
                && b.center.y > s.stone_gallery + 5.0
                && b.center.y < s.golden_gallery
                && b.center.z < 40.0
        })
        .map(|b| {
            b.center.x
                + b.axes
                    .iter()
                    .zip(b.half.to_array())
                    .map(|(a, h)| a.x.abs() * h)
                    .sum::<f64>()
        })
        .fold(0.0, f64::max);
    assert!(near(lead * 2.0, 34.14, 0.03), "{}", lead * 2.0);
    // walls: 246 ft across the transepts, 180 ft along the west front, 518 ft long, to the wall faces
    let pave = |f: &dyn Fn(&DVec3) -> f64, on: &dyn Fn(DVec3) -> bool| {
        m.boxes()
            .iter()
            .filter(|b| b.stuff == Stuff::Limestone && b.half.y < 0.7 && on(b.center))
            .map(|b| {
                f(&b.center)
                    + b.axes
                        .iter()
                        .zip(b.half.to_array())
                        .map(|(a, h)| f(a).abs() * h)
                        .sum::<f64>()
            })
            .fold(0.0, f64::max)
    };
    let high = |c: DVec3| c.y > 21.0 && c.y < 27.0;
    let x = pave(&|v| v.x, &|c| high(c) && c.z.abs() < 10.0);
    assert!(near(x * 2.0, 74.98, 0.03), "{}", x * 2.0);
    let x = pave(&|v| v.x, &|c| high(c) && c.z > s.west() - 10.0);
    assert!(near(x * 2.0, 54.86, 0.03), "{}", x * 2.0);
    let z = pave(&|v| v.z, &|c| high(c) && c.x.abs() > 16.0)
        + pave(&|v| -v.z, &|c| high(c) && c.x.abs() < 6.0);
    assert!(near(z, 158.0, 0.02), "{z}");
}

#[test]
fn berlin_and_florence_have_the_published_height() {
    let t = std::time::Instant::now();
    let m = berlin_cathedral(&BerlinSpec::default()).unwrap();
    println!(
        "berlin: {} pieces, {} shapes, {} triangles, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        t.elapsed().as_secs_f64()
    );
    sound(&m, "berlin");
    // 98 m since the rebuilding (de.wikipedia.org, Berliner Dom)
    let (_, hi) = m.bounds().unwrap();
    assert!(near(hi.y, 98.0, 0.02), "{}", hi.y);
    let t = std::time::Instant::now();
    let m = florence_dome(&FlorenceSpec::default()).unwrap();
    println!(
        "florence: {} pieces, {} shapes, {} triangles, {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        t.elapsed().as_secs_f64()
    );
    sound(&m, "florence");
    // 114.5 m high, 153 m long (Wikipedia, Florence Cathedral)
    let (lo, hi) = m.bounds().unwrap();
    assert!(near(hi.y, 114.5, 0.02), "{}", hi.y);
    assert!(near(hi.z - lo.z, 153.0, 0.04), "{}", hi.z - lo.z);
}

#[test]
fn great_domes_can_change_size() {
    for k in [0.6, 1.4] {
        let d = StPaulsSpec::default();
        let s = StPaulsSpec {
            length: d.length * k,
            nave: d.nave * k,
            transepts: d.transepts * k,
            west_front: d.west_front * k,
            towers: d.towers * k,
            parapet: d.parapet * k,
            dome_diameter: d.dome_diameter * k,
            stone_gallery: d.stone_gallery * k,
            golden_gallery: d.golden_gallery * k,
            height: d.height * k,
            ..d
        };
        let m = st_pauls(&s).unwrap();
        sound(&m, "st_pauls resized");
        assert!(near(m.bounds().unwrap().1.y, s.height, 0.02));
        let b = BerlinSpec::default();
        let b = BerlinSpec {
            length: b.length * k,
            width: b.width * k,
            height: b.height * k,
            dome_diameter: b.dome_diameter * k,
            cross: b.cross * k,
            cornice: b.cornice * k,
            bay: b.bay,
        };
        sound(&berlin_cathedral(&b).unwrap(), "berlin resized");
        let f = FlorenceSpec::default();
        let f = FlorenceSpec {
            length: f.length * k,
            nave: f.nave * k,
            crossing: f.crossing * k,
            height: f.height * k,
            dome_width: f.dome_width * k,
            springing: f.springing * k,
            lantern: f.lantern * k,
        };
        sound(&florence_dome(&f).unwrap(), "florence resized");
    }
    for length in [60.0, 95.0, 210.0] {
        let _ = st_pauls(&StPaulsSpec {
            length,
            ..Default::default()
        })
        .map(|m| sound(&m, "length"));
    }
    assert!(
        st_pauls(&StPaulsSpec {
            height: f64::NAN,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        berlin_cathedral(&BerlinSpec {
            dome_diameter: 90.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        florence_dome(&FlorenceSpec {
            lantern: 80.0,
            ..Default::default()
        })
        .is_err()
    );
    assert_eq!(
        florence_dome(&FlorenceSpec::default()).unwrap(),
        florence_dome(&FlorenceSpec::default()).unwrap()
    );
    assert_eq!(
        berlin_cathedral(&BerlinSpec::default()).unwrap(),
        berlin_cathedral(&BerlinSpec::default()).unwrap()
    );
}
