// SPDX-License-Identifier: MPL-2.0
//! The main reading room of the New York Public Library (`foreplay-polyamour::nyc_reading_room`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published (the library's fact sheet, the city's landmark report of 2017): 78 by 297 ft; walls of
//! imitation Caen stone with pilasters between round-arched bronze windows; two tiers of oak
//! bookcases with a gallery and bronze railings on all four walls; a plaster ceiling in three
//! sections, painted like gilded wood, each round a painting of clouds; 18 bronze chandeliers in
//! two rows, four rings of bare bulbs each; 42 oak tables for 16 readers with four bronze lamps
//! each; an oak screen with round arches across the middle as the delivery desk; floors of red tile
//! with marble borders.
//!
//! Our own drawing, from descriptions and not from measured plans: every moulding, the pattern of
//! the coffers, the rosettes in place of the cherubs, masks and fruit of the real relief, the
//! clouds, the books. Left out: the doors to the rooms at the ends (drawn shut), the stairs to the
//! stacks, signs and computers.

use crate::building_model::Stuff;
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, plate, soft_box, tube};
use crate::classical_run::Run;
use crate::classical_wall::{AshlarSpec, Face, Hood, hood, surround};
use crate::nyc_facade::{Fill, Opening, Works, cap_profile, cornice_profile};
use crate::nyc_masonry::{v2, v3};
use crate::nyc_structure::steel;
use crate::roman_arch::{Coffer, vault_panel};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Colour numbers: Caen stone; the ceiling painted like gilded wood; the clouds; the spines of
/// books; bulbs; polished oak.
const CAEN: f32 = 3.0;
const WOODY: f32 = 6.0;
const CLOUDS: f32 = 7.0;
const SPINES: f32 = 8.0;
const BULB: f32 = 2.0;
const OAK: f32 = 4.0;

/// The room between its brick walls.
#[derive(Clone, Debug)]
pub(crate) struct Room {
    pub lo: DVec2,
    pub hi: DVec2,
    pub floor: f64,
    /// Underside of the chords of the roof.
    pub top: f64,
    pub k: f64,
    /// Windows by their middle in x: west, and east.
    pub west: Vec<f64>,
    pub east: Vec<f64>,
    /// Distance between windows, and half the width of the door to the catalogue room.
    pub pitch: f64,
}

/// Height of the gallery and of the foot of the windows over the floor.
const GALLERY: f64 = 2.95;
const SILL: f64 = 5.5;

fn dyed<R>(w: &mut Works, tint: f32, f: impl FnOnce(&mut Works) -> R) -> R {
    let t = std::mem::replace(&mut w.m.tint, tint);
    let r = w.light(f);
    w.m.tint = t;
    r
}
fn cube(m: &mut PieceMesh, lo: [f64; 3], hi: [f64; 3], k: f64, edge: f64) {
    join(m, &soft_box(DVec3::from(lo) * k, DVec3::from(hi) * k, edge));
}

/// Dresses the room. Nothing here carries anything but itself.
pub(crate) fn reading_room(w: &mut Works, r: &Room) {
    let k = r.k;
    let c = (r.lo + r.hi) * 0.5;
    let half = (r.hi - r.lo) * 0.5;
    let ceiling_y = r.top - 0.22 * k - 0.50 * k;
    let faces = [
        (
            Face::Flat {
                origin: v3(c.x, 0.0, r.lo.y + 0.12 * k),
                out: DVec3::Z,
            },
            half.x,
            &r.west,
            1.0,
        ),
        (
            Face::Flat {
                origin: v3(c.x, 0.0, r.hi.y - 0.12 * k),
                out: DVec3::NEG_Z,
            },
            half.x,
            &r.east,
            -1.0,
        ),
        (
            Face::Flat {
                origin: v3(r.lo.x + 0.12 * k, 0.0, c.y),
                out: DVec3::X,
            },
            half.y,
            &Vec::new(),
            1.0,
        ),
        (
            Face::Flat {
                origin: v3(r.hi.x - 0.12 * k, 0.0, c.y),
                out: DVec3::NEG_X,
            },
            half.y,
            &Vec::new(),
            1.0,
        ),
    ];
    let ashlar = AshlarSpec {
        thick: 0.10 * k,
        course: 0.92 * k,
        length: 2.2 * k,
        edge: 0.006,
        stuff: Stuff::Travertine,
    };
    let door = [1.6 * k, 4.2 * k];
    let shapes = Shapes::new(w, k);
    for (i, (f, hu, windows, sign)) in faces.iter().enumerate() {
        let long = i < 2;
        let at: Vec<f64> = windows.iter().map(|x| (x - c.x) * sign).collect();
        let mut holes: Vec<Opening> = at
            .iter()
            .map(|u| Opening::round(*u, r.floor + SILL * k, 4.6 * k, 6.2 * k, Fill::Open))
            .collect();
        if i == 1 {
            holes.push(Opening::flat(
                0.0,
                r.floor,
                2.0 * door[0],
                door[1],
                Fill::Open,
            ));
        }
        let end = if long { *hu } else { hu - 0.12 * k };
        dyed(w, CAEN, |w| {
            w.wall(
                f,
                [-end, end],
                [r.floor, ceiling_y - 0.02],
                &holes,
                0.55 * k,
                &ashlar,
            );
            // pilasters between the bays, with a base, a neck and a cap
            let n = (2.0 * hu / r.pitch).round().max(2.0);
            let step = 2.0 * hu / n;
            for j in 0..=n as usize {
                let u = (-hu + step * j as f64).clamp(-hu + 0.75 * k, hu - 0.75 * k);
                let y = [
                    r.floor + GALLERY * k,
                    r.floor + 7.2 * k,
                    r.floor + 9.6 * k,
                    ceiling_y - 1.9 * k,
                ];
                for p in y.windows(2) {
                    let (q, o) = f.at(u, p[0], 0.13 * k);
                    w.cube(
                        q,
                        v3(1.30 * k, p[1] - p[0] - 0.002, 0.26 * k),
                        o.x.atan2(o.z),
                        0.01,
                        Stuff::Travertine,
                    );
                }
                for (y, wide, high, deep) in [
                    (r.floor + SILL * k, 1.44, 0.22, 0.32),
                    (ceiling_y - 1.9 * k, 1.42, 0.12, 0.32),
                    (ceiling_y - 1.78 * k, 1.56, 0.16, 0.42),
                ] {
                    let (q, o) = f.at(u, y, deep * 0.5 * k);
                    w.cube(
                        q,
                        v3(wide * k, high * k - 0.002, deep * k),
                        o.x.atan2(o.z),
                        0.03 * k,
                        Stuff::Travertine,
                    );
                }
            }
            // sides and soffit of the windows, in stones too
            for u in &at {
                let deep = if i == 0 { 1.02 } else { 0.42 } * k;
                let (r, spring) = (2.3 * k, r.floor + (SILL + 3.9) * k);
                let sill = spring - 3.9 * k;
                let ring = |a: f64, r: f64| v2(r * a.cos(), r * a.sin());
                for n in 0..11 {
                    let a = [n, n + 1].map(|n| PI * f64::from(n) / 11.0);
                    let (m, g) = ((a[0] + a[1]) * 0.5, 0.001);
                    let p = [
                        ring(a[0] + g, r - 0.09 * k),
                        ring(a[0] + g, r - 0.002),
                        ring(m, r - 0.002),
                        ring(a[1] - g, r - 0.002),
                        ring(a[1] - g, r - 0.09 * k),
                        ring(m, r - 0.09 * k),
                    ];
                    let id =
                        w.m.shape(plate(&p, -deep, -0.002, 0.004), Stuff::Travertine);
                    f.put(&mut w.m, id, *u, spring, 0.0);
                }
                for e in [-1.0, 1.0] {
                    for n in 0..4 {
                        let h = 3.9 * k / 4.0;
                        let (q, o) = f.at(
                            *u + e * (r - 0.046 * k),
                            sill + h * f64::from(n),
                            -deep * 0.5 - 0.001,
                        );
                        w.cube(
                            q,
                            v3(0.088 * k, h - 0.002, deep - 0.002),
                            o.x.atan2(o.z),
                            0.004,
                            Stuff::Travertine,
                        );
                    }
                }
            }
            // blind panels where there is no window
            if !long || i == 1 {
                let m = (2.0 * hu / r.pitch).round() as usize;
                for j in 0..m {
                    let u = -hu + step * (j as f64 + 0.5);
                    if at.iter().any(|a| (a - u).abs() < r.pitch * 0.5) {
                        continue;
                    }
                    f.put(&mut w.m, shapes.panel, u, r.floor + (SILL + 0.2) * k, 0.0);
                }
            }
        });
        // bookcases below and on the gallery, books in them, the gallery and its rail
        let n = (2.0 * hu / (2.45 * k)).round();
        let wide = 2.0 * hu / n;
        for j in 0..n as usize {
            let u = -hu + wide * (j as f64 + 0.5);
            let corner = !long && u.abs() > hu - 0.8 * k;
            if i == 1 && u.abs() < door[0] + wide * 0.62 || corner {
                continue;
            }
            let stretch = wide / (2.45 * k);
            for (y, deep) in [(0.12, 0.30), (GALLERY + 0.06, 0.18)] {
                let (p, o) = f.at(u, r.floor + y * k, deep * k);
                let turn = bevy_math::DMat3::from_rotation_y(o.x.atan2(o.z));
                let size = v3(stretch, if y > 1.0 { 0.90 } else { 1.0 }, 1.0);
                dyed(w, OAK, |w| w.m.place(shapes.case, p, turn, size));
                dyed(w, SPINES, |w| {
                    w.m.place(
                        shapes.books
                            [(j * 7 + i * 3 + usize::from(y > 1.0) * 2) % shapes.books.len()],
                        p,
                        turn,
                        size,
                    )
                });
            }
            let (p, o) = f.at(u, r.floor, 0.0);
            let turn = bevy_math::DMat3::from_rotation_y(o.x.atan2(o.z));
            dyed(w, 4.0, |w| {
                w.m.place(shapes.step, p, turn, v3(stretch, 1.0, 1.0))
            });
            dyed(w, OAK, |w| {
                w.m.place(shapes.gallery, p, turn, v3(stretch, 1.0, 1.0))
            });
            dyed(w, 0.0, |w| {
                w.m.place(shapes.rail, p, turn, v3(stretch, 1.0, 1.0))
            });
        }
    }
    // cornice and frieze under the ceiling
    let ring = |y: f64, i: f64| {
        Run::new(
            vec![
                v3(r.lo.x + i, y, r.lo.y + i),
                v3(r.hi.x - i, y, r.lo.y + i),
                v3(r.hi.x - i, y, r.hi.y - i),
                v3(r.lo.x + i, y, r.hi.y - i),
            ],
            true,
        )
    };
    let i = 0.12 * k;
    dyed(w, WOODY, |w| {
        w.moulding(
            &ring(ceiling_y - 1.60 * k, i),
            &cap_profile(0.16 * k, 0.24 * k, 0.02 * k),
            2.6 * k,
            Stuff::Plaster,
        );
        let flat =
            [[0.0, 0.0], [0.045, 0.0], [0.045, 0.578], [0.0, 0.578]].map(|p| v2(p[0], p[1]) * k);
        w.moulding(
            &ring(ceiling_y - 1.359 * k, i),
            &flat,
            2.6 * k,
            Stuff::Plaster,
        );
        w.moulding(
            &ring(ceiling_y - 0.78 * k, i),
            &cornice_profile(0.62 * k, 0.76 * k, 0.02 * k),
            2.6 * k,
            Stuff::Plaster,
        );
        w.row(
            &ring(ceiling_y - 0.62 * k, i),
            0.62 * k,
            0.24 * k,
            0.0,
            v3(0.20, 0.20, 0.36) * k,
            0.02 * k,
            Stuff::Gilt,
        );
        w.row(
            &ring(ceiling_y - 1.22 * k, i),
            1.24 * k,
            0.02 * k,
            0.0,
            v3(0.62, 0.30, 0.14) * k,
            0.03 * k,
            Stuff::Gilt,
        );
    });

    ceiling(w, r, ceiling_y, &shapes);
    furniture(w, r, ceiling_y, &shapes);
    // the frames of the doors: oak and marble
    let f = faces[1].0;
    dyed(w, 4.0, |w| {
        let id =
            w.m.shape(surround(2.0 * door[0], door[1], 0.42 * k), Stuff::Marble);
        f.put(&mut w.m, id, 0.0, r.floor, 0.0);
    });
    for f in [faces[2].0, faces[3].0] {
        dyed(w, OAK, |w| {
            for e in [-1.0, 1.0] {
                f.put(
                    &mut w.m,
                    shapes.leaf,
                    e * 0.76 * k,
                    r.floor + 0.02,
                    0.62 * k,
                );
            }
        });
    }
    let over = w.m.shape(hood(2.3 * k, Hood::Triangular), Stuff::Timber);
    dyed(w, OAK, |w| {
        f.put(&mut w.m, over, 0.0, r.floor + door[1] + 0.46 * k, 0.0)
    });
}

struct Shapes {
    case: u32,
    books: Vec<u32>,
    step: u32,
    gallery: u32,
    rail: u32,
    panel: u32,
    leaf: u32,
    rose: u32,
    knob: u32,
}

impl Shapes {
    fn new(w: &mut Works, k: f64) -> Self {
        // a case 2.45 m wide: ends, shelves, back, a plinth and a cornice
        let hw = 1.215;
        let mut case = PieceMesh::default();
        cube(&mut case, [-hw, 0.0, -0.17], [hw, 0.16, 0.20], k, 0.01);
        cube(&mut case, [-hw, 0.162, -0.17], [hw, 2.52, -0.145], k, 0.0);
        for x in [-hw, -0.02, hw - 0.04] {
            cube(
                &mut case,
                [x, 0.162, -0.143],
                [x + 0.04, 2.52, 0.17],
                k,
                0.004,
            );
            // a flat pilaster on the edge of each upright
            cube(
                &mut case,
                [x - 0.02, 0.162, 0.172],
                [x + 0.06, 2.52, 0.20],
                k,
                0.008,
            );
        }
        for j in 1..7 {
            let y = 0.16 + 0.337 * f64::from(j);
            for (a, b) in [(-hw + 0.042, -0.022), (0.022, hw - 0.042)] {
                cube(&mut case, [a, y - 0.024, -0.143], [b, y, 0.15], k, 0.003);
            }
        }
        cube(&mut case, [-hw, 2.522, -0.17], [hw, 2.62, 0.22], k, 0.012);
        cube(&mut case, [-hw, 2.622, -0.17], [hw, 2.70, 0.27], k, 0.02);
        // rows of books, no two alike
        let books = (0..5u32)
            .map(|v| {
                let mut m = PieceMesh::default();
                let mut h = v.wrapping_mul(7919).wrapping_add(17);
                let mut next = || {
                    h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    f64::from(h >> 16) / 65536.0
                };
                for j in 0..7 {
                    let y = if j == 0 {
                        0.164
                    } else {
                        0.162 + 0.337 * f64::from(j)
                    };
                    if y > 2.3 {
                        continue;
                    }
                    for (a, b) in [(-hw + 0.045, -0.025), (0.025, hw - 0.045)] {
                        let mut x = a;
                        let stop = b - next() * 0.10;
                        while x < stop - 0.07 {
                            let wide = 0.032 + 0.034 * next();
                            let tall = 0.20 + 0.10 * next();
                            let deep = 0.08 + 0.045 * next();
                            cube(
                                &mut m,
                                [x, y, -0.13],
                                [x + wide - 0.001, y + tall, deep],
                                k,
                                0.0,
                            );
                            x += wide;
                        }
                    }
                }
                w.m.shape(m, Stuff::Cloth)
            })
            .collect();
        let step = soft_box(v3(-hw, 0.0, 0.0) * k, v3(hw, 0.118, 0.95) * k, 0.012);
        // floor of the gallery on brackets
        let mut gallery = PieceMesh::default();
        cube(
            &mut gallery,
            [-hw, GALLERY - 0.12, 0.0],
            [hw, GALLERY, 1.12],
            k,
            0.01,
        );
        cube(
            &mut gallery,
            [-hw, GALLERY - 0.24, 0.98],
            [hw, GALLERY - 0.122, 1.10],
            k,
            0.02,
        );
        for x in [-0.62, 0.62] {
            let p: Vec<DVec2> = [
                [0.58, -0.125],
                [0.58, -0.62],
                [0.66, -0.60],
                [0.78, -0.46],
                [0.86, -0.30],
                [0.96, -0.24],
                [0.96, -0.125],
            ]
            .iter()
            .map(|p| v2(p[0], GALLERY + p[1]) * k)
            .collect();
            let mut b = plate(&p, -0.05 * k, 0.05 * k, 0.008);
            for v in &mut b.vertices {
                let turn = |p: [f32; 3]| [-p[2], p[1], p[0]];
                v.pos = turn(v.pos);
                v.normal = turn(v.normal);
                v.pos[0] += (x * k) as f32;
            }
            join(&mut gallery, &b);
        }
        // bronze rail: two bars, uprights and a band of squared scrolls
        let mut rail = PieceMesh::default();
        let z = 1.02;
        let g = GALLERY;
        for (y, t) in [
            (g + 0.05, 0.014),
            (g + 0.30, 0.010),
            (g + 0.72, 0.010),
            (g + 0.95, 0.022),
        ] {
            cube(&mut rail, [-hw, y - t, z - t], [hw, y + t, z + t], k, 0.0);
        }
        for i in 0..=14 {
            let x = -hw + 0.012 + (2.0 * hw - 0.024) * f64::from(i) / 14.0;
            cube(
                &mut rail,
                [x - 0.007, g, z - 0.007],
                [x + 0.007, g + 0.935, z + 0.007],
                k,
                0.0,
            );
        }
        for i in 0..7 {
            let x = -hw + 2.0 * hw * (f64::from(i) + 0.5) / 7.0;
            for (a, b) in [
                ([-0.13, 0.36], [0.13, 0.385]),
                ([0.105, 0.385], [0.13, 0.64]),
                ([-0.07, 0.615], [0.105, 0.64]),
                ([-0.07, 0.44], [-0.045, 0.615]),
                ([-0.045, 0.44], [0.05, 0.465]),
                ([0.025, 0.465], [0.05, 0.56]),
            ] {
                cube(
                    &mut rail,
                    [x + a[0], g + a[1], z - 0.009],
                    [x + b[0], g + b[1], z + 0.009],
                    k,
                    0.0,
                );
            }
        }
        // sunk panel for the blind bays: a round-headed frame
        let arch = |r: f64, h: f64| -> Vec<DVec2> {
            let mut p = vec![v2(-r, 0.0), v2(r, 0.0)];
            p.extend((0..=24).map(|i| {
                let a = PI * f64::from(i) / 24.0;
                v2(r * a.cos(), h - r + r * a.sin())
            }));
            p.iter().map(|p| *p * k).collect()
        };
        let mut panel = PieceMesh::default();
        let path: Vec<DVec3> = arch(2.55, 6.2).iter().map(|p| p.extend(0.03 * k)).collect();
        join(&mut panel, &tube(&path, 0.14 * k, 8));
        let inner: Vec<DVec3> = arch(2.18, 5.8)
            .iter()
            .map(|p| (*p + v2(0.0, 0.12 * k)).extend(0.02 * k))
            .collect();
        join(&mut panel, &tube(&inner, 0.05 * k, 6));
        let mut leaf = PieceMesh::default();
        cube(&mut leaf, [-0.74, 0.0, -0.03], [0.74, 3.0, 0.03], k, 0.004);
        for (y0, y1) in [(0.20, 1.0), (1.15, 2.80)] {
            for x in [-0.36, 0.36] {
                cube(
                    &mut leaf,
                    [x - 0.27, y0, 0.031],
                    [x + 0.27, y1, 0.055],
                    k,
                    0.012,
                );
            }
        }
        // rosette of two rings of petals, face down
        let mut rose = lathe(
            &[
                [0.0, -0.20],
                [0.10, -0.19],
                [0.15, -0.12],
                [0.17, -0.02],
                [0.0, 0.0],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            16,
        );
        for (n, r, s) in [(8, 0.30, 0.17), (12, 0.52, 0.16)] {
            for i in 0..n {
                let a = TAU * f64::from(i) / f64::from(n);
                let c = v3(a.sin() * r, -0.05, a.cos() * r) * k;
                join(
                    &mut rose,
                    &lathe(
                        &[[0.0, -0.10], [0.55, -0.07], [1.0, 0.0], [0.0, 0.06]]
                            .map(|p| v2(p[0] * s, p[1]) * k),
                        c,
                        8,
                    ),
                );
            }
        }
        let knob = lathe(
            &[
                [0.0, -0.16],
                [0.09, -0.13],
                [0.11, -0.06],
                [0.20, -0.03],
                [0.22, 0.0],
                [0.0, 0.0],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            12,
        );
        Self {
            case: w.m.shape(case, Stuff::Timber),
            books,
            step: w.m.shape(step, Stuff::Marble),
            gallery: w.m.shape(gallery, Stuff::Timber),
            rail: w.m.shape(rail, Stuff::Bronze),
            panel: w.m.shape(panel, Stuff::Travertine),
            leaf: w.m.shape(leaf, Stuff::Timber),
            rose: w.m.shape(rose, Stuff::Gilt),
            knob: w.m.shape(knob, Stuff::Gilt),
        }
    }
}

/// Three sections of plaster round three paintings of clouds.
fn ceiling(w: &mut Works, r: &Room, y: f64, s: &Shapes) {
    let k = r.k;
    let size = r.hi - r.lo;
    let n = [18u32, 5u32];
    let e = v2(size.x / f64::from(n[0]), size.y / f64::from(n[1]));
    let deep = 0.44 * k;
    let soffit = |u: f64, v: f64, d: f64| v3(r.lo.x + size.x * u, y + d, r.hi.y - size.y * v);
    let share = |i: u32, n: u32| [f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n)];
    let at = |i: f64, j: f64, y: f64| v3(r.lo.x + e.x * i, y, r.lo.y + e.y * j);
    // light steel that hangs under the trusses and carries the plaster
    w.light(|w| {
        for j in 0..=10 {
            for i in 0..n[0] {
                let j = (f64::from(j) * 0.5).clamp(0.04, 4.96);
                steel(
                    w,
                    at(f64::from(i), j, r.top),
                    at(f64::from(i + 1), j, r.top),
                    0.09 * k,
                    0.21 * k,
                );
            }
        }
    });
    let painting = |i: u32, j: u32| (1..5).contains(&(i % 6)) && (1..4).contains(&j);
    for i in 0..n[0] {
        for j in 0..n[1] {
            // the panels run from the far side, the rows from the near one
            let v = share(n[1] - 1 - j, n[1]);
            if painting(i, j) {
                dyed(w, CLOUDS, |w| {
                    let flat = |u: f64, v: f64, d: f64| soffit(u, v, d + deep - 0.03 * k);
                    w.m.once(
                        vault_panel(&flat, share(i, n[0]), v, 0.08 * k, None, 2, 0.0002),
                        Stuff::Plaster,
                    );
                });
                continue;
            }
            let c = Coffer {
                steps: 3,
                rib: 0.15,
                deep: deep - 0.02 * k,
                lean: 0.0,
            };
            dyed(w, WOODY, |w| {
                w.m.once(
                    vault_panel(
                        &soffit,
                        share(i, n[0]),
                        v,
                        deep + 0.05 * k,
                        Some(c),
                        4,
                        0.0006,
                    ),
                    Stuff::Plaster,
                );
                w.m.stand(
                    s.rose,
                    at(f64::from(i) + 0.5, f64::from(j) + 0.5, y + deep - 0.02 * k),
                    0.0,
                );
                // a bead of gold round the panel
                let q = |a: f64, b: f64| at(f64::from(i) + a, f64::from(j) + b, y + 0.10 * k);
                let m = 0.19;
                for (a, b) in [
                    (q(m, m), q(1.0 - m, m)),
                    (q(1.0 - m, m), q(1.0 - m, 1.0 - m)),
                    (q(1.0 - m, 1.0 - m), q(m, 1.0 - m)),
                    (q(m, 1.0 - m), q(m, m)),
                ] {
                    let c = (a + b) * 0.5;
                    let l = (b - a).abs() * 0.5 + DVec3::splat(0.045 * k);
                    w.cube(c - DVec3::Y * l.y, l * 2.0, 0.0, 0.02 * k, Stuff::Gilt);
                }
            });
        }
    }
    dyed(w, WOODY, |w| {
        for i in 0..=n[0] {
            for j in 0..=n[1] {
                let inside = |i: u32, j: u32| i < n[0] && j < n[1] && painting(i, j);
                let all = i > 0
                    && j > 0
                    && inside(i, j)
                    && inside(i - 1, j)
                    && inside(i, j - 1)
                    && inside(i - 1, j - 1);
                let p = at(f64::from(i), f64::from(j), y + 0.004);
                if !all
                    && p.x > r.lo.x + 1.0
                    && p.x < r.hi.x - 1.0
                    && p.z > r.lo.y + 1.0
                    && p.z < r.hi.y - 1.0
                {
                    w.m.stand(s.knob, p, 0.0);
                }
            }
        }
        // deep frames round the paintings
        for t in 0..3 {
            let (a, b) = (
                at(f64::from(t) * 6.0 + 1.0, 1.0, y),
                at(f64::from(t) * 6.0 + 5.0, 4.0, y),
            );
            let g = 0.02 * k;
            let run = Run::new(
                vec![
                    v3(a.x + g, y, a.z + g),
                    v3(b.x - g, y, a.z + g),
                    v3(b.x - g, y, b.z - g),
                    v3(a.x + g, y, b.z - g),
                ],
                true,
            );
            let p = [
                [0.0, 0.0],
                [0.10, 0.02],
                [0.14, 0.10],
                [0.30, 0.14],
                [0.34, 0.24],
                [0.44, 0.27],
                [0.46, 0.40],
                [0.0, 0.40],
            ]
            .map(|p| v2(p[0], p[1]) * k);
            w.moulding(&run, &p, 2.4 * k, Stuff::Plaster);
            w.row(
                &run,
                0.40 * k,
                0.17 * k,
                0.03 * k,
                v3(0.22, 0.10, 0.10) * k,
                0.02 * k,
                Stuff::Gilt,
            );
        }
    });
}

/// Tables with lamps and chairs, chandeliers and the delivery desk.
fn furniture(w: &mut Works, r: &Room, ceiling: f64, s: &Shapes) {
    let k = r.k;
    let c = (r.lo + r.hi) * 0.5;
    // table 7 m long, along z
    let mut table = PieceMesh::default();
    cube(&mut table, [-0.61, 0.70, -3.5], [0.61, 0.77, 3.5], k, 0.015);
    cube(&mut table, [-0.50, 0.60, -3.3], [0.50, 0.698, 3.3], k, 0.01);
    for z in [-2.7, 0.0, 2.7] {
        cube(
            &mut table,
            [-0.46, 0.0, z - 0.14],
            [0.46, 0.12, z + 0.14],
            k,
            0.02,
        );
        cube(
            &mut table,
            [-0.32, 0.122, z - 0.07],
            [0.32, 0.598, z + 0.07],
            k,
            0.015,
        );
        for e in [-0.36, 0.36] {
            join(
                &mut table,
                &lathe(
                    &[
                        [0.0, 0.122],
                        [0.05, 0.122],
                        [0.075, 0.22],
                        [0.04, 0.34],
                        [0.07, 0.46],
                        [0.05, 0.598],
                        [0.0, 0.598],
                    ]
                    .map(|p| v2(p[0], p[1]) * k),
                    v3(e, 0.0, z) * k,
                    10,
                ),
            );
        }
    }
    cube(
        &mut table,
        [-0.05, 0.20, -2.62],
        [0.05, 0.32, -0.08],
        k,
        0.01,
    );
    cube(&mut table, [-0.05, 0.20, 0.08], [0.05, 0.32, 2.62], k, 0.01);
    let mut chair = PieceMesh::default();
    cube(
        &mut chair,
        [-0.21, 0.42, -0.21],
        [0.21, 0.46, 0.21],
        k,
        0.012,
    );
    for (x, z) in [(-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)] {
        let high = if x > 0.0 { 0.92 } else { 0.418 };
        cube(
            &mut chair,
            [x - 0.02, 0.0, z - 0.02],
            [x + 0.02, high, z + 0.02],
            k,
            0.004,
        );
    }
    for y in [0.60, 0.72, 0.86] {
        cube(
            &mut chair,
            [0.165, y - 0.03, -0.158],
            [0.19, y + 0.035, 0.158],
            k,
            0.006,
        );
    }
    let lamp = lathe(
        &[
            [0.0, 0.0],
            [0.13, 0.0],
            [0.13, 0.02],
            [0.05, 0.05],
            [0.025, 0.09],
            [0.045, 0.16],
            [0.02, 0.24],
            [0.018, 0.42],
            [0.0, 0.42],
        ]
        .map(|p| v2(p[0], p[1]) * k),
        DVec3::ZERO,
        14,
    );
    let mut lamp = lamp;
    // shade of sheet bronze, open below
    join(
        &mut lamp,
        &lathe(
            &[
                [0.02, 0.50],
                [0.06, 0.51],
                [0.17, 0.43],
                [0.215, 0.33],
                [0.209, 0.33],
                [0.164, 0.424],
                [0.056, 0.503],
                [0.02, 0.494],
                [0.02, 0.50],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            20,
        ),
    );
    let glow = lathe(
        &[[0.0, 0.36], [0.05, 0.37], [0.06, 0.41], [0.0, 0.46]].map(|p| v2(p[0], p[1]) * k),
        DVec3::ZERO,
        10,
    );
    let (table, chair) = (
        w.m.shape(table, Stuff::Timber),
        w.m.shape(chair, Stuff::Timber),
    );
    let (lamp, glow) = (
        w.m.shape(lamp, Stuff::Bronze),
        w.m.shape(glow, Stuff::StainedGlass),
    );
    let half = (r.hi.x - r.lo.x) * 0.5 - 2.6 * k;
    let from = 5.2 * k;
    for i in 0..21 {
        // eleven to the north, ten to the south of the desk
        let (e, j, n) = if i < 11 {
            (-1.0, i, 11)
        } else {
            (1.0, i - 11, 10)
        };
        let x = c.x + e * (from + (half - from) * (f64::from(j) + 0.5) / f64::from(n));
        for a in [-1.0, 1.0] {
            let p = v3(x, r.floor, c.y + a * (1.55 + 3.5) * k);
            dyed(w, OAK, |w| {
                w.m.stand(table, p, 0.0);
                for q in 0..8 {
                    let z = (f64::from(q) - 3.5) * 0.84 * k;
                    for (side, yaw) in [(1.0, 0.0), (-1.0, PI)] {
                        let out = 0.66 + 0.10 * f64::from((q * 5 + i * 3) % 4) / 3.0;
                        w.m.stand(chair, p + v3(side * out * k, 0.0, z), yaw);
                    }
                }
            });
            for q in 0..4 {
                let at = p + v3(0.0, 0.772, (f64::from(q) - 1.5) * 1.72) * k;
                dyed(w, 0.0, |w| w.m.stand(lamp, at, 0.0));
                dyed(w, BULB, |w| w.m.stand(glow, at, 0.0));
            }
        }
    }

    // chandeliers: four rings of bulbs round a stem
    let (mut gold, mut bulbs) = (PieceMesh::default(), PieceMesh::default());
    let hang = ceiling - (r.floor + 7.0 * k);
    let circle = |r: f64, y: f64| {
        (0..=36)
            .map(|i| {
                let a = TAU * f64::from(i) / 36.0;
                v3(a.cos() * r, y, a.sin() * r) * k
            })
            .collect::<Vec<_>>()
    };
    for (r, y, n) in [
        (1.15, 0.0, 28),
        (0.86, 0.62, 22),
        (0.58, 1.18, 16),
        (0.32, 1.66, 10),
    ] {
        join(&mut gold, &tube(&circle(r, y), 0.045 * k, 8));
        join(&mut gold, &tube(&circle(r * 0.93, y + 0.13), 0.022 * k, 6));
        for i in 0..6 {
            let a = TAU * f64::from(i) / 6.0;
            join(
                &mut gold,
                &tube(
                    &[
                        v3(a.cos() * r, y, a.sin() * r) * k,
                        v3(a.cos() * 0.05, y + 0.42, a.sin() * 0.05) * k,
                    ],
                    0.014 * k,
                    6,
                ),
            );
        }
        for i in 0..n {
            let a = TAU * f64::from(i) / f64::from(n);
            let c = v3(a.cos() * r, y - 0.105, a.sin() * r) * k;
            join(
                &mut bulbs,
                &lathe(
                    &[
                        [0.0, -0.055],
                        [0.04, -0.04],
                        [0.055, 0.0],
                        [0.04, 0.04],
                        [0.0, 0.06],
                    ]
                    .map(|p| v2(p[0], p[1]) * k),
                    c,
                    8,
                ),
            );
        }
    }
    join(
        &mut gold,
        &lathe(
            &[
                [0.0, -0.32],
                [0.07, -0.25],
                [0.12, -0.12],
                [0.06, 0.0],
                [0.05, 0.6],
                [0.09, 0.8],
                [0.05, 1.0],
                [0.05, 1.9],
                [0.12, 2.0],
                [0.03, 2.2],
                [0.02, hang / k + 0.40],
                [0.0, hang / k + 0.40],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            14,
        ),
    );
    let (gold, bulbs) = (
        w.m.shape(gold, Stuff::Bronze),
        w.m.shape(bulbs, Stuff::StainedGlass),
    );
    for x in &r.west {
        for e in [-1.0, 1.0] {
            let at = v3(*x, r.floor + 7.0 * k, c.y + e * 5.05 * k);
            dyed(w, 0.0, |w| w.m.stand(gold, at, 0.0));
            dyed(w, BULB, |w| w.m.stand(bulbs, at, 0.0));
        }
    }

    // ---- delivery desk across the middle ----
    let hz = (r.hi.y - r.lo.y) * 0.5 - 1.5 * k;
    let n = 9;
    let bay = 2.0 * hz / f64::from(n);
    let (b, open) = (bay / k, bay / k * 0.5 - 0.20);
    let mut bay_of = PieceMesh::default();
    cube(
        &mut bay_of,
        [-0.36, 0.0, -b * 0.5],
        [0.36, 0.14, b * 0.5],
        k,
        0.01,
    );
    cube(
        &mut bay_of,
        [-0.30, 0.142, -b * 0.5],
        [0.30, 1.02, b * 0.5],
        k,
        0.01,
    );
    for e in [-1.0, 1.0] {
        let x: [f64; 2] = [e * 0.301, e * 0.33];
        cube(
            &mut bay_of,
            [x[0].min(x[1]), 0.28, -b * 0.5 + 0.22],
            [x[0].max(x[1]), 0.90, b * 0.5 - 0.22],
            k,
            0.012,
        );
    }
    cube(
        &mut bay_of,
        [-0.48, 1.022, -b * 0.5],
        [0.48, 1.09, b * 0.5],
        k,
        0.015,
    );
    // the arch and what is over it
    let mut p = vec![v2(-b * 0.5, 3.25), v2(-b * 0.5, 2.0), v2(-open, 2.0)];
    p.extend((1..16).map(|i| {
        let a = PI * (1.0 - f64::from(i) / 16.0);
        v2(open * a.cos(), 2.0 + open.min(0.95) * a.sin())
    }));
    p.extend([v2(open, 2.0), v2(b * 0.5, 2.0), v2(b * 0.5, 3.25)]);
    let p: Vec<DVec2> = p.iter().map(|q| *q * k).collect();
    let mut arch = plate(&p, -0.10 * k, 0.10 * k, 0.01);
    for v in &mut arch.vertices {
        let turn = |p: [f32; 3]| [p[2], p[1], -p[0]];
        v.pos = turn(v.pos);
        v.normal = turn(v.normal);
    }
    join(&mut bay_of, &arch);
    for (h, y0, y1) in [
        (0.18, 3.252, 3.40),
        (0.27, 3.402, 3.50),
        (0.36, 3.502, 3.58),
    ] {
        cube(&mut bay_of, [-h, y0, -b * 0.5], [h, y1, b * 0.5], k, 0.02);
    }
    let column = lathe(
        &[
            [0.0, 1.09],
            [0.13, 1.09],
            [0.13, 1.16],
            [0.095, 1.20],
            [0.095, 1.5],
            [0.082, 1.88],
            [0.125, 1.93],
            [0.125, 2.0],
            [0.0, 2.0],
        ]
        .map(|p| v2(p[0], p[1]) * k),
        DVec3::ZERO,
        18,
    );
    let (bay_of, column) = (
        w.m.shape(bay_of, Stuff::Timber),
        w.m.shape(column, Stuff::Timber),
    );
    dyed(w, OAK, |w| {
        for i in 0..n {
            w.m.stand(
                bay_of,
                v3(c.x, r.floor, c.y - hz + bay * (f64::from(i) + 0.5)),
                0.0,
            );
        }
        for i in 0..=n {
            for e in [-0.1, 0.1] {
                let z = (c.y - hz + bay * f64::from(i) + e * k)
                    .clamp(c.y - hz + 0.1 * k, c.y + hz - 0.1 * k);
                w.m.stand(column, v3(c.x, r.floor, z), 0.0);
            }
        }
        w.m.stand(
            s.leaf,
            v3(c.x, r.floor, r.lo.y + 0.75 * k + 0.12 * k),
            PI * 0.5,
        );
        w.m.stand(
            s.leaf,
            v3(c.x, r.floor, r.hi.y - 0.75 * k - 0.12 * k),
            PI * 0.5,
        );
    });
}
