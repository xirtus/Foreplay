// SPDX-License-Identifier: MPL-2.0
//! What stands inside the New York Public Library (`foreplay-polyamour::nyc_library_rooms`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Everything that carries [`crate::nyc_library`] behind its marble: brick walls, floors of steel
//! beams with concrete and tile, the entrance hall with its marble vault, the exhibition hall on 24
//! columns, two marble stairs, wings of rooms round two open courts, the catalogue room, and the
//! seven decks of steel book stacks that carry the floor of the main reading room.
//!
//! Published (the library's fact sheet and its page on the stacks, the 1911 handbook, the city's
//! landmark report): marble about three feet thick on brick; the stack 297 by 78 ft with seven
//! tiers 7 ft 6 in high and decks of 1 1/2 in marble; the reading room above it 297 by 78 ft and
//! 52 ft high, floored with 9 in tile; the catalogue room 81 by 77 ft; the entrance hall 70 by
//! 44 ft and 34 ft high, vaulted in marble alone; the exhibition hall 83 by 77 ft with 24 columns;
//! courts 80 ft square; front corridors along the avenue with rooms on both sides.
//!
//! Our own guesses: the spacing of the stack's columns, the thickness of the brick, the places of
//! the walls between ordinary rooms, all beams, trusses and rafters, and how the wall over the
//! entrance hall is carried. The reading room is 14 m high, not 16, to fit the heights outside.
//! The reading room is dressed by `nyc_reading_room`. Left out: the cellar, furnishing and carving
//! of the other rooms, the books in the stacks, the later building in the south court and the
//! stacks under the park.

use crate::building_model::Stuff;
use crate::classical::Order;
use crate::classical_column::{ColumnSpec, column_shapes};
use crate::classical_wall::{AshlarSpec, Face, railing};
use crate::iron_glass::{Rolled, bar};
use crate::nyc_facade::{Fill, Head, Opening, Works};
use crate::nyc_library::LibrarySpec;
use crate::nyc_masonry::{FT, v2, v3};
use crate::nyc_reading_room::{Room, reading_room};
use crate::nyc_structure::{
    Deck, Wall, Way, post, roof_truss, room, slope_frame, steel, steel_floor,
};
use crate::roman_arch::{Coffer, vault_panel, vault_web};
use bevy_math::{DVec2, DVec3};

/// Inner face of the brick behind the marble of front and wings, from the plane of the piers.
pub(crate) const INNER: f64 = 2.15;

/// Lines of the plan and heights of the floors, in metres.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lines {
    pub k: f64,
    pub deep: f64,
    pub ground: f64,
    pub first: f64,
    pub second: f64,
    pub third: f64,
    /// Under the rafters of the wings, and the flat roofs next to the catalogue room.
    pub eaves: f64,
    pub low: f64,
    /// Half width of the middle block, of the block with the portico and of the reading room.
    pub cat: f64,
    pub xc: f64,
    pub xp: f64,
    pub hw: f64,
    pub hd: f64,
    /// Outside of the front wall, its inner wall, the gable wall, east and west wall of the stacks.
    pub zw: f64,
    pub zi: f64,
    pub zg: f64,
    pub zr: f64,
    pub zb: f64,
    /// Behind the doors, and behind the attic over the portico.
    pub zf: f64,
    pub za: f64,
    pub attic: f64,
    /// Top of the walls of the reading room, and of the catalogue room.
    pub cy: f64,
    pub ge: f64,
}

/// Straight wall of brick with plaster on both sides; ways by their middle along the wall (in x or
/// z), half width, foot and height.
struct Line {
    a: DVec2,
    b: DVec2,
    thick: f64,
    y: [f64; 2],
    coat: [bool; 2],
}

fn wall(w: &mut Works, l: &Line, k: f64, ways: &[[f64; 4]]) {
    let (d, long) = ((l.b - l.a).normalize(), l.a.distance(l.b));
    let plan = |s: f64, t: f64| l.a + d * s + v2(-d.y, d.x) * t;
    // places are given in x or z, whichever way the wall is laid
    let (from, sign) = if d.x.abs() > 0.5 {
        (l.a.x, d.x.signum())
    } else {
        (l.a.y, d.y.signum())
    };
    let ways: Vec<Way> = ways
        .iter()
        .map(|o| {
            [
                (o[0] - from) * sign - o[1],
                (o[0] - from) * sign + o[1],
                o[2],
                o[2] + o[3],
            ]
        })
        .filter(|o| o[0] > 0.1 && o[1] < long - 0.1 && o[2] > l.y[0] && o[3] < l.y[1] - 0.05)
        .collect();
    let top = l.y[1];
    Wall {
        plan: &plan,
        long,
        t: [-l.thick * 0.5, l.thick * 0.5],
        y0: l.y[0],
        top: &|_| top,
        ways: &ways,
        bend: 1,
        stuff: Stuff::Brick,
        coat: l.coat,
        ends: [false; 2],
        size: 2.9 * k,
    }
    .lay(w);
}

/// Fills the library with what holds it up. The brick of the outer walls is laid with them.
pub(crate) fn rooms(w: &mut Works, s: &LibrarySpec, l: &Lines, slopes: &[[DVec3; 4]]) {
    let k = l.k;
    let floors = [l.ground, l.first, l.second, l.third];
    let line = |a: DVec2, b: DVec2, thick: f64, top: f64| Line {
        a,
        b,
        thick: thick * k,
        y: [l.deep, top],
        coat: [true; 2],
    };
    // doors at a place, on every floor below the top of the wall
    let doors = |at: &[f64], half: f64| -> Vec<[f64; 4]> {
        at.iter()
            .flat_map(|p| floors.map(|y| [*p, half * k, y, if half > 1.0 { 3.4 } else { 2.5 } * k]))
            .collect()
    };
    let tile = Deck {
        finish: Some(Stuff::Terracotta),
        ceiling: true,
    };
    let marble = Deck {
        finish: Some(Stuff::Marble),
        ceiling: true,
    };

    // ---- lines of the wings ----
    let a_in = l.hw - INNER * k;
    let z_in = l.zw - INNER * k;
    let z_pav = z_in + 0.7 * k;
    let x6 = [l.xp - 0.9 * k, l.xp];
    let x7 = l.xp + 4.4 * k;
    let x5 = [l.xp - 7.4 * k, l.xp - 6.8 * k];
    let z2 = [l.zi - 0.6 * k, l.zi];
    let z3 = l.zi + 4.35 * k;
    let z4 = [l.zi - 10.4 * k, l.zi - 9.8 * k];
    let x9 = l.cat + 10.2 * k;
    let xm = (x9 + x6[0]) * 0.5;
    let z_back = -l.hd + INNER * k;
    let mid = |p: [f64; 2]| (p[0] + p[1]) * 0.5;
    let court_top = l.third + 0.65 * k;
    w.m.tint = 4.0;
    for e in [-1.0, 1.0] {
        let p = |x: f64, z: f64| v2(e * x, z);
        // between wing and court rooms, and the wall that carries the end of the reading room
        wall(
            w,
            &line(p(mid(x6), l.zb + 1.5 * k), p(mid(x6), l.zr), 0.9, l.low),
            k,
            &doors(&[l.zr - 4.0 * k], 0.6)[..3],
        );
        wall(
            w,
            &line(p(mid(x6), l.zr), p(mid(x6), z_in), 0.9, l.eaves),
            k,
            &doors(&[z4[1] + 3.0 * k, l.zr + 5.0 * k, l.zi + 2.2 * k], 0.6),
        );
        wall(
            w,
            &line(p(l.cat, mid(z2)), p(x6[0], mid(z2)), 0.6, l.eaves),
            k,
            &doors(
                &[
                    e * (x9 + 5.0 * k),
                    e * (xm + 5.0 * k),
                    e * (l.cat + 0.95 * k),
                ],
                0.6,
            ),
        );
        // walls round the court with their windows
        let mut lights = Vec::new();
        let n = (((x5[0] - l.cat) / (4.2 * k)).round() as usize).max(2);
        for i in 0..n {
            lights.push(l.cat + (x5[0] - l.cat) * (i as f64 + 0.5) / n as f64);
        }
        let holes = |at: &[f64]| -> Vec<Opening> {
            at.iter()
                .flat_map(|u| {
                    [
                        (l.ground + 1.2 * k, 1.9),
                        (l.first + 1.1 * k, 3.9),
                        (l.second + 0.95 * k, 2.0),
                    ]
                    .map(|(y, h)| {
                        Opening::flat(*u, y, 1.5 * k, h * k, Fill::Sash(3, 4)).back(0.22 * k)
                    })
                })
                .collect()
        };
        let court =
            |w: &mut Works, a: DVec2, b: DVec2, thick: f64, top: f64, out: DVec3, at: &[f64]| {
                let ways: Vec<[f64; 4]> = holes(at)
                    .iter()
                    .map(|o| [o.u, o.w * 0.5, o.sill, o.h])
                    .collect();
                // the bare side of the brick looks into the court
                let d = (b - a).normalize();
                let left = v2(-d.y, d.x).dot(v2(out.x, out.z)) > 0.0;
                wall(
                    w,
                    &Line {
                        a,
                        b,
                        thick: thick * k,
                        y: [l.deep, top],
                        coat: if left { [true, false] } else { [false, true] },
                    },
                    k,
                    &ways,
                );
                let c = (a + b) * 0.5;
                let f = Face::Flat {
                    origin: v3(c.x, 0.0, c.y) + out * thick * 0.5 * k,
                    out,
                };
                let right = DVec3::Y.cross(out);
                for mut o in holes(at) {
                    let q = if d.x.abs() > 0.5 {
                        v3(o.u, 0.0, c.y)
                    } else {
                        v3(c.x, 0.0, o.u)
                    };
                    o.u = (q - v3(c.x, 0.0, c.y)).dot(right);
                    w.fill(&f, &o);
                }
            };
        let turned: Vec<f64> = lights.iter().map(|x| e * x).collect();
        court(
            w,
            p(l.cat, mid(z4)),
            p(x5[1], mid(z4)),
            0.6,
            court_top,
            DVec3::NEG_Z,
            &turned,
        );
        let n = (((z4[0] - l.zr) / (4.2 * k)).round() as usize).max(2);
        let side: Vec<f64> = (0..n)
            .map(|i| l.zr + (z4[0] - l.zr) * (i as f64 + 0.5) / n as f64)
            .collect();
        court(
            w,
            p(mid(x5), l.zr),
            p(mid(x5), z4[0]),
            0.6,
            court_top,
            DVec3::NEG_X * e,
            &side,
        );

        // ---- partitions ----
        wall(
            w,
            &line(
                p(x9 + 0.4 * k, z3 + 0.2 * k),
                p(x6[0], z3 + 0.2 * k),
                0.4,
                l.third,
            ),
            k,
            &doors(
                &[x9 + 3.0 * k, x9 + 8.0 * k, xm + 3.0 * k, xm + 8.0 * k].map(|x| e * x),
                0.55,
            ),
        );
        wall(
            w,
            &line(p(x9 + 0.2 * k, l.zi), p(x9 + 0.2 * k, z_in), 0.4, l.eaves),
            k,
            &doors(&[l.zi + 2.2 * k], 0.9),
        );
        wall(
            w,
            &line(p(xm, z3 + 0.4 * k), p(xm, z_in), 0.4, l.third),
            k,
            &doors(&[z3 + 1.4 * k], 0.55),
        );
        for x in [x9 + 0.2 * k, xm] {
            wall(
                w,
                &line(p(x, z4[1]), p(x, z2[0]), 0.4, l.third),
                k,
                &doors(&[z2[0] - 1.6 * k], 0.55),
            );
        }
        // stairs, and the rooms before them
        let zs = l.zg - 0.05 * k;
        wall(
            w,
            &line(p(l.cat, zs), p(x9, zs), 0.4, l.third),
            k,
            &doors(&[e * (l.cat + 0.95 * k)], 0.6),
        );
        let xs = l.xc - 0.58 * k;
        wall(
            w,
            &line(
                p(xs, zs + 0.2 * k),
                p(xs, l.zw - 0.05 * k),
                1.05,
                l.eaves - 0.9 * k,
            ),
            k,
            &doors(&[z_in - 1.6 * k], 0.6),
        );
        wall(
            w,
            &line(
                p(x7 + 0.2 * k, z_back),
                p(x7 + 0.2 * k, z_pav),
                0.4,
                l.third,
            ),
            k,
            &doors(
                &[
                    z_back + 4.0 * k,
                    l.zr + 6.0 * k,
                    l.zr + 16.0 * k,
                    l.zi - 5.0 * k,
                    l.zi + 3.0 * k,
                ],
                0.55,
            ),
        );
        let cross = [
            l.zr - 0.45 * k,
            l.zr + 10.6 * k,
            z4[1] + 0.2 * k,
            l.zi - 0.1 * k,
        ];
        for z in cross {
            wall(
                w,
                &line(p(l.xp, z), p(x7, z), 0.4, l.third),
                k,
                &doors(&[e * (l.xp + 2.2 * k)], 1.05),
            );
            wall(
                w,
                &line(p(x7 + 0.4 * k, z), p(a_in, z), 0.4, l.third),
                k,
                &doors(&[e * (a_in - 1.8 * k)], 0.55),
            );
        }
        let half = (l.zr + z4[0]) * 0.5;
        wall(
            w,
            &line(p(x5[1], half), p(x6[0], half), 0.4, l.third),
            k,
            &doors(&[e * (x5[1] + 1.6 * k)], 0.55),
        );

        // ---- floors ----
        let plate = |w: &mut Works, x: [f64; 2], z: [f64; 2], y: &[f64], deck: Deck| {
            let (lo, hi) = (
                v2((e * x[0]).min(e * x[1]), z[0]),
                v2((e * x[0]).max(e * x[1]), z[1]),
            );
            w.light(|w| {
                w.slabs(
                    lo,
                    hi,
                    [l.ground - 0.15 * k, l.ground],
                    2.6 * k,
                    Stuff::Concrete,
                )
            });
            for y in y {
                steel_floor(w, lo, hi, *y, k, deck);
            }
        };
        let all = [l.first, l.second, l.third];
        let under = |w: &mut Works, x: [f64; 2], z: [f64; 2]| {
            // plaster under the roof
            let (lo, hi) = (
                v2((e * x[0]).min(e * x[1]), z[0]),
                v2((e * x[0]).max(e * x[1]), z[1]),
            );
            steel_floor(
                w,
                lo,
                hi,
                l.eaves - 0.02 * k,
                k,
                Deck {
                    finish: None,
                    ceiling: true,
                },
            );
        };
        for x in [[l.cat, xs - 0.525 * k], [xs + 0.525 * k, x9]] {
            plate(w, x, [zs + 0.2 * k, z_in], &all, tile);
        }
        for x in [[x9 + 0.4 * k, xm], [xm, x6[0]]] {
            let g = if x[0] == xm { 0.2 * k } else { 0.0 };
            let h = 0.2 * k - g;
            plate(w, [x[0] + g, x[1] - h], [z3 + 0.4 * k, z_in], &all, tile);
            plate(w, x, [l.zi, z3], &all, marble);
        }
        under(w, [x9 + 0.4 * k, x6[0]], [l.zi, z_in]);
        let roof = Deck {
            finish: Some(Stuff::Lead),
            ceiling: true,
        };
        for x in [
            [l.cat, x9],
            [x9 + 0.4 * k, xm - 0.2 * k],
            [xm + 0.2 * k, x6[0]],
        ] {
            plate(w, x, [z4[1], z2[0]], &all[..2], tile);
            let (lo, hi) = (
                v2((e * x[0]).min(e * x[1]), z4[1]),
                v2((e * x[0]).max(e * x[1]), z2[0]),
            );
            steel_floor(w, lo, hi, l.third, k, roof);
        }
        for z in [[l.zr, half - 0.2 * k], [half + 0.2 * k, z4[1]]] {
            plate(w, [x5[1], x6[0]], z, &all[..2], tile);
            let (lo, hi) = (
                v2((e * x5[1]).min(e * x6[0]), z[0]),
                v2((e * x5[1]).max(e * x6[0]), z[1]),
            );
            steel_floor(w, lo, hi, l.third, k, roof);
        }
        let mut z = z_back;
        for c in cross.into_iter().chain([z_pav + 0.2 * k]) {
            plate(w, [l.xp, x7], [z, c - 0.2 * k], &all, marble);
            plate(w, [x7 + 0.4 * k, a_in], [z, c - 0.2 * k], &all, tile);
            z = c + 0.2 * k;
        }
        under(w, [l.xp, a_in], [z_back, z_pav]);
        // the court is paved
        let (lo, hi) = (
            v2((e * l.cat).min(e * x5[0]), l.zr),
            v2((e * l.cat).max(e * x5[0]), z4[0]),
        );
        w.light(|w| w.slabs(lo, hi, [-0.12, 0.0], 1.8 * k, Stuff::Paving));

        stairs(w, l, e, [l.cat, x9], [l.zi, zs - 0.2 * k]);
    }
    middle(w, s, l, z4);
    stacks(w, l, s.arches);

    // ---- roofs ----
    for q in slopes {
        slope_frame(w, *q, k);
    }
    w.m.tint = 3.0;
}

/// Marble stairs in the room `x` by `z`: two flights to a floor, their steps held in the walls.
fn stairs(w: &mut Works, l: &Lines, e: f64, x: [f64; 2], z: [f64; 2]) {
    let k = l.k;
    let lane = (z[1] - z[0] - 0.24 * k) * 0.5;
    let near = 1.85 * k;
    let run = x[1] - x[0] - 2.0 * near;
    let block = |w: &mut Works, x: [f64; 2], z: [f64; 2], y: [f64; 2]| {
        w.m.block(
            v3((e * x[0]).min(e * x[1]), y[0], z[0]),
            v3((e * x[0]).max(e * x[1]), y[1], z[1]),
            0.008,
            Stuff::Marble,
        )
    };
    for (lo, hi) in [
        (l.ground, l.first),
        (l.first, l.second),
        (l.second, l.third),
    ] {
        let n = (((hi - lo) * 0.5 / (0.166 * k)).round()).max(4.0) as usize;
        let rise = (hi - lo) * 0.5 / n as f64;
        let tread = run / (n - 1) as f64;
        for i in 0..n - 1 {
            let y = lo + rise * i as f64;
            let a = x[0] + near + tread * i as f64;
            block(
                w,
                [a - 0.02 * k, a + tread],
                [z[0] - 0.12 * k, z[0] + lane],
                [(y - 0.04 * k).max(lo), y + rise],
            );
            let y = y + (hi - lo) * 0.5;
            let a = x[1] - near - tread * i as f64;
            block(
                w,
                [a + 0.02 * k, a - tread],
                [z[1] - lane, z[1] + 0.12 * k],
                [y - 0.04 * k, y + rise],
            );
        }
        // landing half way, and the one at the floor
        let m = (lo + hi) * 0.5;
        for i in 0..3 {
            let z =
                [0, 1].map(|j| z[0] - 0.1 * k + (z[1] - z[0] + 0.2 * k) * f64::from(i + j) / 3.0);
            block(w, [x[1] - near, x[1] + 0.1 * k], z, [m - 0.24 * k, m]);
            block(w, [x[0] - 0.1 * k, x[0] + near], z, [hi - 0.24 * k, hi]);
        }
        let rail = |w: &mut Works, a: f64, b: f64, z: f64, y: [f64; 2]| {
            let p = |t: f64| v3(e * (a + (b - a) * t), y[0] + (y[1] - y[0]) * t, z);
            let line: Vec<DVec3> = (0..=3).map(|i| p(f64::from(i) / 3.0)).collect();
            railing(&mut w.m, &line, 1.0 * k, Stuff::Bronze);
        };
        rail(
            w,
            x[0] + near,
            x[1] - near,
            z[0] + lane - 0.08 * k,
            [lo + rise, m],
        );
        rail(
            w,
            x[1] - near,
            x[0] + near,
            z[1] - lane + 0.08 * k,
            [m + rise, hi],
        );
    }
    w.light(|w| {
        w.slabs(
            v2((e * x[0]).min(e * x[1]), z[0]),
            v2((e * x[0]).max(e * x[1]), z[1]),
            [l.ground - 0.15 * k, l.ground],
            2.6 * k,
            Stuff::Concrete,
        )
    });
    // plaster and lead over the stairs
    steel_floor(
        w,
        v2((e * x[0]).min(e * x[1]), z[0]),
        v2((e * x[0]).max(e * x[1]), z[1]),
        l.eaves,
        k,
        Deck {
            finish: Some(Stuff::Lead),
            ceiling: true,
        },
    );
}

/// The middle block: entrance hall, exhibition hall, catalogue room.
fn middle(w: &mut Works, s: &LibrarySpec, l: &Lines, z4: [f64; 2]) {
    let k = l.k;
    let c = l.cat - 0.9 * k;
    let brick = |a: DVec2, b: DVec2, thick: f64, y: [f64; 2], coat: [bool; 2]| Line {
        a,
        b,
        thick,
        y,
        coat,
    };
    let tile = Deck {
        finish: Some(Stuff::Terracotta),
        ceiling: true,
    };
    let marble = Deck {
        finish: Some(Stuff::Marble),
        ceiling: true,
    };
    let zf = l.zf - 0.45 * k;
    let ze = [z4[0] - 1.6 * k, z4[0] - 1.0 * k];
    let za = [l.zi - 0.15 * k, l.zi + 0.45 * k];
    // side walls, with windows to the courts and doors to the wings
    for e in [-1.0, 1.0] {
        let x = e * (l.cat - 0.45 * k);
        let mut ways = Vec::new();
        let n = 5;
        let mut panes = Vec::new();
        for i in 0..n {
            let z = l.zr + (z4[0] - l.zr) * (f64::from(i) + 0.5) / f64::from(n);
            for (y, h) in [(l.first + 1.1 * k, 3.4), (l.second + 0.95 * k, 2.0)] {
                ways.push([z, 0.75 * k, y, h * k]);
                panes.push(Opening::flat(z, y, 1.5 * k, h * k, Fill::Sash(3, 4)).back(0.25 * k));
            }
        }
        // short corridors, the stairs and the hall
        for y in [l.ground, l.first, l.second, l.third] {
            ways.push([l.zi + 1.0 * k, 0.6 * k, y, 2.5 * k]);
            ways.push([l.zg + 3.5 * k, 0.6 * k, y, 2.5 * k]);
        }
        ways.push([z4[1] + 4.5 * k, 1.2 * k, l.first, 3.4 * k]);
        ways.push([z4[1] + 4.5 * k, 0.6 * k, l.second, 2.5 * k]);
        wall(
            w,
            &brick(
                v2(x, l.zr),
                v2(x, l.zg - 0.9 * k),
                0.9 * k,
                [l.deep, l.low],
                [true; 2],
            ),
            k,
            &ways,
        );
        wall(
            w,
            &brick(
                v2(x, l.zg - 0.9 * k),
                v2(x, l.zf),
                0.9 * k,
                [l.deep, l.attic - 0.2 * k],
                [true; 2],
            ),
            k,
            &ways,
        );
        wall(
            w,
            &brick(
                v2(x, l.zf),
                v2(x, l.za),
                0.9 * k,
                [l.first + 12.95 * k, l.attic - 0.2 * k],
                [true; 2],
            ),
            k,
            &[],
        );
        let f = Face::Flat {
            origin: v3(e * l.cat, 0.0, 0.0),
            out: DVec3::X * e,
        };
        for mut o in panes {
            // along the face as the wall counts it
            o.u *= -e;
            w.fill(&f, &o);
        }
    }
    let great = [0.0, 1.6 * k, l.third, 4.2 * k];
    let d = |y: f64, half: f64, h: f64| [0.0, half * k, y, h * k];
    // between reading room and catalogue room; behind the exhibition; before the entrance hall
    wall(
        w,
        &brick(
            v2(-c, l.zr - 0.45 * k),
            v2(c, l.zr - 0.45 * k),
            0.9 * k,
            [l.deep, l.cy],
            [true; 2],
        ),
        k,
        &[great],
    );
    let z = (ze[0] + ze[1]) * 0.5;
    wall(
        w,
        &brick(v2(-c, z), v2(c, z), 0.6 * k, [l.deep, l.ge], [true; 2]),
        k,
        &[
            d(l.ground, 0.8, 2.6),
            d(l.first, 1.6, 4.0),
            d(l.second, 0.8, 2.6),
            great,
        ],
    );
    let z = (za[0] + za[1]) * 0.5;
    let p = 7.6 * k;
    let arches: Vec<[f64; 4]> = [-p, 0.0, p]
        .iter()
        .map(|x| [*x, 1.6 * k, l.first, 5.4 * k])
        .chain(
            [-p, 0.0, p]
                .iter()
                .map(|x| [*x, 1.2 * k, l.second, 2.2 * k]),
        )
        .collect();
    wall(
        w,
        &brick(v2(-c, z), v2(c, z), 0.6 * k, [l.deep, l.third], [true; 2]),
        k,
        &arches,
    );
    // behind the marble with the doors
    let pitch = 8.25 * k * s.portico / 33.0;
    let r = 2.62 * k * s.portico / 33.0;
    let mut ways = Vec::new();
    for x in [-pitch, 0.0, pitch] {
        ways.push([x, 0.95 * k, l.first, 3.55 * k]);
        ways.push([x, r - 0.45 * k, l.first + 4.9 * k, 8.0 * k + r - 5.35 * k]);
    }
    wall(
        w,
        &brick(
            v2(-c, l.zf - 0.225 * k),
            v2(c, l.zf - 0.225 * k),
            0.45 * k,
            [l.deep, l.attic - 0.2 * k],
            [true, false],
        ),
        k,
        &ways,
    );

    // ---- floors ----
    let rect = |z0: f64, z1: f64| (v2(-c, z0), v2(c, z1));
    for (z0, z1) in [(l.zr, ze[0]), (ze[1], za[0]), (za[1], zf)] {
        let (lo, hi) = rect(z0, z1);
        w.light(|w| {
            w.slabs(
                lo,
                hi,
                [l.ground - 0.15 * k, l.ground],
                2.6 * k,
                Stuff::Concrete,
            )
        });
    }
    for y in [l.first, l.second, l.third] {
        let (lo, hi) = rect(ze[1], za[0]);
        steel_floor(w, lo, hi, y, k, marble);
    }
    let (lo, hi) = rect(za[1], zf);
    steel_floor(w, lo, hi, l.first, k, marble);
    steel_floor(
        w,
        lo,
        hi,
        l.third,
        k,
        Deck {
            ceiling: false,
            ..tile
        },
    );

    // ---- exhibition hall: 24 columns in pairs ----
    let (lo, hi) = rect(l.zr, ze[0]);
    let head = l.second - 0.95 * k;
    let col = ColumnSpec {
        height: Some(head - l.first),
        fluted: false,
        ..ColumnSpec::new(Order::Ionic, 0.50 * k, Stuff::Marble)
    };
    let shapes = column_shapes(&mut w.m, &col);
    let cols: Vec<f64> = (1..5)
        .map(|i| lo.x + (hi.x - lo.x) * f64::from(i) / 5.0)
        .collect();
    let rows: Vec<f64> = (1..4)
        .map(|i| lo.y + (hi.y - lo.y) * f64::from(i) / 4.0)
        .collect();
    for x in &cols {
        for z in &rows {
            for e in [-0.45, 0.45] {
                w.column(&shapes, v3(x + e * k, l.first, *z), 0.0);
            }
            for (y, wide) in [
                ([l.deep, l.first - 0.95 * k], 0.36),
                ([l.second, l.third - 0.95 * k], 0.32),
            ] {
                post(w, v2(*x, *z), y, wide * k, 5.0 * k);
            }
            w.m.block(
                v3(x - 0.8 * k, l.deep - 0.4 * k, z - 0.8 * k),
                v3(x + 0.8 * k, l.deep, z + 0.8 * k),
                0.0,
                Stuff::Concrete,
            );
        }
    }
    let mut zs = vec![lo.y];
    zs.extend(&rows);
    zs.push(hi.y);
    let mut xs = vec![lo.x - 0.1 * k];
    xs.extend(&cols);
    xs.push(hi.x + 0.1 * k);
    for (y, deck) in [(l.first, marble), (l.second, tile), (l.third, tile)] {
        // girders over the columns, floors between them
        for z in &rows {
            for x in xs.windows(2) {
                steel(
                    w,
                    v3(x[0], y - 0.18 * k, *z),
                    v3(x[1], y - 0.18 * k, *z),
                    0.30 * k,
                    0.77 * k,
                );
            }
        }
        for z in zs.windows(2) {
            steel_floor(w, v2(lo.x, z[0]), v2(hi.x, z[1]), y, k, deck);
        }
    }

    // ---- entrance hall: all marble ----
    let slab = AshlarSpec {
        thick: 0.10 * k,
        course: 0.95 * k,
        length: 2.1 * k,
        edge: 0.004,
        stuff: Stuff::Marble,
    };
    let spring = l.first + 7.1 * k;
    let (z0, z1) = (za[1], zf);
    w.light(|w| {
        let hole = |u: f64, half: f64, y: f64, h: f64| Opening {
            u,
            sill: y,
            w: 2.0 * half * k,
            h: h * k,
            head: Head::Flat,
            fill: Fill::Open,
            back: 0.0,
        };
        let f = Face::Flat {
            origin: v3(0.0, 0.0, z0 + 0.12 * k),
            out: DVec3::Z,
        };
        let mut o: Vec<Opening> = [-p, 0.0, p]
            .iter()
            .map(|x| hole(*x, 1.6, l.first, 5.4))
            .collect();
        o.extend([-p, 0.0, p].iter().map(|x| hole(*x, 1.2, l.second, 2.2)));
        // the lunettes at the ends stay plaster
        let o: Vec<Opening> = o.into_iter().filter(|o| o.sill + o.h < spring).collect();
        w.wall(
            &f,
            [-c + 0.1 * k, c - 0.1 * k],
            [l.first, spring],
            &o,
            0.0,
            &slab,
        );
        let f = Face::Flat {
            origin: v3(0.0, 0.0, z1 - 0.12 * k),
            out: DVec3::NEG_Z,
        };
        let o: Vec<Opening> = [-pitch, 0.0, pitch]
            .iter()
            .flat_map(|x| {
                [
                    hole(-*x, 0.95, l.first, 3.55),
                    hole(-*x, r / k - 0.45, l.first + 4.9 * k, 2.2 * k / k),
                ]
            })
            .collect();
        w.wall(
            &f,
            [-c + 0.1 * k, c - 0.1 * k],
            [l.first, spring],
            &o,
            0.0,
            &slab,
        );
    });
    let span = z1 - z0 - 0.02;
    let rise = 2.5 * k;
    let rad = (span * span * 0.25 + rise * rise) / (2.0 * rise);
    let half = (span * 0.5 / rad).asin();
    let soffit = |u: f64, v: f64, t: f64| {
        let a = half * (1.0 - 2.0 * u);
        let z = ((rad + t) * a.sin()).clamp(-span * 0.5, span * 0.5);
        v3(
            -c + 2.0 * c * v,
            spring + rise - rad + (rad + t) * a.cos(),
            (z0 + z1) * 0.5 + z,
        )
    };
    let coffer = Coffer {
        steps: 2,
        rib: 0.16,
        deep: 0.10 * k,
        lean: 0.0,
    };
    vault_web(
        &mut w.m,
        &soffit,
        [13, 12],
        0.34 * k,
        Some(coffer),
        2,
        false,
        Stuff::Marble,
    );

    // ---- the gable wall stands on a truss over the entrance hall ----
    let z = l.zg - 0.45 * k;
    let (y0, y1) = (l.third - 0.55 * k, l.low - 0.18 * k);
    let n = 6;
    let at = |i: usize| -c - 0.3 * k + (2.0 * c + 0.6 * k) * i as f64 / n as f64;
    let lay = |w: &mut Works, a: DVec3, b: DVec3, wide: f64, deep: f64| {
        let up = DVec3::Z.cross((b - a).normalize());
        w.m.once(
            bar(Rolled::Joist(wide * k, deep * k, 0.03 * k), a, b, up),
            Stuff::Steel,
        );
    };
    for i in 0..n {
        for y in [y0, y1] {
            lay(w, v3(at(i), y, z), v3(at(i + 1), y, z), 0.50, 0.36);
        }
        let (a, b) = if i < n / 2 {
            (at(i), at(i + 1))
        } else {
            (at(i + 1), at(i))
        };
        if i != n / 2 - 1 && i != n / 2 {
            lay(w, v3(a, y1, z), v3(b, y0, z), 0.30, 0.24);
        }
        // brick between the posts, open in the middle
        if i > 0 && i + 1 < n && (i + 1 == n / 2 || i == n / 2) {
            continue;
        }
        for (z0, z1) in [(-0.42, -0.28), (0.28, 0.42)] {
            w.light(|w| {
                w.m.block(
                    v3(at(i) + 0.17 * k, l.third, z + z0 * k),
                    v3(at(i + 1) - 0.17 * k, l.low - 0.01, z + z1 * k),
                    0.0,
                    Stuff::Plaster,
                )
            });
        }
    }
    for i in 0..=n {
        lay(w, v3(at(i), y0, z), v3(at(i), y1, z), 0.34, 0.30);
    }

    // ---- roofs of the catalogue room and of the attic over the portico ----
    let chord = l.ge + 1.3 * k + 0.13 * k;
    let long = l.zg - 1.2 * k - l.zr;
    let n = (long / (4.4 * k)).round().max(2.0);
    for i in 0..=n as usize {
        let z = l.zr + 0.4 * k + (long - 0.4 * k) * i as f64 / n;
        roof_truss(
            w,
            v3(-l.cat + 0.1 * k, chord, z),
            v3(l.cat - 0.1 * k, chord, z),
            (l.cat + 0.8 * k) * 0.45 + 0.1 * k,
            0.45 * k,
            k,
        );
    }
    ceiling(w, v2(-c, l.zr), v2(c, ze[0]), chord - 0.13 * k, [5, 5], k);
    ceiling(
        w,
        v2(-c, ze[1]),
        v2(c, l.zg - 0.9 * k),
        chord - 0.13 * k,
        [5, 4],
        k,
    );
    let lead = Deck {
        finish: Some(Stuff::Lead),
        ceiling: true,
    };
    let hx = l.xc - 1.05 * k;
    for (z0, z1) in [(l.zg, zf), (l.zf, l.za)] {
        for (x0, x1) in [(-c, c), (l.cat, hx), (-hx, -l.cat)] {
            steel_floor(w, v2(x0, z0), v2(x1, z1), l.attic, k, lead);
        }
    }
    // vaults under the floor of the portico
    let inside = s.portico * 0.5 - (s.portico * 0.5 - pitch * 1.5) + 0.70 * k;
    let base = l.first - 0.25 * k;
    let zwall = l.zf + 0.9 * k + 3.4 * k;
    for z in [zwall - 0.45 * k, l.za + 1.55 * k] {
        wall(
            w,
            &brick(
                v2(-inside - 0.5 * k, z),
                v2(inside + 0.5 * k, z),
                1.1 * k,
                [l.deep, base],
                [true; 2],
            ),
            k,
            &[],
        );
    }
    room(
        w,
        v2(-inside - 0.5 * k, l.zf + 0.9 * k),
        v2(inside + 0.5 * k, zwall - 1.0 * k),
        base,
        k,
        Stuff::Concrete,
    );
    room(
        w,
        v2(-inside - 0.5 * k, zwall + 0.1 * k),
        v2(inside + 0.5 * k, l.za + 1.0 * k),
        base,
        k,
        Stuff::Concrete,
    );
    w.m.tint = 4.0;
    let z = l.zf + 0.45 * k;
    wall(
        w,
        &brick(
            v2(-inside - 0.5 * k, z),
            v2(inside + 0.5 * k, z),
            0.9 * k,
            [l.deep, l.first],
            [true; 2],
        ),
        k,
        &[],
    );
}

/// Coffered plaster ceiling that hangs from the chords of the trusses, whose underside is at `y`.
fn ceiling(w: &mut Works, lo: DVec2, hi: DVec2, y: f64, n: [u32; 2], k: f64) {
    w.light(|w| {
        // runners under the chords
        let m = 2 * n[1];
        for j in 0..=m {
            let z = lo.y + (hi.y - lo.y) * (f64::from(j) / f64::from(m)).clamp(0.01, 0.99);
            for i in 0..n[0] {
                let x = |i: u32| lo.x + (hi.x - lo.x) * f64::from(i) / f64::from(n[0]);
                steel(w, v3(x(i), y, z), v3(x(i + 1), y, z), 0.08 * k, 0.16 * k);
            }
        }
        let deep = 0.42 * k;
        let soffit = |u: f64, v: f64, d: f64| {
            v3(
                lo.x + (hi.x - lo.x) * u,
                y - 0.17 * k - deep - 0.05 * k + d,
                hi.y + (lo.y - hi.y) * v,
            )
        };
        let c = Coffer {
            steps: 3,
            rib: 0.13,
            deep,
            lean: 0.0,
        };
        for i in 0..n[0] {
            for j in 0..n[1] {
                let s =
                    |i: u32, n: u32| [f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n)];
                w.m.once(
                    vault_panel(
                        &soffit,
                        s(i, n[0]),
                        s(j, n[1]),
                        deep + 0.05 * k,
                        Some(c),
                        4,
                        0.001,
                    ),
                    Stuff::Plaster,
                );
            }
        }
    });
}

/// Seven decks of steel book stacks, the floor of the reading room on them and its roof.
fn stacks(w: &mut Works, l: &Lines, arches: u32) {
    let k = l.k;
    let (x0, x1) = (-l.xp + 0.9 * k, l.xp - 0.9 * k);
    let (z0, z1) = (l.zb + 1.5 * k, l.zr - 0.9 * k);
    let tier = 7.5 * FT * k;
    let top = l.third - 0.62 * k;
    let nx = ((x1 - x0) / (4.4 * k)).round() as usize;
    let nz = ((z1 - z0) / (4.6 * k)).round() as usize;
    let x = |i: usize| x0 + (x1 - x0) * i as f64 / nx as f64;
    let z = |j: usize| z0 + (z1 - z0) * j as f64 / nz as f64;
    let foot = top - 7.0 * tier;
    for i in 1..nx {
        for j in 1..nz {
            for t in 0..4 {
                let y = [
                    foot + 2.0 * tier * f64::from(t),
                    (foot + 2.0 * tier * f64::from(t + 1)).min(top),
                ];
                post(w, v2(x(i), z(j)), y, (0.30 - 0.03 * f64::from(t)) * k, 9.0);
            }
            w.m.block(
                v3(x(i) - 0.7 * k, foot - 0.5 * k, z(j) - 0.7 * k),
                v3(x(i) + 0.7 * k, foot, z(j) + 0.7 * k),
                0.0,
                Stuff::Concrete,
            );
        }
    }
    w.light(|w| {
        w.slabs(
            v2(x0, z0),
            v2(x1, z1),
            [foot - 0.15 * k, foot],
            2.9 * k,
            Stuff::Concrete,
        )
    });
    // a range: uprights, shelves and a back, all pressed steel
    let e = v2((x1 - x0) / nx as f64, (z1 - z0) / nz as f64);
    let long = e.y - 1.1 * k;
    let high = tier - 0.34 * k;
    let mut range = crate::building_pieces::PieceMesh::default();
    {
        use crate::building_trim::{join, soft_box};
        let (d, t) = (0.23 * k, 0.012 * k);
        for i in 0..=4 {
            let z = -long * 0.5 + long * f64::from(i) / 4.0;
            join(
                &mut range,
                &soft_box(v3(-d, 0.0, z - t), v3(d, high, z + t), 0.0),
            );
        }
        for j in 0..7 {
            let y = 0.08 * k + (high - 0.12 * k) * f64::from(j) / 6.0;
            for i in 0..4 {
                let z = |i: i32| -long * 0.5 + long * f64::from(i) / 4.0;
                join(
                    &mut range,
                    &soft_box(
                        v3(-d, y - t, z(i) + t * 1.2),
                        v3(d, y + t, z(i + 1) - t * 1.2),
                        0.0,
                    ),
                );
            }
        }
    }
    let range = w.m.shape(range, Stuff::PaintedSteel);
    for t in 0..=7 {
        let y = foot + tier * f64::from(t);
        if t > 0 {
            let (wide, deep, y) = if t == 7 {
                (0.24 * k, 0.42 * k, l.third - 0.18 * k)
            } else {
                (0.10 * k, 0.18 * k, y - 0.038 * k)
            };
            for j in 1..nz {
                for i in 0..nx {
                    steel(w, v3(x(i), y, z(j)), v3(x(i + 1), y, z(j)), wide, deep);
                }
            }
            // the ties across, on the lower decks, only hold the marble
            let bears = std::mem::replace(&mut w.m.bears, t == 7);
            for i in 1..nx {
                for j in 0..nz {
                    steel(w, v3(x(i), y, z(j)), v3(x(i), y, z(j + 1)), wide, deep);
                }
            }
            w.m.bears = bears;
        }
        if t == 7 {
            continue;
        }
        w.light(|w| {
            for i in 0..nx {
                for j in 0..nz {
                    if t > 0 {
                        for a in 0..2 {
                            w.cube(
                                v3(
                                    x(i) + e.x * (f64::from(a) + 0.5) * 0.5,
                                    y - 0.038 * k,
                                    z(j) + e.y * 0.5,
                                ),
                                v3(e.x * 0.5 - 0.003, 0.038 * k, e.y - 0.003),
                                0.0,
                                0.0,
                                Stuff::Marble,
                            );
                        }
                    }
                    for a in 0..3 {
                        w.m.stand(
                            range,
                            v3(x(i) + e.x * (f64::from(a) + 0.5) / 3.0, y, z(j) + e.y * 0.5),
                            0.0,
                        );
                    }
                }
            }
        });
    }
    // floor of the reading room: concrete from beam to beam, red tile with marble borders
    for i in 0..nx {
        for j in 0..nz {
            w.cube(
                v3(x(i) + e.x * 0.5, l.third - 0.18 * k, z(j) + e.y * 0.5),
                v3(e.x - 0.003, 0.14 * k, e.y - 0.003),
                0.0,
                0.0,
                Stuff::Concrete,
            );
            w.light(|w| {
                for a in 0..2 {
                    for b in 0..2 {
                        let edge = (j == 0 && b == 0) || (j + 1 == nz && b == 1);
                        w.cube(
                            v3(
                                x(i) + e.x * (0.25 + 0.5 * f64::from(a)),
                                l.third - 0.04 * k,
                                z(j) + e.y * (0.25 + 0.5 * f64::from(b)),
                            ),
                            v3(e.x * 0.5 - 0.002, 0.04 * k, e.y * 0.5 - 0.002),
                            0.0,
                            0.0,
                            if edge {
                                Stuff::Marble
                            } else {
                                Stuff::Terracotta
                            },
                        );
                    }
                }
            });
        }
    }
    // brick over the end walls inside the marble is part of them; trusses on the cornice
    let chord = l.cy + 2.1 * k + 0.13 * k;
    let n = ((x1 - x0) / (5.0 * k)).round() as usize;
    let ends = l.xp - 9.5 * k;
    for i in 0..=n {
        let x = -ends + 2.0 * ends * i as f64 / n as f64;
        roof_truss(
            w,
            v3(x, chord, z0 - 1.1 * k),
            v3(x, chord, z1 + 0.5 * k),
            3.35 * k,
            0.45 * k,
            k,
        );
    }
    // the chords go on over the hipped ends, across to the end walls
    for e in [-1.0, 1.0] {
        for j in 0..5 {
            let z = z0 + (z1 - z0) * (f64::from(j) + 0.5) / 5.0;
            for (a, b) in [(ends, (ends + x1) * 0.5), ((ends + x1) * 0.5, x1 + 0.5 * k)] {
                steel(
                    w,
                    v3(e * a, chord + 0.13 * k, z),
                    v3(e * b, chord + 0.13 * k, z),
                    0.16 * k,
                    0.30 * k,
                );
            }
        }
    }
    let pitch = 2.0 * l.xp / f64::from(arches);
    let places: Vec<f64> = (0..arches)
        .map(|i| pitch * (f64::from(i) - f64::from(arches - 1) * 0.5))
        .collect();
    let east = places
        .iter()
        .copied()
        .filter(|x| x.abs() > l.cat + 2.6 * k)
        .collect();
    reading_room(
        w,
        &Room {
            lo: v2(x0, z0),
            hi: v2(x1, z1),
            floor: l.third,
            top: chord - 0.13 * k,
            k,
            west: places,
            east,
            pitch,
        },
    );
}
