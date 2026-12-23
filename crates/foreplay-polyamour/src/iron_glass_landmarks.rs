// SPDX-License-Identifier: MPL-2.0
//! Two great iron-and-glass buildings made with [`crate::iron_glass`]
//! (`foreplay-polyamour::iron_glass_landmarks`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`sutro_baths`]: the oceanside swimming baths of 1896 in San Francisco. Length, width, glass
//! area, number of pools, water volume, seats, dressing rooms, slides and rings follow published
//! figures; the split into aisles, the heights and the size of each pool are estimates from
//! photographs. The ocean is towards +z, the cliff with the way in towards -z.
//!
//! [`exposition_hall`]: a hall after the Manufactures and Liberal Arts Building of 1893 in
//! Chicago, with three-hinged arches and a plain white arcade round it.

use crate::building_model::{BuildingModel, Contact, Stuff};
use crate::building_pieces::PieceLod;
use crate::building_trim::{cornice_profile, join, lathe, plate, soft_box, sweep, tube};
use crate::iron_glass::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

const FT: f64 = 0.3048;

/// Rectangle in plan with a depth: x from, x to, z from, z to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pool {
    pub x: [f64; 2],
    pub z: [f64; 2],
    pub depth: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SutroSpec {
    /// Outer length and width: 499.5 ft by 254.1 ft.
    pub length: f64,
    pub width: f64,
    /// Bay length aimed at.
    pub bay: f64,
    /// Smaller pools beside the main one; the last is the freshwater one.
    pub tanks: usize,
    /// Seating rows aimed at 2,700 places.
    pub rows: usize,
    pub dressing_rooms: usize,
    pub slides: usize,
    pub rings: usize,
    /// The gate house up on the cliff.
    pub portal: bool,
}

impl Default for SutroSpec {
    fn default() -> Self {
        Self {
            length: 499.5 * FT,
            width: 254.1 * FT,
            bay: 7.6,
            tanks: 6,
            rows: 11,
            dressing_rooms: 517,
            slides: 7,
            rings: 30,
            portal: true,
        }
    }
}

/// Counts and sizes to hold against the published ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SutroFacts {
    pub hall: HallFacts,
    pub pools: Vec<Pool>,
    /// Cubic metres.
    pub water: f64,
    pub seats: usize,
}

pub const WATER_LEVEL: f64 = -0.22;

/// Floor slabs, pool walls, floors, copings and water between `lo` and `hi` (x, z).
fn pool_floor(m: &mut BuildingModel, lo: DVec2, hi: DVec2, pools: &[Pool]) {
    let mut xs = vec![lo.x, hi.x];
    let mut zs = vec![lo.y, hi.y];
    for p in pools {
        xs.extend(p.x);
        zs.extend(p.z);
    }
    for v in [&mut xs, &mut zs] {
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    }
    let pool_at = |x: f64, z: f64| {
        pools
            .iter()
            .find(|p| x > p.x[0] && x < p.x[1] && z > p.z[0] && z < p.z[1])
    };
    let part_of = |a: f64, b: f64, step: f64| ((b - a) / step).ceil().max(1.0) as usize;
    let mut shapes: Vec<([i64; 2], Part)> = vec![];
    let mut slab = |m: &mut BuildingModel, x: f64, z: f64, w: f64, d: f64| {
        let k = [w, d].map(|v| (v * 1e4).round() as i64);
        let p = match shapes.iter().find(|s| s.0 == k) {
            Some(s) => s.1,
            None => {
                let b = soft_box(
                    v3(0.002, -0.30, 0.002),
                    v3(w - 0.002, 0.0, d - 0.002),
                    0.008,
                );
                let p = part_one(m, b, Stuff::Concrete);
                shapes.push((k, p));
                p
            }
        };
        put(m, p, v3(x, 0.0, z), DMat3::IDENTITY);
    };
    let rounded = |r: f64| -> Vec<DVec2> {
        // rolled edge that overhangs the water a little
        let mut p = vec![v2(-0.42, -0.02), v2(0.05, -0.12), v2(0.06, -0.02)];
        p.extend((0..=6).map(|i| {
            let a = PI * 0.5 * f64::from(i) / 6.0;
            v2(0.06 - r + r * a.cos(), r * 0.9 * a.sin() - 0.01 + 0.03)
        }));
        p.extend([v2(-0.42, 0.025), v2(-0.42, -0.02)]);
        p
    };
    let edge = |m: &mut BuildingModel, a: DVec3, b: DVec3, depth: f64| {
        // the pool lies to the right of a -> b
        let n = part_of(0.0, a.distance(b), 4.0);
        let out = (b - a).normalize_or_zero().cross(DVec3::Y);
        for i in 0..n {
            let (p, q) = (
                a.lerp(b, i as f64 / n as f64),
                a.lerp(b, (i + 1) as f64 / n as f64),
            );
            let g = (q - p).normalize_or_zero() * 0.001;
            m.once(
                sweep(&rounded(0.05), &[p + g, q - g], DVec3::Y, false),
                Stuff::Limestone,
            );
            let c = p - DVec3::Y * (depth + 0.2);
            let d = q - out * 0.3 - DVec3::Y * 0.12;
            m.block(c.min(d), c.max(d), 0.002, Stuff::Paving);
        }
    };
    for i in 0..xs.len() - 1 {
        for j in 0..zs.len() - 1 {
            let (x0, x1, z0, z1) = (xs[i], xs[i + 1], zs[j], zs[j + 1]);
            let at = |di: isize, dj: isize| {
                let c = |v: &[f64], k: usize, d: isize| {
                    let k = k as isize + d;
                    if k < 0 || k as usize + 1 >= v.len() {
                        f64::MAX
                    } else {
                        (v[k as usize] + v[k as usize + 1]) * 0.5
                    }
                };
                pool_at(c(&xs, i, di), c(&zs, j, dj))
            };
            let Some(p) = at(0, 0) else {
                let (nx, nz) = (part_of(x0, x1, 3.1), part_of(z0, z1, 3.1));
                let (w, d) = ((x1 - x0) / nx as f64, (z1 - z0) / nz as f64);
                for a in 0..nx {
                    for b in 0..nz {
                        slab(m, x0 + w * a as f64, z0 + d * b as f64, w, d);
                    }
                }
                continue;
            };
            // the bed, tiled in the shader, and the water over it
            m.block(
                v3(x0, -p.depth - 0.2, z0),
                v3(x1, -p.depth, z1),
                0.001,
                Stuff::Paving,
            );
            m.block(
                v3(x0, WATER_LEVEL - 0.02, z0),
                v3(x1, WATER_LEVEL, z1),
                0.001,
                Stuff::Water,
            );
            for (di, dj, a, b) in [
                (0, -1, v3(x0, 0.0, z0), v3(x1, 0.0, z0)),
                (0, 1, v3(x1, 0.0, z1), v3(x0, 0.0, z1)),
                (-1, 0, v3(x0, 0.0, z1), v3(x0, 0.0, z0)),
                (1, 0, v3(x1, 0.0, z0), v3(x1, 0.0, z1)),
            ] {
                if at(di, dj).is_none() {
                    // edge() wants the pool on its right
                    edge(m, a, b, p.depth);
                }
            }
        }
    }
}

/// Wooden slide from a railed platform down into the water at `at`, running towards +x of `yaw`.
fn slide(m: &mut BuildingModel, at: DVec3, yaw: f64, h: f64, run: f64) {
    let t = DMat3::from_rotation_y(yaw);
    let n = 28;
    let y = |s: f64| {
        // steep, then easing out just above the water
        let k = 1.0 - s;
        0.35 + (h - 0.35) * (0.75 * k * k + 0.25 * k * k * k)
    };
    let path: Vec<DVec3> = (0..=n)
        .map(|i| {
            let s = f64::from(i) / f64::from(n);
            v3(run * s, y(s), 0.0)
        })
        .collect();
    // a trough: bed with raised sides, as (out, up)
    let trough = [
        v2(-0.42, -0.05),
        v2(0.42, -0.05),
        v2(0.42, 0.24),
        v2(0.37, 0.24),
        v2(0.35, 0.02),
        v2(-0.35, 0.02),
        v2(-0.37, 0.24),
        v2(-0.42, 0.24),
        v2(-0.42, -0.05),
    ];
    let p = part_one(
        m,
        sweep(&trough, &path, DVec3::Y, false),
        Stuff::PaintedWood,
    );
    put(m, p, at, t);
    m.bears = true;
    for s in [0.12, 0.36, 0.60] {
        for z in [-0.36, 0.36] {
            let top = y(s) - 0.08;
            let c = soft_box(v3(-0.06, 0.02, -0.06), v3(0.06, top, 0.06), 0.01);
            let p = part_one(m, c, Stuff::PaintedWood);
            put(m, p, at + t * v3(run * s, 0.0, z), t);
        }
    }
    let deck = part_one(
        m,
        soft_box(v3(-1.6, h - 0.10, -0.8), v3(0.0, h, 0.8), 0.01),
        Stuff::Timber,
    );
    put(m, deck, at, t);
    for (x, z) in [(-1.5, -0.7), (-1.5, 0.7), (-0.1, -0.7), (-0.1, 0.7)] {
        let c = soft_box(v3(-0.07, 0.02, -0.07), v3(0.07, h - 0.10, 0.07), 0.01);
        let p = part_one(m, c, Stuff::PaintedWood);
        put(m, p, at + t * v3(x, 0.0, z), t);
    }
    m.bears = false;
    // braces, ladder, rails
    for z in [-0.7, 0.7] {
        for (a, b) in [
            (v3(-1.5, 0.2, z), v3(-0.1, h - 0.3, z)),
            (v3(-0.1, 0.2, z), v3(-1.5, h - 0.3, z)),
        ] {
            let p = part_one(
                m,
                bar(Rolled::Flat(0.03, 0.08), a, b, DVec3::Y),
                Stuff::PaintedWood,
            );
            put(m, p, at, t);
        }
        railing(m, at + t * v3(-1.6, h, z), at + t * v3(0.0, h, z), 0.95);
    }
    let mut ladder = soft_box(v3(-2.15, 0.02, -0.30), v3(-2.09, 0.03, -0.24), 0.002);
    for z in [-0.3, 0.3] {
        join(
            &mut ladder,
            &bar(
                Rolled::Flat(0.04, 0.09),
                v3(-2.3, 0.02, z),
                v3(-1.6, h, z),
                DVec3::X,
            ),
        );
    }
    let rungs = (h / 0.28) as usize;
    for i in 1..rungs {
        let s = i as f64 / rungs as f64;
        let x = -2.3 + 0.7 * s;
        join(
            &mut ladder,
            &tube(&[v3(x, h * s, -0.3), v3(x, h * s, 0.3)], 0.018, 6),
        );
    }
    let p = part_one(m, ladder, Stuff::PaintedWood);
    put(m, p, at, t);
}

/// A tub with a palm: drooping feathered leaves.
fn palms(m: &mut BuildingModel, spots: &[(DVec3, f64)]) {
    let mut leaf = vec![];
    for level in 0..2 {
        let mut f = crate::building_pieces::PieceMesh::default();
        let n = [14, 7][level];
        let spine = |s: f64| v3(1.35 * s, 0.95 * s - 1.25 * s * s * s, 0.0);
        let path: Vec<DVec3> = (0..=n).map(|i| spine(i as f64 / n as f64)).collect();
        join(&mut f, &tube(&path, 0.012, 4));
        for i in 1..n * 2 {
            let s = i as f64 / (n * 2) as f64;
            let l = 0.42 * (PI * (0.12 + 0.86 * s)).sin();
            for side in [-1.0, 1.0] {
                let o = spine(s);
                let w = [0.028, 0.05][level];
                let mut b = two_faced(
                    &[
                        v2(0.0, -w),
                        v2(l * 0.5, -w * 0.9),
                        v2(l, 0.0),
                        v2(l * 0.5, w * 0.9),
                        v2(0.0, w),
                    ],
                    0.0015,
                );
                let t = DMat3::from_rotation_y(-side * 1.05)
                    * DMat3::from_rotation_z(-0.45)
                    * DMat3::from_rotation_x(PI * 0.5);
                for v in &mut b.vertices {
                    v.pos = (t * DVec3::from(v.pos.map(f64::from)) + o)
                        .as_vec3()
                        .to_array();
                    v.normal = (t * DVec3::from(v.normal.map(f64::from)))
                        .as_vec3()
                        .to_array();
                }
                join(&mut f, &b);
            }
        }
        leaf.push(PieceLod {
            mesh: f,
            min_px: [90.0, 0.0][level],
        });
    }
    // the shader paints earth with tint 1 as leaves
    m.tint = 1.0;
    let leaf = part(m, leaf, Stuff::Earth);
    m.tint = 0.0;
    let tub = [
        v2(0.0, 0.0),
        v2(0.26, 0.0),
        v2(0.27, 0.04),
        v2(0.34, 0.42),
        v2(0.38, 0.44),
        v2(0.38, 0.52),
        v2(0.32, 0.52),
        v2(0.30, 0.46),
        v2(0.0, 0.46),
    ];
    let tub = part_one(m, lathe(&tub, DVec3::ZERO, 16), Stuff::Terracotta);
    let stem = part_one(
        m,
        lathe(
            &[
                v2(0.075, 0.44),
                v2(0.06, 0.8),
                v2(0.075, 1.25),
                v2(0.0, 1.32),
            ],
            DVec3::ZERO,
            8,
        ),
        Stuff::Timber,
    );
    for (k, (at, size)) in spots.iter().enumerate() {
        put(m, tub, *at, DMat3::IDENTITY);
        put(m, stem, *at, DMat3::IDENTITY);
        m.tint = 1.0;
        for i in 0..15 {
            let r = chance((k * 40 + i) as u32);
            let lift = 0.55 - 0.9 * f64::from(i as u32) / 15.0;
            let t = DMat3::from_rotation_y(2.399 * i as f64 + r)
                * DMat3::from_rotation_z(lift)
                * DMat3::from_diagonal(DVec3::splat(size * (0.85 + 0.3 * r)));
            m.place(
                leaf.shape,
                *at + DVec3::Y * 1.27 + t * leaf.mid,
                t * DMat3::from_diagonal(DVec3::splat(1.0 / (size * (0.85 + 0.3 * r)))),
                DVec3::splat(size * (0.85 + 0.3 * r)),
            );
        }
        m.tint = 0.0;
    }
}

/// Row of dressing room fronts facing +z: framed panel doors under a rail, `n` between the ends.
fn cabins(m: &mut BuildingModel, x: [f64; 2], y: f64, z: f64, h: f64, n: usize) {
    if n == 0 {
        return;
    }
    let w = (x[1] - x[0]) / n as f64;
    let mut frame = soft_box(v3(0.0, 0.0, -0.06), v3(0.09, h, 0.03), 0.008);
    join(
        &mut frame,
        &soft_box(v3(0.09, h - 0.22, -0.06), v3(w, h, 0.03), 0.008),
    );
    join(
        &mut frame,
        &soft_box(v3(0.0, h - 0.03, 0.03), v3(w, h + 0.03, 0.075), 0.01),
    );
    let mut door = soft_box(
        v3(0.10, 0.03, -0.045),
        v3(w - 0.01, h - 0.23, -0.015),
        0.004,
    );
    for (a, b) in [(0.10, 0.48), (0.54, 0.93)] {
        let (y0, y1) = ((h - 0.23) * a, (h - 0.23) * b);
        let o = [
            v2(0.17, y0),
            v2(w - 0.08, y0),
            v2(w - 0.08, y1),
            v2(0.17, y1),
        ];
        join(
            &mut door,
            &crate::building_trim::frame_ring(&o, 0.035, -0.015, 0.006, 0.02),
        );
    }
    let frame = part_one(m, frame, Stuff::PaintedWood);
    m.tint = 2.0;
    let door = part_one(m, door, Stuff::PaintedWood);
    for i in 0..n {
        let at = v3(x[0] + w * i as f64, y, z);
        m.tint = 2.0;
        put(m, door, at, DMat3::IDENTITY);
        m.tint = 0.0;
        put(m, frame, at, DMat3::IDENTITY);
    }
}

/// Long pennants and swags of bunting under a rib.
fn bunting(m: &mut BuildingModel, at: DVec3, half: f64, seed: u32) {
    let n = 13;
    let sag = |s: f64| -half * 0.16 * (1.0 - (2.0 * s - 1.0).powi(2));
    let line: Vec<DVec3> = (0..=24)
        .map(|i| {
            let s = f64::from(i) / 24.0;
            v3(-half + 2.0 * half * s, sag(s), 0.0)
        })
        .collect();
    let rope = part_one(m, tube(&line, 0.012, 5), Stuff::Timber);
    put(m, rope, at, section_turn());
    for i in 1..n {
        let s = f64::from(i) / f64::from(n);
        let (w, h) = (0.85, 1.35);
        let mut cloth = vec![v2(-w * 0.5, 0.0)];
        cloth.push(v2(-w * 0.5, -h));
        cloth.push(v2(0.0, -h * 0.8));
        cloth.push(v2(w * 0.5, -h));
        cloth.push(v2(w * 0.5, 0.0));
        m.tint = 1.0 + f64::from((i + seed) % 3) as f32;
        let c = part_one(m, two_faced(&cloth, 0.004), Stuff::StainedGlass);
        let lean = (chance(seed * 31 + i) - 0.5) * 0.2;
        put(
            m,
            c,
            at + section_turn() * v3(-half + 2.0 * half * s, sag(s), 0.0),
            section_turn() * DMat3::from_rotation_x(lean),
        );
        m.tint = 0.0;
    }
}

/// Plain temple front: four columns, entablature, pediment, side walls and steps; the front looks
/// towards +z of `yaw`.
fn portal(m: &mut BuildingModel, at: DVec3, yaw: f64) {
    let t = DMat3::from_rotation_y(yaw);
    let (w, h, d) = (17.0, 8.6, 9.0);
    let r = 0.48;
    let mut p = vec![
        v2(r * 1.4, 0.0),
        v2(r * 1.42, 0.18),
        v2(r * 1.2, 0.26),
        v2(r * 1.25, 0.4),
        v2(r, 0.5),
    ];
    p.extend((1..=8).map(|i| {
        let s = f64::from(i) / 8.0;
        v2(r * (1.0 - 0.16 * s * s), 0.5 + (h - 1.2) * s)
    }));
    p.extend([
        v2(r * 1.05, h - 0.55),
        v2(r * 1.35, h - 0.3),
        v2(0.0, h - 0.3),
    ]);
    let mut c = lathe(&p, DVec3::ZERO, 28);
    join(
        &mut c,
        &soft_box(
            v3(-r * 1.4, h - 0.3, -r * 1.4),
            v3(r * 1.4, h, r * 1.4),
            0.02,
        ),
    );
    m.bears = true;
    let c = part_one(m, c, Stuff::Stucco);
    for i in 0..6 {
        let x = -w * 0.5 + 0.7 + (w - 1.4) * f64::from(i) / 5.0;
        put(m, c, at + t * v3(x, 0.0, 0.0), t);
    }
    let mut b = |lo: DVec3, hi: DVec3, s: Stuff| {
        let p = part_one(m, soft_box(lo, hi, 0.02), s);
        put(m, p, at + t * DVec3::ZERO, t);
    };
    b(
        v3(-w * 0.5, h, -d),
        v3(w * 0.5, h + 0.9, 0.62),
        Stuff::Stucco,
    );
    b(
        v3(-w * 0.5 + 0.2, 0.0, -d),
        v3(-1.8, h, -2.6),
        Stuff::Stucco,
    );
    b(v3(1.8, 0.0, -d), v3(w * 0.5 - 0.2, h, -2.6), Stuff::Stucco);
    b(v3(-1.8, 4.6, -d), v3(1.8, h, -2.6), Stuff::Stucco);
    for i in 0..5 {
        let k = 0.36 * f64::from(i);
        let y = -0.16 * f64::from(i);
        b(
            v3(-w * 0.5 - 0.4 - k, y - 0.16, -d - k),
            v3(w * 0.5 + 0.4 + k, y, 1.0 + k),
            Stuff::Limestone,
        );
    }
    // the head of the cliff under it, down to the floor of the baths
    b(
        v3(-w * 0.5 - 1.8, -at.y, -d - 1.4),
        v3(w * 0.5 + 1.8, -0.8, 2.4),
        Stuff::Sandstone,
    );
    let round = [
        v3(-w * 0.5, 0.0, -d),
        v3(-w * 0.5, 0.0, 0.62),
        v3(w * 0.5, 0.0, 0.62),
        v3(w * 0.5, 0.0, -d),
    ];
    let p = part_one(
        m,
        sweep(&cornice_profile(0.55, 1.0), &round, DVec3::Y, false),
        Stuff::Stucco,
    );
    put(m, p, at + t * DVec3::Y * (h + 0.9), t);
    let ped = [
        v2(-w * 0.5 - 0.5, 0.0),
        v2(w * 0.5 + 0.5, 0.0),
        v2(0.0, 2.9),
    ];
    let p = part_one(m, plate(&ped, -d, 0.55, 0.02), Stuff::Stucco);
    put(m, p, at + t * DVec3::Y * (h + 1.9), t);
    let rake = [
        v2(-0.05, -0.05),
        v2(0.5, 0.0),
        v2(0.62, 0.12),
        v2(0.62, 0.3),
        v2(-0.05, 0.42),
    ];
    for s in [-1.0, 1.0] {
        let (a, b) = (
            v3(s * (w * 0.5 + 0.55), h + 1.88, 0.5),
            v3(0.0, h + 4.86, 0.5),
        );
        let (a, b) = if s < 0.0 { (a, b) } else { (b, a) };
        let up = v3(0.0, 1.0, 0.0);
        let p = part_one(m, sweep(&rake, &[a, b], up, false), Stuff::Stucco);
        put(m, p, at, t);
    }
    m.bears = false;
}

fn sutro_pools(s: &SutroSpec, lines: &[f64], len: f64) -> Vec<Pool> {
    let h = len * 0.5;
    let k = len / 152.25;
    // the long leg of the L under the middle roof, its foot towards the ocean at the far end
    let (a, b) = (lines[1], lines[2]);
    let ocean = lines[3];
    let leg = [a + 5.0, b - 4.2];
    let mut p = vec![
        Pool {
            x: [-h + 9.0 * k, h - 17.0 * k],
            z: leg,
            depth: 1.80,
        },
        Pool {
            x: [-h + 9.0 * k, -h + 32.0 * k],
            z: [b - 4.2, ocean - 8.0],
            depth: 1.80,
        },
    ];
    let (x0, x1) = (-h + 37.0 * k, h - 9.0 * k);
    let n = s.tanks as f64;
    let gap = 3.2;
    // the freshwater tank is shorter
    let w = (x1 - x0 - gap * (n - 1.0)) / (n - 0.4);
    let mut x = x0;
    for i in 0..s.tanks {
        let l = if i + 1 == s.tanks { w * 0.6 } else { w };
        p.push(Pool {
            x: [x, x + l],
            z: [b + 4.0, ocean - 8.0],
            depth: 1.42 + 0.12 * (i % 3) as f64,
        });
        x += l + gap;
    }
    p
}

/// The baths. See the head of this file for what is measured and what is estimated.
pub fn sutro_baths(s: &SutroSpec) -> Result<(BuildingModel, SutroFacts), IronError> {
    size("length", s.length)?;
    size("width", s.width)?;
    size("bay", s.bay)?;
    within("length", s.length, 80.0, 260.0)?;
    within("width", s.width, 45.0, 130.0)?;
    within("bay", s.bay, 4.0, 12.0)?;
    within("number of smaller pools", s.tanks as f64, 1.0, 9.0)?;
    within("rows of seats", s.rows as f64, 1.0, 14.0)?;
    within("slides", s.slides as f64, 0.0, 12.0)?;
    within("swinging rings", s.rings as f64, 0.0, 60.0)?;
    let mut m = BuildingModel::default();
    let bays = (s.length / s.bay).round() as usize;
    let k = s.width / (254.1 * FT);
    let (w0, w1) = (19.4 * k, 32.0 * k);
    let w2 = s.width - w0 - w1;
    let hall = HallSpec {
        bay: s.length / bays as f64,
        bays,
        aisles: vec![
            Aisle {
                span: w0,
                spring: 14.5,
                line: RoofLine::Gable {
                    rise: 4.6 * k,
                    ridge: 0.5,
                },
                fields: 10,
                depth: [0.8, 0.9],
                chord: 0.17,
                glazed: [7, 8],
                open: 0,
                lantern: [0.0, 0.0],
                screens: false,
            },
            Aisle {
                span: w1,
                spring: 14.5,
                line: RoofLine::Arch { rise: 11.0 * k },
                fields: 18,
                depth: [1.15, 0.85],
                chord: 0.20,
                glazed: [6, 16],
                open: 0,
                lantern: [3.6, 1.5],
                screens: true,
            },
            Aisle {
                span: w2,
                spring: 11.0,
                line: RoofLine::Arch { rise: 8.2 * k },
                fields: 14,
                depth: [0.95, 0.75],
                chord: 0.18,
                glazed: [7, 13],
                open: 0,
                lantern: [2.6, 1.1],
                screens: true,
            },
        ],
        glazing: Glazing {
            pane: v2(0.84, 1.45),
            ..Default::default()
        },
        column: 0.19,
        girder: 1.1,
    };
    let f = lay_hall(&mut m, &hall)?;
    let (len, h) = (f.length, f.length * 0.5);
    let (z0, za, zb, z3) = (f.lines[0], f.lines[1], f.lines[2], f.lines[3]);
    let mut facts = SutroFacts {
        pools: sutro_pools(s, &f.lines, len),
        ..Default::default()
    };
    facts.water = facts
        .pools
        .iter()
        .map(|p| (p.x[1] - p.x[0]) * (p.z[1] - p.z[0]) * (p.depth + WATER_LEVEL))
        .sum();
    m.storeys.push(storey(len, [z0, z3], 0.0, 11.0));

    // ---- floor, pools, foundation ----
    m.bears = true;
    pool_floor(&mut m, v2(-h, za), v2(h, z3), &facts.pools);
    m.block(
        v3(-h - 0.6, -0.9, z0),
        v3(h + 0.6, -0.001, za),
        0.02,
        Stuff::Concrete,
    );
    m.block(
        v3(-h - 0.6, -8.0, z3 - 0.6),
        v3(h + 0.6, -0.32, z3 + 0.9),
        0.05,
        Stuff::Concrete,
    );
    for e in [-1.0, 1.0] {
        let (a, b) = (e * h, e * (h + 0.6));
        m.block(
            v3(a.min(b), -8.0, z0),
            v3(a.max(b), -0.05, z3),
            0.05,
            Stuff::Concrete,
        );
    }
    for i in 0..bays {
        // buttresses down the sea wall
        let x = -h + hall.bay * i as f64;
        m.block(
            v3(x - 0.5, -8.0, z3 + 0.9),
            v3(x + 0.5, -0.9, z3 + 1.9),
            0.06,
            Stuff::Concrete,
        );
    }

    // ---- ocean wall: dado, tall glazing in two heights, painted posts ----
    let mut cache = GlazeCache::default();
    let head = 9.9;
    for i in 0..bays {
        let x = -h + hall.bay * i as f64;
        let (a, b) = (x + 0.24, x + hall.bay - 0.24);
        m.bears = true;
        m.block(
            v3(x, 0.0, z3 - 0.12),
            v3(x + hall.bay, 1.3, z3 + 0.22),
            0.02,
            Stuff::PaintedWood,
        );
        m.block(
            v3(x, 1.3, z3 - 0.18),
            v3(x + hall.bay, 1.42, z3 + 0.30),
            0.02,
            Stuff::PaintedWood,
        );
        m.bears = false;
        for (y0, y1) in [(1.42, 4.9), (5.35, head)] {
            facts.hall.glass_area += glaze(
                &mut m,
                &hall.glazing,
                v2(z3 + 0.1, y0),
                v2(z3 + 0.1, y1),
                [a, b],
                700_000 + i as u32,
                &mut cache,
            );
        }
        m.block(
            v3(x, 4.9, z3 - 0.05),
            v3(x + hall.bay, 5.35, z3 + 0.25),
            0.02,
            Stuff::PaintedWood,
        );
        m.block(
            v3(x, head, z3 + 0.10),
            v3(x + hall.bay, 11.0, z3 + 0.28),
            0.02,
            Stuff::PaintedWood,
        );
        m.block(
            v3(x - 0.24, 0.0, z3 + 0.2),
            v3(x + 0.24, 11.0, z3 + 0.34),
            0.02,
            Stuff::PaintedWood,
        );
    }
    // ---- end walls: boarded, with a row of tall round-headed windows ----
    for e in [-1.0, 1.0] {
        for (a, b, top) in [(z0, za, 14.5), (za, zb, 14.5), (zb, z3, 11.0)] {
            facts.hall.glass_area += end_wall(&mut m, e, h + 0.12, [a, b], top);
        }
        // gable over the stands
        let p: Vec<DVec2> = vec![v2(-w0 * 0.5, 0.0), v2(w0 * 0.5, 0.0), v2(0.0, 4.6 * k)];
        let g = part_one(&mut m, two_faced(&p, 0.1), Stuff::PaintedWood);
        put(
            &mut m,
            g,
            v3(e * (h + 0.12), 14.5, (z0 + za) * 0.5),
            section_turn(),
        );
    }
    // ---- cliff side wall ----
    m.bears = true;
    for i in 0..bays {
        let x = -h + hall.bay * i as f64;
        m.block(
            v3(x, -0.9, z0 - 0.5),
            v3(x + hall.bay, 14.5, z0 - 0.12),
            0.02,
            Stuff::Stucco,
        );
    }
    m.bears = false;

    // ---- stands: cabins in front, tiers over them, a promenade behind ----
    let inner = [-h + 7.6, h - 15.2];
    let front = za - 1.6;
    let low = 2.7;
    let tiers = SeatTiers {
        rows: s.rows,
        going: ((w0 - 6.6) / s.rows as f64).min(0.95),
        ..Default::default()
    };
    let per_row = s.dressing_rooms / 4;
    cabins(&mut m, inner, 0.0, front, low - 0.12, per_row);
    m.bears = true;
    let walk = 1.5;
    for i in 0..bays {
        let x = inner[0] + (inner[1] - inner[0]) * i as f64 / bays as f64;
        let x2 = inner[0] + (inner[1] - inner[0]) * (i + 1) as f64 / bays as f64;
        m.block(
            v3(x, low - 0.12, front - walk),
            v3(x2, low, front + 0.12),
            0.01,
            Stuff::Timber,
        );
    }
    m.bears = false;
    railing(
        &mut m,
        v3(inner[0], low, front + 0.04),
        v3(inner[1], low, front + 0.04),
        1.0,
    );
    facts.seats = seat_tiers(&mut m, &tiers, inner, low, front - walk)?;
    // the second row of cabins backs onto the first, below the tiers
    cabins(&mut m, inner, 0.0, front - 4.2, 2.3, per_row);
    let top = low + tiers.rise * s.rows as f64;
    let back = front - walk - tiers.going * (s.rows as f64 - 1.0);
    m.bears = true;
    for i in 0..bays {
        let x = -h + 0.1 + (len - 0.2) * i as f64 / bays as f64;
        let x2 = -h + 0.1 + (len - 0.2) * (i + 1) as f64 / bays as f64;
        m.block(
            v3(x, top - 0.22, z0 - 0.1),
            v3(x2, top - 0.02, back - 0.5),
            0.01,
            Stuff::Timber,
        );
        // upper gallery on brackets
        m.block(
            v3(x, top + 2.75, z0 - 0.1),
            v3(x2, top + 2.95, z0 + 1.9),
            0.01,
            Stuff::Timber,
        );
    }
    m.bears = false;
    m.storeys.push(storey(len, [z0, back], top - 0.02, 2.75));
    cabins(
        &mut m,
        [-h + 1.0, h - 1.0],
        top - 0.02,
        z0 + 0.05,
        2.5,
        per_row,
    );
    cabins(
        &mut m,
        [-h + 1.0, h - 1.0],
        top + 2.95,
        z0 + 0.05,
        2.4,
        s.dressing_rooms - 3 * per_row,
    );
    railing(
        &mut m,
        v3(-h + 0.2, top + 2.95, z0 + 1.85),
        v3(h - 0.2, top + 2.95, z0 + 1.85),
        0.95,
    );
    // ends of the stands, and the wide stairs down from the entrance at the near end
    for (x, s_) in [(inner[0], -1.0), (inner[1], 1.0)] {
        let mut o = vec![v2(back, 0.0), v2(front + 0.1, 0.0), v2(front + 0.1, low)];
        for r in 0..=s.rows {
            let z = front - walk - tiers.going * r as f64;
            let y = low + tiers.rise * r as f64;
            o.push(v2(z.max(back), y));
            if r < s.rows && z > back {
                o.push(v2(z, y + tiers.rise));
            }
        }
        o.dedup_by(|a, b| a.distance(*b) < 1e-6);
        let g = part_one(&mut m, two_faced(&o, 0.05), Stuff::PaintedWood);
        put(&mut m, g, v3(x + s_ * 0.06, 0.0, 0.0), section_turn());
    }
    let sw = (back - z0 - 1.0).min(4.4);
    flight(
        &mut m,
        v3(inner[1] + 1.0, 0.0, z0 + 1.0),
        0.0,
        sw,
        h - inner[1] - 2.2,
        top - 0.02,
    );

    // ---- galleries along the ocean and the ends ----
    let gy = 5.12;
    m.bears = true;
    let cols = part(
        &mut m,
        (0..3)
            .map(|l| PieceLod {
                mesh: iron_column(gy - 0.42, 0.095, l),
                min_px: [160.0, 50.0, 0.0][l as usize],
            })
            .collect(),
        Stuff::CastIron,
    );
    let brace = part(
        &mut m,
        (0..3)
            .map(|l| PieceLod {
                mesh: spandrel(1.5, 1.1, 0.09, l),
                min_px: [110.0, 30.0, 0.0][l as usize],
            })
            .collect(),
        Stuff::CastIron,
    );
    let gz = z3 - 5.2;
    for i in 0..bays {
        let x = -h + hall.bay * i as f64;
        m.block(
            v3(x + 0.01, gy - 0.16, gz),
            v3(x + hall.bay - 0.01, gy, z3 - 0.2),
            0.01,
            Stuff::Timber,
        );
        m.block(
            v3(x, gy - 0.42, gz + 0.02),
            v3(x + hall.bay, gy - 0.16, gz + 0.2),
            0.02,
            Stuff::PaintedWood,
        );
        put(
            &mut m,
            cols,
            v3(x + hall.bay * 0.5, 0.0, gz + 0.11),
            DMat3::IDENTITY,
        );
        for (dx, yaw) in [(0.09, 0.0), (-0.09, PI)] {
            put(
                &mut m,
                brace,
                v3(x + hall.bay * 0.5 + dx, gy - 0.44, gz + 0.11),
                DMat3::from_rotation_y(yaw),
            );
        }
    }
    let ez = back;
    for e in [-1.0, 1.0] {
        let (a, b) = (e * (h - 0.1), e * (h - 5.6));
        let n = 9;
        for i in 0..n {
            let (p, q) = (
                ez + (gz - ez) * f64::from(i) / f64::from(n),
                ez + (gz - ez) * f64::from(i + 1) / f64::from(n),
            );
            m.block(
                v3(a.min(b), gy - 0.16, p),
                v3(a.max(b), gy, q),
                0.01,
                Stuff::Timber,
            );
            let c = e * (h - 5.45);
            m.block(
                v3(c - 0.09, gy - 0.42, p),
                v3(c + 0.09, gy - 0.16, q),
                0.02,
                Stuff::PaintedWood,
            );
            put(&mut m, cols, v3(c, 0.0, (p + q) * 0.5), DMat3::IDENTITY);
            for (dz, yaw) in [(0.09, -PI * 0.5), (-0.09, PI * 0.5)] {
                put(
                    &mut m,
                    brace,
                    v3(c, gy - 0.44, (p + q) * 0.5 + dz),
                    DMat3::from_rotation_y(yaw),
                );
            }
        }
    }
    m.bears = false;
    railing(
        &mut m,
        v3(-h + 5.6, gy, gz + 0.06),
        v3(h - 5.6, gy, gz + 0.06),
        1.0,
    );
    for e in [-1.0, 1.0] {
        let x = e * (h - 5.55);
        railing(&mut m, v3(x, gy, front + 0.3), v3(x, gy, gz), 1.0);
    }
    m.storeys.push(storey(len, [gz, z3], gy, 5.8));

    // ---- things to do: slides, rings, springboard, bunting, palms ----
    let main = facts.pools[0];
    for i in 0..s.slides {
        let t = (i as f64 + 0.5) / s.slides as f64;
        let x = main.x[0] + 28.0 + (main.x[1] - main.x[0] - 34.0) * t;
        let high = 3.4 + 1.5 * ((i * 2) % 3) as f64 * 0.5;
        // they stand between the main pool and the tanks and fall towards the main pool
        slide(
            &mut m,
            v3(x, 0.0, main.z[1] + 1.1),
            PI * 0.5,
            high,
            5.2 + high * 0.5,
        );
    }
    let rope_top = 10.6;
    let ring = {
        let p: Vec<DVec3> = (0..=16)
            .map(|i| {
                let a = TAU * f64::from(i) / 16.0;
                v3(0.11 * a.cos(), 0.11 * a.sin(), 0.0)
            })
            .collect();
        let mut r = tube(&p, 0.011, 6);
        join(
            &mut r,
            &tube(
                &[v3(0.0, 0.11, 0.0), v3(0.0, rope_top - 2.3, 0.0)],
                0.011,
                5,
            ),
        );
        part_one(&mut m, r, Stuff::CastIron)
    };
    let zc = main.z[0] + 3.4;
    let span = main.x[1] - main.x[0] - 16.0;
    if s.rings > 0 {
        let line = part_one(
            &mut m,
            bar(
                Rolled::Joist(0.10, 0.18, 0.012),
                v3(0.0, 0.0, 0.0),
                v3(span, 0.0, 0.0),
                DVec3::Y,
            ),
            Stuff::WroughtIron,
        );
        put(
            &mut m,
            line,
            v3(main.x[0] + 8.0, rope_top + 0.09, zc),
            DMat3::IDENTITY,
        );
        // hung from the ribs over them
        let rib = hall.aisles[1].line.points(w1, 48);
        let reach = zc - (za + zb) * 0.5;
        let hold = rib
            .windows(2)
            .find(|p| p[0].x <= reach && reach <= p[1].x)
            .map_or(4.5 + 9.5 * k, |p| p[0].y.max(p[1].y))
            + hall.aisles[1].spring;
        let rods = (span / hall.bay) as usize;
        for i in 0..=rods {
            let x = ((main.x[0] + 8.0 + span * i as f64 / rods as f64 + h) / hall.bay).round()
                * hall.bay
                - h;
            if x < main.x[0] + 8.0 || x > main.x[1] - 8.0 {
                continue;
            }
            m.once(
                tube(
                    &[
                        v3(x, rope_top + 0.18, zc),
                        v3(x, hold, zc),
                    ],
                    0.02,
                    6,
                ),
                Stuff::WroughtIron,
            );
        }
        for i in 0..s.rings {
            let x = main.x[0] + 8.0 + span * (i as f64 + 0.5) / s.rings as f64;
            put(&mut m, ring, v3(x, 2.3, zc), DMat3::IDENTITY);
        }
    }
    // springboard
    let bx = main.x[1];
    let bz = (main.z[0] + main.z[1]) * 0.5;
    m.block(
        v3(bx + 0.4, 0.03, bz - 0.4),
        v3(bx + 0.8, 0.75, bz + 0.4),
        0.02,
        Stuff::PaintedWood,
    );
    m.block(
        v3(bx - 2.0, 0.75, bz - 0.26),
        v3(bx + 2.6, 0.80, bz + 0.26),
        0.01,
        Stuff::Timber,
    );
    m.block(
        v3(bx + 2.2, 0.03, bz - 0.4),
        v3(bx + 2.6, 0.75, bz + 0.4),
        0.02,
        Stuff::PaintedWood,
    );
    for i in (1..bays - 1).step_by(3) {
        let x = -h + hall.bay * (i as f64 + 0.5);
        bunting(
            &mut m,
            v3(x, 14.2, (za + zb) * 0.5),
            w1 * 0.5,
            i as u32,
        );
    }
    let mut spots = vec![];
    let step = hall.bay * 2.0;
    let mut x = -h + hall.bay * 1.5;
    while x < h - 8.0 {
        spots.push((v3(x, 0.0, za + 1.2), 1.15));
        spots.push((v3(x + hall.bay, 0.0, gz - 0.9), 1.0));
        x += step;
    }
    palms(&mut m, &spots);
    if s.portal {
        portal(&mut m, v3(h * 0.52, 26.0, z0 - 31.0), -0.12);
    }
    let glass = facts.hall.glass_area + f.glass_area;
    facts.hall = HallFacts {
        glass_area: glass,
        ..f
    };
    if m.pieces.len() > MAX_HALL_PIECES {
        return Err(IronError::TooMany(m.pieces.len(), MAX_HALL_PIECES));
    }
    Ok((m, facts))
}

/// Boarded wall across an aisle's end at `x = e * at`, with round-headed windows. Returns glass.
fn end_wall(m: &mut BuildingModel, e: f64, at: f64, z: [f64; 2], top: f64) -> f64 {
    use crate::building_openings::{OpeningHead, opening_outline};
    let w = z[1] - z[0];
    let n = (w / 4.4).round().max(1.0) as usize;
    let p = w / n as f64;
    let (ww, y0, wh) = (p * 0.56, 6.1, (top - 7.6).min(6.4));
    let hole = opening_outline(p * 0.5, y0, ww, wh, OpeningHead::Round, 20);
    // the wall is a comb of upright boards cut round the window: left, right, below, above
    let mut panel = soft_box(
        v3(0.0, 0.0, -0.09),
        v3(p * 0.5 - ww * 0.5, top, 0.09),
        0.004,
    );
    join(
        &mut panel,
        &soft_box(v3(p * 0.5 + ww * 0.5, 0.0, -0.09), v3(p, top, 0.09), 0.004),
    );
    join(
        &mut panel,
        &soft_box(
            v3(p * 0.5 - ww * 0.5, 0.0, -0.09),
            v3(p * 0.5 + ww * 0.5, y0, 0.09),
            0.004,
        ),
    );
    let spring = y0 + wh - ww * 0.5;
    let mut above = vec![
        v2(p * 0.5 + ww * 0.5, spring),
        v2(p * 0.5 + ww * 0.5, top),
        v2(p * 0.5 - ww * 0.5, top),
        v2(p * 0.5 - ww * 0.5, spring),
    ];
    above.extend(
        hole.iter()
            .filter(|q| q.y > spring + 1e-6)
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev(),
    );
    join(&mut panel, &two_faced(&above, 0.09));
    let panel = part_one(m, panel, Stuff::PaintedWood);
    // mouldings on both faces, laid dado and cornice
    let mut trim = crate::building_pieces::PieceMesh::default();
    for s in [-1.0, 1.0] {
        let ring: Vec<DVec3> = hole.iter().map(|q| q.extend(s * 0.09)).collect();
        join(
            &mut trim,
            &sweep(&Rolled::Flat(0.18, 0.10).outline(), &ring, DVec3::Z, true),
        );
        for (y, h, d) in [
            (0.0, 0.3, 0.05),
            (1.1, 0.10, 0.06),
            (5.0, 0.22, 0.10),
            (top - 0.35, 0.35, 0.12),
        ] {
            join(
                &mut trim,
                &soft_box(
                    v3(0.0, y, (s * 0.07f64).min(s * (0.09 + d))),
                    v3(p, y + h, (s * 0.07f64).max(s * (0.09 + d))),
                    0.015,
                ),
            );
        }
        // boards
        let k = (p / 0.42).round() as usize;
        for i in 0..k {
            let x = p * i as f64 / k as f64;
            join(
                &mut trim,
                &soft_box(
                    v3(x - 0.025, 0.3, (s * 0.07f64).min(s * 0.11)),
                    v3(x + 0.025, 5.0, (s * 0.07f64).max(s * 0.11)),
                    0.004,
                ),
            );
        }
    }
    let trim = part_one(m, trim, Stuff::PaintedWood);
    let mut bars = crate::building_pieces::PieceMesh::default();
    for i in 1..3 {
        let x = p * 0.5 - ww * 0.5 + ww * f64::from(i) / 3.0;
        join(
            &mut bars,
            &bar(
                Rolled::Flat(0.05, 0.05),
                v3(x, y0, 0.0),
                v3(x, y0 + wh - 0.1 * ww, 0.0),
                DVec3::Z,
            ),
        );
    }
    let rows = (wh / 1.1).round() as usize;
    for i in 1..rows {
        let y = y0 + (wh - ww * 0.5) * i as f64 / (rows - 1).max(1) as f64;
        join(
            &mut bars,
            &bar(
                Rolled::Flat(0.05, 0.05),
                v3(p * 0.5 - ww * 0.5, y, 0.0),
                v3(p * 0.5 + ww * 0.5, y, 0.0),
                DVec3::Z,
            ),
        );
    }
    let bars = part_one(m, bars, Stuff::PaintedWood);
    let glass = part_one(m, two_faced(&hole, 0.004), Stuff::Glass);
    let turn = section_turn();
    for i in 0..n {
        let o = v3(e * at, 0.0, z[0] + p * i as f64);
        m.bears = true;
        put(m, panel, o, turn);
        m.bears = false;
        put(m, trim, o, turn);
        put(m, bars, o, turn);
        put(m, glass, o, turn);
    }
    n as f64 * (ww * (wh - ww * 0.5) + PI * ww * ww / 8.0)
}

// ---------------------------------------------------------------------------------------------
// The exposition hall
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct FairSpec {
    /// 1,687 ft by 787 ft over all.
    pub length: f64,
    pub width: f64,
    /// Clear span of the great arches: 375 ft in one source.
    pub span: f64,
    pub bay: f64,
    /// Bays built, from the middle; all of them when larger than the hall.
    pub shown: usize,
}

impl Default for FairSpec {
    fn default() -> Self {
        Self {
            length: 1687.0 * FT,
            width: 787.0 * FT,
            span: 375.0 * FT,
            bay: 50.0 * FT,
            shown: usize::MAX,
        }
    }
}

/// The exposition hall: great nave on three-hinged arches, a two-storey gallery on lattice
/// girders round it, white arcaded outer walls.
pub fn exposition_hall(s: &FairSpec) -> Result<(BuildingModel, HallFacts), IronError> {
    size("length", s.length)?;
    size("width", s.width)?;
    size("span", s.span)?;
    within("length", s.length, 60.0, 1000.0)?;
    within("span", s.span, 30.0, 180.0)?;
    within("bay", s.bay, 6.0, 30.0)?;
    within("width", s.width, s.span + 20.0, s.span * 4.0)?;
    let all = (s.length / s.bay).round().max(2.0) as usize;
    let bays = all.min(s.shown).max(2);
    let mut m = BuildingModel::default();
    // 206 ft to the crown for a 375 ft span
    let rise = s.span * 0.55;
    let hall = HallSpec {
        bay: s.length / all as f64,
        bays,
        aisles: vec![Aisle {
            span: s.span,
            spring: 0.2,
            line: RoofLine::ThreeHinged { rise },
            fields: 36,
            depth: [s.span * 0.036, s.span * 0.018],
            chord: s.span * 0.0055,
            glazed: [7, 29],
            open: 4,
            lantern: [s.span * 0.09, s.span * 0.03],
            screens: true,
        }],
        glazing: Glazing {
            pane: v2(2.6, 3.6),
            thickness: 0.010,
            lap: 0.08,
            tilt: 0.008,
        },
        column: 0.0,
        girder: 2.0,
    };
    let f = lay_hall(&mut m, &hall)?;
    let (len, h) = (f.length, f.length * 0.5);
    m.storeys
        .push(storey(len, [-s.width * 0.5, s.width * 0.5], 0.0, 20.0));
    // hinge pins and their shoes
    let r = hall.aisles[0].chord;
    let shoe = part_one(
        &mut m,
        soft_box(
            v3(-r * 2.2, 0.0, -r * 1.8),
            v3(r * 2.2, r * 1.2, r * 1.8),
            0.03,
        ),
        Stuff::Granite,
    );
    let pin = part_one(
        &mut m,
        tube(
            &[v3(-r * 0.9, 0.0, 0.0), v3(r * 0.9, 0.0, 0.0)],
            r * 0.45,
            20,
        ),
        Stuff::Steel,
    );
    for i in 0..=bays {
        let x = -h + hall.bay * i as f64;
        for e in [-1.0, 1.0] {
            m.bears = true;
            put(
                &mut m,
                shoe,
                v3(x, -r * 1.2, e * (s.span * 0.5 - r)),
                DMat3::IDENTITY,
            );
            put(
                &mut m,
                pin,
                v3(x, r * 0.3, e * (s.span * 0.5 - r)),
                DMat3::IDENTITY,
            );
        }
        m.bears = false;
    }
    // upright glass between the gallery roofs and the skin of the nave
    let a = &hall.aisles[0];
    let edge = a.line.points(a.span, a.fields)[a.open];
    let mut clerestory = 0.0;
    if edge.y > 18.5 {
        let mut cache = GlazeCache::default();
        for i in 0..bays {
            let x = -h + hall.bay * i as f64;
            for e in [-1.0, 1.0] {
                let z = -e * edge.x;
                let seed = 40_000 + i as u32;
                clerestory += glaze(
                    &mut m,
                    &hall.glazing,
                    v2(z, 18.02),
                    v2(z, edge.y),
                    [x, x + hall.bay],
                    seed,
                    &mut cache,
                );
            }
        }
    }
    // side galleries: floors, columns, girders and railings facing the nave
    let side = (s.width - s.span) * 0.5;
    let col = part(
        &mut m,
        (0..3)
            .map(|l| PieceLod {
                mesh: iron_column(9.0 - 1.4, 0.26, l),
                min_px: [160.0, 50.0, 0.0][l as usize],
            })
            .collect(),
        Stuff::CastIron,
    );
    let gird = part(
        &mut m,
        (0..3)
            .map(|l| PieceLod {
                mesh: lattice_girder(hall.bay, 1.2, 0.22, l),
                min_px: [300.0, 80.0, 0.0][l as usize],
            })
            .collect(),
        Stuff::WroughtIron,
    );
    let sp = part(
        &mut m,
        (0..3)
            .map(|l| PieceLod {
                mesh: spandrel(3.0, 2.4, 0.16, l),
                min_px: [140.0, 40.0, 0.0][l as usize],
            })
            .collect(),
        Stuff::CastIron,
    );
    let rows = (side / 12.0).round().max(1.0) as usize;
    let arch = arcade(&mut m, hall.bay);
    for e in [-1.0, 1.0] {
        let z = |k: f64| e * (s.span * 0.5 + 3.0 + (side - 3.0) * k);
        for lvl in 0..2 {
            let y = 9.0 * f64::from(lvl);
            for i in 0..bays {
                let x = -h + hall.bay * i as f64;
                m.bears = true;
                for j in 0..rows {
                    let zz = z(j as f64 / rows as f64);
                    put(&mut m, col, v3(x, y, zz), DMat3::IDENTITY);
                    put(&mut m, gird, v3(x, y + 9.0 - 0.2, zz), DMat3::IDENTITY);
                    if j == 0 {
                        put(&mut m, sp, v3(x + 0.22, y + 7.42, zz), DMat3::IDENTITY);
                        put(
                            &mut m,
                            sp,
                            v3(x + hall.bay - 0.22, y + 7.42, zz),
                            DMat3::from_rotation_y(PI),
                        );
                    }
                    let (a, b) = (zz, z((j + 1) as f64 / rows as f64));
                    m.block(
                        v3(x, y + 8.8, a.min(b)),
                        v3(x + hall.bay, y + 9.0, a.max(b)),
                        0.01,
                        if lvl == 0 {
                            Stuff::Timber
                        } else {
                            Stuff::PaintedWood
                        },
                    );
                }
                m.bears = false;
            }
            if lvl == 0 {
                railing(&mut m, v3(-h, 9.0, z(0.0)), v3(h, 9.0, z(0.0)), 1.1);
            }
        }
        for i in 0..bays {
            let x = -h + hall.bay * i as f64;
            let t = DMat3::from_rotation_y(if e > 0.0 { 0.0 } else { PI });
            let o = v3(
                if e > 0.0 { x } else { x + hall.bay },
                0.0,
                e * s.width * 0.5,
            );
            m.bears = true;
            for p in &arch {
                put(&mut m, *p, o, t);
            }
            m.bears = false;
        }
        m.storeys.push(storey(
            len,
            if e < 0.0 {
                [-s.width * 0.5, z(0.0)]
            } else {
                [z(0.0), s.width * 0.5]
            },
            9.0,
            9.0,
        ));
    }
    // floor boards in fields
    m.bears = true;
    let across = (s.width / 9.0).round() as usize;
    for i in 0..bays * 2 {
        for j in 0..across {
            let x = -h + hall.bay * 0.5 * i as f64;
            let w = s.width / across as f64;
            let z = -s.width * 0.5 + w * j as f64;
            m.block(
                v3(x + 0.002, -0.30, z + 0.002),
                v3(x + hall.bay * 0.5 - 0.002, 0.0, z + w - 0.002),
                0.006,
                Stuff::Timber,
            );
        }
    }
    m.bears = false;
    let hinge = f.top;
    if m.pieces.len() > MAX_HALL_PIECES {
        return Err(IronError::TooMany(m.pieces.len(), MAX_HALL_PIECES));
    }
    Ok((
        m,
        HallFacts {
            width: s.width,
            top: hinge,
            glass_area: f.glass_area + clerestory,
            ..f
        },
    ))
}

/// One bay of the white outer wall: plinth, two piers with bases and caps, a round arch of wedge
/// stones between them, parapet and cornice. Drawn from x = 0 to `bay`, face at z = 0.
fn arcade(m: &mut BuildingModel, bay: f64) -> Vec<Part> {
    let (h, pier) = (18.0, bay * 0.16);
    let r = bay * 0.5 - pier;
    let spring = 7.2;
    let mut parts = vec![];
    let mut body = soft_box(v3(0.0, 0.0, -1.2), v3(pier, spring, 0.0), 0.03);
    join(
        &mut body,
        &soft_box(v3(bay - pier, 0.0, -1.2), v3(bay, spring, 0.0), 0.03),
    );
    for x in [0.0, bay - pier] {
        for (y, t, o) in [(0.0, 0.9, 0.18), (spring - 0.45, 0.45, 0.14)] {
            join(
                &mut body,
                &soft_box(v3(x, y, -1.2 - o), v3(x + pier, y + t, o), 0.05),
            );
        }
    }
    parts.push(part_one(m, body, Stuff::Stucco));
    let mut top = vec![
        v2(bay, spring),
        v2(bay, h),
        v2(0.0, h),
        v2(0.0, spring),
        v2(pier, spring),
    ];
    let n = 28;
    top.extend((1..n).map(|i| {
        let a = PI * (1.0 - f64::from(i) / f64::from(n));
        v2(bay * 0.5 + r * a.cos(), spring + r * a.sin())
    }));
    top.push(v2(bay - pier, spring));
    parts.push(part_one(m, two_faced(&top, 0.55), Stuff::Stucco));
    let arc: Vec<DVec3> = (0..=n)
        .map(|i| {
            let a = PI * (1.0 - f64::from(i) / f64::from(n));
            v3(
                bay * 0.5 + (r + 0.35) * a.cos(),
                spring + (r + 0.35) * a.sin(),
                0.55,
            )
        })
        .collect();
    parts.push(part_one(
        m,
        sweep(&Rolled::Flat(0.7, 0.3).outline(), &arc, DVec3::Z, false),
        Stuff::Stucco,
    ));
    parts.push(part_one(
        m,
        sweep(
            &cornice_profile(1.4, 1.9),
            &[v3(0.0, h - 1.0, 0.5), v3(bay, h - 1.0, 0.5)],
            DVec3::Y,
            false,
        ),
        Stuff::Stucco,
    ));
    parts.push(part_one(
        m,
        soft_box(v3(0.0, h, -0.5), v3(bay, h + 2.0, 0.5), 0.03),
        Stuff::Stucco,
    ));
    parts
}

/// All contacts whose two pieces' boxes are further apart than `gap`.
pub fn loose_contacts(m: &BuildingModel, gap: f64) -> Vec<Contact> {
    let b = m.boxes();
    let far = |i: u32, p: DVec3| {
        let b = &b[i as usize];
        let d = p - b.center;
        (0..3)
            .map(|k| (d.dot(b.axes[k]).abs() - b.half[k]).max(0.0))
            .fold(0.0, f64::max)
    };
    m.contacts
        .iter()
        .filter(|c| far(c.a, c.point) > gap || far(c.b, c.point) > gap)
        .copied()
        .collect()
}
