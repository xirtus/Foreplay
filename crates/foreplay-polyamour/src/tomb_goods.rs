// SPDX-License-Identifier: MPL-2.0
//! Grave goods for the invented tombs of the adventure (`foreplay-polyamour::tomb_goods`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The dog of the necropolis on his shrine, a golden coffin, a river boat, chests, vessels, the
//! pillar of Osiris, and the caskets in which the lost builders sleep. Everything is made of real
//! pieces that stand on something. Our own designs after common Egyptian forms; no find is copied.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{lathe, soft_box, tube};
use crate::giza_carve::chunk;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Tint of things that are not walls; dark granite shows black with it.
pub const THING: f32 = 7.0;
const BLACK: f32 = 2.0;
/// Tint of what gives light.
const LIGHT: f32 = 8.0;

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

// ---- soft shapes, as distances ----
fn egg(p: DVec3, c: DVec3, r: DVec3) -> f64 {
    let q = (p - c) / r;
    (q.length() - 1.0) * r.min_element()
}
fn limb(p: DVec3, a: DVec3, b: DVec3, ra: f64, rb: f64) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
    (p - a - d * t).length() - (ra + (rb - ra) * t)
}
fn melt(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Puts meshes that belong together at a place, turned about the vertical and tilted first.
struct Set<'a> {
    m: &'a mut BuildingModel,
    at: DVec3,
    turn: DMat3,
}

impl Set<'_> {
    fn put(&mut self, mesh: Option<PieceMesh>, stuff: Stuff, tint: f32, bears: bool) {
        let Some(mesh) = mesh else { return };
        (self.m.tint, self.m.bears) = (tint, bears);
        let s = self.m.shape(mesh, stuff);
        self.m.place(s, self.at, self.turn, DVec3::ONE);
    }
    fn cube(&mut self, lo: DVec3, hi: DVec3, bevel: f64, stuff: Stuff, tint: f32) {
        self.put(Some(soft_box(lo, hi, bevel)), stuff, tint, true);
    }
    fn spun(&mut self, profile: &[[f64; 2]], at: DVec3, k: f64, stuff: Stuff) {
        let p: Vec<DVec2> = profile.iter().map(|p| DVec2::from(*p) * k).collect();
        self.put(Some(lathe(&p, at, 48)), stuff, THING, true);
    }
    fn wire(&mut self, path: &[DVec3], r: f64, stuff: Stuff, tint: f32) {
        self.put(Some(tube(path, r, 10)), stuff, tint, false);
    }
}

// ---- the sleepers ----
/// Half width and half depth of a casket at heights from its feet to the end of the long skull.
const BODY: [[f64; 3]; 15] = [
    [0.00, 0.205, 0.235],
    [0.10, 0.205, 0.240],
    [0.22, 0.185, 0.170],
    [0.48, 0.210, 0.170],
    [0.75, 0.235, 0.185],
    [1.02, 0.275, 0.205],
    [1.22, 0.275, 0.205],
    [1.42, 0.315, 0.215],
    [1.56, 0.310, 0.205],
    [1.65, 0.235, 0.175],
    [1.72, 0.135, 0.135],
    [1.82, 0.130, 0.150],
    [1.96, 0.150, 0.180],
    [2.12, 0.120, 0.165],
    [2.26, 0.040, 0.060],
];

fn girth(y: f64) -> [f64; 2] {
    let i = BODY
        .iter()
        .rposition(|r| r[0] <= y)
        .unwrap_or(0)
        .min(BODY.len() - 2);
    let (a, b) = (BODY[i], BODY[i + 1]);
    let t = ((y - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    let t = t * t * (3.0 - 2.0 * t);
    [a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// The front of a casket at a height and a share of its width.
fn skin_at(y: f64, s: f64) -> DVec3 {
    let [w, d] = girth(y);
    v(w * s, y, d * (1.0 - s * s).max(0.0).sqrt())
}

/// A casket in the shape of one of the builders, standing, face to +Z, 2.26 m high.
fn sleeper(p: DVec3) -> f64 {
    let y = p.y.clamp(0.0, 2.26);
    let [w, d] = girth(y);
    let mut f = (DVec2::new(p.x / w, p.z / d).length() - 1.0) * w.min(d);
    // the wrappings, in bands, and rings round the skull
    let row = if y < 1.18 { 0.105 } else { 0.052 };
    if y < 1.18 || (1.50..1.655).contains(&y) || (1.955..2.01).contains(&y) {
        let t = (y / row).fract() - 0.5;
        f += 0.007 * (1.0 - (t.abs() * 9.0).min(1.0));
    }
    // arms crossed on the chest, hands to the shoulders
    for s in [-1.0, 1.0] {
        let lift = if s > 0.0 { 0.020 } else { 0.0 };
        f = melt(
            f,
            limb(
                p,
                v(s * 0.262, 1.25, 0.085),
                v(-s * 0.085, 1.425, 0.172 + lift),
                0.062,
                0.044,
            ),
            0.030,
        );
        f = melt(
            f,
            egg(
                p,
                v(-s * 0.150, 1.458, 0.176 + lift),
                v(0.062, 0.036, 0.026),
            ),
            0.020,
        );
    }
    // the face: brow, narrow nose, small mouth, chin
    f = melt(
        f,
        egg(p, v(0.0, 1.825, 0.085), v(0.095, 0.125, 0.085)),
        0.03,
    );
    f = melt(
        f,
        limb(p, v(0.0, 1.875, 0.165), v(0.0, 1.805, 0.182), 0.010, 0.016),
        0.02,
    );
    f = melt(
        f,
        limb(
            p,
            v(-0.024, 1.763, 0.160),
            v(0.024, 1.763, 0.160),
            0.008,
            0.008,
        ),
        0.008,
    );
    for s in [-1.0, 1.0] {
        // the great slanting eyes lie in hollows
        f = -melt(
            -f,
            egg(
                DMat3::from_rotation_z(-s * 0.45) * (p - v(s * 0.050, 1.872, 0.165)),
                DVec3::ZERO,
                v(0.044, 0.020, 0.020),
            ),
            0.010,
        );
    }
    f.max(-p.y).max(p.y - 2.262)
}

/// A builder asleep in a casket of gold that leans on a slab of dark stone, with lines of light. It
/// stands on height 0 at `at`, its back to -Z before `turn`, and is 1 m wide. An `open` one is
/// empty and its lid leans beside it.
pub fn casket(m: &mut BuildingModel, at: DVec3, turn: f64, open: bool) {
    let mut s = Set {
        m,
        at,
        turn: DMat3::from_rotation_y(turn),
    };
    s.cube(
        v(-0.52, 0.0, -0.36),
        v(0.52, 2.52, -0.255),
        0.012,
        Stuff::Granite,
        BLACK,
    );
    s.cube(
        v(-0.40, 0.0, -0.255),
        v(0.40, 0.10, 0.27),
        0.012,
        Stuff::Granite,
        BLACK,
    );
    for x in [-0.505, 0.455] {
        s.cube(
            v(x, 0.0, -0.255),
            v(x + 0.05, 2.52, -0.215),
            0.006,
            Stuff::Gilt,
            THING,
        );
    }
    s.cube(
        v(-0.505, 2.52, -0.36),
        v(0.505, 2.58, -0.215),
        0.008,
        Stuff::Gilt,
        THING,
    );
    for x in [-0.415, 0.415] {
        s.wire(
            &[v(x, 0.12, -0.252), v(x, 1.2, -0.252), v(x, 2.44, -0.252)],
            0.011,
            Stuff::Glass,
            LIGHT,
        );
    }
    s.at = at + DVec3::Y * 0.10;
    let (lo, hi) = (v(-0.40, 0.0, -0.254), v(0.40, 2.28, 0.32));
    if !open {
        s.put(chunk(&sleeper, lo, hi, 0.0075), Stuff::Gilt, THING, true);
        lights(&mut s);
        return;
    }
    // the hollow of the one who has left
    let hollow = |p: DVec3| {
        sleeper(p)
            .max(-(sleeper(v(p.x, p.y.clamp(0.05, 2.2), p.z)) + 0.035))
            .max(p.y - 2.27)
    };
    s.put(
        chunk(&|p| hollow(p).max(p.z - 0.02), lo, hi, 0.0075),
        Stuff::Gilt,
        THING,
        true,
    );
    s.wire(
        &[
            v(0.0, 0.10, -0.140),
            v(0.0, 1.0, -0.166),
            v(0.0, 1.5, -0.166),
        ],
        0.012,
        Stuff::Glass,
        LIGHT,
    );
    // its lid stands beside it, a little turned
    s.at = at + s.turn * v(0.93, 0.0, 0.02);
    s.turn = DMat3::from_rotation_y(turn - 0.5) * DMat3::from_rotation_x(-0.10);
    s.put(
        chunk(&|p| hollow(p).max(0.02 - p.z), lo, hi, 0.0075),
        Stuff::Gilt,
        THING,
        true,
    );
    lights(&mut s);
}

/// The lines and eyes of a casket.
fn lights(s: &mut Set<'_>) {
    let line = |a: f64, b: f64, u: f64| -> Vec<DVec3> {
        (0..=16)
            .map(|i| a + (b - a) * f64::from(i) / 16.0)
            .map(|y| skin_at(y, u) + DVec3::Z * 0.002)
            .collect()
    };
    s.wire(&line(0.16, 1.12, 0.0), 0.0065, Stuff::Glass, LIGHT);
    for u in [-0.62, 0.62] {
        s.wire(&line(0.30, 1.05, u), 0.0045, Stuff::Glass, LIGHT);
    }
    let c = skin_at(1.17, 0.0);
    let six: Vec<DVec3> = (0..=6)
        .map(|i| f64::from(i) / 6.0 * TAU)
        .map(|a| c + v(0.055 * a.cos(), 0.055 * a.sin(), 0.006))
        .collect();
    s.wire(&six, 0.007, Stuff::Glass, LIGHT);
    for side in [-1.0, 1.0] {
        let turn = DMat3::from_rotation_z(-side * 0.45);
        let c = v(side * 0.050, 1.872, 0.146);
        s.put(
            chunk(
                &|p| egg(turn * (p - c), DVec3::ZERO, v(0.038, 0.0145, 0.013)),
                c - DVec3::splat(0.05),
                c + DVec3::splat(0.05),
                0.004,
            ),
            Stuff::Glass,
            LIGHT,
            false,
        );
    }
}

// ---- the king's things ----
fn dog(p: DVec3) -> f64 {
    let mut f = melt(
        egg(p, v(-0.02, 0.165, 0.0), v(0.44, 0.115, 0.105)),
        egg(p, v(0.27, 0.215, 0.0), v(0.17, 0.185, 0.105)),
        0.10,
    );
    f = melt(
        f,
        limb(p, v(0.31, 0.30, 0.0), v(0.42, 0.55, 0.0), 0.095, 0.062),
        0.09,
    );
    f = melt(
        f,
        egg(p, v(0.465, 0.605, 0.0), v(0.105, 0.070, 0.062)),
        0.04,
    );
    f = melt(
        f,
        limb(p, v(0.52, 0.590, 0.0), v(0.715, 0.545, 0.0), 0.044, 0.023),
        0.04,
    );
    for s in [-1.0, 1.0] {
        f = melt(
            f,
            egg(
                DMat3::from_rotation_z(0.12) * (p - v(0.405, 0.735, s * 0.048)),
                DVec3::ZERO,
                v(0.036, 0.125, 0.018),
            ),
            0.018,
        );
        f = melt(
            f,
            limb(
                p,
                v(0.28, 0.12, s * 0.085),
                v(0.40, 0.040, s * 0.085),
                0.060,
                0.038,
            ),
            0.04,
        );
        f = melt(
            f,
            limb(
                p,
                v(0.40, 0.040, s * 0.085),
                v(0.80, 0.034, s * 0.085),
                0.038,
                0.034,
            ),
            0.02,
        );
        f = melt(
            f,
            egg(p, v(-0.30, 0.135, s * 0.088), v(0.175, 0.130, 0.062)),
            0.04,
        );
        f = melt(
            f,
            limb(
                p,
                v(-0.34, 0.036, s * 0.125),
                v(-0.02, 0.034, s * 0.125),
                0.036,
                0.032,
            ),
            0.02,
        );
    }
    f = melt(
        f,
        limb(p, v(-0.44, 0.12, 0.0), v(-0.545, 0.03, 0.0), 0.030, 0.026),
        0.03,
    );
    f.max(-p.y)
}

/// The black dog on his gilded shrine, 1.4 m long, looking to +X before `turn`.
pub fn jackal(m: &mut BuildingModel, at: DVec3, turn: f64) {
    let mut s = Set {
        m,
        at,
        turn: DMat3::from_rotation_y(turn),
    };
    s.cube(
        v(-0.72, 0.0, -0.30),
        v(0.90, 0.07, 0.30),
        0.008,
        Stuff::PaintedWood,
        31.0,
    );
    s.cube(
        v(-0.64, 0.07, -0.24),
        v(0.82, 0.56, 0.24),
        0.008,
        Stuff::Gilt,
        THING,
    );
    // panels between posts
    for z in [-1.0, 1.0] {
        for i in 0..5 {
            let x = -0.56 + 0.275 * f64::from(i);
            let (a, b) = if z > 0.0 {
                (0.24, 0.252)
            } else {
                (-0.252, -0.24)
            };
            s.cube(
                v(x, 0.13, a),
                v(x + 0.19, 0.50, b),
                0.004,
                Stuff::PaintedWood,
                30.0 + (i % 3) as f32,
            );
        }
    }
    s.cube(
        v(-0.70, 0.56, -0.29),
        v(0.88, 0.63, 0.29),
        0.022,
        Stuff::Gilt,
        THING,
    );
    s.at += s.turn * v(0.0, 0.63, 0.0);
    s.put(
        chunk(&dog, v(-0.62, 0.0, -0.20), v(0.86, 0.90, 0.20), 0.0085),
        Stuff::Granite,
        BLACK,
        true,
    );
    // collar, eyes and the insides of the ears are gold
    let ring: Vec<DVec3> = (0..=32)
        .map(|i| f64::from(i) / 32.0 * TAU)
        .map(|a| {
            v(0.362, 0.425, 0.0)
                + DMat3::from_rotation_z(-0.42) * v(0.083 * a.cos(), 0.0, 0.083 * a.sin())
        })
        .collect();
    s.wire(&ring, 0.013, Stuff::Gilt, THING);
    for z in [-1.0, 1.0] {
        let c = v(0.512, 0.628, z * 0.054);
        s.put(
            chunk(
                &|p| egg(p, c, v(0.020, 0.010, 0.010)),
                c - DVec3::splat(0.025),
                c + DVec3::splat(0.025),
                0.003,
            ),
            Stuff::Gilt,
            THING,
            false,
        );
        let c = v(0.428, 0.735, z * 0.048);
        s.put(
            chunk(
                &|p| {
                    egg(
                        DMat3::from_rotation_z(0.12) * (p - c),
                        DVec3::ZERO,
                        v(0.018, 0.090, 0.011),
                    )
                },
                c - v(0.04, 0.11, 0.03),
                c + v(0.04, 0.11, 0.03),
                0.005,
            ),
            Stuff::Gilt,
            THING,
            false,
        );
    }
}

/// The pillar of Osiris in gold and blue, 1.9 m high at `k` = 1.
pub fn djed(m: &mut BuildingModel, at: DVec3, k: f64) {
    let mut s = Set {
        m,
        at,
        turn: DMat3::IDENTITY,
    };
    s.cube(
        v(-0.24, 0.0, -0.24) * k,
        v(0.24, 0.10, 0.24) * k,
        0.01 * k,
        Stuff::Granite,
        BLACK,
    );
    s.spun(
        &[
            [0.0, 0.10],
            [0.20, 0.10],
            [0.15, 0.34],
            [0.115, 0.70],
            [0.12, 1.16],
            [0.235, 1.19],
            [0.235, 1.25],
            [0.125, 1.27],
            [0.125, 1.33],
            [0.235, 1.35],
            [0.235, 1.41],
            [0.125, 1.43],
            [0.125, 1.49],
            [0.235, 1.51],
            [0.235, 1.57],
            [0.125, 1.59],
            [0.125, 1.65],
            [0.235, 1.67],
            [0.235, 1.73],
            [0.13, 1.76],
            [0.15, 1.88],
            [0.0, 1.90],
        ],
        DVec3::ZERO,
        k,
        Stuff::Gilt,
    );
}

/// A boat for the river of the night, 2.5 m long along X, on two trestles.
pub fn boat(m: &mut BuildingModel, at: DVec3, turn: f64) {
    let mut s = Set {
        m,
        at,
        turn: DMat3::from_rotation_y(turn),
    };
    for x in [-0.55, 0.55] {
        s.cube(
            v(x - 0.05, 0.0, -0.24),
            v(x + 0.05, 0.36, 0.24),
            0.008,
            Stuff::Timber,
            THING,
        );
    }
    let keel = |x: f64| 0.36 + 0.36 * (x / 1.25).abs().powf(2.6);
    let hull = |p: DVec3| {
        let (u, k) = ((p.x / 1.27).clamp(-1.0, 1.0), keel(p.x));
        let half = 0.27 * (1.0 - u.abs().powf(2.2)).max(0.0) + 0.028;
        let deep = 0.21 * (1.0 - 0.45 * u.abs());
        let round =
            (DVec2::new(p.z / half, (p.y - k - deep) / deep).length() - 1.0) * half.min(deep);
        let inner = (DVec2::new(
            p.z / (half - 0.022).max(0.004),
            (p.y - k - deep - 0.02) / (deep - 0.01),
        )
        .length()
            - 1.0)
            * (half - 0.022).max(0.004).min(deep);
        round.max(p.y - k - deep).max(-inner).max(p.x.abs() - 1.25)
    };
    s.put(
        chunk(&hull, v(-1.27, 0.35, -0.31), v(1.27, 0.98, 0.31), 0.0095),
        Stuff::PaintedWood,
        32.0,
        true,
    );
    // stem and stern rise and end in lotus buds
    for e in [-1.0, 1.0] {
        let y = keel(1.25) + 0.10;
        let path: Vec<DVec3> = (0..=12)
            .map(|i| f64::from(i) / 12.0)
            .map(|t| {
                v(
                    e * (1.22 + 0.16 * t - 0.12 * t * t * t),
                    y + 0.50 * t * t,
                    0.0,
                )
            })
            .collect();
        s.wire(&path, 0.030, Stuff::Gilt, THING);
        s.put(
            Some(lathe(
                &[
                    DVec2::new(0.0, 0.0),
                    DVec2::new(0.03, 0.0),
                    DVec2::new(0.062, 0.07),
                    DVec2::new(0.045, 0.15),
                    DVec2::new(0.0, 0.20),
                ],
                *path.last().unwrap_or(&DVec3::ZERO) - DVec3::Y * 0.01,
                24,
            )),
            Stuff::Gilt,
            THING,
            false,
        );
    }
    // deck, cabin and its roof
    s.cube(
        v(-0.80, 0.545, -0.17),
        v(0.80, 0.565, 0.17),
        0.003,
        Stuff::Timber,
        THING,
    );
    s.cube(
        v(-0.32, 0.565, -0.15),
        v(0.26, 0.86, 0.15),
        0.006,
        Stuff::PaintedWood,
        30.0,
    );
    s.cube(
        v(-0.36, 0.86, -0.18),
        v(0.30, 0.895, 0.18),
        0.012,
        Stuff::Gilt,
        THING,
    );
    for (x, z) in [(-0.6, 0.0), (0.42, 0.0), (0.58, 0.0), (0.72, 0.0)] {
        // the crew: small wooden figures
        s.spun(
            &[
                [0.0, 0.565],
                [0.035, 0.565],
                [0.045, 0.66],
                [0.030, 0.72],
                [0.052, 0.775],
                [0.020, 0.80],
                [0.030, 0.835],
                [0.0, 0.865],
            ],
            v(x, 0.0, z),
            1.0,
            Stuff::Terracotta,
        );
    }
    for e in [-1.0, 1.0] {
        s.wire(
            &[
                v(-0.92, 0.95, e * 0.10),
                v(-1.05, 0.70, e * 0.24),
                v(-1.24, 0.36, e * 0.36),
            ],
            0.012,
            Stuff::Timber,
            THING,
        );
    }
}

/// A chest with bands of gold and a curved lid; `size` is length, height and depth.
pub fn chest(m: &mut BuildingModel, at: DVec3, turn: f64, size: DVec3, hue: f32) {
    let mut s = Set {
        m,
        at,
        turn: DMat3::from_rotation_y(turn),
    };
    let (h, low) = (size * 0.5, 0.05);
    for (x, z) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
        let c = v(x * (h.x - 0.035), 0.0, z * (h.z - 0.035));
        s.cube(
            c - v(0.03, 0.0, 0.03),
            c + v(0.03, low, 0.03),
            0.004,
            Stuff::Gilt,
            THING,
        );
    }
    let top = size.y * 0.78;
    s.cube(
        v(-h.x, low, -h.z),
        v(h.x, top, h.z),
        0.006,
        Stuff::PaintedWood,
        hue,
    );
    let lid = |p: DVec3| {
        (DVec2::new(p.z / (h.z + 0.012), (p.y - top) / (size.y - top)).length() - 1.0)
            * (size.y - top).min(h.z)
    };
    s.put(
        chunk(
            &|p| lid(p).max(top - p.y).max(p.x.abs() - h.x - 0.012),
            v(-h.x - 0.02, top, -h.z - 0.02),
            v(h.x + 0.02, size.y + 0.01, h.z + 0.02),
            0.012,
        ),
        Stuff::PaintedWood,
        hue,
        true,
    );
    for x in [-0.86, -0.28, 0.28, 0.86] {
        let x = x * h.x;
        s.cube(
            v(x - 0.016, low + 0.01, h.z),
            v(x + 0.016, top - 0.01, h.z + 0.007),
            0.002,
            Stuff::Gilt,
            THING,
        );
    }
    s.cube(
        v(-h.x, top - 0.035, h.z),
        v(h.x, top - 0.005, h.z + 0.009),
        0.002,
        Stuff::Gilt,
        THING,
    );
    s.spun(
        &[
            [0.0, 0.0],
            [0.030, 0.0],
            [0.030, 0.010],
            [0.012, 0.016],
            [0.020, 0.035],
            [0.0, 0.042],
        ],
        v(0.0, size.y - 0.004, 0.0),
        1.0,
        Stuff::Gilt,
    );
}

/// A vessel of one of five kinds, about half a metre high at `k` = 1.
pub fn vessel(m: &mut BuildingModel, at: DVec3, kind: usize, k: f64) {
    let mut s = Set {
        m,
        at,
        turn: DMat3::IDENTITY,
    };
    let (p, stuff): (&[[f64; 2]], Stuff) = match kind % 5 {
        0 => (
            &[
                [0.0, 0.0],
                [0.05, 0.0],
                [0.13, 0.10],
                [0.175, 0.27],
                [0.150, 0.42],
                [0.075, 0.50],
                [0.062, 0.58],
                [0.092, 0.62],
                [0.078, 0.62],
                [0.050, 0.58],
                [0.0, 0.56],
            ],
            Stuff::Terracotta,
        ),
        1 => (
            &[
                [0.0, 0.0],
                [0.09, 0.0],
                [0.10, 0.02],
                [0.082, 0.20],
                [0.088, 0.36],
                [0.115, 0.40],
                [0.100, 0.40],
                [0.074, 0.36],
                [0.0, 0.34],
            ],
            Stuff::Marble,
        ),
        2 => (
            &[
                [0.0, 0.0],
                [0.08, 0.0],
                [0.085, 0.015],
                [0.022, 0.05],
                [0.020, 0.17],
                [0.09, 0.22],
                [0.135, 0.33],
                [0.150, 0.42],
                [0.138, 0.42],
                [0.10, 0.31],
                [0.0, 0.25],
            ],
            Stuff::Gilt,
        ),
        3 => (
            &[
                [0.0, 0.0],
                [0.10, 0.0],
                [0.16, 0.10],
                [0.17, 0.22],
                [0.12, 0.33],
                [0.09, 0.35],
                [0.11, 0.38],
                [0.095, 0.38],
                [0.07, 0.35],
                [0.0, 0.33],
            ],
            Stuff::Marble,
        ),
        _ => (
            &[
                [0.0, 0.0],
                [0.07, 0.0],
                [0.19, 0.07],
                [0.235, 0.14],
                [0.225, 0.145],
                [0.17, 0.08],
                [0.0, 0.03],
            ],
            Stuff::Bronze,
        ),
    };
    s.spun(p, DVec3::ZERO, k, stuff);
}

/// Everything that stands in the dressed room of the king: 10.48 m along X from the end wall with
/// the seals, 5.24 m along Z, floor at height 0. The coffer stands at x 2, in the middle.
#[must_use]
pub fn king_goods() -> BuildingModel {
    let mut m = BuildingModel::default();
    // the golden coffin in the coffer, on its back, head to the north; a third of it looks out
    {
        let turn = DMat3::from_rotation_y(TAU * 0.5) * DMat3::from_rotation_x(-FRAC_PI_2);
        let k = 0.84;
        let mut s = Set {
            m: &mut m,
            at: v(2.0, 0.99, 1.68),
            turn,
        };
        if let Some(body) = chunk(
            &|p| sleeper(p / k) * k,
            v(-0.34, 0.0, -0.22),
            v(0.34, 1.92, 0.28),
            0.0075,
        ) {
            s.put(Some(body), Stuff::Gilt, THING, false);
        }
    }
    // it rests on two blocks
    for z in [2.0, 2.95] {
        (m.tint, m.bears) = (BLACK, true);
        m.once(
            soft_box(v(1.76, 0.172, z), v(2.24, 0.86, z + 0.16), 0.008),
            Stuff::Granite,
        );
    }
    for (z, turn) in [(1.12, -0.10), (4.12, 0.10)] {
        jackal(&mut m, v(3.10, 0.0, z), turn);
    }
    for z in [0.55, 4.69] {
        djed(&mut m, v(0.42, 0.0, z), 1.15);
    }
    boat(&mut m, v(5.75, 0.0, 4.62), 0.10);
    chest(&mut m, v(4.55, 0.0, 0.46), 0.06, v(0.95, 0.62, 0.55), 30.0);
    chest(
        &mut m,
        v(4.50, 0.62, 0.44),
        -0.10,
        v(0.56, 0.36, 0.36),
        31.0,
    );
    chest(&mut m, v(5.55, 0.0, 0.62), -0.14, v(0.72, 0.46, 0.46), 32.0);
    chest(&mut m, v(7.35, 0.0, 4.72), 3.02, v(0.80, 0.52, 0.48), 31.0);
    for (i, (x, z, kind, k)) in [
        (6.25, 0.36, 0, 1.25),
        (6.66, 0.40, 0, 1.05),
        (6.42, 0.76, 0, 0.85),
        (7.05, 0.36, 3, 1.1),
        (6.95, 0.76, 1, 0.9),
        (5.95, 1.10, 4, 1.0),
        (4.75, 0.98, 2, 0.8),
        (3.62, 0.34, 1, 1.1),
        (2.95, 2.05, 2, 1.0),
        (3.00, 3.10, 2, 0.8),
        (3.22, 2.72, 4, 0.9),
        (3.20, 2.30, 3, 0.7),
        (6.95, 4.30, 1, 0.8),
        (4.05, 4.92, 0, 1.0),
        (3.60, 4.92, 3, 0.9),
        (7.92, 4.85, 0, 1.1),
        (1.70, 4.95, 0, 1.0),
        (1.75, 0.28, 3, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        vessel(&mut m, v(x, 0.0, z), kind + i / 40, k);
    }
    // rings of gold, as they were weighed and paid with, spilled before the coffer
    let ring: Vec<DVec3> = (0..=24)
        .map(|i| f64::from(i) / 24.0 * TAU)
        .map(|a| v(0.042 * a.cos(), 0.0, 0.042 * a.sin()))
        .collect();
    (m.tint, m.bears) = (THING, false);
    let ring = m.shape(tube(&ring, 0.0085, 8), Stuff::Gilt);
    for i in 0..150_u32 {
        let h = |k: u32| {
            f64::from((i * 7 + k * 131 + 1).wrapping_mul(2_654_435_761) >> 12) / f64::from(1 << 20)
        };
        let (r, a) = (0.62 * h(1), h(2) * TAU);
        // a low heap: higher towards its middle
        let y = 0.010 + (0.17 * (1.0 - r / 0.42).max(0.0)) * h(3);
        let lean = DMat3::from_rotation_y(h(4) * TAU)
            * DMat3::from_rotation_x(if y > 0.03 { 0.9 * (h(5) - 0.5) } else { 0.0 });
        m.place(
            ring,
            v(3.42 + r * a.cos() * 0.9, y, 2.62 + r * a.sin()),
            lean,
            DVec3::splat(0.8 + 0.5 * h(6)),
        );
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn things_are_whole_and_stand() {
        let m = king_goods();
        let boxes = m.boxes();
        assert!(
            boxes
                .iter()
                .all(|b| b.center.y - b.half.y > -0.03 && b.half.min_element() > 0.0005),
            "a thing is under the floor or flat"
        );
        assert!(
            boxes.iter().all(|b| (b.center - b.half).x > 0.05
                && (b.center + b.half).z < 5.24
                && (b.center - b.half).z > 0.0),
            "a thing is in a wall"
        );
        let mut c = BuildingModel::default();
        casket(&mut c, DVec3::ZERO, 0.0, false);
        casket(&mut c, DVec3::X * 3.0, 0.0, true);
        assert!(c.pieces.len() > 20);
        assert!(
            (sleeper(v(0.0, 1.0, 0.0)) < 0.0)
                && (sleeper(v(0.0, 1.0, 0.5)) > 0.0)
                && dog(v(0.0, 0.16, 0.0)) < 0.0
        );
    }
}
