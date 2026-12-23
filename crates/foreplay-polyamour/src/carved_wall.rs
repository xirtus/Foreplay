// SPDX-License-Identifier: MPL-2.0
//! Walls carved all over in the manner of the last Spanish Gothic (`foreplay-polyamour::carved_wall`).
//!
//! Licensed under `MPL-2.0`.
//!
//! From the floor up: a plinth, a blind arcade on twisted shafts with ogee arches, cusps, leaves
//! and buds, a frieze of vine between two ropes, and a net of bands with fruit and shells.
//! Everything is real relief. A wall comes as one mesh with X along it from its middle, Y up from
//! its foot and Z out of it; `edge` runs from 0 on the ground of the carving to 1 on its ridges.

use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{join, shifted, soft_box, tube};
use crate::classical::{skin, turned, v2, v3};
use crate::classical_column::ball;
use crate::gothic::{Light, add, finial, leaf, limb};
use crate::roman_arch::{outward, prism};
use bevy_math::{DMat3, DVec2, DVec3};
use matsynth::carve::{Field, Ornament};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// A carved field on a wall, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarvedWall {
    pub wide: f64,
    pub high: f64,
    /// Wished width of one arch of the arcade.
    pub pitch: f64,
    /// How far the plinth stands out.
    pub deep: f64,
}

/// Heights of the parts of a [`CarvedWall`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zones {
    pub plinth: f64,
    /// Springing and top of the arcade.
    pub spring: f64,
    pub arcade: f64,
    /// Top of the frieze.
    pub frieze: f64,
    /// Top of the net; equal to `frieze` where there is no room for one.
    pub net: f64,
}

/// Shaft of the length `len` along Y whose lobes wind round it `turns` times.
pub fn twisted(r: f64, len: f64, lobes: u32, turns: f64, sides: usize, steps: usize) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = (0..=steps)
        .map(|j| {
            let t = j as f64 / steps as f64;
            (0..sides)
                .map(|i| {
                    let a = TAU * i as f64 / sides as f64;
                    let q = r * (0.90 + 0.17 * (f64::from(lobes) * (a - TAU * turns * t)).cos());
                    v3(q * a.cos(), len * t, -q * a.sin())
                })
                .collect()
        })
        .collect();
    outward(skin(&rows, true))
}

/// Right half of an ogee arch from the springing at (`half`, 0) to its tip at (0, `rise`).
pub fn ogee(half: f64, rise: f64, t: f64) -> DVec2 {
    let p = [
        v2(half, 0.0),
        v2(half, rise * 0.62),
        v2(0.0, rise * 0.50),
        v2(0.0, rise),
    ];
    let s = 1.0 - t;
    p[0] * s.powi(3) + p[1] * 3.0 * s * s * t + p[2] * 3.0 * s * t * t + p[3] * t.powi(3)
}

/// Whole ogee from the left foot over the tip to the right foot, moved outwards by `d`, with
/// `lobes` hollows between cusps that reach `cusp` inwards.
fn ogee_line(half: f64, rise: f64, d: f64, lobes: u32, cusp: f64, n: usize) -> Vec<DVec2> {
    let at = |s: f64| {
        if s < 0.5 {
            let p = ogee(half, rise, s * 2.0);
            v2(-p.x, p.y)
        } else {
            ogee(half, rise, 2.0 - 2.0 * s)
        }
    };
    (0..=2 * n)
        .map(|i| {
            let s = i as f64 / (2 * n) as f64;
            let p = at(s);
            let dir = (at((s + 0.01).min(1.0)) - at((s - 0.01).max(0.0))).normalize_or(DVec2::X);
            let out = dir.perp();
            let c = if lobes > 0 {
                cusp * (1.0 - (f64::from(lobes) * PI * s).sin().abs())
            } else {
                0.0
            };
            p + out * (d - c)
        })
        .collect()
}

fn raised(p: &[DVec2], z: f64) -> Vec<DVec3> {
    p.iter().map(|p| p.extend(z)).collect()
}

/// Leaf in the plane of the wall that grows from `at` along `dir` and curls towards the viewer.
fn sprig(m: &mut PieceMesh, one: &PieceMesh, at: DVec3, dir: DVec2, k: f64) {
    let a = dir.to_angle() - FRAC_PI_2;
    add(m, one, at, DMat3::from_rotation_z(a), k);
}

/// Winding stem of the length `len` along `dir` from `from`, a leaf in every bend and berries
/// opposite. `wave` is the half width of the band.
fn vine(
    m: &mut PieceMesh,
    one: &PieceMesh,
    from: DVec3,
    dir: DVec2,
    len: f64,
    wave: f64,
    fine: bool,
) {
    let n = (len / (wave * 3.0)).round().max(1.0);
    let step = len / n;
    let side = dir.perp();
    let at = |s: f64| from + (dir * s + side * (wave * 0.52 * (PI * s / step).sin())).extend(0.0);
    let k = if fine { 7 } else { 3 };
    let path: Vec<DVec3> = (0..=n as usize * k)
        .map(|i| at(step * i as f64 / k as f64))
        .collect();
    join(m, &tube(&path, wave * 0.10, if fine { 6 } else { 4 }));
    for i in 0..n as usize {
        let e = if i % 2 == 0 { 1.0 } else { -1.0 };
        let s = step * (i as f64 + 0.5);
        let bend = at(s);
        // the leaf fills the hollow of the bend, berries sit before it
        sprig(
            m,
            one,
            at(s - step * 0.28),
            (dir * 0.75 - side * e * 0.70).normalize(),
            wave * 1.15,
        );
        if fine {
            sprig(
                m,
                one,
                bend,
                (dir * 0.55 + side * e * 0.62).normalize(),
                wave * 0.62,
            );
            for (a, b) in [(0.34, -0.40), (0.46, -0.58), (0.30, -0.66)] {
                let p = bend + (dir * (step * a) + side * (e * wave * b)).extend(wave * 0.10);
                join(m, &ball(p, DVec3::splat(wave * 0.13), 5));
            }
        }
    }
}

impl CarvedWall {
    pub fn new(wide: f64, high: f64) -> Self {
        Self {
            wide,
            high,
            pitch: 0.86,
            deep: 0.17,
        }
    }

    /// Number of arches.
    pub fn arches(&self) -> usize {
        (self.wide / self.pitch).round().max(1.0) as usize
    }

    pub fn zones(&self) -> Zones {
        let h = self.high;
        let plinth = (h * 0.14).min(0.42);
        let band = (h * 0.12).min(0.34);
        let room = h - plinth - band;
        // a net only where it gets a lozenge and a half
        let net = if room > 3.0 {
            (room * 0.36).max(1.1)
        } else {
            0.0
        };
        let arcade = h - band - net;
        let rise = self.rise();
        Zones {
            plinth,
            spring: (arcade - rise - 0.26).max(plinth + 0.3),
            arcade,
            frieze: arcade + band,
            net: h,
        }
    }

    fn rise(&self) -> f64 {
        (self.wide / self.arches() as f64 * 0.95).min(self.high * 0.34)
    }

    /// The carving; `fine` is for close views.
    pub fn mesh(&self, fine: bool) -> PieceMesh {
        let z = self.zones();
        let (w, d) = (self.wide, self.deep);
        let one = leaf_for(fine);
        let mut m = soft_box(v3(-w * 0.5, 0.0, -0.10), v3(w * 0.5, self.high, 0.012), 0.0);
        // plinth with a moulded top
        join(
            &mut m,
            &soft_box(
                v3(-w * 0.5, 0.0, 0.0),
                v3(w * 0.5, z.plinth - 0.10, d),
                0.02,
            ),
        );
        for (y, r, out) in [
            (z.plinth - 0.075, 0.034, d * 0.86),
            (z.plinth - 0.02, 0.022, d * 0.80),
        ] {
            join(
                &mut m,
                &soft_box(v3(-w * 0.5, y - r, 0.0), v3(w * 0.5, y + r, out), r * 0.7),
            );
        }
        self.arcade(&mut m, &one, &z, fine);
        self.frieze(&mut m, &one, &z, fine);
        if z.net > z.frieze + 0.4 {
            self.net(&mut m, [z.frieze + 0.05, z.net], fine);
        }
        shade(&mut m, d);
        m
    }

    fn arcade(&self, m: &mut PieceMesh, one: &PieceMesh, z: &Zones, fine: bool) {
        let (n, d) = (self.arches(), self.deep);
        let p = self.wide / n as f64;
        let r = p * 0.062;
        let (sides, steps) = if fine { (12, 26) } else { (6, 5) };
        // shafts
        let (foot, len) = (z.plinth, z.spring - z.plinth);
        let (b, c) = (r * 2.0, r * 3.4);
        let mut base = turned(
            &[
                v2(r * 1.75, 0.0),
                v2(r * 1.75, r * 0.7),
                v2(r * 1.35, r * 0.9),
                v2(r * 1.55, r * 1.25),
                v2(r * 1.2, r * 1.6),
                v2(r, b),
            ],
            sides,
        );
        let mut cap = turned(
            &[
                v2(r, 0.0),
                v2(r * 1.35, r * 0.2),
                v2(r, r * 0.45),
                v2(r * 1.2, c * 0.55),
                v2(r * 1.9, c * 0.86),
                v2(r * 2.0, c * 0.90),
                v2(r * 2.0, c),
                v2(0.0, c),
            ],
            sides,
        );
        if fine {
            for i in 0..6 {
                let t = DMat3::from_rotation_y(TAU * (f64::from(i) + 0.5) / 6.0);
                add(&mut cap, one, t * v3(0.0, r * 0.45, r * 0.95), t, c * 0.62);
            }
        }
        base = outward(base);
        for i in 0..=n {
            let x = (-self.wide * 0.5 + p * i as f64)
                .clamp(-self.wide * 0.5 + r * 1.4, self.wide * 0.5 - r * 1.4);
            let at = v3(x, foot, d * 0.42);
            let turns = len / (r * 11.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
            add(
                m,
                &twisted(
                    r,
                    len - b - c,
                    3,
                    turns,
                    sides,
                    if fine {
                        steps.max((turns.abs() * 14.0) as usize)
                    } else {
                        steps
                    },
                ),
                at + DVec3::Y * b,
                DMat3::IDENTITY,
                1.0,
            );
            add(m, &base, at, DMat3::IDENTITY, 1.0);
            add(m, &cap, at + DVec3::Y * (len - c), DMat3::IDENTITY, 1.0);
        }
        // one arch with its spandrels, then copies
        let mut a = PieceMesh::default();
        let (half, rise) = (p * 0.5 - r * 0.8, self.rise());
        let top = z.arcade - z.spring;
        let k = if fine { 14 } else { 6 };
        let cut = |d: f64, lobes: u32, cusp: f64, k: usize| {
            let mut q = vec![
                v2(p * 0.5, 0.0),
                v2(p * 0.5, top),
                v2(-p * 0.5, top),
                v2(-p * 0.5, 0.0),
            ];
            q.extend(
                ogee_line(half, rise, d, lobes, cusp, k)
                    .into_iter()
                    .map(|q| v2(q.x.clamp(-p * 0.499, p * 0.499), q.y.max(0.001))),
            );
            q
        };
        join(
            &mut a,
            &outward(prism(&cut(0.0, 0, 0.0, k), 0.0, d * 0.40, 0.0)),
        );
        // cusps set back, a berry on each point
        let (lobes, cusp) = (5, p * 0.12);
        join(
            &mut a,
            &outward(prism(
                &cut(-0.012, lobes, cusp, if fine { 25 } else { 10 }),
                0.0,
                d * 0.24,
                0.0,
            )),
        );
        if fine {
            for i in 1..lobes {
                let s = f64::from(i) / f64::from(lobes);
                let q =
                    ogee_line(half, rise, -0.012, lobes, cusp, 50)[(s * 100.0).round() as usize];
                join(
                    &mut a,
                    &ball(q.extend(d * 0.24), DVec3::splat(p * 0.026), 6),
                );
            }
        }
        for (off, r, out) in [(0.0, 0.020, 0.40), (0.052, 0.013, 0.42)] {
            join(
                &mut a,
                &tube(
                    &raised(&ogee_line(half, rise, off, 0, 0.0, k), d * out),
                    r,
                    if fine { 7 } else { 4 },
                ),
            );
        }
        // leaves climb the outside of the arch to a bud
        for e in [-1.0, 1.0] {
            for t in [0.22, 0.42, 0.60, 0.78] {
                let q = ogee(half, rise, t);
                let dir = (ogee(half, rise, t + 0.02) - q).normalize();
                let out = v2(dir.y, -dir.x);
                let at = q + out * 0.05;
                sprig(
                    &mut a,
                    one,
                    v3(e * at.x, at.y, d * 0.36),
                    v2(e * (out.x * 0.8 + dir.x * 0.6), out.y * 0.8 + dir.y * 0.6),
                    p * 0.17,
                );
            }
        }
        let bud = (top - rise + 0.04).max(0.1);
        if fine {
            add(
                &mut a,
                &finial(),
                v3(0.0, rise - 0.03, d * 0.42),
                DMat3::IDENTITY,
                bud,
            );
        }
        // a foil and a flower in each spandrel
        let (sx, sy) = (p * 0.5, top - p * 0.24);
        let ring = Light::Foil {
            c: v2(sx, sy),
            r: p * 0.17,
            n: 4,
            turn: FRAC_PI_2,
        }
        .outline(0.0);
        let mut foil = raised(&ring, d * 0.41);
        foil.push(foil[0]);
        let mut spandrel = tube(&foil, 0.016, if fine { 6 } else { 4 });
        join(
            &mut spandrel,
            &flower(v3(sx, sy, d * 0.40), p * 0.11, one, fine),
        );
        // the tracery of the blind window under the arch
        let field = v2(half - r * 0.8, len - 0.10);
        let mullion = |x: f64, y0: f64, y1: f64| {
            tube(
                &[v3(x, y0, d * 0.10), v3(x, y1, d * 0.10)],
                0.016,
                if fine { 6 } else { 4 },
            )
        };
        for x in [-field.x, field.x] {
            join(&mut a, &mullion(x, -field.y, 0.0));
        }
        // the field between the shafts and under the cusps
        let mut edge = vec![v2(-field.x, -field.y), v2(field.x, -field.y)];
        edge.extend(
            ogee_line(field.x, rise * 0.86, -0.02, 0, 0.0, 10)
                .into_iter()
                .rev(),
        );
        let grown = [Ornament::Vine, Ornament::Net].map(|o| {
            ornament(
                &edge,
                o,
                n as u32 * 7 + 3,
                if fine { 0.009 } else { 0.06 },
                0.75,
            )
        });
        for i in 0..n {
            let foot = v3(-self.wide * 0.5 + p * (i as f64 + 0.5), z.spring, 0.0);
            add(m, &a, foot, DMat3::IDENTITY, 1.0);
            add(
                m,
                &grown[i % 2],
                foot + DVec3::Z * 0.012,
                DMat3::IDENTITY,
                1.0,
            );
            if i + 1 < n {
                add(
                    m,
                    &spandrel,
                    v3(-self.wide * 0.5 + p * (i as f64 + 0.5), z.spring, 0.0),
                    DMat3::IDENTITY,
                    1.0,
                );
            }
        }
    }

    fn frieze(&self, m: &mut PieceMesh, one: &PieceMesh, z: &Zones, fine: bool) {
        let (w, d) = (self.wide, self.deep);
        let (y0, y1) = (z.arcade, z.frieze);
        let h = y1 - y0;
        let r = h * 0.10;
        join(
            m,
            &soft_box(v3(-w * 0.5, y0, 0.0), v3(w * 0.5, y1, d * 0.30), 0.0),
        );
        let along = DMat3::from_rotation_z(-FRAC_PI_2);
        let rope = if fine {
            twisted(r, w, 3, w / (r * 9.0), 9, (w / (r * 0.8)) as usize)
        } else {
            twisted(r, w, 3, 0.0, 6, 1)
        };
        for y in [y0 + r, y1 - r] {
            add(m, &rope, v3(-w * 0.5, y, d * 0.46), along, 1.0);
        }
        vine(
            m,
            one,
            v3(-w * 0.5, (y0 + y1) * 0.5, d * 0.34),
            DVec2::X,
            w,
            h * 0.32,
            fine,
        );
        // shelf over it
        join(
            m,
            &soft_box(
                v3(-w * 0.5, y1 - 0.005, 0.0),
                v3(w * 0.5, y1 + 0.045, d * 0.80),
                0.015,
            ),
        );
    }

    /// Net of ogee lozenges between the heights `y`, in a frame.
    fn net(&self, m: &mut PieceMesh, y: [f64; 2], fine: bool) {
        let (w, d) = (self.wide, self.deep);
        let border = 0.045;
        let (x, q) = (
            w * 0.5 - border * 0.8,
            [y[0] + border * 0.8, y[1] - border * 0.8],
        );
        let edge = [v2(-x, q[0]), v2(x, q[0]), v2(x, q[1]), v2(-x, q[1])];
        join(
            m,
            &shifted(
                ornament(
                    &edge,
                    Ornament::Net,
                    17,
                    if fine { 0.009 } else { 0.07 },
                    1.0,
                ),
                DVec3::Z * 0.012,
            ),
        );
        for (a, b) in [
            (v2(-w * 0.5, y[0]), v2(w * 0.5, y[0] + border)),
            (v2(-w * 0.5, y[1] - border), v2(w * 0.5, y[1])),
            (v2(-w * 0.5, y[0]), v2(-w * 0.5 + border, y[1])),
            (v2(w * 0.5 - border, y[0]), v2(w * 0.5, y[1])),
        ] {
            join(m, &soft_box(a.extend(0.0), b.extend(d * 0.44), 0.014));
        }
    }
}

/// Ornament grown by Matsynth in the outline `edge` (anticlockwise), as a skin of squares `step`
/// wide whose relief is scaled by `k`.
pub fn ornament(edge: &[DVec2], what: Ornament, seed: u32, step: f64, k: f64) -> PieceMesh {
    let r = Field {
        edge: edge.iter().map(|p| p.as_vec2().to_array()).collect(),
        seed,
    }
    .cut(what, step as f32);
    let [w, h] = r.size;
    let high = |i: usize, j: usize| f64::from(r.cuts[j.min(h - 1) * w + i.min(w - 1)].height) * k;
    let at = |i: usize, j: usize| {
        v2(
            f64::from(r.from[0]) + (i as f64 + 0.5) * step,
            f64::from(r.from[1]) + (j as f64 + 0.5) * step,
        )
    };
    let within = |q: DVec2| {
        let mut odd = false;
        for i in 0..edge.len() {
            let (a, b) = (edge[i], edge[(i + 1) % edge.len()]);
            if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (b.x - a.x) * (q.y - a.y) / (b.y - a.y) {
                odd = !odd;
            }
        }
        odd
    };
    let mut m = PieceMesh::default();
    let keep: Vec<bool> = (0..w * h).map(|n| within(at(n % w, n / w))).collect();
    for j in 0..h {
        for i in 0..w {
            let p = at(i, j);
            let n = v3(
                high(i.saturating_sub(1), j) - high(i + 1, j),
                high(i, j.saturating_sub(1)) - high(i, j + 1),
                2.0 * step,
            )
            .normalize();
            m.vertices.push(PieceVertex {
                pos: p.extend(high(i, j)).as_vec3().to_array(),
                normal: n.as_vec3().to_array(),
                uv: p.as_vec2().to_array(),
                edge: 0.0,
            });
        }
    }
    for j in 1..h {
        for i in 1..w {
            let q = [
                (j - 1) * w + i - 1,
                (j - 1) * w + i,
                j * w + i,
                j * w + i - 1,
            ];
            if q.iter().all(|q| keep[*q]) {
                let q = q.map(|q| q as u32);
                m.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
            }
        }
    }
    m
}

/// Net under the arch of a vault: `half` wide each side of the middle, `rise` high, its foot
/// at y = 0.
pub fn lunette(half: f64, rise: f64, deep: f64, fine: bool) -> PieceMesh {
    let n = if fine { 14 } else { 6 };
    let mut line: Vec<DVec2> = (0..=n)
        .map(|i| limb(half, rise, 0.0, f64::from(i) / f64::from(n)))
        .map(|q| v2(q.x - half, q.y))
        .collect();
    line.extend(line.clone().iter().rev().skip(1).map(|q| v2(-q.x, q.y)));
    let mut m = outward(prism(
        &line.iter().rev().copied().collect::<Vec<_>>(),
        -0.03,
        0.012,
        0.0,
    ));
    let edge: Vec<DVec2> = line.iter().rev().copied().collect();
    join(
        &mut m,
        &shifted(
            ornament(
                &edge,
                Ornament::Net,
                29,
                if fine { 0.011 } else { 0.09 },
                1.0,
            ),
            DVec3::Z * 0.012,
        ),
    );
    join(
        &mut m,
        &tube(&raised(&line, deep * 0.16), 0.042, if fine { 7 } else { 4 }),
    );
    join(
        &mut m,
        &soft_box(v3(-half, -0.02, 0.0), v3(half, 0.06, deep * 0.5), 0.015),
    );
    shade(&mut m, deep);
    m
}

/// Notes in `edge` how far each point stands out. The ground is never quite 0: only the
/// deepest corners are black.
fn shade(m: &mut PieceMesh, deep: f64) {
    for v in &mut m.vertices {
        v.edge = (0.34 + v.pos[2] / (deep as f32 * 0.65)).clamp(0.0, 1.0);
    }
}

fn leaf_for(fine: bool) -> PieceMesh {
    if fine {
        return leaf();
    }
    // stand-in for a leaf of a few pixels
    outward(prism(
        &[
            v2(-0.24, 0.0),
            v2(0.24, 0.0),
            v2(0.34, 0.6),
            v2(0.0, 1.0),
            v2(-0.34, 0.6),
        ],
        0.0,
        0.40,
        0.0,
    ))
}

/// Four leaves round a berry.
fn flower(at: DVec3, r: f64, one: &PieceMesh, fine: bool) -> PieceMesh {
    let mut m = ball(
        at + DVec3::Z * r * 0.25,
        DVec3::splat(r * 0.32),
        if fine { 6 } else { 4 },
    );
    if fine {
        for i in 0..4 {
            sprig(
                &mut m,
                one,
                at,
                DVec2::from_angle(FRAC_PI_2 * (f64::from(i) + 0.5)),
                r,
            );
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ogee_turns_from_hollow_to_point() {
        assert!(ogee(1.0, 2.0, 0.0).distance(v2(1.0, 0.0)) < 1e-12);
        assert!(ogee(1.0, 2.0, 1.0).distance(v2(0.0, 2.0)) < 1e-12);
        // bends one way below, the other way above
        let turn = |t: f64| {
            let e = 0.02;
            let (a, b, c) = (
                ogee(1.0, 2.0, t - e),
                ogee(1.0, 2.0, t),
                ogee(1.0, 2.0, t + e),
            );
            (b - a).perp_dot(c - b)
        };
        assert!(turn(0.2) > 0.0 && turn(0.85) < 0.0);
    }

    #[test]
    fn carving_stays_on_its_wall() {
        for (w, h) in [(4.6, 4.95), (4.0, 2.55), (1.0, 2.2), (7.5, 6.0)] {
            let c = CarvedWall::new(w, h);
            let z = c.zones();
            assert!(
                z.plinth < z.spring
                    && z.spring < z.arcade
                    && z.arcade < z.frieze
                    && z.frieze <= z.net + 1e-9,
                "{z:?}"
            );
            for fine in [true, false] {
                let m = c.mesh(fine);
                let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
                for v in &m.vertices {
                    let p = DVec3::from(v.pos.map(f64::from));
                    assert!(p.is_finite());
                    (lo, hi) = (lo.min(p), hi.max(p));
                }
                assert!(
                    lo.x > -w * 0.5 - 0.08 && hi.x < w * 0.5 + 0.08,
                    "{w} {h}: {lo} {hi}"
                );
                assert!(
                    lo.y > -0.01 && hi.y < h + 0.06 && hi.z < c.deep * 2.0,
                    "{w} {h}: {lo} {hi}"
                );
                println!(
                    "{w} x {h} fine {fine}: {} triangles, {z:?}",
                    m.indices.len() / 3
                );
            }
        }
    }
}
