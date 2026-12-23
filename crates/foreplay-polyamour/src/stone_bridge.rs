// SPDX-License-Identifier: MPL-2.0
//! Old stone arch bridges (`foreplay-polyamour::stone_bridge`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A humped road over round arches, laid from rough stones as a village mason would: wedge stones
//! under a thin hood, rubble face walls brought to wavy courses, piers with pointed cutwaters,
//! earth between the walls, cobbles, a string course and a parapet under rounded copings. Every
//! stone is a closed solid that touches its neighbours, so the bridge can be built up or knocked
//! down stone by stone.
//!
//! The road runs along X, the water along Z, and height 0 is the water.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_openings::inset_outline;
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::join;
use crate::classical::{lid, skin, v2, v3};
use crate::handmade_kit::{Rng, noise2};
use crate::landmark_set::{Landmark, built};
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Measures in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeSpec {
    pub seed: u64,
    /// Clear width of every arch, from left to right.
    pub spans: Vec<f64>,
    /// Width of a pier along the road.
    pub pier: f64,
    /// Width of the bridge over its face walls.
    pub width: f64,
    /// Height of the springing over the water.
    pub spring: f64,
    /// How deep the footings go.
    pub foot: f64,
    /// Depth of the wedge stones, and of the thin hood over them.
    pub ring: [f64; 2],
    /// Road over the crown of the highest arch, on top of the hood.
    pub cover: f64,
    /// Slope of the road far from the middle.
    pub slope: f64,
    /// Length of the walls beyond the last arch.
    pub approach: f64,
    pub parapet: f64,
    /// How far the cutwaters reach into the stream; 0 for none.
    pub cutwater: f64,
}

impl Default for BridgeSpec {
    fn default() -> Self {
        Self {
            seed: 7,
            spans: vec![6.0, 9.0, 6.0],
            pier: 1.8,
            width: 3.8,
            spring: 0.7,
            foot: 1.0,
            ring: [0.46, 0.10],
            cover: 0.34,
            slope: 0.2,
            approach: 7.0,
            parapet: 0.8,
            cutwater: 1.25,
        }
    }
}

/// Thickness of the face walls and the parapet.
const WALL: f64 = 0.42;
const PARAPET: f64 = 0.36;
const COBBLE: f64 = 0.14;

impl BridgeSpec {
    /// Length between the outer springings.
    pub fn opening(&self) -> f64 {
        self.spans.iter().sum::<f64>() + self.pier * (self.spans.len().max(1) - 1) as f64
    }
    pub fn half_length(&self) -> f64 {
        self.opening() * 0.5 + self.approach
    }
    /// Middle and radius of every arch.
    pub fn arches(&self) -> Vec<(f64, f64)> {
        let mut x = -self.opening() * 0.5;
        self.spans
            .iter()
            .map(|s| {
                let c = x + s * 0.5;
                x += s + self.pier;
                (c, s * 0.5)
            })
            .collect()
    }
    /// Height of the road at `x`: a hump that runs out into two even slopes.
    pub fn road(&self, x: f64) -> f64 {
        let fall = |x: f64| self.slope * (x.hypot(4.0) - 4.0);
        let top = self
            .arches()
            .iter()
            .map(|(c, r)| self.spring + r + self.ring[0] + self.ring[1] + self.cover + fall(*c))
            .fold(0.0, f64::max);
        top - fall(x)
    }

    /// # Errors
    /// Names the measure that makes no bridge.
    pub fn check(&self) -> Result<(), String> {
        let ok = |what: &str, v: f64, lo: f64, hi: f64| {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(format!("{what} is {v}, it must lie between {lo} and {hi}"))
            }
        };
        ok("number of arches", self.spans.len() as f64, 1.0, 24.0)?;
        for s in &self.spans {
            ok("span", *s, 2.0, 30.0)?;
        }
        ok("width", self.width, 2.0, 14.0)?;
        ok(
            "pier",
            self.pier,
            2.0 * (self.ring[0] + self.ring[1]) + 0.2,
            8.0,
        )?;
        ok("springing", self.spring, 0.2, 12.0)?;
        ok("footing", self.foot, 0.3, 6.0)?;
        ok("wedge stones", self.ring[0], 0.2, 1.4)?;
        ok("hood", self.ring[1], 0.05, 0.4)?;
        ok("cover", self.cover, COBBLE + 0.08, 4.0)?;
        ok("slope", self.slope, 0.0, 0.3)?;
        ok("approach", self.approach, 1.5, 60.0)?;
        ok("parapet", self.parapet, 0.3, 1.6)?;
        ok("cutwater", self.cutwater, 0.0, 4.0)
    }
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// Part of a convex outline on the side of `at` that `n` points to.
fn clip(p: &[DVec2], at: DVec2, n: DVec2) -> Vec<DVec2> {
    let mut out: Vec<DVec2> = Vec::with_capacity(p.len() + 1);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let (da, db) = ((a - at).dot(n), (b - at).dot(n));
        if da >= 0.0 {
            out.push(a);
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            out.push(a.lerp(b, da / (da - db)));
        }
    }
    out.dedup_by(|a, b| a.distance(*b) < 1e-4);
    while out.len() > 1 && out[0].distance(out[out.len() - 1]) < 1e-4 {
        out.pop();
    }
    out
}

/// The outline with its corners worn round, `w` in from each, and points along its long edges.
fn worn(p: &[DVec2], w: f64) -> Vec<DVec2> {
    let n = p.len();
    let mut out = Vec::new();
    for i in 0..n {
        let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
        let (la, lc) = (a.distance(b), c.distance(b));
        let (from, to) = (b.lerp(a, (w / la).min(0.4)), b.lerp(c, (w / lc).min(0.4)));
        for k in 0..=3 {
            let t = f64::from(k) / 3.0;
            out.push(from.lerp(b, t).lerp(b.lerp(to, t), t));
        }
        if lc > 0.22 {
            out.push(b.lerp(c, 0.5));
        }
    }
    out
}

/// How one stone is dressed.
#[derive(Clone, Copy, Debug)]
pub struct Dress {
    /// Radius of its worn edges.
    pub wear: f64,
    /// How far the face stands out in the middle.
    pub belly: f64,
    /// Both ends are seen, not only the far one.
    pub both: bool,
}

/// A rough stone: the convex outline `p` (anticlockwise) drawn out from `z[0]` to `z[1]` and
/// brought into place by `to`. Its joints stay plane, so that stones lie close; only the face is
/// uneven.
pub fn rough_stone(
    p: &[DVec2],
    z: [f64; 2],
    d: Dress,
    seed: u64,
    to: &dyn Fn(DVec3) -> DVec3,
) -> [PieceMesh; 2] {
    let p = inset_outline(p, 0.0012);
    let mid = p.iter().sum::<DVec2>() / p.len() as f64;
    let least = (0..p.len())
        .map(|i| {
            (p[(i + 1) % p.len()] - p[i])
                .normalize_or_zero()
                .perp_dot(mid - p[i])
        })
        .fold(f64::MAX, f64::min);
    let w = d.wear.min(least * 0.45).min((z[1] - z[0]) * 0.3).max(0.001);
    let ring = worn(&p, w * 1.2);
    let s = seed as f64 * 0.618 % 1000.0;
    let bump = |q: DVec2| noise2(q.x * 7.0 + s, q.y * 7.0 - s, seed) - 0.5;
    // from the plane joints over the worn edge to the middle of the face
    let face = |z: f64, way: f64| -> Vec<Vec<DVec3>> {
        let mut rows = Vec::new();
        for a in [0.0f64, 30.0, 60.0, 90.0] {
            let (sn, c) = a.to_radians().sin_cos();
            let k = 1.0 - (w * (1.0 - c) / least.max(1e-6)).min(0.6);
            let chip = 0.012 * (a / 90.0);
            rows.push(
                ring.iter()
                    .map(|q| {
                        let q = mid + (*q - mid) * k;
                        to(q.extend(z - way * (w * (1.0 - sn) - chip * bump(q))))
                    })
                    .collect(),
            );
        }
        for k in [0.62, 0.28] {
            let out = d.belly * (1.0 - k * k);
            rows.push(
                ring.iter()
                    .map(|q| {
                        let q = mid + (*q - mid) * k;
                        to(q.extend(z + way * (out + 0.022 * bump(q))))
                    })
                    .collect(),
            );
        }
        rows
    };
    let mut rows = if d.both {
        let mut r = face(z[0], -1.0);
        r.reverse();
        r
    } else {
        vec![ring.iter().map(|q| to(q.extend(z[0]))).collect()]
    };
    rows.extend(face(z[1], 1.0));
    let ends = |rows: &[Vec<DVec3>]| {
        let mut m = skin(rows, true);
        let n = |r: &[DVec3]| {
            (0..r.len())
                .map(|i| r[i].cross(r[(i + 1) % r.len()]))
                .sum::<DVec3>()
                .normalize_or(DVec3::Y)
        };
        let (a, b) = (&rows[0], &rows[rows.len() - 1]);
        join(&mut m, &lid(a, -n(a)));
        join(&mut m, &lid(b, n(b)));
        outward(m)
    };
    let far: Vec<Vec<DVec3>> = z
        .iter()
        .map(|z| p.iter().map(|q| to(q.extend(*z))).collect())
        .collect();
    [ends(&rows), ends(&far)]
}

/// Adds a rough stone once.
fn lay(
    m: &mut BuildingModel,
    p: &[DVec2],
    z: [f64; 2],
    d: Dress,
    seed: u64,
    stuff: Stuff,
    to: &dyn Fn(DVec3) -> DVec3,
) {
    let [near, far] = rough_stone(p, z, d, seed, to);
    let Some(id) = m.once(near, stuff) else {
        return;
    };
    let at = m.pieces[id as usize];
    let mid = [0, 1, 2].map(|r| at.m[r][3]);
    let mut far = far;
    far.vertices
        .iter_mut()
        .for_each(|v| (0..3).for_each(|k| v.pos[k] -= mid[k]));
    let s = &mut m.shapes[at.shape as usize];
    s.lods[0].min_px = 34.0;
    s.lods.push(PieceLod {
        mesh: far,
        min_px: 0.0,
    });
}

/// Cuts a length into parts between two sizes.
fn parts(r: &mut Rng, a: f64, b: f64, size: [f64; 2]) -> Vec<f64> {
    let mut at = vec![a];
    while b - at[at.len() - 1] > size[1] {
        let last = at[at.len() - 1];
        let room = b - last;
        at.push(last + r.span(size[0], size[1]).min(room - size[0] * 0.9));
    }
    at.push(b);
    at
}

/// What a wall is cut to: the backs of the arches and a line above.
struct Shape<'a> {
    /// Middle and radius.
    arches: Vec<(DVec2, f64)>,
    top: &'a dyn Fn(f64) -> f64,
}

impl Shape<'_> {
    fn fit(&self, mut p: Vec<DVec2>) -> Option<Vec<DVec2>> {
        let mid = p.iter().sum::<DVec2>() / p.len() as f64;
        for (c, r) in &self.arches {
            if p.iter().any(|q| q.distance(*c) < *r) {
                if p.iter().all(|q| q.distance(*c) < *r) {
                    return None;
                }
                // nearest to the middle of what stays
                let out: Vec<DVec2> = p.iter().copied().filter(|q| q.distance(*c) >= *r).collect();
                let far = out.iter().sum::<DVec2>() / out.len() as f64;
                let n = ((far + mid) * 0.5 - *c).normalize_or(DVec2::Y);
                p = clip(&p, *c + n * *r, n);
            }
        }
        let x = mid.x;
        let (y, s) = (
            (self.top)(x),
            ((self.top)(x + 0.1) - (self.top)(x - 0.1)) / 0.2,
        );
        p = clip(&p, v2(x, y), v2(s, -1.0).normalize());
        (p.len() > 2 && area(&p) > 0.004).then_some(p)
    }
}

/// Rubble in wavy courses between `x[0]` and `x[1]` and the heights `ys`, as outlines.
fn rubble(
    r: &mut Rng,
    x: [f64; 2],
    ys: &[f64],
    long: [f64; 2],
    wave: f64,
    shape: &Shape,
) -> Vec<Vec<DVec2>> {
    let s = r.seed();
    let n = ys.len() - 1;
    let line = |j: usize, x: f64| {
        if j == 0 || j == n {
            ys[j]
        } else {
            ys[j] + wave * (noise2(x * 0.9, j as f64 * 9.7, s) - 0.5) * 2.0
        }
    };
    let mut out = Vec::new();
    for j in 0..n {
        let tall = ys[j + 1] - ys[j];
        let at = parts(
            r,
            x[0],
            x[1],
            [long[0].max(tall * 0.7), long[1].max(tall * 1.6)],
        );
        // joints lean a little; the ends stand plumb
        let lean: Vec<f64> = (0..at.len())
            .map(|i| {
                if i == 0 || i + 1 == at.len() {
                    0.0
                } else {
                    r.pm(wave)
                }
            })
            .collect();
        for i in 0..at.len() - 1 {
            let (a, b) = (v2(at[i] - lean[i], 0.0), v2(at[i + 1] - lean[i + 1], 0.0));
            let (c, d) = (at[i + 1] + lean[i + 1], at[i] + lean[i]);
            let q = vec![
                v2(a.x, line(j, a.x)),
                v2(b.x, line(j, b.x)),
                v2(c, line(j + 1, c)),
                v2(d, line(j + 1, d)),
            ];
            let mut cells = vec![q];
            if tall > 0.24 && r.next() < 0.24 {
                // two flat stones in place of one
                let q = &cells[0];
                let t = r.span(0.35, 0.65);
                let (l, m) = (q[0].lerp(q[3], t), q[1].lerp(q[2], t + r.pm(0.06)));
                cells = vec![vec![q[0], q[1], m, l], vec![l, m, q[2], q[3]]];
            }
            out.extend(cells.into_iter().filter_map(|c| shape.fit(c)));
        }
    }
    out
}

/// Heights of courses from `a` to `b`, with one at each height in `keep`.
fn courses(r: &mut Rng, a: f64, b: f64, size: [f64; 2], keep: &[f64]) -> Vec<f64> {
    let mut stops = vec![a];
    stops.extend(
        keep.iter()
            .copied()
            .filter(|k| *k > a + 0.05 && *k < b - 0.05),
    );
    stops.push(b);
    let mut out = vec![a];
    for w in stops.windows(2) {
        out.extend(parts(r, w[0], w[1], size).into_iter().skip(1));
    }
    out
}

/// Builds the bridge.
///
/// # Errors
/// Names the measure that makes no bridge.
pub fn stone_bridge(s: &BridgeSpec) -> Result<BuildingModel, String> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut rng = Rng::new(s.seed);
    let r = &mut rng;
    let (half, open, w) = (s.half_length(), s.opening() * 0.5, s.width * 0.5);
    let inner = w - WALL;
    let road = |x: f64| s.road(x);
    let arches = s.arches();
    let top = road(0.0);
    let back = s.ring[0] + s.ring[1];
    let plain = |p: DVec3| p;
    let field = Dress {
        wear: 0.028,
        belly: 0.022,
        both: false,
    };

    // ---- arches: wedge stones through the whole width, a thin hood on the faces ----
    for (c, rad) in &arches {
        let at = |a: f64, q: f64, z: f64| v3(c - a.cos() * q, s.spring + a.sin() * q, z);
        // `u` runs along the back of the stones and `v` outwards
        let mut wedges = |m: &mut BuildingModel,
                          lo: f64,
                          hi: f64,
                          long: [f64; 2],
                          zs: &mut dyn FnMut(&mut Rng) -> Vec<f64>| {
            let cut = parts(r, 0.0, PI * lo, long);
            for k in cut.windows(2) {
                let (a0, a1) = (k[0] / lo, k[1] / lo);
                let zs = zs(r);
                for (j, z) in zs.windows(2).enumerate() {
                    // outline in the plane of the arch: joints point at its middle
                    let p = |a: f64, q: f64| {
                        let p = at(a, q, 0.0);
                        v2(p.x, p.y)
                    };
                    // the soffit is flat from joint to joint, as the mason dressed it
                    let o = [p(a0, lo), p(a0, hi), p(a1, hi), p(a1, lo)];
                    let (first, last) = (j == 0, j + 2 == zs.len());
                    let seed = r.seed();
                    let d = Dress {
                        wear: 0.022,
                        belly: if first || last { 0.012 } else { 0.0 },
                        both: true,
                    };
                    let o: Vec<DVec2> = if area(&o) < 0.0 {
                        o.iter().rev().copied().collect()
                    } else {
                        o.to_vec()
                    };
                    lay(m, &o, [z[0], z[1]], d, seed, Stuff::Sandstone, &plain);
                }
            }
        };
        wedges(&mut m, *rad, rad + s.ring[0], [0.22, 0.36], &mut |r| {
            let mut z = parts(r, -w, w, [0.45, 1.05]);
            let n = z.len() - 1;
            z[0] -= r.span(0.0, 0.035);
            z[n] += r.span(0.0, 0.035);
            z
        });
        for side in [-1.0, 1.0] {
            wedges(
                &mut m,
                rad + s.ring[0],
                rad + back,
                [0.40, 0.75],
                &mut |r| {
                    let out = w + 0.07 + r.pm(0.01);
                    if side > 0.0 {
                        vec![inner, out]
                    } else {
                        vec![-out, -inner]
                    }
                },
            );
        }
    }

    // ---- piers and abutments: courses of large stones, cutwaters towards the stream ----
    let ys = courses(r, -s.foot, s.spring, [0.28, 0.42], &[]);
    // upright stones: the outline is seen from above, `z` is the height
    let upright = |p: DVec3| v3(p.x, p.z, -p.y);
    let mut blocks = |m: &mut BuildingModel, r: &mut Rng, x: [f64; 2], z: [f64; 2], face: bool| {
        for y in ys.windows(2) {
            let zs = parts(r, z[0], z[1], [0.45, 0.95]);
            for z in zs.windows(2) {
                let mid = (x[0] + x[1]) * 0.5 + r.pm((x[1] - x[0]) * 0.14);
                for x in [[x[0], mid], [mid, x[1]]] {
                    let out = if face { r.span(0.0, 0.02) } else { 0.0 };
                    let (a, b) = (
                        if x[0] < mid { x[0] - out } else { x[0] },
                        if x[1] > mid { x[1] + out } else { x[1] },
                    );
                    let o = [v2(a, -z[1]), v2(b, -z[1]), v2(b, -z[0]), v2(a, -z[0])];
                    lay(
                        m,
                        &o,
                        [y[0], y[1]],
                        Dress {
                            wear: 0.03,
                            belly: 0.0,
                            both: true,
                        },
                        r.seed(),
                        Stuff::Granite,
                        &upright,
                    );
                }
            }
        }
    };
    for k in 1..arches.len() {
        let x = arches[k - 1].0 + arches[k - 1].1;
        blocks(&mut m, r, [x, x + s.pier], [-w, w], true);
    }
    let deep = back + 0.8;
    for e in [-1.0, 1.0] {
        let (a, b) = (e * open, e * (open + deep));
        blocks(&mut m, r, [a.min(b), a.max(b)], [-inner, inner], true);
    }
    if s.cutwater > 0.05 {
        for k in 1..arches.len() {
            let c = arches[k - 1].0 + arches[k - 1].1 + s.pier * 0.5;
            let low = arches[k - 1].1.min(arches[k].1);
            let (stop, tip) = (s.spring + low * 0.42, s.spring + low * 0.78);
            for side in [-1.0, 1.0] {
                let mut ys = courses(r, -s.foot, stop, [0.28, 0.42], &[]);
                let capped = ys.len() - 1;
                ys.extend(courses(r, stop, tip, [0.24, 0.32], &[]).into_iter().skip(1));
                for j in 0..ys.len() - 1 {
                    // the nose is as wide as the pier; its cap leans back to the wall
                    let k = |y: f64| 1.0 - 0.86 * ((y - stop) / (tip - stop)).clamp(0.0, 1.0);
                    let (k0, k1) = (k(ys[j]), k(ys[j + 1]));
                    let over = if j == capped { 0.05 } else { 0.0 };
                    let (hw, len) = (s.pier * 0.5 + over, s.cutwater + over);
                    let split = r.span(0.4, 0.62);
                    let bond = r.pm(0.12);
                    // plan: x across, y out into the stream; two flanks and the tip
                    let edge = |t: f64, e: f64| v2(e * hw * (1.0 - t), len * t);
                    let plans = [
                        vec![
                            edge(0.0, -1.0),
                            v2(bond, 0.0),
                            v2(bond * (1.0 - split), len * split),
                            edge(split, -1.0),
                        ],
                        vec![
                            v2(bond, 0.0),
                            edge(0.0, 1.0),
                            edge(split, 1.0),
                            v2(bond * (1.0 - split), len * split),
                        ],
                        vec![
                            edge(split, -1.0),
                            edge(split, 1.0),
                            v2(0.05, len * 0.97),
                            v2(-0.05, len * 0.97),
                        ],
                    ];
                    for o in plans {
                        let (y0, y1) = (ys[j], ys[j + 1]);
                        let to = move |p: DVec3| {
                            let k = k0 + (k1 - k0) * ((p.z - y0) / (y1 - y0)).clamp(0.0, 1.0);
                            v3(c + side * p.x * k, p.z, side * (w + 0.0005 + p.y * k))
                        };
                        lay(
                            &mut m,
                            &o,
                            [y0, y1],
                            Dress {
                                wear: 0.03,
                                belly: 0.0,
                                both: true,
                            },
                            r.seed(),
                            Stuff::Granite,
                            &to,
                        );
                    }
                }
            }
        }
    }

    // ---- face walls of rubble, brought to courses at the springing ----
    let shape = Shape {
        arches: arches
            .iter()
            .map(|(c, q)| (v2(*c, s.spring), q + back))
            .collect(),
        top: &road,
    };
    for side in [-1.0, 1.0] {
        let ys = courses(r, -s.foot, top + 0.01, [0.17, 0.36], &[s.spring]);
        let first = ys
            .iter()
            .position(|y| (y - s.spring).abs() < 1e-9)
            .unwrap_or(0);
        let mut faces = rubble(r, [-half, half], &ys[first..], [0.26, 0.74], 0.028, &shape);
        for e in [-1.0, 1.0] {
            let (a, b) = (e * open, e * half);
            faces.extend(rubble(
                r,
                [a.min(b), a.max(b)],
                &ys[..=first],
                [0.26, 0.74],
                0.028,
                &shape,
            ));
        }
        for o in faces {
            let out = w + r.span(-0.012, 0.03);
            lay(
                &mut m,
                &o,
                [inner, out],
                field,
                r.seed(),
                Stuff::Granite,
                &|p| v3(p.x, p.y, side * p.z),
            );
        }
    }

    // ---- earth and rubble between the walls ----
    let under = |x: f64| road(x) - COBBLE;
    let shape = Shape {
        arches: arches
            .iter()
            .map(|(c, q)| (v2(*c, s.spring), q + s.ring[0]))
            .collect(),
        top: &under,
    };
    let ys = courses(r, -s.foot, top, [0.5, 0.75], &[s.spring]);
    let first = ys
        .iter()
        .position(|y| (y - s.spring).abs() < 1e-9)
        .unwrap_or(0);
    let mut fill = rubble(r, [-half, half], &ys[first..], [0.8, 1.2], 0.0, &shape);
    for e in [-1.0, 1.0] {
        let (a, b) = (e * (open + deep), e * half);
        fill.extend(rubble(
            r,
            [a.min(b), a.max(b)],
            &ys[..=first],
            [0.8, 1.2],
            0.0,
            &shape,
        ));
    }
    let lanes = ((inner * 2.0) / 1.1).ceil().max(1.0) as u32;
    for o in fill {
        for i in 0..lanes {
            let z = [0, 1].map(|k| -inner + 2.0 * inner * f64::from(i + k) / f64::from(lanes));
            let rows: Vec<Vec<DVec3>> = z
                .iter()
                .map(|z| o.iter().map(|q| q.extend(*z)).collect())
                .collect();
            let mut g = skin(&rows, true);
            join(&mut g, &lid(&rows[0], -DVec3::Z));
            join(&mut g, &lid(&rows[1], DVec3::Z));
            m.once(outward(g), Stuff::Earth);
        }
    }

    // ---- string course, parapet and copings follow the road ----
    let bent = |side: f64| move |p: DVec3| v3(p.x, s.road(p.x) + p.y, side * p.z);
    for side in [-1.0, 1.0] {
        let to = bent(side);
        let band = 0.13;
        for x in parts(r, -half, half, [0.55, 1.0]).windows(2) {
            let o = [v2(x[0], 0.0), v2(x[1], 0.0), v2(x[1], band), v2(x[0], band)];
            lay(
                &mut m,
                &o,
                [w - PARAPET, w + 0.10 + r.pm(0.012)],
                Dress {
                    wear: 0.025,
                    belly: 0.0,
                    both: false,
                },
                r.seed(),
                Stuff::Sandstone,
                &to,
            );
        }
        let ys = courses(r, band, band + s.parapet - 0.2, [0.17, 0.27], &[]);
        for o in rubble(
            r,
            [-half, half],
            &ys,
            [0.24, 0.62],
            0.02,
            &Shape {
                arches: vec![],
                top: &|_| 1.0e6,
            },
        ) {
            lay(
                &mut m,
                &o,
                [w - PARAPET - r.span(0.0, 0.015), w + r.span(0.0, 0.02)],
                Dress {
                    both: true,
                    belly: 0.015,
                    ..field
                },
                r.seed(),
                Stuff::Granite,
                &to,
            );
        }
        // rounded copings, each laid across the wall
        let (y, a) = (ys[ys.len() - 1], PARAPET * 0.5 + 0.05);
        for x in parts(r, -half, half, [0.34, 0.72]).windows(2) {
            let tall = r.span(0.19, 0.24);
            let o: Vec<DVec2> = [v2(-a, 0.0), v2(a, 0.0), v2(a, tall * 0.45)]
                .into_iter()
                .chain((1..6).map(|i| {
                    let t = PI * f64::from(i) / 6.0;
                    v2(a * 0.98 * t.cos(), tall * (0.45 + 0.55 * t.sin()))
                }))
                .chain([v2(-a, tall * 0.45)])
                .collect();
            let mid = w - PARAPET * 0.5;
            lay(
                &mut m,
                &o,
                [x[0], x[1]],
                Dress {
                    wear: 0.03,
                    belly: 0.0,
                    both: true,
                },
                r.seed(),
                Stuff::Sandstone,
                &|p| v3(p.z, s.road(p.z) + y + p.y, side * (mid + p.x)),
            );
        }
    }

    // ---- cobbles: a dozen stones, laid over and over ----
    m.bears = false;
    let shapes: Vec<(u32, DVec2)> = (0..14)
        .map(|_| {
            let size = v2(r.span(0.17, 0.26), r.span(0.12, 0.17));
            let n = 9;
            let o: Vec<DVec2> = (0..n)
                .map(|i| {
                    let a = TAU * f64::from(i) / f64::from(n);
                    let sq = |c: f64| c.signum() * c.abs().powf(0.55);
                    v2(sq(a.cos()) * size.x * 0.5, sq(a.sin()) * size.y * 0.5) * r.span(0.93, 1.0)
                })
                .collect();
            let [near, far] = rough_stone(
                &o,
                [-0.02, COBBLE - 0.02],
                Dress {
                    wear: 0.03,
                    belly: 0.012,
                    both: false,
                },
                r.seed(),
                &|p| v3(p.x, p.z, -p.y),
            );
            (
                m.shape_lods(
                    vec![
                        PieceLod {
                            mesh: near,
                            min_px: 22.0,
                        },
                        PieceLod {
                            mesh: far,
                            min_px: 0.0,
                        },
                    ],
                    Stuff::Granite,
                ),
                size,
            )
        })
        .collect();
    let side = w - PARAPET - 0.02;
    let mut x = -half + 0.1;
    while x < half - 0.1 {
        let mut z = -side + r.span(0.0, 0.06);
        while z < side - 0.08 {
            let (shape, size) = shapes[r.below(shapes.len())];
            // rows across the road, the long side of the stones too; ruts where the wheels ran
            let rut = [-0.62, 0.62]
                .iter()
                .map(|c| (-((z - c) / 0.16f64).powi(2)).exp())
                .sum::<f64>();
            let at = x + r.pm(0.012);
            let lean = ((road(at + 0.05) - road(at - 0.05)) / 0.1).atan();
            let t = DMat3::from_rotation_z(lean) * DMat3::from_rotation_y(PI * 0.5 + r.pm(0.10));
            m.place(
                shape,
                v3(
                    at,
                    road(at) - COBBLE - 0.004 - 0.018 * rut,
                    z + size.x * 0.5,
                ),
                t,
                DVec3::ONE,
            );
            z += size.x + 0.006;
        }
        x += 0.152;
    }
    m.storeys.push(Storey {
        outline: vec![v2(-half, -w), v2(half, -w), v2(half, w), v2(-half, w)],
        holes: vec![],
        elevation: 0.0,
        height: top + s.parapet,
    });
    Ok(m)
}

/// This file's line in the list of all landmarks.
pub const SET: &[Landmark] = &[Landmark {
    id: "stone_bridge",
    name: "Old stone bridge",
    place: "A stream in the woods",
    year: 1450,
    style: "Village masonry",
    build: || built(stone_bridge(&BridgeSpec::default())),
}];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_contacts::open_edges;

    #[test]
    fn a_bridge_stands_on_its_own_stones() {
        let s = BridgeSpec::default();
        let mut m = stone_bridge(&s).unwrap();
        assert!(
            m.pieces.len() > 4000 && m.pieces.len() < 20_000,
            "{} pieces",
            m.pieces.len()
        );
        let open = m.shapes.iter().filter(|s| open_edges(s) > 0).count();
        assert_eq!(open, 0, "every stone is closed");
        // nothing hangs in the openings
        for (c, r) in s.arches() {
            let middle = v3(c, s.spring + r * 0.5, 0.0);
            assert!(
                m.boxes()
                    .iter()
                    .all(|b| (b.center - middle).length() > r * 0.45),
                "the arch at {c} is clear"
            );
        }
        let left = m.make_solid(0.05);
        assert!(left.is_empty(), "{} stones hang in the air", left.len());
    }

    #[test]
    fn one_arch_and_the_same_twice() {
        let s = BridgeSpec {
            spans: vec![5.0],
            approach: 3.0,
            ..Default::default()
        };
        assert_eq!(stone_bridge(&s).unwrap(), stone_bridge(&s).unwrap());
        assert!(
            stone_bridge(&BridgeSpec { pier: 0.5, ..s })
                .unwrap_err()
                .contains("pier")
        );
    }
}
