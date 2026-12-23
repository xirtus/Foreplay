// SPDX-License-Identifier: MPL-2.0
//! Paris: the Eiffel Tower (`foreplay-polyamour::city_eiffel`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (English Wikipedia, "Eiffel Tower", and the operator's figures): a square base
//! of 125 m a side; the first floor at 57.6 m, the second at 115.7 m, the top floor at 276.1 m;
//! 300 m to the top of the structure and 330 m with the antennas; 18,038 wrought iron parts; four
//! decorative arches between the legs; a profile that narrows "basically exponentially" as the
//! wind loads demanded. The first floor platform is about 70.7 m square and the second about
//! 41 m (operator's figures). The inner edges of the legs, the panel rhythm and the sizes of the
//! members are estimated from photographs.
//!
//! The tower is built as four lattice legs whose four edges follow the profile, joined into one
//! shaft above the second floor. Each face of a leg is cut into panels; each panel is one piece
//! made of lattice girders (two flanges laced by a zigzag), as the smiths assembled them.
//! The centre is at the origin, Y = 0 is the ground, the legs stand on stone piers.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, lathe, soft_box, tube};
use crate::city_street::{v2, v3};
use crate::classical::{ClassicalError, check_size};
use crate::iron_glass::{Rolled, bar};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

/// Sizes in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct EiffelSpec {
    /// Side of the square over the outer feet of the legs.
    pub base: f64,
    /// Heights of the first, second and top floors.
    pub floors: [f64; 3],
    /// Top of the structure, and of the antennas.
    pub top: f64,
    pub antenna: f64,
    /// Half widths of the outer edge at the first, second and top floors.
    pub waist: [f64; 3],
    /// Where the four legs become one shaft.
    pub merge: f64,
    pub stuff: Stuff,
}

impl Default for EiffelSpec {
    fn default() -> Self {
        Self {
            base: 125.0,
            floors: [57.64, 115.73, 276.13],
            top: 300.0,
            antenna: 330.0,
            waist: [35.35, 20.48, 8.3],
            merge: 172.0,
            stuff: Stuff::PaintedSteel,
        }
    }
}

/// Monotone cubic through the points (Fritsch and Carlson), for profiles that must not wobble.
fn pchip(p: &[DVec2], x: f64) -> f64 {
    let n = p.len();
    if x <= p[0].x {
        return p[0].y;
    }
    if x >= p[n - 1].x {
        return p[n - 1].y;
    }
    let d: Vec<f64> = p
        .windows(2)
        .map(|w| (w[1].y - w[0].y) / (w[1].x - w[0].x))
        .collect();
    let mut m = vec![0.0; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        m[i] = if d[i - 1] * d[i] <= 0.0 {
            0.0
        } else {
            2.0 / (1.0 / d[i - 1] + 1.0 / d[i])
        };
    }
    let i = p.windows(2).position(|w| x <= w[1].x).unwrap_or(n - 2);
    let h = p[i + 1].x - p[i].x;
    let t = (x - p[i].x) / h;
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * p[i].y
        + (t3 - 2.0 * t2 + t) * h * m[i]
        + (-2.0 * t3 + 3.0 * t2) * p[i + 1].y
        + (t3 - t2) * h * m[i + 1]
}

/// The two profiles of a spec: half width of the outer edges and of the inner edges of the legs.
#[derive(Clone, Debug)]
pub struct Profile {
    outer: Vec<DVec2>,
    inner: Vec<DVec2>,
}

impl Profile {
    pub fn new(s: &EiffelSpec) -> Self {
        let [f1, f2, f3] = s.floors;
        let [w1, w2, w3] = s.waist;
        let half = s.base * 0.5;
        Self {
            outer: vec![
                v2(0.0, half),
                v2(f1, w1),
                v2(f2, w2),
                v2(s.merge, w2 * 0.66),
                v2(f3, w3),
                v2(s.top - 6.0, w3 * 0.55),
            ],
            inner: vec![
                v2(0.0, half * 0.592),
                v2(f1, w1 * 0.60),
                v2(f2, w2 * 0.48),
                v2(s.merge, 0.0),
            ],
        }
    }
    pub fn outer(&self, h: f64) -> f64 {
        pchip(&self.outer, h)
    }
    pub fn inner(&self, h: f64) -> f64 {
        pchip(&self.inner, h).max(0.0)
    }
}

/// A lattice girder from `a` to `b`: two flanges `depth` apart along `u` (in the face), laced by a
/// zigzag; `n` is the face normal. Coarser levels drop the lacing, then become one flat bar.
fn girder(m: &mut PieceMesh, a: DVec3, b: DVec3, u: DVec3, n: DVec3, depth: f64, level: u32) {
    let w = (depth * 0.15).clamp(0.05, 0.26);
    if level >= 2 {
        join(m, &bar(Rolled::Flat(depth + w, w * 0.6), a, b, n));
        return;
    }
    let off = u * depth * 0.5;
    let fl = Rolled::Flat(w, w * 0.22);
    join(m, &bar(fl, a + off, b + off, n));
    join(m, &bar(fl, a - off, b - off, n));
    if level == 1 {
        return;
    }
    let len = a.distance(b);
    let k = (len / (depth * 0.9)).round().max(1.0) as usize;
    let lace = Rolled::Flat(w * 0.5, w * 0.16);
    for i in 0..k {
        let t0 = i as f64 / k as f64;
        let t1 = (i as f64 + 1.0) / k as f64;
        let (p, q) = if i % 2 == 0 {
            (a.lerp(b, t0) - off, a.lerp(b, t1) + off)
        } else {
            (a.lerp(b, t0) + off, a.lerp(b, t1) - off)
        };
        join(m, &bar(lace, p, q, n));
    }
}

/// One face panel between corners at the bottom (`a0`, `b0`) and top (`a1`, `b1`): a strut along
/// the bottom, crossed diagonal girders and smaller struts from the crossing to the sides.
fn panel(c: [DVec3; 4], out: DVec3, scale: f64, level: u32) -> PieceMesh {
    let [a0, b0, b1, a1] = c;
    let mut m = PieceMesh::default();
    let n = (b0 - a0).cross(a1 - a0).normalize_or(out);
    let n = if n.dot(out) < 0.0 { -n } else { n };
    let d = scale;
    let inplane = |p: DVec3, q: DVec3| n.cross(q - p).normalize_or(DVec3::Y);
    girder(&mut m, a0, b0, inplane(a0, b0), n, d, level);
    girder(&mut m, a0, b1, inplane(a0, b1), n, d * 0.8, level);
    girder(&mut m, b0, a1, inplane(b0, a1), n, d * 0.8, level);
    if level == 0 {
        // a strut at half height, and smaller crossed bars in the four triangles round the crossing
        let mid = (a0 + b0 + a1 + b1) * 0.25;
        let (l, r) = ((a0 + a1) * 0.5, (b0 + b1) * 0.5);
        girder(&mut m, l, mid, inplane(l, mid), n, d * 0.45, 1);
        girder(&mut m, mid, r, inplane(mid, r), n, d * 0.45, 1);
        let thin = Rolled::Flat(d * 0.07, d * 0.025);
        for (p, q, o) in [(a0, b0, mid), (b0, b1, mid), (b1, a1, mid), (a1, a0, mid)] {
            let (pm, qm) = (p.lerp(o, 0.5), q.lerp(o, 0.5));
            join(&mut m, &bar(thin, p.lerp(q, 0.5), pm, n));
            join(&mut m, &bar(thin, p.lerp(q, 0.5), qm, n));
        }
    }
    m
}

/// The chord of a leg edge from `a` to `b`: four angles at the corners of a square box `w` wide
/// laced on each face, solid when seen from far.
fn chord(a: DVec3, b: DVec3, w: f64, level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    let d = (b - a).normalize_or(DVec3::Y);
    let x = d.cross(DVec3::Z).normalize_or(DVec3::X);
    let z = x.cross(d).normalize();
    if level >= 2 {
        join(&mut m, &bar(Rolled::Flat(w, w), a, b, z));
        return m;
    }
    let h = w * 0.5;
    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let o = x * sx * h + z * sz * h;
        join(
            &mut m,
            &bar(Rolled::Flat(w * 0.22, w * 0.22), a + o, b + o, z),
        );
    }
    if level == 0 {
        for (u, v) in [(x, z), (z, x)] {
            for s in [-1.0, 1.0] {
                let o = v * s * h;
                let k = (a.distance(b) / (w * 0.9)).round().max(1.0) as usize;
                for i in 0..k {
                    let (t0, t1) = (i as f64 / k as f64, (i + 1) as f64 / k as f64);
                    let e = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let p = a.lerp(b, t0) + o - u * e * h;
                    let q = a.lerp(b, t1) + o + u * e * h;
                    join(&mut m, &bar(Rolled::Flat(w * 0.1, w * 0.03), p, q, v * s));
                }
            }
        }
    }
    m
}

fn add(m: &mut BuildingModel, make: impl Fn(u32) -> PieceMesh, px: [f32; 2], stuff: Stuff) {
    let lods = vec![
        PieceLod {
            mesh: make(0),
            min_px: px[0],
        },
        PieceLod {
            mesh: make(1),
            min_px: px[1],
        },
        PieceLod {
            mesh: make(2),
            min_px: 0.0,
        },
    ];
    let s = m.shape_lods(lods, stuff);
    m.place(s, DVec3::ZERO, bevy_math::DMat3::IDENTITY, DVec3::ONE);
}

/// Heights of the panel lines from `from` to `to`, about `step(h)` apart, passing through `keep`.
fn lines(from: f64, to: f64, keep: &[f64], step: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut stops: Vec<f64> = vec![from];
    stops.extend(
        keep.iter()
            .copied()
            .filter(|k| *k > from + 1.0 && *k < to - 1.0),
    );
    stops.push(to);
    let mut out = vec![from];
    for w in stops.windows(2) {
        let mut h = w[0];
        while h < w[1] - 0.5 {
            let n = ((w[1] - h) / step(h)).ceil().max(1.0);
            let s = (w[1] - h) / n;
            h += s;
            out.push(h.min(w[1]));
        }
    }
    out
}

/// Builds the Eiffel Tower.
pub fn eiffel_tower(s: &EiffelSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("base", s.base, 40.0, 250.0)?;
    check_size("top", s.top, s.floors[2] + 10.0, s.floors[2] * 1.3)?;
    check_size(
        "second floor",
        s.floors[1],
        s.floors[0] + 10.0,
        s.merge - 10.0,
    )?;
    check_size("merge", s.merge, s.floors[1] + 10.0, s.floors[2] - 10.0)?;
    let pr = Profile::new(s);
    let st = s.stuff;
    let k = s.base / 125.0;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let pier = 2.2 * k;
    let corner = |sx: f64, sz: f64, a: bool, b: bool, h: f64| {
        let f = |o: bool| if o { pr.outer(h) } else { pr.inner(h) };
        v3(sx * f(a), pier + h, sz * f(b))
    };
    let [f1, f2, f3] = s.floors;

    // ---- stone piers under the four feet of each leg ----
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        for (a, b) in [(false, false), (true, false), (true, true), (false, true)] {
            let c = corner(sx, sz, a, b, 0.0);
            let r = 3.0 * k;
            m.block(
                v3(c.x - r, -0.5, c.z - r),
                v3(c.x + r, pier, c.z + r),
                0.04,
                Stuff::Limestone,
            );
            m.block(
                v3(c.x - r - 0.3, pier - 0.35, c.z - r - 0.3),
                v3(c.x + r + 0.3, pier, c.z + r + 0.3),
                0.03,
                Stuff::Limestone,
            );
        }
    }

    // ---- the four legs ----
    let leg_lines = lines(0.0, s.merge, &[f1, f2], |h| {
        ((pr.outer(h) - pr.inner(h)) * 0.62).clamp(4.0 * k, 13.0 * k)
    });
    let chord_w = |h: f64| (1.6 - h / s.top) * k;
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        for w in leg_lines.windows(2) {
            let (h0, h1) = (w[0], w[1]);
            // edges: inner-inner ends at the merge, the others run on
            for (a, b) in [(false, false), (true, false), (true, true), (false, true)] {
                let (p, q) = (corner(sx, sz, a, b, h0), corner(sx, sz, a, b, h1));
                let cw = chord_w(h0);
                add(&mut m, |l| chord(p, q, cw, l), [140.0, 30.0], st);
            }
            // faces: two outer, two inner
            let faces = [
                ((true, false), (true, true), v3(sx, 0.0, 0.0)),
                ((false, true), (true, true), v3(0.0, 0.0, sz)),
                ((false, false), (false, true), v3(-sx, 0.0, 0.0)),
                ((false, false), (true, false), v3(0.0, 0.0, -sz)),
            ];
            let depth = (0.9 + 0.06 * (pr.outer(h0) - pr.inner(h0))) * k;
            for ((a0, b0), (a1, b1), out) in faces {
                let c = [
                    corner(sx, sz, a0, b0, h0),
                    corner(sx, sz, a1, b1, h0),
                    corner(sx, sz, a1, b1, h1),
                    corner(sx, sz, a0, b0, h1),
                ];
                if c[0].distance(c[1]) < 0.5 {
                    continue;
                }
                add(
                    &mut m,
                    |l| panel(c, out, depth.min(2.2 * k), l),
                    [120.0, 25.0],
                    st,
                );
            }
        }
    }

    // ---- the shaft above the merge: four outer edges, four faces ----
    let shaft_lines = lines(s.merge, f3, &[], |h| {
        (pr.outer(h) * 1.1).clamp(3.0 * k, 11.0 * k)
    });
    let edge = |sx: f64, sz: f64, h: f64| v3(sx * pr.outer(h), pier + h, sz * pr.outer(h));
    let quads = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
    for w in shaft_lines.windows(2) {
        let (h0, h1) = (w[0], w[1]);
        for (i, &(sx, sz)) in quads.iter().enumerate() {
            let (p, q) = (edge(sx, sz, h0), edge(sx, sz, h1));
            let cw = chord_w(h0) * 0.85;
            add(&mut m, |l| chord(p, q, cw, l), [140.0, 30.0], st);
            let (tx, tz) = quads[(i + 1) % 4];
            let out = v3(sx + tx, 0.0, sz + tz).normalize();
            let c = [
                edge(sx, sz, h0),
                edge(tx, tz, h0),
                edge(tx, tz, h1),
                edge(sx, sz, h1),
            ];
            let depth = (0.6 + 0.05 * pr.outer(h0)) * k;
            add(&mut m, |l| panel(c, out, depth, l), [120.0, 25.0], st);
        }
    }

    // ---- the four decorative arches between the legs, under the first floor ----
    let crown = f1 - 6.6 * k;
    let spring = f1 * 0.31;
    for side in 0..4 {
        let yaw = side as f64 * PI * 0.5;
        let (s_, c_) = yaw.sin_cos();
        let rot = |p: DVec3| v3(p.x * c_ + p.z * s_, p.y, -p.x * s_ + p.z * c_);
        let z = (pr.inner(f1 * 0.7) + pr.outer(f1 * 0.7)) * 0.5;
        let a = pr.inner(spring) + 0.8 * k;
        let b = crown - spring;
        let deep = 2.3 * k;
        let segs = 12;
        for g in 0..segs {
            let (t0, t1) = (
                PI * f64::from(g) / f64::from(segs),
                PI * f64::from(g + 1) / f64::from(segs),
            );
            let make = |l: u32| {
                let mut mesh = PieceMesh::default();
                let pt = |t: f64, e: f64| {
                    let (x, y) = (
                        (a + e) * t.cos(),
                        (b + e).min(crown - spring + e * 0.25) * t.sin(),
                    );
                    rot(v3(x, pier + spring + y, z))
                };
                let n = rot(DVec3::Z);
                let k8 = 6;
                for (e, w) in [(0.0, 0.34 * k), (deep, 0.26 * k)] {
                    let arc: Vec<DVec3> = (0..=k8)
                        .map(|i| pt(t0 + (t1 - t0) * f64::from(i) / f64::from(k8), e))
                        .collect();
                    for q in arc.windows(2) {
                        join(&mut mesh, &bar(Rolled::Flat(w, w * 0.35), q[0], q[1], n));
                    }
                }
                if l < 2 {
                    let lace = Rolled::Flat(0.12 * k, 0.04 * k);
                    let parts = 4;
                    for i in 0..parts {
                        let ta = t0 + (t1 - t0) * f64::from(i) / f64::from(parts);
                        let tb = t0 + (t1 - t0) * f64::from(i + 1) / f64::from(parts);
                        join(&mut mesh, &bar(lace, pt(ta, 0.0), pt(ta, deep), n));
                        join(&mut mesh, &bar(lace, pt(ta, 0.0), pt(tb, deep), n));
                        if l == 0 {
                            let c = (pt(ta, 0.0) + pt(tb, deep)) * 0.5;
                            let ring: Vec<DVec3> = (0..=10)
                                .map(|j| {
                                    let q = 2.0 * PI * f64::from(j) / 10.0;
                                    c + rot(v3(q.cos(), q.sin(), 0.0)) * 0.32 * k
                                })
                                .collect();
                            join(&mut mesh, &tube(&ring, 0.04 * k, 4));
                        }
                    }
                }
                mesh
            };
            add(&mut m, make, [100.0, 20.0], st);
        }
    }

    // ---- floors: decks, deep girders round them, railings ----
    let deck = |m: &mut BuildingModel, h: f64, outer: f64, hole: f64, girder_h: f64| {
        let y = pier + h;
        let t = 0.35 * k;
        let n = ((outer * 2.0) / (6.0 * k)).round().max(2.0) as usize;
        let size = outer * 2.0 / n as f64;
        for i in 0..n {
            for j in 0..n {
                let (x0, z0) = (-outer + size * i as f64, -outer + size * j as f64);
                let (cx, cz) = (x0 + size * 0.5, z0 + size * 0.5);
                if cx.abs() < hole && cz.abs() < hole {
                    continue;
                }
                m.block(
                    v3(x0 + 0.002, y - t, z0 + 0.002),
                    v3(x0 + size - 0.002, y, z0 + size - 0.002),
                    0.01,
                    Stuff::Timber,
                );
            }
        }
        // the girder belt round the outside, in panels with arched openings
        for side in 0..4 {
            let yaw = side as f64 * PI * 0.5;
            let (s_, c_) = yaw.sin_cos();
            let rot = |p: DVec3| v3(p.x * c_ + p.z * s_, p.y, -p.x * s_ + p.z * c_);
            let bays = ((outer * 2.0) / (4.5 * k)).round().max(2.0) as usize;
            let bw = outer * 2.0 / bays as f64;
            for b in 0..bays {
                let x0 = -outer + bw * b as f64;
                let make = |l: u32| {
                    let mut g = PieceMesh::default();
                    let z = outer + 0.4 * k;
                    let (yb, yt) = (y - girder_h, y + 0.2 * k);
                    let p = |x: f64, yy: f64| rot(v3(x, yy, z));
                    let f = Rolled::Flat(0.35 * k, 0.12 * k);
                    join(&mut g, &bar(f, p(x0, yb), p(x0 + bw, yb), rot(DVec3::Z)));
                    join(&mut g, &bar(f, p(x0, yt), p(x0 + bw, yt), rot(DVec3::Z)));
                    join(&mut g, &bar(f, p(x0, yb), p(x0, yt), rot(DVec3::Z)));
                    if l < 2 {
                        // round arch in the panel and a ring in each spandrel
                        let r = bw * 0.38;
                        let cy = yb + (yt - yb) * 0.42;
                        let arc: Vec<DVec3> = (0..=16)
                            .map(|i| {
                                let a = PI * f64::from(i) / 16.0;
                                p(x0 + bw * 0.5 + r * a.cos(), cy + r * a.sin())
                            })
                            .collect();
                        join(&mut g, &tube(&arc, 0.07 * k, 5));
                        for e in [-1.0, 1.0] {
                            join(
                                &mut g,
                                &tube(
                                    &[p(x0 + bw * 0.5 + e * r, yb), p(x0 + bw * 0.5 + e * r, cy)],
                                    0.07 * k,
                                    5,
                                ),
                            );
                        }
                        if l == 0 {
                            for e in [0.1, 0.9] {
                                let c = v2(x0 + bw * e, yt - (yt - cy - r) * 0.5 - 0.1 * k);
                                let ring: Vec<DVec3> = (0..=12)
                                    .map(|i| {
                                        let a = 2.0 * PI * f64::from(i) / 12.0;
                                        p(c.x + 0.28 * k * a.cos(), c.y + 0.28 * k * a.sin())
                                    })
                                    .collect();
                                join(&mut g, &tube(&ring, 0.05 * k, 4));
                            }
                        }
                    }
                    g
                };
                add(m, make, [90.0, 20.0], st);
            }
            // railing on the deck edge
            let rail_make = |l: u32| {
                let mut g = PieceMesh::default();
                let z = outer + 0.2 * k;
                let p = |x: f64, yy: f64| rot(v3(x, yy, z));
                join(
                    &mut g,
                    &tube(
                        &[p(-outer, y + 1.1 * k), p(outer, y + 1.1 * k)],
                        0.035 * k,
                        6,
                    ),
                );
                join(
                    &mut g,
                    &tube(
                        &[p(-outer, y + 0.15 * k), p(outer, y + 0.15 * k)],
                        0.025 * k,
                        5,
                    ),
                );
                if l < 2 {
                    let n = (outer * 2.0 / (0.6 * k)).round() as usize;
                    for i in 0..=n {
                        let x = -outer + outer * 2.0 * i as f64 / n as f64;
                        join(&mut g, &tube(&[p(x, y), p(x, y + 1.1 * k)], 0.018 * k, 4));
                    }
                }
                g
            };
            let b = m.bears;
            m.bears = false;
            add(m, rail_make, [60.0, 15.0], st);
            m.bears = b;
        }
        m.storeys.push(Storey {
            outline: vec![
                v2(-outer, -outer),
                v2(outer, -outer),
                v2(outer, outer),
                v2(-outer, outer),
            ],
            holes: vec![vec![
                v2(-hole, -hole),
                v2(-hole, hole),
                v2(hole, hole),
                v2(hole, -hole),
            ]],
            elevation: y,
            height: 4.0 * k,
        });
    };
    deck(
        &mut m,
        f1,
        pr.outer(f1) + 0.6 * k,
        pr.inner(f1) * 0.62,
        6.5 * k,
    );
    deck(
        &mut m,
        f2,
        pr.outer(f2) + 0.4 * k,
        pr.inner(f2) * 0.5,
        3.4 * k,
    );

    // pavilions on the first floor: glass halls along each side, between the legs
    for side in 0..4 {
        let yaw = side as f64 * PI * 0.5;
        let (s_, c_) = yaw.sin_cos();
        let (len, deep) = (pr.inner(f1) * 1.2, 6.0 * k);
        let z0 = pr.outer(f1) - deep - 1.2 * k;
        let y = pier + f1;
        let rot = |p: DVec3| v3(p.x * c_ + p.z * s_, p.y, -p.x * s_ + p.z * c_);
        let bays = (len * 2.0 / (3.0 * k)).round().max(2.0) as usize;
        for b in 0..bays {
            let x0 = -len + 2.0 * len * b as f64 / bays as f64;
            let x1 = x0 + 2.0 * len / bays as f64;
            let p = |x: f64, yy: f64, z: f64| rot(v3(x, yy, z));
            let mut g = PieceMesh::default();
            join(
                &mut g,
                &bar(
                    Rolled::Flat(0.25 * k, 0.25 * k),
                    p(x0, y, z0 + deep),
                    p(x0, y + 4.2 * k, z0 + deep),
                    rot(DVec3::Z),
                ),
            );
            m.once(g, st);
            let glass = soft_box(DVec3::ZERO, v3(x1 - x0 - 0.26 * k, 3.4 * k, 0.03), 0.002);
            let gid = m.shape(glass, Stuff::Glass);
            let b_ = m.bears;
            m.bears = false;
            m.place(
                gid,
                p(x0 + 0.13 * k, y + 0.5 * k, z0 + deep - 0.05),
                bevy_math::DMat3::from_rotation_y(yaw),
                DVec3::ONE,
            );
            m.bears = b_;
        }
        let a = rot(v3(-len, y + 4.2 * k, z0));
        let b = rot(v3(len, y + 4.6 * k, z0 + deep + 0.3 * k));
        m.block(a.min(b), a.max(b), 0.05, Stuff::Zinc);
    }

    // ---- top floor: a closed cabin of two levels, the campanile and the antennas ----
    let y3 = pier + f3;
    let c = pr.outer(f3) + 0.3 * k;
    let t = 0.3 * k;
    crate::city_street::bays(
        &mut m,
        v3(-c, y3 - t, -c),
        v3(c, y3, c),
        0.02,
        Stuff::Timber,
        6.0 * k,
    );
    for lvl in 0..2 {
        let yb = y3 + lvl as f64 * 3.2 * k;
        let r = c - 1.2 * k * lvl as f64;
        for side in 0..4 {
            let yaw = side as f64 * PI * 0.5;
            let (s_, c_) = yaw.sin_cos();
            let rot = |p: DVec3| v3(p.x * c_ + p.z * s_, p.y, -p.x * s_ + p.z * c_);
            let n = ((2.0 * r) / (1.6 * k)).round().max(2.0) as usize;
            for i in 0..n {
                let x0 = -r + 2.0 * r * i as f64 / n as f64;
                let a = rot(v3(x0, yb, r - 0.1));
                let b = rot(v3(x0 + 0.14 * k, yb + 3.0 * k, r + 0.06));
                m.block(a.min(b), a.max(b), 0.01, st);
                let g = soft_box(
                    DVec3::ZERO,
                    v3(2.0 * r / n as f64 - 0.15 * k, 2.2 * k, 0.02),
                    0.002,
                );
                let gid = m.shape(g, Stuff::Glass);
                let bb = m.bears;
                m.bears = false;
                m.place(
                    gid,
                    rot(v3(x0 + 0.14 * k, yb + 0.7 * k, r - 0.02)),
                    bevy_math::DMat3::from_rotation_y(yaw),
                    DVec3::ONE,
                );
                m.bears = bb;
            }
        }
        crate::city_street::bays(
            &mut m,
            v3(-r - 0.2 * k, yb + 3.0 * k, -r - 0.2 * k),
            v3(r + 0.2 * k, yb + 3.2 * k, r + 0.2 * k),
            0.02,
            st,
            6.0 * k,
        );
    }
    // campanile: four arched ribs over the cabin to a lantern
    let yc = y3 + 6.4 * k;
    let top = pier + s.top;
    let r = c - 2.0 * k;
    for i in 0..4 {
        let a = PI * 0.25 + PI * 0.5 * f64::from(i);
        let foot = v3(a.cos() * r * 1.41, yc, a.sin() * r * 1.41);
        let head = v3(a.cos() * 1.2 * k, top - 6.0 * k, a.sin() * 1.2 * k);
        let mid = (foot + head) * 0.5 + v3(a.cos(), 0.0, a.sin()) * 1.6 * k;
        let pts: Vec<DVec3> = (0..=10)
            .map(|j| {
                let t = f64::from(j) / 10.0;
                foot * (1.0 - t) * (1.0 - t) + mid * 2.0 * t * (1.0 - t) + head * t * t
            })
            .collect();
        m.once(tube(&pts, 0.35 * k, 6), st);
    }
    let lantern = [
        v2(2.0 * k, 0.0),
        v2(2.0 * k, 3.0 * k),
        v2(1.6 * k, 3.4 * k),
        v2(1.2 * k, 5.0 * k),
        v2(0.4 * k, 6.0 * k),
        v2(0.0, 6.2 * k),
    ];
    let lid = m.shape(lathe(&lantern, DVec3::ZERO, 16), st);
    m.stand(lid, v3(0.0, top - 6.0 * k, 0.0), 0.0);
    let mast = [
        (s.antenna - s.top) * 0.45,
        (s.antenna - s.top) * 0.35,
        (s.antenna - s.top) * 0.2,
    ];
    let mut y = top;
    let mut rr = 0.55 * k;
    m.bears = false;
    for l in mast {
        m.once(
            tube(&[v3(0.0, y, 0.0), v3(0.0, y + l, 0.0)], rr, 8),
            Stuff::Steel,
        );
        y += l;
        rr *= 0.6;
    }
    m.bears = true;
    Ok(m)
}

/// The Eiffel Tower as the near version for breaking: every flange, lacing bar, chord angle,
/// arch rib, deck plank and rail its own closed piece of puddled iron (about 40,000 pieces), with
/// the rivet heads kept on the member they hold. Flanges, chord angles and ribs carry the load;
/// the lacing and the small struts hang on them. [`eiffel_tower`] stays the light far version.
pub fn eiffel_tower_pieces(s: &EiffelSpec) -> Result<BuildingModel, ClassicalError> {
    Ok(crate::take_apart::apart_with(
        &eiffel_tower(s)?,
        |_| false,
        0.6,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tower_has_the_published_sizes() {
        let s = EiffelSpec::default();
        let p = Profile::new(&s);
        // 125 m base, first floor platform about 70.7 m square, second about 41 m
        assert!((p.outer(0.0) * 2.0 - 125.0).abs() < 0.1);
        assert!((p.outer(s.floors[0]) * 2.0 - 70.7).abs() < 1.4);
        assert!((p.outer(s.floors[1]) * 2.0 - 41.0).abs() < 0.8);
        let m = eiffel_tower(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        assert!((hi.y - 2.2 - 330.0).abs() < 3.0, "top {}", hi.y);
        assert!((hi.x - lo.x - 125.0).abs() < 8.0, "base {}", hi.x - lo.x);
        assert!(m.pieces.len() < 40_000, "{}", m.pieces.len());
        // the profile only narrows going up
        let mut last = f64::MAX;
        for i in 0..300 {
            let w = p.outer(f64::from(i));
            assert!(w <= last + 1e-9);
            last = w;
        }
    }

    #[test]
    fn smaller_tower_builds() {
        let s = EiffelSpec {
            base: 75.0,
            floors: [35.0, 70.0, 165.0],
            top: 180.0,
            antenna: 195.0,
            waist: [21.0, 12.3, 5.0],
            merge: 104.0,
            ..Default::default()
        };
        eiffel_tower(&s).unwrap();
    }

    #[test]
    fn every_member_is_its_own_closed_piece() {
        let m = eiffel_tower_pieces(&EiffelSpec::default()).unwrap();
        assert!(
            m.pieces.len() > 20_000 && m.pieces.len() <= 60_000,
            "{} pieces",
            m.pieces.len()
        );
        let mut open = 0;
        for s in &m.shapes {
            let f = crate::take_apart::solid_fault(&s.lods[0].mesh);
            assert_eq!(f.lumps, 1, "a piece holds several parts");
            open += usize::from(f.open_edges > 0);
        }
        assert!(open <= 1, "{open} open shapes");
        let light = eiffel_tower(&EiffelSpec::default()).unwrap();
        let (a, b) = (light.bounds().unwrap(), m.bounds().unwrap());
        assert!(
            a.0.distance(b.0) < 0.01 && a.1.distance(b.1) < 0.01,
            "taking apart moved the tower"
        );
    }
}
