// SPDX-License-Identifier: MPL-2.0
//! Outside and woodwork of a Queen Anne house of about 1890: slate roofs with patterned bands,
//! fish-scale and diamond shingles, bargeboards, brackets, finials and iron cresting, a porch
//! with turned posts and spindles, tall panelled doors and open fires.

use crate::dress::{HALF, at, knobs, raised, wall_pen};
use crate::look::Look;
use crate::masonry::{self, Cladding};
use crate::mesh::{HouseMesh, P, Pen};
use crate::{craft, dress};
use bevy_math::{Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;
use foreplay_hometown::pitched::{self, Face, Rim};
use std::f32::consts::{FRAC_PI_2, PI};

type C = [f32; 3];

/// Deck and underlay above the plane the rafters stand on, and how far that plane lies under the
/// top of the wall. The same as in the frame.
const LIFT: f32 = 0.184 + 0.012 + 0.001;
const SEAT: f32 = 0.05;
/// Between the standing seams of a tin roof.
const SEAM: f64 = 0.46;
const IRON: C = [0.020, 0.020, 0.022];

/// Dark stain of the doors and trim.
pub(crate) fn stain(b: &Building) -> C {
    [
        [0.205, 0.098, 0.046],
        [0.150, 0.070, 0.036],
        [0.270, 0.135, 0.060],
    ][(b.seed % 3) as usize]
}

pub(crate) fn scheme(b: &Building) -> dress::Scheme {
    // boards, shingles, trim, doors and sashes, slate
    const S: [[C; 5]; 5] = [
        [
            [0.285, 0.335, 0.225],
            [0.430, 0.225, 0.085],
            [0.700, 0.620, 0.440],
            [0.190, 0.032, 0.026],
            [0.120, 0.125, 0.140],
        ],
        [
            [0.215, 0.290, 0.350],
            [0.120, 0.180, 0.235],
            [0.760, 0.720, 0.610],
            [0.170, 0.030, 0.035],
            [0.135, 0.125, 0.130],
        ],
        [
            [0.610, 0.440, 0.185],
            [0.330, 0.115, 0.060],
            [0.780, 0.735, 0.610],
            [0.040, 0.085, 0.060],
            [0.115, 0.125, 0.125],
        ],
        [
            [0.420, 0.215, 0.175],
            [0.235, 0.075, 0.070],
            [0.720, 0.650, 0.520],
            [0.050, 0.070, 0.060],
            [0.125, 0.130, 0.140],
        ],
        [
            [0.330, 0.270, 0.365],
            [0.170, 0.130, 0.225],
            [0.760, 0.715, 0.640],
            [0.055, 0.075, 0.085],
            [0.110, 0.115, 0.130],
        ],
    ];
    let i = b.seed as usize;
    let [siding, belt, trim, accent, roof] = S[(i + 4) % 5];
    dress::Scheme {
        era: b.era,
        siding,
        accent,
        roof,
        trim,
        belt,
        counter: [0.62, 0.58, 0.52],
        cabinet: [[0.46, 0.49, 0.40], [0.70, 0.66, 0.55]][i % 2],
        oak: [[0.36, 0.185, 0.080], [0.42, 0.235, 0.105]][i % 2],
        cladding: Cladding::Siding,
        clay: if b.usage == Usage::Shop {
            [masonry::RED, masonry::BUFF, masonry::PLUM][i % 3].even(0.55)
        } else {
            [masonry::RED, masonry::PLUM][i % 2]
        },
        trade: crate::mainstreet::trade(b),
    }
}

fn f32s(poly: &[P2]) -> Vec<P> {
    poly.iter().map(|p| p.map(|v| v as f32)).collect()
}

/// Shape of the end of a shingle that shows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Butt {
    Square,
    Scale,
    Diamond,
}

/// One course of shingles or slates.
struct Course {
    butt: Butt,
    look: Look,
    color: C,
}

/// Lays shingles over convex `pieces` in X and Y, courses up along Y counted from `from`.
fn shingles(
    p: &mut Pen,
    pieces: &[Vec<P2>],
    from: f64,
    show: f64,
    wide: f64,
    thick: f32,
    course: &dyn Fn(i64) -> Course,
) {
    let (lo, hi) = pieces
        .iter()
        .flatten()
        .fold(([f64::MAX; 2], [f64::MIN; 2]), |(a, b), q| {
            (
                [a[0].min(q[0]), a[1].min(q[1])],
                [b[0].max(q[0]), b[1].max(q[1])],
            )
        });
    if lo[0] > hi[0] {
        return;
    }
    let deep = show * 1.30;
    let lean = Quat::from_rotation_x(-(thick / show as f32).atan());
    let boxes: Vec<(P2, P2)> = pieces.iter().map(|q| bounds(q)).collect();
    let first = ((lo[1] - from) / show).floor() as i64;
    let last = ((hi[1] - from) / show).ceil() as i64;
    for r in first..last {
        let c = course(r);
        let v = from + show * r as f64;
        let mut q = p.within(Vec3::new(0.0, v as f32, thick), lean);
        let shift = if r.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
        let n0 = (lo[0] / wide - shift).floor() as i64;
        let n1 = (hi[0] / wide - shift).ceil() as i64;
        for i in n0..n1 {
            let jog = |k: i64| {
                if c.butt == Butt::Square {
                    let s = (k as u32).wrapping_mul(7919) ^ (r as u32).wrapping_mul(104_729);
                    0.16 * (f64::from(q.chance(s)) - 0.5)
                } else {
                    0.0
                }
            };
            let (a, z) = (
                (i as f64 + shift + jog(i)) * wide + 0.0012,
                (i as f64 + 1.0 + shift + jog(i + 1)) * wide - 0.0012,
            );
            let (w, m) = (z - a, (a + z) / 2.0);
            let slip = 0.006 * f64::from(q.chance((i * 31 + r * 17) as u32));
            let unit: Vec<P2> = match c.butt {
                Butt::Square => vec![[a, slip], [z, slip], [z, deep], [a, deep]],
                Butt::Scale => {
                    let r = w / 2.0;
                    let mut u: Vec<P2> = (0..=8)
                        .map(|k| {
                            let t = std::f64::consts::PI * f64::from(k) / 8.0;
                            [m - r * t.cos(), r * 0.94 * (1.0 - t.sin())]
                        })
                        .collect();
                    u.extend([[z, deep], [a, deep]]);
                    u
                }
                Butt::Diamond => vec![
                    [m - w * 0.06, 0.0],
                    [m + w * 0.06, 0.0],
                    [z, show * 0.62],
                    [z, deep],
                    [a, deep],
                    [a, show * 0.62],
                ],
            };
            let there: Vec<P2> = unit.iter().map(|u| [u[0], u[1] + v]).collect();
            for (piece, (l, h)) in pieces.iter().zip(&boxes) {
                if z < l[0] || a > h[0] || v + deep < l[1] || v > h[1] {
                    continue;
                }
                let cut = pitched::common(&there, piece);
                if cut.len() < 3 || signed_area(&cut) < 4e-5 {
                    continue;
                }
                let cut: Vec<P> = cut
                    .iter()
                    .map(|c| [c[0] as f32, (c[1] - v) as f32])
                    .collect();
                let tone = 0.80 + 0.38 * q.chance((i * 13 + r * 57) as u32);
                q.prism(c.look, c.color.map(|k| k * tone), &cut, 0.0, thick);
            }
        }
    }
}

// ------------------------------------------------------------------ walls

/// Heights between which a storey wears patterned shingles instead of boards.
pub(crate) fn belts(b: &Building, s: usize) -> Vec<[f32; 2]> {
    match (b.era, s) {
        (Era::Modern, _) | (_, 0) => Vec::new(),
        (_, 1) => vec![[0.0, 0.555]],
        _ => vec![[0.0, 0.655]],
    }
}

/// Turn of a wall at its ends as the cut of a moulding, from how far the boards run past it.
fn mitre(u: [f32; 2], len: f32) -> [P; 2] {
    [[-u[0] / HALF, 0.0], [-(u[1] - len) / HALF, 0.0]]
}

/// Fish scales with a row of diamonds between two mouldings, along one wall.
pub(crate) fn belt(pen: &mut Pen, wall: &Wall, u: [f32; 2], z: &[f32; 2], sch: &dress::Scheme) {
    let mut pieces = vec![rect(
        f64::from(u[0]),
        f64::from(z[0]) - 0.02,
        f64::from(u[1]),
        f64::from(z[1]),
    )];
    for o in &wall.openings {
        let hole = rect(
            o.along - o.width / 2.0 - 0.085,
            o.sill - 0.05,
            o.along + o.width / 2.0 + 0.085,
            o.sill + o.height + 0.12,
        );
        pieces = pitched::without(pieces, &pitched::sides(&hole, 0.0));
    }
    let mut p = pen.within(
        Vec3::new(0.0, -HALF - 0.004, 0.0),
        Quat::from_rotation_x(FRAC_PI_2),
    );
    let (belt, accent) = (sch.belt, sch.trim);
    shingles(
        &mut p,
        &pieces,
        f64::from(z[0]) - 0.02,
        0.105,
        0.130,
        0.012,
        &|r| Course {
            butt: if r == 2 { Butt::Diamond } else { Butt::Scale },
            look: Look::Paint,
            color: if r == 2 {
                accent.map(|v| v * 0.78)
            } else {
                belt
            },
        },
    );
    let len = wall.length() as f32;
    let cut = mitre(u, len);
    let y = -HALF;
    // a flared board that throws the rain off, over a small cove
    pen.mould(
        Look::Paint,
        sch.trim,
        &[
            [y, z[0] - 0.150],
            [y - 0.026, z[0] - 0.150],
            [y - 0.026, z[0] - 0.052],
            [y - 0.040, z[0] - 0.036],
            [y - 0.058, z[0] - 0.026],
            [y - 0.062, z[0] - 0.006],
            [y - 0.028, z[0] + 0.016],
            [y, z[0] + 0.020],
        ],
        0.0,
        len,
        cut,
    );
    if wall.openings.iter().all(|o| o.sill as f32 - 0.05 >= z[1]) {
        pen.mould(
            Look::Paint,
            sch.trim,
            &[
                [y, z[1] - 0.030],
                [y - 0.030, z[1] - 0.030],
                [y - 0.040, z[1] - 0.012],
                [y - 0.030, z[1] + 0.004],
                [y, z[1] + 0.012],
            ],
            0.0,
            len,
            cut,
        );
    }
}

/// Boards on both sides of every outside corner, brick under the house and a board where the
/// wall meets it.
fn corners(b: &Building, m: &mut HouseMesh) {
    let sch = scheme(b);
    for (s, st) in b.storeys.iter().enumerate() {
        for w in 0..st.walls.len() {
            let wall = &st.walls[w];
            if !wall.is_exterior() {
                continue;
            }
            let len = wall.length() as f32;
            let d = [
                (wall.b[0] - wall.a[0]) / wall.length(),
                (wall.b[1] - wall.a[1]) / wall.length(),
            ];
            // tan of half the turn at each end, below zero where the walls make a nook
            let turn = |c: P2, start: bool| -> f32 {
                st.walls
                    .iter()
                    .filter(|o| o.id != wall.id && o.is_exterior())
                    .find_map(|o| {
                        let near = |a: P2| (a[0] - c[0]).hypot(a[1] - c[1]) < 1e-4;
                        let far = if near(o.a) {
                            o.b
                        } else if near(o.b) {
                            o.a
                        } else {
                            return None;
                        };
                        let l = o.length();
                        let v = [(far[0] - c[0]) / l, (far[1] - c[1]) / l];
                        let out = if start { [-d[0], -d[1]] } else { d };
                        let cos = v[0] * out[0] + v[1] * out[1];
                        let t = ((1.0 - cos).max(0.0) / (1.0 + cos).max(1e-9)).sqrt() as f32;
                        Some(if v[0] * d[1] - v[1] * d[0] > 0.0 {
                            -t
                        } else {
                            t
                        })
                    })
                    .unwrap_or(0.0)
            };
            let t = [turn(wall.a, true), turn(wall.b, false)];
            let base = if s == 0 { -0.40 } else { 0.0 };
            let top = st.height as f32 - 0.02;
            let mut pen = wall_pen(b, s, w, m);
            let y = [-HALF, -HALF - 0.034];
            for (k, x) in [(0, 0.0f32), (1, len)] {
                if t[k] < 1e-3 {
                    continue;
                }
                let o = if k == 0 { -1.0 } else { 1.0 };
                let wide = if t[k] < 0.8 { 0.075 } else { 0.105 };
                let ring = [
                    [x + o * t[k] * -y[0], y[0]],
                    [x - o * wide, y[0]],
                    [x - o * wide, y[1]],
                    [x + o * t[k] * -y[1], y[1]],
                ];
                pen.prism(Look::Paint, sch.trim, &ring, base, top);
            }
            if s == 0 {
                let foot = [
                    if t[0] < 0.0 { 0.10 } else { -0.10 * t[0] },
                    if t[1] < 0.0 {
                        len - 0.10
                    } else {
                        len + 0.10 * t[1]
                    },
                ];
                masonry::panel(
                    &mut pen,
                    &sch.clay,
                    foot,
                    -0.112,
                    [-(st.elevation as f32) - 0.12, base - 0.02],
                    [None; 2],
                    w as u64 + 40,
                );
                let cut = [[t[0], 0.0], [-t[1], 0.0]];
                let y = -HALF;
                pen.mould(
                    Look::Paint,
                    sch.trim,
                    &[
                        [y, base - 0.03],
                        [y - 0.050, base - 0.03],
                        [y - 0.050, base + 0.13],
                        [y - 0.066, base + 0.145],
                        [y - 0.066, base + 0.160],
                        [y, base + 0.195],
                    ],
                    0.0,
                    len,
                    cut,
                );
            }
        }
    }
}

/// A cornice on two small brackets over a window or door.
pub(crate) fn hood(p: &mut Pen, x: [f32; 2], z: f32, sch: &dress::Scheme) {
    let (y, c) = (-HALF - 0.030, z + 0.115);
    let (a, e) = (x[0] - 0.135, x[1] + 0.135);
    // returns the moulding at both ends
    let line: [P; 7] = [
        [y + 0.030, c - 0.02],
        [y, c - 0.02],
        [y - 0.012, c + 0.010],
        [y - 0.040, c + 0.030],
        [y - 0.062, c + 0.055],
        [y - 0.062, c + 0.072],
        [y + 0.030, c + 0.090],
    ];
    p.mould(
        Look::Paint,
        sch.trim,
        &line,
        a,
        e,
        [[1.0, 0.0], [-1.0, 0.0]],
    );
    for u in [x[0] - 0.055, x[1] + 0.055] {
        p.mould(
            Look::Paint,
            sch.accent,
            &corbel(y, c - 0.02, 0.052, 0.165),
            u - 0.026,
            u + 0.026,
            [[0.0; 2]; 2],
        );
    }
}

/// Side of a scrolled bracket under a ledge at `z`: `out` deep at the top, `tall` high.
pub(crate) fn corbel(y: f32, z: f32, out: f32, tall: f32) -> Vec<P> {
    let mut v = vec![[y + 0.004, z], [y - out, z], [y - out, z - tall * 0.16]];
    for k in 0..=12 {
        let t = k as f32 / 12.0;
        // a full belly above, a hollow below, a curl at the foot
        let d = out * (0.96 * (1.0 - t).powf(0.75) - 0.16 * (t * PI).sin() + 0.20 * t.powi(6));
        v.push([y - d.max(0.006), z - tall * (0.18 + 0.78 * t)]);
    }
    v.push([y + 0.004, z - tall]);
    v
}

/// One light below, small coloured lights around a clear one above.
pub(crate) fn sashes(p: &mut Pen, x: [f32; 2], z: [f32; 2], sch: &dress::Scheme) {
    let c = sch.accent;
    p.mould(
        Look::Paint,
        sch.trim,
        &[
            [-HALF - 0.012, z[0] - 0.012],
            [HALF - 0.03, z[0]],
            [HALF - 0.03, z[0] + 0.016],
            [-HALF - 0.012, z[0] + 0.004],
        ],
        x[0],
        x[1],
        [[0.0; 2]; 2],
    );
    let (a, b) = (x[0], x[1]);
    let z0 = z[0] + 0.014;
    let mid = z0 + (z[1] - z0) * 0.58;
    for (low, p0, p1, y) in [
        (true, z0, mid + 0.018, 0.004),
        (false, mid - 0.018, z[1], -0.034),
    ] {
        let (d, r) = (0.0165, 0.046);
        let bar = |p: &mut Pen, u: [f32; 2], v: [f32; 2]| {
            p.block(
                Look::Paint,
                c,
                [u[0], y - d, v[0]],
                [u[1], y + d, v[1]],
                0.003,
            );
        };
        bar(p, [a, a + r], [p0, p1]);
        bar(p, [b - r, b], [p0, p1]);
        bar(p, [a + r, b - r], [p0, p0 + r * 1.3]);
        bar(p, [a + r, b - r], [p1 - r * 0.8, p1]);
        let (u, v) = ([a + r, b - r], [p0 + r * 1.3, p1 - r * 0.8]);
        let clear = [0.95, 0.97, 0.96];
        let pane = |p: &mut Pen, u: [f32; 2], v: [f32; 2], c: C| {
            p.block(
                Look::Glass,
                c,
                [u[0], y - 0.002, v[0]],
                [u[1], y + 0.002, v[1]],
                0.0,
            );
        };
        if low {
            pane(p, u, v, clear);
            continue;
        }
        // Queen Anne sash: a border of small squares
        let e = 0.098;
        let (nx, nz) = (
            ((u[1] - u[0]) / e).round().max(3.0) as usize,
            ((v[1] - v[0]) / e).round().max(3.0) as usize,
        );
        let (ex, ez) = ((u[1] - u[0]) / nx as f32, (v[1] - v[0]) / nz as f32);
        const STAIN: [C; 5] = [
            [0.80, 0.16, 0.10],
            [0.92, 0.62, 0.16],
            [0.18, 0.48, 0.24],
            [0.16, 0.28, 0.68],
            [0.88, 0.78, 0.46],
        ];
        for i in 0..nx {
            for j in 0..nz {
                if i > 0 && i < nx - 1 && j > 0 && j < nz - 1 {
                    continue;
                }
                let (q, w) = (u[0] + ex * i as f32, v[0] + ez * j as f32);
                pane(p, [q, q + ex], [w, w + ez], STAIN[(i * 2 + j * 3) % 5]);
            }
        }
        let (iu, iv) = ([u[0] + ex, u[1] - ex], [v[0] + ez, v[1] - ez]);
        pane(p, iu, iv, clear);
        let lead = |p: &mut Pen, lo: P, hi: P| {
            p.block(
                Look::Paint,
                c,
                [lo[0], y - 0.011, lo[1]],
                [hi[0], y + 0.011, hi[1]],
                0.003,
            );
        };
        let t = 0.008;
        for q in iu {
            lead(p, [q - t, v[0]], [q + t, v[1]]);
        }
        for w in iv {
            lead(p, [u[0], w - t], [u[1], w + t]);
        }
        for i in 2..nx - 1 {
            let q = u[0] + ex * i as f32;
            lead(p, [q - t, v[0]], [q + t, iv[0]]);
            lead(p, [q - t, iv[1]], [q + t, v[1]]);
        }
        for j in 2..nz - 1 {
            let w = v[0] + ez * j as f32;
            lead(p, [u[0], w - t], [iu[0], w + t]);
            lead(p, [iu[1], w - t], [u[1], w + t]);
        }
    }
    let q = (a + b) / 2.0;
    p.block(
        Look::Brass,
        craft::BRASS,
        [q - 0.028, 0.006, mid + 0.018],
        [q + 0.028, 0.020, mid + 0.028],
        0.003,
    );
}

/// Tall panelled door hinged at X = 0: two high panels over a lock rail and two low ones. The
/// front door has bevelled glass in place of the high ones.
pub(crate) fn door(p: &mut Pen, size: P, wood: (Look, C), front: bool, hinge: f32) {
    let (w, h) = (size[0], size[1]);
    let (look, c) = wood;
    let t = 0.022;
    let bl = |p: &mut Pen, a: P, z: P| {
        p.block(look, c, [a[0], -t, z[0]], [a[1], t, z[1]], 0.0025);
    };
    let (stile, lock) = (0.118, 0.40 * h);
    bl(p, [0.0, stile], [0.0, h]);
    bl(p, [w - stile, w], [0.0, h]);
    for z in [[0.0, 0.24], [lock - 0.095, lock + 0.095], [h - 0.125, h]] {
        bl(p, [stile, w - stile], z);
    }
    let mid = [w / 2.0 - 0.052, w / 2.0 + 0.052];
    let panel = |p: &mut Pen, x: P, z: P| {
        p.block(look, c, [x[0], -0.007, z[0]], [x[1], 0.007, z[1]], 0.0);
        for s in [-1.0f32, 1.0] {
            // raised field, and a moulding planted around it
            raised(
                p,
                look,
                c,
                [x[0] + 0.030, x[1] - 0.030],
                [z[0] + 0.030, z[1] - 0.030],
                s * 0.007,
                s * 0.010,
                0.030,
            );
            let (a, b) = (s * 0.006, s * 0.020);
            for (lo, hi) in [
                ([x[0], z[0]], [x[0] + 0.018, z[1]]),
                ([x[1] - 0.018, z[0]], [x[1], z[1]]),
                ([x[0], z[0]], [x[1], z[0] + 0.018]),
                ([x[0], z[1] - 0.018], [x[1], z[1]]),
            ] {
                p.block(look, c, [lo[0], a, lo[1]], [hi[0], b, hi[1]], 0.006);
            }
        }
    };
    let (low, high) = ([0.24, lock - 0.095], [lock + 0.095, h - 0.125]);
    bl(p, mid, low);
    panel(p, [stile, mid[0]], low);
    panel(p, [mid[1], w - stile], low);
    if front {
        p.block(
            Look::Glass,
            [0.93, 0.95, 0.92],
            [stile, -0.003, high[0]],
            [w - stile, 0.003, high[1]],
            0.0,
        );
        // turned spindles before the glass
        let n = 6;
        for k in 0..n {
            let x = stile + (w - 2.0 * stile) * (k as f32 + 0.5) / n as f32;
            for (z, l) in [(high[1] - 0.24, 0.24), (high[0], 0.16)] {
                p.lathe(
                    look,
                    c,
                    [x, -0.014, z],
                    &[
                        [0.007, 0.0],
                        [0.012, l * 0.12],
                        [0.006, l * 0.22],
                        [0.012, l * 0.50],
                        [0.006, l * 0.78],
                        [0.012, l * 0.88],
                        [0.007, l],
                    ],
                    10,
                );
            }
        }
        for z in [high[1] - 0.25, high[0] + 0.16] {
            p.block(
                look,
                c,
                [stile, -0.026, z],
                [w - stile, 0.012, z + 0.022],
                0.004,
            );
        }
    } else {
        bl(p, mid, high);
        panel(p, [stile, mid[0]], high);
        panel(p, [mid[1], w - stile], high);
    }
    for z in [0.22, h / 2.0, h - 0.24] {
        let q = [-0.003, hinge * (t + 0.004)];
        p.bar(
            Look::Brass,
            craft::BRASS,
            [q[0], q[1], z - 0.055],
            [q[0], q[1], z + 0.055],
            0.0065,
            10,
        );
    }
    for s in [-1.0f32, 1.0] {
        p.block(
            Look::Brass,
            craft::BRASS,
            [w - 0.088, s * t, lock - 0.10],
            [w - 0.038, s * (t + 0.004), lock + 0.09],
            0.002,
        );
    }
    knobs(p, w - 0.063, lock + 0.02, t + 0.003);
}

// ------------------------------------------------------------------ roofs

/// Everything outside that belongs to the style, once per house.
pub(crate) fn outside(b: &Building, m: &mut HouseMesh) {
    corners(b, m);
    for r in &b.roofs {
        roof(b, r, m);
    }
    porch(b, m);
    stacks(b, m);
}

fn own(b: &Building) -> Owner {
    Owner {
        storey: b.storeys.len() as u16,
        ..Owner::default()
    }
}

/// The roof over the porch: it leans on the ground floor.
pub(crate) fn veranda(b: &Building) -> Option<&Roof> {
    let g = b.storeys.first()?;
    let top = g.elevation + g.height;
    b.roofs
        .iter()
        .find(|r| b.era == Era::Victorian && r.base + 0.5 < top)
}

/// Pen on a slope: X along the eave, Y up the slope, Z = 0 where the rafters lie.
fn slope_pen<'a>(b: &Building, f: &Face, m: &'a mut HouseMesh, seed: u32) -> Pen<'a> {
    let o = Vec3::from(f.origin.map(|v| v as f32)) - Vec3::Z * SEAT;
    let mut p = Pen::new(m, o, f.yaw() as f32, own(b), seed ^ (f.side as u32 * 977));
    p.turn *= Quat::from_rotation_x(f.slope as f32);
    p
}

#[allow(clippy::too_many_lines)]
fn roof(b: &Building, r: &Roof, m: &mut HouseMesh) {
    let sch = scheme(b);
    let shape = pitched::shape(b, r);
    let seed = r.id.0 as u32;
    let low = veranda(b).is_some_and(|v| v.id == r.id);
    let tan = r.pitch as f32;
    let cs = r.pitch.atan().cos() as f32;
    // straight up from the rafters' plane to the top of the deck
    let lift = LIFT / cs;
    let tin = [0.215, 0.066, 0.045];
    let big = r.eaves > 0.35 && !low;
    for (i, f) in shape.faces.iter().enumerate() {
        if f.pieces.is_empty() {
            continue;
        }
        let mut pen = slope_pen(b, f, m, seed);
        let mut top = pen.within(Vec3::new(0.0, LIFT * tan, LIFT), Quat::IDENTITY);
        // tin pans between the seams, or felt off the roll
        let (look, c, cell) = if low {
            (Look::Paint, tin, [SEAM, 2.4])
        } else {
            (Look::Paper, [0.05; 3], [2.4, 1.0])
        };
        for q in &f.pieces {
            let (lo, hi) = bounds(q);
            for i in (lo[0] / cell[0]).floor() as i64..(hi[0] / cell[0]).ceil() as i64 {
                for j in (lo[1] / cell[1]).floor() as i64..(hi[1] / cell[1]).ceil() as i64 {
                    let (x, y) = (cell[0] * i as f64, cell[1] * j as f64);
                    let t = pitched::common(&rect(x, y, x + cell[0], y + cell[1]), q);
                    if t.len() > 2 && signed_area(&t) > 1e-4 {
                        top.prism(look, c, &f32s(&t), 0.0, 0.004);
                    }
                }
            }
        }
        let (lo, hi) = bounds(&f.poly);
        if low {
            // tin with standing seams
            for k in (lo[0] / SEAM).ceil() as i64..=(hi[0] / SEAM).floor() as i64 {
                let u = SEAM * k as f64;
                let mut runs = Vec::new();
                for q in &f.pieces {
                    runs.extend(pitched::chords(q, 0, u));
                }
                for (a, z) in pitched::merged(runs) {
                    top.block(
                        Look::Paint,
                        tin,
                        [u as f32 - 0.006, a as f32, 0.002],
                        [u as f32 + 0.006, z as f32, 0.028],
                        0.003,
                    );
                }
            }
        } else {
            let slate = sch.roof;
            let green = [slate[0] * 0.92, slate[1] * 1.12, slate[2] * 0.88];
            let red = [slate[0] * 1.75, slate[1] * 0.80, slate[2] * 0.72];
            let show = 0.150;
            shingles(&mut top, &f.pieces, lo[1], show, 0.215, 0.0085, &|k| {
                // bands of cut slates in two colours
                let j = (k - 7).rem_euclid(17);
                let (butt, color) = match j {
                    0 | 6 if k > 5 => (Butt::Square, red),
                    1..=5 if k > 5 => (Butt::Scale, if j == 3 { red } else { green }),
                    _ => (Butt::Square, slate),
                };
                Course {
                    butt,
                    look: Look::Slate,
                    color,
                }
            });
        }
        let n = f.poly.len();
        for k in 0..n {
            let (a, z) = (f.poly[k], f.poly[(k + 1) % n]);
            let l = (z[0] - a[0]).hypot(z[1] - a[1]).max(1e-9);
            let on = |t: f64| [a[0] + (z[0] - a[0]) * t / l, a[1] + (z[1] - a[1]) * t / l];
            match f.rims[k] {
                Rim::Eave => {
                    // how the corners run in towards the wall
                    let (p, q) = (f.poly[(k + n - 1) % n], f.poly[(k + 2) % n]);
                    let lean =
                        |c: P2, d: P2| ((c[0] - d[0]) / ((c[1] - d[1]) * f64::from(cs))) as f32;
                    for (s, t) in f.rim(k) {
                        let c = [
                            if s < 1e-3 { lean(p, a) } else { 0.0 },
                            if t > l - 1e-3 { lean(q, z) } else { 0.0 },
                        ];
                        let u = [on(s)[0] as f32, on(t)[0] as f32];
                        let mut level = Pen::new(
                            m,
                            Vec3::from(f.origin.map(|v| v as f32)),
                            f.yaw() as f32,
                            own(b),
                            seed ^ 0x33 ^ k as u32,
                        );
                        eave(&mut level, r, u, c, &sch, low);
                    }
                }
                Rim::Hip(j) if j > f.side => {
                    let ridge = (z[1] - a[1]).abs() < 1e-3;
                    for (s, t) in f.rim(k) {
                        let mut end = [on(s), on(t)].map(|q| {
                            Vec3::from(f.at(q[0], q[1]).map(|v| v as f32))
                                + Vec3::Z * (lift - SEAT + 0.018)
                        });
                        if end[0].z > end[1].z {
                            end.swap(0, 1);
                        }
                        let mut pen = Pen::new(m, Vec3::ZERO, 0.0, own(b), seed ^ 0x71 ^ i as u32);
                        if low {
                            pen.bar(
                                Look::Paint,
                                tin,
                                end[0].to_array(),
                                end[1].to_array(),
                                0.018,
                                8,
                            );
                        } else {
                            roll(&mut pen, end[0], end[1], ridge && t - s > 1.2 && big);
                        }
                    }
                }
                Rim::Rake => {
                    let up = z[1] > a[1];
                    for (s, t) in f.rim(k) {
                        let v = [on(s)[1].min(on(t)[1]) as f32, on(s)[1].max(on(t)[1]) as f32];
                        let mut pen = slope_pen(b, f, m, seed ^ 0x55);
                        barge(
                            &mut pen,
                            a[0] as f32,
                            if up { 1.0 } else { -1.0 },
                            v,
                            r,
                            &sch,
                        );
                    }
                }
                _ => {}
            }
        }
    }
    for g in &shape.gables {
        gable(b, r, g, m, &sch);
    }
    // finials where hips come together
    if !low {
        let mut tops: Vec<Vec3> = Vec::new();
        for f in &shape.faces {
            let hi = f.poly.iter().map(|p| p[1]).fold(f64::MIN, f64::max);
            for q in f.poly.iter().filter(|q| q[1] > hi - 1e-4) {
                let free = f
                    .pieces
                    .iter()
                    .flatten()
                    .any(|c| (c[0] - q[0]).hypot(c[1] - q[1]) < 1e-3);
                let w = Vec3::from(f.at(q[0], q[1]).map(|v| v as f32)) + Vec3::Z * (lift - SEAT);
                if free && tops.iter().all(|t| t.distance(w) > 0.1) {
                    tops.push(w);
                }
            }
        }
        for t in tops {
            let mut pen = Pen::new(m, t, 0.0, own(b), seed ^ 0x99);
            finial(
                &mut pen,
                if tan > 1.5 { 1.5 } else { 1.0 },
                big || tan > 1.5,
            );
        }
    }
}

/// Rounded cap over a hip or ridge, with iron cresting along a long ridge.
fn roll(p: &mut Pen, a: Vec3, b: Vec3, crest: bool) {
    let lead = [0.17, 0.175, 0.185];
    let l = a.distance(b);
    let n = (l / 0.9).ceil().max(1.0) as usize;
    for k in 0..n {
        let (u, v) = (
            a.lerp(b, k as f32 / n as f32),
            a.lerp(b, (k + 1) as f32 / n as f32),
        );
        p.bar(Look::Steel, lead, u.to_array(), v.to_array(), 0.036, 12);
        let d = (b - a) / l * 0.012;
        p.bar(
            Look::Steel,
            lead,
            (v - d).to_array(),
            (v + d).to_array(),
            0.042,
            12,
        );
    }
    if !crest {
        return;
    }
    let d = (b - a) / l;
    let step = 0.24;
    let n = ((l - 0.5) / step).floor() as usize;
    let from = a + d * (l - step * n as f32) / 2.0 + Vec3::Z * 0.03;
    let at = |x: f32, z: f32| (from + d * x + Vec3::Z * z).to_array();
    p.bar(
        Look::BlackMetal,
        IRON,
        at(0.0, 0.04),
        at(step * n as f32, 0.04),
        0.008,
        8,
    );
    for k in 0..=n {
        let x = step * k as f32;
        p.bar(Look::BlackMetal, IRON, at(x, 0.0), at(x, 0.23), 0.007, 8);
        p.lathe(
            Look::BlackMetal,
            IRON,
            at(x, 0.23),
            &[[0.006, 0.0], [0.018, 0.022], [0.010, 0.045], [0.0, 0.085]],
            8,
        );
        if k < n {
            // a hoop between two spears
            let path: Vec<Vec3> = (0..=12)
                .map(|i| {
                    let t = i as f32 / 12.0 * PI;
                    Vec3::from(at(
                        x + step * (0.5 - 0.5 * t.cos()),
                        0.045 + 0.125 * t.sin(),
                    ))
                })
                .collect();
            craft::sweep(
                p,
                Look::BlackMetal,
                IRON,
                &path,
                d.cross(Vec3::Z),
                2.0,
                6,
                |_| [0.006, 0.006],
            );
        }
    }
}

fn finial(p: &mut Pen, k: f32, tall: bool) {
    let c = [0.17, 0.175, 0.185];
    let h = if tall { 1.0 } else { 0.55 };
    let line: Vec<P> = [
        [0.105, -0.16],
        [0.085, 0.02],
        [0.050, 0.05],
        [0.036, 0.12],
        [0.050, 0.15],
        [0.032, 0.18],
        [0.030, 0.30 * h],
        [0.085, 0.38 * h],
        [0.100, 0.45 * h],
        [0.082, 0.52 * h],
        [0.026, 0.58 * h],
        [0.022, 0.66 * h],
        [0.040, 0.69 * h],
        [0.020, 0.72 * h],
        [0.010, 0.95 * h],
        [0.0, 1.05 * h],
    ]
    .iter()
    .map(|q| [q[0] * k, q[1] * k])
    .collect();
    p.lathe(Look::Steel, c, [0.0; 3], &line, 20);
}

/// Boxed cornice along one eave: fascia with a crown moulding, soffit, frieze, and brackets.
/// Y points to the house, Z = 0 at the top of the wall. `lean` is how the ends run in.
fn eave(p: &mut Pen, r: &Roof, u: [f32; 2], lean: [f32; 2], sch: &dress::Scheme, low: bool) {
    let (e, tan) = (r.eaves as f32, r.pitch as f32);
    let cs = tan.atan().cos();
    let bottom = -SEAT - e * tan;
    let top = bottom + (LIFT + 0.006) / cs;
    let x0 = u[0] + lean[0] * e;
    let x1 = u[1] + lean[1] * e;
    if x1 - x0 < 0.01 || u[1] - u[0] < 0.01 {
        return;
    }
    let cut = [[lean[0], 0.0], [lean[1], 0.0]];
    let y = -e;
    let run = |p: &mut Pen, c: C, line: &[P]| p.mould(Look::Paint, c, line, x0, x1, cut);
    run(
        p,
        sch.trim,
        &[
            [y + 0.002, bottom - 0.016],
            [y - 0.022, bottom - 0.016],
            [y - 0.022, top - 0.004],
            [y + 0.002, top - 0.004],
        ],
    );
    // crown under the slates
    run(
        p,
        sch.trim,
        &[
            [y - 0.021, top - 0.120],
            [y - 0.034, top - 0.116],
            [y - 0.038, top - 0.096],
            [y - 0.058, top - 0.080],
            [y - 0.070, top - 0.052],
            [y - 0.090, top - 0.036],
            [y - 0.096, top - 0.010],
            [y - 0.092, top + 0.002],
            [y - 0.021, top + 0.002],
        ],
    );
    let wall = -0.098;
    p.prism(
        Look::Paint,
        if low { [0.42, 0.53, 0.52] } else { sch.trim },
        &[
            [u[0], y + 0.001],
            [u[1], y + 0.001],
            [u[1] + lean[1] * (e + wall), wall],
            [u[0] + lean[0] * (e + wall), wall],
        ],
        bottom - 0.012,
        bottom,
    );
    if low {
        return;
    }
    let deep = if e > 0.35 { 0.30 } else { 0.17 };
    let f = -HALF - 0.030;
    run(
        p,
        sch.trim,
        &[
            [-HALF + 0.004, bottom - 0.012],
            [f, bottom - 0.012],
            [f, bottom - deep],
            [f - 0.018, bottom - deep - 0.006],
            [f - 0.018, bottom - deep - 0.030],
            [-HALF + 0.004, bottom - deep - 0.038],
        ],
    );
    let (a, z) = (u[0] + lean[0] * (e - 0.12), u[1] + lean[1] * (e - 0.12));
    let l = z - a;
    if l < 0.3 {
        return;
    }
    let out = e + f - 0.030;
    // pairs of brackets with a panel between them
    let n = (l / if e > 0.35 { 0.92 } else { 0.62 }).round().max(1.0) as usize;
    for k in 0..=n {
        let c = a + 0.06 + (l - 0.12) * k as f32 / n as f32;
        p.mould(
            Look::Paint,
            sch.accent,
            &corbel(f, bottom - 0.012, out, deep * 0.96),
            c - 0.032,
            c + 0.032,
            [[0.0; 2]; 2],
        );
        for s in [-1.0f32, 1.0] {
            // the curl on the cheek
            let q = Vec3::new(c + s * 0.032, f - out * 0.55, bottom - 0.012 - deep * 0.28);
            p.within(q, Quat::from_rotation_y(s * FRAC_PI_2)).lathe(
                Look::Paint,
                sch.trim,
                [0.0; 3],
                &[[0.034, 0.0], [0.034, 0.006], [0.020, 0.010], [0.0, 0.012]],
                12,
            );
        }
        if k < n {
            let g = (l - 0.12) / n as f32;
            if g > 0.35 {
                raised(
                    p,
                    Look::Paint,
                    sch.belt,
                    [c + 0.09, c + g - 0.09],
                    [bottom - deep + 0.045, bottom - 0.060],
                    f,
                    -0.012,
                    0.022,
                );
            }
        }
    }
}

/// Carved board along the open edge of a gabled roof and the boards under the overhang.
/// The edge lies at `x`; `s` is the way out along X.
fn barge(p: &mut Pen, x: f32, s: f32, v: [f32; 2], r: &Roof, sch: &dress::Scheme) {
    let tan = r.pitch as f32;
    // a line at height z above the rafters' plane ends plumb over the peak
    let (a, z) = (v[0], v[1]);
    let peak = |h: f32| z + h * tan;
    let top = LIFT + 0.006;
    let mut line: Vec<P> = vec![[a, top], [peak(top), top], [peak(-0.12), -0.12]];
    // scallops with small drops between them, from the peak down
    let (from, to) = (peak(-0.12) - 0.10, a + 0.34);
    let n = ((from - to) / 0.26).round().max(1.0) as usize;
    let w = (from - to) / n as f32;
    for k in 0..n {
        let c = from - w * k as f32;
        for i in 0..=8 {
            let t = i as f32 / 8.0;
            line.push([c - w * (0.08 + 0.84 * t), -0.12 + 0.052 * (t * PI).sin()]);
        }
        line.push([c - w * 0.97, -0.150]);
    }
    // a wider foot that ends in a curl
    for i in 0..=10 {
        let t = i as f32 / 10.0;
        line.push([
            to - 0.02 - 0.30 * t,
            -0.13 - 0.10 * (t * PI).sin() + 0.06 * t,
        ]);
    }
    let (u0, u1) = (x.min(x - s * 0.036), x.max(x - s * 0.036));
    p.mould(Look::Paint, sch.trim, &line, u0, u1, [[0.0; 2]; 2]);
    // moulding on its upper edge, and drilled roundels
    let (m0, m1) = (x.min(x + s * 0.026), x.max(x + s * 0.026));
    p.mould(
        Look::Paint,
        sch.accent,
        &[
            [a, top - 0.055],
            [peak(top - 0.055), top - 0.055],
            [peak(top), top],
            [a, top],
        ],
        m0,
        m1,
        [[0.0; 2]; 2],
    );
    for k in 0..n {
        let c = from - w * (k as f32 + 0.5);
        p.within(Vec3::new(x, c, 0.018), Quat::from_rotation_y(s * FRAC_PI_2))
            .lathe(
                Look::Paint,
                sch.accent,
                [0.0; 3],
                &[
                    [0.046, 0.0],
                    [0.046, 0.008],
                    [0.030, 0.014],
                    [0.012, 0.008],
                    [0.0, 0.016],
                ],
                16,
            );
    }
    // boards under the overhang
    let deep = r.eaves as f32 * 0.8 - 0.09;
    let w = (x - s * 0.036, x - s * deep);
    p.block(
        Look::Paint,
        sch.trim,
        [w.0, a, -0.014],
        [w.1, z, 0.0],
        0.001,
    );
}

/// Patterned shingles, an attic window and a sunburst in a gable, and the open truss before it.
#[allow(clippy::too_many_lines)]
fn gable(b: &Building, r: &Roof, g: &pitched::GableWall, m: &mut HouseMesh, sch: &dress::Scheme) {
    let len = (g.b[0] - g.a[0]).hypot(g.b[1] - g.a[1]);
    let yaw = (g.b[1] - g.a[1]).atan2(g.b[0] - g.a[0]);
    let peak = g.poly.iter().map(|p| p[1]).fold(0.0, f64::max);
    let mid = len / 2.0;
    let mut pen = Pen::new(m, at(g.a, g.base), yaw as f32, own(b), r.id.0 as u32 ^ 0x6a);
    // window in the middle, a sunburst panel above it
    let (hw, z0, z1) = (0.36, 0.34, (peak * 0.60).min(1.30));
    let panel = z1 + 0.20;
    let glazed = peak > 1.5;
    let cap = |z: f64| vec![[-9.0, -9.0], [99.0, -9.0], [99.0, z], [-9.0, z]];
    let field = pitched::common(&g.poly, &cap(if glazed { panel } else { peak }));
    let mut pieces = vec![field.clone()];
    if glazed {
        let hole = rect(mid - hw - 0.085, z0 - 0.05, mid + hw + 0.085, z1 + 0.10);
        pieces = pitched::without(pieces, &pitched::sides(&hole, 0.0));
    }
    {
        let mut p = pen.within(Vec3::new(0.0, -HALF, 0.0), Quat::from_rotation_x(FRAC_PI_2));
        let (belt, side, trim) = (sch.belt, sch.siding, sch.trim);
        shingles(&mut p, &pieces, 0.0, 0.110, 0.130, 0.012, &|k| {
            let (butt, color) = match k.rem_euclid(7) {
                3 => (Butt::Diamond, trim.map(|v| v * 0.78)),
                5 | 6 => (Butt::Square, side),
                _ => (Butt::Scale, belt),
            };
            Course {
                butt,
                look: Look::Paint,
                color,
            }
        });
        if glazed {
            // rays from the middle of the panel's foot
            let above: Vec<P2> = pitched::clip(&g.poly, [-panel, 0.0, 1.0]);
            p.prism(Look::Paint, sch.accent, &f32s(&above), -0.004, 0.010);
            let n = 11;
            for k in 0..n {
                let t = std::f64::consts::PI * (f64::from(k) + 0.5) / f64::from(n);
                let (d, w) = ([-t.cos(), t.sin()], 0.070);
                let c = [mid, panel + 0.02];
                let far = 2.0;
                let side = [-d[1], d[0]];
                let ray = vec![
                    [
                        c[0] + d[0] * 0.13 - side[0] * -0.012,
                        c[1] + d[1] * 0.13 + side[1] * 0.012,
                    ],
                    [
                        c[0] + d[0] * 0.13 - side[0] * 0.012,
                        c[1] + d[1] * 0.13 - side[1] * 0.012,
                    ],
                    [
                        c[0] + d[0] * far - side[0] * w * far,
                        c[1] + d[1] * far - side[1] * w * far,
                    ],
                    [
                        c[0] + d[0] * far + side[0] * w * far,
                        c[1] + d[1] * far + side[1] * w * far,
                    ],
                ];
                let ray = if signed_area(&ray) < 0.0 {
                    ray.into_iter().rev().collect()
                } else {
                    ray
                };
                let inner: Vec<[f64; 3]> = pitched::sides(&above, -0.05);
                let ray = inner.into_iter().fold(ray, |q, c| pitched::clip(&q, c));
                if ray.len() > 2 {
                    p.prism(Look::Paint, sch.trim, &f32s(&ray), 0.008, 0.026);
                }
            }
            p.lathe(
                Look::Paint,
                sch.trim,
                [mid as f32, panel as f32 + 0.02, 0.010],
                &[[0.105, 0.0], [0.105, 0.018], [0.070, 0.034], [0.0, 0.044]],
                20,
            );
        }
    }
    let (y, l) = (-HALF, len as f32);
    if glazed {
        let (z, half) = (panel as f32, ((peak - panel) / r.pitch) as f32);
        pen.mould(
            Look::Paint,
            sch.trim,
            &[
                [y, z - 0.045],
                [y - 0.040, z - 0.045],
                [y - 0.056, z - 0.020],
                [y - 0.056, z],
                [y, z + 0.024],
            ],
            mid as f32 - half,
            mid as f32 + half,
            [[0.0; 2]; 2],
        );
        // the window stands before the boards of the attic
        let op = Opening {
            style: OpeningStyle::DoubleHung,
            along: mid,
            width: 2.0 * hw,
            sill: z0,
            height: z1 - z0,
            ..Opening::default()
        };
        let x = [(mid - hw) as f32, (mid + hw) as f32];
        let z = [z0 as f32, z1 as f32];
        dress::outside_trim(&mut pen, &op, x, z, sch, false);
        pen.block(
            Look::Paint,
            [0.02; 3],
            [x[0], y + 0.002, z[0]],
            [x[1], y + 0.006, z[1]],
            0.0,
        );
        let mut q = pen.within(Vec3::new(0.0, -0.040, 0.0), Quat::IDENTITY);
        sashes(&mut q, x, z, sch);
    }
    // board that closes the storey below, returning around the corners
    pen.mould(
        Look::Paint,
        sch.trim,
        &[
            [y, -0.170],
            [y - 0.032, -0.170],
            [y - 0.032, -0.052],
            [y - 0.050, -0.036],
            [y - 0.074, -0.022],
            [y - 0.078, 0.0],
            [y - 0.028, 0.028],
            [y, 0.030],
        ],
        -0.10,
        l + 0.10,
        [[0.0; 2]; 2],
    );
    // open truss in the plane of the bargeboards
    let out = -(r.eaves as f32 * 0.8) + 0.018;
    let top = (peak as f32 - SEAT) - 0.02;
    let tie = top * 0.62;
    let half = (top - tie) / r.pitch as f32 - 0.02;
    let c = mid as f32;
    pen.block(
        Look::Paint,
        sch.trim,
        [c - half, out - 0.022, tie - 0.035],
        [c + half, out + 0.022, tie + 0.035],
        0.004,
    );
    let n = ((2.0 * half) / 0.13).round().max(3.0) as usize;
    for k in 1..n {
        let u = -half + 2.0 * half * k as f32 / n as f32;
        let h = (half - u.abs()) * r.pitch as f32 - 0.09;
        if h > 0.06 {
            spindle(&mut pen, [c + u, out, tie + 0.035], h, 0.013, sch.trim);
        }
    }
    // drop below the peak
    pen.lathe(
        Look::Paint,
        sch.accent,
        [c, out, tie - 0.28],
        &[
            [0.0, 0.0],
            [0.022, 0.015],
            [0.034, 0.045],
            [0.018, 0.080],
            [0.030, 0.105],
            [0.024, 0.160],
            [0.034, 0.245],
        ],
        16,
    );
}

/// Small turned stick standing at `at`.
fn spindle(p: &mut Pen, at: [f32; 3], h: f32, r: f32, c: C) {
    p.lathe(
        Look::Paint,
        c,
        at,
        &[
            [r * 0.60, 0.0],
            [r, h * 0.10],
            [r * 0.50, h * 0.20],
            [r * 1.05, h * 0.42],
            [r * 1.05, h * 0.58],
            [r * 0.50, h * 0.80],
            [r, h * 0.90],
            [r * 0.60, h],
        ],
        10,
    );
}

/// Chimneys over the fireplaces.
fn stacks(b: &Building, m: &mut HouseMesh) {
    let sch = scheme(b);
    let plate = b
        .roofs
        .iter()
        .find(|r| r.shape == RoofShape::Hip && r.outline.len() == 4)
        .map_or(0.0, |r| r.base);
    let ridge = b
        .roofs
        .iter()
        .filter(|r| (r.base - plate).abs() < 0.1)
        .map(|r| r.base + pitched::rise(b, r))
        .fold(plate, f64::max);
    let mut spots: Vec<P2> = Vec::new();
    for i in b
        .storeys
        .iter()
        .flat_map(|s| &s.rooms)
        .flat_map(|r| &r.items)
        .filter(|i| i.kind == ItemKind::Fireplace)
    {
        // the wall behind it carries the flues of both sides
        let back = i.size[1] / 2.0 + 0.058;
        let p = [
            i.position[0] - i.yaw.sin() * back,
            i.position[1] + i.yaw.cos() * back,
        ];
        if spots.iter().all(|q| (q[0] - p[0]).hypot(q[1] - p[1]) > 0.8) {
            spots.push(p);
        }
    }
    for (k, p) in spots.into_iter().enumerate() {
        let mut pen = Pen::new(m, at(p, 0.0), 0.0, own(b), 4711 + k as u32);
        masonry::chimney(
            &mut pen,
            &sch.clay,
            1.06,
            0.62,
            [plate as f32 - 0.05, ridge as f32 + 0.65],
            601 + 40 * k as u64,
        );
    }
}

// ------------------------------------------------------------------ porch

/// Width of the porch steps and depth of one of them.
pub(crate) const STEPS: f32 = 1.90;
pub(crate) const GO: f32 = 0.30;

/// Where the steps leave the porch: the middle of their top edge, and how many risers down.
pub(crate) fn way_down(b: &Building) -> Option<(Vec3, usize)> {
    let v = veranda(b)?;
    let st = b.storeys.first()?;
    let (lo, _) = bounds(&v.outline);
    let door = st.walls.iter().find_map(|w| {
        let front = w.is_exterior() && w.b[0] - w.a[0] > 0.9 * w.length();
        w.openings
            .iter()
            .find(|o| front && o.style == OpeningStyle::ExteriorDoor)
            .map(|o| w.at(o.along, 0.0))
    })?;
    let top = st.elevation as f32 - 0.03;
    Some((
        Vec3::new(door[0] as f32, lo[1] as f32, top),
        (top / 0.175).ceil() as usize,
    ))
}

/// Edges of the deck that people can walk up to: from, to, and whether another edge follows.
fn rail_lines(b: &Building, v: &Roof) -> (Vec<Vec<P2>>, Vec<(P2, P2)>) {
    let mut deck = vec![v.outline.clone()];
    if let Some(st) = b.storeys.first() {
        for q in st.outlines.iter().flat_map(|o| pitched::convex_parts(o)) {
            deck = pitched::without(deck, &pitched::sides(&q, 0.10));
        }
    }
    let n = v.outline.len();
    let mut lines = Vec::new();
    for i in 0..n {
        let (a, z) = (v.outline[i], v.outline[(i + 1) % n]);
        let l = (z[0] - a[0]).hypot(z[1] - a[1]);
        let d = [(z[0] - a[0]) / l, (z[1] - a[1]) / l];
        let on = |p: P2| {
            let v = [p[0] - a[0], p[1] - a[1]];
            ((v[0] * d[1] - v[1] * d[0]).abs() < 1e-5).then_some(v[0] * d[0] + v[1] * d[1])
        };
        let mut spans = Vec::new();
        for q in &deck {
            for k in 0..q.len() {
                if let (Some(s), Some(t)) = (on(q[k]), on(q[(k + 1) % q.len()])) {
                    if t - s > 0.01 {
                        spans.push((s, t));
                    }
                }
            }
        }
        for (s, t) in pitched::merged(spans) {
            // edges along a wall of the house are no edges
            let m = [
                a[0] + d[0] * (s + t) / 2.0 + d[1] * 0.3,
                a[1] + d[1] * (s + t) / 2.0 - d[0] * 0.3,
            ];
            let wall = b.storeys[0].outlines.iter().any(|o| inside(o, m));
            if t - s > 0.25 && !wall {
                lines.push((
                    [a[0] + d[0] * s, a[1] + d[1] * s],
                    [a[0] + d[0] * t, a[1] + d[1] * t],
                ));
            }
        }
    }
    (deck, lines)
}

#[allow(clippy::too_many_lines)]
fn porch(b: &Building, m: &mut HouseMesh) {
    let (Some(v), Some((way, risers))) = (veranda(b), way_down(b)) else {
        return;
    };
    let sch = scheme(b);
    let own = Owner::default();
    let floor = way.z;
    let (deck, lines) = rail_lines(b, v);
    let grey = [0.20, 0.215, 0.215];
    let (lo, hi) = bounds(&v.outline);
    let head = (v.base as f32) - 0.10;
    {
        let mut p = Pen::new(m, Vec3::ZERO, 0.0, own, b.seed as u32 ^ 0x90c4);
        // floor boards run out from the house; painted grey, worn towards the door
        let w = 0.092;
        let n = ((hi[0] - lo[0]) / w).ceil() as usize;
        for i in 0..n {
            let x = lo[0] + w * i as f64;
            let strip = rect(x, lo[1] - 1.0, x + w - 0.003, hi[1] + 1.0);
            for q in &deck {
                let t = pitched::common(&strip, q);
                if t.len() > 2 && signed_area(&t) > 1e-3 {
                    let tone = 0.88 + 0.24 * p.chance(i as u32);
                    p.prism(
                        Look::Paint,
                        grey.map(|c| c * tone),
                        &f32s(&t),
                        floor - 0.026,
                        floor + 0.0012 * p.chance(i as u32 + 900),
                    );
                    // beaded boards overhead, painted sky blue
                    p.prism(
                        Look::Paint,
                        [0.42, 0.53, 0.52].map(|c| c * (0.96 + 0.06 * p.chance(i as u32 + 70))),
                        &f32s(&t),
                        head - 0.012,
                        head,
                    );
                }
            }
        }
    }
    let gap = |a: P2, d: P2, l: f32| -> Option<(f32, f32)> {
        let u = ((f64::from(way.x) - a[0]) * d[0] + (f64::from(way.y) - a[1]) * d[1]) as f32;
        let off = ((f64::from(way.x) - a[0]) * d[1] - (f64::from(way.y) - a[1]) * d[0]).abs();
        (off < 0.05 && u > 0.0 && u < l).then_some((u - STEPS / 2.0, u + STEPS / 2.0))
    };
    for (i, &(a, z)) in lines.iter().enumerate() {
        let l = (z[0] - a[0]).hypot(z[1] - a[1]);
        let d = [(z[0] - a[0]) / l, (z[1] - a[1]) / l];
        let l = l as f32;
        // corners shared with another edge get one post, drawn by the edge that starts there
        let meets = |c: P2| {
            lines
                .iter()
                .enumerate()
                .any(|(j, e)| j != i && (e.0[0] - c[0]).hypot(e.0[1] - c[1]) < 1e-3)
        };
        let shared = [
            lines
                .iter()
                .enumerate()
                .any(|(j, e)| j != i && (e.1[0] - a[0]).hypot(e.1[1] - a[1]) < 1e-3),
            meets(z),
        ];
        // Y towards the house; the posts stand a little inside the edge
        let mut p = Pen::new(m, at(a, 0.0), d[1].atan2(d[0]) as f32, own, i as u32 + 77);
        let inset = 0.115;
        let way_out = gap(a, d, l);
        let ends = [
            if shared[0] { inset * 0.41 } else { 0.075 },
            if shared[1] {
                l - inset * 0.41
            } else {
                l - 0.075
            },
        ];
        let mut posts = vec![ends[0], ends[1]];
        if let Some((u, w)) = way_out {
            posts.extend([u, w]);
        }
        posts.sort_by(f32::total_cmp);
        posts.dedup_by(|a, b| (*a - *b).abs() < 0.35);
        let mut all = vec![posts[0]];
        for q in posts.windows(2) {
            let opening = way_out.is_some_and(|g| (q[0] - g.0).abs() < 0.05);
            let n = if opening {
                1
            } else {
                ((q[1] - q[0]) / 1.9).ceil().max(1.0) as usize
            };
            for k in 1..=n {
                all.push(q[0] + (q[1] - q[0]) * k as f32 / n as f32);
            }
        }
        // rim of the floor and the beam overhead, on through to the corner
        for (z0, z1, y0, y1, c) in [
            (floor - 0.24, floor - 0.026, 0.012, 0.045, sch.trim),
            (floor - 0.028, floor + 0.001, -0.028, 0.020, grey),
            (
                head - 0.225,
                head - 0.012,
                inset - 0.065,
                inset + 0.065,
                sch.trim,
            ),
        ] {
            let t = 0.4142;
            let k = [
                if shared[0] { t } else { 0.0 },
                if shared[1] { -t } else { 0.0 },
            ];
            p.mould(
                Look::Paint,
                c,
                &[[y0, z0], [y1, z0], [y1, z1], [y0, z1]],
                0.0,
                l,
                [[k[0], 0.0], [k[1], 0.0]],
            );
        }
        for (k, &u) in all.iter().enumerate() {
            let last = k + 1 == all.len();
            if last && shared[1] {
                break;
            }
            post(&mut p, [u, inset, floor], head - 0.225 - floor, &sch);
            // brick pier under it
            let mut q = p.within(Vec3::new(u, 0.21, 0.0), Quat::IDENTITY);
            masonry::stack(
                &mut q,
                &sch.clay,
                0.31,
                0.31,
                [-0.12, floor - 0.24],
                900 + k as u64,
            );
        }
        for (k, q) in all.windows(2).enumerate() {
            let (u, w) = (q[0] + 0.055, q[1] - 0.055);
            if w - u < 0.25 {
                continue;
            }
            let steps = way_out.is_some_and(|g| (q[0] - g.0).abs() < 0.05);
            frieze(&mut p, [u, w], inset, head - 0.225, &sch);
            if !steps {
                balustrade(&mut p, [u, w], inset, floor, &sch);
            }
            lattice(
                &mut p,
                [q[0] + 0.155, q[1] - 0.155],
                0.03,
                [-0.06, floor - 0.25],
                sch.trim,
            );
            let _ = k;
        }
    }
    flight(m, way, risers, &sch);
}

/// Turned porch post between two square blocks.
fn post(p: &mut Pen, at: [f32; 3], h: f32, sch: &dress::Scheme) {
    let w = 0.054;
    let mut q = p.within(Vec3::from(at), Quat::IDENTITY);
    q.block(
        Look::Paint,
        sch.trim,
        [-w - 0.012, -w - 0.012, 0.0],
        [w + 0.012, w + 0.012, 0.12],
        0.008,
    );
    q.block(Look::Paint, sch.trim, [-w, -w, 0.12], [w, w, 0.98], 0.005);
    let (a, b) = (0.98, h - 0.42);
    let l = b - a;
    let line: Vec<P> = [
        [0.98, 0.0],
        [0.62, 0.018],
        [1.02, 0.045],
        [1.04, 0.062],
        [0.66, 0.085],
        [0.70, 0.120],
        [1.00, 0.230],
        [1.04, 0.330],
        [0.92, 0.560],
        [0.74, 0.780],
        [0.64, 0.850],
        [0.98, 0.880],
        [1.00, 0.900],
        [0.62, 0.925],
        [0.66, 0.965],
        [0.98, 1.0],
    ]
    .iter()
    .map(|c| [c[0] * w, a + c[1] * l])
    .collect();
    q.lathe(Look::Paint, sch.trim, [0.0; 3], &line, 24);
    q.block(Look::Paint, sch.trim, [-w, -w, b], [w, w, h], 0.005);
    // painted rings pick out the turning
    for (r, z) in [(1.10, 0.053), (1.06, 0.890)] {
        q.lathe(
            Look::Paint,
            sch.accent,
            [0.0; 3],
            &[
                [w * r * 0.9, a + (z - 0.008) * l],
                [w * r, a + z * l],
                [w * r * 0.9, a + (z + 0.008) * l],
            ],
            24,
        );
    }
}

/// Spindles in a frame under the beam and a pair of sawn brackets under them.
fn frieze(p: &mut Pen, x: [f32; 2], y: f32, top: f32, sch: &dress::Scheme) {
    let low = top - 0.30;
    for (z0, z1) in [(low, low + 0.042), (top - 0.030, top)] {
        p.block(
            Look::Paint,
            sch.trim,
            [x[0], y - 0.024, z0],
            [x[1], y + 0.024, z1],
            0.005,
        );
    }
    let n = ((x[1] - x[0]) / 0.105).round().max(2.0) as usize;
    for k in 0..n {
        let u = x[0] + (x[1] - x[0]) * (k as f32 + 0.5) / n as f32;
        spindle(
            p,
            [u, y, low + 0.042],
            0.228,
            0.017,
            if k % 2 == 0 { sch.trim } else { sch.accent },
        );
    }
    // brackets: a quarter ring with a pierced curl
    let r = 0.36f32.min((x[1] - x[0]) * 0.42);
    for (u, s) in [(x[0], 1.0f32), (x[1], -1.0)] {
        let turn = Quat::from_rotation_x(FRAC_PI_2);
        let mut q = p.within(Vec3::new(u, y + 0.014, low), turn);
        let mut ring: Vec<P> = vec![[0.0, 0.0], [s * r, 0.0], [s * r, -0.035]];
        for i in 0..=14 {
            let t = i as f32 / 14.0 * FRAC_PI_2;
            let wave = 0.016 * (t * 6.0).sin().abs();
            ring.push([
                s * (r - (r - 0.045) * t.sin() - wave),
                -(0.040 + (r - 0.045) * (1.0 - t.cos())) - wave,
            ]);
        }
        ring.push([s * 0.035, -r]);
        ring.push([0.0, -r]);
        q.prism(Look::Paint, sch.trim, &ring, 0.0, 0.028);
        for (c, d) in [
            ([0.105, -0.105], 0.062f32),
            ([0.205, -0.055], 0.030),
            ([0.055, -0.205], 0.030),
        ] {
            for z in [-0.008f32, 0.028] {
                q.lathe(
                    Look::Paint,
                    sch.accent,
                    [s * c[0], c[1], z],
                    &[
                        [d, 0.0],
                        [d, 0.008],
                        [d * 0.55, 0.008],
                        [d * 0.4, 0.003],
                        [0.0, 0.003],
                    ],
                    18,
                );
            }
        }
    }
}

fn balustrade(p: &mut Pen, x: [f32; 2], y: f32, floor: f32, sch: &dress::Scheme) {
    const TOP: [P; 8] = [
        [-0.030, 0.0],
        [0.030, 0.0],
        [0.030, 0.016],
        [0.044, 0.030],
        [0.040, 0.046],
        [0.0, 0.056],
        [-0.040, 0.046],
        [-0.044, 0.030],
    ];
    let (a, b) = (floor + 0.11, floor + 0.80);
    p.mould(
        Look::Paint,
        sch.trim,
        &TOP.map(|q| [y + q[0], b + q[1]]),
        x[0],
        x[1],
        [[0.0; 2]; 2],
    );
    p.block(
        Look::Paint,
        sch.trim,
        [x[0], y - 0.024, a - 0.045],
        [x[1], y + 0.024, a],
        0.005,
    );
    let n = ((x[1] - x[0]) / 0.118).round().max(2.0) as usize;
    let h = b - a;
    for k in 0..n {
        let u = x[0] + (x[1] - x[0]) * (k as f32 + 0.5) / n as f32;
        let w = 0.0185;
        p.block(
            Look::Paint,
            sch.trim,
            [u - w, y - w, a],
            [u + w, y + w, a + 0.10],
            0.002,
        );
        p.block(
            Look::Paint,
            sch.trim,
            [u - w, y - w, b - 0.09],
            [u + w, y + w, b],
            0.002,
        );
        let l = h - 0.19;
        let line: Vec<P> = [
            [0.95, 0.0],
            [0.50, 0.03],
            [0.98, 0.07],
            [0.52, 0.11],
            [1.08, 0.27],
            [1.12, 0.36],
            [0.72, 0.62],
            [0.50, 0.86],
            [0.98, 0.91],
            [0.50, 0.95],
            [0.95, 1.0],
        ]
        .iter()
        .map(|c| [c[0] * w, a + 0.10 + c[1] * l])
        .collect();
        p.lathe(Look::Paint, sch.trim, [u, y, 0.0], &line, 12);
    }
}

/// Crossed laths in a frame between the piers.
fn lattice(p: &mut Pen, x: [f32; 2], y: f32, z: [f32; 2], c: C) {
    if x[1] - x[0] < 0.2 || z[1] - z[0] < 0.2 {
        return;
    }
    let t = Quat::from_rotation_x(FRAC_PI_2);
    let frame = rect(
        f64::from(x[0]),
        f64::from(z[0]),
        f64::from(x[1]),
        f64::from(z[1]),
    );
    let mut q = p.within(Vec3::new(0.0, y + 0.03, 0.0), t);
    q.prism(Look::Paint, [0.02; 3], &f32s(&frame), -0.32, -0.31);
    let step = 0.115 * std::f64::consts::SQRT_2;
    let (w, h) = (f64::from(x[1] - x[0]), f64::from(z[1] - z[0]));
    let e = 0.0225 * std::f64::consts::SQRT_2;
    let n = ((w + h) / step).ceil() as i32;
    for s in [1.0f64, -1.0] {
        for k in 0..=n {
            let u = f64::from(x[0]) + step * f64::from(k) + if s > 0.0 { -h } else { 0.0 };
            let (b, g) = (f64::from(z[0]), f64::from(z[1]));
            let lath = vec![
                [u - e, b],
                [u + e, b],
                [u + e + s * h, g],
                [u - e + s * h, g],
            ];
            let cut = pitched::common(&lath, &frame);
            if cut.len() > 2 && signed_area(&cut) > 1e-4 {
                let d = if s > 0.0 { 0.0 } else { 0.0085 };
                q.prism(Look::Paint, c, &f32s(&cut), d, d + 0.008);
            }
        }
    }
    let r = 0.07;
    for (lo, hi) in [
        ([x[0], z[0]], [x[0] + r, z[1]]),
        ([x[1] - r, z[0]], [x[1], z[1]]),
        ([x[0] + r, z[0]], [x[1] - r, z[0] + r]),
        ([x[0] + r, z[1] - r], [x[1] - r, z[1]]),
    ] {
        q.block(
            Look::Paint,
            c,
            [lo[0], lo[1], 0.017],
            [hi[0], hi[1], 0.036],
            0.003,
        );
    }
}

/// Wooden steps from the porch to the path, between posts with ball tops.
fn flight(m: &mut HouseMesh, way: Vec3, n: usize, sch: &dress::Scheme) {
    let mut p = Pen::new(
        m,
        Vec3::new(way.x, way.y, 0.0),
        0.0,
        Owner::default(),
        0x57e9,
    );
    let half = STEPS / 2.0 - 0.02;
    let rise = way.z / n as f32;
    let grey = [0.20, 0.215, 0.215];
    for k in 1..n {
        let top = way.z - rise * k as f32;
        let d = GO * k as f32;
        // treads of two boards, hollowed by feet
        for (a, z) in [
            (-d - 0.035, -d + GO / 2.0 - 0.012),
            (-d + GO / 2.0 - 0.008, -d + GO + 0.002),
        ] {
            let rows: Vec<Vec<Vec3>> = (0..=20)
                .map(|i| {
                    let u = i as f32 / 10.0 - 1.0;
                    (0..=4)
                        .map(|j| {
                            let y = a + (z - a) * j as f32 / 4.0;
                            let dip = 0.005 * (-(u * 2.2).powi(2)).exp();
                            Vec3::new(u * (half + 0.03), y, top - dip)
                        })
                        .collect()
                })
                .collect();
            p.worn(Look::Paint, grey, &rows, top - 0.032);
        }
        p.block(
            Look::Paint,
            sch.trim,
            [-half, -d + 0.004, top - rise - 0.02],
            [half, -d + 0.022, top - 0.030],
            0.001,
        );
    }
    p.block(
        Look::Paint,
        sch.trim,
        [-half, -0.004, way.z - rise - 0.03],
        [half, 0.012, way.z - 0.027],
        0.001,
    );
    let far = GO * (n - 1) as f32;
    for s in [-1.0f32, 1.0] {
        let x = s * (half + 0.005);
        // closed string with a sunk panel
        let mut q = p.within(
            Vec3::new(x + if s > 0.0 { 0.0 } else { -0.038 }, 0.0, 0.0),
            Quat::IDENTITY,
        );
        q.mould(
            Look::Paint,
            sch.trim,
            &[
                [0.0, -0.10],
                [0.0, way.z - 0.005],
                [-far - 0.02, rise * 0.95],
                [-far - 0.06, rise * 0.95],
                [-far - 0.06, -0.10],
            ],
            0.0,
            0.038,
            [[0.0; 2]; 2],
        );
        // newel with a ball
        let c = [x + s * 0.02, -far - 0.10];
        let w = 0.062;
        let h = 1.06;
        p.block(
            Look::Paint,
            sch.trim,
            [c[0] - w - 0.014, c[1] - w - 0.014, -0.15],
            [c[0] + w + 0.014, c[1] + w + 0.014, 0.16],
            0.008,
        );
        p.block(
            Look::Paint,
            sch.trim,
            [c[0] - w, c[1] - w, 0.16],
            [c[0] + w, c[1] + w, h],
            0.005,
        );
        let mut q = p.within(Vec3::new(c[0], c[1], h), Quat::IDENTITY);
        craft::slab(
            &mut q,
            Look::Paint,
            sch.trim,
            [w + 0.028, w + 0.028],
            0.006,
            &[
                [0.028, -0.020],
                [0.010, -0.004],
                [0.0, 0.006],
                [0.0, 0.020],
                [0.020, 0.036],
            ],
        );
        q.lathe(
            Look::Paint,
            sch.accent,
            [0.0, 0.0, 0.034],
            &[
                [0.030, 0.0],
                [0.022, 0.014],
                [0.046, 0.034],
                [0.060, 0.064],
                [0.058, 0.090],
                [0.036, 0.118],
                [0.0, 0.128],
            ],
            24,
        );
        // rail and balusters down the slope
        let (a, b) = (
            Vec3::new(c[0], -0.02 + 0.115, way.z + 0.82),
            Vec3::new(c[0], c[1] + w, 0.92),
        );
        let path = [a, b];
        craft::sweep(
            &mut p,
            Look::Paint,
            sch.trim,
            &path,
            Vec3::Z,
            3.0,
            12,
            |_| [0.036, 0.026],
        );
        let low = |y: f32| {
            let t = (y - a.y) / (b.y - a.y);
            a.z + (b.z - a.z) * t
        };
        let foot = |y: f32| (way.z + y / far * (way.z - rise * 0.95)).min(way.z);
        let count = ((a.y - b.y) / 0.125) as usize;
        for k in 1..count {
            let y = a.y + (b.y - a.y) * k as f32 / count as f32;
            if y > -0.02 {
                continue;
            }
            let z = foot(y) - 0.01;
            spindle(&mut p, [c[0], y, z], low(y) - 0.02 - z, 0.019, sch.trim);
        }
    }
}

// ------------------------------------------------------------------ open fires

/// Plaster chimney breast with a wooden mantel on columns, a mirror over it, tiled cheeks, an
/// iron grate with logs, and a hearth of tiles. The room is at -Y.
#[allow(clippy::too_many_lines)]
pub(crate) fn fireplace(p: &mut Pen, x: f32, y: f32, h: f32, room: C, wood: C) {
    let w = Look::Varnish;
    let (fw, fh) = (0.40, 0.76);
    let f = -y;
    // the breast around the opening: masonry with plaster on the faces that show
    let skin = 0.014;
    for s in [-1.0f32, 1.0] {
        let (i, o) = (s * (fw + 0.13), s * (x - skin));
        p.block(
            Look::Brick,
            [0.30, 0.12, 0.08],
            [i.min(o), f + skin, 0.0],
            [i.max(o), y, h],
            0.0,
        );
        p.block(
            Look::Papered,
            room,
            [i.min(s * x), f, 0.0],
            [i.max(s * x), f + skin, h],
            0.0,
        );
        p.block(
            Look::Papered,
            room,
            [o.min(s * x), f + skin, 0.0],
            [o.max(s * x), y, h],
            0.0,
        );
    }
    p.block(
        Look::Papered,
        room,
        [-fw - 0.13, f, fh + 0.13],
        [fw + 0.13, f + skin, h],
        0.0,
    );
    let soot = [0.028, 0.025, 0.023];
    p.block(
        Look::Brick,
        soot,
        [-fw - 0.12, y - 0.06, 0.0],
        [fw + 0.12, y - 0.002, fh + 0.12],
        0.0,
    );
    for s in [-1.0f32, 1.0] {
        p.block(
            Look::Brick,
            soot,
            [s * fw, f + 0.05, 0.0],
            [s * (fw + 0.12), y - 0.06, fh + 0.12],
            0.0,
        );
    }
    p.block(
        Look::Brick,
        soot,
        [-fw, f + 0.05, fh],
        [fw, y - 0.06, fh + 0.12],
        0.0,
    );
    // glazed tiles around the opening
    const GLAZE: [[C; 2]; 4] = [
        [[0.045, 0.130, 0.085], [0.42, 0.33, 0.12]],
        [[0.160, 0.045, 0.030], [0.50, 0.42, 0.28]],
        [[0.050, 0.110, 0.190], [0.62, 0.60, 0.52]],
        [[0.230, 0.150, 0.050], [0.070, 0.10, 0.060]],
    ];
    let glaze = GLAZE[(p.chance(5) * 3.99) as usize];
    let t = 0.122;
    let rows = ((fh + 0.13) / t).round() as usize;
    let rh = (fh + 0.13) / rows as f32;
    let tile = |p: &mut Pen, a: [f32; 2], k: usize| {
        let c = glaze[usize::from(k % 4 == 3)];
        p.block(
            Look::Tile,
            c.map(|v| v * (0.85 + 0.3 * p.chance(k as u32 + 40))),
            [a[0] + 0.0012, f - 0.010, a[1] + 0.0012],
            [a[0] + 0.1288, f + 0.05, a[1] + rh - 0.0012],
            0.0025,
        );
    };
    for r in 0..rows {
        tile(p, [-fw - 0.13, rh * r as f32], r);
        tile(p, [fw + 0.0002, rh * r as f32], r + 1);
    }
    let n = 6;
    for k in 0..n {
        let u = -fw + 2.0 * fw * k as f32 / n as f32;
        p.block(
            Look::Tile,
            glaze[usize::from(k % 3 == 1)],
            [u + 0.0012, f - 0.010, fh + 0.0012],
            [u + 2.0 * fw / n as f32 - 0.0012, f + 0.05, fh + 0.128],
            0.0025,
        );
    }
    // hearth
    let (hx, hy) = (fw + 0.30, f - 0.42);
    let m = 10;
    for i in 0..m {
        for j in 0..3 {
            let (a, b) = (2.0 * hx / m as f32, 0.42 / 3.0);
            let q = [-hx + a * i as f32, hy + b * j as f32];
            p.block(
                Look::Tile,
                glaze[usize::from((i + j) % 2 == 0)].map(|v| v * 0.9),
                [q[0] + 0.001, q[1] + 0.001, 0.0],
                [q[0] + a - 0.001, q[1] + b - 0.001, 0.014],
                0.002,
            );
        }
    }
    p.block(
        w,
        wood,
        [-hx - 0.035, hy - 0.035, 0.0],
        [hx + 0.035, hy, 0.020],
        0.005,
    );
    for s in [-1.0f32, 1.0] {
        p.block(
            w,
            wood,
            [s * hx, hy, 0.0],
            [s * (hx + 0.035), f, 0.020],
            0.005,
        );
    }
    // iron basket with logs
    for s in [-1.0f32, 1.0] {
        p.bar(
            Look::BlackMetal,
            IRON,
            [s * 0.24, f + 0.06, 0.0],
            [s * 0.24, f + 0.06, 0.30],
            0.011,
            8,
        );
        p.lathe(
            Look::Brass,
            craft::BRASS,
            [s * 0.24, f + 0.06, 0.30],
            &[[0.010, 0.0], [0.022, 0.018], [0.018, 0.036], [0.0, 0.046]],
            14,
        );
    }
    for k in 0..4 {
        let z = 0.10 + 0.035 * k as f32;
        p.bar(
            Look::BlackMetal,
            IRON,
            [-0.24, f + 0.055, z],
            [0.24, f + 0.055, z],
            0.006,
            6,
        );
    }
    for (k, (a, z, r)) in [
        (0.02f32, 0.15f32, 0.050f32),
        (0.12, 0.155, 0.046),
        (0.07, 0.235, 0.043),
    ]
    .into_iter()
    .enumerate()
    {
        let j = 0.03 * (p.chance(k as u32 + 9) - 0.5);
        p.bar(
            Look::Wood,
            [0.16, 0.10, 0.06],
            [-0.21, f + 0.10 + a - j, z + j],
            [0.21, f + 0.10 + a + j, z - j],
            r,
            14,
        );
    }
    // mantel: pilasters with turned columns, frieze with a carved panel, shelf
    let (px, sh) = (fw + 0.13, 1.20);
    for s in [-1.0f32, 1.0] {
        let c = s * (px + 0.085);
        p.block(
            w,
            wood,
            [c - 0.085, f - 0.030, 0.0],
            [c + 0.085, f, sh],
            0.003,
        );
        p.block(
            w,
            wood,
            [c - 0.095, f - 0.120, 0.0],
            [c + 0.095, f, 0.16],
            0.006,
        );
        p.block(
            w,
            wood,
            [c - 0.070, f - 0.112, sh - 0.20],
            [c + 0.070, f, sh],
            0.005,
        );
        let l = sh - 0.36;
        let line: Vec<P> = [
            [0.046, 0.0],
            [0.046, 0.020],
            [0.028, 0.040],
            [0.040, 0.065],
            [0.026, 0.090],
            [0.034, 0.30],
            [0.036, 0.48],
            [0.028, 0.86],
            [0.042, 0.90],
            [0.030, 0.93],
            [0.044, 1.0],
        ]
        .iter()
        .map(|q| [q[0], 0.16 + q[1] * l])
        .collect();
        p.lathe(w, wood, [c, f - 0.068, 0.0], &line, 24);
    }
    let top = fh + 0.13;
    p.block(w, wood, [-px, f - 0.030, top], [px, f, sh], 0.003);
    raised(
        p,
        w,
        wood,
        [-px + 0.05, px - 0.05],
        [top + 0.045, sh - 0.045],
        f - 0.030,
        -0.014,
        0.026,
    );
    let swag = |k: f32| {
        let path: Vec<Vec3> = (0..=14)
            .map(|i| {
                let t = i as f32 / 14.0;
                Vec3::new(
                    k + 0.17 * (t - 0.5),
                    f - 0.050,
                    sh - 0.075 - 0.075 * (t * PI).sin(),
                )
            })
            .collect();
        path
    };
    for k in [-0.26f32, 0.0, 0.26] {
        craft::sweep(p, w, wood, &swag(k), Vec3::Y, 2.0, 8, |t| {
            let r = 0.007 + 0.009 * (t * PI).sin();
            [r, r * 0.8]
        });
    }
    let shelf: [P; 9] = [
        [f, sh - 0.030],
        [f - 0.060, sh - 0.030],
        [f - 0.085, sh - 0.012],
        [f - 0.150, sh],
        [f - 0.172, sh + 0.008],
        [f - 0.176, sh + 0.022],
        [f - 0.168, sh + 0.034],
        [f - 0.02, sh + 0.036],
        [f, sh + 0.036],
    ];
    let e = px + 0.21;
    p.mould(w, wood, &shelf, -e, e, [[0.0; 2]; 2]);
    // overmantel with a mirror
    let (oz, mx) = (sh + 0.036, px + 0.10);
    let ot = (h - 0.55).min(oz + 0.98);
    let d = 0.040;
    for (lo, hi) in [
        ([-mx, f - d, oz], [-mx + 0.10, f, ot]),
        ([mx - 0.10, f - d, oz], [mx, f, ot]),
        ([-mx + 0.10, f - d, oz], [mx - 0.10, f, oz + 0.08]),
        ([-mx + 0.10, f - d, ot - 0.11], [mx - 0.10, f, ot]),
    ] {
        p.block(w, wood, lo, hi, 0.005);
    }
    p.block(
        Look::Mirror,
        [0.86, 0.87, 0.86],
        [-mx + 0.10, f - 0.014, oz + 0.08],
        [mx - 0.10, f - 0.004, ot - 0.11],
        0.0,
    );
    p.mould(
        w,
        wood,
        &[
            [f, ot - 0.010],
            [f - 0.050, ot - 0.010],
            [f - 0.066, ot + 0.014],
            [f - 0.100, ot + 0.034],
            [f - 0.104, ot + 0.056],
            [f, ot + 0.060],
        ],
        -mx - 0.05,
        mx + 0.05,
        [[0.0; 2]; 2],
    );
    for s in [-1.0f32, 1.0] {
        spindle_wood(p, [s * (mx - 0.05), f - 0.062, oz], ot - oz - 0.012, wood);
    }
    // a clock between two vases
    let z = oz + 0.001;
    p.block(
        w,
        [0.075, 0.035, 0.020],
        [-0.125, f - 0.140, z],
        [0.125, f - 0.030, z + 0.030],
        0.006,
    );
    p.block(
        w,
        [0.075, 0.035, 0.020],
        [-0.100, f - 0.130, z + 0.030],
        [0.100, f - 0.036, z + 0.230],
        0.010,
    );
    let face = Quat::from_rotation_x(FRAC_PI_2);
    let mut q = p.within(Vec3::new(0.0, f - 0.130, z + 0.140), face);
    q.lathe(
        Look::Brass,
        craft::BRASS,
        [0.0; 3],
        &[[0.066, 0.0], [0.066, 0.006], [0.056, 0.009]],
        28,
    );
    q.lathe(
        Look::Paper,
        [0.80, 0.77, 0.68],
        [0.0; 3],
        &[[0.056, 0.0], [0.056, 0.0095], [0.0, 0.0096]],
        28,
    );
    q.block(
        Look::BlackMetal,
        IRON,
        [-0.0022, 0.0, 0.0098],
        [0.0022, 0.044, 0.0108],
        0.0,
    );
    q.block(
        Look::BlackMetal,
        IRON,
        [0.0, -0.0022, 0.0098],
        [0.032, 0.0022, 0.0108],
        0.0,
    );
    let vase =
        [[0.10, 0.17, 0.22], [0.30, 0.09, 0.06], [0.50, 0.46, 0.34]][(p.chance(8) * 2.99) as usize];
    for s in [-1.0f32, 1.0] {
        p.lathe(
            Look::Porcelain,
            vase,
            [s * (e - 0.17), f - 0.090, z],
            &[
                [0.030, 0.0],
                [0.034, 0.010],
                [0.026, 0.022],
                [0.052, 0.080],
                [0.056, 0.115],
                [0.040, 0.165],
                [0.020, 0.195],
                [0.022, 0.215],
                [0.034, 0.232],
                [0.028, 0.232],
                [0.0, 0.200],
            ],
            24,
        );
    }
}

fn spindle_wood(p: &mut Pen, at: [f32; 3], h: f32, c: C) {
    let line: Vec<P> = [
        [0.022, 0.0],
        [0.022, 0.05],
        [0.012, 0.07],
        [0.020, 0.10],
        [0.011, 0.13],
        [0.017, 0.40],
        [0.017, 0.60],
        [0.011, 0.87],
        [0.020, 0.90],
        [0.012, 0.93],
        [0.022, 0.95],
        [0.022, 1.0],
    ]
    .iter()
    .map(|q| [q[0], q[1] * h])
    .collect();
    p.lathe(Look::Varnish, c, at, &line, 16);
}

// ------------------------------------------------------------------ furnishing

/// Velvet curtains tied back over lace, under a deep valance with a fringe; plain roller shades
/// in the working rooms.
pub(crate) fn drapes(
    p: &mut Pen,
    (room, kind): (Id, Option<RoomKind>),
    x: [f32; 2],
    z: [f32; 2],
    id: Id,
) {
    const VELVET: [C; 4] = [
        [0.220, 0.028, 0.030],
        [0.050, 0.110, 0.070],
        [0.270, 0.130, 0.035],
        [0.060, 0.085, 0.150],
    ];
    let gold = [0.52, 0.36, 0.12];
    let fancy = matches!(
        kind,
        Some(RoomKind::Living | RoomKind::Dining | RoomKind::Bedroom | RoomKind::Office)
    );
    if !fancy {
        if kind.is_some() {
            // roller shade with a scalloped hem and a pull
            let (a, b) = (x[0] + 0.02, x[1] - 0.02);
            let top = z[1] - 0.03;
            let low = top - (top - z[0]) * (0.22 + 0.25 * p.chance(id.0 as u32));
            let cream = [0.66, 0.60, 0.45];
            p.bar(
                Look::Wood,
                [0.4, 0.26, 0.14],
                [a, -0.030, top],
                [b, -0.030, top],
                0.016,
                14,
            );
            let n = ((b - a) / 0.13).round().max(2.0) as usize;
            let mut hem = vec![[b, top], [a, top]];
            for k in 0..n {
                let (u, w) = (a + (b - a) * k as f32 / n as f32, (b - a) / n as f32);
                for i in 0..=6 {
                    let t = i as f32 / 6.0;
                    if k > 0 && i == 0 {
                        continue;
                    }
                    hem.push([u + w * t, low - 0.028 * (t * PI).sin()]);
                }
            }
            p.within(
                Vec3::new(0.0, -0.013, 0.0),
                Quat::from_rotation_x(FRAC_PI_2),
            )
            .prism(Look::Fabric, cream, &hem, 0.0, 0.0012);
        }
        return;
    }
    let color = VELVET[((room.0 >> 3) % 4) as usize];
    let c1 = p.chance(id.0 as u32 ^ 1);
    let (a, b) = (x[0] - 0.115, x[1] + 0.115);
    let top = z[1] + 0.17;
    let sheet =
        |p: &mut Pen, look: Look, c: C, rows: Vec<Vec<Vec3>>, t: f32| p.cloth(look, c, &rows, t);
    // cornice board on the wall
    p.mould(
        Look::Varnish,
        [0.17, 0.080, 0.038],
        &[
            [0.0, top - 0.035],
            [0.120, top - 0.035],
            [0.128, top - 0.010],
            [0.150, top + 0.012],
            [0.156, top + 0.030],
            [0.0, top + 0.034],
        ],
        a - 0.03,
        b + 0.03,
        [[0.0; 2]; 2],
    );
    for s in [-1.0f32, 1.0] {
        let edge = if s < 0.0 { a } else { b };
        let half = (b - a) / 2.0;
        let (n, m) = (30, 64);
        let tie = 0.62;
        let rows = (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                let zz = top - 0.03 - t * (top - 0.045);
                // full at the head, drawn in at the tie, falling loose below it
                let w = if t < tie {
                    let q = t / tie;
                    half * (0.94 - 0.76 * q.powf(2.4))
                } else {
                    let q = (t - tie) / (1.0 - tie);
                    half * (0.18 + 0.20 * (1.0 - (1.0 - q).powi(3)))
                };
                (0..=m)
                    .map(|k| {
                        let f = k as f32 / m as f32;
                        let phase =
                            f * 7.0 * std::f32::consts::TAU + (t * 2.0 + c1 * 6.0).sin() * 0.5;
                        let deep = (0.013 + 0.008 * (f * 7.0 + c1 * 9.0).sin()).min(w / 7.0 * 0.55);
                        Vec3::new(edge - s * w * f, 0.062 + phase.sin() * deep, zz)
                    })
                    .collect()
            })
            .collect();
        sheet(p, Look::Fabric, color, rows, 0.0010);
        // cord and tassel
        let zt = top - 0.03 - tie * (top - 0.045);
        let loop_: Vec<Vec3> = (0..=16)
            .map(|i| {
                let t = i as f32 / 16.0 * PI;
                Vec3::new(
                    edge - s * half * 0.19 * t.sin().max(0.0).powf(0.6),
                    0.062 - 0.036 * t.cos(),
                    zt + 0.05 - 0.05 * t.sin(),
                )
            })
            .collect();
        craft::sweep(p, Look::Fabric, gold, &loop_, Vec3::Z, 2.0, 8, |_| {
            [0.007, 0.007]
        });
        p.lathe(
            Look::Fabric,
            gold,
            [edge - s * half * 0.13, 0.100, zt - 0.150],
            &[
                [0.017, 0.0],
                [0.013, 0.075],
                [0.006, 0.085],
                [0.013, 0.100],
                [0.008, 0.118],
                [0.003, 0.125],
                [0.003, 0.16],
            ],
            12,
        );
    }
    // valance in swags, with a fringe
    let swags = ((b - a) / 0.42).round().max(2.0) as usize;
    let w = (b - a) / swags as f32;
    for k in 0..swags {
        let u0 = a + w * k as f32;
        let hang = |f: f32| 0.120 + 0.130 * (f * PI).sin();
        let rows = (0..=16)
            .map(|i| {
                let t = i as f32 / 16.0;
                (0..=20)
                    .map(|j| {
                        let f = j as f32 / 20.0;
                        let belly = (f * PI).sin();
                        Vec3::new(
                            u0 + w * f,
                            0.100
                                + 0.016 * belly
                                + 0.008
                                    * (t * 5.0 * std::f32::consts::TAU).sin()
                                    * belly.max(0.25)
                                    * t,
                            top - 0.03 - hang(f) * t,
                        )
                    })
                    .collect()
            })
            .collect();
        sheet(p, Look::Fabric, color.map(|v| v * 1.12), rows, 0.0025);
        for j in 0..24 {
            let f = (j as f32 + 0.5) / 24.0;
            let q = [
                u0 + w * f,
                0.103 + 0.016 * (f * PI).sin(),
                top - 0.03 - hang(f),
            ];
            p.bar(
                Look::Fabric,
                gold,
                [q[0], q[1], q[2] - 0.034],
                [q[0], q[1], q[2] + 0.004],
                0.0042,
                5,
            );
        }
    }
}

/// Parlor sofa or armchair: a carved and polished frame with a serpentine back, buttoned
/// velvet, scrolled arms and cabriole legs.
pub(crate) fn settee(p: &mut Pen, w: f32, d: f32, h: f32, cloth: C) {
    let wood = [0.170, 0.072, 0.034];
    let (x, y) = (w / 2.0, d / 2.0);
    let seat = 0.44;
    let tall = h.max(0.98);
    let one = w < 1.2;
    for s in [-1.0f32, 1.0] {
        craft::cabriole(
            p,
            wood,
            Vec3::new(s * (x - 0.045), -y + 0.045, 0.300),
            Vec3::new(s * 0.7, -1.0, 0.0),
            0.034,
        );
        let leg = craft::curve(
            &[
                Vec3::new(s * (x - 0.07), y + 0.02, 0.0),
                Vec3::new(s * (x - 0.07), y - 0.03, 0.16),
                Vec3::new(s * (x - 0.07), y - 0.06, 0.32),
            ],
            6,
        );
        craft::sweep(p, Look::Varnish, wood, &leg, Vec3::X, 4.0, 12, |t| {
            [0.018 + 0.006 * t, 0.020 + 0.006 * t]
        });
    }
    if !one {
        craft::cabriole(
            p,
            wood,
            Vec3::new(0.0, -y + 0.040, 0.300),
            Vec3::new(0.0, -1.0, 0.0),
            0.034,
        );
    }
    // front rail: a serpentine line with a carved drop at every leg
    let waves = if one { 1.0 } else { 2.0 };
    let mut rail: Vec<P> = vec![[x - 0.02, 0.335], [-x + 0.02, 0.335]];
    for k in 0..=48 {
        let u = k as f32 / 24.0 - 1.0;
        let c = (u * PI * waves).cos();
        let c = if one { -c } else { c };
        rail.push([u * (x - 0.02), 0.262 - 0.022 * c]);
    }
    let up = Quat::from_rotation_x(FRAC_PI_2);
    // drawn in X and Z: the ring runs clockwise from the front
    p.within(Vec3::new(0.0, -y + 0.042, 0.0), up)
        .prism(Look::Varnish, wood, &rail, 0.0, 0.036);
    for s in [-1.0f32, 1.0] {
        craft::sweep(
            p,
            Look::Varnish,
            wood,
            &[
                Vec3::new(s * (x - 0.035), -y + 0.03, 0.300),
                Vec3::new(s * (x - 0.055), y - 0.05, 0.300),
            ],
            Vec3::Z,
            6.0,
            12,
            |_| [0.014, 0.036],
        );
    }
    p.cushion(
        Look::Fabric,
        cloth,
        [-x + 0.03, -y + 0.012, 0.310],
        [x - 0.03, y - 0.10, seat + 0.02],
        0.30,
    );
    // back: height of its top edge, two shoulders and a crown in the middle
    let line = |u: f32| {
        let v = u.abs();
        let crown = 0.105 * (-(u / 0.30).powi(2)).exp();
        let shoulder = 0.050 * (-((v - 0.68) / 0.20).powi(2)).exp();
        tall - 0.115 + crown + shoulder - 0.17 * ((v - 0.80).max(0.0) / 0.20).powf(1.8)
    };
    let lean = |z: f32| y - 0.150 + 0.115 * ((z - seat) / (tall - seat)).clamp(0.0, 1.1);
    let bx = x - 0.055;
    let crest: Vec<Vec3> = (0..=60)
        .map(|k| {
            let u = k as f32 / 30.0 - 1.0;
            let z = line(u);
            Vec3::new(u * bx, lean(z) + 0.030, z)
        })
        .collect();
    craft::sweep(p, Look::Varnish, wood, &crest, Vec3::Z, 2.6, 16, |t| {
        let u = (t * 2.0 - 1.0).abs();
        [0.021, 0.024 + 0.016 * (-(u / 0.16).powi(2)).exp()]
    });
    // carved flower on the crown, leaves beside it
    let z = line(0.0);
    let mut q = p.within(Vec3::new(0.0, lean(z) + 0.004, z + 0.012), up);
    for k in 0..7 {
        let a = PI * 2.0 * k as f32 / 7.0;
        q.cushion(
            Look::Varnish,
            wood,
            [0.026 * a.cos() - 0.016, 0.026 * a.sin() - 0.016, -0.004],
            [0.026 * a.cos() + 0.016, 0.026 * a.sin() + 0.016, 0.016],
            1.0,
        );
    }
    q.cushion(
        Look::Varnish,
        wood,
        [-0.012, -0.012, 0.0],
        [0.012, 0.012, 0.024],
        1.0,
    );
    for s in [-1.0f32, 1.0] {
        for k in 0..3 {
            let u = 0.062 + 0.042 * k as f32;
            q.cushion(
                Look::Varnish,
                wood,
                [s * u - 0.026, -0.010 - 0.010 * k as f32, -0.002],
                [s * u + 0.026, 0.012 - 0.010 * k as f32, 0.012],
                1.0,
            );
        }
    }
    // buttoned velvet
    let pitch = 0.155f32;
    let cols = (2.0 * bx / pitch).round().max(3.0);
    let step = [2.0 * bx / cols, 0.115];
    let tuft = |u: f32, v: f32| {
        // depth of the nearest button and of the pleats that join them
        let (a, b) = (u / step[0], v / step[1]);
        let (m, n) = ((a + b).rem_euclid(2.0) - 1.0, (a - b).rem_euclid(2.0) - 1.0);
        let pleat = m.abs().max(n.abs());
        let hole = m.abs().min(n.abs());
        0.040 * (1.0 - pleat.powi(5)) * (1.0 - 0.45 * (hole * pleat).powi(4))
    };
    let (nz, nx) = (44usize, (2.0 * bx / 0.0135) as usize);
    let rows: Vec<Vec<Vec3>> = (0..=nz)
        .map(|i| {
            let t = i as f32 / nz as f32;
            (0..=nx)
                .map(|k| {
                    let u = k as f32 / nx as f32 * 2.0 - 1.0;
                    let z = seat - 0.02 + (line(u) - 0.012 - seat + 0.02) * t;
                    let rim = (1.0 - t).min((1.0 - u.abs()) * bx / 0.45).min(0.12) / 0.12;
                    let puff = tuft(u * bx, z - seat - 0.12) * rim.clamp(0.0, 1.0);
                    Vec3::new(u * (bx - 0.006), lean(z) - puff - 0.004, z)
                })
                .collect()
        })
        .collect();
    p.cloth(Look::Fabric, cloth, &rows, 0.010);
    // plain cloth on the outside
    let back: Vec<Vec<Vec3>> = (0..=6)
        .map(|i| {
            let t = i as f32 / 6.0;
            (0..=40)
                .map(|k| {
                    let u = k as f32 / 20.0 - 1.0;
                    let z = 0.29 + (line(u) - 0.29) * t;
                    Vec3::new(u * (bx - 0.004), lean(z) + 0.040, z)
                })
                .collect()
        })
        .collect();
    p.cloth(Look::Fabric, cloth, &back, 0.012);
    // arms: padded rest on a scrolled post
    for s in [-1.0f32, 1.0] {
        let ax = x - 0.050;
        let path = craft::curve(
            &[
                Vec3::new(s * (bx - 0.004), lean(0.70), 0.735),
                Vec3::new(s * (ax + 0.012), 0.06, 0.690),
                Vec3::new(s * (ax + 0.022), -y + 0.20, 0.672),
                Vec3::new(s * (ax + 0.020), -y + 0.105, 0.650),
                Vec3::new(s * (ax + 0.010), -y + 0.075, 0.600),
                Vec3::new(s * ax, -y + 0.125, 0.530),
                Vec3::new(s * (ax - 0.004), -y + 0.125, 0.430),
                Vec3::new(s * (ax - 0.004), -y + 0.080, 0.330),
            ],
            8,
        );
        craft::sweep(p, Look::Varnish, wood, &path, Vec3::X, 3.0, 14, |t| {
            [0.019 + 0.004 * (t * PI).sin(), 0.021]
        });
        p.cushion(
            Look::Fabric,
            cloth,
            [s * (ax + 0.014) - 0.040, -y + 0.185, 0.675],
            [s * (ax + 0.014) + 0.040, 0.09, 0.735],
            0.75,
        );
    }
}

/// Brass gas light with etched glass bowls on scrolled arms, hung from a plaster rose.
/// Z = 0 at the lamp's place, `top` is the ceiling.
pub(crate) fn gasolier(p: &mut Pen, top: f32) {
    let brass = [0.50, 0.34, 0.14];
    let plaster = [0.78, 0.74, 0.64];
    let mut rose = p.within(Vec3::Z * top, Quat::from_rotation_x(PI));
    rose.lathe(
        Look::Paint,
        plaster,
        [0.0; 3],
        &[
            [0.42, 0.0],
            [0.42, 0.010],
            [0.395, 0.020],
            [0.375, 0.012],
            [0.300, 0.014],
            [0.285, 0.028],
            [0.265, 0.016],
            [0.130, 0.020],
            [0.110, 0.042],
            [0.0, 0.050],
        ],
        48,
    );
    for k in 0..16 {
        // acanthus leaves around the middle
        let a = PI * 2.0 * k as f32 / 16.0;
        let mut q = rose.within(Vec3::ZERO, Quat::from_rotation_z(a));
        q.cushion(
            Look::Paint,
            plaster,
            [0.120, -0.022, 0.012],
            [0.255, 0.022, 0.036],
            0.9,
        );
    }
    let low = -0.78;
    p.bar(
        Look::Brass,
        brass,
        [0.0, 0.0, low + 0.2],
        [0.0, 0.0, top - 0.03],
        0.011,
        14,
    );
    let line: Vec<P> = [
        [0.0, 0.0],
        [0.014, 0.012],
        [0.024, 0.030],
        [0.010, 0.048],
        [0.030, 0.075],
        [0.056, 0.105],
        [0.060, 0.130],
        [0.030, 0.165],
        [0.016, 0.190],
        [0.030, 0.215],
        [0.018, 0.240],
        [0.015, 0.330],
        [0.030, 0.350],
        [0.012, 0.372],
    ]
    .to_vec();
    p.lathe(Look::Brass, brass, [0.0, 0.0, low], &line, 24);
    for k in 0..4 {
        let a = FRAC_PI_2 * k as f32 + 0.4;
        let d = Vec3::new(a.cos(), a.sin(), 0.0);
        let at = |r: f32, z: f32| d * r + Vec3::Z * (low + z);
        let arm = craft::curve(
            &[
                at(0.045, 0.12),
                at(0.12, 0.055),
                at(0.22, 0.060),
                at(0.29, 0.120),
                at(0.300, 0.170),
            ],
            7,
        );
        craft::sweep(p, Look::Brass, brass, &arm, Vec3::Z, 2.0, 10, |t| {
            let r = 0.0085 - 0.002 * t;
            [r, r]
        });
        // a curl above each arm
        let curl: Vec<Vec3> = (0..=22)
            .map(|i| {
                let t = i as f32 / 22.0;
                let (r, q) = (0.055 * (1.0 - 0.8 * t), t * 9.0);
                at(0.125 + r * q.cos(), 0.135 + r * q.sin())
            })
            .collect();
        craft::sweep(
            p,
            Look::Brass,
            brass,
            &curl,
            d.cross(Vec3::Z),
            2.0,
            8,
            |t| [0.0055 * (1.0 - 0.5 * t); 2],
        );
        let e = at(0.300, 0.170).to_array();
        p.lathe(
            Look::Brass,
            brass,
            e,
            &[
                [0.012, -0.01],
                [0.040, 0.006],
                [0.046, 0.016],
                [0.014, 0.020],
                [0.010, 0.050],
            ],
            20,
        );
        p.lathe(
            Look::Glow,
            [1.0, 0.80, 0.50],
            [e[0], e[1], e[2] + 0.018],
            &[
                [0.034, 0.0],
                [0.066, 0.030],
                [0.080, 0.070],
                [0.070, 0.105],
                [0.074, 0.120],
                [0.070, 0.120],
                [0.066, 0.105],
                [0.076, 0.070],
                [0.062, 0.032],
                [0.030, 0.004],
                [0.034, 0.0],
            ],
            28,
        );
    }
}

/// Heavy square post at the foot of the stair: panels with rosettes, a moulded cap and, with
/// `lamp`, a bronze stem with an etched globe.
pub(crate) fn newel(p: &mut Pen, at: [f32; 3], h: f32, wood: C, lamp: bool) {
    let look = Look::Varnish;
    let w = 0.074;
    let mut p = p.within(Vec3::from(at), Quat::IDENTITY);
    p.block(look, wood, [-w, -w, -0.16], [w, w, h - 0.04], 0.004);
    p.block(
        look,
        wood,
        [-w - 0.022, -w - 0.022, 0.0],
        [w + 0.022, w + 0.022, 0.15],
        0.006,
    );
    p.block(
        look,
        wood,
        [-w - 0.012, -w - 0.012, 0.15],
        [w + 0.012, w + 0.012, 0.180],
        0.008,
    );
    for k in 0..4 {
        let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(FRAC_PI_2 * k as f32));
        for z in [[0.215, 0.60], [0.79, h - 0.12]] {
            raised(&mut q, look, wood, [-0.048, 0.048], z, -w, -0.009, 0.016);
        }
        // rosette between the panels
        q.within(Vec3::new(0.0, -w, 0.695), Quat::from_rotation_x(FRAC_PI_2))
            .lathe(
                look,
                wood,
                [0.0; 3],
                &[
                    [0.052, 0.0],
                    [0.052, 0.008],
                    [0.044, 0.012],
                    [0.036, 0.005],
                    [0.030, 0.005],
                    [0.020, 0.014],
                    [0.0, 0.018],
                ],
                28,
            );
    }
    for z in [0.625, 0.755] {
        p.block(
            look,
            wood,
            [-w - 0.008, -w - 0.008, z],
            [w + 0.008, w + 0.008, z + 0.016],
            0.005,
        );
    }
    craft::slab(
        &mut p,
        look,
        wood,
        [w + 0.040, w + 0.040],
        0.004,
        &[
            [0.036, h - 0.085],
            [0.030, h - 0.060],
            [0.014, h - 0.046],
            [0.0, h - 0.036],
            [0.0, h - 0.016],
            [0.016, h - 0.004],
            [0.034, h],
        ],
    );
    if !lamp {
        p.lathe(
            look,
            wood,
            [0.0, 0.0, h - 0.002],
            &[
                [0.046, 0.0],
                [0.030, 0.012],
                [0.026, 0.024],
                [0.050, 0.046],
                [0.060, 0.076],
                [0.052, 0.106],
                [0.030, 0.126],
                [0.018, 0.134],
                [0.020, 0.146],
                [0.0, 0.158],
            ],
            32,
        );
        return;
    }
    let bronze = [0.20, 0.115, 0.050];
    p.lathe(
        Look::Brass,
        bronze,
        [0.0, 0.0, h - 0.002],
        &[
            [0.066, 0.0],
            [0.066, 0.010],
            [0.044, 0.022],
            [0.026, 0.044],
            [0.018, 0.075],
            [0.032, 0.100],
            [0.040, 0.140],
            [0.028, 0.190],
            [0.014, 0.225],
            [0.013, 0.330],
            [0.024, 0.345],
            [0.052, 0.362],
            [0.054, 0.376],
            [0.0, 0.378],
        ],
        32,
    );
    p.lathe(
        Look::Glow,
        [1.0, 0.82, 0.54],
        [0.0, 0.0, h + 0.370],
        &[
            [0.048, 0.0],
            [0.080, 0.028],
            [0.096, 0.072],
            [0.088, 0.118],
            [0.060, 0.152],
            [0.044, 0.166],
            [0.050, 0.182],
            [0.0, 0.176],
        ],
        32,
    );
}

/// Side of a stair closed with panels of wood that follow its slope. Drawn along X from `x[0]`,
/// under the line `top`; the room is at -Y.
pub(crate) fn spandrel(p: &mut Pen, x: [f32; 2], top: impl Fn(f32) -> f32, wood: C) {
    let look = Look::Varnish;
    let n = ((x[1] - x[0]) / 0.62).round().max(1.0) as usize;
    let w = (x[1] - x[0]) / n as f32;
    let up = Quat::from_rotation_x(FRAC_PI_2);
    let mut q = p.within(Vec3::ZERO, up);
    let whole = [
        [x[0], 0.0],
        [x[1], 0.0],
        [x[1], top(x[1])],
        [x[0], top(x[0])],
    ];
    q.prism(look, wood, &whole, 0.0, 0.010);
    let (stile, rail) = (0.095, 0.105);
    for k in 0..=n {
        let c = x[0] + w * k as f32;
        let (a, b) = ((c - stile / 2.0).max(x[0]), (c + stile / 2.0).min(x[1]));
        q.prism(
            look,
            wood,
            &[[a, 0.0], [b, 0.0], [b, top(b)], [a, top(a)]],
            0.010,
            0.030,
        );
    }
    for k in 0..n {
        let (a, b) = (
            x[0] + w * k as f32 + stile / 2.0,
            x[0] + w * (k + 1) as f32 - stile / 2.0,
        );
        // rails: at the floor, at chair height where there is room, and under the steps
        let mut from = 0.20;
        q.prism(
            look,
            wood,
            &[[a, 0.0], [b, 0.0], [b, from], [a, from]],
            0.010,
            0.030,
        );
        q.prism(
            look,
            wood,
            &[
                [a, top(a) - rail],
                [b, top(b) - rail],
                [b, top(b)],
                [a, top(a)],
            ],
            0.010,
            0.030,
        );
        let mut fields = Vec::new();
        if top(a).min(top(b)) - rail > 1.45 {
            q.prism(
                look,
                wood,
                &[[a, 0.88], [b, 0.88], [b, 0.98], [a, 0.98]],
                0.010,
                0.030,
            );
            fields.push([[a, from], [b, from], [b, 0.88], [a, 0.88]]);
            from = 0.98;
        }
        if top(a).min(top(b)) - rail > from + 0.12 {
            fields.push([[a, from], [b, from], [b, top(b) - rail], [a, top(a) - rail]]);
        }
        for f in fields {
            // a raised field with a step around it
            for (e, z) in [(0.022f32, 0.018f32), (0.050, 0.024)] {
                let g = [
                    [f[0][0] + e, f[0][1] + e],
                    [f[1][0] - e, f[1][1] + e],
                    [f[2][0] - e, f[2][1] - e * 1.4],
                    [f[3][0] + e, f[3][1] - e * 1.4],
                ];
                if g[2][1] - g[1][1] > 0.05 && g[3][1] - g[0][1] > 0.05 {
                    q.prism(look, wood, &g, z - 0.010, z);
                }
            }
        }
    }
}
