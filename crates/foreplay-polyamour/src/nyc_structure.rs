// SPDX-License-Identifier: MPL-2.0
//! Walls, vaults, floors and roofs that carry a building of masonry and timber
//! (`foreplay-polyamour::nyc_structure`).
//!
//! Licensed under `MPL-2.0`.
//!
//! What stands behind the stone faces of Federal Hall and City Hall: walls in panels with ways
//! through them and plaster on their faces, segmental brick vaults with rubble on top, floors of
//! timber beams with boards and a plaster ceiling, and roof trusses. All pieces are closed solids
//! and touch what carries them, as `docs/design/demolish-anything.md` asks.

use crate::building_model::Stuff;
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, soft_box};
use crate::classical::{lid, skin};
use crate::iron_glass::{Rolled, bar};
use crate::nyc_facade::Works;
use crate::nyc_masonry::{v2, v3};
use crate::roman_arch::{vault_panel, vault_web};
use bevy_math::{DMat3, DVec2, DVec3};

/// Point of the plan, (x, z), at a length along a wall and a depth across it.
pub(crate) type Plan<'a> = &'a dyn Fn(f64, f64) -> DVec2;

/// Solid between two outlines with as many corners; the upper one may slope.
pub(crate) fn solid(low: &[DVec3], top: &[DVec3]) -> PieceMesh {
    let n = low.len();
    let (mut low, mut top) = (low.to_vec(), top.to_vec());
    // round the way that turns the sides outwards
    if (0..n)
        .map(|i| (low[i] - low[0]).cross(low[(i + 1) % n] - low[0]).y)
        .sum::<f64>()
        < 0.0
    {
        low.reverse();
        top.reverse();
    }
    let mut m = skin(&[low.clone(), top.clone()], true);
    join(&mut m, &lid(&low, -DVec3::Y));
    let up = (top[n / 2] - top[0])
        .cross(top[1] - top[0])
        .normalize_or(DVec3::Y);
    join(&mut m, &lid(&top, if up.y < 0.0 { -up } else { up }));
    m
}

/// Brick, stone or plaster over a piece of plan: `s` along from `s[0]` to `s[1]`, `t` across,
/// from `y0` up to a level or slope.
pub(crate) fn panel(
    w: &mut Works,
    plan: Plan,
    s: [f64; 2],
    t: [f64; 2],
    y0: f64,
    top: &dyn Fn(DVec2) -> f64,
    bend: usize,
    stuff: Stuff,
) {
    let step = |i: usize| s[0] + (s[1] - s[0]) * i as f64 / bend as f64;
    let mut p: Vec<DVec2> = (0..=bend).map(|i| plan(step(i), t[0])).collect();
    p.extend((0..=bend).rev().map(|i| plan(step(i), t[1])));
    let low: Vec<DVec3> = p.iter().map(|q| v3(q.x, y0, q.y)).collect();
    let high: Vec<DVec3> = p.iter().map(|q| v3(q.x, top(*q), q.y)).collect();
    w.m.once(solid(&low, &high), stuff);
}

/// Way through a wall: from, to along it; bottom and top.
pub(crate) type Way = [f64; 4];

pub(crate) struct Wall<'a> {
    pub plan: Plan<'a>,
    pub long: f64,
    /// The two faces across.
    pub t: [f64; 2],
    pub y0: f64,
    pub top: &'a dyn Fn(DVec2) -> f64,
    pub ways: &'a [Way],
    pub bend: usize,
    pub stuff: Stuff,
    /// Which faces are plastered.
    pub coat: [bool; 2],
    /// Whether the start and the end stand free and are plastered too.
    pub ends: [bool; 2],
    pub size: f64,
}

impl Wall<'_> {
    pub fn lay(&self, w: &mut Works) {
        let mut cuts = vec![0.0, self.long];
        cuts.extend(
            self.ways
                .iter()
                .flat_map(|w| [w[0], w[1]])
                .filter(|s| *s > 0.02 && *s < self.long - 0.02),
        );
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 0.02);
        for c in cuts.windows(2) {
            let mid = (c[0] + c[1]) * 0.5;
            let mut free: Vec<[f64; 2]> = self
                .ways
                .iter()
                .filter(|w| w[0] < mid && w[1] > mid)
                .map(|w| [w[2], w[3]])
                .collect();
            free.sort_by(|a, b| a[0].total_cmp(&b[0]));
            // the piece over a way through reaches from side to side in one
            let n = if free.is_empty() {
                ((c[1] - c[0]) / self.size).round().max(1.0)
            } else {
                1.0
            };
            for i in 0..n as usize {
                let s = [i, i + 1].map(|i| c[0] + (c[1] - c[0]) * i as f64 / n);
                let mut at = self.y0;
                for f in &free {
                    if f[0] > at + 0.02 {
                        self.courses(w, s, at, &|_| f[0], f[0]);
                    }
                    at = at.max(f[1]);
                }
                let ends = [s[0], s[1]]
                    .into_iter()
                    .flat_map(|s| self.t.map(|t| (self.top)((self.plan)(s, t))));
                let least = ends.fold(f64::MAX, f64::min);
                if least > at + 0.02 {
                    self.courses(w, s, at, self.top, least);
                }
            }
        }
        // plaster in the ways through
        if self.coat[1] {
            w.light(|w| {
                for &[a, b, lo, hi] in self.ways.iter().filter(|w| w[1] - w[0] < 2.5) {
                    for (s, y) in [
                        ([a, a + COAT], [lo, hi]),
                        ([b - COAT, b], [lo, hi]),
                        ([a + COAT, b - COAT], [hi - COAT, hi]),
                    ] {
                        panel(w, self.plan, s, self.t, y[0], &|_| y[1], 1, Stuff::Plaster);
                    }
                }
            });
        }
    }
    fn courses(&self, w: &mut Works, s: [f64; 2], y0: f64, top: &dyn Fn(DVec2) -> f64, least: f64) {
        let n = ((least - y0) / self.size).round().max(1.0);
        let h = (least - y0) / n;
        for j in 0..n as usize {
            let (a, last) = (y0 + h * j as f64, j + 1 == n as usize);
            let flat = |_: DVec2| a + h;
            let t: &dyn Fn(DVec2) -> f64 = if last { top } else { &flat };
            panel(w, self.plan, s, self.t, a, t, self.bend, self.stuff);
            w.light(|w| {
                for (k, out) in [-COAT, COAT].into_iter().enumerate() {
                    if self.coat[k] {
                        let f = self.t[k];
                        panel(
                            w,
                            self.plan,
                            s,
                            [f.min(f + out), f.max(f + out)],
                            a,
                            t,
                            self.bend,
                            Stuff::Plaster,
                        );
                    }
                }
                // free ends
                for (k, (at, out)) in [(s[0], -COAT), (s[1], COAT)].into_iter().enumerate() {
                    if self.ends[k] && (at - [0.0, self.long][k]).abs() < 0.01 {
                        panel(
                            w,
                            self.plan,
                            [at.min(at + out), at.max(at + out)],
                            self.t,
                            a,
                            t,
                            1,
                            Stuff::Plaster,
                        );
                    }
                }
            });
        }
    }
}

/// Thickness of the plaster.
pub(crate) const COAT: f64 = 0.018;

pub(crate) type Soffit<'a> = &'a dyn Fn(f64, f64, f64) -> DVec3;

/// Brick vault with the soffit `at`, plaster under it and rubble on it, level at `top`.
pub(crate) fn vault(w: &mut Works, at: Soffit, n: [u32; 2], thick: f64, top: f64, wrap: bool) {
    vault_web(&mut w.m, at, n, thick, None, 3, wrap, Stuff::Brick);
    let fill = |u: f64, v: f64, d: f64| {
        let p = at(u, v, thick);
        v3(p.x, p.y + (top - p.y) * d, p.z)
    };
    let coat = |u: f64, v: f64, d: f64| at(u, v, d - COAT);
    let share = |i: u32, n: u32| [f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n)];
    for i in 0..n[0] {
        for j in 0..n[1] {
            let (u, v) = (share(i, n[0]), share(j, n[1]));
            w.m.once(
                vault_panel(&fill, u, v, 1.0, None, 3, 0.002),
                Stuff::Concrete,
            );
            w.light(|w| {
                w.m.once(
                    vault_panel(&coat, u, v, COAT, None, 3, 0.001),
                    Stuff::Plaster,
                )
            });
        }
    }
}

/// Segmental barrel over a rectangle whose floor lies at `floor`; it spans the shorter side.
pub(crate) fn room(w: &mut Works, lo: DVec2, hi: DVec2, floor: f64, k: f64, finish: Stuff) {
    let d = hi - lo;
    let along = d.x > d.y;
    let (span, long) = if along { (d.y, d.x) } else { (d.x, d.y) };
    let (rise, thick) = (span * 0.15, 0.24 * k);
    let r = (span * span * 0.25 + rise * rise) / (2.0 * rise);
    let half = (span * 0.5 / r).asin();
    let foot = floor - FLAG - 0.08 * k - thick - rise;
    let at = |u: f64, v: f64, e: f64| {
        let a = half * (2.0 * u - 1.0);
        let (s, c) = a.sin_cos();
        // the back stays between the walls
        let x = ((r + e) * s).clamp(-span * 0.5, span * 0.5) + span * 0.5;
        let y = foot + rise - r + (r + e) * c;
        if along {
            v3(lo.x + long * v, y, lo.y + x)
        } else {
            v3(lo.x + x, y, lo.y + long * v)
        }
    };
    let n = [
        ((span / (1.1 * k)).round() as u32).max(3) | 1,
        ((long / (1.3 * k)).round() as u32).max(1),
    ];
    vault(w, &at, n, thick, floor - FLAG, false);
    w.m.tint = if finish == Stuff::Marble { 4.0 } else { 0.0 };
    w.light(|w| w.slabs(lo, hi, [floor - FLAG, floor], 1.0 * k, finish));
    w.m.tint = 0.0;
}

/// Thickness of the paving.
pub(crate) const FLAG: f64 = 0.06;

/// Straight beam of the section `size` (width, depth) from `a` to `b`, its top on the line.
pub(crate) fn beam(w: &mut Works, a: DVec3, b: DVec3, size: DVec2, stuff: Stuff) {
    let d = (b - a).normalize_or(DVec3::X);
    let side = d.cross(DVec3::Y).normalize_or(DVec3::Z);
    let up = side.cross(d);
    let (x, l) = (size * 0.5, a.distance(b));
    let m = soft_box(v3(-l * 0.5, -x.y, -x.x), v3(l * 0.5, x.y, x.x), 0.0);
    let id = w.m.shape(m, stuff);
    w.m.place(
        id,
        (a + b) * 0.5 - up * x.y,
        DMat3::from_cols(d, up, side),
        DVec3::ONE,
    );
}

/// Floor of timber beams over a rectangle, spanning its shorter side: boards on top at `floor` and
/// plaster below. The beams rest their ends in the walls, 6 cm past the rectangle.
pub(crate) fn timber_floor(w: &mut Works, lo: DVec2, hi: DVec2, floor: f64, k: f64, boards: bool) {
    let d = hi - lo;
    let along = d.x > d.y;
    let (span, long) = if along { (d.y, d.x) } else { (d.x, d.y) };
    let at = |s: f64, t: f64, y: f64| {
        if along {
            v3(lo.x + s, y, lo.y + t)
        } else {
            v3(lo.x + t, y, lo.y + s)
        }
    };
    let board = 0.032;
    let deep = (span * 0.055).clamp(0.20 * k, 0.40 * k);
    let n = (long / (0.60 * k)).round().max(2.0);
    for i in 0..n as usize {
        let s = long * (i as f64 + 0.5) / n;
        beam(
            w,
            at(s, -0.06, floor - board),
            at(s, span + 0.06, floor - board),
            v2(0.10 * k, deep),
            Stuff::Timber,
        );
    }
    let mut sheets = |y: [f64; 2], size: DVec2, stuff: Stuff| {
        let m = (v2(long, span) / size).round().max(DVec2::ONE);
        for i in 0..m.x as usize {
            for j in 0..m.y as usize {
                let p = |i: usize, j: usize, y: f64| {
                    at(long * i as f64 / m.x, span * j as f64 / m.y, y)
                };
                let (a, b) = (p(i, j, y[0]), p(i + 1, j + 1, y[1]));
                w.light(|w| {
                    w.m.block(
                        a + v3(0.001, 0.0, 0.001),
                        b - v3(0.001, 0.0, 0.001),
                        0.0,
                        stuff,
                    )
                });
            }
        }
    };
    if boards {
        // boards across the beams, as long as three or four of them reach
        sheets([floor - board, floor], v2(2.4, 0.24) * k, Stuff::Timber);
    }
    sheets(
        [floor - board - deep - 0.02, floor - board - deep],
        v2(1.5, 1.5) * k,
        Stuff::Plaster,
    );
}

/// Low roof between two bearing walls: timber trusses from `a` to `b` moved along `run`, purlins,
/// boards and lead. The feet lie at the height of `a` and `b`.
pub(crate) fn truss_roof(w: &mut Works, a: DVec3, b: DVec3, run: DVec3, rise: f64, k: f64) {
    let span = a.distance(b);
    let long = run.length();
    let n = (long / (3.0 * k)).round().max(1.0);
    let foot = 0.28 * k;
    let mid = (a + b) * 0.5;
    let top = mid + DVec3::Y * (rise + foot);
    let posts = ((span / (3.2 * k)).round() as usize).max(2);
    for i in 0..=n as usize {
        let at = run * (0.02 + 0.96 * i as f64 / n);
        let side = v2(0.20 * k, foot);
        // the tie beam in two halves, scarfed under the king post
        let up = DVec3::Y * foot;
        for (p, q) in [(a, mid), (mid, b)] {
            beam(w, p + up + at, q + up + at, side, Stuff::Timber);
        }
        beam(w, a + up + at, top + at, v2(0.18, 0.22) * k, Stuff::Timber);
        beam(w, b + up + at, top + at, v2(0.18, 0.22) * k, Stuff::Timber);
        for j in 1..posts {
            let t = j as f64 / posts as f64;
            let h = rise * (1.0 - (2.0 * t - 1.0).abs());
            let c = a.lerp(b, t) + at + up;
            let half = 0.09 * k;
            w.m.block(
                c - v3(half, 0.0, half),
                c + v3(half, (h - 0.12 * k).max(0.05), half),
                0.0,
                Stuff::Timber,
            );
        }
    }
    // purlins from truss to truss, boards and lead over them
    let rows = ((span * 0.5 / (1.35 * k)).round()).max(2.0);
    for (from, to) in [(a, top), (b, top)] {
        let from = from + DVec3::Y * foot;
        let lift = 0.13 * k;
        for j in 0..=rows as usize {
            let p = from.lerp(to, (j as f64 / rows).clamp(0.02, 0.985)) + DVec3::Y * lift;
            for i in 0..n as usize {
                let s = |i: usize| run * (0.02 + 0.96 * i as f64 / n);
                beam(w, p + s(i), p + s(i + 1), v2(0.10 * k, lift), Stuff::Timber);
            }
        }
        w.light(|w| {
            let cols = (long / (1.8 * k)).round().max(1.0);
            for j in 0..rows as usize {
                for i in 0..cols as usize {
                    let p = |i: usize, j: usize| {
                        from.lerp(to, j as f64 / rows)
                            + run * (i as f64 / cols)
                            + DVec3::Y * (lift + 0.002)
                    };
                    let q = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)];
                    let up = |h: f64| q.map(|q| q + DVec3::Y * h);
                    w.m.once(solid(&q, &up(0.025)), Stuff::Timber);
                    w.m.once(solid(&up(0.026), &up(0.029)), Stuff::Lead);
                }
            }
        });
    }
}

/// Rolled steel beam from `a` to `b`, its top on the line.
pub(crate) fn steel(w: &mut Works, a: DVec3, b: DVec3, wide: f64, deep: f64) {
    let up = v3(0.0, deep * 0.5, 0.0);
    let t = (deep * 0.055).clamp(0.012, 0.045);
    w.m.once(
        bar(Rolled::Joist(wide, deep, t), a - up, b - up, DVec3::Y),
        Stuff::Steel,
    );
}

/// Steel post in lengths of about `size`.
pub(crate) fn post(w: &mut Works, at: DVec2, y: [f64; 2], wide: f64, size: f64) {
    let n = ((y[1] - y[0]) / size).round().max(1.0);
    for i in 0..n as usize {
        let h = |i: usize| y[0] + (y[1] - y[0]) * i as f64 / n;
        w.m.once(
            bar(
                Rolled::Joist(wide, wide, wide * 0.08),
                v3(at.x, h(i), at.y),
                v3(at.x, h(i + 1), at.y),
                DVec3::X,
            ),
            Stuff::Steel,
        );
    }
}

/// What a [`steel_floor`] carries and shows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Deck {
    /// Paving on the concrete; none for a ceiling that hangs under a roof.
    pub finish: Option<Stuff>,
    pub ceiling: bool,
}

/// Fireproof floor over a rectangle: steel beams across the shorter side, concrete between them,
/// paving with its top at `floor`, plaster below. The beams rest 8 cm in the walls.
pub(crate) fn steel_floor(w: &mut Works, lo: DVec2, hi: DVec2, floor: f64, k: f64, deck: Deck) {
    let d = hi - lo;
    let along = d.x > d.y;
    let (span, long) = if along { (d.y, d.x) } else { (d.x, d.y) };
    let at = |s: f64, t: f64, y: f64| {
        if along {
            v3(lo.x + s, y, lo.y + t)
        } else {
            v3(lo.x + t, y, lo.y + s)
        }
    };
    let (pave, slab) = if deck.finish.is_some() {
        (0.04 * k, 0.14 * k)
    } else {
        (0.0, 0.0)
    };
    let deep = (span / 22.0).clamp(0.20 * k, 0.60 * k);
    let n = (long / (2.7 * k)).ceil().max(1.0);
    let top = floor - pave - slab;
    for i in 0..n as usize {
        let s = long * (i as f64 + 0.5) / n;
        // long beams come in two lengths, joined in the middle
        let cuts: &[f64] = if span > 9.0 * k {
            &[-0.08, 0.5, 1.08]
        } else {
            &[-0.08, 1.08]
        };
        for c in cuts.windows(2) {
            let t = |c: f64| {
                if c < 0.0 {
                    -0.08
                } else if c > 1.0 {
                    span + 0.08
                } else {
                    span * c
                }
            };
            steel(
                w,
                at(s, t(c[0]), top),
                at(s, t(c[1]), top),
                deep * 0.45,
                deep,
            );
        }
    }
    let sheets = |w: &mut Works, n: DVec2, y: [f64; 2], stuff: Stuff| {
        let e = v2(long, span) / n;
        let size = if along {
            v3(e.x - 0.002, y[1] - y[0], e.y - 0.002)
        } else {
            v3(e.y - 0.002, y[1] - y[0], e.x - 0.002)
        };
        for i in 0..n.x as usize {
            for j in 0..n.y as usize {
                w.cube(
                    at(e.x * (i as f64 + 0.5), e.y * (j as f64 + 0.5), y[0]),
                    size,
                    0.0,
                    0.0,
                    stuff,
                );
            }
        }
    };
    let of = |size: f64| (v2(long, span) / (size * k)).round().max(DVec2::ONE);
    if let Some(finish) = deck.finish {
        // each slab lies on the beam under its middle
        sheets(
            w,
            v2(n, (span / (6.2 * k)).ceil()),
            [top, top + slab],
            Stuff::Concrete,
        );
        w.light(|w| sheets(w, of(2.2), [top + slab, floor], finish));
    }
    if deck.ceiling {
        w.light(|w| sheets(w, of(2.3), [top - deep - 0.025, top - deep], Stuff::Plaster));
    }
}

/// Steel under a slope of the roof whose corners are given foot to ridge as for
/// [`crate::nyc_facade::slope`]: rafters, purlins between them, boards, and a beam at the ridge.
pub(crate) fn slope_frame(w: &mut Works, q: [DVec3; 4], k: f64) {
    let up = ((q[3] - q[0]) + (q[2] - q[1])) * 0.5;
    let mut n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
    if n.y < 0.0 {
        n = -n;
    }
    let at = |u: f64, v: f64, d: f64| q[0].lerp(q[1], u).lerp(q[3].lerp(q[2], u), v) - n * d;
    let cols = (q[0].distance(q[1]) / (2.7 * k)).ceil().max(1.0) as usize;
    let rows = (up.length() / (2.4 * k)).ceil().max(1.0) as usize;
    let u = |i: usize| (i as f64 / cols as f64).clamp(0.004, 0.996);
    let v = |j: usize| (j as f64 / rows as f64).clamp(0.012, 0.99);
    let (deep, skin) = (0.26 * k, 0.03);
    for i in 0..=cols {
        let half = if up.length() > 9.0 * k {
            &[0.0, 0.5, 1.0][..]
        } else {
            &[0.0, 1.0]
        };
        for h in half.windows(2) {
            let (a, b) = (
                at(u(i), h[0], skin + deep * 0.5),
                at(u(i), h[1], skin + deep * 0.5),
            );
            w.m.once(
                bar(Rolled::Joist(0.14 * k, deep, 0.014 * k), a, b, n),
                Stuff::Steel,
            );
        }
    }
    for i in 0..cols {
        for j in 0..=rows {
            let (a, b) = (
                at(u(i), v(j), skin + 0.06 * k),
                at(u(i + 1), v(j), skin + 0.06 * k),
            );
            // they hold up boards and tiles only
            if a.distance(b) > 0.3 * k {
                w.light(|w| {
                    w.m.once(
                        bar(Rolled::Joist(0.07 * k, 0.12 * k, 0.010 * k), a, b, n),
                        Stuff::Steel,
                    )
                });
            }
        }
        w.light(|w| {
            for j in 0..rows {
                let e = |i: usize| i as f64 / cols as f64;
                let f = |j: usize| j as f64 / rows as f64;
                let p = |d: f64| {
                    [
                        at(e(i), f(j), d),
                        at(e(i + 1), f(j), d),
                        at(e(i + 1), f(j + 1), d),
                        at(e(i), f(j + 1), d),
                    ]
                };
                let (low, top) = (p(skin), p(0.002));
                if low[2].distance(low[3]) < 0.02 {
                    w.m.once(solid(&low[..3], &top[..3]), Stuff::Timber);
                } else {
                    w.m.once(solid(&low, &top), Stuff::Timber);
                }
            }
        });
    }
    let ridge = q[3].distance(q[2]);
    if ridge > 1.0 {
        let n = (ridge / (5.0 * k)).ceil();
        for i in 0..n as usize {
            let p = |i: usize| q[3].lerp(q[2], i as f64 / n) - DVec3::Y * 0.10 * k;
            steel(w, p(i), p(i + 1), 0.16 * k, 0.30 * k);
        }
    }
}

/// Roof truss of steel between the feet `a` and `b`, `rise` high in the middle: a chord along the
/// line, posts and diagonals up to the two rafters. `flat` cuts the peak off.
pub(crate) fn roof_truss(w: &mut Works, a: DVec3, b: DVec3, rise: f64, foot: f64, k: f64) {
    let span = a.distance(b);
    let n = ((span / (3.4 * k)).round() as usize).max(2) / 2 * 2;
    let p = |i: usize| a.lerp(b, i as f64 / n as f64);
    let top = |i: usize| {
        p(i) + DVec3::Y * (foot + (rise - foot) * (1.0 - (2.0 * i as f64 / n as f64 - 1.0).abs()))
    };
    let mut lay = |p: DVec3, q: DVec3, wide: f64, deep: f64| {
        let side = (b - a).cross(DVec3::Y).normalize_or(DVec3::Z);
        w.m.once(
            bar(
                Rolled::Joist(wide, deep, deep * 0.09),
                p,
                q,
                side.cross(q - p).normalize_or(DVec3::Y),
            ),
            Stuff::Steel,
        );
    };
    for i in 0..n {
        lay(p(i), p(i + 1), 0.24 * k, 0.26 * k);
        lay(top(i), top(i + 1), 0.24 * k, 0.24 * k);
        // diagonals fall towards the middle
        let (u, v) = if i < n / 2 {
            (top(i), p(i + 1))
        } else {
            (top(i + 1), p(i))
        };
        lay(u, v, 0.14 * k, 0.14 * k);
    }
    for i in 0..=n {
        lay(p(i), top(i), 0.16 * k, 0.16 * k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_model::Storey;

    #[test]
    fn a_house_of_these_parts_can_be_demolished() {
        let mut w = Works::new();
        w.m.storeys.push(Storey {
            outline: vec![],
            holes: vec![],
            elevation: 0.0,
            height: 7.0,
        });
        let flat = |y: f64| move |_: DVec2| y;
        for e in [-3.0, 3.0] {
            let plan = |s: f64, t: f64| v2(e + t, s);
            Wall {
                plan: &plan,
                long: 9.0,
                t: [-0.2, 0.2],
                y0: -1.0,
                top: &flat(7.0),
                ways: &[[2.0, 3.0, 0.0, 2.1]],
                bend: 1,
                stuff: Stuff::Brick,
                coat: [true; 2],
                ends: [true; 2],
                size: 1.2,
            }
            .lay(&mut w);
        }
        room(&mut w, v2(-2.8, 0.0), v2(2.8, 9.0), 3.0, 1.0, Stuff::Marble);
        timber_floor(&mut w, v2(-2.8, 0.0), v2(2.8, 9.0), 6.5, 1.0, true);
        truss_roof(
            &mut w,
            v3(-3.1, 7.0, 0.0),
            v3(3.1, 7.0, 0.0),
            DVec3::Z * 9.0,
            1.2,
            1.0,
        );
        crate::demolish::demolishable(&w.m).unwrap();
    }

    #[test]
    fn a_hall_of_steel_can_be_demolished() {
        let mut w = Works::new();
        w.m.storeys.push(Storey {
            outline: vec![],
            holes: vec![],
            elevation: 0.0,
            height: 12.0,
        });
        let flat = |y: f64| move |_: DVec2| y;
        for e in [-6.0, 6.0] {
            let plan = |s: f64, t: f64| v2(e + t, s);
            Wall {
                plan: &plan,
                long: 14.0,
                t: [-0.3, 0.3],
                y0: -1.0,
                top: &flat(8.0),
                ways: &[],
                bend: 1,
                stuff: Stuff::Brick,
                coat: [true; 2],
                ends: [true; 2],
                size: 2.8,
            }
            .lay(&mut w);
        }
        let deck = Deck {
            finish: Some(Stuff::Terracotta),
            ceiling: true,
        };
        steel_floor(&mut w, v2(-5.7, 0.0), v2(5.7, 14.0), 4.0, 1.0, deck);
        for i in 0..4 {
            let z = 0.5 + 13.0 * f64::from(i) / 3.0;
            roof_truss(&mut w, v3(-6.1, 8.1, z), v3(6.1, 8.1, z), 3.0, 0.3, 1.0);
        }
        for e in [-1.0, 1.0] {
            slope_frame(
                &mut w,
                [
                    v3(e * 6.6, 8.3, 0.0),
                    v3(e * 6.6, 8.3, 14.0),
                    v3(0.0, 11.4, 14.0),
                    v3(0.0, 11.4, 0.0),
                ],
                1.0,
            );
        }
        crate::demolish::demolishable(&w.m).unwrap();
    }
}
