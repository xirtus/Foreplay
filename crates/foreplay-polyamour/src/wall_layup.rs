// SPDX-License-Identifier: MPL-2.0
//! Walls laid up from the pieces a builder sets (`foreplay-polyamour::wall_layup`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`lay`] takes the same wall as [`crate::moorish_arch::pierced`] (an outline in the plane of
//! the wall with openings cut through, `thick` deep, placed by a point and a turn) and builds it
//! from what a demolition would find in it: a bearing core of units in courses (lifts of rammed
//! earth, or brickwork in panels about a metre long), stepped round the openings and cut to their
//! curves, and a skin of render on either face in panels one bay wide, with the openings cut
//! through. Each unit and each skin panel is a closed solid of its own stuff. Mortar is never a
//! piece.
//!
//! The rules are those of the shared guide to demolishable buildings: bearing wall panels no
//! longer than 3 m, skins one a bay a floor, every bearing piece standing on the one below.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::handmade_kit::Rng;
use crate::moorish_arch::pierced;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;

/// What the bearing part of a wall is laid in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Core {
    pub stuff: Stuff,
    /// Length aimed at for a unit along the wall, and height of a course.
    pub length: f64,
    pub course: f64,
    pub tint: f32,
}

impl Core {
    /// Rammed earth (`tabia`, `pisé`): lifts as long and high as the formwork, about 2 m by
    /// 0.8 m in the Draa and Dades valleys (Wikipedia, "Rammed earth"; ICOMOS reports on the
    /// kasbahs of the Draa).
    pub fn rammed_earth() -> Self {
        Self { stuff: Stuff::Earth, length: 1.9, course: 0.8, tint: 0.0 }
    }
    /// Fired brick (`ajurr`) of Fes, laid in lime: panels of brickwork about 1 m long and 15
    /// courses (0.75 m) high, as the guide asks of brick that is rendered over.
    pub fn brickwork() -> Self {
        Self { stuff: Stuff::Brick, length: 1.05, course: 0.75, tint: 0.0 }
    }
    /// Sun-dried mud brick (`adobe`) of the upper storeys and towers of a kasbah.
    pub fn mud_brick() -> Self {
        Self { stuff: Stuff::Adobe, length: 1.0, course: 0.6, tint: 0.0 }
    }
}

/// Render on one face of a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skin {
    pub stuff: Stuff,
    pub thick: f64,
    /// Width aimed at for a panel; the joints between panels are moved off the openings.
    pub bay: f64,
    pub tint: f32,
}

impl Skin {
    /// Lime plaster (`tadelakt` outside, `gebs` coats inside), about 2.5 cm.
    pub fn lime(tint: f32) -> Self {
        Self { stuff: Stuff::Plaster, thick: 0.025, bay: 2.8, tint }
    }
    /// Earth render over rammed earth, about 3 cm.
    pub fn earth(tint: f32) -> Self {
        Self { stuff: Stuff::Adobe, thick: 0.03, bay: 2.8, tint }
    }
}

/// One wall: as for `pierced`, an outline (taken as its box) in `(u, y)` with `holes`, from
/// `w = -thick / 2` to `thick / 2`, set at `at` by `turn`. `skins[0]` covers the `-w` face and
/// `skins[1]` the `+w` face.
#[derive(Clone, Debug)]
pub struct Wall<'a> {
    pub outer: &'a [DVec2],
    pub holes: &'a [Vec<DVec2>],
    pub thick: f64,
    pub at: DVec3,
    pub turn: DMat3,
    pub core: Core,
    pub skins: [Option<Skin>; 2],
}

/// Shapes already made, by size, so equal units share one.
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct Layup(HashMap<[i64; 7], u32>);

fn q(v: f64) -> i64 {
    (v * 1000.0).round() as i64
}

/// Where the line at height `y` crosses `hole`: the lowest and highest `u`, if it does.
fn span(hole: &[DVec2], y: f64) -> Option<(f64, f64)> {
    let n = hole.len();
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in 0..n {
        let (a, b) = (hole[i], hole[(i + 1) % n]);
        if (a.y - y) * (b.y - y) <= 0.0 && (a.y - b.y).abs() > 1e-12 {
            let x = a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y);
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// The open stretches of the line at `y` from `u0` to `u1`, between the holes.
fn free(holes: &[Vec<DVec2>], y: f64, u0: f64, u1: f64) -> Vec<(f64, f64)> {
    let mut cut: Vec<(f64, f64)> = holes.iter().filter_map(|h| span(h, y)).collect();
    cut.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let mut x = u0;
    for (a, b) in cut {
        if a > x + 1e-6 {
            out.push((x, a.min(u1)));
        }
        x = x.max(b);
    }
    if u1 > x + 1e-6 {
        out.push((x, u1));
    }
    out.retain(|(a, b)| b - a > 0.02);
    out
}

impl Layup {
    fn unit(&mut self, m: &mut BuildingModel, lo: [f64; 2], hi: [f64; 2], h: f64, depth: f64, stuff: Stuff) -> (u32, f64) {
        let mid = (lo[0] + lo[1] + hi[0] + hi[1]) * 0.25;
        let key = [q(lo[0] - mid), q(lo[1] - mid), q(hi[0] - mid), q(hi[1] - mid), q(h), q(depth), stuff as i64];
        let id = *self.0.entry(key).or_insert_with(|| {
            let p = [DVec2::new(lo[0] - mid, -h * 0.5), DVec2::new(lo[1] - mid, -h * 0.5), DVec2::new(hi[1] - mid, h * 0.5), DVec2::new(hi[0] - mid, h * 0.5)];
            m.shape(pierced(&p, &[], depth), stuff)
        });
        (id, mid)
    }

    /// Builds `w` in `m`, bearing core and skins; returns how many pieces it set.
    pub fn lay(&mut self, m: &mut BuildingModel, rng: &mut Rng, w: &Wall) -> usize {
        let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
        for p in w.outer {
            (lo, hi) = (lo.min(*p), hi.max(*p));
        }
        let skin_t = |k: usize| w.skins[k].map_or(0.0, |s| s.thick);
        let (w0, w1) = (-w.thick * 0.5 + skin_t(0), w.thick * 0.5 - skin_t(1));
        let depth = (w1 - w0).max(0.02);
        let wc = (w0 + w1) * 0.5;
        let start = m.pieces.len();
        let (bears, tint) = (m.bears, m.tint);

        // ----- the core, course by course; courses split where an opening starts or ends, and
        // kept low where they pass an opening so the units follow its curve
        let mut lines = vec![lo.y];
        let mut y = lo.y;
        let mut k = 0;
        while y < hi.y - 1e-6 {
            let c = w.core.course * if k == 0 { 1.0 } else { 1.0 + rng.pm(0.04) };
            y = (y + c).min(hi.y);
            if hi.y - y < w.core.course * 0.3 {
                y = hi.y;
            }
            lines.push(y);
            k += 1;
        }
        for h in w.holes {
            for p in h {
                if p.y > lo.y + 0.05 && p.y < hi.y - 0.05 {
                    lines.push(p.y.clamp(lo.y, hi.y));
                }
            }
            let (b, t) = h.iter().fold((f64::MAX, f64::MIN), |(b, t), p| (b.min(p.y), t.max(p.y)));
            let mut y = b;
            while y < t {
                lines.push(y.clamp(lo.y, hi.y));
                y += 0.22;
            }
        }
        lines.sort_by(f64::total_cmp);
        lines.dedup_by(|a, b| (*a - *b).abs() < 0.04);
        m.bears = true;
        m.tint = w.core.tint;
        let mut course = 0usize;
        let mut last_full = lo.y;
        for pair in lines.windows(2) {
            let (ya, yb) = (pair[0], pair[1]);
            if yb - ya < 1e-3 {
                continue;
            }
            // stagger the joints once per full course
            if ya >= last_full + w.core.course * 0.9 {
                course += 1;
                last_full = ya;
            }
            let e = (yb - ya) * 0.02;
            let bottom = free(w.holes, ya + e, lo.x, hi.x);
            let top = free(w.holes, yb - e, lo.x, hi.x);
            let pairs: Vec<((f64, f64), (f64, f64))> = if bottom.len() == top.len() {
                bottom.into_iter().zip(top).collect()
            } else {
                // a hole begins inside the course: keep to what is clear all the way up
                let mut mid = free(w.holes, (ya + yb) * 0.5, lo.x, hi.x);
                for yy in [ya + e, yb - e] {
                    let f = free(w.holes, yy, lo.x, hi.x);
                    mid = mid
                        .into_iter()
                        .flat_map(|(a, b)| f.iter().filter_map(move |&(c, d)| (c.max(a) < d.min(b) - 0.02).then_some((c.max(a), d.min(b)))))
                        .collect();
                }
                mid.into_iter().map(|s| (s, s)).collect()
            };
            let shift = if course % 2 == 1 { w.core.length * 0.5 } else { 0.0 };
            for (b, t) in pairs {
                let (inner_lo, inner_hi) = (b.0.max(t.0), b.1.min(t.1));
                let mut cuts = Vec::new();
                let mut x = lo.x + shift + w.core.length;
                while x < inner_hi - 0.25 {
                    if x > inner_lo + 0.25 {
                        cuts.push(x + rng.pm(0.03));
                    }
                    x += w.core.length;
                }
                let n = cuts.len();
                for i in 0..=n {
                    let lo_u = [if i == 0 { b.0 } else { cuts[i - 1] }, if i == n { b.1 } else { cuts[i] }];
                    let hi_u = [if i == 0 { t.0 } else { cuts[i - 1] }, if i == n { t.1 } else { cuts[i] }];
                    if lo_u[1] - lo_u[0] < 0.01 && hi_u[1] - hi_u[0] < 0.01 {
                        continue;
                    }
                    let (id, mid) = self.unit(m, lo_u, hi_u, yb - ya, depth, w.core.stuff);
                    m.place(id, w.at + w.turn * DVec3::new(mid, (ya + yb) * 0.5, wc), w.turn, DVec3::ONE);
                }
            }
        }

        // ----- the skins: panels a bay wide, their joints moved to where no opening is
        m.bears = false;
        for (k, skin) in w.skins.iter().enumerate() {
            let Some(skin) = skin else { continue };
            m.tint = skin.tint;
            let clear = |u: f64| w.holes.iter().all(|h| h.iter().all(|p| p.x < u - 0.06) || h.iter().all(|p| p.x > u + 0.06));
            let n = ((hi.x - lo.x) / skin.bay).round().max(1.0) as usize;
            let mut joints = vec![lo.x];
            for i in 1..n {
                let want = lo.x + (hi.x - lo.x) * i as f64 / n as f64;
                let mut best = None;
                for s in 0..60 {
                    for sign in [1.0, -1.0] {
                        let u = want + sign * s as f64 * 0.05;
                        if best.is_none() && u > lo.x + 0.3 && u < hi.x - 0.3 && clear(u) {
                            best = Some(u);
                        }
                    }
                }
                if let Some(u) = best {
                    joints.push(u);
                }
            }
            joints.push(hi.x);
            joints.dedup_by(|a, b| (*a - *b).abs() < 0.2);
            let wz = if k == 0 { -w.thick * 0.5 + skin.thick * 0.5 } else { w.thick * 0.5 - skin.thick * 0.5 };
            for pair in joints.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let outer = [DVec2::new(a, lo.y), DVec2::new(b, lo.y), DVec2::new(b, hi.y), DVec2::new(a, hi.y)];
                let mine: Vec<Vec<DVec2>> = w.holes.iter().filter(|h| h.iter().all(|p| p.x > a && p.x < b)).cloned().collect();
                let mid = DVec2::new((a + b) * 0.5, (lo.y + hi.y) * 0.5);
                let local: Vec<DVec2> = outer.iter().map(|p| *p - mid).collect();
                let holes: Vec<Vec<DVec2>> = mine.iter().map(|h| h.iter().map(|p| *p - mid).collect()).collect();
                let id = m.shape(pierced(&local, &holes, skin.thick), skin.stuff);
                m.place(id, w.at + w.turn * DVec3::new(mid.x, mid.y, wz), w.turn, DVec3::ONE);
            }
        }
        m.bears = bears;
        m.tint = tint;
        m.pieces.len() - start
    }
}

/// The light version of the same wall: one piece, as before.
pub fn whole(m: &mut BuildingModel, w: &Wall, stuff: Stuff) {
    let id = m.shape(pierced(w.outer, w.holes, w.thick), stuff);
    m.place(id, w.at, w.turn, DVec3::ONE);
}

/// Empty mesh check used by tests: every piece of `m` from `from` on is a closed solid.
pub fn closed(mesh: &PieceMesh) -> bool {
    let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
    let key = |i: u32| mesh.vertices[i as usize].pos.map(|v| (f64::from(v) * 1e4).round() as i64);
    for t in mesh.indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (ka, kb) = (key(a), key(b));
            if ka == kb {
                continue;
            }
            *edges.entry((ka, kb)).or_default() += 1;
            *edges.entry((kb, ka)).or_default() -= 1;
        }
    }
    edges.values().all(|&c| c == 0)
}
