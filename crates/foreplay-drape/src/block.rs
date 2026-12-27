// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clothes cut from the pieces a tailor would draw: a front, a back and
//! sleeves set into an armhole. See `docs/design/drape2.md`.
//!
//! The garment is still hung on the wearer as one closed sheet, with the outline of its
//! [`Design`](crate::Design). The armhole is then laid into that sheet, each part of it is
//! spread over its real piece, and the solver pulls the cloth into that shape.

use crate::pattern::{Sewn, past_armhole};
use crate::tailor::{Measures, curve};
use bevy_math::Vec2;
use std::collections::HashMap;

/// How much more cloth than body, as a share: 0.1 is a tenth more, less than 0 stretches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    pub chest: f32,
    pub waist: f32,
    pub hips: f32,
    pub arm: f32,
    /// How much longer the top of the sleeve is than the armhole, metres.
    pub cap: f32,
    /// How far under the armpit the armhole goes, metres.
    pub deep: f32,
}

impl Block {
    /// Thin cotton with some stretch, on the skin.
    pub const STRETCH: Self = Self { chest: -0.04, waist: -0.07, hips: -0.05, arm: 0.0, cap: 0.0, deep: 0.008 };
    /// A T-shirt that fits.
    pub const TEE: Self = Self { chest: 0.07, waist: 0.17, hips: 0.07, arm: 0.14, cap: 0.002, deep: 0.022 };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Edge {
    Neck,
    Shoulder,
    Armhole,
    Side,
    Hem,
    Waist,
    /// The seam between the two legs, from between them up to the waist.
    Rise,
    Inseam,
}

/// Half of a piece that is the same left and right, `x` out from its middle, `y` up, metres.
/// A sleeve has a front half and a back half, for they differ at the top.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub name: &'static str,
    /// One after the other from the middle of the top to the middle of the bottom.
    pub edges: Vec<(Edge, Vec<Vec2>)>,
}

impl Piece {
    #[must_use]
    pub fn edge(&self, e: Edge) -> &[Vec2] {
        self.edges.iter().find(|x| x.0 == e).map_or(&[], |x| &x.1)
    }

    #[must_use]
    pub fn long(&self, e: Edge) -> f32 {
        long(self.edge(e))
    }
}

/// Two edges that are sewn together, each by its piece in [`Pattern::pieces`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seam {
    pub a: (usize, Edge),
    pub b: (usize, Edge),
    /// How much longer `a` is meant to be, metres.
    pub ease: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pattern {
    pub pieces: Vec<Piece>,
    pub seams: Vec<Seam>,
}

/// More than this and a seam puckers, metres.
const PUCKER: f32 = 0.003;

impl Pattern {
    /// What a tailor would send back: seams whose two edges do not fit, and by how many metres
    /// the first is too long.
    #[must_use]
    pub fn misfits(&self) -> Vec<(Seam, f32)> {
        self.seams.iter().map(|s| (*s, self.pieces[s.a.0].long(s.a.1) - self.pieces[s.b.0].long(s.b.1) - s.ease)).filter(|s| s.1.abs() > PUCKER).collect()
    }
}

pub(crate) fn long(line: &[Vec2]) -> f32 {
    line.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// The place `share` of the way along a line.
fn along(line: &[Vec2], share: f32) -> Vec2 {
    let mut left = long(line) * share;
    for w in line.windows(2) {
        let l = w[0].distance(w[1]);
        if left <= l {
            return w[0].lerp(w[1], left / l.max(1e-9));
        }
        left -= l;
    }
    line.last().copied().unwrap_or_default()
}

/// A curve with its end.
pub(crate) fn bow(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Vec<Vec2> {
    let mut v = curve(a, b, c, d);
    v.push(d);
    v
}

/// Half the top of a sleeve: from the middle, `high` over the armpit, down to `half`.
fn cap(half: f32, high: f32, front: bool) -> Vec<Vec2> {
    let (t, u) = (Vec2::new(0.0, high), Vec2::new(half, 0.0));
    let m = if front { Vec2::new(0.52 * half, 0.44 * high) } else { Vec2::new(0.56 * half, 0.52 * high) };
    let way = Vec2::new(0.12 * half, -0.24 * high);
    let mut v = curve(t, t + Vec2::X * 0.28 * half, m - way, m);
    v.extend(bow(m, m + way, u - Vec2::X * 0.24 * half, u));
    v
}

/// What the outline of the garment says besides the ease.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    /// Neck hole: half the width, depth in front and behind.
    pub neck: [f32; 3],
    /// From the shoulder down the arm, metres, and as a share of the way to the elbow.
    pub sleeve: f32,
    pub far: f32,
    pub hem: f32,
}

impl Block {
    /// Draws the pieces for a person: front, back, and the front and back half of a sleeve.
    pub(crate) fn draw(&self, m: &Measures, s: &Shape) -> Pattern {
        let [shoulder, _, hip, ..] = m.joints;
        let [wide, front_drop, back_drop] = s.neck;
        let neck = Vec2::new(wide, m.top(wide));
        let out = shoulder.x + 0.008;
        let tip = Vec2::new(out, m.top(out).min(neck.y - 0.02));
        let armpit = m.armpit();
        let pit = armpit - self.deep;
        // Down from the armpit: where the chest is fullest, the waist, the hips.
        let bust = (0..10).map(|k| armpit - 0.020 - 0.012 * k as f32).max_by(|a, b| m.trunk(*a).iter().sum::<f32>().total_cmp(&m.trunk(*b).iter().sum())).unwrap_or(armpit);
        let ease = |y: f32| {
            let at = [(bust, self.chest), (m.waist, self.waist), (hip.y, self.hips)];
            let mix = |a: (f32, f32), b: (f32, f32)| { let t = ((a.0 - y) / (a.0 - b.0).max(0.01)).clamp(0.0, 1.0); a.1 + (b.1 - a.1) * t * t * (3.0 - 2.0 * t) };
            if y > m.waist { mix(at[0], at[1]) } else { mix(at[1], at[2]) }
        };
        let half = |y: f32, front: bool| {
            // a seam runs smooth: the mean of a hand's breadth
            let body = (-2..=2).map(|k| {
                let [f, b] = m.trunk((y + 0.012 * k as f32).clamp(hip.y - 0.03, bust));
                // The side seam lies between the widest place and the middle of the way round.
                let more = 0.35 * 0.5 * (f - b);
                (f + b) * 0.5 + if front { more } else { -more }
            }).sum::<f32>() / 5.0;
            body * (1.0 + ease(y)) / 2.0
        };
        let body = |front: bool| {
            let dip = Vec2::new(0.0, neck.y - if front { front_drop } else { back_drop });
            let drop = neck.y - dip.y;
            let under = Vec2::new(half(pit, front), pit);
            // Across the chest, and across the back, between the arms.
            let pitch = Vec2::new((out - if front { 0.024 } else { 0.017 }).min(under.x - 0.022), (tip.y + pit) * 0.5 - 0.012);
            let up = tip.y - pitch.y;
            let mut hole = curve(tip, tip + Vec2::new(-0.006, -0.35 * up), pitch + Vec2::Y * 0.4 * up, pitch);
            hole.extend(bow(pitch, pitch - Vec2::Y * 0.45 * (pitch.y - pit), under - Vec2::X * 0.55 * (under.x - pitch.x), under));
            let n = ((pit - s.hem) / 0.02).ceil().max(2.0) as usize;
            let side: Vec<Vec2> = (0..=n).map(|k| { let y = pit + (s.hem - pit) * k as f32 / n as f32; Vec2::new(half(y, front), y) }).collect();
            let low = side[n];
            Piece {
                name: if front { "front" } else { "back" },
                edges: vec![
                    (Edge::Neck, bow(dip, dip + Vec2::X * wide * 0.75, neck - Vec2::new(0.004, drop * 0.55), neck)),
                    (Edge::Shoulder, vec![neck, tip]),
                    (Edge::Armhole, hole),
                    (Edge::Side, side),
                    (Edge::Hem, vec![low, Vec2::new(0.0, s.hem)]),
                ],
            }
        };
        let (mut front, mut back) = (body(true), body(false));
        // Both sides are as long as each other: the shorter piece dips a little at the seam.
        let more = front.long(Edge::Side) - back.long(Edge::Side);
        let short = if more > 0.0 { &mut back } else { &mut front };
        for (e, line) in &mut short.edges {
            let low = match e { Edge::Side => line.last_mut(), Edge::Hem => line.first_mut(), _ => None };
            if let Some(p) = low {
                p.y -= more.abs();
            }
        }
        let whole = (0..5).map(|k| m.arm(0.42 + 0.05 * k as f32)).fold(0.0, f32::max) * (1.0 + self.arm);
        let round = front.long(Edge::Armhole) + back.long(Edge::Armhole) + self.cap;
        // The higher the top, the longer its edge: so high that it fits.
        let (mut lo, mut hi) = (0.01, 0.35);
        for _ in 0..40 {
            let h = (lo + hi) * 0.5;
            if long(&cap(whole / 2.0, h, true)) + long(&cap(whole / 2.0, h, false)) < round { lo = h } else { hi = h }
        }
        let high = lo;
        let end = -(s.sleeve - high).max(0.025);
        let wrist = (m.arm(s.far.min(1.72)) * (1.0 + self.arm) / 2.0 + if s.far > 1.5 { 0.004 } else { 0.0 }).min(whole / 2.0);
        let sleeve = |front: bool| Piece {
            name: if front { "sleeve, front half" } else { "sleeve, back half" },
            edges: vec![
                (Edge::Armhole, cap(whole / 2.0, high, front)),
                (Edge::Side, vec![Vec2::new(whole / 2.0, 0.0), Vec2::new(wrist, end)]),
                (Edge::Hem, vec![Vec2::new(wrist, end), Vec2::new(0.0, end)]),
            ],
        };
        let pieces = vec![front, back, sleeve(true), sleeve(false)];
        // The cap fits as a whole; how it is shared out between front and back is up to the cloth.
        let over = |s: usize, b: usize| pieces[s].long(Edge::Armhole) - pieces[b].long(Edge::Armhole);
        let seams = vec![
            Seam { a: (0, Edge::Shoulder), b: (1, Edge::Shoulder), ease: 0.0 },
            Seam { a: (0, Edge::Side), b: (1, Edge::Side), ease: 0.0 },
            Seam { a: (2, Edge::Armhole), b: (0, Edge::Armhole), ease: over(2, 0) },
            Seam { a: (3, Edge::Armhole), b: (1, Edge::Armhole), ease: over(3, 1) },
            Seam { a: (2, Edge::Side), b: (3, Edge::Side), ease: 0.0 },
        ];
        Pattern { pieces, seams }
    }
}

/// Which part of the garment a triangle belongs to.
type Part = usize;
const BODY: Part = 0;

/// Lays the armholes into the sheet, both sides, front and back. Says for each triangle
/// whether it is of the body (0) or a sleeve (1 left, 2 right).
fn inlay(s: &mut Sewn, edge: f32) -> Vec<Part> {
    let mut part = vec![BODY; s.tris.len()];
    let Some([point, pit, along_arm]) = s.arm else { return part };
    for (n, way) in [(1, 1.0f32), (2, -1.0)] {
        // The flat place of every point. A seam lies the same in front and behind.
        let mut at = vec![Vec2::ZERO; s.at.len()];
        s.tris.iter().zip(&s.flat).for_each(|(t, q)| (0..3).for_each(|k| at[t[k] as usize] = Vec2::new(q[k].x * way, q[k].y)));
        let on_seam = |i: usize| s.edge[i][2] < 1e-4;
        let end = |to: Vec2| (0..at.len()).filter(|i| on_seam(*i)).min_by(|a, b| at[*a].distance(to).total_cmp(&at[*b].distance(to)));
        let (Some(p), Some(q)) = (end(point), end(pit)) else { return part };
        let (from, line) = (at[p], at[q] - at[p]);
        let (far, line) = (line.length(), line.normalize_or(Vec2::NEG_Y));
        // Past the armhole, metres; from here on it begins and ends at a point of the cloth.
        if way > 0.0 {
            s.arm = Some([at[p], at[q], along_arm]);
        }
        let (tip, low) = (at[p], at[q]);
        let past = |x: Vec2| past_armhole(x, tip, low);
        let beside = |x: Vec2| { let t = (x - from).dot(line) / far; t > 0.0 && t < 1.0 };
        let mut g: Vec<f32> = at.iter().map(|x| past(*x)).collect();
        (g[p], g[q]) = (0.0, 0.0);
        // Points close by go onto it.
        for i in 0..at.len() {
            if i != p && i != q && !on_seam(i) && beside(at[i]) && g[i].abs() < 0.3 * edge {
                at[i] -= line.perp() * g[i];
                g[i] = 0.0;
                s.at[i].x = at[i].x * way;
                s.at[i].y = at[i].y;
            }
        }
        let on = |g: f32| g.abs() < 1e-6;
        for (t, q) in s.tris.iter().zip(&mut s.flat) {
            for k in 0..3 {
                let a = at[t[k] as usize];
                q[k] = Vec2::new(a.x * way, a.y);
            }
        }
        // Where it still runs through a side of a triangle, that side gets a point.
        let mut new: HashMap<[u32; 2], u32> = HashMap::new();
        let sides: Vec<[u32; 2]> = s.tris.iter().flat_map(|t| [0, 1, 2].map(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); [a.min(b), a.max(b)] })).collect();
        for e in sides {
            let [a, b] = e.map(|i| i as usize);
            if new.contains_key(&e) || on(g[a]) || on(g[b]) || g[a] * g[b] > 0.0 {
                continue;
            }
            let mut k = g[a] / (g[a] - g[b]);
            for _ in 0..4 {
                k = (k - past(at[a].lerp(at[b], k)) / (g[b] - g[a])).clamp(0.05, 0.95);
            }
            if beside(at[a].lerp(at[b], k)) {
                new.insert(e, split(s, e, k));
                at.push(at[a].lerp(at[b], k));
                g.push(0.0);
            }
        }
        part = share(s, &part, &new);
        // Everything that hangs together on the far side of it is the sleeve.
        let start = (0..s.tris.len()).filter(|i| part[*i] == BODY).max_by(|a, b| { let x = |i: usize| s.flat[i].iter().map(|q| q.x * way).sum::<f32>(); x(*a).total_cmp(&x(*b)) });
        let mut by: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
        for (i, t) in s.tris.iter().enumerate() {
            (0..3).for_each(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); by.entry([a.min(b), a.max(b)]).or_default().push(i) });
        }
        let mut open: Vec<usize> = start.into_iter().collect();
        while let Some(i) = open.pop() {
            if part[i] == n {
                continue;
            }
            part[i] = n;
            for k in 0..3 {
                let (a, b) = (s.tris[i][k], s.tris[i][(k + 1) % 3]);
                if !(on(g[a as usize]) && on(g[b as usize])) {
                    open.extend(by[&[a.min(b), a.max(b)]].iter().filter(|j| part[**j] != n));
                }
            }
        }
        // It is a seam like the others: how far from it, and how far along.
        for i in 0..at.len() {
            if beside(at[i]) && g[i].abs() < s.edge[i][2] {
                s.edge[i][2] = g[i].abs();
                s.edge[i][3] = (at[i] - from).dot(line);
            }
        }
    }
    part
}

/// Cuts trousers up the middle, front and back: 1 is the left leg, 2 the right.
fn halve(s: &mut Sewn, edge: f32) -> Vec<Part> {
    let mut at = vec![Vec2::ZERO; s.at.len()];
    s.tris.iter().zip(&s.flat).for_each(|(t, q)| (0..3).for_each(|k| at[t[k] as usize] = q[k]));
    for i in 0..at.len() {
        if s.edge[i][2] > 1e-4 && at[i].x.abs() < 0.3 * edge {
            at[i].x = 0.0;
            s.at[i].x = 0.0;
        }
    }
    s.tris.iter().zip(&mut s.flat).for_each(|(t, q)| (0..3).for_each(|k| q[k] = at[t[k] as usize]));
    let on = |x: f32| x.abs() < 1e-5;
    let mut new: HashMap<[u32; 2], u32> = HashMap::new();
    let sides: std::collections::BTreeSet<[u32; 2]> = s.tris.iter().flat_map(|t| [0, 1, 2].map(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); [a.min(b), a.max(b)] })).collect();
    for e in sides {
        let [a, b] = e.map(|i| at[i as usize].x);
        if !on(a) && !on(b) && a * b < 0.0 {
            new.insert(e, split(s, e, a / (a - b)));
        }
    }
    share(s, &vec![BODY; s.tris.len()], &new);
    s.flat.iter().map(|q| if q[0].x + q[1].x + q[2].x > 0.0 { 1 } else { 2 }).collect()
}

/// A new point on a side of the sheet.
fn split(s: &mut Sewn, [a, b]: [u32; 2], k: f32) -> u32 {
    let (a, b) = (a as usize, b as usize);
    s.at.push(s.at[a].lerp(s.at[b], k));
    let (e, f) = (s.edge[a], s.edge[b]);
    s.edge.push([0, 1, 2, 3].map(|n| e[n] + (f[n] - e[n]) * k));
    s.at.len() as u32 - 1
}

/// Cuts the triangles at their new points.
fn share(s: &mut Sewn, part: &[Part], new: &HashMap<[u32; 2], u32>) -> Vec<Part> {
    let (tris, flat, back) = (std::mem::take(&mut s.tris), std::mem::take(&mut s.flat), std::mem::take(&mut s.back));
    let mut out = Vec::new();
    for (i, (t, q)) in tris.iter().zip(&flat).enumerate() {
        // round the edge of the triangle, new points among the old
        let mut ring: Vec<(u32, Vec2, bool)> = Vec::new();
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            ring.push((a, q[k], false));
            if let Some(m) = new.get(&[a.min(b), a.max(b)]) {
                let share = s.at[*m as usize].truncate();
                ring.push((*m, share, true));
            }
        }
        let mut put = |c: [usize; 3]| {
            s.tris.push(c.map(|k| ring[k].0));
            s.flat.push(c.map(|k| ring[k].1));
            s.back.push(back[i]);
            out.push(part[i]);
        };
        match ring.len() {
            3 => put([0, 1, 2]),
            4 => {
                let m = ring.iter().position(|r| r.2).unwrap_or(0);
                put([m, (m + 1) % 4, (m + 2) % 4]);
                put([m, (m + 2) % 4, (m + 3) % 4]);
            }
            5 => {
                // the corner between the two new points, then the four-sided rest by its shorter diagonal
                let c = (0..5).find(|k| ring[(k + 4) % 5].2 && ring[(k + 1) % 5].2).unwrap_or(0);
                let [x, y, z, w] = [1, 2, 3, 4].map(|d| (c + d) % 5);
                put([w, c, x]);
                if ring[x].1.distance(ring[z].1) < ring[y].1.distance(ring[w].1) {
                    put([x, y, z]);
                    put([x, z, w]);
                } else {
                    put([x, y, w]);
                    put([y, z, w]);
                }
            }
            _ => {
                put([1, 3, 5]);
                put([0, 1, 5]);
                put([1, 2, 3]);
                put([3, 4, 5]);
            }
        }
    }
    out
}

/// Cuts the sheet into its pieces and gives every triangle its shape on the real one. Gives
/// back how many triangles came out upside down (0, if all is well), or `None` when the sheet
/// does not have the edges the pieces have.
pub(crate) fn tailor(s: &mut Sewn, p: &Pattern, edge: f32) -> Option<usize> {
    let legs = !p.pieces.first()?.edge(Edge::Rise).is_empty();
    let mut part = if legs { halve(s, edge) } else { inlay(s, edge) };
    // Two points on the edge of a piece with cloth between them would tie it down: a point between.
    let rim = |s: &Sewn, part: &[Part]| {
        let mut by: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
        for (i, t) in s.tris.iter().enumerate() {
            (0..3).for_each(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); by.entry([a.min(b), a.max(b)]).or_default().push(i) });
        }
        // 0 within a piece, 1 open, 2 sewn front to back, 3 the armhole, or the seam between the legs
        let mut kind: Vec<([u32; 2], u8)> = by.into_iter().map(|(e, two)| {
            let k = match two[..] {
                [a, b] if s.back[a] != s.back[b] => 2,
                [a, b] if part[a] != part[b] => 3,
                [_, _] => 0,
                _ => 1,
            };
            (e, k)
        }).collect();
        kind.sort_unstable();
        kind
    };
    let kinds = rim(s, &part);
    let edge_point: std::collections::HashSet<u32> = kinds.iter().filter(|k| k.1 > 0).flat_map(|k| k.0).collect();
    let mut new = HashMap::new();
    for (e, _) in kinds.iter().filter(|(e, k)| *k == 0 && e.iter().all(|i| edge_point.contains(i))) {
        new.insert(*e, split(s, *e, 0.5));
    }
    part = share(s, &part, &new);
    let kind: HashMap<[u32; 2], u8> = rim(s, &part).into_iter().collect();

    s.rest = s.flat.clone();
    let mut under: [Vec<Vec2>; 3] = Default::default();
    let mut wrong = 0;
    let all = [(BODY, false), (BODY, true), (1, false), (1, true), (2, false), (2, true)];
    for (which, back) in all.into_iter().skip(if legs { 2 } else { 0 }) {
        let own: Vec<usize> = (0..s.tris.len()).filter(|i| part[*i] == which && s.back[*i] == back).collect();
        let piece = p.pieces.get(if which == BODY || legs { 0 } else { 2 } + usize::from(back))?;
        // Round its edge, and what each stretch of it is.
        let mut next: HashMap<u32, (u32, u8)> = HashMap::new();
        for i in &own {
            for k in 0..3 {
                let (a, b) = (s.tris[*i][k], s.tris[*i][(k + 1) % 3]);
                let e = kind[&[a.min(b), a.max(b)]];
                if e > 0 && next.insert(a, (b, e)).is_some() {
                    return None;
                }
            }
        }
        let place: HashMap<u32, Vec2> = own.iter().flat_map(|i| (0..3).map(|k| (s.tris[*i][k], s.flat[*i][k]))).collect();
        let first = *next.iter().filter(|(a, n)| next.iter().any(|m| m.1.0 == **a && m.1.1 != n.1)).map(|x| x.0).min()?;
        let mut runs: Vec<(u8, Vec<u32>)> = Vec::new();
        let mut at = first;
        for _ in 0..next.len() {
            let (to, e) = *next.get(&at)?;
            match runs.last_mut() {
                Some(r) if r.0 == e => r.1.push(to),
                _ => runs.push((e, vec![at, to])),
            }
            at = to;
        }
        if at != first || runs.len() != if which == BODY { 8 } else if legs { 5 } else { 4 } {
            return None;
        }
        // Where the edge of the piece goes.
        let mut fixed: HashMap<u32, Vec2> = HashMap::new();
        let middle = |r: &[u32]| r.iter().map(|i| place[i]).sum::<Vec2>() / r.len() as f32;
        let mirror = |l: &[Vec2]| l.iter().map(|q| Vec2::new(-q.x, q.y)).collect::<Vec<_>>();
        let high = (0..runs.len()).filter(|k| if which == BODY { runs[*k].0 == 1 } else { runs[*k].0 == 3 }).max_by(|a, b| middle(&runs[*a].1).y.total_cmp(&middle(&runs[*b].1).y))?;
        runs.rotate_left(high);
        let lines: Vec<Vec<Vec2>> = if legs {
            let all = [Edge::Rise, Edge::Waist, Edge::Side, Edge::Hem, Edge::Inseam].map(|e| if which == 1 { piece.edge(e).to_vec() } else { mirror(piece.edge(e)) });
            // from between the legs up and on round the waist, or the other way
            if runs[1].0 == 1 { all.to_vec() } else { [0, 4, 3, 2, 1].map(|k| all[k].iter().rev().copied().collect()).to_vec() }
        } else if which == BODY {
            // neck, shoulder, armhole, side, hem, and back up on the other side
            let left = middle(&runs[1].1).x > 0.0;
            let [n, sh, a, si, h] = [Edge::Neck, Edge::Shoulder, Edge::Armhole, Edge::Side, Edge::Hem].map(|e| piece.edge(e).to_vec());
            let round = |l: &[Vec2]| mirror(l).into_iter().rev().chain(l.iter().copied()).collect::<Vec<_>>();
            let hem: Vec<Vec2> = h.iter().copied().chain(mirror(&h).into_iter().rev()).collect();
            let up = |l: &[Vec2]| mirror(l).into_iter().rev().collect::<Vec<_>>();
            let all = vec![round(&n), sh.clone(), a.clone(), si.clone(), hem, up(&si), up(&a), up(&sh)];
            if left { all } else { all.iter().map(|l| mirror(l)).collect() }
        } else {
            let [a, si, h] = [Edge::Armhole, Edge::Side, Edge::Hem].map(|e| piece.edge(e).to_vec());
            let fold = vec![*h.last()?, *a.first()?];
            // round it either from the shoulder to the armpit or the other way
            let down = runs[1].1.iter().map(|i| place[i].y).sum::<f32>() / (runs[1].1.len() as f32) < runs[3].1.iter().map(|i| place[i].y).sum::<f32>() / runs[3].1.len() as f32;
            let all = vec![a, si, h, fold];
            if down { all } else { [0, 3, 2, 1].map(|k| all[k].iter().rev().copied().collect()).to_vec() }
        };
        if which != BODY && !back && !legs {
            let low = if middle(&runs[1].1).y < middle(&runs[3].1).y { 1 } else { 3 };
            under[which] = runs[low].1.iter().map(|i| place[i]).collect();
        }
        for ((_, r), l) in runs.iter().zip(&lines) {
            let q: Vec<Vec2> = r.iter().map(|i| place[i]).collect();
            let all = long(&q);
            let mut run = 0.0;
            for k in 0..r.len() {
                if k > 0 {
                    run += q[k].distance(q[k - 1]);
                }
                fixed.insert(r[k], along(l, (run / all.max(1e-9)).min(1.0)));
            }
        }
        // Within it, each point lies where its neighbours pull it (a harmonic map).
        let mut near: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();
        for i in &own {
            let (t, q) = (s.tris[*i], s.flat[*i]);
            for k in 0..3 {
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                let (x, y) = (q[a] - q[c], q[b] - q[c]);
                let w = (x.dot(y) / x.perp_dot(y).abs().max(1e-9)).max(0.02);
                near.entry(t[a]).or_default().push((t[b], w));
                near.entry(t[b]).or_default().push((t[a], w));
            }
        }
        let mid = fixed.values().sum::<Vec2>() / fixed.len().max(1) as f32;
        let old = place.values().sum::<Vec2>() / place.len().max(1) as f32;
        let mut ids: Vec<u32> = near.keys().copied().collect();
        ids.sort_unstable();
        let nth: HashMap<u32, usize> = ids.iter().enumerate().map(|(k, i)| (*i, k)).collect();
        let mut lie: Vec<Vec2> = ids.iter().map(|i| fixed.get(i).copied().unwrap_or(mid + place[i] - old)).collect();
        let free: Vec<(usize, f32, Vec<(usize, f32)>)> = ids.iter().filter(|i| !fixed.contains_key(i)).map(|i| {
            let n: Vec<(usize, f32)> = near[i].iter().map(|(j, w)| (nth[j], *w)).collect();
            (nth[i], n.iter().map(|x| x.1).sum(), n)
        }).collect();
        for _ in 0..2000 {
            let mut most = 0.0f32;
            for (i, all, n) in &free {
                let go = (n.iter().fold(Vec2::ZERO, |p, (j, w)| p + lie[*j] * *w) / *all - lie[*i]) * 1.85;
                most = most.max(go.length_squared());
                lie[*i] += go;
            }
            if most < 1e-13 {
                break;
            }
        }
        // In a tight corner of an armhole a triangle can still lie the wrong way round. Its
        // free points look for the place where the worst of their triangles is widest.
        let side = lines_turn(&lines) * lines_turn(&runs.iter().map(|r| r.1.iter().map(|i| place[i]).collect()).collect::<Vec<_>>());
        let own_tris: Vec<([usize; 3], f32)> = own.iter().map(|i| (s.tris[*i].map(|k| nth[&k]), side * wide(s.flat[*i]).signum())).collect();
        for _ in 0..200 {
            let mut near: std::collections::BTreeSet<usize> = own_tris.iter().filter(|(t, k)| wide(t.map(|i| lie[i])) * k < 1e-3 * edge * edge).flat_map(|x| x.0).collect();
            // and the points round them, to make room
            for _ in 0..2 {
                near = own_tris.iter().filter(|(t, _)| !near.is_empty() && t.iter().any(|i| near.contains(i))).flat_map(|x| x.0).collect();
            }
            let bad: Vec<usize> = near.into_iter().filter(|i| !fixed.contains_key(&ids[*i])).collect();
            if bad.is_empty() {
                break;
            }
            for i in bad {
                let round: Vec<_> = own_tris.iter().filter(|(t, _)| t.contains(&i)).collect();
                let worst = |p: Vec2| round.iter().map(|(t, k)| wide(t.map(|j| if j == i { p } else { lie[j] })) * k).fold(f32::MAX, f32::min);
                let mut best = (worst(lie[i]), lie[i]);
                for far in [0.8, 0.4, 0.2, 0.1, 0.05] {
                    let from = best.1;
                    for k in 0..12 {
                        let p = from + Vec2::from_angle(k as f32 * std::f32::consts::TAU / 12.0) * (far * edge);
                        let w = worst(p);
                        if w > best.0 {
                            best = (w, p);
                        }
                    }
                }
                lie[i] = best.1;
            }
        }
        let to = |i: u32| lie[nth[&i]];
        let mut turned = 0;
        for i in &own {
            let q = s.tris[*i].map(to);
            if wide(q) * wide(s.flat[*i]) * side <= 0.0 {
                turned += 1;
            }
            s.rest[*i] = q;
        }
        wrong += turned;
    }
    if legs {
        return Some(wrong);
    }
    // A set-in sleeve has a seam under the arm, and none along the top of it.
    for (i, part) in part.iter().enumerate().filter(|x| *x.1 != BODY) {
        let line = &under[*part];
        for k in 0..3 {
            let (p, e) = (s.flat[i][k], &mut s.edge[s.tris[i][k] as usize]);
            let hole = s.arm.map_or(f32::MAX, |[a, b, _]| past_armhole(Vec2::new(p.x.abs(), p.y), a, b).abs());
            let (mut run, mut best) = (0.0, (hole, e[3]));
            for w in line.windows(2) {
                let l = w[0].distance(w[1]);
                let t = ((p - w[0]).dot(w[1] - w[0]) / (l * l).max(1e-12)).clamp(0.0, 1.0);
                let d = p.distance(w[0].lerp(w[1], t));
                if d < best.0 {
                    best = (d, run + l * t);
                }
                run += l;
            }
            (e[2], e[3]) = best;
        }
    }
    Some(wrong)
}

/// Twice the area, less than 0 when it goes round the other way.
fn wide(q: [Vec2; 3]) -> f32 {
    (q[1] - q[0]).perp_dot(q[2] - q[0])
}

/// Which way round a closed line goes: 1 or -1.
fn lines_turn(l: &[Vec<Vec2>]) -> f32 {
    let p: Vec<Vec2> = l.iter().flatten().copied().collect();
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f32>().signum()
}

/// For each triangle: is it of a sleeve?
pub(crate) fn of_sleeve(s: &Sewn) -> Vec<bool> {
    s.flat.iter().map(|q| s.bolt((q[0] + q[1] + q[2]) / 3.0).1 > 0.0).collect()
}
