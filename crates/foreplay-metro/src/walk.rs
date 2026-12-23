// SPDX-License-Identifier: MPL-2.0
//! What feet and shoulders meet: upright columns ten centimetres wide, each with the heights
//! between which it is solid, taken from the pieces that are drawn.

use crate::level::{Level, Place};
use crate::station::{COVER, INVERT};
use crate::works::{Finish, Works};
use bevy_math::{DVec3, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

pub const CELL: f32 = 0.1;
/// Gaps nobody fits into are filled.
const GAP: f32 = 1.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Column {
    pub first: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GroundRow {
    pub at: [f32; 3],
    /// Turn about the upright.
    pub yaw: f32,
    pub corner: [f32; 2],
    pub count: [u32; 2],
    pub column: u32,
    pub span: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Ground {
    pub at: Vec3,
    pub yaw: f32,
    pub corner: Vec2,
    pub count: [u32; 2],
    pub columns: Vec<Column>,
    /// Lower and upper end of the solid parts, from below.
    pub spans: Vec<[f32; 2]>,
}

/// Leaves, cloth and lettering stop nobody.
fn soft(f: Finish) -> bool {
    matches!(f, Finish::Leaf | Finish::Print | Finish::Cloth)
}

impl Ground {
    /// Both neighbourhoods, then the inside of a car.
    #[must_use]
    pub fn of(l: &Level) -> Vec<Self> {
        let mut out: Vec<Self> = l.hoods.iter().enumerate().map(|(k, h)| {
            let b = &l.blocks[k];
            let grade = |x: f64| h.grade.at(x);
            // nobody goes far into a house or up a front
            let use_piece = |i: usize, mid: DVec3| {
                let t = b.tags[i];
                if t.house == 0 { return true; }
                let q = h.houses.iter().find(|q| q.pieces.contains(&i));
                q.is_none_or(|q| Place::new(q.at, q.yaw).inside(mid).z > -1.2)
            };
            let half = h.city.half as f32;
            let across = h.city.cross_half as f32;
            let top = |p: Vec2| grade(f64::from(p.x)) as f32 + 3.2;
            let mut g = Self::from_works(&b.works, use_piece, Vec2::new(-half, -across), Vec2::new(half, across), INVERT as f32 - 0.5, top);
            // houses are solid behind their fronts
            g.edit(|p, spans| {
                let q = DVec3::new(f64::from(p.x), 0.0, f64::from(p.y));
                if h.houses.iter().any(|s| { let w = Place::new(s.at, s.yaw).inside(q); w.x > 0.0 && w.x < s.spec.width && w.z < -0.7 && w.z > -s.spec.depth }) {
                    spans.push([COVER as f32 + 0.3, top(p)]);
                }
                // one gets through the turnstiles between their middles
                let (st, s) = (h.station.stairs(), &h.station);
                let (x, z0, z1) = (st.foot - 4.2, st.near - 0.65, s.wall());
                let own = if q.z > 0.0 { q } else { DVec3::new(-q.x, 0.0, -q.z) };
                if own.x > x - 0.1 && own.x < x + 1.1 && own.z > z0 - 0.15 && own.z < z1 {
                    let lane = (z1 - z0 - 0.24) / 3.0;
                    let off = (own.z - z0 - 0.12 + lane * 0.5).rem_euclid(lane) - lane * 0.5;
                    let deck = s.platform as f32;
                    spans.iter_mut().for_each(|a| if a[0] < deck && a[1] > deck { a[1] = deck; });
                    spans.retain(|a| a[0] < deck || a[0] > deck + 1.9);
                    if off.abs() < 0.05 {
                        spans.push([deck, deck + 1.0]);
                    }
                }
                // the ends of the city
                if p.x.abs() > half - 0.8 || p.y.abs() > across - 0.8 {
                    spans.push([COVER as f32 + 0.3, top(p)]);
                }
            });
            g.at = h.at.at.as_vec3();
            g.yaw = (-h.at.turn.x_axis.z).atan2(h.at.turn.x_axis.x) as f32;
            g
        }).collect();
        if l.which == crate::level::Which::Loop {
            use crate::grand::{ACROSS, WALL, bent, half_length};
            use crate::mezzanine::{HALL, MIDDLE, SIDE};
            let end = bent(half_length() + 1.0, 0.0, ACROSS - 0.5);
            out.push(Self::from_works(&l.blocks[0].works, |_, _| true, Vec2::new(-end.x as f32 - 2.0, end.z as f32), Vec2::new(end.x as f32 + 2.0, (MIDDLE + SIDE) as f32 + 4.4), INVERT as f32 - 0.6, |p| if p.y > WALL as f32 { HALL as f32 + 4.6 } else { 5.2 }));
        }
        let c = &l.car;
        let (x, z) = (c.stock.length as f32 * 0.5 + 0.2, c.stock.width as f32 * 0.5 + 0.2);
        let (lo, hi) = (c.stock.floor as f32 - 0.4, c.stock.floor as f32 + 2.05);
        let mut g = Self::from_works(&c.body, |_, _| true, Vec2::new(-x, -z), Vec2::new(x, z), lo, |_| hi);
        // hand rails hang above most heads
        g.edit(|_, spans| spans.retain(|s| s[0] < c.stock.floor as f32 + 1.70));
        out.push(g);
        out
    }

    fn from_works(w: &Works, wanted: impl Fn(usize, DVec3) -> bool + Sync, lo: Vec2, hi: Vec2, floor: f32, top: impl Fn(Vec2) -> f32 + Sync) -> Self {
        let count = [((hi.x - lo.x) / CELL).ceil() as u32, ((hi.y - lo.y) / CELL).ceil() as u32];
        let (nx, nz) = (count[0] as usize, count[1] as usize);
        // strips are filled side by side and joined at the end
        const STRIP: usize = 64;
        let parts: Vec<Vec<(u32, [f32; 2])>> = (0..w.model.pieces.len()).into_par_iter().with_min_len(256).fold(Vec::new, |mut out: Vec<(u32, [f32; 2])>, i| {
            if soft(w.coats[i].finish) {
                return out;
            }
            let p = &w.model.pieces[i];
            let s = &w.model.shapes[p.shape as usize];
            let m = p.m;
            let put = |q: Vec3| Vec3::new(m[0][0] * q.x + m[0][1] * q.y + m[0][2] * q.z + m[0][3], m[1][0] * q.x + m[1][1] * q.y + m[1][2] * q.z + m[1][3], m[2][0] * q.x + m[2][1] * q.y + m[2][2] * q.z + m[2][3]);
            let (a, b) = (s.lo.as_vec3(), s.hi.as_vec3());
            let ends: Vec<Vec3> = (0..8).map(|k| put(Vec3::new(if k & 1 == 0 { a.x } else { b.x }, if k & 2 == 0 { a.y } else { b.y }, if k & 4 == 0 { a.z } else { b.z }))).collect();
            let l = ends.iter().fold(Vec3::MAX, |s, q| s.min(*q));
            let h = ends.iter().fold(Vec3::MIN, |s, q| s.max(*q));
            let mid = (l + h) * 0.5;
            // too small to stop a foot, out of reach, or not wanted
            if (h - l).max_element() < 0.03 || h.x < lo.x || h.z < lo.y || l.x > hi.x || l.z > hi.y || h.y < floor || l.y > top(Vec2::new(mid.x, mid.z)) + 1.0 || !wanted(i, mid.as_dvec3()) {
                return out;
            }
            let mesh = &s.lods[s.lods.len() - 1].mesh;
            let mut marks: Vec<(u32, f32)> = Vec::new();
            let mark = |marks: &mut Vec<(u32, f32)>, q: Vec3| {
                let (x, z) = (((q.x - lo.x) / CELL).floor(), ((q.z - lo.y) / CELL).floor());
                if x >= 0.0 && z >= 0.0 && (x as usize) < nx && (z as usize) < nz {
                    marks.push((x as u32 + z as u32 * count[0], q.y));
                }
            };
            for t in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| put(Vec3::from(mesh.vertices[t[k] as usize].pos)));
                let flat = |v: Vec3| Vec2::new(v.x, v.z).length();
                let n = (flat(b - a).max(flat(c - a)).max(flat(c - b)) / (CELL * 0.6)).ceil().clamp(1.0, 4000.0) as u32;
                if n < 4 {
                    for u in 0..=n {
                        for v in 0..=n - u {
                            mark(&mut marks, a + (b - a) * (u as f32 / n as f32) + (c - a) * (v as f32 / n as f32));
                        }
                    }
                    continue;
                }
                // big ones row by row, only where the grid is
                let (l, h) = (a.min(b).min(c), a.max(b).max(c));
                let row = |z: f32, o: f32| (((z - o) / CELL).floor().max(0.0)) as u32;
                let (b1, c1) = (b - a, c - a);
                let det = b1.x * c1.z - c1.x * b1.z;
                if det.abs() < 1e-6 {
                    // upright: only its edges in plan
                    for (p, q) in [(a, b), (b, c), (c, a)] {
                        (0..=n).for_each(|k| mark(&mut marks, p + (q - p) * (k as f32 / n as f32)));
                    }
                    continue;
                }
                let e = 0.02;
                for z in row(l.z, lo.y)..=row(h.z, lo.y).min(count[1] - 1) {
                    for x in row(l.x, lo.x)..=row(h.x, lo.x).min(count[0] - 1) {
                        let q = Vec2::new(lo.x + (x as f32 + 0.5) * CELL - a.x, lo.y + (z as f32 + 0.5) * CELL - a.z);
                        let u = (q.x * c1.z - c1.x * q.y) / det;
                        let v = (b1.x * q.y - q.x * b1.z) / det;
                        if u >= -e && v >= -e && u + v <= 1.0 + e {
                            marks.push((x + z * count[0], (a.y + b1.y * u + c1.y * v).clamp(l.y, h.y)));
                        }
                    }
                }
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    (0..=n).for_each(|k| mark(&mut marks, p + (q - p) * (k as f32 / n as f32)));
                }
            }
            marks.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let solid = mesh.indices.len() <= 36;
            for c in marks.chunk_by(|a, b| a.0 == b.0) {
                let mut from = c[0].1;
                let mut last = from;
                for q in c {
                    if !solid && q.1 - last > GAP {
                        out.push((q.0, [from, last]));
                        from = q.1;
                    }
                    last = q.1;
                }
                out.push((c[0].0, [from, last]));
            }
            out
        }).collect();
        let mut strips: Vec<Vec<(u32, [f32; 2])>> = vec![Vec::new(); nz.div_ceil(STRIP)];
        for q in parts.into_iter().flatten() {
            strips[q.0 as usize / nx / STRIP].push(q);
        }
        let done: Vec<(Vec<u32>, Vec<[f32; 2]>)> = strips.into_par_iter().enumerate().map(|(k, mut all)| {
            all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1[0].total_cmp(&b.1[0])));
            let first = k * STRIP * nx;
            let mut counts = vec![0; STRIP.min(nz - k * STRIP) * nx];
            let mut spans = Vec::new();
            for c in all.chunk_by(|a, b| a.0 == b.0) {
                let i = c[0].0 as usize;
                let roof = top(Vec2::new(lo.x + (i % nx) as f32 * CELL, lo.y + (i / nx) as f32 * CELL));
                let one = merge(c.iter().map(|q| q.1).filter(|s| s[1] > floor && s[0] < roof));
                counts[i - first] = one.len() as u32;
                spans.extend(one);
            }
            (counts, spans)
        }).collect();
        let mut g = Self { corner: lo, count, ..Self::default() };
        for (counts, spans) in done {
            let mut n = g.spans.len() as u32;
            g.columns.extend(counts.iter().map(|c| {
                n += c;
                Column { first: n - c, count: *c }
            }));
            g.spans.extend(spans);
        }
        g
    }

    /// Goes through all columns with a chance to change what is solid there.
    fn edit(&mut self, change: impl Fn(Vec2, &mut Vec<[f32; 2]>) + Sync) {
        let nx = self.count[0] as usize;
        let new: Vec<Vec<[f32; 2]>> = self.columns.par_iter().enumerate().map(|(i, c)| {
            let mut s = self.spans[c.first as usize..(c.first + c.count) as usize].to_vec();
            change(self.corner + (Vec2::new((i % nx) as f32, (i / nx) as f32) + 0.5) * CELL, &mut s);
            s.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
            merge(s.into_iter())
        }).collect();
        let mut n = 0;
        for (c, s) in self.columns.iter_mut().zip(&new) {
            *c = Column { first: n, count: s.len() as u32 };
            n += c.count;
        }
        self.spans = new.concat();
    }

    #[must_use]
    pub fn row(&self, column: u32, span: u32) -> GroundRow {
        GroundRow { at: self.at.to_array(), yaw: self.yaw, corner: self.corner.to_array(), count: self.count, column, span }
    }
}

/// Joins spans, sorted from below, that leave no room between them.
fn merge(all: impl Iterator<Item = [f32; 2]>) -> Vec<[f32; 2]> {
    let mut out: Vec<[f32; 2]> = Vec::new();
    for s in all {
        match out.last_mut() {
            Some(l) if s[0] - l[1] < GAP => l[1] = l[1].max(s[1]),
            _ => out.push(s),
        }
    }
    out
}

/// A ground as it is kept in a [`crate::pack::Pack`].
#[derive(Clone, Copy, Debug)]
pub struct Floor<'a> {
    row: GroundRow,
    columns: &'a [Column],
    spans: &'a [[f32; 2]],
    turn: Vec2,
}

impl<'a> Floor<'a> {
    #[must_use]
    pub fn new(p: &'a crate::pack::Pack, k: usize) -> Self {
        let row = p.grounds[k];
        let n = (row.count[0] * row.count[1]) as usize;
        Self { row, columns: &p.columns[row.column as usize..][..n], spans: &p.spans[row.span as usize..], turn: Vec2::from_angle(row.yaw) }
    }

    /// From the world to the ground's own axes.
    #[must_use]
    pub fn inside(&self, p: Vec3) -> Vec3 {
        let q = p - Vec3::from(self.row.at);
        let (s, c) = (self.turn.y, self.turn.x);
        Vec3::new(c * q.x - s * q.z, q.y, s * q.x + c * q.z)
    }

    /// Back into the world.
    #[must_use]
    pub fn outside(&self, p: Vec3) -> Vec3 {
        let d = self.out(Vec2::new(p.x, p.z));
        Vec3::from(self.row.at) + Vec3::new(d.x, p.y, d.y)
    }

    /// Turns a level direction back into the world.
    #[must_use]
    pub fn out(&self, d: Vec2) -> Vec2 {
        let (s, c) = (self.turn.y, self.turn.x);
        Vec2::new(c * d.x + s * d.y, -s * d.x + c * d.y)
    }

    #[must_use]
    pub fn holds(&self, p: Vec3) -> bool {
        let q = (Vec2::new(p.x, p.z) - Vec2::from(self.row.corner)) / CELL;
        q.x >= 0.0 && q.y >= 0.0 && q.x < self.row.count[0] as f32 && q.y < self.row.count[1] as f32
    }

    fn at(&self, x: i32, z: i32) -> &'a [[f32; 2]] {
        if x < 0 || z < 0 || x >= self.row.count[0] as i32 || z >= self.row.count[1] as i32 {
            return &[];
        }
        let c = self.columns[(x as u32 + z as u32 * self.row.count[0]) as usize];
        &self.spans[c.first as usize..(c.first + c.count) as usize]
    }

    fn cell(&self, x: f32, z: f32) -> (i32, i32) {
        (((x - self.row.corner[0]) / CELL).floor() as i32, ((z - self.row.corner[1]) / CELL).floor() as i32)
    }

    /// Top of the highest solid thing at or below `p`, own axes.
    #[must_use]
    pub fn below(&self, p: Vec3) -> Option<f32> {
        let (x, z) = self.cell(p.x, p.z);
        self.at(x, z).iter().rev().map(|s| s[1]).find(|t| *t <= p.y + 0.05)
    }

    /// Whether anything of the column at `p` is solid between two heights, own axes.
    #[must_use]
    pub fn solid(&self, p: Vec3, lo: f32, hi: f32) -> bool {
        let (x, z) = self.cell(p.x, p.z);
        self.at(x, z).iter().any(|s| s[1] > lo && s[0] < hi)
    }

    /// Calls `f` with the nearest point of each column that meets an upright body `h` tall at `p`.
    fn touch(&self, p: Vec3, r: f32, h: f32, mut f: impl FnMut(Vec2)) {
        let (x0, z0) = self.cell(p.x - r, p.z - r);
        let (x1, z1) = self.cell(p.x + r, p.z + r);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let lo = Vec2::from(self.row.corner) + Vec2::new(x as f32, z as f32) * CELL;
                let q = Vec2::new(p.x, p.z).clamp(lo, lo + CELL);
                if q.distance_squared(Vec2::new(p.x, p.z)) < r * r && self.at(x, z).iter().any(|s| s[1] > p.y + 0.02 && s[0] < p.y + h) {
                    f(q);
                }
            }
        }
    }

    #[must_use]
    pub fn blocked(&self, p: Vec3, r: f32, h: f32) -> bool {
        let mut hit = false;
        self.touch(p, r, h, |_| hit = true);
        hit
    }

    /// The way out of whatever a body stands in, own axes.
    #[must_use]
    pub fn push(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        let mut out = Vec2::ZERO;
        let c = Vec2::new(p.x, p.z);
        self.touch(p, r, h, |q| {
            let d = c - q;
            let l = d.length();
            if l > 1e-4 {
                let push = d / l * (r - l);
                // the furthest push each way counts, not the sum
                out.x = if push.x.abs() > out.x.abs() { push.x } else { out.x };
                out.y = if push.y.abs() > out.y.abs() { push.y } else { out.y };
            }
        });
        out
    }
}
