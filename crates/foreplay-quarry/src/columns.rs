// SPDX-License-Identifier: MPL-2.0
//! Columnar basalt: a lava flow that cracked into prisms while it cooled.
//!
//! The pattern of cracks follows the columns measured in the field (Goehring and Morris, "The
//! scaling of columnar joints in basalt", JGR 2008, with O'Reilly's survey of the Giant's
//! Causeway): sections differ in area by about 0.32 of their mean and in their number of sides
//! by about 0.75, and ordinary columns are 0.25 to 1 m across. How far cross joints lie apart,
//! and how a cliff or a stack breaks down, is a guess made to look like photographs.
//!
//! Each column is a pile of blocks between cross joints. Only the sides that a neighbour does
//! not hide are made.

use bevy_math::{Vec2, Vec3};

use crate::noise::{Rng, noise};
use crate::{Lod, Vertex};

/// What the columns make up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// The face of a cliff, `long` metres along x. It looks to +z and stands on z = 0.
    Face { long: f32, deep: f32 },
    /// A stack in the sea or a hill, of that radius at its foot.
    Stack { radius: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnSpec {
    pub shape: Shape,
    /// Top over the origin, metres.
    pub high: f32,
    /// The columns go on this far under the origin.
    pub sunk: f32,
    /// How wide a column is on average, metres.
    pub across: f32,
    /// 0: hardly a column has lost its top; 1: broken down in steps to the foot.
    pub broken: f32,
    pub seed: u64,
}

impl Default for ColumnSpec {
    fn default() -> Self {
        Self { shape: Shape::Face { long: 10.0, deep: 3.0 }, high: 12.0, sunk: 1.0, across: 0.8, broken: 0.4, seed: 1 }
    }
}

/// One column: its section, and how high it stands.
#[derive(Clone, Debug)]
pub struct Column {
    /// Of its section at the origin's height.
    pub middle: Vec2,
    /// The middle of its top: columns lean a little.
    pub stand: Vec2,
    /// Corners in turn, and the column beyond the side from each to the next.
    pub corners: Vec<(Vec2, Option<usize>)>,
    pub top: f32,
    tone: f32,
}

impl Column {
    /// Across a circle as large as its section.
    #[must_use]
    pub fn across(&self) -> f32 {
        2.0 * (area(&self.corners) / std::f32::consts::PI).sqrt()
    }
}

/// How far a cross joint lies from the next, in widths of the column.
const JOINTS: [f32; 2] = [0.55, 1.7];
/// Seeds lie off the corners of an even grid by up to this many widths.
const STRAY: f32 = 0.36;
/// How much some take from their neighbours: columns that cracked first grew wider.
const GREED: f32 = 0.18;
/// A side shorter than this, in widths, closes to a corner.
const SHORT: f32 = 0.10;

impl ColumnSpec {
    /// Where a place of the section at the origin's height lies at another height. The way there is
    /// straight, so a column needs no more points for it.
    fn leant(&self, p: Vec2, y: f32) -> Vec2 {
        let mut r = Rng::new(self.seed ^ 0x1EA7);
        let lean = Vec2::new(r.s(), r.s());
        match self.shape {
            Shape::Face { .. } => p + Vec2::new(0.035 * lean.x * y, 0.0),
            // a stack is slimmer above, as its columns stand square to a surface that bulged
            Shape::Stack { .. } => p * (1.0 - 0.13 * y / self.high) + 0.03 * lean * y,
        }
    }

    /// Whether a column stands at this place, and how far in from the rim, in metres.
    fn inside(&self, p: Vec2) -> Option<f32> {
        let s = (self.seed % 977) as f32 * 1.37;
        match self.shape {
            Shape::Face { long, deep } => {
                let front = -0.9 * self.across + self.across * (1.3 * noise(Vec3::new(p.x * 0.33, s, 0.0)) + 0.8 * noise(Vec3::new(p.x * 0.9, s, 4.0)));
                (p.x.abs() < long * 0.5 && p.y < front && p.y > -deep).then_some(front - p.y)
            }
            Shape::Stack { radius } => {
                let d = p.normalize_or(Vec2::X);
                let rim = radius * (0.92 + 0.45 * noise(Vec3::new(d.x * 1.1, d.y * 1.1, s)) + 0.20 * noise(Vec3::new(d.x * 3.4, d.y * 3.4, s)));
                (p.length() < rim).then_some(rim - p.length())
            }
        }
    }

    /// How high the column in this place still stands.
    fn top(&self, p: Vec2, depth: f32, r: &mut Rng) -> f32 {
        let s = (self.seed % 977) as f32 * 1.37 + 40.0;
        // groups of columns break together, those before the others lower
        let wide = noise(Vec3::new(p.x, p.y, s) * (0.45 / self.across)) + 0.6 * noise(Vec3::new(p.x, p.y, s + 9.0) * (0.16 / self.across));
        // the old skin of the flow is a little uneven
        let skin = self.across * (0.35 * r.s() * (0.3 + self.broken) - 0.35);
        let lucky = r.f();
        let stays = match self.shape {
            Shape::Face { .. } => {
                let out = (1.0 - depth / (2.6 * self.across)).clamp(0.0, 1.0);
                let lost = self.broken * (out * out * (0.75 + 0.9 * wide) + 0.10 * wide.abs());
                1.0 - lost - if lucky < 0.12 * self.broken * out { r.range(0.1, 0.5) } else { 0.0 }
            }
            Shape::Stack { radius } => {
                // From the foot in: a causeway the waves have worn down, steep flights of steps,
                // the old top. Which stretch is how wide changes round the stack.
                let q = depth / radius + 0.17 * wide * self.broken;
                let foot = self.broken * (0.20 + 0.16 * noise(Vec3::new(p.x, p.y, s + 5.0) * (0.9 / radius)));
                let up = ((q - foot) / (0.05 + 0.24 * self.broken)).clamp(0.0, 1.0);
                let low = 0.03 + 0.10 * (q / foot.max(0.02)).clamp(0.0, 1.0);
                low + (1.0 - low) * up.powf(0.6) * (1.0 - 0.12 * self.broken * (0.5 - wide).max(0.0))
            }
        };
        (self.high * stays.clamp(0.02, 1.0) + skin).min(self.high)
    }

    /// The pattern of columns.
    #[must_use]
    pub fn columns(&self) -> Vec<Column> {
        let mut r = Rng::new(self.seed);
        let half = match self.shape {
            Shape::Face { long, deep } => Vec2::new(long * 0.5, deep),
            Shape::Stack { radius } => Vec2::splat(radius * 1.3),
        } + 3.0 * self.across;
        // rows of an even honeycomb, each seed then strays
        let (dx, dz) = (self.across, self.across * 0.866);
        let (nx, nz) = ((half.x / dx).ceil() as i32, (half.y / dz).ceil() as i32);
        let width = (2 * nx + 1) as usize;
        let (mut seeds, mut greed) = (Vec::new(), Vec::new());
        for j in -nz..=nz {
            for i in -nx..=nx {
                let a = std::f32::consts::TAU * r.f();
                let even = Vec2::new((i as f32 + if j % 2 == 0 { 0.0 } else { 0.5 }) * dx, j as f32 * dz);
                seeds.push(even + Vec2::from_angle(a) * self.across * STRAY * r.f().sqrt());
                greed.push(GREED * self.across * self.across * r.s());
            }
        }
        let depth: Vec<Option<f32>> = seeds.iter().map(|p| self.inside(*p)).collect();
        let mut place = vec![None; seeds.len()];
        let mut n = 0;
        for (p, d) in place.iter_mut().zip(&depth) {
            if d.is_some() {
                *p = Some(n);
                n += 1;
            }
        }
        let mut out = Vec::with_capacity(n);
        for (k, d) in depth.iter().enumerate() {
            let Some(d) = d else { continue };
            let (i, j) = ((k % width) as i32, (k / width) as i32);
            let me = seeds[k];
            let e = 2.0 * self.across;
            let mut cell: Vec<(Vec2, Option<usize>)> = [(-e, -e), (e, -e), (e, e), (-e, e)].iter().map(|(x, y)| (me + Vec2::new(*x, *y), None)).collect();
            for (dj, di) in (-3i32..=3).flat_map(|a| (-3i32..=3).map(move |b| (a, b))) {
                let (a, b) = (i + di, j + dj);
                if (di, dj) == (0, 0) || a < 0 || b < 0 || a >= width as i32 || b > 2 * nz {
                    continue;
                }
                let o = b as usize * width + a as usize;
                let way = seeds[o] - me;
                cell = cut(&cell, me + way * (0.5 + 0.5 * (greed[k] - greed[o]) / way.length_squared().max(1e-4)), way, place[o]);
            }
            let top = self.top(me, *d, &mut r);
            close(&mut cell, SHORT * self.across);
            let middle = cell.iter().map(|c| c.0).sum::<Vec2>() / cell.len().max(1) as f32;
            out.push(Column { middle, stand: self.leant(middle, top), corners: cell, top, tone: r.f() });
        }
        out
    }

    /// The mesh, finest first: blocks with worn edges, plain blocks, prisms.
    #[must_use]
    pub fn grow(&self) -> Vec<Lod> {
        let all = self.columns();
        (0..3).map(|level| self.build(&all, level)).collect()
    }

    fn build(&self, all: &[Column], level: u32) -> Lod {
        let mut out = Lod::default();
        // down to where the lowest neighbour begins to hide it
        let near = |n: &Option<usize>| n.map_or(-self.sunk, |n| all[n].top - 0.25 * self.across);
        let lows: Vec<f32> = all.iter().map(|c| c.corners.iter().map(|(_, n)| near(n)).fold(f32::MAX, f32::min).max(-self.sunk)).collect();
        for (k, c) in all.iter().enumerate() {
            let mut r = Rng::new(self.seed ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9));
            let size = c.across();
            let low = lows[k];
            if level < 2 {
                self.shut(&mut out, all, &lows, k, size);
            }
            // blocks from the top down
            let mut hi = c.top;
            let mut first = true;
            while first || hi > low {
                let next = if level == 2 { low.min(c.top - 0.2 * size) } else { hi - size * r.range(JOINTS[0], JOINTS[1]) };
                let next = if next < low + 0.3 * size { low.min(c.top - 0.2 * size) } else { next };
                // each block sat a little off the one below when the frost had been at it
                let loose = if level == 2 { 0.0 } else { 0.012 * size * if hi > c.top - 2.0 * size { 1.8 } else { 1.0 } };
                let off = Vec2::new(r.s(), r.s()) * loose;
                let block = Block { hi, lo: next, off, size, first, fresh: (r.f() - 0.72).max(0.0) * 1.6 };
                self.block(&mut out, all, c, &block, level);
                hi = next;
                first = false;
            }
        }
        out
    }

    /// No light comes through the joints between columns: a core in each that stands near the open,
    /// and a pane across each joint.
    fn shut(&self, out: &mut Lod, all: &[Column], lows: &[f32], k: usize, size: f32) {
        let c = &all[k];
        let mut pane = |[a, b]: [Vec2; 2], n: Vec2, [low, high]: [f32; 2]| {
            let first = out.vertices.len() as u32;
            for (p, y) in [(a, low), (a, high), (b, high), (b, low)] {
                let p = self.leant(p, y);
                out.vertices.push(Vertex { pos: [p.x, y, p.y], normal: [n.x, 0.0, n.y], uv: [0.3, 0.0], aux: 0.12 });
            }
            out.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        };
        let low = c.corners.iter().filter_map(|c| c.1).map(|o| lows[o]).fold(lows[k], f32::min);
        let high = c.top - 0.2 * size;
        if low < high {
            for i in 0..c.corners.len() {
                let [a, b] = [i, (i + 1) % c.corners.len()].map(|i| c.corners[i].0.lerp(c.middle, 0.2));
                let d = (b - a).normalize_or(Vec2::X);
                pane([a, b], Vec2::new(d.y, -d.x), [low, high]);
            }
        }
        for (i, (p, other)) in c.corners.iter().enumerate() {
            let Some(o) = other.filter(|o| *o > k) else { continue };
            let q = c.corners[(i + 1) % c.corners.len()].0;
            let (low, high) = (lows[k].min(lows[o]), c.top.min(all[o].top) - 0.06 * size);
            if low >= high || p.distance(q) < 0.02 * size {
                continue;
            }
            let along = (q - *p).normalize_or(Vec2::X);
            let half = along.perp() * 0.15 * size;
            let mid = (*p + q) * 0.5;
            for (n, w) in [(along, half), (-along, -half)] {
                pane([mid - w, mid + w], n, [low, high]);
            }
        }
    }

    fn block(&self, out: &mut Lod, all: &[Column], c: &Column, b: &Block, level: u32) {
        let n = c.corners.len();
        let gap = if level == 2 { 0.0 } else { 0.012 * b.size };
        let worn = if level == 0 { 0.05 * b.size } else { 0.0 };
        // corners drawn in for the joint, each split in two where it is worn
        let at = |k: usize| c.corners[k % n].0;
        let inner = |k: usize, by: f32| {
            let (p, q, s) = (at(k + n - 1), at(k), at(k + 1));
            let (a, z) = ((q - p).normalize_or(Vec2::X), (s - q).normalize_or(Vec2::X));
            let bend = a.perp_dot(z).abs().max(0.35);
            q + (z - a) * (by / bend) + b.off
        };
        let side = |k: usize, by: f32| {
            let (p, q) = (inner(k, by), inner(k + 1, by));
            let l = p.distance(q).max(1e-4);
            let t = (worn / l).min(0.33);
            (p.lerp(q, t), q.lerp(p, t))
        };
        let out_of = |k: usize| { let d = (at(k + 1) - at(k)).normalize_or(Vec2::X); Vec2::new(d.y, -d.x) };
        let round = |k: usize| (out_of(k) + out_of(k + 1)).normalize_or(Vec2::X);
        let hidden = |k: usize| c.corners[k].1.map_or(f32::MIN, |o| all[o].top - 0.25 * self.across);
        let lip = if level == 0 { 0.035 * b.size } else { 0.0 };
        // into the block below, for no light between them
        let lap = 0.02 * b.size;
        let rows: Vec<(f32, f32)> = if level == 0 { vec![(b.lo - lap, gap + lip), (b.lo + lip, gap), (b.hi - lip, gap), (b.hi, gap + lip)] } else { vec![(b.lo - lap, gap), (b.hi, gap)] };
        let bed = 0.15 + 0.7 * c.tone;
        let mut put = |p: Vec2, y: f32, nrm: Vec3, open: f32| {
            let p = self.leant(p, y);
            out.vertices.push(Vertex { pos: [p.x, y, p.y], normal: nrm.to_array(), uv: [bed, b.fresh], aux: open });
            out.vertices.len() as u32 - 1
        };
        let mut quads: Vec<[u32; 4]> = Vec::new();
        for k in 0..n {
            if at(k).distance(at(k + 1)) < 0.02 * b.size || hidden(k) >= b.hi {
                continue;
            }
            let face = out_of(k);
            let mid = (at(k) + at(k + 1)) * 0.5;
            let light = [b.lo, b.hi].map(|y| self.open(all, mid + face * 0.02, face, y));
            let grid: Vec<[u32; 3]> = rows.iter().enumerate().map(|(j, (y, by))| {
                let (p, q) = side(k, *by);
                let tip = side((k + 1) % n, *by).0;
                let up = if level > 0 || (1..3).contains(&j) { 0.0 } else if j == 0 { -0.6 } else { 0.6 };
                let tilt = |d: Vec2| Vec3::new(d.x, up, d.y).normalize();
                let open = light[usize::from(j * 2 >= rows.len())] * if j == 0 || j + 1 == rows.len() && !b.first { 0.72 } else { 1.0 };
                let turn = if level == 0 { round(k) } else { face };
                [put(p, *y, tilt(face), open), put(q, *y, tilt(face), open), if worn > 0.0 { put(tip, *y, tilt(turn), open) } else { 0 }]
            }).collect();
            for w in grid.windows(2) {
                quads.push([w[0][0], w[1][0], w[1][1], w[0][1]]);
                if worn > 0.0 {
                    quads.push([w[0][1], w[1][1], w[1][2], w[0][2]]);
                }
            }
        }
        for [a, b, c, d] in quads {
            out.indices.extend([a, b, c, a, c, d]);
        }
        if b.first {
            self.cap(out, all, c, b, level, &|k, by| side(k, by), gap + lip, bed);
        }
    }

    /// The top: a shallow dish or dome, as cross joints break.
    #[allow(clippy::too_many_arguments)]
    fn cap(&self, out: &mut Lod, all: &[Column], c: &Column, b: &Block, level: u32, side: &dyn Fn(usize, f32) -> (Vec2, Vec2), by: f32, bed: f32) {
        let n = c.corners.len();
        let mut rim: Vec<Vec2> = Vec::new();
        for k in 0..n {
            let (p, q) = side(k, by);
            rim.push(p);
            if level == 0 {
                rim.push(q);
            }
        }
        let dish = if level == 2 { 0.0 } else { (c.tone - 0.5) * 0.14 * b.size };
        let mid = rim.iter().sum::<Vec2>() / rim.len() as f32;
        let open = self.open(all, c.middle, Vec2::ZERO, b.hi + 0.02);
        let first = out.vertices.len() as u32;
        let mut put = |p: Vec2, y: f32, n: Vec3, o: f32| {
            let p = self.leant(p, y);
            out.vertices.push(Vertex { pos: [p.x, y, p.y], normal: n.normalize().to_array(), uv: [bed, b.fresh], aux: o });
        };
        let m = rim.len() as u32;
        let slope = |p: Vec2, k: f32| { let d = (p - mid) * (k * 2.0 * dish / (0.25 * b.size * b.size)); Vec3::new(d.x, 1.0, d.y) };
        rim.iter().for_each(|p| put(*p, b.hi, slope(*p, 1.0), open * 0.92));
        let rings = u32::from(level == 0);
        if rings == 1 {
            rim.iter().for_each(|p| put(mid.lerp(*p, 0.55), b.hi + dish * 0.7, slope(mid.lerp(*p, 0.55), 1.0), open));
        }
        put(mid, b.hi + dish, Vec3::Y, open);
        let heart = first + m * (1 + rings);
        for k in 0..m {
            let l = (k + 1) % m;
            if rings == 1 {
                let (a, b, c, d) = (first + k, first + l, first + m + l, first + m + k);
                out.indices.extend([a, c, b, a, d, c]);
            }
            let inner = first + m * rings;
            out.indices.extend([inner + k, heart, inner + l]);
        }
    }

    /// How much sky a place sees past the columns round it, looking to `face`, or up.
    fn open(&self, all: &[Column], p: Vec2, face: Vec2, y: f32) -> f32 {
        let far = 4.0 * self.across;
        let mut shut = [0.0f32; 8];
        for c in all.iter().filter(|c| c.top > y && (c.middle - p).abs().max_element() < far) {
            let d = c.middle - p;
            let l = d.length().max(0.3 * self.across);
            let k = (d.to_angle() / std::f32::consts::TAU * 8.0).rem_euclid(8.0) as usize % 8;
            shut[k] = shut[k].max(((c.top - y) / l).atan() / std::f32::consts::FRAC_PI_2);
        }
        let (mut sum, mut lost) = (0.0, 0.0);
        for (k, s) in shut.iter().enumerate() {
            let way = Vec2::from_angle((k as f32 + 0.5) / 8.0 * std::f32::consts::TAU);
            let w = if face == Vec2::ZERO { 1.0 } else { way.dot(face).max(0.0) };
            sum += w;
            lost += w * s;
        }
        (1.0 - 0.8 * lost / f32::max(sum, 1e-3)).clamp(0.12, 1.0)
    }
}

struct Block {
    hi: f32,
    lo: f32,
    off: Vec2,
    size: f32,
    first: bool,
    fresh: f32,
}

/// What is left of a cell on this side of the line through `on` across `way`.
fn cut(cell: &[(Vec2, Option<usize>)], on: Vec2, way: Vec2, beyond: Option<usize>) -> Vec<(Vec2, Option<usize>)> {
    let n = cell.len();
    let far = |p: Vec2| (p - on).dot(way);
    if cell.iter().all(|c| far(c.0) <= 0.0) {
        return cell.to_vec();
    }
    let mut out = Vec::with_capacity(n + 1);
    for k in 0..n {
        let ((p, side), (q, _)) = (cell[k], cell[(k + 1) % n]);
        let (a, b) = (far(p), far(q));
        if a <= 0.0 {
            out.push((p, side));
        }
        if (a <= 0.0) != (b <= 0.0) {
            let x = p.lerp(q, a / (a - b));
            // where the line leaves the cell its new side begins
            out.push((x, if a <= 0.0 { beyond } else { side }));
        }
    }
    out
}

/// Sides too short to see close to a corner in their middle, as the neighbour's do.
fn close(cell: &mut Vec<(Vec2, Option<usize>)>, short: f32) {
    while cell.len() > 3 {
        let n = cell.len();
        let long = |k: &usize| cell[*k].0.distance(cell[(*k + 1) % n].0);
        let Some(k) = (0..n).min_by(|a, b| long(a).total_cmp(&long(b))).filter(|k| long(k) < short) else { return };
        let next = (k + 1) % n;
        cell[next].0 = (cell[k].0 + cell[next].0) * 0.5;
        cell.remove(k);
    }
}

fn area(c: &[(Vec2, Option<usize>)]) -> f32 {
    (0..c.len()).map(|k| c[k].0.perp_dot(c[(k + 1) % c.len()].0)).sum::<f32>().abs() * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spread(v: &[f32]) -> (f32, f32) {
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        (mean, (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt())
    }

    #[test]
    fn the_pattern_is_that_of_the_giants_causeway() {
        let c = ColumnSpec { shape: Shape::Stack { radius: 24.0 }, across: 0.6, ..ColumnSpec::default() }.columns();
        let (mean, by) = spread(&c.iter().map(|c| area(&c.corners)).collect::<Vec<_>>());
        let (sides, vary) = spread(&c.iter().map(|c| c.corners.len() as f32).collect::<Vec<_>>());
        eprintln!("{} columns, area {mean} spread {}, {sides} sides spread {vary}", c.len(), by / mean);
        assert!((0.26..0.38).contains(&(by / mean)), "area spread {}", by / mean);
        assert!((5.5..6.05).contains(&sides) && (0.65..0.85).contains(&vary), "{sides} sides, spread {vary}");
    }

    #[test]
    fn a_face_and_a_stack_are_whole_and_get_lighter() {
        for (shape, high) in [(Shape::Face { long: 10.0, deep: 3.0 }, 14.0), (Shape::Stack { radius: 7.0 }, 20.0)] {
            let s = ColumnSpec { shape, high, sunk: 2.0, ..ColumnSpec::default() };
            let lods = s.grow();
            let tris: Vec<usize> = lods.iter().map(|l| l.indices.len() / 3).collect();
            eprintln!("{shape:?} {tris:?}");
            assert!(tris.windows(2).all(|w| w[1] * 2 < w[0]), "{tris:?}");
            for l in &lods {
                for v in &l.vertices {
                    assert!(v.pos.iter().chain(&v.normal).all(|x| x.is_finite()) && (0.0..=1.0).contains(&v.aux));
                    assert!(v.pos[1] <= high + 0.3 && v.pos[1] >= -2.6, "{:?}", v.pos);
                }
                // every triangle faces the way its corners say
                for t in l.indices.chunks_exact(3) {
                    let p = [t[0], t[1], t[2]].map(|i| Vec3::from(l.vertices[i as usize].pos));
                    let n = (p[1] - p[0]).cross(p[2] - p[0]);
                    let say: Vec3 = t.iter().map(|i| Vec3::from(l.vertices[*i as usize].normal)).sum();
                    assert!(n.length() < 1e-5 || n.dot(say) > 0.0, "{p:?} {say}");
                }
            }
            assert_eq!(lods, s.grow());
        }
    }
}
