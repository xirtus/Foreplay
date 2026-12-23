// SPDX-License-Identifier: MPL-2.0
//! The path tracer behind the pictures: placed models, lamps, a sky, glass, smoke and haze.

use bevy_math::{Affine3A, Vec2, Vec3};
use foreplay_crumple::trace::Bvh;
use foreplay_rail::look::{self, Kind, Surface};
use foreplay_rail::model::{Model, Shape, corner_normals};
use foreplay_rail::train::Puff;
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

pub struct Rng(pub u64);

impl Rng {
    pub fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let x = (((self.0 >> 18) ^ self.0) >> 27) as u32;
        (x.rotate_right((self.0 >> 59) as u32) >> 8) as f32 / 16_777_216.0
    }
    pub fn v(&mut self) -> Vec2 {
        Vec2::new(self.f(), self.f())
    }
}

/// Paints a thing that is not a [`Model`], such as the land: place and normal in its own space,
/// pixel width.
pub type Painter = Arc<dyn Fn(u32, Vec3, Vec3, f32) -> Surface + Send + Sync>;

enum Paint {
    Model { shapes: Arc<Vec<Shape>>, pieces: Vec<(u32, Affine3A, u32)>, piece: Vec<u32> },
    Own(Painter),
}

/// Triangles with a tree over them, to be put anywhere.
pub struct Solid {
    bvh: Bvh,
    normals: Vec<[Vec3; 3]>,
    paint: Paint,
    lo: Vec3,
    hi: Vec3,
    /// Middle, radius and light of what glows.
    pub lamps: Vec<(Vec3, f32, Vec3)>,
    /// No light gets through any part of it.
    dense: bool,
}

impl Solid {
    /// One solid for each bone of a model, in the order of the bones; `keep` picks by the name of
    /// the shape.
    pub fn of(m: &Model, keep: &(dyn Fn(&str) -> bool + Sync)) -> Vec<Option<Arc<Self>>> {
        let shapes = Arc::new(m.shapes.clone());
        let smooth: Vec<Vec<[Vec3; 3]>> = m.shapes.par_iter().map(|s| corner_normals(&s.mesh, 38.0)).collect();
        (0..m.bones.len() as u16).into_par_iter().map(|bone| {
            let (mut tris, mut normals, mut piece, mut pieces, mut lamps) = (vec![], vec![], vec![], vec![], vec![]);
            for p in m.placed.iter().filter(|p| p.bone == bone) {
                let s = &m.shapes[p.shape as usize];
                if !keep(&s.name) {
                    continue;
                }
                let id = pieces.len() as u32;
                let back = p.at.inverse();
                pieces.push((p.shape, back, p.seed));
                let turn = back.matrix3.transpose();
                for (t, n) in s.mesh.tris.iter().zip(&smooth[p.shape as usize]) {
                    tris.push(t.map(|i| p.at.transform_point3(s.mesh.points[i as usize])));
                    normals.push(n.map(|n| Vec3::from(turn * bevy_math::Vec3A::from(n)).normalize_or(Vec3::Y)));
                    piece.push(id);
                }
                if s.finish.kind == Kind::Glow {
                    // light of the whole shade, given off by a ball of the same size
                    let r = (s.half.x * s.half.y * s.half.z).cbrt().max(0.004);
                    lamps.push((p.at.translation.into(), r, Vec3::from(s.finish.tint)));
                }
            }
            (!tris.is_empty()).then(|| Arc::new(Self::build(tris, normals, Paint::Model { shapes: shapes.clone(), pieces, piece }, lamps)))
        }).collect()
    }

    pub fn own(tris: Vec<[Vec3; 3]>, normals: Vec<[Vec3; 3]>, paint: Painter) -> Self {
        Self::build(tris, normals, Paint::Own(paint), vec![])
    }

    fn build(tris: Vec<[Vec3; 3]>, normals: Vec<[Vec3; 3]>, paint: Paint, lamps: Vec<(Vec3, f32, Vec3)>) -> Self {
        let (lo, hi) = tris.par_iter().fold(|| (Vec3::MAX, Vec3::MIN), |(l, h), t| (l.min(t[0]).min(t[1]).min(t[2]), h.max(t[0]).max(t[1]).max(t[2])))
            .reduce(|| (Vec3::MAX, Vec3::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let dense = match &paint {
            Paint::Own(_) => true,
            Paint::Model { shapes, pieces, .. } => !pieces.iter().any(|p| matches!(shapes[p.0 as usize].finish.kind, Kind::Glow | Kind::Glass | Kind::Crystal | Kind::Etched | Kind::Lace | Kind::Wine)),
        };
        Self { bvh: Bvh::new(&tris), normals, paint, lo, hi, lamps, dense }
    }
}

#[derive(Clone)]
struct Put {
    solid: u32,
    back: Affine3A,
}

#[derive(Clone)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// Right child, or the instance with the top bit set.
    at: u32,
}

/// Solids in their places.
#[derive(Clone, Default)]
pub struct Scene {
    pub solids: Vec<Arc<Solid>>,
    puts: Vec<Put>,
    boxes: Vec<(Vec3, Vec3)>,
    nodes: Vec<Node>,
    lamps: Vec<(Vec3, f32, Vec3)>,
}

pub struct Spot {
    pub t: f32,
    pub p: Vec3,
    pub n: Vec3,
    pub face: Vec3,
    pub s: Surface,
    pub kind: Option<Kind>,
}

#[derive(Clone, Copy)]
struct Raw {
    t: f32,
    put: u32,
    tri: u32,
    u: f32,
    v: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seek {
    Nearest,
    Dense,
    Clear,
}

impl Scene {
    pub fn add(&mut self, s: Arc<Solid>) -> u32 {
        self.solids.push(s);
        self.solids.len() as u32 - 1
    }

    pub fn put(&mut self, solid: u32, at: Affine3A) {
        let s = &self.solids[solid as usize];
        let (c, h) = ((s.lo + s.hi) * 0.5, (s.hi - s.lo) * 0.5);
        let m = at.matrix3;
        let r: Vec3 = (m.x_axis.abs() * h.x + m.y_axis.abs() * h.y + m.z_axis.abs() * h.z).into();
        let c = at.transform_point3(c);
        self.boxes.push((c - r - 1e-4, c + r + 1e-4));
        for l in &s.lamps {
            self.lamps.push((at.transform_point3(l.0), l.1, l.2));
        }
        self.puts.push(Put { solid, back: at.inverse() });
    }

    /// A model with its bones in these places.
    pub fn stand(&mut self, solids: &[Option<Arc<Solid>>], at: Affine3A, pose: &[Affine3A]) {
        for (i, s) in solids.iter().enumerate() {
            if let Some(s) = s {
                let id = self.add(s.clone());
                self.put(id, at * pose.get(i).copied().unwrap_or(Affine3A::IDENTITY));
            }
        }
    }

    pub fn finish(&mut self) {
        let mut id: Vec<u32> = (0..self.puts.len() as u32).collect();
        self.nodes = Vec::with_capacity(id.len() * 2);
        Self::split(&self.boxes, &mut id, &mut self.nodes);
    }

    fn split(b: &[(Vec3, Vec3)], id: &mut [u32], out: &mut Vec<Node>) {
        let (lo, hi) = id.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), &i| (l.min(b[i as usize].0), h.max(b[i as usize].1)));
        let me = out.len();
        if id.len() == 1 {
            out.push(Node { lo, hi, at: id[0] | 1 << 31 });
            return;
        }
        out.push(Node { lo, hi, at: 0 });
        let mid = |i: u32| b[i as usize].0 + b[i as usize].1;
        let (cl, ch) = id.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), &i| (l.min(mid(i)), h.max(mid(i))));
        let d = ch - cl;
        let ax = if d.x >= d.y && d.x >= d.z { 0 } else if d.y >= d.z { 1 } else { 2 };
        // where a cut leaves the least surface times number on both sides
        const BINS: usize = 16;
        let area = |b: (Vec3, Vec3)| { let d = (b.1 - b.0).max(Vec3::ZERO); d.x * d.y + d.y * d.z + d.z * d.x };
        let (mut best, mut cut) = (f32::MAX, None);
        for ax in 0..3 {
            if d[ax] < 1e-6 {
                continue;
            }
            let f = BINS as f32 * 0.9999 / d[ax];
            let mut bin = [(Vec3::MAX, Vec3::MIN, 0u32); BINS];
            for &i in id.iter() {
                let q = &mut bin[((mid(i)[ax] - cl[ax]) * f) as usize];
                *q = (q.0.min(b[i as usize].0), q.1.max(b[i as usize].1), q.2 + 1);
            }
            let mut left = [(0.0f32, 0u32); BINS];
            let mut all = (Vec3::MAX, Vec3::MIN, 0);
            for k in 0..BINS {
                all = (all.0.min(bin[k].0), all.1.max(bin[k].1), all.2 + bin[k].2);
                left[k] = (area((all.0, all.1)), all.2);
            }
            let mut all = (Vec3::MAX, Vec3::MIN, 0);
            for k in (1..BINS).rev() {
                all = (all.0.min(bin[k].0), all.1.max(bin[k].1), all.2 + bin[k].2);
                let c = left[k - 1].0 * left[k - 1].1 as f32 + area((all.0, all.1)) * all.2 as f32;
                if left[k - 1].1 > 0 && all.2 > 0 && c < best {
                    (best, cut) = (c, Some((ax, k, f)));
                }
            }
        }
        let k = if let Some((ax, at, f)) = cut {
            let mut k = 0;
            for i in 0..id.len() {
                if (((mid(id[i])[ax] - cl[ax]) * f) as usize) < at {
                    id.swap(i, k);
                    k += 1;
                }
            }
            k
        } else {
            let k = id.len() / 2;
            id.select_nth_unstable_by(k, |&i, &j| mid(i)[ax].total_cmp(&mid(j)[ax]));
            k
        };
        let (l, r) = id.split_at_mut(k);
        Self::split(b, l, out);
        out[me].at = out.len() as u32;
        Self::split(b, r, out);
    }

    /// The nearest hit; for [`Seek::Dense`] any hit on what stops all light, for [`Seek::Clear`]
    /// the nearest on the rest.
    fn hit(&self, o: Vec3, d: Vec3, near: f32, far: f32, seek: Seek) -> Option<Raw> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = d.recip();
        let mut best = Raw { t: far, put: u32::MAX, tri: 0, u: 0.0, v: 0.0 };
        let enter = |n: &Node, far: f32| {
            let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
            let t0 = a.min(b).max_element().max(near);
            (t0 <= a.max(b).min_element().min(far)).then_some(t0)
        };
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1;
        stack[0] = (0, near);
        while sp > 0 {
            sp -= 1;
            let (at, t0) = stack[sp];
            if t0 > best.t {
                continue;
            }
            let n = &self.nodes[at as usize];
            if n.at >> 31 == 1 {
                let k = n.at & 0x7fff_ffff;
                let p = &self.puts[k as usize];
                let dense = self.solids[p.solid as usize].dense;
                if seek == Seek::Dense && !dense || seek == Seek::Clear && dense {
                    continue;
                }
                let (ol, dl) = (p.back.transform_point3(o), p.back.transform_vector3(d));
                // distances stay the same: the direction is not made unit again
                if let Some(h) = self.solids[p.solid as usize].bvh.hit(ol, dl, near, best.t, seek == Seek::Dense) {
                    best = Raw { t: h.t, put: k, tri: h.tri, u: h.u, v: h.v };
                    if seek == Seek::Dense {
                        return Some(best);
                    }
                }
                continue;
            }
            let (l, r) = (at + 1, n.at);
            let (a, b) = (enter(&self.nodes[l as usize], best.t), enter(&self.nodes[r as usize], best.t));
            match (a, b) {
                (Some(x), Some(y)) => {
                    let (first, second) = if x <= y { ((l, x), (r, y)) } else { ((r, y), (l, x)) };
                    stack[sp] = second;
                    stack[sp + 1] = first;
                    sp += 2;
                }
                (Some(x), None) => { stack[sp] = (l, x); sp += 1; }
                (None, Some(y)) => { stack[sp] = (r, y); sp += 1; }
                _ => {}
            }
        }
        (best.put != u32::MAX).then_some(best)
    }

    /// First thing a ray meets, painted. `pixel` is the width of a pixel per metre of distance.
    pub fn meet(&self, o: Vec3, d: Vec3, far: f32, pixel: f32) -> Option<Spot> {
        let h = self.hit(o, d, 1e-4, far, Seek::Nearest)?;
        let put = &self.puts[h.put as usize];
        let s = &self.solids[put.solid as usize];
        let i = h.tri as usize;
        let ns = s.normals[i];
        let local_n = (ns[0] * (1.0 - h.u - h.v) + ns[1] * h.u + ns[2] * h.v).normalize_or(Vec3::Y);
        let p = o + d * h.t;
        let lp = put.back.transform_point3(p);
        let out = |n: Vec3| Vec3::from(put.back.matrix3.transpose() * bevy_math::Vec3A::from(n)).normalize_or(Vec3::Y);
        let px = (h.t * pixel).max(1e-5);
        let (mut surface, kind) = match &s.paint {
            Paint::Own(f) => {
                let mut c = f(h.tri, lp, local_n, px);
                c.normal = out(c.normal);
                (c, None)
            }
            Paint::Model { shapes, pieces, piece } => {
                let (sh, back, seed) = pieces[piece[i] as usize];
                let shape = &shapes[sh as usize];
                let fwd = back.matrix3.inverse().transpose();
                // normals go in by the inverse transpose of `back`, and come out by `back` transposed
                let nl = Vec3::from(fwd * bevy_math::Vec3A::from(local_n)).normalize_or(Vec3::Y);
                let mut c = look::shade(shape, seed, back.transform_point3(lp), nl, px);
                c.normal = out(Vec3::from(back.matrix3.transpose() * bevy_math::Vec3A::from(c.normal)));
                c.nap = out(Vec3::from(back.matrix3.transpose() * bevy_math::Vec3A::from(c.nap)));
                (c, Some(shape.finish.kind))
            }
        };
        // the smoothed normals lean at most 38 degrees from the true face
        let mut face = out((ns[0] + ns[1] + ns[2]).normalize_or(Vec3::Y));
        if face.dot(d) > 0.0 {
            face = -face;
        }
        let mut n = surface.normal;
        if n.dot(face) < 0.0 {
            n = -n;
            // the back of a curtain has its pile too, or a lining as deep
            surface.nap = -surface.nap;
        }
        // a normal leaning away from the eye would reflect into the surface
        let lean = n.dot(-d);
        if lean < 0.02 {
            n = (n - d * (0.02 - lean)).normalize_or(face);
        }
        surface.normal = n;
        Some(Spot { t: h.t, p, n, face, s: surface, kind })
    }

    /// Light left after the glass and lace between two points; glowing shades do not block.
    fn open(&self, mut p: Vec3, d: Vec3, mut far: f32) -> Vec3 {
        if self.hit(p, d, 3e-4, far, Seek::Dense).is_some() {
            return Vec3::ZERO;
        }
        let mut left = Vec3::ONE;
        for _ in 0..14 {
            let Some(h) = self.hit(p, d, 3e-4, far, Seek::Clear) else { return left };
            let put = &self.puts[h.put as usize];
            let s = &self.solids[put.solid as usize];
            match &s.paint {
                Paint::Own(_) => return Vec3::ZERO,
                Paint::Model { shapes, pieces, piece } => {
                    let k = shapes[pieces[piece[h.tri as usize] as usize].0 as usize].finish.kind;
                    match k {
                        Kind::Glow => {}
                        Kind::Glass => left *= 0.90,
                        Kind::Crystal => left *= 0.86,
                        Kind::Etched | Kind::Lace | Kind::Wine => {
                            let Some(q) = self.meet(p, d, far, 1e-4) else { return left };
                            left *= q.s.base * q.s.clear;
                        }
                        _ => return Vec3::ZERO,
                    }
                    if left.max_element() < 0.02 { return Vec3::ZERO; }
                }
            }
            p += d * h.t;
            far -= h.t;
        }
        Vec3::ZERO
    }
}

/// Light from all around.
pub struct Sky {
    w: usize,
    h: usize,
    px: Vec<Vec3>,
    rows: Vec<f32>,
    cols: Vec<f32>,
    total: f32,
    turn: f32,
    /// Way to the sun, and its light on a face turned to it.
    pub sun: (Vec3, Vec3),
    /// Mean light of the upper half.
    pub around: Vec3,
}

impl Sky {
    pub fn new(w: usize, h: usize, px: Vec<Vec3>, turn: f32) -> Self {
        let (mut cols, mut rows, mut total) = (vec![0.0; w * h], vec![0.0; h], 0.0);
        for y in 0..h {
            let s = (PI * (y as f32 + 0.5) / h as f32).sin();
            // the ground half is hidden by the land; keep a little of it
            let s = if y > h / 2 + 2 { s * 0.05 } else { s };
            let mut acc = 0.0;
            for x in 0..w {
                acc += px[y * w + x].element_sum() * s;
                cols[y * w + x] = acc;
            }
            total += acc;
            rows[y] = total;
        }
        let mut s = Self { w, h, px, rows, cols, total, turn, sun: (Vec3::Y, Vec3::ZERO), around: Vec3::ZERO };
        s.sun = s.brightest();
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        for y in 0..h / 2 {
            let k = (PI * (y as f32 + 0.5) / h as f32).sin();
            for x in 0..w {
                sum += s.px[y * w + x].min(Vec3::splat(4.0)) * k;
                all += k;
            }
        }
        s.around = sum / all;
        s
    }

    fn brightest(&self) -> (Vec3, Vec3) {
        let i = (0..self.w * self.h / 2).max_by(|&a, &b| self.px[a].element_sum().total_cmp(&self.px[b].element_sum())).unwrap_or(0);
        let (x, y) = (i % self.w, i / self.w);
        let phi = (x as f32 + 0.5) / self.w as f32 * TAU - self.turn;
        let th = (y as f32 + 0.5) / self.h as f32 * PI;
        let dir = Vec3::new(th.sin() * phi.cos(), th.cos(), th.sin() * phi.sin());
        let mut e = Vec3::ZERO;
        let r = (self.h / 60).max(1) as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let yy = (y as i32 + dy).clamp(0, self.h as i32 - 1) as usize;
                let xx = (x as i32 + dx).rem_euclid(self.w as i32) as usize;
                e += self.px[yy * self.w + xx] * (PI * (yy as f32 + 0.5) / self.h as f32).sin();
            }
        }
        (dir, e * TAU * PI / (self.w * self.h) as f32)
    }

    pub fn seen(&self, d: Vec3) -> Vec3 {
        let u = ((d.z.atan2(d.x) + self.turn) / TAU).rem_euclid(1.0) * self.w as f32 - 0.5;
        let v = (d.y.clamp(-1.0, 1.0).acos() / PI * self.h as f32 - 0.5).clamp(0.0, self.h as f32 - 1.001);
        let (x, y) = (u.floor(), v.floor());
        let (fx, fy) = (u - x, v - y);
        let at = |i: i64, j: usize| self.px[j.min(self.h - 1) * self.w + i.rem_euclid(self.w as i64) as usize];
        let (x, y) = (x as i64, y as usize);
        at(x, y).lerp(at(x + 1, y), fx).lerp(at(x, y + 1).lerp(at(x + 1, y + 1), fx), fy)
    }

    fn chance(&self, d: Vec3) -> f32 {
        let u = ((d.z.atan2(d.x) + self.turn) / TAU).rem_euclid(1.0);
        let v = d.y.clamp(-1.0, 1.0).acos() / PI;
        let (x, y) = (((u * self.w as f32) as usize).min(self.w - 1), ((v * self.h as f32) as usize).min(self.h - 1));
        let low = if y > self.h / 2 + 2 { 0.05 } else { 1.0 };
        self.px[y * self.w + x].element_sum() * low / self.total * (self.w * self.h) as f32 / (TAU * PI)
    }

    fn pick(&self, r: Vec2, j: Vec2) -> Vec3 {
        let y = self.rows.partition_point(|&c| c < r.x * self.total).min(self.h - 1);
        let row = &self.cols[y * self.w..(y + 1) * self.w];
        let x = row.partition_point(|&c| c < r.y * row[self.w - 1]).min(self.w - 1);
        let phi = (x as f32 + j.x) / self.w as f32 * TAU - self.turn;
        let th = (y as f32 + j.y) / self.h as f32 * PI;
        Vec3::new(th.sin() * phi.cos(), th.cos(), th.sin() * phi.sin())
    }
}

/// Smoke and steam in a box of cells.
pub struct Smoke {
    pub lo: Vec3,
    pub cell: f32,
    pub n: [usize; 3],
    /// Share of light stopped per metre, and how white it is.
    pub thick: Vec<[f32; 2]>,
    /// Sunlight left at each cell.
    pub lit: Vec<f32>,
    /// Blocks of eight cells a side with smoke in or next to them; rays jump over the others.
    full: Vec<bool>,
}

/// Ragged edges: rough noise in three sizes, 0 to 1.
fn wisps(p: Vec3, seed: u32) -> f32 {
    let mut p = p;
    let (mut sum, mut a) = (0.0, 0.5);
    for k in 0..4 {
        sum += a * look::noise(p, seed + k);
        p = p * 2.07 + Vec3::new(3.1, 1.7, 5.3);
        a *= 0.5;
    }
    sum / 0.9375
}

/// Cells along the side of a block.
const BLOCK: usize = 8;

impl Smoke {
    /// Fills cells of `cell` metres, or larger where the cloud would need more than `most`.
    pub fn of(puffs: &[Puff], cell: f32, most: usize, sun: Vec3) -> Option<Self> {
        let (lo, hi) = puffs.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(p.at - p.radius * 1.4), h.max(p.at + p.radius * 1.4)));
        if puffs.is_empty() {
            return None;
        }
        let size = hi - lo;
        let cell = cell.max((size.x * size.y * size.z / most as f32).cbrt());
        let n = (size / cell).ceil().to_array().map(|c| c as usize + 2);
        let mut slabs: Vec<Vec<u32>> = vec![vec![]; n[2]];
        for (i, p) in puffs.iter().enumerate() {
            let r = p.radius * 1.35;
            let (a, b) = (((p.at.z - r - lo.z) / cell).max(0.0) as usize, (((p.at.z + r - lo.z) / cell) as usize).min(n[2] - 1));
            for s in &mut slabs[a..=b] {
                s.push(i as u32);
            }
        }
        let mut thick = vec![[0.0f32; 2]; n[0] * n[1] * n[2]];
        thick.par_chunks_mut(n[0] * n[1]).enumerate().for_each(|(z, out)| {
            let pz = lo.z + (z as f32 + 0.5) * cell;
            for p in slabs[z].iter().map(|&i| &puffs[i as usize]) {
                let r = (p.radius * 1.35).max(cell * 0.75);
                // a ball smaller than a cell keeps its smoke, spread out
                let k = p.thick * (p.radius * 1.35 / r).powi(3);
                let span = |c: f32, l: f32, m: usize| (((c - r - l) / cell).max(0.0) as usize, (((c + r - l) / cell).max(0.0) as usize).min(m - 1));
                let ((x0, x1), (y0, y1)) = (span(p.at.x, lo.x, n[0]), span(p.at.y, lo.y, n[1]));
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let q = Vec3::new(lo.x + (x as f32 + 0.5) * cell, lo.y + (y as f32 + 0.5) * cell, pz) - p.at;
                        let d = q.length() / r;
                        if d >= 1.0 {
                            continue;
                        }
                        let w = wisps(q / p.radius * 1.7 + p.seed as f32 % 97.0, p.seed);
                        let e = ((1.0 - d) * 1.9 + (w - 0.5) * 3.6 - 0.32).clamp(0.0, 1.0);
                        let add = k * e * e * (3.0 - 2.0 * e);
                        let c = &mut out[y * n[0] + x];
                        // white is kept as a sum until all are in
                        c[0] += add;
                        c[1] += add * p.white;
                    }
                }
            }
            for c in out {
                if c[0] > 0.0 {
                    c[1] /= c[0];
                }
            }
        });
        let mut s = Self { lo, cell, n, thick, lit: vec![], full: vec![] };
        s.mark();
        s.light(sun);
        Some(s)
    }

    fn blocks(&self) -> [usize; 3] {
        self.n.map(|n| n.div_ceil(BLOCK))
    }

    fn mark(&mut self) {
        let b = self.blocks();
        let own: Vec<bool> = (0..b[0] * b[1] * b[2]).into_par_iter().map(|k| {
            let c = [k % b[0], k / b[0] % b[1], k / b[0] / b[1]].map(|c| c * BLOCK);
            let end = |i: usize| (c[i] + BLOCK).min(self.n[i]);
            (c[2]..end(2)).any(|z| (c[1]..end(1)).any(|y| { let r = (z * self.n[1] + y) * self.n[0]; self.thick[r + c[0]..r + end(0)].iter().any(|t| t[0] > 1e-3) }))
        }).collect();
        self.full = (0..own.len()).into_par_iter().map(|k| {
            let c = [k % b[0], k / b[0] % b[1], k / b[0] / b[1]];
            let near = |i: usize| c[i].saturating_sub(1)..(c[i] + 2).min(b[i]);
            near(2).any(|z| near(1).any(|y| near(0).any(|x| own[(z * b[1] + y) * b[0] + x])))
        }).collect();
    }

    /// Whether there may be smoke within a block's width of `p`.
    fn thereabouts(&self, p: Vec3) -> bool {
        let b = self.blocks();
        let j = ((p - self.lo) / (self.cell * BLOCK as f32)).max(Vec3::ZERO);
        self.full[((j.z as usize).min(b[2] - 1) * b[1] + (j.y as usize).min(b[1] - 1)) * b[0] + (j.x as usize).min(b[0] - 1)]
    }

    /// Light left on the way out through the cloud.
    fn through(&self, o: Vec3, d: Vec3, r: &mut Rng) -> f32 {
        let hi = self.lo + Vec3::new(self.n[0] as f32, self.n[1] as f32, self.n[2] as f32) * self.cell;
        let (a, b) = ((self.lo - o) / d, (hi - o) / d);
        let (t0, t1) = (a.min(b).max_element().max(0.0), a.max(b).min_element());
        if t0 >= t1 {
            return 1.0;
        }
        let step = self.cell * 2.0;
        let (mut t, mut sum) = (t0 + step * r.f(), 0.0);
        while t < t1 && sum < 6.0 {
            if !self.thereabouts(o + d * t) {
                t += self.cell * BLOCK as f32;
                continue;
            }
            let j = ((o + d * t - self.lo) / self.cell).max(Vec3::ZERO);
            let (x, y, z) = ((j.x as usize).min(self.n[0] - 1), (j.y as usize).min(self.n[1] - 1), (j.z as usize).min(self.n[2] - 1));
            sum += self.thick[(z * self.n[1] + y) * self.n[0] + x][0] * step;
            t += step;
        }
        0.65 * (-sum).exp() + 0.35 * (-sum * 0.22).exp()
    }

    fn read(&self, p: Vec3) -> ([f32; 2], f32) {
        let q = (p - self.lo) / self.cell - 0.5;
        let i = q.floor();
        let f = q - i;
        let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
        if x < 0 || y < 0 || z < 0 || x as usize + 1 >= self.n[0] || y as usize + 1 >= self.n[1] || z as usize + 1 >= self.n[2] {
            return ([0.0; 2], 1.0);
        }
        let (mut a, mut b, mut l) = (0.0, 0.0, 0.0);
        for c in 0..8 {
            let (dx, dy, dz) = (c & 1, c >> 1 & 1, c >> 2 & 1);
            let w = (if dx == 1 { f.x } else { 1.0 - f.x }) * (if dy == 1 { f.y } else { 1.0 - f.y }) * (if dz == 1 { f.z } else { 1.0 - f.z });
            let k = ((z as usize + dz) * self.n[1] + y as usize + dy) * self.n[0] + x as usize + dx;
            a += w * self.thick[k][0];
            b += w * self.thick[k][1] * self.thick[k][0];
            l += w * self.lit[k];
        }
        ([a, if a > 1e-6 { b / a } else { 0.0 }], l)
    }

    /// Works out the sunlight left in every cell.
    pub fn light(&mut self, sun: Vec3) {
        let me = &*self;
        let lit: Vec<f32> = (0..self.thick.len()).into_par_iter().map(|k| {
            let (x, y, z) = (k % me.n[0], k / me.n[0] % me.n[1], k / me.n[0] / me.n[1]);
            let p = me.lo + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * me.cell;
            if me.thick[k][0] < 1e-3 && !me.thereabouts(p) {
                return 1.0;
            }
            let mut sum = 0.0;
            for i in 1..40 {
                let q = p + sun * (me.cell * 1.3 * i as f32);
                let j = ((q - me.lo) / me.cell).floor();
                if j.cmplt(Vec3::ZERO).any() || j.x >= me.n[0] as f32 || j.y >= me.n[1] as f32 || j.z >= me.n[2] as f32 {
                    break;
                }
                sum += me.thick[(j.z as usize * me.n[1] + j.y as usize) * me.n[0] + j.x as usize][0];
            }
            let tau = sum * me.cell * 1.3;
            // light scattered several times still gets through thick steam
            0.65 * (-tau).exp() + 0.35 * (-tau * 0.22).exp()
        }).collect();
        self.lit = lit;
    }

    /// Colour given off towards the eye, and the light let through.
    fn cross(&self, o: Vec3, d: Vec3, far: f32, sun: (Vec3, Vec3), around: Vec3, r: &mut Rng) -> (Vec3, f32) {
        let hi = self.lo + Vec3::new(self.n[0] as f32, self.n[1] as f32, self.n[2] as f32) * self.cell;
        let (a, b) = ((self.lo - o) / d, (hi - o) / d);
        let (t0, t1) = (a.min(b).max_element().max(0.0), a.max(b).min_element().min(far));
        if t0 >= t1 {
            return (Vec3::ZERO, 1.0);
        }
        let step = self.cell * 0.9;
        let c = d.dot(sun.0);
        // forward and a little backward
        let hg = |g: f32| (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * c).powf(1.5));
        let phase = 0.65 * hg(0.6) + 0.35 * hg(-0.15);
        let (mut out, mut left) = (Vec3::ZERO, 1.0f32);
        let mut t = t0 + step * r.f();
        while t < t1 && left > 0.01 {
            if !self.thereabouts(o + d * t) {
                t += self.cell * BLOCK as f32;
                continue;
            }
            let ([k, white], lit) = self.read(o + d * t);
            if k > 1e-3 {
                let s = (-k * step).exp();
                let albedo = Vec3::new(0.24, 0.215, 0.20).lerp(Vec3::splat(0.985), white);
                let glow = sun.1 * (phase * lit * 1.9) + around * (0.40 + 0.35 * lit);
                out += albedo * glow * (left * (1.0 - s));
                left *= s;
            }
            t += step;
        }
        (out, left)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub at: Vec3,
    /// Upright field of view, degrees.
    pub fov: f32,
    /// Radius of the lens opening, metres.
    pub lens: f32,
    /// Metres to what is sharp; 0 for `at`.
    pub focus: f32,
}

pub struct Studio<'a> {
    pub scene: &'a Scene,
    pub sky: &'a Sky,
    pub smoke: Option<&'a Smoke>,
    /// Share of light lost to haze per metre.
    pub haze: f32,
    /// How far down the haze fades with height, metres.
    pub haze_high: f32,
    pub lamps: f32,
    pub bounces: u32,
}

/// Colour, own colour and normal of every pixel.
pub struct Film {
    pub w: usize,
    pub h: usize,
    pub light: Vec<Vec3>,
    pub albedo: Vec<Vec3>,
    pub normal: Vec<Vec3>,
}

fn frame(n: Vec3) -> (Vec3, Vec3) {
    let t = if n.x.abs() > 0.5 { Vec3::Y } else { Vec3::X }.cross(n).normalize();
    (t, n.cross(t))
}

fn ggx(nh: f32, a: f32) -> f32 {
    let k = nh * nh * (a * a - 1.0) + 1.0;
    a * a / (PI * k * k)
}

fn smith(nv: f32, nl: f32, a: f32) -> f32 {
    let g = |x: f32| x * (1.0 - a) + a;
    0.5 / (nl * g(nv) + nv * g(nl)).max(1e-6)
}

fn fresnel(f0: Vec3, c: f32) -> Vec3 {
    f0 + (Vec3::ONE - f0) * (1.0 - c).clamp(0.0, 1.0).powi(5)
}

fn lobes(k: &Surface, nv: f32) -> (f32, f32) {
    let c = k.coat * fresnel(Vec3::splat(0.04), nv).x;
    let f = fresnel(Vec3::splat(0.04).lerp(k.base, k.metal), nv).max_element();
    let d = (1.0 - k.metal) * k.base.max_element();
    let sum = (c + f + d).max(1e-4);
    ((c / sum).max(k.coat * 0.15), (f / sum * (1.0 - k.coat * 0.15)).max(0.05))
}

/// Reflected share times the cosine, and the chance of [`bounce`] going there.
fn shade(s: &Spot, v: Vec3, l: Vec3) -> (Vec3, f32) {
    let k = &s.s;
    let (nl, nv) = (s.n.dot(l), s.n.dot(v).max(1e-3));
    if nl <= 0.0 || s.face.dot(l) <= 0.0 {
        return (Vec3::ZERO, 0.0);
    }
    let h = (v + l).normalize_or(s.n);
    let (nh, vh) = (s.n.dot(h).max(0.0), v.dot(h).max(0.0));
    let a = (k.rough * k.rough).max(0.002);
    let ac = (k.coat_rough * k.coat_rough).max(0.0004);
    let f0 = Vec3::splat(0.04).lerp(k.base, k.metal);
    let (d, dc) = (ggx(nh, a), ggx(nh, ac));
    let f = fresnel(f0, vh);
    let fc = k.coat * fresnel(Vec3::splat(0.04), vh).x;
    let under = 1.0 - k.coat * fresnel(Vec3::splat(0.04), nv).x;
    let mut diff = k.base * (1.0 - k.metal) / PI * (Vec3::ONE - f);
    if k.sheen > 0.0 {
        // pile is dark straight on and catches light along its edge
        let edge = (1.0 - nv).powi(3);
        diff = diff * (1.0 - 0.45 * k.sheen * nv) + (k.base * 1.6 + 0.02) / PI * (k.sheen * edge * 1.7);
    }
    let out = (diff + f * d * smith(nv, nl, a)) * under + Vec3::splat(fc * dc * smith(nv, nl, ac));
    let out = if k.pile > 0.0 {
        let soft = matsynth::pile::glance(&k.fibre, k.base.to_array(), k.nap.to_array(), s.n.to_array(), v.to_array(), l.to_array());
        (out * nl).lerp(Vec3::from(soft), k.pile)
    } else {
        out * nl
    };
    let (pc, ps) = lobes(k, nv);
    let half = nh / (4.0 * vh).max(1e-4);
    (out, (1.0 - pc - ps) * nl / PI + ps * d * half + pc * dc * half)
}

fn bounce(s: &Spot, v: Vec3, r: &mut Rng) -> Vec3 {
    let (pc, ps) = lobes(&s.s, s.n.dot(v).max(1e-3));
    let x = r.f();
    let u = r.v();
    let (t, b) = frame(s.n);
    if x < pc + ps {
        let a = if x < pc { (s.s.coat_rough * s.s.coat_rough).max(0.0004) } else { (s.s.rough * s.s.rough).max(0.002) };
        let c = ((1.0 - u.x) / (1.0 + (a * a - 1.0) * u.x)).sqrt();
        let q = (1.0 - c * c).max(0.0).sqrt();
        let h = t * (q * (TAU * u.y).cos()) + b * (q * (TAU * u.y).sin()) + s.n * c;
        h * (2.0 * v.dot(h)) - v
    } else {
        let q = u.x.sqrt();
        t * (q * (TAU * u.y).cos()) + b * (q * (TAU * u.y).sin()) + s.n * (1.0 - u.x).sqrt()
    }
}

impl Studio<'_> {
    /// Haze between the eye and a point: how much of what lies behind is left.
    fn air(&self, o: Vec3, d: Vec3, t: f32) -> f32 {
        if self.haze <= 0.0 {
            return 1.0;
        }
        let k = d.y / self.haze_high;
        let high = (-(o.y.max(0.0)) / self.haze_high).exp();
        let len = if (k * t).abs() < 1e-3 { t } else { (1.0 - (-k * t).exp()) / k };
        (-self.haze * high * len.max(0.0)).exp()
    }

    fn lamp(&self, s: &Spot, v: Vec3, r: &mut Rng) -> Vec3 {
        let all = &self.scene.lamps;
        if all.is_empty() || self.lamps <= 0.0 {
            return Vec3::ZERO;
        }
        let weigh = |l: &(Vec3, f32, Vec3)| {
            let to = l.0 - s.p;
            let d2 = to.length_squared().max(l.1 * l.1);
            let side = s.n.dot(to) + l.1;
            if side <= 0.0 { 0.0 } else { l.2.max_element() * l.1 * l.1 / d2 * (0.15 + side / d2.sqrt()) }
        };
        let (mut sum, mut got, mut w_got) = (0.0f32, None, 0.0);
        for l in all {
            let w = weigh(l);
            if w > 0.0 {
                sum += w;
                if r.f() * sum < w {
                    (got, w_got) = (Some(l), w);
                }
            }
        }
        let Some(&(c, rad, light)) = got else { return Vec3::ZERO };
        // a point on the half of the ball that faces us
        let to = c - s.p;
        let dist = to.length();
        if dist < rad * 1.02 {
            return Vec3::ZERO;
        }
        let w = to / dist;
        let cos_max = (1.0 - (rad / dist).powi(2)).max(0.0).sqrt();
        let u = r.v();
        let ct = 1.0 - u.x * (1.0 - cos_max);
        let st = (1.0 - ct * ct).max(0.0).sqrt();
        let (a, b) = frame(w);
        let l = a * (st * (TAU * u.y).cos()) + b * (st * (TAU * u.y).sin()) + w * ct;
        let (f, _) = shade(s, v, l);
        if f == Vec3::ZERO {
            return Vec3::ZERO;
        }
        let left = self.scene.open(s.p + s.face * 3e-4, l, dist - rad);
        let solid = TAU * (1.0 - cos_max);
        f * light * left * (solid * sum / w_got * self.lamps)
    }

    #[allow(clippy::too_many_lines)]
    fn ray(&self, mut o: Vec3, mut d: Vec3, pixel: f32, r: &mut Rng) -> (Vec3, Vec3, Vec3) {
        let (mut light, mut carry) = (Vec3::ZERO, Vec3::ONE);
        let (mut own, mut normal, mut noted) = (Vec3::ZERO, Vec3::ZERO, false);
        let mut chance = f32::INFINITY;
        let mut sharp = true;
        let mut turns = 0;
        let mut first = true;
        let mut width = pixel;
        for _ in 0..40 {
            let hit = self.scene.meet(o, d, 2e4, width);
            if first {
                first = false;
                let far = hit.as_ref().map_or(2e4, |h| h.t);
                if let Some(m) = self.smoke {
                    let sun = self.sky.sun;
                    let around = self.sky.around;
                    let (c, left) = m.cross(o, d, far, sun, around, r);
                    let air = self.air(o, d, far.min(400.0) * 0.5);
                    light += c * air;
                    carry *= left;
                    if left < 0.5 {
                        own = Vec3::splat(0.9);
                        noted = true;
                    }
                }
                if let Some(h) = &hit {
                    let left = self.air(o, d, h.t);
                    let level = Vec3::new(d.x, d.y.max(0.0) * 0.3 + 0.03, d.z).normalize();
                    light += carry * self.sky.seen(level).min(Vec3::splat(3.0)) * (0.92 * (1.0 - left));
                    carry *= left;
                }
            }
            let Some(mut s) = hit else {
                let e = self.sky.seen(d);
                let w = if chance.is_finite() { chance / (chance + self.sky.chance(d)) } else { 1.0 };
                let add = carry * e * w;
                light += if turns > 0 { add.min(Vec3::splat(10.0)) } else { add };
                if !noted {
                    own = e.min(Vec3::ONE);
                    normal = -d;
                }
                break;
            };
            let v = -d;
            if s.s.glow != Vec3::ZERO && (sharp || s.kind == Some(Kind::Fire)) {
                light += carry * s.s.glow * self.lamps;
            }
            if s.s.clear > 0.0 {
                let c = s.n.dot(v).abs();
                let f = 0.04 + 0.96 * (1.0 - c).powi(5);
                let x = r.f();
                if x < f {
                    if !noted && turns == 0 {
                        normal = s.n;
                    }
                    o = s.p;
                    d = (d - s.n * (2.0 * d.dot(s.n))).normalize();
                    if d.dot(s.face) <= 0.0 {
                        d = (d - s.face * (2.0 * d.dot(s.face))).normalize();
                    }
                    chance = f32::INFINITY;
                    sharp = true;
                    continue;
                }
                if x < f + (1.0 - f) * s.s.clear {
                    carry *= s.s.base;
                    // cut glass bends what is behind it a little
                    if s.kind == Some(Kind::Crystal) {
                        d = (d - s.n * 0.10 + s.face * 0.10).normalize();
                    }
                    o = s.p + d * 1e-4;
                    continue;
                }
                s.s.clear = 0.0;
            }
            if !noted {
                noted = true;
                own = (s.s.base + s.s.glow).min(Vec3::ONE);
                normal = s.n;
            }
            turns += 1;
            if turns > self.bounces {
                break;
            }
            let from = s.p + s.face * 3e-4;
            let l = self.sky.pick(r.v(), r.v());
            let (f, p) = shade(&s, v, l);
            if f != Vec3::ZERO {
                let q = self.sky.chance(l);
                if q > 0.0 {
                    let left = self.scene.open(from, l, 2e4);
                    if left != Vec3::ZERO {
                        let left = match self.smoke { Some(m) if turns == 1 => left * m.through(from, l, r), _ => left };
                        let add = carry * f * self.sky.seen(l) * left / (q + p);
                        light += if turns > 1 { add.min(Vec3::splat(6.0)) } else { add };
                    }
                }
            }
            let add = carry * self.lamp(&s, v, r);
            light += if turns > 1 { add.min(Vec3::splat(6.0)) } else { add };
            let l = bounce(&s, v, r);
            let (f, p) = shade(&s, v, l);
            if p <= 0.0 {
                break;
            }
            carry *= f / p;
            chance = p;
            sharp = p > 60.0;
            o = from;
            d = l;
            width = width.max(0.004 + 0.02 * turns as f32);
            if turns > 2 {
                let q = carry.max_element().min(0.95);
                if r.f() > q {
                    break;
                }
                carry /= q;
            }
        }
        (light, own, normal)
    }

    pub fn shoot(&self, cam: &Camera, w: usize, h: usize, samples: u32, seed: u64) -> Film {
        let f = (cam.at - cam.eye).normalize();
        let right = f.cross(Vec3::Y).normalize();
        let up = right.cross(f);
        let k = (cam.fov.to_radians() * 0.5).tan();
        let focus = if cam.focus > 0.0 { cam.focus } else { cam.at.distance(cam.eye) };
        let pixel = 2.0 * k / h as f32;
        let out: Vec<(Vec3, Vec3, Vec3)> = (0..w * h).into_par_iter().map(|i| {
            let (x, y) = (i % w, i / w);
            let mut r = Rng((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x51);
            r.f();
            let (mut a, mut b, mut c) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
            for _ in 0..samples {
                let j = (r.v() + r.v()) * 0.75 - 0.25;
                let sx = (2.0 * (x as f32 + j.x) / w as f32 - 1.0) * k * w as f32 / h as f32;
                let sy = (1.0 - 2.0 * (y as f32 + j.y) / h as f32) * k;
                let aim = cam.eye + (f + right * sx + up * sy) * focus;
                let u = r.v();
                let q = cam.lens * u.x.sqrt();
                let eye = cam.eye + right * (q * (TAU * u.y).cos()) + up * (q * (TAU * u.y).sin());
                let s = self.ray(eye, (aim - eye).normalize(), pixel, &mut r);
                if s.0.is_finite() {
                    a += s.0.min(Vec3::splat(40.0));
                }
                b += s.1;
                c += s.2;
            }
            let n = samples as f32;
            (a / n, b / n, c / n)
        }).collect();
        let mut film = Film { w, h, light: Vec::with_capacity(w * h), albedo: Vec::with_capacity(w * h), normal: Vec::with_capacity(w * h) };
        for p in out {
            film.light.push(p.0);
            film.albedo.push(p.1);
            film.normal.push(p.2);
        }
        film
    }
}
