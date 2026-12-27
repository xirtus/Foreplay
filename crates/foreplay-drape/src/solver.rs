// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cloth that hangs, folds, rubs and never passes through itself.

use crate::near::{Tree, between_edges, on_triangle, pierces};
use crate::pattern::Sewn;
use bevy_math::{Mat3, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What a cloth is like, in the units a cloth lab uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fabric {
    /// kg/m².
    pub weight: f32,
    /// N/m along the weft, along the warp, and across the bias.
    pub pull: [f32; 3],
    /// Bending stiffness, N·m.
    pub bend: f32,
    /// How thick it lies on itself, m.
    pub thick: f32,
    /// On skin, and on cloth.
    pub rub: [f32; 2],
    /// Bent sharper than this (1/m) it keeps part of the bend, up to this share.
    pub crease: [f32; 2],
}

impl Fabric {
    /// Single jersey of a T-shirt: 180 g/m², gives in every direction.
    pub const JERSEY: Self = Self { weight: 0.18, pull: [120.0, 180.0, 30.0], bend: 4.0e-6, thick: 0.0012, rub: [0.35, 0.35], crease: [400.0, 0.1] };
    /// Washed linen: creases sharply, holds a fold.
    pub const LINEN: Self = Self { weight: 0.19, pull: [1500.0, 1500.0, 25.0], bend: 1.6e-5, thick: 0.0010, rub: [0.3, 0.35], crease: [45.0, 0.65] };
    /// Cotton twill of work trousers.
    pub const TWILL: Self = Self { weight: 0.28, pull: [2500.0, 3000.0, 60.0], bend: 3.2e-5, thick: 0.0014, rub: [0.35, 0.4], crease: [90.0, 0.45] };
    /// Padded shell of a jacket for the snow.
    pub const SHELL: Self = Self { weight: 0.40, pull: [1500.0, 1800.0, 60.0], bend: 9.0e-5, thick: 0.0045, rub: [0.25, 0.35], crease: [300.0, 0.2] };
    /// Silk satin: light, limp and slippery.
    pub const SATIN: Self = Self { weight: 0.09, pull: [1200.0, 1500.0, 8.0], bend: 1.5e-6, thick: 0.0006, rub: [0.15, 0.15], crease: [300.0, 0.15] };
    /// Milled wool, near to felt.
    pub const WOOL: Self = Self { weight: 0.34, pull: [700.0, 900.0, 90.0], bend: 6.0e-5, thick: 0.0026, rub: [0.45, 0.5], crease: [500.0, 0.1] };
    /// Hand-knitted sweater: thick, springy, gives a lot.
    pub const KNIT: Self = Self { weight: 0.42, pull: [60.0, 90.0, 25.0], bend: 9.0e-5, thick: 0.0042, rub: [0.5, 0.55], crease: [900.0, 0.0] };
    /// Brushed sweatshirt fleece.
    pub const FLEECE: Self = Self { weight: 0.34, pull: [260.0, 380.0, 60.0], bend: 5.0e-5, thick: 0.0028, rub: [0.4, 0.45], crease: [600.0, 0.05] };
    /// Rigid 13 oz denim, washed.
    pub const DENIM: Self = Self { weight: 0.42, pull: [3000.0, 4000.0, 140.0], bend: 9.0e-5, thick: 0.0018, rub: [0.4, 0.45], crease: [70.0, 0.5] };
    /// Denim with a little spandex in the weft, so that it gives round the leg and not along it: the
    /// usual test hangs 1.36 kg on 5 cm of cloth, and it grows by about a quarter.
    pub const STRETCH_DENIM: Self = Self { weight: 0.36, pull: [1050.0, 3600.0, 110.0], bend: 5.5e-5, thick: 0.0014, rub: [0.45, 0.45], crease: [90.0, 0.4] };
    pub const CORDUROY: Self = Self { weight: 0.36, pull: [2000.0, 2600.0, 80.0], bend: 6.0e-5, thick: 0.0024, rub: [0.45, 0.5], crease: [150.0, 0.25] };
    /// Rayon challis: heavy for how thin it is, so it falls close.
    pub const RAYON: Self = Self { weight: 0.14, pull: [900.0, 1200.0, 10.0], bend: 2.2e-6, thick: 0.0007, rub: [0.2, 0.25], crease: [120.0, 0.35] };
    /// Shirting: crisp, ironed.
    pub const POPLIN: Self = Self { weight: 0.12, pull: [1800.0, 2200.0, 35.0], bend: 1.1e-5, thick: 0.0007, rub: [0.3, 0.3], crease: [70.0, 0.4] };
    pub const VELVET: Self = Self { weight: 0.30, pull: [500.0, 800.0, 30.0], bend: 1.4e-5, thick: 0.0022, rub: [0.4, 0.6], crease: [400.0, 0.1] };
    /// Swimwear and leggings: hugs, and springs back.
    pub const STRETCH: Self = Self { weight: 0.20, pull: [150.0, 150.0, 45.0], bend: 5.0e-6, thick: 0.0009, rub: [0.7, 0.4], crease: [2000.0, 0.0] };
    pub const NET: Self = Self { weight: 0.05, pull: [60.0, 60.0, 6.0], bend: 1.0e-6, thick: 0.0008, rub: [0.4, 0.4], crease: [2000.0, 0.0] };
    /// Net loaded with silver: as limp as net and heavier than jeans.
    pub const ASSUIT: Self = Self { weight: 0.55, pull: [500.0, 700.0, 12.0], bend: 2.5e-6, thick: 0.0010, rub: [0.3, 0.3], crease: [2000.0, 0.0] };
    pub const LEATHER: Self = Self { weight: 0.75, pull: [3500.0, 3500.0, 700.0], bend: 2.2e-4, thick: 0.0022, rub: [0.4, 0.5], crease: [60.0, 0.35] };
    /// Lined and padded with canvas: a suit jacket.
    pub const SUITING: Self = Self { weight: 0.38, pull: [1800.0, 2200.0, 160.0], bend: 1.3e-4, thick: 0.0024, rub: [0.3, 0.4], crease: [200.0, 0.15] };
}

/// The wearer at the start and the end of a step.
#[derive(Clone, Debug, Default)]
pub struct Body {
    pub from: Vec<Vec3>,
    pub to: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, Debug)]
struct Weave {
    ids: [u32; 3],
    /// Rows of the inverse of the flat triangle: weights of the edges.
    u: Vec2,
    v: Vec2,
    /// Compliance across, up, bias, over the area.
    soft: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct Hinge {
    ids: [u32; 4],
    k: [f32; 4],
    soft: f32,
    /// Both triangles together, m².
    area: f32,
    /// The bend it has taken on for good, as `off` in [`Cloth::bend`].
    set: f32,
    crease: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
struct Touch {
    ids: [u32; 4],
    w: [f32; 4],
    out: Vec3,
    gap: f32,
    thick: f32,
    rub: f32,
}

/// Cloth being worn: one or more garments that also keep out of each other.
#[derive(Clone, Debug, Default)]
pub struct Cloth {
    pub at: Vec<Vec3>,
    pub speed: Vec<Vec3>,
    /// 1/kg; 0 holds a point still.
    pub light: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    /// Air drag, 1/s.
    pub drag: f32,
    pub gravity: Vec3,
    /// Small steps per second.
    pub rate: f32,
    weave: Vec<Weave>,
    hinges: Vec<Hinge>,
    edges: Vec<[u32; 2]>,
    thick: Vec<f32>,
    rub: Vec<[f32; 2]>,
    /// Bands that hold on to the body: point, triangle, weights, how far off.
    held: Vec<(u32, u32, Vec3, f32)>,
    /// Pairs of points buttoned together, and how far apart they may be.
    buttons: Vec<(u32, u32, f32)>,
    /// Which way the skin faced that each point last lay on.
    side: Vec<Vec3>,
    /// Length of an edge.
    span: f32,
    corners: Tree,
    sides: Tree,
    /// Pairs that may come near before `seen` is out of date.
    faces_near: Vec<[u32; 2]>,
    sides_near: Vec<[u32; 2]>,
    seen: Vec<Vec3>,
}

/// How far each point looks round, in edges.
const SEE: f32 = 0.33;

/// Most threads that cloth is worked out on; 0: one for each core.
static THREADS: AtomicUsize = AtomicUsize::new(0);

/// Lets cloth be worked out on at most `most` threads from now on, 0 for one on each core. A game
/// that hangs clothes while it plays needs its cores for itself.
pub fn use_threads(most: usize) {
    THREADS.store(most, Ordering::Relaxed);
}

/// Runs `f` on parts of `n` items at once and joins what they return.
fn split<T: Send>(n: usize, f: impl Fn(std::ops::Range<usize>, &mut Vec<T>) + Sync) -> Vec<Vec<T>> {
    let threads = match THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(4, usize::from).min(16),
        most => most,
    };
    let work = |r: std::ops::Range<usize>| {
        let mut v = Vec::new();
        f(r, &mut v);
        v
    };
    if n < 4096 || threads < 2 {
        return vec![work(0..n)];
    }
    let part = n.div_ceil(threads);
    let range = |k: usize| (k * part).min(n)..((k + 1) * part).min(n);
    let (work, range) = (&work, &range);
    std::thread::scope(|s| {
        // No thread to be had, as in a program that is closing: then this one does that part too.
        let jobs: Vec<_> = (1..threads).map(|k| std::thread::Builder::new().spawn_scoped(s, move || work(range(k))).map_err(|_| k)).collect();
        let first = work(range(0));
        let rest = jobs.into_iter().map(|j| match j {
            Ok(j) => j.join().expect("cloth thread"),
            Err(k) => work(range(k)),
        });
        std::iter::once(first).chain(rest).collect()
    })
}

/// Sharp ridges between shallow dents, about -1 to 1, in metres of flat cloth.
fn crumpled(p: Vec2, seed: u32) -> f32 {
    let noise = |p: Vec2, s: u32| {
        let (i, f) = (p.floor(), p - p.floor());
        let at = |x: f32, y: f32| {
            let mut h = ((i.x + x) as i32 as u32).wrapping_mul(0x9e37_79b1) ^ ((i.y + y) as i32 as u32).wrapping_mul(0x85eb_ca77) ^ s.wrapping_mul(0xc2b2_ae3d);
            h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
            h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
            ((h ^ (h >> 15)) >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
        let row = |y| at(0.0, y) + (at(1.0, y) - at(0.0, y)) * u.x;
        row(0.0) + (row(1.0) - row(0.0)) * u.y
    };
    let turned = Vec2::from_angle(0.6).rotate(p);
    let bend = Vec2::new(noise(p * 9.0, seed + 5), noise(p * 9.0, seed + 6)) * 0.03;
    (0..2).map(|k| {
        let (wide, part) = [(0.110, 0.75), (0.050, 0.4)][k as usize];
        part * (1.0 - 2.6 * noise((turned + bend) / wide, seed + k).abs())
    }).sum()
}

impl Cloth {
    #[must_use]
    pub fn new() -> Self {
        Self { drag: 1.2, gravity: Vec3::new(0.0, -9.81, 0.0), rate: 1200.0, ..Self::default() }
    }

    /// Adds a garment; gives the number of its first point. Its triangles
    /// follow those already there, in the order of `g`. Hems and seams are
    /// doubled cloth, so they are heavier and stiffer.
    pub fn wear(&mut self, g: &Sewn, f: &Fabric) -> usize {
        let first = self.at.len();
        self.at.extend(&g.at);
        self.speed.resize(self.at.len(), Vec3::ZERO);
        self.thick.resize(self.at.len(), f.thick);
        self.rub.resize(self.at.len(), f.rub);
        // 20 mm of hem, 8 mm of seam.
        let twice = |i: u32| { let e = g.edge[i as usize]; if e[0] < 0.020 || e[2] < 0.008 { 1.0 } else { 0.0f32 } };
        let mut mass = vec![0.0f32; g.at.len()];
        let mut sides: HashMap<[u32; 2], Vec<(u32, f32, f32, f32)>> = HashMap::new();
        let mut spans = (0.0f64, 0u32);
        for (n, (t, q)) in g.tris.iter().zip(&g.flat).enumerate() {
            // elastic was sewn on stretched: at rest the cloth is shorter there
            let short = |p: Vec2| g.snug.get(n).map_or(p, |(way, k)| p - *way * (p.dot(*way) * (1.0 - k)));
            let q = &g.rest.get(n).unwrap_or(q).map(short);
            let (e1, e2) = (q[1] - q[0], q[2] - q[0]);
            let det = e1.perp_dot(e2);
            let area = det.abs() * 0.5;
            let double = 1.0 + t.iter().map(|i| twice(*i)).sum::<f32>() / 3.0;
            for i in t {
                mass[*i as usize] += f.weight * area * double / 3.0;
            }
            let ids = t.map(|i| i + first as u32);
            // [Fu Fv] = [x1-x0 x2-x0] * inverse([e1 e2])
            self.weave.push(Weave { ids, u: Vec2::new(e2.y, -e1.y) / det, v: Vec2::new(-e2.x, e1.x) / det, soft: f.pull.map(|k| 1.0 / (k * double * area)) });
            self.tris.push(ids);
            for k in 0..3 {
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                // cotangents at both ends of side a-b
                let cot = |o: usize, p: usize, r: usize| { let (x, y) = (q[p] - q[o], q[r] - q[o]); x.dot(y) / x.perp_dot(y).abs().max(1e-12) };
                let (ia, ib) = (ids[a], ids[b]);
                let (ca, cb) = (cot(a, b, c), cot(b, a, c));
                let (key, ca, cb) = if ia < ib { ([ia, ib], ca, cb) } else { ([ib, ia], cb, ca) };
                sides.entry(key).or_default().push((ids[c], ca, cb, area));
                spans = (spans.0 + f64::from(q[a].distance(q[b])), spans.1 + 1);
            }
        }
        self.span = self.span.max((spans.0 / f64::from(spans.1.max(1))) as f32);
        self.light.extend(mass.iter().map(|m| 1.0 / m.max(1e-9)));
        let mut sides: Vec<_> = sides.into_iter().collect();
        sides.sort_by_key(|s| s.0);
        for (e, two) in sides {
            self.edges.push(e);
            if let [(c, ca, cb, x), (d, da, db, y)] = two[..] {
                // Bergou et al. 2006: bending of a flat sheet is a fixed square form.
                let k = [cb + db, ca + da, -(ca + cb), -(da + db)];
                let double = 1.0 + 3.0 * (twice(e[0] - first as u32) + twice(e[1] - first as u32));
                self.hinges.push(Hinge { ids: [e[0], e[1], c, d], k, soft: (x + y) / (3.0 * f.bend * double), area: x + y, set: 0.0, crease: f.crease });
            }
        }
        self.corners = Tree::default();
        self.seen.clear();
        first
    }

    /// Makes points hold on to the body where they are, as an elastic band
    /// does: up and down and round, but not off it.
    pub fn hold(&mut self, points: impl Iterator<Item = u32>, body: &Body) {
        let tree = Tree::new(body.tris.len(), |t| bounds(&body.tris[t as usize].map(|i| body.from[i as usize]), 0.0));
        for i in points {
            let p = self.at[i as usize];
            let far = |t: u32| { let q = body.tris[t as usize].map(|i| body.from[i as usize]); on_triangle(p, q[0], q[1], q[2]).1.length() };
            if let Some(t) = tree.nearest(p, 0.2, far) {
                let q = body.tris[t as usize].map(|i| body.from[i as usize]);
                self.held.push((i, t, on_triangle(p, q[0], q[1], q[2]).0, 0.0025));
            }
        }
    }

    /// As [`Self::hold`], but only on to the triangles of the body that `on` says,
    /// and each point stays as far off as it hangs now: a trouser leg that is
    /// hooked to the boot in it.
    pub fn hook(&mut self, points: impl Iterator<Item = u32>, body: &Body, on: impl Fn(Vec3) -> bool) {
        let tris: Vec<u32> = (0..body.tris.len() as u32).filter(|t| on(body.tris[*t as usize].iter().map(|i| body.from[*i as usize]).sum::<Vec3>() / 3.0)).collect();
        let corners = |k: u32| body.tris[tris[k as usize] as usize].map(|i| body.from[i as usize]);
        let tree = Tree::new(tris.len(), |k| bounds(&corners(k), 0.0));
        for i in points {
            let p = self.at[i as usize];
            let far = |k: u32| { let q = corners(k); on_triangle(p, q[0], q[1], q[2]).1.length() };
            if let Some(k) = tree.nearest(p, 0.2, far) {
                let q = corners(k);
                let w = on_triangle(p, q[0], q[1], q[2]).0;
                let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                self.held.push((i, tris[k as usize], w, (p - blend(q, w)).dot(out).max(0.0025)));
            }
        }
    }

    /// The same for cloth that is strapped or snapped on over other clothes: it stays as far off the body as it is.
    pub fn strap(&mut self, points: impl Iterator<Item = u32>, body: &Body) {
        let from = self.held.len();
        self.hold(points, body);
        for (i, t, w, off) in &mut self.held[from..] {
            let q = body.tris[*t as usize].map(|i| body.from[i as usize]);
            let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
            *off = (self.at[*i as usize] - blend(q, *w)).dot(out).clamp(0.0025, 0.05);
        }
    }

    /// Draws triangles `which` in, across and along their warp, to the share `k` says at a
    /// place, as a hand gathers a shirt before it is tucked in. Give what this returns to
    /// [`Self::undo`] to let it out again.
    pub fn gather(&mut self, which: std::ops::Range<usize>, k: impl Fn(Vec3) -> Vec2) -> Vec<(usize, [Vec2; 2])> {
        let mut old = Vec::new();
        for t in which {
            let p = self.weave[t].ids.map(|i| self.at[i as usize]);
            let k = k((p[0] + p[1] + p[2]) / 3.0);
            if k.min_element() < 0.999 {
                let w = &mut self.weave[t];
                old.push((t, [w.u, w.v]));
                w.u /= k.x;
                w.v /= k.y;
            }
        }
        old
    }

    pub fn undo(&mut self, gathered: &[(usize, [Vec2; 2])]) {
        gathered.iter().for_each(|(t, [u, v])| (self.weave[*t].u, self.weave[*t].v) = (*u, *v));
    }

    /// Buttons two points together: they come no further apart than `far`.
    pub fn button(&mut self, i: u32, j: u32, far: f32) {
        self.buttons.push((i, j, far));
    }

    /// What is held to the body and yet hangs far off it is caught behind other cloth, for instance
    /// after a deep bend, and would stay so for good. It may go through to where it belongs, and
    /// the cloth next to it too.
    fn free_what_is_stuck(&self, near: &mut Vec<Touch>, place: impl Fn(u32) -> Vec3, tris: &[[u32; 3]]) {
        const FAR: f32 = 0.020;
        let mut stuck = vec![false; self.at.len()];
        for (i, t, w, off) in &self.held {
            let q = tris[*t as usize].map(&place);
            let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
            stuck[*i as usize] |= self.at[*i as usize].distance(blend(q, *w) + out * *off) > FAR;
        }
        if !stuck.contains(&true) {
            return;
        }
        for _ in 0..2 {
            let was = stuck.clone();
            for t in self.tris.iter().filter(|t| t.iter().any(|i| was[*i as usize])) {
                t.iter().for_each(|i| stuck[*i as usize] = true);
            }
        }
        near.retain(|t| !t.ids.iter().any(|i| stuck[*i as usize]));
    }

    pub fn let_go(&mut self) {
        self.buttons.clear();
        self.held.clear();
    }

    /// Moves on by `dt` seconds while the body goes from `from` to `to`.
    pub fn step(&mut self, body: &Body, dt: f32) {
        let n = self.at.len();
        let steps = (dt * self.rate).ceil().max(1.0) as usize;
        // No point may go further at once than it looks about itself, by the way the wearer goes: a
        // boot that is pulled out of the snow is faster than that.
        let mean = |p: &[Vec3]| p.iter().sum::<Vec3>() / p.len().max(1) as f32;
        let goes = mean(&body.to) - mean(&body.from);
        let most = body.from.iter().zip(&body.to).map(|(a, b)| (*b - *a - goes).length_squared()).fold(0.0, f32::max).sqrt();
        let steps = steps.max((most / (0.25 * SEE * self.span).max(1e-5)).ceil().min(3.0 * steps as f32) as usize);
        let h = dt / steps as f32;
        let tree = Tree::new(body.tris.len(), |t| {
            let t = body.tris[t as usize];
            let (a, b) = (bounds(&t.map(|i| body.from[i as usize]), 0.0), bounds(&t.map(|i| body.to[i as usize]), 0.0));
            (a.0.min(b.0), a.1.max(b.1))
        });
        let place = |i: u32, s: f32| body.from[i as usize].lerp(body.to[i as usize], s);
        let whole = Whole::new(body, steps);
        self.side.resize(n, Vec3::ZERO);
        let mut skin: Vec<Option<u32>> = vec![None; n];
        for k in 0..steps {
            let (s0, s1) = (k as f32 / steps as f32, (k + 1) as f32 / steps as f32);
            let was = self.at.clone();
            let mut near = self.look();
            self.free_what_is_stuck(&mut near, |i| place(i, s0), &body.tris);
            let slow = (-self.drag * h).exp();
            for i in 0..n {
                if self.light[i] > 0.0 {
                    self.speed[i] = (self.speed[i] + self.gravity * h) * slow;
                    self.at[i] += self.speed[i] * h;
                }
            }
            self.weave(h);
            // Which part of the skin is under each point; asked now and then.
            // Cloth pressed into a limb must not come out on the far side, so
            // skin that faces the other way does not count.
            if k % 6 == 0 {
                let (at, side) = (&self.at, &self.side);
                let found = split(n, |r, out| {
                    for i in r {
                        let p = at[i];
                        let far = |t: u32| {
                            let q = body.tris[t as usize].map(|i| place(i, s1));
                            if (q[1] - q[0]).cross(q[2] - q[0]).dot(side[i]) < 0.0 { f32::INFINITY } else { on_triangle(p, q[0], q[1], q[2]).1.length() }
                        };
                        let t = tree.nearest(p, 0.05, far);
                        let lies = t.map_or(Vec3::ZERO, |t| {
                            let q = body.tris[t as usize].map(|i| place(i, s1));
                            let face = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero();
                            // only what touches the skin has a side
                            if (p - q[0]).dot(face) < 0.012 { face } else { Vec3::ZERO }
                        });
                        out.push((t, lies));
                    }
                })
                .concat();
                skin = found.iter().map(|f| f.0).collect();
                self.side = found.into_iter().map(|f| f.1).collect();
            }
            for (i, t) in skin.iter().enumerate() {
                let Some(t) = t else { continue };
                if self.light[i] <= 0.0 {
                    continue;
                }
                let ids = body.tris[*t as usize];
                let q = ids.map(|i| place(i, s1));
                let (w, off) = on_triangle(self.at[i], q[0], q[1], q[2]);
                let here = blend(q, w);
                let face = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                let deep = self.thick[i] + 0.0015 - if off.dot(face) > 0.0 { off.length() } else { off.dot(face) };
                if deep > 0.0 {
                    let out = if off.dot(face) > 1e-4 { off.normalize() } else { face };
                    self.at[i] += out * deep.min(0.004);
                    let slid = (self.at[i] - was[i]) - (here - blend(ids.map(|i| place(i, s0)), w));
                    let slid = slid - out * slid.dot(out);
                    self.at[i] -= slid * (self.rub[i][0] * deep / slid.length().max(1e-12)).min(1.0);
                }
            }
            for (i, t, w, off) in &self.held {
                let q = body.tris[*t as usize].map(|i| place(i, s1));
                let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                let p = &mut self.at[*i as usize];
                *p += (blend(q, *w) + out * *off - *p) * 0.25;
            }
            for (i, j, far) in &self.buttons {
                let (i, j) = (*i as usize, *j as usize);
                let d = self.at[j] - self.at[i];
                let more = d.length() - far;
                if more > 0.0 {
                    let pull = d.normalize_or_zero() * (more * 0.2);
                    self.at[i] += pull;
                    self.at[j] -= pull;
                }
            }
            self.keep_apart(&near, &was);
            self.stop_short(&near, &was, &whole, s0);
            for i in 0..n {
                self.speed[i] = (self.at[i] - was[i]) / h;
            }
        }
    }

    /// Shortens each point's way so that nothing meets. Between two close parts
    /// stands a gap with two flat sides; neither part may use up more than
    /// 45 hundredths of it. Away from each other and past each other is free, and
    /// so is the way the wearer goes and turns as a whole.
    fn stop_short(&mut self, near: &[Touch], was: &[Vec3], whole: &Whole, s: f32) {
        let n = self.at.len();
        let far = 0.45 * SEE * self.span;
        let all: Vec<Vec3> = was.iter().map(|p| whole.way(*p, s)).collect();
        let mut go: Vec<Vec3> = self.at.iter().zip(was).zip(&all).map(|((a, b), all)| (*a - *b - *all).clamp_length_max(far)).collect();
        // First only what goes into a gap is taken off, so that folds that lie on each other can
        // still slide: a boot that is pulled up takes all the folds round it along.
        for _ in 0..6 {
            let mut less = false;
            for t in near {
                let may = 0.40 * (t.gap - 1e-5).max(0.0);
                for (i, w) in t.ids.iter().zip(t.w) {
                    let way = if w.is_sign_negative() { t.out } else { -t.out };
                    let over = go[*i as usize].dot(way) - may;
                    if over > 1e-7 {
                        go[*i as usize] -= way * over;
                        less = true;
                    }
                }
            }
            if !less {
                break;
            }
        }
        // Where that takes them into another gap, they stop.
        let mut part = vec![1.0f32; n];
        for t in near {
            let may = 0.45 * (t.gap - 1e-5).max(0.0) + 2e-6;
            for (i, w) in t.ids.iter().zip(t.w) {
                // sides are told apart by the sign of the weight, -0 included
                let toward = if w.is_sign_negative() { go[*i as usize].dot(t.out) } else { -go[*i as usize].dot(t.out) };
                if toward > may {
                    part[*i as usize] = part[*i as usize].min(may / toward);
                }
            }
        }
        for i in 0..n {
            self.at[i] = was[i] + all[i] + go[i] * part[i];
        }
    }

    /// Threads: along the weft, along the warp, and the angle between them.
    /// Once through all triangles and once back: a single sweep one way passes
    /// errors along like a wave, which feeds on itself and shakes the cloth
    /// apart, while there and back again is a symmetric step that only calms.
    fn weave(&mut self, h: f32) {
        let per = 1.0 / (h * h);
        let one = |w: &Weave, held: &mut [f32; 3], at: &mut [Vec3], light: &[f32]| {
            let [a, b, c] = w.ids.map(|i| i as usize);
            let (la, lb, lc) = (light[a], light[b], light[c]);
            let mut pull = |at: &mut [Vec3], k: usize, g1: Vec3, g2: Vec3, off: f32, soft: f32| {
                let g0 = -(g1 + g2);
                let sum = la * g0.length_squared() + lb * g1.length_squared() + lc * g2.length_squared() + soft * per;
                let l = -(off + soft * per * held[k]) / sum.max(1e-20);
                held[k] += l;
                at[a] += g0 * (l * la);
                at[b] += g1 * (l * lb);
                at[c] += g2 * (l * lc);
            };
            for (k, r) in [w.u, w.v].into_iter().enumerate() {
                let f = (at[b] - at[a]) * r.x + (at[c] - at[a]) * r.y;
                let l = f.length();
                // Cloth gives way when squeezed: threads buckle finer than the mesh.
                let soft = if l < 1.0 { w.soft[k] * 3.0 } else { w.soft[k] };
                let d = f / l.max(1e-9);
                pull(at, k, d * r.x, d * r.y, l - 1.0, soft);
            }
            let (e1, e2) = (at[b] - at[a], at[c] - at[a]);
            let (fu, fv) = (e1 * w.u.x + e2 * w.u.y, e1 * w.v.x + e2 * w.v.y);
            pull(at, 2, fv * w.u.x + fu * w.v.x, fv * w.u.y + fu * w.v.y, fu.dot(fv), w.soft[2]);
        };
        let mut held = vec![[0.0f32; 3]; self.weave.len()];
        self.weave.iter().zip(&mut held).for_each(|(w, l)| one(w, l, &mut self.at, &self.light));
        self.bend(h);
        self.weave.iter().zip(&mut held).rev().for_each(|(w, l)| one(w, l, &mut self.at, &self.light));
    }

    fn bend(&mut self, h: f32) {
        let per = 1.0 / (h * h);
        for g in &mut self.hinges {
            let ids = g.ids.map(|i| i as usize);
            let [a, b, c, d] = ids.map(|i| self.at[i]);
            // How far the sheet is bent along its normal: angle times length of the fold.
            let off = a * g.k[0] + b * g.k[1] + c * g.k[2] + d * g.k[3];
            let up = ((b - a).cross(c - a) + (d - a).cross(b - a)).normalize_or_zero();
            let bent = off.dot(up);
            let most = g.crease[0] * g.area / 3.0;
            if (bent - g.set).abs() > most {
                let go = (bent - g.set) - most.copysign(bent - g.set);
                let (set, share) = (g.set + go * (h * 6.0), g.crease[1] * bent.abs());
                // It takes on a share of a bend; pulled flat, it keeps what the
                // threads do not give up.
                g.set = if set.abs() > g.set.abs() { set.clamp(-share.max(g.set.abs()), share.max(g.set.abs())) } else { set };
            }
            let off = off - up * g.set;
            let sum = (0..4).map(|k| g.k[k] * g.k[k] * self.light[ids[k]]).sum::<f32>() + g.soft * per;
            for k in 0..4 {
                self.at[ids[k]] -= off * (g.k[k] * self.light[ids[k]] / sum);
            }
        }
    }

    /// Creases a garment that is being worn from point `first` on as washing
    /// and wear do: ridges and dents a few centimetres long, `high` metres.
    pub fn crumple(&mut self, g: &Sewn, first: usize, high: f32, seed: u32) {
        // corner across a side of a triangle, and that side, on the flat piece
        let mut sides: HashMap<[u32; 3], [Vec2; 3]> = HashMap::new();
        for ((t, q), back) in g.tris.iter().zip(&g.flat).zip(&g.back) {
            let q = if *back { q.map(|p| p + Vec2::new(7.3, 2.1)) } else { *q };
            for k in 0..3 {
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                let (a, b) = if t[a] < t[b] { (a, b) } else { (b, a) };
                sides.insert([t[a], t[b], t[c]], [q[a], q[b], q[c]]);
            }
        }
        let lift = |p: Vec2| p.extend(high * crumpled(p, seed));
        for h in &mut self.hinges {
            let Some([a, b, c, d]) = h.ids.map(|i| i.checked_sub(first as u32)).into_iter().collect::<Option<Vec<_>>>().and_then(|v| <[u32; 4]>::try_from(v).ok()) else { continue };
            let (a, b) = (a.min(b), a.max(b));
            // Not across a seam, where the two pieces lie elsewhere.
            if let (Some(x), Some(y)) = (sides.get(&[a, b, c]), sides.get(&[a, b, d]))
                && x[0].distance(y[0]) + x[1].distance(y[1]) < 1e-5
            {
                let [a, b, c, d] = [x[0], x[1], x[2], y[2]].map(lift);
                let off = a * h.k[0] + b * h.k[1] + c * h.k[2] + d * h.k[3];
                h.set = off.dot(((b - a).cross(c - a) + (d - a).cross(b - a)).normalize_or_zero());
            }
        }
    }

    /// Presses the skin in where it would show through the clothes, as they do
    /// themselves: at least `under` metres below the cloth. For drawing; `out`
    /// is which way each point of the skin faces.
    pub fn tuck(&self, skin: &mut [Vec3], out: &[Vec3], under: f32) {
        let corners = |t: u32| self.tris[t as usize].map(|i| self.at[i as usize]);
        let tree = Tree::new(self.tris.len(), |t| bounds(&corners(t), 0.0));
        for (p, n) in skin.iter_mut().zip(out) {
            // off: from the cloth to the skin
            let off = |t: u32| { let q = corners(t); on_triangle(*p, q[0], q[1], q[2]).1 };
            if let Some(t) = tree.nearest(*p, 0.015, |t| off(t).length()) {
                let off = off(t);
                let high = off.dot(*n) + under;
                if high > 0.0 && (off - *n * off.dot(*n)).length() < 0.004 {
                    *p -= *n * high.min(0.010);
                }
            }
        }
    }

    /// Takes over the creases of `old`, whose triangles were each cut in four
    /// ([`Sewn::finer`]) to make this cloth: half a fold on each half edge.
    /// `halves`: old edge to first point of its garment now, first point then,
    /// and the new point in its middle.
    pub fn creased_as(&mut self, old: &Self, halves: &HashMap<[u32; 2], (u32, u32, u32)>) {
        let mut sets = HashMap::new();
        for g in &old.hinges {
            let [a, b] = [g.ids[0], g.ids[1]];
            if let Some((now, then, m)) = halves.get(&[a.min(b), a.max(b)]) {
                sets.insert([a - then + now, *m], g.set * 0.5);
                sets.insert([b - then + now, *m], g.set * 0.5);
            }
        }
        for g in &mut self.hinges {
            let [a, b] = [g.ids[0], g.ids[1]];
            if let Some(s) = sets.get(&[a.min(b), a.max(b)]) {
                g.set = *s;
            }
        }
    }

    /// Finds all that is close.
    fn look(&mut self) -> Vec<Touch> {
        let n = self.at.len();
        let see = SEE * self.span;
        let slack = 0.35 * self.span;
        let all = if self.seen.len() == n { self.at.iter().zip(&self.seen).map(|(a, b)| *a - *b).sum::<Vec3>() / n as f32 } else { Vec3::ZERO };
        if self.seen.len() != n || self.at.iter().zip(&self.seen).any(|(a, b)| (*a - *b - all).length_squared() > slack * slack * 0.25) {
            let at = &self.at;
            let tri = |t: u32| bounds(&self.tris[t as usize].map(|i| at[i as usize]), 0.0);
            let side = |e: u32| bounds(&self.edges[e as usize].map(|i| at[i as usize]), 0.0);
            // A tree keeps its shape, for cloth keeps its neighbours.
            let (mut corners, mut sides) = (std::mem::take(&mut self.corners), std::mem::take(&mut self.sides));
            if self.seen.len() == n {
                corners.refit(tri);
                sides.refit(side);
            } else {
                corners = Tree::new(self.tris.len(), tri);
                sides = Tree::new(self.edges.len(), side);
            }
            let reach = see + slack;
            self.faces_near = split(n, |r, out| {
                for i in r {
                    corners.touching(at[i] - reach, at[i] + reach, |t| {
                        let ids = self.tris[t as usize];
                        if !ids.contains(&(i as u32)) {
                            let (lo, hi) = tri(t);
                            if (lo - at[i]).max(at[i] - hi).max(Vec3::ZERO).length_squared() < reach * reach {
                                out.push([i as u32, t]);
                            }
                        }
                    });
                }
            })
            .concat();
            self.sides_near = split(self.edges.len(), |r, out| {
                for e in r {
                    let (lo, hi) = side(e as u32);
                    let [a, b] = self.edges[e];
                    sides.touching(lo - reach, hi + reach, |f| {
                        if f as usize > e {
                            let [c, d] = self.edges[f as usize];
                            if a != c && a != d && b != c && b != d {
                                let [p, q, r, s] = [a, b, c, d].map(|i| at[i as usize]);
                                if between_edges(p, q, r, s).2.length_squared() < reach * reach {
                                    out.push([e as u32, f]);
                                }
                            }
                        }
                    });
                }
            })
            .concat();
            (self.corners, self.sides) = (corners, sides);
            self.seen = self.at.clone();
        }
        let at = &self.at;
        let touch = |ids: [u32; 4], w: [f32; 4], d: Vec3| {
            let gap = d.length();
            let (a, b) = (ids[0] as usize, ids[3] as usize);
            Touch { ids, w, out: d / gap.max(1e-12), gap, thick: (self.thick[a] + self.thick[b]) * 0.5, rub: self.rub[a][1].min(self.rub[b][1]) }
        };
        let faces: Vec<Vec<Touch>> = split(self.faces_near.len(), |r, out| {
            for [i, t] in &self.faces_near[r] {
                let ids = self.tris[*t as usize];
                let (p, q) = (at[*i as usize], ids.map(|i| at[i as usize]));
                let (w, d) = on_triangle(p, q[0], q[1], q[2]);
                if d.length_squared() < see * see {
                    out.push(touch([*i, ids[0], ids[1], ids[2]], [1.0, -w.x.max(0.0), -w.y.max(0.0), -w.z.max(0.0)], d));
                }
            }
        });
        let sides: Vec<Vec<Touch>> = split(self.sides_near.len(), |r, out| {
            for [e, f] in &self.sides_near[r] {
                let ([a, b], [c, d]) = (self.edges[*e as usize], self.edges[*f as usize]);
                let [p, q, r, s] = [a, b, c, d].map(|i| at[i as usize]);
                let (x, y, v) = between_edges(p, q, r, s);
                if v.length_squared() < see * see {
                    out.push(touch([a, b, c, d], [(1.0 - x).abs(), x.abs(), -(1.0 - y), -y], v));
                }
            }
        });
        faces.into_iter().chain(sides).flatten().collect()
    }

    fn keep_apart(&mut self, touches: &[Touch], was: &[Vec3]) {
        // Near enough to touch before the step is over.
        for t in touches.iter().filter(|t| t.gap < t.thick * 2.0 + 0.001) {
            let ids = t.ids.map(|i| i as usize);
            let sum: f32 = (0..4).map(|k| t.w[k] * t.w[k] * self.light[ids[k]]).sum();
            if sum <= 0.0 {
                continue;
            }
            let apart = (0..4).map(|k| self.at[ids[k]] * t.w[k]).sum::<Vec3>();
            let deep = t.thick - apart.dot(t.out);
            if deep <= 0.0 {
                continue;
            }
            // Not all at once, or cloth that starts too close would jump.
            let deep = deep.min(0.25 * t.thick);
            let slid = apart - (0..4).map(|k| was[ids[k]] * t.w[k]).sum::<Vec3>();
            let slid = slid - t.out * slid.dot(t.out);
            let push = t.out * deep - slid * (t.rub * deep / slid.length().max(1e-12)).min(1.0);
            for k in 0..4 {
                self.at[ids[k]] += push * (t.w[k] * self.light[ids[k]] / sum);
            }
        }
    }

    /// How many edges go through a triangle of the cloth: 0, always.
    #[must_use]
    pub fn crossings(&self) -> usize {
        let tree = Tree::new(self.tris.len(), |t| bounds(&self.tris[t as usize].map(|i| self.at[i as usize]), 0.0));
        split(self.edges.len(), |r, out| {
            for e in &self.edges[r] {
                let [p, q] = e.map(|i| self.at[i as usize]);
                tree.touching(p.min(q), p.max(q), |t| {
                    let ids = self.tris[t as usize];
                    let [a, b, c] = ids.map(|i| self.at[i as usize]);
                    if !ids.contains(&e[0]) && !ids.contains(&e[1]) && pierces(p, q, a, b, c) {
                        if std::env::var("DBG").is_ok() { eprintln!("X {:?} {t} at {p:.3} len {:.4}", e, p.distance(q)); }
                        out.push(());
                    }
                });
            }
        })
        .iter()
        .map(Vec::len)
        .sum()
    }

    /// Mean and largest stretch of the threads, as a share of their length.
    #[must_use]
    pub fn stretch(&self) -> [f32; 2] {
        let (mut sum, mut most) = (0.0, 0.0f32);
        for w in &self.weave {
            let [a, b, c] = w.ids.map(|i| self.at[i as usize]);
            for r in [w.u, w.v] {
                let s = (((b - a) * r.x + (c - a) * r.y).length() - 1.0).max(0.0);
                sum += s;
                most = most.max(s);
            }
        }
        [sum / (2 * self.weave.len()).max(1) as f32, most]
    }

    #[must_use]
    pub fn normals(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; self.at.len()];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| self.at[i as usize]);
            for i in t {
                n[*i as usize] += (b - a).cross(c - a);
            }
        }
        n.iter().map(|n| n.normalize_or(Vec3::Y)).collect()
    }
}

/// How a wearer goes as a whole in one small step: along, and round the
/// upright; round every axis when somebody goes head over heels. Without the turn, layers that touch in the crook of an arm would
/// be left behind by somebody who spins, and the sleeve would come off.
struct Whole {
    middle: [Vec3; 2],
    along: Vec3,
    /// Sine and cosine less one of the turn.
    turn: [f32; 2],
    /// Head over heels: this instead.
    over: Option<Quat>,
}

/// The turn that takes `from` to `to` best, each seen from its middle, for turns of less than half a radian.
fn turned(body: &Body, middle: [Vec3; 2]) -> Vec3 {
    let mut whole = Quat::IDENTITY;
    for _ in 0..3 {
        let (mut m, mut l) = (Mat3::ZERO, Vec3::ZERO);
        for (a, b) in body.from.iter().zip(&body.to) {
            let (a, b) = (whole * (*a - middle[0]), *b - middle[1]);
            l += a.cross(b);
            m += Mat3::from_diagonal(Vec3::splat(a.length_squared())) - Mat3::from_cols(a * a.x, a * a.y, a * a.z);
        }
        if m.determinant().abs() < 1e-9 {
            break;
        }
        whole = (Quat::from_scaled_axis(m.inverse() * l) * whole).normalize();
    }
    whole.to_scaled_axis()
}

impl Whole {
    fn new(body: &Body, steps: usize) -> Self {
        let mean = |p: &[Vec3]| p.iter().sum::<Vec3>() / p.len().max(1) as f32;
        let middle = [mean(&body.from), mean(&body.to)];
        let (mut across, mut same) = (0.0, 0.0);
        for (a, b) in body.from.iter().zip(&body.to) {
            let (a, b) = (*a - middle[0], *b - middle[1]);
            across += a.z * b.x - a.x * b.z;
            same += a.x * b.x + a.z * b.z;
        }
        let turn = if same > 0.0 || across != 0.0 { across.atan2(same) } else { 0.0 } / steps as f32;
        // Whoever bends keeps their clothes hanging; past two radians a second (of 60 pictures) they go along.
        let all = turned(body, middle);
        let tips = all.with_y(0.0).length();
        let over = (tips > 0.033).then(|| Quat::from_scaled_axis((all.with_y(0.0) * ((tips - 0.033) / 0.033).min(1.0) + Vec3::Y * all.y) / steps as f32));
        Self { middle, along: (middle[1] - middle[0]) / steps as f32, turn: [turn.sin(), turn.cos() - 1.0], over }
    }

    /// Where a point that goes with them gets to from `p`, `s` of the way
    /// through the step.
    fn way(&self, p: Vec3, s: f32) -> Vec3 {
        let r = p - self.middle[0].lerp(self.middle[1], s);
        if let Some(q) = self.over {
            return self.along + q * r - r;
        }
        let [sin, cos] = self.turn;
        self.along + Vec3::new(r.x * cos + r.z * sin, 0.0, r.z * cos - r.x * sin)
    }
}

fn blend(q: [Vec3; 3], w: Vec3) -> Vec3 {
    q[0] * w.x + q[1] * w.y + q[2] * w.z
}

fn bounds(p: &[Vec3], more: f32) -> (Vec3, Vec3) {
    let (lo, hi) = p.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    (lo - more, hi + more)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Panel, sew};

    /// A cloth `w` x `h`, its left and right sides open, as one flat sheet.
    fn sheet(w: f32, h: f32, edge: f32) -> Sewn {
        let mut p = Panel::default();
        p.go(true, &[Vec2::new(0.0, 0.0), Vec2::new(w, 0.0), Vec2::new(w, h), Vec2::new(0.0, h)]);
        let mut s = sew(&p, &Panel::default(), edge, 0.0, &|_| 0.0);
        s.edge.iter_mut().for_each(|e| *e = [1.0; 4]);
        s
    }

    #[test]
    fn a_strip_stretches_as_much_as_its_threads_say() {
        // 20 cm wide, 40 cm long, jersey, with 100 g along the bottom.
        let g = sheet(0.2, 0.4, 0.02);
        let mut c = Cloth::new();
        c.wear(&g, &Fabric::JERSEY);
        let low: Vec<usize> = (0..g.at.len()).filter(|i| g.at[*i].y < 1e-4).collect();
        for i in 0..g.at.len() {
            if g.at[i].y > 0.4 - 1e-4 {
                c.light[i] = 0.0;
            }
        }
        for i in &low {
            c.light[*i] = 10.0 * low.len() as f32;
        }
        c.drag = 8.0;
        // One pass over the threads per small step leaves them too soft by a part
        // that goes with the square of the step.
        c.rate = 9600.0;
        for _ in 0..40 {
            c.step(&Body::default(), 1.0 / 60.0);
        }
        let long = -low.iter().map(|i| c.at[*i].y).sum::<f32>() / low.len() as f32;
        let hooke = 0.4 * 0.981 / (0.2 * Fabric::JERSEY.pull[1]);
        assert!((long / hooke - 1.0).abs() < 0.15, "{long} m, Hooke says {hooke} m");
    }

    #[test]
    fn linen_keeps_its_creases_and_new_cloth_hangs_flat() {
        let g = sheet(0.24, 0.24, 0.012);
        let rough = |high: f32| {
            let mut c = Cloth::new();
            c.wear(&g, &Fabric::LINEN);
            for i in 0..g.at.len() {
                if g.at[i].y > 0.24 - 1e-4 {
                    c.light[i] = 0.0;
                }
            }
            c.crumple(&g, 0, high, 1);
            (0..30).for_each(|_| c.step(&Body::default(), 1.0 / 60.0));
            assert_eq!(c.crossings(), 0);
            (c.at.iter().map(|p| p.z * p.z).sum::<f32>() / c.at.len() as f32).sqrt()
        };
        let (flat, creased) = (rough(0.0), rough(0.012));
        assert!(flat < 1e-4 && creased > 5e-4, "{flat} {creased}");
    }

    #[test]
    fn skin_stays_under_the_cloth() {
        let g = sheet(0.2, 0.2, 0.02);
        let mut c = Cloth::new();
        c.wear(&g, &Fabric::SATIN);
        // a little in front of the cloth, well behind it, and beside it
        let mut skin = [Vec3::new(0.1, -0.1, 0.003), Vec3::new(0.1, -0.1, -0.012), Vec3::new(0.21, -0.1, 0.003)];
        for p in &mut skin {
            p.y = g.at.iter().map(|q| q.y).sum::<f32>() / g.at.len() as f32;
        }
        let was = skin;
        c.tuck(&mut skin, &[Vec3::Z; 3], 0.002);
        assert!((skin[0].z + 0.002).abs() < 1e-5, "{}", skin[0]);
        assert_eq!(skin[1..], was[1..]);
    }

    #[test]
    fn a_wearer_goes_and_turns_as_a_whole() {
        let from = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.5), Vec3::new(0.2, 1.0, -0.5)];
        let (turn, go) = (bevy_math::Quat::from_rotation_y(0.1), Vec3::new(0.3, 0.0, 0.1));
        let to: Vec<Vec3> = from.iter().map(|p| turn * *p + go).collect();
        let body = Body { from: from.clone(), to: to.clone(), tris: vec![] };
        let whole = Whole::new(&body, 20);
        for (mut p, end) in from.into_iter().zip(to) {
            for k in 0..20 {
                p += whole.way(p, k as f32 / 20.0);
            }
            assert!(p.distance(end) < 1e-3, "{p} instead of {end}");
        }
    }

    #[test]
    fn clothes_go_head_over_heels_with_their_wearer() {
        let from = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.5), Vec3::new(0.2, 1.0, -0.5)];
        let (turn, go) = (Quat::from_rotation_x(0.16) * Quat::from_rotation_y(0.05), Vec3::new(0.1, -0.1, 0.2));
        let to: Vec<Vec3> = from.iter().map(|p| turn * *p + go).collect();
        let body = Body { from: from.clone(), to: to.clone(), tris: vec![] };
        let whole = Whole::new(&body, 20);
        for (mut p, end) in from.into_iter().zip(to) {
            for k in 0..20 {
                p += whole.way(p, k as f32 / 20.0);
            }
            assert!(p.distance(end) < 2e-2, "{p} instead of {end}");
        }
    }

    #[test]
    fn cloth_in_a_heap_does_not_pass_through_itself() {
        // A long ribbon falls on its end and folds up in layers.
        let mut g = sheet(0.10, 0.5, 0.012);
        for p in &mut g.at {
            *p = Vec3::new(p.x, p.y + 0.02, 0.004 * (p.y * 30.0).sin());
        }
        let mut c = Cloth::new();
        c.wear(&g, &Fabric::SATIN);
        let at = vec![Vec3::new(-1.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(1.0, 0.0, -1.0)];
        let floor = Body { from: at.clone(), to: at, tris: vec![[0, 1, 2], [0, 2, 3]] };
        for k in 0..60 {
            c.step(&floor, 1.0 / 60.0);
            if k % 6 == 0 {
                assert_eq!(c.crossings(), 0, "frame {k}");
            }
        }
        let top = c.at.iter().map(|p| p.y).fold(0.0, f32::max);
        assert!(top < 0.12 && c.at.iter().all(|p| p.y > -0.001), "lies {top} m high");
        let upper = c.at.iter().filter(|p| p.y > 0.0026).count();
        assert!(upper > c.at.len() / 8, "only {upper} of {} points lie on others", c.at.len());
    }
}
