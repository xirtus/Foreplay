// SPDX-License-Identifier: MPL-2.0
//! A small path tracer on the processor, for judging a vehicle by eye.
//!
//! Games draw the same triangles with the engine's own renderer. This one exists so that a body's
//! curves, gaps and folds can be looked at under real light on a machine with no graphics card.

use bevy_math::{Vec2, Vec3};
use matsynth::cloth::{self, Cloth};
use matsynth::hide::{self, HIDES};
use matsynth::pile::{self, PILES, Pile};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

/// What covers a part, close up: worked out in the space of the part as it was made, so that it
/// stays put when the part folds. [`Scene::rest`] holds that shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cover {
    #[default]
    Bare,
    /// Grained leather.
    Leather,
    /// Coarse woven seat cloth.
    Hopsack,
    /// Cloth of a folding roof.
    Canvas,
    /// Cut pile on the floor.
    Carpet,
    /// Pressed glass: upright ribs on its inner face, each a small lens that spreads the beam.
    Flutes,
    /// Rows of small round cushions on the inner face of a coloured lamp cover.
    Pillows,
    /// Clear coloured plastic with corners of cubes moulded in its back, which throw light home.
    Prisms,
}

/// How a surface looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub base: Vec3,
    pub metal: f32,
    pub rough: f32,
    /// Clear lacquer over the base, 0..1.
    pub coat: f32,
    pub coat_rough: f32,
    /// Metal flake in the paint: how far the sparkle leans, 0 for none.
    pub flake: f32,
    /// Share of light let straight through (thin glass and lamp covers).
    pub clear: f32,
    pub glow: Vec3,
    /// Fine unevenness of the surface normal and its size in metres.
    pub bump: f32,
    pub bump_size: f32,
    /// Brushed lengthways: how far the fine scratches tip the light across them.
    pub brush: f32,
    /// Broken but held together: size of the splinters in metres, 0 for whole glass.
    pub craze: f32,
    /// Road dust: 0 clean, 1 caked near the ground.
    pub dust: f32,
    pub cover: Cover,
    /// Woven cloth under the lacquer: width of a tow in metres, 0 for none.
    pub weave: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            base: Vec3::splat(0.5),
            metal: 0.0,
            rough: 0.5,
            coat: 0.0,
            coat_rough: 0.03,
            flake: 0.0,
            clear: 0.0,
            glow: Vec3::ZERO,
            bump: 0.0,
            bump_size: 0.01,
            brush: 0.0,
            craze: 0.0,
            dust: 0.0,
            cover: Cover::Bare,
            weave: 0.0,
        }
    }
}

/// Triangles with a normal at each corner and a look each.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub tris: Vec<[Vec3; 3]>,
    pub normals: Vec<[Vec3; 3]>,
    pub look: Vec<u16>,
    pub looks: Vec<Look>,
    /// The triangles as the parts were made, for their covers; empty when nothing has moved.
    pub rest: Vec<[Vec3; 3]>,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    lo: Vec3,
    /// First triangle of a leaf, or the right child (the left one is next in line).
    at: u32,
    hi: Vec3,
    /// Triangles in a leaf; 0 for a branch.
    n: u16,
    axis: u16,
}

/// Boxes around boxes around triangles.
#[derive(Debug)]
pub struct Bvh {
    nodes: Vec<Node>,
    /// Corner and two edges, in leaf order.
    tri: Vec<[Vec3; 3]>,
    id: Vec<u32>,
}

/// Where a ray met the scene.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub tri: u32,
    pub u: f32,
    pub v: f32,
}

impl Bvh {
    #[must_use]
    pub fn new(tris: &[[Vec3; 3]]) -> Self {
        let boxes: Vec<(Vec3, Vec3, Vec3)> = tris
            .par_iter()
            .map(|t| {
                let (lo, hi) = (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]));
                (lo, hi, (lo + hi) * 0.5)
            })
            .collect();
        let mut id: Vec<u32> = (0..tris.len() as u32).collect();
        let nodes = Self::build(&boxes, &mut id, 0);
        let tri = id
            .iter()
            .map(|&i| {
                let t = tris[i as usize];
                [t[0], t[1] - t[0], t[2] - t[0]]
            })
            .collect();
        Self { nodes, tri, id }
    }

    fn build(boxes: &[(Vec3, Vec3, Vec3)], id: &mut [u32], first: u32) -> Vec<Node> {
        let (mut lo, mut hi, mut cl, mut ch) = (Vec3::MAX, Vec3::MIN, Vec3::MAX, Vec3::MIN);
        for &i in id.iter() {
            let b = &boxes[i as usize];
            lo = lo.min(b.0);
            hi = hi.max(b.1);
            cl = cl.min(b.2);
            ch = ch.max(b.2);
        }
        let leaf = |n: usize| vec![Node { lo, at: first, hi, n: n as u16, axis: 0 }];
        if id.len() <= 3 {
            return leaf(id.len());
        }
        const BINS: usize = 16;
        let area = |lo: Vec3, hi: Vec3| {
            let d = (hi - lo).max(Vec3::ZERO);
            d.x * d.y + d.y * d.z + d.z * d.x
        };
        let (mut best, mut cut) = (f32::INFINITY, None);
        for ax in 0..3 {
            let w = ch[ax] - cl[ax];
            if w < 1e-9 {
                continue;
            }
            let k = BINS as f32 * 0.9999 / w;
            let mut bin = [(Vec3::MAX, Vec3::MIN, 0u32); BINS];
            for &i in id.iter() {
                let b = &boxes[i as usize];
                let s = &mut bin[(((b.2[ax] - cl[ax]) * k) as usize).min(BINS - 1)];
                *s = (s.0.min(b.0), s.1.max(b.1), s.2 + 1);
            }
            let mut right = [0.0; BINS];
            let mut acc = (Vec3::MAX, Vec3::MIN, 0u32);
            for j in (1..BINS).rev() {
                acc = (acc.0.min(bin[j].0), acc.1.max(bin[j].1), acc.2 + bin[j].2);
                right[j] = if acc.2 == 0 { 0.0 } else { area(acc.0, acc.1) * acc.2 as f32 };
            }
            acc = (Vec3::MAX, Vec3::MIN, 0);
            for j in 0..BINS - 1 {
                acc = (acc.0.min(bin[j].0), acc.1.max(bin[j].1), acc.2 + bin[j].2);
                if acc.2 == 0 || acc.2 as usize == id.len() {
                    continue;
                }
                let c = area(acc.0, acc.1) * acc.2 as f32 + right[j + 1];
                if c < best {
                    best = c;
                    cut = Some((ax, k, j));
                }
            }
        }
        let (ax, mid) = if let Some((ax, k, j)) = cut {
            let mut m = 0;
            for i in 0..id.len() {
                if ((boxes[id[i] as usize].2[ax] - cl[ax]) * k) as usize <= j {
                    id.swap(i, m);
                    m += 1;
                }
            }
            (ax, m)
        } else {
            (0, id.len() / 2)
        };
        let big = id.len() > 20_000;
        let (l, r) = id.split_at_mut(mid);
        let rf = first + mid as u32;
        let (l, r) = if big {
            rayon::join(|| Self::build(boxes, l, first), || Self::build(boxes, r, rf))
        } else {
            (Self::build(boxes, l, first), Self::build(boxes, r, rf))
        };
        let shift = |v: Vec<Node>, by: u32| {
            v.into_iter().map(move |mut n| {
                if n.n == 0 {
                    n.at += by;
                }
                n
            })
        };
        let at = 1 + l.len() as u32;
        let mut out = Vec::with_capacity(1 + l.len() + r.len());
        out.push(Node { lo, at, hi, n: 0, axis: ax as u16 });
        out.extend(shift(l, 1));
        out.extend(shift(r, at));
        out
    }

    /// Nearest hit between `near` and `far` (or any hit, when `any`).
    #[must_use]
    pub fn hit(&self, o: Vec3, d: Vec3, near: f32, far: f32, any: bool) -> Option<Hit> {
        let inv = d.recip();
        let mut stack = [0u32; 96];
        let (mut sp, mut at) = (0usize, 0u32);
        let mut best = Hit { t: far, tri: u32::MAX, u: 0.0, v: 0.0 };
        loop {
            let n = &self.nodes[at as usize];
            let a = (n.lo - o) * inv;
            let b = (n.hi - o) * inv;
            let t0 = a.min(b).max_element().max(near);
            let t1 = a.max(b).min_element().min(best.t);
            if t0 <= t1 {
                if n.n == 0 {
                    let (first, second) = if d[n.axis as usize] >= 0.0 { (at + 1, n.at) } else { (n.at, at + 1) };
                    stack[sp] = second;
                    sp += 1;
                    at = first;
                    continue;
                }
                for k in n.at as usize..n.at as usize + n.n as usize {
                    let [p, e1, e2] = self.tri[k];
                    let q = d.cross(e2);
                    let det = e1.dot(q);
                    if det.abs() < 1e-14 {
                        continue;
                    }
                    let f = 1.0 / det;
                    let s = o - p;
                    let u = f * s.dot(q);
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let r = s.cross(e1);
                    let v = f * d.dot(r);
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = f * e2.dot(r);
                    if t > near && t < best.t {
                        best = Hit { t, tri: self.id[k], u, v };
                        if any {
                            return Some(best);
                        }
                    }
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            at = stack[sp];
        }
        (best.tri != u32::MAX).then_some(best)
    }
}

/// Light from all around, with bright spots found first.
#[derive(Debug)]
pub struct Sky {
    w: usize,
    h: usize,
    px: Vec<Vec3>,
    /// Running share of light by row, then along each row.
    rows: Vec<f32>,
    cols: Vec<f32>,
    total: f32,
    turn: f32,
}

impl Sky {
    /// From an equirectangular picture, turned by `turn` radians and scaled by `gain`.
    #[must_use]
    pub fn new(w: usize, h: usize, mut px: Vec<Vec3>, turn: f32, gain: f32) -> Self {
        for p in &mut px {
            *p *= gain;
        }
        let mut cols = vec![0.0; w * h];
        let mut rows = vec![0.0; h];
        let mut total = 0.0;
        for y in 0..h {
            let s = (PI * (y as f32 + 0.5) / h as f32).sin();
            let mut acc = 0.0;
            for x in 0..w {
                acc += px[y * w + x].element_sum() * s;
                cols[y * w + x] = acc;
            }
            total += acc;
            rows[y] = total;
        }
        Self { w, h, px, rows, cols, total, turn }
    }

    fn texel(&self, d: Vec3) -> (usize, usize) {
        let u = ((d.z.atan2(d.x) + self.turn) / TAU).rem_euclid(1.0);
        let v = d.y.clamp(-1.0, 1.0).acos() / PI;
        (((u * self.w as f32) as usize).min(self.w - 1), ((v * self.h as f32) as usize).min(self.h - 1))
    }

    fn seen(&self, d: Vec3) -> Vec3 {
        let u = ((d.z.atan2(d.x) + self.turn) / TAU).rem_euclid(1.0) * self.w as f32 - 0.5;
        let v = (d.y.clamp(-1.0, 1.0).acos() / PI * self.h as f32 - 0.5).clamp(0.0, self.h as f32 - 1.001);
        let (x, y) = (u.floor(), v.floor());
        let (fx, fy) = (u - x, v - y);
        let at = |i: i64, j: usize| self.px[j.min(self.h - 1) * self.w + i.rem_euclid(self.w as i64) as usize];
        let (x, y) = (x as i64, y as usize);
        at(x, y).lerp(at(x + 1, y), fx).lerp(at(x, y + 1).lerp(at(x + 1, y + 1), fx), fy)
    }

    /// Chance per steradian of [`Self::pick`] choosing this way.
    fn chance(&self, d: Vec3) -> f32 {
        let (x, y) = self.texel(d);
        self.px[y * self.w + x].element_sum() / self.total * (self.w * self.h) as f32 / (TAU * PI)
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

struct Rng(u64);

impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let x = (((self.0 >> 18) ^ self.0) >> 27) as u32;
        let x = x.rotate_right((self.0 >> 59) as u32);
        (x >> 8) as f32 / 16_777_216.0
    }
    fn v(&mut self) -> Vec2 {
        Vec2::new(self.f(), self.f())
    }
}

fn hash3(p: Vec3) -> f32 {
    let q = p.floor().as_ivec3();
    let mut h = (q.x as u32).wrapping_mul(0x8da6_b343)
        ^ (q.y as u32).wrapping_mul(0xd816_3841)
        ^ (q.z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

/// Smooth noise, 0..1.
#[must_use]
pub fn noise(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let w = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let c = |x: f32, y: f32, z: f32| hash3(i + Vec3::new(x, y, z));
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    l(
        l(l(c(0., 0., 0.), c(1., 0., 0.), w.x), l(c(0., 1., 0.), c(1., 1., 0.), w.x), w.y),
        l(l(c(0., 0., 1.), c(1., 0., 1.), w.x), l(c(0., 1., 1.), c(1., 1., 1.), w.x), w.y),
        w.z,
    )
}

/// Whether a point lies on the crack between two splinters.
fn crack(p: Vec3) -> bool {
    // long cracks wander through a finer web
    let line = |p: Vec3, wide: f32| {
        let i = p.floor();
        let (mut a, mut b) = (f32::MAX, f32::MAX);
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let c = i + Vec3::new(x as f32, y as f32, z as f32);
                    let d = (c + Vec3::new(hash3(c), hash3(c + 31.0), hash3(c + 57.0))).distance(p);
                    if d < a {
                        (a, b) = (d, a);
                    } else {
                        b = b.min(d);
                    }
                }
            }
        }
        b - a < wide
    };
    line(p, 0.07) || line(p * 0.27, 0.016)
}

fn frame(n: Vec3) -> (Vec3, Vec3) {
    let t = if n.x.abs() > 0.5 { Vec3::Y } else { Vec3::X }.cross(n).normalize();
    (t, n.cross(t))
}

fn ggx_d(nh: f32, a: f32) -> f32 {
    let k = nh * nh * (a * a - 1.0) + 1.0;
    a * a / (PI * k * k)
}

fn smith(nv: f32, nl: f32, a: f32) -> f32 {
    let g = |x: f32| x * (1.0 - a) + a;
    // half-angle form, already divided by 4 nv nl
    0.5 / (nl * g(nv) + nv * g(nl)).max(1e-6)
}

fn fresnel(f0: Vec3, c: f32) -> Vec3 {
    f0 + (Vec3::ONE - f0) * (1.0 - c).clamp(0.0, 1.0).powi(5)
}

/// Where the picture is taken from.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub look_at: Vec3,
    /// Upright field of view in degrees.
    pub fov: f32,
    /// Lens opening radius in metres; 0 keeps everything sharp.
    pub lens: f32,
}

impl Camera {
    /// Ahead, right, up, and the half height of the view one metre away.
    fn axes(&self) -> (Vec3, Vec3, Vec3, f32) {
        let f = (self.look_at - self.eye).normalize();
        let right = f.cross(Vec3::Y).normalize();
        (f, right, right.cross(f), (self.fov.to_radians() * 0.5).tan())
    }
}

/// Everything a picture needs.
#[derive(Debug)]
pub struct Studio<'a> {
    pub scene: &'a Scene,
    pub bvh: &'a Bvh,
    pub sky: &'a Sky,
    /// Look of the endless ground at height 0; none leaves the car in the air.
    pub ground: Option<Look>,
    pub exposure: f32,
}

struct Surface {
    p: Vec3,
    n: Vec3,
    face: Vec3,
    look: Look,
    /// The far side of a clear cover, where it is ribbed or moulded.
    inner: Vec3,
    /// Standing fibres and the way they point.
    pile: Option<(Pile, Vec3)>,
}

/// Width of a pixel a metre away, about: what is finer is left to the average.
const PIXEL: f32 = 0.0007;

impl Studio<'_> {
    fn meet(&self, o: Vec3, d: Vec3) -> Option<Surface> {
        let mut far = 1e4;
        let mut floor = None;
        if let Some(g) = self.ground
            && d.y < 0.0
            && o.y > 0.0
        {
            far = -o.y / d.y;
            floor = Some(g);
        }
        if let Some(h) = self.bvh.hit(o, d, 1e-4, far, false) {
            let i = h.tri as usize;
            let t = self.scene.tris[i];
            let ns = self.scene.normals[i];
            let mut face = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or(Vec3::Y);
            let mut n = (ns[0] * (1.0 - h.u - h.v) + ns[1] * h.u + ns[2] * h.v).normalize_or(face);
            if face.dot(d) > 0.0 {
                face = -face;
            }
            if n.dot(face) < 0.0 {
                n = -n;
            }
            let p = o + d * h.t;
            let mut s = self.dress(p, d, n, face, self.scene.looks[self.scene.look[i] as usize]);
            if s.look.cover != Cover::Bare {
                let r = self.scene.rest.get(i).copied().unwrap_or(t);
                Self::covered(&mut s, t, r, r[0] + (r[1] - r[0]) * h.u + (r[2] - r[0]) * h.v, h.t * PIXEL);
            }
            return Some(s);
        }
        floor.map(|g| {
            let p = o + d * far;
            let q = p * 1.0;
            let mut look = g;
            // aggregate, wear and old oil
            let speck = noise(q * 210.0) * 0.6 + noise(q * 95.0) * 0.4;
            let broad = noise(q * 0.7) * 0.6 + noise(q * 3.1) * 0.4;
            look.base *= (0.45 + speck * 1.1) * (0.8 + broad * 0.4);
            look.rough = (look.rough + (broad - 0.5) * 0.2).clamp(0.2, 1.0);
            self.dress(p, d, Vec3::Y, Vec3::Y, look)
        })
    }

    fn dress(&self, p: Vec3, d: Vec3, mut n: Vec3, face: Vec3, mut look: Look) -> Surface {
        if look.bump > 0.0 {
            let q = p / look.bump_size;
            let e = 0.35;
            let c = noise(q);
            let g = Vec3::new(noise(q + Vec3::X * e) - c, noise(q + Vec3::Y * e) - c, noise(q + Vec3::Z * e) - c) / e;
            n = (n - (g - n * g.dot(n)) * look.bump).normalize_or(n);
        }
        if look.weave > 0.0 {
            // two over, two under: each tow shines along its own way
            let a = n.abs();
            let q = if a.x >= a.y && a.x >= a.z { Vec2::new(p.z, p.y) } else if a.y >= a.z { Vec2::new(p.x, p.z) } else { Vec2::new(p.x, p.y) } / look.weave;
            let over = (q.x.floor() + q.y.floor()).rem_euclid(4.0) < 2.0;
            let along = if a.x >= a.y && a.x >= a.z { [Vec3::Z, Vec3::Y] } else if a.y >= a.z { [Vec3::X, Vec3::Z] } else { [Vec3::X, Vec3::Y] };
            let (t, side) = if over { (along[1], q.x.rem_euclid(1.0) - 0.5) } else { (along[0], q.y.rem_euclid(1.0) - 0.5) };
            let lit = n.cross(t).normalize_or_zero().dot(d).abs();
            look.base *= (0.45 + 2.6 * (1.0 - lit).powi(3)) * (1.0 - 1.6 * side * side);
        }
        if look.brush > 0.0 {
            // scratches run along the car, on its ends across it
            let along = (Vec3::Z - n * n.z).try_normalize().filter(|_| n.z.abs() < 0.86).unwrap_or_else(|| (Vec3::X - n * n.x).normalize_or(Vec3::Y));
            let over = n.cross(along);
            let scratch = |wide: f32, long: f32| hash3(Vec3::new((p.dot(over) / wide).floor(), (p.dot(along) / long + hash3(Vec3::splat((p.dot(over) / wide).floor())) * 9.0).floor(), long)) - 0.5;
            let (fine, broad) = (scratch(0.00025, 0.03) + scratch(0.0004, 0.011), scratch(0.0021, 0.17));
            n = (n + over * ((fine * 1.6 + broad * 0.35) * look.brush)).normalize_or(n);
            look.base *= 1.0 + 0.10 * fine + 0.05 * broad;
        }
        if look.dust > 0.0 {
            let low = (1.0 - p.y / 0.8).clamp(0.0, 1.0);
            let d = (look.dust * (0.25 + low + n.y.max(0.0) * 0.4) * (0.4 + noise(p * 14.0) * 0.5 + noise(p * 90.0) * 0.4)).clamp(0.0, 0.92);
            look.base = look.base.lerp(Vec3::new(0.30, 0.25, 0.19), d * 0.6);
            look.metal *= 1.0 - d;
            look.rough += (0.95 - look.rough) * d;
            look.coat *= 1.0 - d;
        }
        Surface { p, n, face, look, inner: n, pile: None }
    }

    /// Lay the cover of a part over it. `now` is the triangle as it is, `made` as it was made, `q` the
    /// place on that, `px` the width of a pixel.
    fn covered(s: &mut Surface, now: [Vec3; 3], made: [Vec3; 3], q: Vec3, px: f32) {
        let (a, b) = (now[1] - now[0], now[2] - now[0]);
        let (ra, rb) = (made[1] - made[0], made[2] - made[0]);
        let facing = ra.cross(rb).normalize_or(Vec3::Y);
        let flip = if a.cross(b).dot(s.n) < 0.0 { -1.0 } else { 1.0 };
        // a step over the part as it is, taken on the part as it was made
        let (aa, ab, bb) = (a.dot(a), a.dot(b), b.dot(b));
        let det = (aa * bb - ab * ab).max(1e-20);
        let back = |w: Vec3| { let (x, y) = (w.dot(a), w.dot(b)); (ra * (bb * x - ab * y) + rb * (aa * y - ab * x)) / det };
        let (t, u) = frame(s.n);
        // threads run along the two axes the part lies in
        let f = facing.abs();
        let flat = |q: Vec3| if f.y >= f.x && f.y >= f.z { [q.x, q.z] } else if f.z >= f.x { [q.x, q.y] } else { [q.z, q.y] };
        let base = s.look.base;
        let e = (px * 0.6).max(0.00006);
        let bump = |s: &mut Surface, high: &dyn Fn(Vec3) -> f32| {
            let c = high(q);
            let g = t * (high(q + back(t) * e) - c) + u * (high(q + back(u) * e) - c);
            s.n = (s.n - g / e).normalize_or(s.n);
        };
        // a slope given on the part as it was made, laid on the part as it is
        let tip = |s: &Surface, x: f32, y: f32| {
            let g = if f.y >= f.x && f.y >= f.z { Vec3::new(x, 0.0, y) } else if f.z >= f.x { Vec3::new(x, y, 0.0) } else { Vec3::new(0.0, y, x) };
            (s.n - t * g.dot(back(t)) - u * g.dot(back(u))).normalize_or(s.n)
        };
        let cell = |x: f32, pitch: f32| (x / pitch).rem_euclid(1.0) * 2.0 - 1.0;
        match s.look.cover {
            Cover::Bare => {}
            Cover::Flutes => s.inner = tip(s, 0.62 * cell(flat(q)[0], 0.0085), 0.0),
            Cover::Pillows => {
                let [x, y] = flat(q);
                s.inner = tip(s, 0.50 * cell(x, 0.0055), 0.50 * cell(y, 0.0055));
            }
            Cover::Prisms => {
                // three faces to a corner, corners in staggered rows
                let [x, y] = flat(q);
                let row = (y / 0.0024).floor();
                let (x, y) = (cell(x + 0.0014 * (row.rem_euclid(2.0)), 0.0028), cell(y, 0.0024));
                let (gx, gy) = if y < -0.5 * x.abs() { (0.0, -0.70) } else { (0.61 * x.signum(), 0.35) };
                s.inner = tip(s, gx, gy);
            }
            Cover::Leather => {
                let at = |q: Vec3| hide::skin(&HIDES[0].1, q.to_array(), 3, px, 0.15);
                let k = at(q);
                s.look.base *= k.tone;
                s.look.rough = k.rough;
                bump(s, &|q| at(q).height + crate::plush::creases(q, facing, px));
            }
            Cover::Hopsack | Cover::Canvas => {
                let kind = cloth::CLOTHS[if s.look.cover == Cover::Hopsack { 8 } else { 4 }].1;
                let two = if s.look.cover == Cover::Hopsack { [0.55, 1.45] } else { [1.0, 1.0] };
                let c = Cloth { dye: [(base * two[0]).to_array(), (base * two[1]).to_array(), (base * 1.8 + 0.02).to_array()], ..kind };
                let at = |q: Vec3| cloth::look(&c, &cloth::Spot { uv: flat(q), px, seed: 3, ..Default::default() });
                let k = at(q);
                s.look.base = Vec3::from(k.albedo) * k.open;
                s.look.rough = k.rough;
                bump(s, &|q| at(q).height);
            }
            Cover::Carpet => {
                let c = PILES[2].1;
                let k = pile::stand(&c, q.to_array(), (facing * flip).to_array(), [0.0, 0.0, -1.0], 3, px);
                s.look.base *= k.tone;
                // the lie of the pile turns with the part
                let w = Vec3::from(k.way);
                let (rt, ru) = (back(t).normalize_or(t), back(u).normalize_or(u));
                s.pile = Some((c, (t * w.dot(rt) + u * w.dot(ru) + s.n * w.dot(facing * flip)).normalize_or(s.n)));
            }
        }
    }

    /// Reflected share towards `l`, times the cosine, and the chance of [`Self::bounce`] going there.
    fn shade(s: &Surface, v: Vec3, l: Vec3) -> (Vec3, f32) {
        let k = &s.look;
        let (nl, nv) = (s.n.dot(l), s.n.dot(v).max(1e-3));
        if nl <= 0.0 || s.face.dot(l) <= 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        if let Some((c, way)) = &s.pile {
            let (pc, ps) = Self::lobes(k, nv);
            let h = (v + l).normalize_or(s.n);
            let half = s.n.dot(h).max(0.0) / (4.0 * v.dot(h).max(0.0)).max(1e-4);
            let gloss = (pc + ps) * ggx_d(s.n.dot(h).max(0.0), (k.rough * k.rough).max(0.002)) * half;
            return (Vec3::from(pile::glance(c, k.base.to_array(), way.to_array(), s.n.to_array(), v.to_array(), l.to_array())), (1.0 - pc - ps) * nl / PI + gloss);
        }
        let h = (v + l).normalize_or(s.n);
        let (nh, vh) = (s.n.dot(h).max(0.0), v.dot(h).max(0.0));
        let a = (k.rough * k.rough).max(0.002);
        let ac = (k.coat_rough * k.coat_rough).max(0.0004);
        let f0 = Vec3::splat(0.04).lerp(k.base, k.metal);
        let (d, dc) = (ggx_d(nh, a), ggx_d(nh, ac));
        let f = fresnel(f0, vh);
        let fc = k.coat * fresnel(Vec3::splat(0.04), vh).x;
        let under = 1.0 - k.coat * fresnel(Vec3::splat(0.04), nv).x;
        let diff = k.base * (1.0 - k.metal) / PI * (Vec3::ONE - f);
        let out = (diff + f * d * smith(nv, nl, a)) * under + Vec3::splat(fc * dc * smith(nv, nl, ac));
        let (pc, ps) = Self::lobes(k, nv);
        let pd = 1.0 - pc - ps;
        let half = nh / (4.0 * vh).max(1e-4);
        (out * nl, pd * nl / PI + ps * d * half + pc * dc * half)
    }

    /// Chance of following the lacquer and the base gloss; the rest scatters.
    fn lobes(k: &Look, nv: f32) -> (f32, f32) {
        let c = k.coat * fresnel(Vec3::splat(0.04), nv).x;
        let f = fresnel(Vec3::splat(0.04).lerp(k.base, k.metal), nv).max_element();
        let d = (1.0 - k.metal) * k.base.max_element();
        let sum = (c + f + d).max(1e-4);
        ((c / sum).max(k.coat * 0.15), (f / sum * (1.0 - k.coat * 0.15)).max(0.05))
    }

    fn bounce(s: &Surface, v: Vec3, r: &mut Rng) -> Vec3 {
        let (pc, ps) = Self::lobes(&s.look, s.n.dot(v).max(1e-3));
        let x = r.f();
        let u = r.v();
        let (t, b) = frame(s.n);
        if x < pc + ps {
            let a = if x < pc { (s.look.coat_rough * s.look.coat_rough).max(0.0004) } else { (s.look.rough * s.look.rough).max(0.002) };
            let c = ((1.0 - u.x) / (1.0 + (a * a - 1.0) * u.x)).sqrt();
            let q = (1.0 - c * c).max(0.0).sqrt();
            let h = t * (q * (TAU * u.y).cos()) + b * (q * (TAU * u.y).sin()) + s.n * c;
            h * (2.0 * v.dot(h)) - v
        } else {
            let q = u.x.sqrt();
            t * (q * (TAU * u.y).cos()) + b * (q * (TAU * u.y).sin()) + s.n * (1.0 - u.x).sqrt()
        }
    }

    /// Light left after passing the thin glass between a point and the sky.
    fn open(&self, mut p: Vec3, d: Vec3) -> Vec3 {
        let mut left = Vec3::ONE;
        for _ in 0..12 {
            let Some(h) = self.bvh.hit(p, d, 2e-4, 1e4, false) else { return left };
            let k = &self.scene.looks[self.scene.look[h.tri as usize] as usize];
            if k.clear < 0.05 {
                return Vec3::ZERO;
            }
            left *= k.clear * k.base;
            p += d * h.t;
        }
        Vec3::ZERO
    }

    fn ray(&self, mut o: Vec3, mut d: Vec3, r: &mut Rng) -> Vec3 {
        let (mut light, mut carry) = (Vec3::ZERO, Vec3::ONE);
        let mut chance = f32::INFINITY;
        let mut turns = 0;
        for _ in 0..24 {
            let Some(mut s) = self.meet(o, d) else {
                let e = self.sky.seen(d);
                let w = if chance.is_finite() { chance / (chance + self.sky.chance(d)) } else { 1.0 };
                light += carry * e * w;
                break;
            };
            let v = -d;
            light += carry * s.look.glow;
            if s.look.craze > 0.0 && crack(s.p / s.look.craze) {
                s.look = Look { base: Vec3::splat(0.75), rough: 0.35, ..Look::default() };
            }
            if s.look.clear > 0.0 {
                // thin sheet: a mirror share, the rest goes through or meets the tint
                let f = 0.04 + 0.96 * (1.0 - s.n.dot(v).abs()).powi(5);
                let f = 2.0 * f / (1.0 + f);
                let x = r.f();
                if x < f {
                    o = s.p;
                    d = (d - s.n * (2.0 * d.dot(s.n))).normalize();
                    if d.dot(s.face) <= 0.0 {
                        d = (d - s.face * (2.0 * d.dot(s.face))).normalize();
                    }
                    chance = f32::INFINITY;
                    continue;
                }
                if x < f + (1.0 - f) * s.look.clear {
                    carry *= s.look.base;
                    o = s.p;
                    if s.inner != s.n {
                        // a thin prism tips the ray by half its own slope
                        let bent = (d + (s.n - s.inner) * 0.5).normalize_or(d);
                        if bent.dot(s.face) < 0.0 {
                            d = bent;
                            chance = f32::INFINITY;
                        }
                    }
                    continue;
                }
                s.look.clear = 0.0;
            } else if s.look.cover == Cover::Prisms {
                // the smooth front throws back a little; the rest meets the facets behind, in colour
                let f = 0.04 + 0.96 * (1.0 - s.n.dot(v).abs()).powi(5);
                if r.f() < f {
                    o = s.p + s.face * 2e-4;
                    d = (d - s.n * (2.0 * d.dot(s.n))).normalize();
                    if d.dot(s.face) <= 0.0 {
                        d = (d - s.face * (2.0 * d.dot(s.face))).normalize();
                    }
                    chance = f32::INFINITY;
                    continue;
                }
                s.n = if s.inner.dot(v) > 0.05 { s.inner } else { s.n };
            }
            if s.look.flake > 0.0 {
                let q = (s.p / 0.0009).floor();
                let j = Vec3::new(hash3(q), hash3(q + 17.0), hash3(q + 43.0)) - 0.5;
                let k = s.look;
                // the lean only matters to the base coat; blend a little into its roughness
                s.look.base *= 1.0 + (j.x + j.y) * k.flake;
            }
            turns += 1;
            if turns > 6 {
                break;
            }
            let l = self.sky.pick(r.v(), r.v());
            let (f, p) = Self::shade(&s, v, l);
            if f != Vec3::ZERO {
                let q = self.sky.chance(l);
                let left = if q > 0.0 { self.open(s.p + s.face * 2e-4, l) } else { Vec3::ZERO };
                if left != Vec3::ZERO {
                    let add = carry * f * self.sky.seen(l) * (left / (q + p));
                    light += if turns > 1 { add.min(Vec3::splat(8.0)) } else { add };
                }
            }
            let l = Self::bounce(&s, v, r);
            let (f, p) = Self::shade(&s, v, l);
            if p <= 0.0 {
                break;
            }
            carry *= f / p;
            chance = p;
            o = s.p + s.face * 2e-4;
            d = l;
            if turns > 2 {
                let q = carry.max_element().min(0.95);
                if r.f() > q {
                    break;
                }
                carry /= q;
            }
        }
        light
    }

    /// Take the picture: linear colour, `w` x `h`, row by row from the top.
    /// [`shoot`](Self::shoot) with few samples, then cleaned: what is grain and what is picture is
    /// told apart by shooting twice and by the shapes in view.
    #[must_use]
    pub fn shoot_clean(&self, cam: &Camera, w: usize, h: usize, samples: u32) -> Vec<Vec3> {
        let half = (samples / 2).max(1);
        let a = self.shoot_seeded(cam, w, h, half, 0x51);
        let b = self.shoot_seeded(cam, w, h, half, 0xa3);
        let (f, right, up, k) = cam.axes();
        let view: Vec<(Vec3, Vec3, f32)> = (0..w * h).into_par_iter().map(|i| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let d = (f + right * ((2.0 * x / w as f32 - 1.0) * k * w as f32 / h as f32) + up * ((1.0 - 2.0 * y / h as f32) * k)).normalize();
            self.meet(cam.eye, d).map_or((Vec3::ZERO, Vec3::ZERO, 1e4), |s| (s.n, s.look.base, s.p.distance(cam.eye)))
        }).collect();
        // work on a scale where grain is even: bright pixels are grainier
        let flat = |c: Vec3| c / (Vec3::ONE + c);
        let mut px: Vec<Vec3> = a.iter().zip(&b).map(|(a, b)| flat((*a + *b) * 0.5)).collect();
        let raw: Vec<f32> = a.iter().zip(&b).map(|(a, b)| (flat(*a) - flat(*b)).length_squared() * 0.25).collect();
        let near = |i: usize, dx: i32, dy: i32| {
            let (x, y) = ((i % w) as i32 + dx, (i / w) as i32 + dy);
            (x >= 0 && y >= 0 && x < w as i32 && y < h as i32).then(|| y as usize * w + x as usize)
        };
        let mut grain: Vec<f32> = (0..w * h).into_par_iter().map(|i| {
            let (mut s, mut n) = (0.0, 0.0);
            for y in -3..=3 {
                for x in -3..=3 {
                    if let Some(j) = near(i, x, y) {
                        s += raw[j];
                        n += 1.0;
                    }
                }
            }
            s / n
        }).collect();
        // lone sparks: no pixel may stand out from all of its neighbours
        px = (0..w * h).into_par_iter().map(|i| {
            let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
            for y in -1..=1 {
                for x in -1..=1 {
                    if let Some(j) = near(i, x, y).filter(|j| *j != i) {
                        (lo, hi) = (lo.min(px[j]), hi.max(px[j]));
                    }
                }
            }
            px[i].clamp(lo, hi)
        }).collect();
        for pass in 0..4 {
            let step = 1 << pass;
            let next: Vec<(Vec3, f32)> = (0..w * h).into_par_iter().map(|i| {
                let (n, base, far) = view[i];
                let (mut sum, mut all, mut g) = (px[i] * 0.140_625, 0.140_625f32, grain[i] * 0.140_625 * 0.140_625);
                for y in -2i32..=2 {
                    for x in -2i32..=2 {
                        let Some(j) = near(i, x * step, y * step).filter(|j| *j != i) else { continue };
                        let kernel = [0.375, 0.25, 0.0625];
                        let (nj, bj, fj) = view[j];
                        let same = n.dot(nj).max(0.0).powi(48) * (-(base - bj).length_squared() * 60.0).exp() * (-((far - fj) / (0.02 * far * step as f32)).abs()).exp();
                        let same = if far > 9e3 && fj > 9e3 { 1.0 } else { same };
                        let k = kernel[x.unsigned_abs() as usize] * kernel[y.unsigned_abs() as usize] * same * (-(px[i] - px[j]).length_squared() / (5.0 * grain[i] + 1e-6)).exp();
                        sum += px[j] * k;
                        g += grain[j] * k * k;
                        all += k;
                    }
                }
                (sum / all, g / (all * all))
            }).collect();
            (px, grain) = next.into_iter().unzip();
        }
        px.into_iter().map(|c| c / (Vec3::ONE - c).max(Vec3::splat(0.02))).collect()
    }

    #[must_use]
    pub fn shoot(&self, cam: &Camera, w: usize, h: usize, samples: u32) -> Vec<Vec3> {
        self.shoot_seeded(cam, w, h, samples, 0x51)
    }

    fn shoot_seeded(&self, cam: &Camera, w: usize, h: usize, samples: u32, seed: u64) -> Vec<Vec3> {
        let (f, right, up, k) = cam.axes();
        let focus = (cam.look_at - cam.eye).length();
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let mut r = Rng((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed);
                r.f();
                let mut sum = Vec3::ZERO;
                for _ in 0..samples {
                    let j = r.v() + r.v() - 0.5;
                    let sx = (2.0 * (x as f32 + j.x) / w as f32 - 1.0) * k * w as f32 / h as f32;
                    let sy = (1.0 - 2.0 * (y as f32 + j.y) / h as f32) * k;
                    let aim = cam.eye + (f + right * sx + up * sy) * focus;
                    let u = r.v();
                    let q = cam.lens * u.x.sqrt();
                    let eye = cam.eye + right * (q * (TAU * u.y).cos()) + up * (q * (TAU * u.y).sin());
                    let c = self.ray(eye, (aim - eye).normalize(), &mut r) * self.exposure;
                    if c.is_finite() {
                        sum += c.min(Vec3::splat(12.0));
                    }
                }
                sum / samples as f32
            })
            .collect()
    }
}

/// Film-like tone curve and sRGB, 8 bits.
#[must_use]
pub fn develop(px: &[Vec3]) -> Vec<u8> {
    px.iter()
        .flat_map(|&c| {
            let x = c * 0.8;
            let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
            y.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|v| {
                let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
                (s * 255.0 + 0.5) as u8
            })
        })
        .collect()
}

/// Corner normals that stay smooth across a panel and break at creases sharper than `crease` degrees.
#[must_use]
pub fn smooth(points: &[Vec3], tris: &[[u32; 3]], part: &[u32], crease: f32) -> Vec<[Vec3; 3]> {
    let limit = crease.to_radians().cos();
    let n: Vec<Vec3> = tris
        .par_iter()
        .map(|t| {
            let p = t.map(|i| points[i as usize]);
            (p[1] - p[0]).cross(p[2] - p[0])
        })
        .collect();
    let mut start = vec![0u32; points.len() + 1];
    for t in tris {
        for &i in t {
            start[i as usize + 1] += 1;
        }
    }
    for i in 0..points.len() {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut around = vec![0u32; tris.len() * 3];
    for (k, t) in tris.iter().enumerate() {
        for &i in t {
            around[fill[i as usize] as usize] = k as u32;
            fill[i as usize] += 1;
        }
    }
    tris.par_iter()
        .enumerate()
        .map(|(k, t)| {
            let own = n[k].normalize_or(Vec3::Y);
            t.map(|i| {
                let mut s = Vec3::ZERO;
                for &j in &around[start[i as usize] as usize..start[i as usize + 1] as usize] {
                    let m = n[j as usize];
                    let u = m.normalize_or(Vec3::ZERO);
                    let c = u.dot(own);
                    if part[j as usize] == part[k] && c.abs() > limit {
                        s += m * c.signum();
                    }
                }
                s.normalize_or(own)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sheet of `look` a metre across at height 1, over nothing.
    fn sheet(look: Look) -> Scene {
        let c = [Vec3::new(-0.5, 1.0, -0.5), Vec3::new(0.5, 1.0, -0.5), Vec3::new(0.5, 1.0, 0.5), Vec3::new(-0.5, 1.0, 0.5)];
        let tris = vec![[c[0], c[2], c[1]], [c[0], c[3], c[2]]];
        Scene { normals: vec![[Vec3::Y; 3]; 2], look: vec![0; 2], looks: vec![look], rest: tris.clone(), tris }
    }

    #[test]
    fn light_through_a_red_cover_is_red() {
        let scene = sheet(Look { base: Vec3::new(0.8, 0.03, 0.03), clear: 1.0, ..Look::default() });
        let (bvh, sky) = (Bvh::new(&scene.tris), Sky::new(2, 2, vec![Vec3::ONE; 4], 0.0, 1.0));
        let s = Studio { scene: &scene, bvh: &bvh, sky: &sky, ground: None, exposure: 1.0 };
        let l = s.open(Vec3::new(0.1, 0.5, 0.2), Vec3::Y);
        assert!(l.x > 0.7 && l.y < 0.05 && l.z < 0.05, "{l}");
    }

    #[test]
    fn ribs_lean_both_ways_across_and_never_along() {
        let scene = sheet(Look { clear: 1.0, cover: Cover::Flutes, ..Look::default() });
        let (bvh, sky) = (Bvh::new(&scene.tris), Sky::new(2, 2, vec![Vec3::ONE; 4], 0.0, 1.0));
        let s = Studio { scene: &scene, bvh: &bvh, sky: &sky, ground: None, exposure: 1.0 };
        let lean: Vec<Vec3> = (0..60).map(|i| s.meet(Vec3::new(0.0005 * i as f32, 2.0, 0.2), Vec3::NEG_Y).expect("over the sheet").inner).collect();
        assert!(lean.iter().any(|n| n.x > 0.4) && lean.iter().any(|n| n.x < -0.4));
        assert!(lean.iter().all(|n| n.z.abs() < 1e-3 && n.y > 0.8));
    }
}
