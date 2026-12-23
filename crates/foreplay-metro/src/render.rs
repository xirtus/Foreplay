// SPDX-License-Identifier: MPL-2.0
//! Pictures of a [`Works`] on the processor: a path tracer that keeps every repeated piece once in
//! memory, takes its light from many lamps, the sun and the sky, and cleans up the grain.
//!
//! Games draw the same pieces with the engine's own renderer.

use crate::paint::{Skin, Spot, skin};
use crate::works::{Finish, Works};
use bevy_math::{Affine3A, Mat3A, Vec2, Vec3, Vec3A};
use foreplay_crumple::trace::{Bvh, noise};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

struct Shape {
    bvh: Bvh,
    /// Corner normals of every triangle.
    normals: Vec<[Vec3; 3]>,
    lo: Vec3,
    hi: Vec3,
}

struct Placed {
    into: Affine3A,
    back: Mat3A,
    shape: u32,
    piece: u32,
}

#[derive(Clone, Copy)]
struct Node {
    lo: Vec3,
    at: u32,
    hi: Vec3,
    n: u32,
}

struct Light {
    center: Vec3,
    u: Vec3,
    v: Vec3,
    n: Vec3,
    area: f32,
    light: Vec3,
}

/// Sun and sky.
#[derive(Clone, Copy, Debug)]
pub struct Day {
    /// Towards the sun.
    pub sun: Vec3,
    pub sunlight: Vec3,
    pub sky: Vec3,
    pub horizon: Vec3,
    /// 0 clear, 1 overcast.
    pub clouds: f32,
    /// Share of the view lost in the air per metre.
    pub haze: f32,
}

impl Day {
    /// A clear late afternoon.
    #[must_use]
    pub fn afternoon(sun: Vec3) -> Self {
        Self { sun: sun.normalize(), sunlight: Vec3::new(5.2, 4.3, 3.2), sky: Vec3::new(0.24, 0.42, 0.80), horizon: Vec3::new(0.85, 0.90, 0.98), clouds: 0.45, haze: 0.0006 }
    }

    /// Just after sunset: windows and lamps are as bright as the sky.
    #[must_use]
    pub fn dusk(sun: Vec3) -> Self {
        Self { sun: sun.normalize(), sunlight: Vec3::new(0.10, 0.055, 0.035), sky: Vec3::new(0.030, 0.052, 0.13), horizon: Vec3::new(0.24, 0.155, 0.14), clouds: 0.5, haze: 0.0010 }
    }

    fn seen(&self, d: Vec3) -> Vec3 {
        let up = d.y.max(0.0);
        let mut c = self.horizon.lerp(self.sky, up.powf(0.45));
        let near = d.dot(self.sun).max(0.0);
        c += self.sunlight * (0.035 * near.powi(8) + 0.10 * near.powi(90));
        if d.y > 0.02 {
            let q = Vec3::new(d.x / d.y, 0.0, d.z / d.y) * 0.9;
            let n = noise(q) * 0.5 + noise(q * 2.2 + 3.0) * 0.27 + noise(q * 4.7 + 1.0) * 0.15 + noise(q * 9.9) * 0.08;
            let k = ((n - (0.78 - 0.55 * self.clouds)) * 4.0).clamp(0.0, 1.0) * (d.y * 6.0).min(1.0);
            c = c.lerp(self.horizon * 1.22 * (0.75 + 0.4 * (1.0 - n)), k * 0.85);
        }
        if d.y < 0.0 { c * 0.35 } else { c }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub at: Vec3,
    /// Upright, in degrees.
    pub fov: f32,
    /// Leaves out everything on the near side of this z, like a section drawing.
    pub cut: Option<f32>,
}

impl Camera {
    fn axes(&self) -> (Vec3, Vec3, Vec3, f32) {
        let f = (self.at - self.eye).normalize();
        let r = f.cross(Vec3::Y).normalize();
        (f, r, r.cross(f), (self.fov.to_radians() * 0.5).tan())
    }
}

/// A work ready to be looked at.
#[allow(missing_debug_implementations)]
pub struct Stage<'a> {
    works: &'a Works,
    shapes: Vec<Shape>,
    placed: Vec<Placed>,
    tree: Vec<Node>,
    lights: Vec<Light>,
    /// For each cell of the scene, the lamps that matter there.
    near: HashMap<[i32; 3], Vec<u32>>,
    pub day: Option<Day>,
}

struct Rng(u64);

impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let x = (((self.0 >> 18) ^ self.0) >> 27) as u32;
        (x.rotate_right((self.0 >> 59) as u32) >> 8) as f32 / 16_777_216.0
    }
}

struct Met {
    /// The ray came from within something solid.
    inside: bool,
    p: Vec3,
    face: Vec3,
    skin: Skin,
    n: Vec3,
}

/// Side of a cell in the lamp table.
const CELL: f32 = 3.0;

fn cell(p: Vec3) -> [i32; 3] {
    (p / CELL).floor().as_ivec3().to_array()
}

/// Lists the lamps worth asking in every cell: as far out as each still gives something, the
/// strongest forty of them.
fn reaches(lights: &[Light]) -> HashMap<[i32; 3], Vec<u32>> {
    let mut all: HashMap<[i32; 3], Vec<(f32, u32)>> = HashMap::new();
    for (k, l) in lights.iter().enumerate() {
        let power = l.light.max_element() * l.area;
        let far = (power / 0.004).sqrt().min(36.0);
        let r = (far / CELL).ceil() as i32;
        let c = cell(l.center);
        for x in -r..=r {
            for y in -r..=r {
                for z in -r..=r {
                    let at = [c[0] + x, c[1] + y, c[2] + z];
                    let mid = (Vec3::from(at.map(|q| q as f32)) + 0.5) * CELL;
                    let way = mid - l.center;
                    let d = (way.length() - CELL).max(CELL * 0.5);
                    // nothing behind the lamp
                    if d < far && way.dot(l.n) > -CELL {
                        all.entry(at).or_default().push((power / (d * d), k as u32));
                    }
                }
            }
        }
    }
    all.into_iter().map(|(c, mut v)| {
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        v.truncate(40);
        (c, v.into_iter().map(|q| q.1).collect())
    }).collect()
}

impl Met {
    /// Just clear of the surface, on the side `d` goes to.
    fn off(&self, d: Vec3) -> Vec3 {
        self.p + self.face * if self.face.dot(d) < 0.0 { -3e-4 } else { 3e-4 }
    }
}

fn plant(boxes: &[(Vec3, Vec3)], id: &mut [u32], first: u32, out: &mut Vec<Node>) {
    let (mut lo, mut hi, mut cl, mut ch) = (Vec3::MAX, Vec3::MIN, Vec3::MAX, Vec3::MIN);
    for &i in id.iter() {
        let b = boxes[i as usize];
        let c = b.0 + b.1;
        (lo, hi, cl, ch) = (lo.min(b.0), hi.max(b.1), cl.min(c), ch.max(c));
    }
    let me = out.len();
    out.push(Node { lo, at: first, hi, n: id.len() as u32 });
    let w = ch - cl;
    if id.len() <= 2 || w.max_element() < 1e-6 && id.len() <= 8 {
        return;
    }
    const BINS: usize = 12;
    let half = |lo: Vec3, hi: Vec3| {
        let d = (hi - lo).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    let mut best = (f32::INFINITY, 0, 0);
    for ax in 0..3 {
        if w[ax] < 1e-6 {
            continue;
        }
        let mut bin = [(Vec3::MAX, Vec3::MIN, 0u32); BINS];
        for &i in id.iter() {
            let b = boxes[i as usize];
            let s = &mut bin[(((b.0[ax] + b.1[ax] - cl[ax]) / w[ax] * BINS as f32) as usize).min(BINS - 1)];
            *s = (s.0.min(b.0), s.1.max(b.1), s.2 + 1);
        }
        for j in 0..BINS - 1 {
            let sum = |r: &[(Vec3, Vec3, u32)]| {
                let a = r.iter().fold((Vec3::MAX, Vec3::MIN, 0), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2));
                if a.2 == 0 { f32::INFINITY } else { half(a.0, a.1) * a.2 as f32 }
            };
            let c = sum(&bin[..=j]) + sum(&bin[j + 1..]);
            if c < best.0 {
                best = (c, ax, j);
            }
        }
    }
    let mut m = 0;
    if best.0.is_finite() {
        for i in 0..id.len() {
            let b = boxes[id[i] as usize];
            let ax = best.1;
            if (((b.0[ax] + b.1[ax] - cl[ax]) / w[ax] * BINS as f32) as usize).min(BINS - 1) <= best.2 {
                id.swap(i, m);
                m += 1;
            }
        }
    }
    if m == 0 || m == id.len() {
        m = id.len() / 2;
    }
    let (l, r) = id.split_at_mut(m);
    plant(boxes, l, first, out);
    out[me].at = out.len() as u32;
    out[me].n = 0;
    plant(boxes, r, first + m as u32, out);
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

/// Gloss sharper than this finds lamps by looking; duller gloss is lit by asking each lamp.
const SHARP: f32 = 0.2;

impl<'a> Stage<'a> {
    #[must_use]
    pub fn new(works: &'a Works, day: Option<Day>) -> Self {
        let m = &works.model;
        let shapes: Vec<Shape> = m.shapes.par_iter().map(|s| {
            let mesh = &s.lods[0].mesh;
            let at = |i: u32| Vec3::from(mesh.vertices[i as usize].pos);
            let tris: Vec<[Vec3; 3]> = mesh.indices.chunks_exact(3).map(|t| [at(t[0]), at(t[1]), at(t[2])]).collect();
            let normals = mesh.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]].map(|i| Vec3::from(mesh.vertices[i as usize].normal))).collect();
            Shape { bvh: Bvh::new(&tris), normals, lo: s.lo.as_vec3(), hi: s.hi.as_vec3() }
        }).collect();
        let mut boxes = Vec::with_capacity(m.pieces.len());
        let mut all: Vec<Placed> = m.pieces.iter().enumerate().map(|(k, p)| {
            let c = [0, 1, 2, 3].map(|c| Vec3A::new(p.m[0][c], p.m[1][c], p.m[2][c]));
            let to = Affine3A { matrix3: Mat3A::from_cols(c[0], c[1], c[2]), translation: c[3] };
            let s = &shapes[p.shape as usize];
            let (mid, half) = (Vec3A::from((s.lo + s.hi) * 0.5), Vec3A::from((s.hi - s.lo) * 0.5));
            let q = to.transform_point3a(mid);
            let r = c[0].abs() * half.x + c[1].abs() * half.y + c[2].abs() * half.z + 1e-5;
            boxes.push((Vec3::from(q - r), Vec3::from(q + r)));
            let into = to.inverse();
            Placed { into, back: into.matrix3.transpose(), shape: p.shape, piece: k as u32 }
        }).collect();
        let mut id: Vec<u32> = (0..all.len() as u32).collect();
        let mut tree = Vec::with_capacity(all.len() * 2);
        if !id.is_empty() {
            plant(&boxes, &mut id, 0, &mut tree);
        }
        let mut slots: Vec<Option<Placed>> = all.drain(..).map(Some).collect();
        let placed = id.iter().filter_map(|&i| slots[i as usize].take()).collect();
        let lights: Vec<Light> = works.lamps.iter().map(|l| {
            let (u, v) = (l.half_u.as_vec3(), l.half_v.as_vec3());
            let c = u.cross(v);
            Light { center: l.center.as_vec3() + c.normalize() * 1e-3, u, v, n: c.normalize(), area: c.length() * 4.0, light: l.light }
        }).collect();
        let near = reaches(&lights);
        Self { works, shapes, placed, tree, lights, near, day }
    }

    /// Nearest piece on a ray: distance, place in the list, triangle and where on it.
    fn hit(&self, o: Vec3, d: Vec3, far: f32) -> Option<(f32, u32, u32, f32, f32)> {
        if self.tree.is_empty() {
            return None;
        }
        let inv = d.recip();
        let mut best = (far, u32::MAX, 0, 0.0, 0.0);
        let mut stack = [(0u32, 0f32); 96];
        let mut sp = 1;
        let gate = |n: &Node, far: f32| {
            let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
            let (t0, t1) = (a.min(b).max_element().max(0.0), a.max(b).min_element().min(far));
            (t0 <= t1).then_some(t0)
        };
        stack[0] = (0, 0.0);
        while sp > 0 {
            sp -= 1;
            let (at, t0) = stack[sp];
            if t0 > best.0 {
                continue;
            }
            let n = &self.tree[at as usize];
            if n.n == 0 {
                let (l, r) = (at + 1, n.at);
                let (a, b) = (gate(&self.tree[l as usize], best.0), gate(&self.tree[r as usize], best.0));
                let mut two = [(l, a), (r, b)];
                if a.unwrap_or(f32::MAX) < b.unwrap_or(f32::MAX) {
                    two.swap(0, 1);
                }
                for (k, t) in two {
                    if let Some(t) = t {
                        stack[sp] = (k, t);
                        sp += 1;
                    }
                }
                continue;
            }
            for i in n.at..n.at + n.n {
                let p = &self.placed[i as usize];
                let (a, b) = (p.into.transform_point3(o), p.into.transform_vector3(d));
                if let Some(h) = self.shapes[p.shape as usize].bvh.hit(a, b, 1e-4, best.0, false) {
                    best = (h.t, i, h.tri, h.u, h.v);
                }
            }
        }
        (best.1 != u32::MAX).then_some(best)
    }

    fn meet(&self, o: Vec3, d: Vec3, spread: f32, run: f32) -> Option<Met> {
        let (t, i, tri, u, v) = self.hit(o, d, 1e5)?;
        let p = &self.placed[i as usize];
        let s = &self.shapes[p.shape as usize];
        let ns = s.normals[tri as usize];
        let n = Vec3::from(p.back * Vec3A::from(ns[0] * (1.0 - u - v) + ns[1] * u + ns[2] * v)).normalize_or(-d);
        let inside = n.dot(d) > 0.0;
        let n = if inside { -n } else { n };
        let at = o + d * t;
        let piece = &self.works.model.pieces[p.piece as usize];
        let spot = Spot { world: at, own: p.into.transform_point3(at), normal: n, seed: piece.seed, px: (run + t) * spread };
        let k = skin(self.works.coats[p.piece as usize], &spot);
        Some(Met { inside, p: at, face: n, n: if k.normal.dot(d) < 0.0 { k.normal } else { n }, skin: k })
    }

    /// Light that gets past thin glass over `far` metres.
    fn open(&self, mut p: Vec3, d: Vec3, mut far: f32) -> f32 {
        let mut left = 1.0;
        for _ in 0..8 {
            let Some((t, i, ..)) = self.hit(p, d, far) else { return left };
            let c = self.works.coats[self.placed[i as usize].piece as usize];
            if !matches!(c.finish, Finish::Glass | Finish::OldGlass) {
                return 0.0;
            }
            left *= 0.86 * c.color.element_sum() / 3.0;
            p += d * (t + 2e-4);
            far -= t + 2e-4;
            if far <= 0.0 {
                return left;
            }
        }
        0.0
    }

    /// Share sent towards `l`, times the cosine, leaving out lobes too sharp for lamps.
    fn dull(s: &Met, v: Vec3, l: Vec3) -> Vec3 {
        let k = &s.skin;
        let (nl, nv) = (s.n.dot(l), s.n.dot(v).max(1e-3));
        if s.face.dot(l) < 0.0 && k.through > 0.0 {
            // light from behind comes out yellower
            return k.base * Vec3::new(1.5, 1.4, 0.7) * (k.through / PI * -s.face.dot(l));
        }
        if nl <= 0.0 || s.face.dot(l) <= 0.0 {
            return Vec3::ZERO;
        }
        let h = (v + l).normalize_or(s.n);
        let (nh, vh) = (s.n.dot(h).max(0.0), v.dot(h).max(0.0));
        let f0 = Vec3::splat(0.04).lerp(k.base, k.metal);
        let under = 1.0 - k.coat * fresnel(Vec3::splat(0.04), nv).x;
        let mut out = k.base * (1.0 - k.metal) / PI * (Vec3::ONE - fresnel(f0, vh)) * under;
        if k.rough >= SHARP {
            let a = k.rough * k.rough;
            out += fresnel(f0, vh) * (ggx(nh, a) * smith(nv, nl, a) * under);
        }
        if k.coat > 0.0 && k.coat_rough >= SHARP {
            let a = k.coat_rough * k.coat_rough;
            out += Vec3::splat(k.coat * fresnel(Vec3::splat(0.04), vh).x * ggx(nh, a) * smith(nv, nl, a));
        }
        out * nl
    }

    /// Next way to go: direction, weight, and whether lamps met there count.
    fn bounce(s: &Met, v: Vec3, r: &mut Rng) -> (Vec3, Vec3, bool) {
        let k = &s.skin;
        let nv = s.n.dot(v).max(1e-3);
        let f0 = Vec3::splat(0.04).lerp(k.base, k.metal);
        let fc = k.coat * fresnel(Vec3::splat(0.04), nv).x;
        let fs = fresnel(f0, nv).max_element() * (1.0 - fc);
        let fd = k.base.max_element() * (1.0 - k.metal) * (1.0 - fc);
        let sum = fc + fs + fd + 1e-5;
        // look at reflections often enough that they come out clean
        let pc = (fc / sum).max(0.25 * k.coat);
        let ps = (1.0 - pc) * (fs / (fs + fd + 1e-5)).clamp(0.08, 1.0);
        let pd = 1.0 - pc - ps;
        let x = r.f();
        let (u, w) = (r.f(), r.f());
        let (t, b) = frame(s.n);
        let turn = TAU * w;
        if x < pc + ps {
            let coat = x < pc;
            let rough = if coat { k.coat_rough } else { k.rough };
            let a = (rough * rough).max(0.001);
            let c = ((1.0 - u) / (1.0 + (a * a - 1.0) * u)).sqrt();
            let q = (1.0 - c * c).max(0.0).sqrt();
            let h = t * (q * turn.cos()) + b * (q * turn.sin()) + s.n * c;
            let l = h * (2.0 * v.dot(h)) - v;
            let (nl, vh) = (s.n.dot(l), v.dot(h));
            if nl <= 0.0 || vh <= 0.0 || s.face.dot(l) <= 0.0 {
                return (l, Vec3::ZERO, false);
            }
            let w = smith(nv, nl, a) * nl * 4.0 * vh / c.max(1e-4);
            let f = if coat { Vec3::splat(k.coat * fresnel(Vec3::splat(0.04), vh).x) / pc } else { fresnel(f0, vh) * (1.0 - fc) / ps };
            (l, f * w, rough < SHARP)
        } else if k.through > 0.0 && r.f() < 0.5 {
            let q = u.sqrt();
            let l = t * (q * turn.cos()) + b * (q * turn.sin()) - s.n * (1.0 - u).sqrt();
            (l, k.base * Vec3::new(1.5, 1.4, 0.7) * (k.through * 2.0 / pd.max(1e-4)), false)
        } else {
            let k_two = if k.through > 0.0 { 2.0 } else { 1.0 };
            let q = u.sqrt();
            let l = t * (q * turn.cos()) + b * (q * turn.sin()) + s.n * (1.0 - u).sqrt();
            let h = (v + l).normalize_or(s.n);
            let w = if s.face.dot(l) > 0.0 { k.base * (1.0 - k.metal) * (Vec3::ONE - fresnel(f0, v.dot(h).max(0.0))) * ((1.0 - fc) * k_two / pd.max(1e-4)) } else { Vec3::ZERO };
            (l, w, false)
        }
    }

    /// Light straight from one lamp, picked by how much it gives here.
    fn lamplight(&self, s: &Met, v: Vec3, r: &mut Rng) -> Vec3 {
        const ASK: usize = 24;
        let Some(here) = self.near.get(&cell(s.p)) else { return Vec3::ZERO };
        let n = here.len();
        let (mut sum, mut pick) = (0.0, None);
        for k in 0..ASK.min(n) {
            let i = if n <= ASK { k } else { (r.f() * n as f32) as usize % n };
            let l = &self.lights[here[i] as usize];
            let q = l.center + l.u * (2.0 * r.f() - 1.0) + l.v * (2.0 * r.f() - 1.0);
            let way = q - s.p;
            let d2 = way.length_squared().max(1e-4);
            let d = way / d2.sqrt();
            let cos = -d.dot(l.n);
            if cos <= 0.0 {
                continue;
            }
            let give = Self::dull(s, v, d) * l.light * (cos * l.area / d2);
            let w = give.max_element();
            if w > 0.0 {
                sum += w;
                if r.f() * sum < w {
                    pick = Some((give, w, d, d2.sqrt()));
                }
            }
        }
        let Some((give, w, d, far)) = pick else { return Vec3::ZERO };
        let many = if n <= ASK { 1.0 } else { n as f32 / ASK as f32 };
        give * (sum / w * many * self.open(s.off(d), d, far - 6e-4))
    }

    /// Light coming along a ray from the camera. No later bounce may bring more than `most`.
    fn sight(&self, o: Vec3, d: Vec3, spread: f32, most: f32, cut: bool, r: &mut Rng) -> Vec3 {
        if cut && let Some(s) = self.meet(o, d, spread, 0.0) && s.inside && s.skin.clear == 0.0 && s.skin.glow == Vec3::ZERO {
            // cut through: the plain colour of the stuff, evenly lit
            let day = self.day.map_or(Vec3::splat(0.3), |d| (d.horizon + d.sky) * 0.16 + 0.03);
            return s.skin.base * day;
        }
        self.follow(o, d, spread, most, 0, true, r)
    }

    /// Light arriving at a point from all round: its mean, and its mean times the way it comes
    /// from, on three axes. None inside something solid.
    #[must_use]
    pub fn gauge(&self, p: Vec3, rays: u32, seed: u32) -> Option<[Vec3; 4]> {
        let mut r = Rng((u64::from(seed) << 20) ^ 0x9E37_79B9_7F4A_7C15);
        r.f();
        let turn = bevy_math::Quat::from_euler(bevy_math::EulerRot::XYZ, r.f() * TAU, r.f() * TAU, r.f() * TAU);
        let way = |i: u32| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / rays as f32;
            let a = i as f32 * 2.399_963;
            let q = (1.0 - y * y).sqrt();
            turn * Vec3::new(q * a.cos(), y, q * a.sin())
        };
        // a few looks round first: backs of things mean the point is within them
        let backs = (0..rays).step_by((rays as usize / 12).max(1)).filter(|i| self.meet(p, way(*i), 0.05, 0.0).is_some_and(|m| m.inside && m.skin.clear == 0.0 && m.skin.through == 0.0)).count();
        if backs > 3 {
            return None;
        }
        let mut sum = [Vec3::ZERO; 4];
        let mut add = |d: Vec3, l: Vec3| {
            if l.is_finite() {
                for (s, k) in sum.iter_mut().zip([1.0, d.x, d.y, d.z]) {
                    *s += l * k;
                }
            }
        };
        for i in 0..rays {
            let d = way(i);
            add(d, self.follow(p, d, 0.03, 4.0, 2, false, &mut r) / rays as f32);
        }
        // lamps are asked for directly
        for i in self.near.get(&cell(p)).into_iter().flatten() {
            let l = &self.lights[*i as usize];
            for k in 0..4 {
                let (a, b) = ((k & 1) as f32 - 0.5, (k >> 1) as f32 - 0.5);
                let q = l.center + l.u * (a + (r.f() - 0.5) * 0.9) + l.v * (b + (r.f() - 0.5) * 0.9);
                let way = q - p;
                let far = way.length().max(1e-3);
                let d = way / far;
                let cos = -d.dot(l.n);
                if cos > 0.0 {
                    let give = l.light * (cos * l.area / (far * far).max(0.04) / 4.0);
                    if give.max_element() > 1e-4 {
                        add(d, give * (self.open(p, d, far - 4e-3) / (4.0 * PI)));
                    }
                }
            }
        }
        if let Some(day) = &self.day {
            add(day.sun, day.sunlight * (0.6 * PI * self.open(p, day.sun, 1e5) / (4.0 * PI)));
        }
        Some(sum)
    }

    /// One look in a direction, for pictures that mirrors show.
    #[must_use]
    pub fn look(&self, p: Vec3, d: Vec3, spread: f32, rays: u32, seed: u32) -> Vec3 {
        let mut r = Rng((u64::from(seed) << 20) ^ 0x51ED_270B_A1F3_9E37);
        r.f();
        let (t, b) = frame(d);
        let sum: Vec3 = (0..rays).map(|_| self.follow(p, (d + (t * (r.f() - 0.5) + b * (r.f() - 0.5)) * spread).normalize(), spread, 3.0, 1, true, &mut r).min(Vec3::splat(60.0))).filter(|c| c.is_finite()).sum();
        sum / rays as f32
    }

    /// `split` counts the panes where the ray has already been divided in two; `sees` says whether
    /// lamps met straight away count.
    fn follow(&self, mut o: Vec3, mut d: Vec3, spread: f32, most: f32, mut split: u32, mut sees: bool, r: &mut Rng) -> Vec3 {
        let (mut light, mut carry) = (Vec3::ZERO, Vec3::ONE);
        let (mut turns, mut run) = (0, 0.0);
        for _ in 0..28 {
            let Some(s) = self.meet(o, d, spread, run) else {
                if let Some(day) = &self.day {
                    let mut e = day.seen(d);
                    if sees && d.dot(day.sun) > 0.9998 {
                        e += day.sunlight * 60.0;
                    }
                    light += carry * e;
                }
                break;
            };
            run += s.p.distance(o);
            if turns == 0 && let Some(day) = &self.day {
                // air between here and there
                let t = (-s.p.distance(o) * day.haze).exp();
                light += carry * day.horizon * (0.62 * (1.0 - t));
                carry *= t;
            }
            let v = -d;
            let k = &s.skin;
            if k.glow != Vec3::ZERO {
                if sees {
                    light += if turns > 0 { (carry * k.glow).min(Vec3::splat(most * 0.6)) } else { carry * k.glow };
                }
                break;
            }
            if k.clear > 0.0 {
                let f = 0.04 + 0.96 * (1.0 - s.n.dot(v).abs()).powi(5);
                let f = 2.0 * f / (1.0 + f);
                // seen straight on, a pane both mirrors and shows: follow both
                if turns == 0 && split < 2 && k.clear > 0.5 {
                    split += 1;
                    let back = (d - s.n * (2.0 * d.dot(s.n))).normalize();
                    light += carry * f * self.follow(s.p + s.face * 3e-4, back, spread, most, 2, true, r);
                    let dust = 1.0 - k.clear;
                    if dust > 0.0 && let Some(day) = &self.day {
                        light += carry * dust * (1.0 - f) * 0.35 * day.horizon * 0.25;
                    }
                    carry *= k.base * ((1.0 - f) * k.clear);
                    o = s.p + d * 2e-4;
                    continue;
                }
                let x = r.f();
                if x < f {
                    d = (d - s.n * (2.0 * d.dot(s.n))).normalize();
                    o = s.p + s.face * 3e-4;
                    sees = true;
                    continue;
                }
                if x < f + (1.0 - f) * k.clear {
                    carry *= k.base;
                    o = s.p + d * 2e-4;
                    continue;
                }
            }
            turns += 1;
            if turns > 7 {
                break;
            }
            let mut near = self.lamplight(&s, v, r);
            if let Some(day) = &self.day {
                // the sun is a disc: soft edges on far shadows
                let (t, b) = frame(day.sun);
                let (q, a) = (r.f().sqrt() * 0.0068, r.f() * TAU);
                let l = (day.sun + t * (q * a.cos()) + b * (q * a.sin())).normalize();
                let f = Self::dull(&s, v, l);
                if f != Vec3::ZERO {
                    near += f * day.sunlight * PI * 0.6 * self.open(s.off(l), l, 1e5);
                }
            }
            let add = carry * near;
            light += if turns > 1 { add.min(Vec3::splat(most * 0.35)) } else { add };
            let (l, w, sharp) = Self::bounce(&s, v, r);
            if w == Vec3::ZERO {
                break;
            }
            carry *= w;
            sees = sharp;
            o = s.off(l);
            d = l;
            if turns > 2 {
                let q = carry.max_element().min(0.92);
                if r.f() > q {
                    break;
                }
                carry /= q;
            }
        }
        light
    }

    /// Takes the picture: `size` across and down, `samples` rays to a point. Returns bytes, RGB.
    #[must_use]
    pub fn shoot(&self, cam: &Camera, size: (usize, usize), samples: u32, exposure: Option<f32>) -> Vec<u8> {
        let (w, h) = size;
        let (f, right, up, k) = cam.axes();
        let spread = 2.0 * k / h as f32;
        let way = |x: f32, y: f32| (f + right * ((2.0 * x / w as f32 - 1.0) * k * w as f32 / h as f32) + up * ((1.0 - 2.0 * y / h as f32) * k)).normalize();
        let start = |d: Vec3| match cam.cut {
            Some(z) if (z - cam.eye.z) * d.z > 0.0 => cam.eye + d * ((z - cam.eye.z) / d.z),
            _ => cam.eye,
        };
        let half = (samples / 2).max(1);
        // what is seen first: colour, normal and distance, averaged over the point
        let first: Vec<(Vec3, Vec3, f32)> = (0..w * h).into_par_iter().map(|i| {
            let mut sum = (Vec3::ZERO, Vec3::ZERO, 0.0);
            for j in 0..4 {
                let d = way((i % w) as f32 + [0.13, 0.63, 0.37, 0.87][j], (i / w) as f32 + [0.37, 0.13, 0.87, 0.63][j]);
                let (mut o, mut tint, mut run) = (start(d), Vec3::ONE, 0.0);
                for _ in 0..6 {
                    match self.meet(o, d, spread, run) {
                        Some(s) if s.skin.clear > 0.5 => {
                            tint *= s.skin.base;
                            run += s.p.distance(o);
                            o = s.p + d * 2e-4;
                        }
                        Some(s) => {
                            let base = if s.skin.glow != Vec3::ZERO { Vec3::ONE } else { s.skin.base.lerp(Vec3::ONE, s.skin.metal) };
                            sum = (sum.0 + base * tint * 0.25, sum.1 + s.n * 0.25, sum.2 + s.p.distance(cam.eye) * 0.25);
                            break;
                        }
                        None => {
                            sum = (sum.0 + tint * 0.25, sum.1 - d * 0.25, sum.2 + 250.0);
                            break;
                        }
                    }
                }
            }
            (sum.0 + 0.02, sum.1, sum.2.max(1e-3))
        }).collect();
        // a rough look first, to know how bright one ray may be before it is only a speck
        let guess = exposure.unwrap_or_else(|| {
            let mut l: Vec<f32> = (0..2500usize).into_par_iter().map(|i| {
                let mut r = Rng(i as u64 * 0x9E37_79B9 + 7);
                r.f();
                let (x, y) = (r.f() * w as f32, r.f() * h as f32);
                (0..6).map(|_| self.sight(start(way(x, y)), way(x, y), spread, 1e3, cam.cut.is_some(), &mut r).dot(Vec3::new(0.2126, 0.7152, 0.0722))).sum::<f32>() / 6.0
            }).collect();
            l.sort_by(f32::total_cmp);
            meter(&l)
        });
        let most = 5.0 / guess;
        let pass = |seed: u64| -> Vec<Vec3> {
            (0..w * h).into_par_iter().map(|i| {
                let mut r = Rng((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed);
                r.f();
                let mut sum = Vec3::ZERO;
                for _ in 0..half {
                    let d = way((i % w) as f32 + r.f() * 0.5 + r.f() * 0.5, (i / w) as f32 + r.f() * 0.5 + r.f() * 0.5);
                    let c = self.sight(start(d), d, spread, most, cam.cut.is_some(), &mut r);
                    if c.is_finite() {
                        sum += c.min(Vec3::splat(most * 2.0));
                    }
                }
                sum / half as f32 / first[i].0
            }).collect()
        };
        let (a, b) = (pass(0x51), pass(0xa3));
        let clean = clean(&a, &b, &first, w, h);
        let out: Vec<Vec3> = clean.iter().zip(&first).map(|(c, f)| *c * f.0).collect();
        let gain = exposure.unwrap_or_else(|| {
            let mut l: Vec<f32> = out.iter().map(|c| c.dot(Vec3::new(0.2126, 0.7152, 0.0722))).collect();
            l.sort_by(f32::total_cmp);
            meter(&l)
        });
        println!("exposure {gain:.3}");
        develop(&bloom(&out, w, h, gain), gain)
    }
}

/// Exposure for a picture from its brightnesses in order: the middle one grey, the bright part not
/// burnt out.
fn meter(l: &[f32]) -> f32 {
    let at = |t: f32| l[((l.len() - 1) as f32 * t) as usize].max(1e-4);
    (0.17 / at(0.5)).min(0.95 / at(0.86))
}

/// Smooths the light while keeping shapes and shadows: a point only borrows from points that show
/// the same kind of place and whose light agrees within the grain.
fn clean(a: &[Vec3], b: &[Vec3], first: &[(Vec3, Vec3, f32)], w: usize, h: usize) -> Vec<Vec3> {
    let flat = |c: Vec3| c / (Vec3::ONE + c);
    let near = |i: usize, dx: i32, dy: i32| {
        let (x, y) = ((i % w) as i32 + dx, (i / w) as i32 + dy);
        (x >= 0 && y >= 0 && x < w as i32 && y < h as i32).then(|| y as usize * w + x as usize)
    };
    let mut px: Vec<Vec3> = a.iter().zip(b).map(|(a, b)| flat((*a + *b) * 0.5)).collect();
    let raw: Vec<f32> = a.iter().zip(b).map(|(a, b)| (flat(*a) - flat(*b)).length_squared() * 0.25).collect();
    let mut grain: Vec<f32> = (0..w * h).into_par_iter().map(|i| {
        let (mut s, mut n) = (0.0, 0.0);
        for y in -2..=2 {
            for x in -2..=2 {
                if let Some(j) = near(i, x, y) {
                    s += raw[j];
                    n += 1.0;
                }
            }
        }
        s / n
    }).collect();
    // no point may outshine all its neighbours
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
            let (_, n, far) = first[i];
            let (mut sum, mut all, mut g) = (px[i] * 0.1406, 0.1406f32, grain[i] * 0.1406 * 0.1406);
            for y in -2i32..=2 {
                for x in -2i32..=2 {
                    let Some(j) = near(i, x * step, y * step).filter(|j| *j != i) else { continue };
                    let kernel = [0.375, 0.25, 0.0625];
                    let (_, nj, fj) = first[j];
                    let same = (-(n - nj).length_squared() * 40.0).exp() * (-((far - fj) / (0.015 * far * step as f32)).abs()).exp();
                    let k = kernel[x.unsigned_abs() as usize] * kernel[y.unsigned_abs() as usize] * same * (-(px[i] - px[j]).length_squared() / (4.0 * grain[i] + 1e-6)).exp();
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

/// The soft shine a lens gives around lamps.
fn bloom(px: &[Vec3], w: usize, h: usize, gain: f32) -> Vec<Vec3> {
    let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
    let mut small = vec![Vec3::ZERO; sw * sh];
    for (i, c) in px.iter().enumerate() {
        small[i / w / 4 * sw + i % w / 4] += (*c - Vec3::splat(1.3 / gain)).clamp(Vec3::ZERO, Vec3::splat(8.0 / gain)) / 16.0;
    }
    let r = (h as f32 / 70.0).max(2.0) as i32;
    for _ in 0..2 {
        for (dx, dy) in [(1, 0), (0, 1)] {
            small = (0..sw * sh).into_par_iter().map(|i| {
                let (x, y) = ((i % sw) as i32, (i / sw) as i32);
                (-r..=r).fold(Vec3::ZERO, |s, k| s + small[(y + k * dy).clamp(0, sh as i32 - 1) as usize * sw + (x + k * dx).clamp(0, sw as i32 - 1) as usize]) / (2 * r + 1) as f32
            }).collect();
        }
    }
    (0..w * h).into_par_iter().map(|i| {
        let q = Vec2::new((i % w) as f32 / 4.0 - 0.375, (i / w) as f32 / 4.0 - 0.375).max(Vec2::ZERO);
        let (x, y) = ((q.x as usize).min(sw - 1), (q.y as usize).min(sh - 1));
        let (x1, y1) = ((x + 1).min(sw - 1), (y + 1).min(sh - 1));
        let (fx, fy) = (q.x.fract(), q.y.fract());
        px[i] + small[y * sw + x].lerp(small[y * sw + x1], fx).lerp(small[y1 * sw + x].lerp(small[y1 * sw + x1], fx), fy) * 0.35
    }).collect()
}

fn develop(px: &[Vec3], gain: f32) -> Vec<u8> {
    px.iter().flat_map(|&c| {
        let x = c * gain * 0.95;
        // highlights lose their colour the way film does
        let l = x.element_sum() / 3.0;
        let x = x.lerp(Vec3::splat(l), (l * 0.05).min(0.5));
        let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        y.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|v| {
            let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0 + 0.5) as u8
        })
    }).collect()
}
