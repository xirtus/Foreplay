// SPDX-License-Identifier: MPL-2.0
//! A dome laid block by block: an ice igloo on snow, a block fort on damp sand. The dome is cut from one continuous spiral: each block's lower
//! edge is the upper edge of the course beneath it, so there is no gap to hide, only the rounded arris.
//! A keystone closes the top and two rings of arch stones make the entrance tunnel. A port of the
//! snow browser version's igloo; the snow draws the blocks with its hanging-ice shader. Works on any
//! [`Ground`].
use crate::ground::Ground;
use crate::util::{clamp, lerp, smooth};
use crate::volume::Mesh;
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Where a palm rests: place, facing, fingers.
pub type Palm = (Vec3, Vec3, Vec3);
/// kg/m3 of the ice the blocks are cut from.
pub const ICE: f32 = 900.0;
/// Blocks melted back this far on every side no longer hold each other up.
const THIN: f32 = 0.045;
/// How big a dome is. The walls are 20 cm and the blocks 40 cm high in every size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Size {
    /// metres from the middle to the wall's inside and outside
    pub inner: f32,
    pub outer: f32,
    /// how much steeper each course is than the one below, radians
    pitch: f32,
    /// half the doorway's width and its height, radians
    half: f32,
    high: f32,
    /// how steep the last course may start, before the keystone
    end: f32,
}
impl Size {
    /// To crawl into and lie down in.
    pub const SMALL: Size = Size { inner: 1.30, outer: 1.50, pitch: 0.285, half: 0.30, high: 0.62, end: 1.22 };
    /// The builder stands in it, and sets the keystone over their head.
    pub const TALL: Size = Size { inner: 1.85, outer: 2.05, pitch: 0.205, half: 0.24, high: 0.64, end: 1.33 };

    fn mid(&self) -> f32 {
        (self.inner + self.outer) * 0.5
    }
    fn up(&self, s: f32) -> f32 {
        self.pitch * (s / TAU + 0.42)
    }
    fn low(&self, s: f32) -> f32 {
        if s < TAU { 0.0 } else { self.up(s - TAU) }
    }
}
impl Default for Size {
    fn default() -> Self {
        Self::SMALL
    }
}

/// One ice block: its mesh around its own centre, where it goes and how it is turned.
#[derive(Debug, Clone)]
pub struct Block {
    pub mesh: Mesh,
    pub c: Vec3,
    pub q: Quat,
    pub hx: f32,
    /// metres melted off every side
    pub thin: f32,
}
#[derive(Debug, Default)]
pub struct Igloo {
    pub c: Vec3,
    pub size: Size,
    /// show the outline of where the block in hand goes
    pub outline: bool,
    /// which way the doorway faces, radians round y
    pub door: f32,
    pub blocks: Vec<Block>,
    pub placed: usize,
    /// bumped whenever a block is seated
    pub changes: u32,
    /// metres melted that the blocks do not show yet
    thaw: f32,
    /// how far the block in hand has come up (0..1), and whether it is on its way to its place
    lift: f32,
    going: bool,
    /// the block in hand, where it is now
    pub held: Option<(Vec3, Quat)>,
}
/// A slightly pointed profile, close to a hanging chain turned over.
fn at(th: f32, e: f32, r: f32) -> Vec3 {
    let h = e.cos() * r;
    Vec3::new(th.sin() * h, e.sin() * r * 1.10 - 0.06, th.cos() * h)
}
fn dent(p: f32, k: f32) -> f32 {
    1.0 + 0.010 * (p * 13.0 + k * 3.0).sin() + 0.007 * (p * 29.0 + k * 7.0).sin()
}
/// A rounded block from a parametric box: `f` maps (-1..1)³ into space. Vertices carry 1 in their
/// first spare slot along the rounded edges, where frost gathers.
type Shell = (Vec<Vec3>, Vec<f32>, Vec<u32>);
fn shell(f: &dyn Fn(f32, f32, f32) -> Vec3, h: [f32; 3], n: [usize; 3]) -> Shell {
    let r = 0.022;
    let mut id = std::collections::HashMap::new();
    let (mut ps, mut es, mut ix) = (vec![], vec![], vec![]);
    let mut put = |g: [usize; 3]| -> u32 {
        *id.entry(g).or_insert_with(|| {
            let m: [f32; 3] =
                std::array::from_fn(|i| (g[i] as f32 / n[i] as f32 * 2.0 - 1.0) * h[i]);
            let inr: [f32; 3] = std::array::from_fn(|i| clamp(m[i], -(h[i] - r), h[i] - r));
            let d: [f32; 3] = std::array::from_fn(|i| m[i] - inr[i]);
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let l = if l > 0.0 { l } else { 1.0 };
            let near = (0..3).filter(|&i| m[i].abs() > h[i] - r * 1.6).count();
            let u: [f32; 3] = std::array::from_fn(|i| (inr[i] + d[i] / l * r.min(l)) / h[i]);
            ps.push(f(u[0], u[1], u[2]));
            es.push(if near > 1 { 1.0 } else { 0.0 });
            (ps.len() - 1) as u32
        })
    };
    for (ax, u, w) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        for s in [0, 1] {
            for i in 0..n[u] {
                for j in 0..n[w] {
                    let mut g = |di: usize, dj: usize| {
                        let mut q = [0; 3];
                        q[ax] = s * n[ax];
                        q[u] = i + di;
                        q[w] = j + dj;
                        put(q)
                    };
                    let (a, b, c, d) = (g(0, 0), g(1, 0), g(1, 1), g(0, 1));
                    if s == 1 {
                        ix.extend_from_slice(&[a, b, c, a, c, d]);
                    } else {
                        ix.extend_from_slice(&[a, d, c, a, c, b]);
                    }
                }
            }
        }
    }
    (ps, es, ix)
}
/// Normals, faces turned outwards, and everything moved round the block's own centre `c` with its
/// turn made from `x` (along) and `z` (out).
fn finish(sh: Shell, c: Vec3, x: Vec3, z: Vec3, hx: f32) -> Block {
    let (ps, es, mut ix) = sh;
    let mut nr = vec![Vec3::ZERO; ps.len()];
    for t in ix.chunks_exact(3) {
        let [a, b, cc] = [t[0], t[1], t[2]].map(|i| ps[i as usize]);
        let fnn = (b - a).cross(cc - a);
        for i in t {
            nr[*i as usize] += fnn;
        }
    }
    let sg: f32 = ps.iter().zip(&nr).map(|(p, n)| n.dot(*p - c)).sum();
    let sign = if sg < 0.0 {
        for t in ix.chunks_exact_mut(3) {
            t.swap(0, 1);
        }
        -1.0
    } else {
        1.0
    };
    let y = z.cross(x).normalize();
    let xx = y.cross(z).normalize();
    let q = Quat::from_mat3(&Mat3::from_cols(xx, y, z.normalize()));
    let iq = q.inverse();
    let mut m = Mesh::default();
    for ((p, n), e) in ps.iter().zip(&nr).zip(&es) {
        let (p, n) = (iq * (*p - c), iq * (n.normalize_or(Vec3::Y) * sign));
        m.v.extend_from_slice(&[p.x, p.y, p.z, n.x, n.y, n.z, *e, 0.0]);
    }
    m.i = ix;
    Block {
        mesh: m,
        c,
        q,
        hx,
        thin: 0.0,
    }
}
impl Igloo {
    /// Plan an igloo at (x, z) with its door facing `door` (radians round y), and clear its floor:
    /// what is dug out is heaped round the outside.
    pub fn new(s: &mut impl Ground, x: f32, z: f32, door: f32) -> Igloo {
        Self::sized(s, x, z, door, Size::SMALL)
    }
    /// The same in another size.
    pub fn sized(s: &mut impl Ground, x: f32, z: f32, door: f32, size: Size) -> Igloo {
        let y0 = s.footing(x, z, size.outer) + 0.06;
        let mut g = Igloo {
            c: Vec3::new(x, y0, z),
            outline: true,
            door,
            size,
            ..Default::default()
        };
        g.plan();
        let y = g.c.y;
        let mut kg = 0.0;
        for _ in 0..6 {
            kg += s.carve(x, y + 0.16, z, size.outer + 0.14, 0.22, size.outer + 0.14, 0.0, 0.08);
        }
        // A path to a door that people walk through, and no heap on it.
        let clear = if size == Size::SMALL { 0.0 } else { 0.55 };
        if clear > 0.0 {
            for i in 0..6 {
                let r = size.outer + 0.35 * i as f32;
                for _ in 0..3 {
                    kg += s.carve(x + door.sin() * r, y + 0.16 + 0.03 * i as f32, z + door.cos() * r, 0.75, 0.22, 0.75, 0.0, 0.08);
                }
            }
        }
        for i in 0..26 {
            let t = i as f32 / 26.0 * TAU;
            let t = if clear > 0.0 { door + clear + t * (1.0 - 2.0 * clear / TAU) } else { t };
            s.spill(
                x + t.sin() * (size.outer + 0.45),
                z + t.cos() * (size.outer + 0.45),
                kg / 26.0,
                0.16,
                0.16,
                1.0,
            );
        }
        g
    }
    fn plan(&mut self) {
        let z = self.size;
        let (p, half, hd, end) = (z.pitch, z.half, z.high, z.end);
        let (low, up) = (|s: f32| z.low(s), |s: f32| z.up(s));
        let mut s = half;
        let mut list = vec![];
        let mut n = 0;
        while low(s) < end && n < 160 {
            let c = (low(s) + p * 0.5).cos();
            let l = (0.86 / (z.outer * c.max(0.16))).max(0.42);
            let mut e = s + l;
            let turn = (s / TAU).floor();
            let (ds, de) = ((turn + 1.0) * TAU - half, (turn + 1.0) * TAU + half);
            let doorway = low(ds) < hd && up(ds) < hd + 0.3 && low(ds) + 0.02 < hd - 0.22;
            if doorway {
                if e > ds - 0.22 {
                    e = ds;
                }
                if s >= ds - 1e-6 {
                    s = de;
                    continue;
                }
            } else if e > ds - 0.1 && s < ds && low(ds) < hd + 0.35 {
                // the lintel spans the arch in one piece
                e = (de + 0.16).max(e);
            }
            if (e - TAU).abs() < 0.001 || (s < TAU && e > TAU) {
                e = TAU + 1e-6;
            }
            list.push((s, e));
            s = e;
            n += 1;
        }
        let last = s;
        let door = self.door;
        for (s0, s1) in list {
            self.blocks.push(Self::block(z, door, s0, s1));
        }
        self.blocks.push(Self::key(z, door, last));
        self.tunnel(half);
    }
    fn block(size: Size, door: f32, s0: f32, s1: f32) -> Block {
        let up = move |s: f32| size.up(s);
        let lo = move |q: f32| size.low(q + 1e-6);
        let rm = size.mid();
        let f = move |u: f32, v: f32, w: f32| {
            let s = lerp(s0 + 1e-5, s1 - 1e-5, (u + 1.0) * 0.5);
            let e = lerp(lo(s), up(s), (v + 1.0) * 0.5);
            let t = door + s;
            let out = if w > 0.999 { dent(t, e * 9.0) } else { 1.0 };
            let r = lerp(size.inner, size.outer, (w + 1.0) * 0.5) * if w > 0.0 { lerp(1.0, out, w) } else { 1.0 };
            at(t, e, r)
        };
        let mid = (s0 + s1) * 0.5;
        let e = (lo(mid) + up(mid)) * 0.5;
        let hx = ((s1 - s0) * rm * e.cos() * 0.5).max(0.1);
        let hy = ((up(mid) - lo(mid)) * rm * 0.5).max(0.06);
        let sh = shell(&f, [hx, hy, 0.10], [18, 8, 5]);
        let x = (f(1.0, 0.0, 0.0) - f(-1.0, 0.0, 0.0)).normalize();
        let z = (f(0.0, 0.0, 1.0) - f(0.0, 0.0, -1.0)).normalize();
        finish(sh, f(0.0, 0.0, 0.0), x, z, hx)
    }
    /// The keystone: a disc whose rim follows the last turn of the spiral.
    fn key(size: Size, door: f32, last: f32) -> Block {
        let lo = move |t: f32| size.up(last - TAU + (t - last).rem_euclid(TAU));
        let f = move |u: f32, v: f32, w: f32| {
            let l = u.abs().max(v.abs());
            let t = u.atan2(v);
            let e = lerp(
                PI / 2.0,
                lo(t.rem_euclid(TAU) + (last / TAU).floor() * TAU),
                l,
            );
            at(door + t, e, lerp(size.inner, size.outer, (w + 1.0) * 0.5))
        };
        let sh = shell(&f, [0.30, 0.30, 0.10], [18, 18, 4]);
        finish(
            sh,
            f(0.0, 0.0, 0.0),
            Vec3::new(door.cos(), 0.0, -door.sin()),
            Vec3::Y,
            0.28,
        )
    }
    /// Two rings of arch stones round the doorway, the entrance tunnel.
    fn tunnel(&mut self, half: f32) {
        let ro = self.size.outer;
        let w = half.sin() * ro + 0.02;
        let d = self.door;
        let fw = Vec3::new(d.sin(), 0.0, d.cos());
        let rt = Vec3::new(fw.z, 0.0, -fw.x);
        let (nn, y0) = (5usize, -0.06);
        for c in 0..2 {
            for k in 0..nn {
                let n = if k % 2 == 1 {
                    nn - 1 - (k >> 1)
                } else {
                    k >> 1
                };
                let (a0, a1) = (PI * n as f32 / nn as f32, PI * (n + 1) as f32 / nn as f32);
                let z0 = ro - 0.075 + c as f32 * 0.36;
                let z1 = z0 + 0.36;
                let f = move |u: f32, v: f32, q: f32| {
                    let a = lerp(a0 + 1e-5, a1 - 1e-5, (u + 1.0) * 0.5);
                    let r = lerp(w - 0.02, w + 0.16, (q + 1.0) * 0.5);
                    let z = lerp(z0, z1, (v + 1.0) * 0.5);
                    let mut p = rt * (a.cos() * r) + fw * z;
                    p.y = (a.sin() * r * 1.08 + y0 + 0.16).max(y0);
                    p
                };
                let sh = shell(&f, [0.17, 0.18, 0.09], [10, 8, 4]);
                let z = (f(0.0, 0.0, 1.0) - f(0.0, 0.0, -1.0)).normalize();
                self.blocks.push(finish(sh, f(0.0, 0.0, 0.0), fw, z, 0.18));
            }
        }
    }
    /// How far a walker of radius `r` at `q` (x, z) is pushed out of the walls set so far: the shell
    /// is a ring between the inner and outer radius, open at the doorway.
    pub fn push(&self, q: bevy_math::Vec2, r: f32) -> bevy_math::Vec2 {
        use bevy_math::Vec2;
        if self.placed == 0 {
            return Vec2::ZERO;
        }
        let d = q - Vec2::new(self.c.x, self.c.z);
        let l = d.length();
        let a = (d.x.atan2(d.y) - self.door + PI).rem_euclid(TAU) - PI;
        let (lo, hi) = (self.size.inner - r, self.size.outer + r);
        if l < 1e-4 || l <= lo || l >= hi || a.abs() < self.size.half {
            return Vec2::ZERO;
        }
        let n = d / l;
        if l - lo < hi - l {
            n * (lo - l)
        } else {
            n * (hi - l)
        }
    }
    pub fn done(&self) -> bool {
        self.placed >= self.blocks.len()
    }
    /// The seated blocks melt back by `d` metres. True once the dome can no longer stand.
    pub fn melt(&mut self, d: f32) -> bool {
        self.thaw += d;
        if self.placed == 0 || self.thaw < 0.001 {
            return false;
        }
        let d = std::mem::take(&mut self.thaw);
        for b in &mut self.blocks[..self.placed] {
            b.thin += d;
        }
        self.changes = self.changes.wrapping_add(1);
        self.blocks[0].thin > THIN
    }
    /// The seated blocks broken up: centre, radius and kilograms of each piece.
    pub fn rubble(&self) -> Vec<(Vec3, f32, f32)> {
        let mut out = vec![];
        for b in &self.blocks[..self.placed] {
            let h = half(b) - b.thin;
            let n = (h.x / 0.09).ceil().max(1.0);
            let kg = 8.0 * h.x * h.y * h.z * ICE / n;
            let r = (kg / ICE * 0.2387).cbrt();
            for i in 0..n as i32 {
                let x = ((i as f32 + 0.5) / n * 2.0 - 1.0) * h.x;
                out.push((self.c + b.c + b.q * (Vec3::X * x), r, kg));
            }
        }
        out
    }
    /// Every seated block, in the world.
    pub fn seated_mesh(&self) -> Mesh {
        let mut m = Mesh::default();
        for b in &self.blocks[..self.placed] {
            put(&mut m, b, self.c + b.c, b.q, 0.0);
        }
        m
    }
    /// The block in hand, about its own centre; it is at `held`.
    pub fn held_mesh(&self) -> Option<&Mesh> {
        self.held.and(self.blocks.get(self.placed)).map(|b| &b.mesh)
    }
    /// How far the skin of the next block, turned so, is from its middle that way, seen from outside; `None` where
    /// it does not reach the line.
    pub fn end(&self, turn: Quat, dir: Vec3) -> Option<f32> {
        let b = self.blocks.get(self.placed)?;
        let d = turn.inverse() * dir;
        let at = |i: &u32| {
            let v = &b.mesh.v[*i as usize * 8..];
            Vec3::new(v[0], v[1], v[2])
        };
        b.mesh.i.chunks_exact(3).filter_map(|t| {
            let (a, e, f) = (at(&t[0]), at(&t[1]) - at(&t[0]), at(&t[2]) - at(&t[0]));
            let h = d.cross(f);
            let det = e.dot(h);
            if det.abs() < 1e-12 {
                return None;
            }
            let (u, k) = (-a.dot(h) / det, (-a).cross(e));
            let v = d.dot(k) / det;
            let far = f.dot(k) / det;
            (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0002 && far > 0.02).then_some(far)
        }).reduce(f32::max)
    }
    /// The block in hand and the outline of where it goes, in the world.
    pub fn moving_mesh(&self) -> Mesh {
        let mut m = Mesh::default();
        if let (Some((p, q)), Some(b)) = (self.held, self.blocks.get(self.placed)) {
            put(&mut m, b, p, q, 0.0);
            if self.outline {
                put(&mut m, b, self.c + b.c, b.q, 2.0);
            }
        }
        m
    }
    /// One frame with a block in hand: it rides in front of the chest; `fire` sends it to its place.
    /// `eye` is where the eyes are, `f` straight ahead along the ground. Returns where the palms hold
    /// its ends (right, left), and true when a block was seated.
    pub fn carry(&mut self, dt: f32, fire: bool, eye: Vec3, f: Vec3) -> Option<([Palm; 2], bool)> {
        let b = self.blocks.get(self.placed)?;
        let r = Vec3::new(-f.z, 0.0, f.x);
        self.lift = (self.lift + dt * if self.going { 3.0 } else { 4.0 }).min(1.0);
        let c = eye + f * 0.74 - Vec3::Y * 0.42;
        let q = Quat::from_mat3(&Mat3::from_cols(-r, Vec3::Y, -f));
        if !self.going && fire && self.lift > 0.6 {
            (self.going, self.lift) = (true, 0.0);
        }
        let mut seated = false;
        let (p, qq) = if self.going {
            let k = smooth(0.0, 1.0, self.lift);
            let home = self.c + b.c;
            let p = c.lerp(home, k) + Vec3::Y * (0.35 * (k * PI).sin());
            (p, q.slerp(b.q, k))
        } else {
            (c - Vec3::Y * (0.5 * (1.0 - self.lift)), q)
        };
        let hx = b.hx;
        if self.going && self.lift >= 1.0 {
            self.placed += 1;
            self.changes = self.changes.wrapping_add(1);
            (self.going, self.lift) = (false, 0.0);
            seated = true;
        }
        self.held = if self.done() { None } else { Some((p, qq)) };
        let x = qq * Vec3::X;
        let sx = if x.dot(r) > 0.0 { 1.0 } else { -1.0 };
        let hand = |k: f32| {
            (
                p + x * (k * sx * hx.min(0.36)),
                x * (-k * sx),
                f + Vec3::Y * 0.2,
            )
        };
        Some(([hand(1.0), hand(-1.0)], seated))
    }
    /// The next block, as long as there is one: about its place from [`Igloo::c`], how it is turned
    /// there and half its size along its own axes.
    pub fn next(&self) -> Option<(&Block, Vec3)> {
        self.blocks.get(self.placed).map(|b| (b, half(b)))
    }
    /// Whether the next block belongs to the tunnel before the doorway.
    pub fn outside(&self) -> bool {
        self.placed + 10 >= self.blocks.len()
    }
    /// Somebody's own hands set the next block down where it belongs.
    pub fn seat(&mut self) {
        if !self.done() {
            self.placed += 1;
            self.changes = self.changes.wrapping_add(1);
        }
        self.drop_held();
    }
    /// The block in hand is let go of (the igloo is put aside for now).
    pub fn drop_held(&mut self) {
        (self.held, self.going, self.lift) = (None, false, 0.0);
    }
}
/// Half the block's size along its own axes.
fn half(b: &Block) -> Vec3 {
    b.mesh.v.chunks_exact(8).fold(Vec3::splat(0.05), |h, v| {
        h.max(Vec3::new(v[0], v[1], v[2]).abs())
    })
}
fn put(m: &mut Mesh, b: &Block, p: Vec3, q: Quat, aux: f32) {
    let base = (m.v.len() / 8) as u32;
    let s = if b.thin > 0.0 {
        (1.0 - b.thin / half(b)).max(Vec3::splat(0.1))
    } else {
        Vec3::ONE
    };
    for v in b.mesh.v.chunks_exact(8) {
        let (a, n) = (
            p + q * (s * Vec3::new(v[0], v[1], v[2])),
            q * Vec3::new(v[3], v[4], v[5]),
        );
        m.v.extend_from_slice(&[a.x, a.y, a.z, n.x, n.y, n.z, v[6], aux]);
    }
    m.i.extend(b.mesh.i.iter().map(|i| i + base));
}
