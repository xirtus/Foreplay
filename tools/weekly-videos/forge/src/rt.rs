// SPDX-License-Identifier: MPL-2.0
//! A small ray tracer for turned boxes and balls: sun, sky, one bounce, soft shadows, a floor that shines a
//! little, motion blur from several moments of each frame, and soft dust over the top.
use crate::math::*;
use rayon::prelude::*;

pub struct Pic { pub w: usize, pub h: usize, pub px: Vec<u8> }
impl Pic {
    pub fn at(&self, u: f32, v: f32) -> V {
        let x = (u * self.w as f32 - 0.5).clamp(0.0, self.w as f32 - 1.001);
        let y = (v * self.h as f32 - 0.5).clamp(0.0, self.h as f32 - 1.001);
        let (i, j) = (x as usize, y as usize);
        let (fx, fy) = (x - i as f32, y - j as f32);
        let g = |i: usize, j: usize| {
            let k = (j.min(self.h - 1) * self.w + i.min(self.w - 1)) * 3;
            V(lin(self.px[k]), lin(self.px[k + 1]), lin(self.px[k + 2]))
        };
        g(i, j).lerp(g(i + 1, j), fx).lerp(g(i, j + 1).lerp(g(i + 1, j + 1), fx), fy)
    }
}
fn lin(b: u8) -> f32 {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| (i as f32 / 255.0).powf(2.2)))[b as usize]
}

/// The part of a picture on one face: number of the picture, left, top, right, bottom.
#[derive(Clone, Copy)]
pub struct Face { pub pic: usize, pub uv: [f32; 4] }

#[derive(Clone, Copy, PartialEq)]
pub enum Stuff { Brick, Stone, Steel, Screen }

#[derive(Clone)]
pub struct Thing {
    pub at: V,
    /// Its own three directions, unit length.
    pub ax: [V; 3],
    pub half: V,
    pub ball: bool,
    pub col: V,
    pub stuff: Stuff,
    pub seed: u32,
    /// Front (−y side) and back (+y side) pictures.
    pub front: Option<Face>,
    pub back: Option<Face>,
    /// How much of the picture glows by itself, 0 to 1.
    pub glow: f32,
}

impl Thing {
    fn reach(&self) -> V {
        if self.ball { return V(self.half.0, self.half.0, self.half.0); }
        let r = |i: usize| self.ax[0].at(i).abs() * self.half.0 + self.ax[1].at(i).abs() * self.half.1 + self.ax[2].at(i).abs() * self.half.2;
        V(r(0), r(1), r(2))
    }
}

struct Node { lo: V, hi: V, left: u32, n: u32 }
pub struct Tree { nodes: Vec<Node>, pub things: Vec<Thing> }

impl Tree {
    pub fn new(things: Vec<Thing>) -> Tree {
        let boxes: Vec<(V, V)> = things.iter().map(|t| { let r = t.reach(); (t.at - r, t.at + r) }).collect();
        let mut order: Vec<u32> = (0..things.len() as u32).collect();
        let mut nodes = vec![Node { lo: V::default(), hi: V::default(), left: 0, n: 0 }];
        let mut todo = vec![(0usize, 0usize, things.len())];
        while let Some((me, a, b)) = todo.pop() {
            let (mut lo, mut hi) = (V(1e9, 1e9, 1e9), V(-1e9, -1e9, -1e9));
            let (mut cl, mut ch) = (lo, hi);
            for &i in &order[a..b] { let q = boxes[i as usize]; lo = lo.min(q.0); hi = hi.max(q.1); let c = things[i as usize].at; cl = cl.min(c); ch = ch.max(c); }
            nodes[me].lo = lo; nodes[me].hi = hi;
            if b - a <= 3 { nodes[me].left = a as u32; nodes[me].n = (b - a) as u32; continue; }
            let d = ch - cl;
            let k = if d.0 > d.1 && d.0 > d.2 { 0 } else if d.1 > d.2 { 1 } else { 2 };
            let m = (a + b) / 2;
            order[a..b].select_nth_unstable_by(m - a, |x, y| things[*x as usize].at.at(k).total_cmp(&things[*y as usize].at.at(k)));
            let l = nodes.len();
            nodes.push(Node { lo, hi, left: 0, n: 0 }); nodes.push(Node { lo, hi, left: 0, n: 0 });
            nodes[me].left = l as u32; nodes[me].n = 0;
            todo.push((l, a, m)); todo.push((l + 1, m, b));
        }
        let things = order.iter().map(|&i| things[i as usize].clone()).collect();
        Tree { nodes, things }
    }

    /// Nearest hit: distance, which thing, its own-space point and normal.
    pub fn hit(&self, o: V, d: V, far: f32, any: bool) -> Option<(f32, usize, V, V)> {
        if self.things.is_empty() { return None; }
        let inv = V(1.0 / d.0, 1.0 / d.1, 1.0 / d.2);
        let gate = |n: &Node, best: f32| {
            let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
            let (l, h) = (a.min(b), a.max(b));
            let t0 = l.0.max(l.1).max(l.2).max(0.0);
            (t0 <= h.0.min(h.1).min(h.2).min(best)).then_some(t0)
        };
        let mut best = far;
        let mut out = None;
        let mut st = [0u32; 64];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let node = &self.nodes[st[n] as usize];
            if gate(node, best).is_none() { continue; }
            if node.n == 0 {
                let (l, r) = (node.left, node.left + 1);
                match (gate(&self.nodes[l as usize], best), gate(&self.nodes[r as usize], best)) {
                    (Some(a), Some(b)) => { let (x, y) = if a < b { (l, r) } else { (r, l) }; st[n] = y; st[n + 1] = x; n += 2; }
                    (Some(_), None) => { st[n] = l; n += 1; }
                    (None, Some(_)) => { st[n] = r; n += 1; }
                    _ => {}
                }
                continue;
            }
            for i in node.left as usize..(node.left + node.n) as usize {
                let t = &self.things[i];
                let p = o - t.at;
                if t.ball {
                    let (b, c) = (p.dot(d), p.dot(p) - t.half.0 * t.half.0);
                    let q = b * b - c;
                    if q > 0.0 {
                        let s = -b - q.sqrt();
                        if s > 1e-4 && s < best { best = s; let g = p + d * s; let g2 = V(g.dot(t.ax[0]), g.dot(t.ax[1]), g.dot(t.ax[2])); out = Some((s, i, g2, g2.norm())); if any { return out; } }
                    }
                    continue;
                }
                let lo = V(p.dot(t.ax[0]), p.dot(t.ax[1]), p.dot(t.ax[2]));
                let ld = V(d.dot(t.ax[0]), d.dot(t.ax[1]), d.dot(t.ax[2]));
                let (mut a, mut b, mut k) = (-1e9f32, 1e9f32, 0);
                for j in 0..3 {
                    let iv = 1.0 / ld.at(j);
                    let (x, y) = ((-t.half.at(j) - lo.at(j)) * iv, (t.half.at(j) - lo.at(j)) * iv);
                    let (x, y) = if x < y { (x, y) } else { (y, x) };
                    if x > a { a = x; k = j; }
                    b = b.min(y);
                }
                if a <= b && a > 1e-4 && a < best {
                    best = a;
                    let q = lo + ld * a;
                    let s = -ld.at(k).signum();
                    out = Some((a, i, q, V(if k == 0 { s } else { 0.0 }, if k == 1 { s } else { 0.0 }, if k == 2 { s } else { 0.0 })));
                    if any { return out; }
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
pub struct Eye { pub at: V, pub to: V, pub fov: f32, pub lens: f32, pub focus: f32 }

pub struct Puff { pub at: V, pub r: f32, pub thick: f32, pub seed: u32 }

#[derive(Clone, Copy)]
pub struct Light {
    pub sun: V, pub sunc: V, pub low: V, pub high: V,
    /// Colour of the floor, or none for a scene in empty space.
    pub floor: Option<V>, pub shine: f32, pub expose: f32,
}

impl Light {
    pub fn sky(&self, d: V) -> V {
        let t = d.2.max(0.0).powf(0.45);
        let s = d.dot(self.sun).max(0.0);
        self.low.lerp(self.high, t) + self.sunc * (0.05 * s.powi(12) + 0.02 * s.powi(3))
    }
}

struct Got { n: V, col: V, glow: V, spec: f32, p: V, pic: bool }

fn face(t: &Thing, q: V, n: V, pics: &[Pic]) -> Option<V> {
    let (f, flip) = if n.1 < -0.5 { (t.front?, false) } else if n.1 > 0.5 { (t.back?, true) } else { return None };
    let mut u = q.0 / t.half.0 * 0.5 + 0.5;
    if flip { u = 1.0 - u; }
    let v = 0.5 - q.2 / t.half.2 * 0.5;
    Some(pics[f.pic].at(mix(f.uv[0], f.uv[2], u), mix(f.uv[1], f.uv[3], v)))
}

fn surface(t: &Thing, p: V, q: V, n: V, pics: &[Pic], fine: bool) -> Got {
    let own = V(rnd(t.seed) * 40.0, rnd(t.seed ^ 77) * 40.0, 0.0);
    let mut col = t.col;
    let mut nn = n;
    let mut spec = 0.04;
    let mut glow = V::default();
    match t.stuff {
        Stuff::Screen => {
            let c = face(t, q, n, pics).or_else(|| {
                // the rim takes the colour of the picture's edge
                let m = if t.front.is_some() { V(n.0, -1.0, n.2) } else { V(n.0, 1.0, n.2) };
                face(t, q, V(0.0, m.1, 0.0), pics).map(|c| c * 0.55)
            });
            if let Some(c) = c { col = c; glow = c * t.glow; col = col * (1.0 - t.glow); }
            spec = 0.05;
        }
        Stuff::Brick | Stuff::Stone => {
            let g = fbm((q + own) * 38.0, 4);
            let big = fbm((q + own) * 7.0, 3);
            col = col * (0.62 + 0.75 * g) * (0.75 + 0.5 * big);
            let e = 0.004;
            let f = |v: V| fbm((v + own) * 60.0, 2);
            let b = if fine { f(q) } else { 0.0 };
            if fine { nn = n + V(b - f(q + V(e, 0.0, 0.0)), b - f(q + V(0.0, e, 0.0)), b - f(q + V(0.0, 0.0, e))) * 0.9; }
        }
        Stuff::Steel => {
            let r = fbm((q + own) * 6.0, 4);
            col = col.lerp(V(0.20, 0.085, 0.035), ramp(0.45, 0.62, r));
            spec = mix(0.5, 0.05, ramp(0.4, 0.6, r));
        }
    }
    if fine && !t.ball && t.stuff != Stuff::Screen {
        // worn edges: near an edge the surface leans over to the next face
        for j in 0..3 {
            if n.at(j).abs() > 0.5 { continue; }
            let w = 0.007 + 0.006 * noise((q + own) * 30.0);
            let k = ((q.at(j).abs() - (t.half.at(j) - w)) / w).max(0.0);
            let s = q.at(j).signum() * k * 0.9;
            nn += V(if j == 0 { s } else { 0.0 }, if j == 1 { s } else { 0.0 }, if j == 2 { s } else { 0.0 });
            col = col * (1.0 + 0.25 * k);
        }
    }
    let w = |v: V| t.ax[0] * v.0 + t.ax[1] * v.1 + t.ax[2] * v.2;
    Got { n: w(nn).norm(), col, glow, spec, p: p + w(n) * 2e-4, pic: t.stuff == Stuff::Screen }
}

fn floor(o: V, d: V, l: &Light) -> Option<(f32, Got)> {
    let c = l.floor?;
    if d.2 > -1e-5 { return None; }
    let t = -o.2 / d.2;
    if t < 0.0 || t > 400.0 { return None; }
    let p = o + d * t;
    let f = (12.0 / t).clamp(0.05, 1.0);
    let g = fbm(p * 26.0, 3) * f + 0.5 * (1.0 - f);
    let big = fbm(p * 0.7, 4);
    let wet = ramp(0.42, 0.58, big);
    let e = 0.01;
    let h = |v: V| fbm(v * 22.0, 2);
    let b = h(p);
    let n = V(b - h(p + V(e, 0.0, 0.0)), b - h(p + V(0.0, e, 0.0)), 1.0).lerp(V(0.0, 0.0, 1.0), 1.0 - 0.35 * f * (1.0 - wet * 0.7)).norm();
    Some((t, Got { n, col: c * (0.55 + 0.9 * g) * mix(1.0, 0.7, wet), glow: V::default(), spec: l.shine * mix(0.35, 1.0, wet), p: p + V(0.0, 0.0, 2e-4), pic: false }))
}

fn look(tree: &Tree, l: &Light, pics: &[Pic], o: V, d: V, far: f32, fine: bool) -> Option<(f32, Got)> {
    let f = floor(o, d, l);
    let best = f.as_ref().map_or(far, |f| f.0.min(far));
    match tree.hit(o, d, best, false) {
        Some((t, i, q, n)) => Some((t, surface(&tree.things[i], o + d * t, q, n, pics, fine))),
        None => f.filter(|f| f.0 < far),
    }
}

fn around(n: V, dice: &mut Dice) -> V {
    let (a, z) = (dice.f() * std::f32::consts::TAU, dice.f() * 2.0 - 1.0);
    let r = (1.0 - z * z).max(0.0).sqrt();
    (n + V(r * a.cos(), r * a.sin(), z) * 0.999).norm()
}

fn sun(tree: &Tree, l: &Light, g: &Got, dice: &mut Dice) -> V {
    let s = (l.sun + V(dice.f() - 0.5, dice.f() - 0.5, dice.f() - 0.5) * 0.045).norm();
    let c = g.n.dot(s);
    if c <= 0.0 || tree.hit(g.p, s, 1e6, true).is_some() { return V::default(); }
    l.sunc * c
}

fn light(tree: &Tree, l: &Light, pics: &[Pic], o: V, d: V, dice: &mut Dice) -> (V, f32) {
    let Some((t, g)) = look(tree, l, pics, o, d, 1e6, true) else { return (l.sky(d), 1e6) };
    let mut c = g.glow + g.col * sun(tree, l, &g, dice);
    let a = around(g.n, dice);
    // pictures glow by themselves, so what else falls on them can be a guess
    let plain = g.pic;
    if plain { c += g.col * l.sky(a) * 0.8; } else { c += g.col * match look(tree, l, pics, g.p, a, 30.0, false) {
        None => l.sky(a),
        Some((_, h)) => h.glow + h.col * (sun(tree, l, &h, dice) + l.low.lerp(l.high, 0.5) * 0.35),
    }; }
    // what it mirrors
    let r = d - g.n * (2.0 * d.dot(g.n));
    let fr = g.spec + (1.0 - g.spec) * (1.0 + d.dot(g.n)).clamp(0.0, 1.0).powi(5) * g.spec.sqrt();
    if fr > if plain { 0.09 } else { 0.02 } {
        let r = (r + V(dice.f() - 0.5, dice.f() - 0.5, dice.f() - 0.5) * 0.09).norm();
        let m = match look(tree, l, pics, g.p, r, 1e6, false) {
            None => l.sky(r),
            Some((_, h)) => h.glow + h.col * (sun(tree, l, &h, dice) + l.low.lerp(l.high, 0.5) * 0.5),
        };
        c = c.lerp(m, fr);
    }
    // far floor goes over into the sky
    let haze = 1.0 - (-t / 140.0).exp();
    (if l.floor.is_some() { c.lerp(l.sky(V(d.0, d.1, 0.0).norm()), haze) } else { c }, t)
}

pub struct Shot<'a> { pub trees: Vec<Tree>, pub eyes: Vec<Eye>, pub light: Light, pub pics: &'a [Pic], pub puffs: Vec<Puff>, pub spp: u32 }

/// Draws one frame as 8-bit RGB. Each eye is one moment of the open shutter; when only the eye moves, one
/// tree serves them all.
pub fn draw(shot: &Shot, w: usize, h: usize, frame: u32) -> Vec<u8> {
    let cams: Vec<(V, V, V, V, Eye)> = shot.eyes.iter().map(|e| {
        let f = (e.to - e.at).norm();
        let r = f.cross(V(0.0, 0.0, 1.0)).norm();
        (e.at, f, r, r.cross(f), *e)
    }).collect();
    let asp = w as f32 / h as f32;
    let mut hdr = vec![(V::default(), 0f32); w * h];
    hdr.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let mut dice = Dice(hash((y * w + x) as u32 ^ frame.wrapping_mul(0x9e37_79b9)));
            let (mut s, mut z) = (V::default(), 0.0);
            let k = shot.eyes.len() as u32;
            for i in 0..shot.spp {
                let m = (i % k) as usize;
                let (at, f, r, u, e) = &cams[m];
                let gx = ((i as f32 + dice.f()) / shot.spp as f32 + x as f32) / w as f32 * 2.0 - 1.0;
                let gy = 1.0 - (((i as f32 * 0.618_034).fract() + dice.f() / shot.spp as f32).fract() + y as f32) / h as f32 * 2.0;
                let th = (e.fov.to_radians() * 0.5).tan();
                let mut d = (*f + *r * (gx * th) + *u * (gy * th / asp)).norm();
                let mut o = *at;
                if e.lens > 0.0 {
                    let p = o + d * (e.focus / d.dot(*f));
                    let (a, q) = (dice.f() * std::f32::consts::TAU, dice.f().sqrt() * e.lens);
                    o = o + *r * (a.cos() * q) + *u * (a.sin() * q);
                    d = (p - o).norm();
                }
                let (c, t) = light(&shot.trees[m % shot.trees.len()], &shot.light, shot.pics, o, d, &mut dice);
                let top = 12.0; // no fireflies
                s += V(c.0.min(top), c.1.min(top), c.2.min(top));
                z += t.min(200.0);
            }
            *out = (s * (1.0 / shot.spp as f32), z / shot.spp as f32);
        }
    });
    if !shot.puffs.is_empty() { dust(shot, &cams[0], &mut hdr, w, h); }
    let mut px = vec![0u8; w * h * 3];
    px.par_chunks_mut(3).zip(hdr.par_iter()).enumerate().for_each(|(i, (p, (c, _)))| {
        let n = (rnd(i as u32 ^ frame.wrapping_mul(7919)) - 0.5) / 255.0;
        for k in 0..3 { p[k] = ((tone(c.at(k) * shot.light.expose, shot.light.floor.is_some()) + n).clamp(0.0, 1.0) * 255.0 + 0.5) as u8; }
    });
    px
}

/// Film curve for lit scenes; plain for pictures, so a shot in pieces matches the shot itself.
fn tone(x: f32, film: bool) -> f32 {
    let y = if film { (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14) } else { x };
    y.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

/// Dust is soft, so it is worked out at half size and laid over the full picture.
fn dust(shot: &Shot, cam: &(V, V, V, V, Eye), hdr: &mut [(V, f32)], w: usize, h: usize) {
    let (at, f, r, u, e) = *cam;
    let (lw, lh) = (w / 2, h / 2);
    let th = (e.fov.to_radians() * 0.5).tan();
    let sc = lw as f32 * 0.5 / th;
    let mut list: Vec<(f32, f32, f32, f32, &Puff)> = shot.puffs.iter().filter_map(|p| {
        let q = p.at - at;
        let z = q.dot(f);
        (z > 0.5).then(|| (z, lw as f32 * 0.5 + q.dot(r) / z * sc, lh as f32 * 0.5 - q.dot(u) / z * sc, p.r / z * sc, p))
    }).collect();
    list.sort_by(|a, b| b.0.total_cmp(&a.0));
    let l = &shot.light;
    let lit = (l.sunc * 0.42 + l.low.lerp(l.high, 0.4) * 0.8) * V(0.50, 0.37, 0.29);
    let mut low = vec![(V::default(), 1f32); lw * lh];
    {
        let hdr = &*hdr;
        low.par_chunks_mut(lw).enumerate().for_each(|(y, row)| {
            for &(z, cx, cy, rad, p) in &list {
                let dy = (y as f32 - cy) / rad;
                if dy.abs() > 1.0 { continue; }
                let half = (1.0 - dy * dy).sqrt() * rad;
                let (a, b) = ((cx - half).max(0.0) as usize, ((cx + half).max(0.0) as usize).min(lw));
                let own = V(rnd(p.seed) * 50.0, dy * 1.6 + rnd(p.seed ^ 9) * 50.0, p.r * 0.7);
                for (x, px) in row.iter_mut().enumerate().take(b).skip(a) {
                    let dx = (x as f32 - cx) / rad;
                    let d2 = dx * dx + dy * dy;
                    if d2 >= 1.0 { continue; }
                    let own = own + V(dx * 1.6, 0.0, 0.0);
                    let g = (1.0 - d2).powi(2) * ramp(0.22, 0.75, cloud(own) + 0.12);
                    let deep = hdr[(y * 2 * w + x * 2).min(hdr.len() - 1)].1;
                    let k = 1.0 - (-p.thick * g * ((deep - z) / p.r + 0.5).clamp(0.0, 1.0)).exp();
                    if k < 0.002 { continue; }
                    let shade = 0.45 + 0.5 * (-dy) + 0.75 * cloud(own * 1.7);
                    px.0 = px.0.lerp(lit * shade, k);
                    px.1 *= 1.0 - k;
                }
            }
        });
    }
    hdr.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let v = (y as f32 * 0.5 - 0.25).clamp(0.0, lh as f32 - 1.001);
        for (x, px) in row.iter_mut().enumerate() {
            let q = (x as f32 * 0.5 - 0.25).clamp(0.0, lw as f32 - 1.001);
            let (i, j, s, t) = (q as usize, v as usize, q.fract(), v.fract());
            let g = |i: usize, j: usize| low[j * lw + i];
            let (a, b, c, d) = (g(i, j), g(i + 1, j), g(i, j + 1), g(i + 1, j + 1));
            px.0 = px.0 * mix(mix(a.1, b.1, s), mix(c.1, d.1, s), t) + a.0.lerp(b.0, s).lerp(c.0.lerp(d.0, s), t);
        }
    });
}
