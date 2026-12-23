// SPDX-License-Identifier: MPL-2.0
//! Small vectors, noise and easing.
use std::ops::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V(pub f32, pub f32, pub f32);

impl Add for V { type Output = V; fn add(self, o: V) -> V { V(self.0 + o.0, self.1 + o.1, self.2 + o.2) } }
impl Sub for V { type Output = V; fn sub(self, o: V) -> V { V(self.0 - o.0, self.1 - o.1, self.2 - o.2) } }
impl Mul<f32> for V { type Output = V; fn mul(self, s: f32) -> V { V(self.0 * s, self.1 * s, self.2 * s) } }
impl Mul for V { type Output = V; fn mul(self, o: V) -> V { V(self.0 * o.0, self.1 * o.1, self.2 * o.2) } }
impl Neg for V { type Output = V; fn neg(self) -> V { V(-self.0, -self.1, -self.2) } }
impl AddAssign for V { fn add_assign(&mut self, o: V) { *self = *self + o } }

impl V {
    pub fn dot(self, o: V) -> f32 { self.0 * o.0 + self.1 * o.1 + self.2 * o.2 }
    pub fn cross(self, o: V) -> V { V(self.1 * o.2 - self.2 * o.1, self.2 * o.0 - self.0 * o.2, self.0 * o.1 - self.1 * o.0) }
    pub fn len(self) -> f32 { self.dot(self).sqrt() }
    pub fn norm(self) -> V { self * (1.0 / self.len().max(1e-9)) }
    pub fn min(self, o: V) -> V { V(self.0.min(o.0), self.1.min(o.1), self.2.min(o.2)) }
    pub fn max(self, o: V) -> V { V(self.0.max(o.0), self.1.max(o.1), self.2.max(o.2)) }
    pub fn lerp(self, o: V, t: f32) -> V { self + (o - self) * t }
    pub fn at(self, i: usize) -> f32 { [self.0, self.1, self.2][i] }
}

/// Turn `v` by `a` about the unit vector `k`.
pub fn turn(v: V, k: V, a: f32) -> V {
    let (s, c) = a.sin_cos();
    v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c))
}

pub fn ease(t: f32) -> f32 { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
pub fn ramp(a: f32, b: f32, x: f32) -> f32 { ease((x - a) / (b - a)) }
pub fn mix(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }

pub fn hash(mut x: u32) -> u32 {
    x ^= x >> 16; x = x.wrapping_mul(0x7feb_352d); x ^= x >> 15; x = x.wrapping_mul(0x846c_a68b); x ^ (x >> 16)
}
pub fn rnd(x: u32) -> f32 { (hash(x) >> 8) as f32 / 16_777_216.0 }

pub struct Dice(pub u32);
impl Dice {
    pub fn f(&mut self) -> f32 { self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453); (hash(self.0) >> 8) as f32 / 16_777_216.0 }
}

const N: usize = 64;
/// Random values on a grid that repeats every 64 steps.
fn grid() -> &'static [f32] {
    static G: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    G.get_or_init(|| (0..(N * N * N) as u32).map(|i| rnd(i ^ 0x5bd1)).collect())
}
fn tri(g: &[f32], n: usize, p: V, soft: bool) -> f32 {
    let (x, y, z) = (p.0.floor(), p.1.floor(), p.2.floor());
    let s = |t: f32| if soft { t * t * (3.0 - 2.0 * t) } else { t };
    let (u, v, w) = (s(p.0 - x), s(p.1 - y), s(p.2 - z));
    let m = n - 1;
    let (x0, y0, z0) = (x as i32 as usize & m, y as i32 as usize & m, z as i32 as usize & m);
    let (x1, y1, z1) = ((x0 + 1) & m, (y0 + 1) & m, (z0 + 1) & m);
    let l = |j: usize, k: usize| { let r = (k * n + j) * n; mix(g[r + x0], g[r + x1], u) };
    mix(mix(l(y0, z0), l(y1, z0), v), mix(l(y0, z1), l(y1, z1), v), w)
}
pub fn noise(p: V) -> f32 { tri(grid(), N, p, true) }
/// Four layers of noise from a table, for smoke: repeats every 16 metres of its own space.
pub fn cloud(p: V) -> f32 {
    static G: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    const M: usize = 128;
    let g = G.get_or_init(|| {
        let mut o = vec![0.0; M * M * M];
        for (i, v) in o.iter_mut().enumerate() {
            let q = V((i % M) as f32, (i / M % M) as f32, (i / M / M) as f32) * (1.0 / 8.0);
            // each layer repeats with the table
            for (k, a) in [(1.0, 0.5), (2.0, 0.25), (4.0, 0.125), (8.0, 0.0625)] {
                let r = q * k;
                let n = (16.0 * k) as i32;
                let f = |x: f32, d: i32| ((x.floor() as i32 + d).rem_euclid(n)) as u32;
                let h = |i: i32, j: i32, l: i32| rnd(f(r.0, i) ^ (f(r.1, j) << 9) ^ (f(r.2, l) << 18) ^ ((k as u32) << 27));
                let (u, v2, w) = (ease(r.0.fract()), ease(r.1.fract()), ease(r.2.fract()));
                let e = |j, l| mix(h(0, j, l), h(1, j, l), u);
                *v += a * mix(mix(e(0, 0), e(1, 0), v2), mix(e(0, 1), e(1, 1), v2), w);
            }
        }
        o
    });
    tri(g, M, p * 8.0, false)
}
pub fn fbm(p: V, n: u32) -> f32 {
    let (mut s, mut a, mut q) = (0.0, 0.5, p);
    for _ in 0..n { s += a * noise(q); a *= 0.5; q = q * 2.03 + V(3.1, 1.7, 5.3); }
    s
}
