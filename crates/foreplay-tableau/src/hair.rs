// SPDX-License-Identifier: MPL-2.0
//! Hair the way painters see it: locks, each with its own light and its own threads.

use crate::cloth::{Dressed, Near};
use crate::stage::Thing;
use bevy_math::{Mat3, Vec3, vec3};
use foreplay_anatomy::pose::bone_index;
use foreplay_people::{Person, basis::Basis};
use foreplay_persona::scalp_hair::scalp_weight;

/// A cut.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cut {
    /// How far the hair reaches from the level of the chin, metres; negative is shorter.
    pub long: f32,
    /// Length of the beard at the chin, metres; 0 for none.
    pub beard: f32,
    /// How wavy, 0 to 1.
    pub wave: f32,
    /// Lies flat under a veil.
    pub under: bool,
    /// How thick it lies, 1 is usual.
    pub full: f32,
    /// Colour.
    pub colour: Vec3,
    /// Number of the head.
    pub seed: u32,
}

impl Default for Cut {
    fn default() -> Self {
        Self { long: 0.14, beard: 0.0, wave: 0.6, under: false, full: 1.0, colour: vec3(0.42, 0.26, 0.13), seed: 1 }
    }
}

struct Dice(u32);
impl Dice {
    fn roll(&mut self, a: f32, b: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        a + (b - a) * (self.0 >> 8) as f32 / 16_777_216.0
    }
}

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Where a beard grows on the mean head, in centimetres.
#[must_use]
pub fn beard_weight(p: Vec3) -> f32 {
    let x = p.x.abs();
    let top = 154.0 + 5.2 * step(3.2, 7.0, x);
    let low = 149.6 + 2.8 * step(1.0, 7.0, x);
    let jaw = step(top + 0.4, top - 0.4, p.y) * step(low - 0.5, low + 0.5, p.y) * step(2.6, 4.2, p.z);
    let lip = step(156.5, 156.8, p.y) * step(158.0, 157.4, p.y) * step(3.6, 2.8, x) * step(11.0, 12.0, p.z);
    let sides = step(2.6, 3.0, x) * step(4.2, 3.4, x) * step(153.5, 154.5, p.y) * step(157.4, 156.6, p.y) * step(9.0, 10.0, p.z);
    jaw.max(lip).max(sides)
}

/// How much of a place on the mean head is lip, in centimetres.
#[must_use]
pub fn lips(p: Vec3) -> f32 {
    let x = p.x.abs() / 2.6;
    let bow = 1.0 - 0.18 * step(0.22, 0.0, x);
    let up = (p.y - 155.76) / (0.92 * bow * (1.0 - x * x).max(0.01));
    let low = (155.76 - p.y) / (1.15 * (1.0 - x * x).max(0.01));
    step(1.15, 0.85, up.max(low)) * step(11.0, 12.0, p.z)
}

fn lock(out: &mut Thing, path: &[Vec3], ups: &[Vec3], wide: f32, colour: Vec3, d: &mut Dice) {
    const N: usize = 19;
    let n = path.len();
    let first = out.at.len() as u32;
    let threads: [f32; N] = std::array::from_fn(|_| d.roll(0.25, 1.45));
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let along = (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::NEG_Y);
        let side = along.cross(ups[i]).normalize_or(along.any_orthonormal_vector());
        let up = side.cross(along);
        // thin at the root, full in the middle, a point at the end
        let w = wide * (0.35 + 0.65 * step(0.0, 0.25, t)) * (1.0 - step(0.55, 1.0, t) * 0.82);
        for (k, thread) in threads.iter().enumerate() {
            let a = (k as f32 / (N - 1) as f32 - 0.5) * std::f32::consts::PI;
            let ridge = 1.0 + 0.10 * if k % 2 == 0 { 1.0 } else { -1.0 };
            out.at.push(path[i] + side * (a.sin() * w * 0.5) + up * (a.cos() * w * 0.17 * ridge));
            out.normals.push((side * a.sin() + up * (a.cos() + 0.15) + side * (threads[(k + 1) % N] - thread) * 0.9).normalize_or(up));
            out.tint.push(colour * *thread);
        }
    }
    for i in 0..n as u32 - 1 {
        for k in 0..N as u32 - 1 {
            let a = first + i * N as u32 + k;
            let b = a + N as u32;
            out.tris.extend([[a, b, a + 1], [a + 1, b, b + 1]]);
        }
    }
}

/// Combs hair and beard on someone who is already dressed.
#[must_use]
pub fn comb(who: &Person, d: &Dressed, cut: &Cut) -> Thing {
    let mut dice = Dice(cut.seed.wrapping_mul(2_654_435_761) | 1);
    let rest: Vec<Vec3> = Basis::builtin().base.iter().map(|p| Vec3::from(*p) * 100.0).collect();
    let head = Mat3::from_cols_array(&{
        let m = &d.bones[bone_index(&who.anatomy, "skull").unwrap_or(0)];
        [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]]
    });
    let k = who.height_m / 1.75;
    let mid = crate::cast::head_of(who, d).0;
    let near: Vec<(Near, &[Vec3], &[Vec3])> = std::iter::once((&d.skin.at, &d.skin.normals)).chain(d.clothes.iter().filter(|_| !cut.under).map(|c| (&c.at, &c.normals))).map(|(a, n)| (Near::new(a, 0.035), a.as_slice(), n.as_slice())).collect();
    let mut out = Thing { both: true, ..Thing::default() };
    let roots = |weight: &dyn Fn(Vec3) -> f32, gap: f32, dice: &mut Dice| {
        let faces: Vec<&[u32; 3]> = d.skin.tris.iter().filter(|t| t.iter().all(|i| weight(rest[*i as usize]) > 0.35)).collect();
        let mut got: Vec<(Vec3, Vec3, Vec3)> = Vec::new();
        for _ in 0..9000 {
            if faces.is_empty() {
                break;
            }
            let t = faces[(dice.roll(0.0, faces.len() as f32) as usize).min(faces.len() - 1)];
            let (mut u, mut v) = (dice.roll(0.0, 1.0), dice.roll(0.0, 1.0));
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let mix = |a: &[Vec3]| a[t[0] as usize] * (1.0 - u - v) + a[t[1] as usize] * u + a[t[2] as usize] * v;
            let r = mix(&rest);
            if weight(r) > 0.45 && got.iter().all(|g| g.0.distance_squared(r) > gap * gap) {
                got.push((r, mix(&d.skin.at), mix(&d.skin.normals).normalize_or(Vec3::Y)));
            }
        }
        got
    };
    let ds = 0.007 * k;
    let mut grow = |r: Vec3, p: Vec3, n: Vec3, long: f32, first: Vec3, lay: f32, wide: f32, hang: f32, wave: f32, beard: bool, dice: &mut Dice| {
        let (mut path, mut ups) = (vec![p], vec![n]);
        let mut dir = (first + n * 0.35).normalize();
        let mut up = n;
        let phase = r.y * 0.55 + r.z * 0.35 + r.x.signum() * r.x * 0.25 + dice.roll(-0.7, 0.7);
        let (stray, turns) = (dice.roll(-0.12, 0.12), dice.roll(0.055, 0.085));
        let mut p = p;
        let steps = (long / ds) as usize;
        for i in 0..steps.max(4) {
            let s = i as f32 * ds;
            let comb = first.lerp(Vec3::NEG_Y, step(0.0, hang, s));
            let side = dir.cross(up).normalize_or(Vec3::X);
            let sway = side * ((phase + s / turns * std::f32::consts::TAU).cos() * wave * step(0.02, 0.10, s) * 0.55 + stray);
            dir = (dir * 0.62 + (comb + sway) * 0.38).normalize_or(dir);
            p += dir * ds;
            for (j, (near, at, nrm)) in near.iter().enumerate() {
                if let Some(q) = near.nearest(at, p) {
                    let (q, m) = (at[q as usize], nrm[q as usize]);
                    let off = (p - q).dot(m);
                    let want = if j == 0 { lay * step(-0.02, 0.05, s) + 0.002 } else { 0.006 + lay * 0.6 };
                    // hair lies on the head until it hangs free
                    if j == 0 && off > want && off < 0.04 {
                        p -= m * (off - want) * if cut.under { 0.7 } else { 0.35 * (1.0 - step(0.06, 0.13, s)) };
                    }
                    if off < want && off > -0.05 {
                        p += m * (want - off) * if j == 0 { 0.8 } else { 1.0 };
                        dir = (dir - m * dir.dot(m).min(0.0)).normalize_or(dir);
                        up = up.lerp(m, 0.4).normalize_or(m);
                    }
                }
            }
            // and leaves the face free
            if !beard {
                let mut q = head.transpose() * (p - mid) / k;
                let half = 0.071 - 0.012 * step(-0.02, -0.09, q.y);
                if q.z > 0.015 && q.y < 0.062 && q.y > -0.14 && q.x.abs() < half {
                    q.x = half * if r.x + 0.4 > 0.0 { 1.0 } else { -1.0 };
                    p = p.lerp(mid + head * q * k, 0.5);
                }
            }
            path.push(p);
            ups.push(up);
        }
        let c = cut.colour * dice.roll(0.8, 1.2);
        lock(&mut out, &path, &ups, wide, c, dice);
    };
    if cut.long > -0.5 {
        // broad locks below, thinner ones over them, single threads on top
        for (gap, over, wide, stray) in [(1.05, 0.0, [0.012, 0.020], 0.03), (0.95, 0.002, [0.007, 0.014], 0.05), (0.72, 0.0035, [0.0016, 0.0040], 0.07)] {
            for (r, p, n) in roots(&scalp_weight, gap, &mut dice) {
                let s = if r.x + 0.4 > 0.0 { 1.0 } else { -1.0 };
                let top = step(163.0, 171.0, r.y);
                // from the parting to the sides, behind the ears, down
                let way = head * vec3(s * (0.25 + 0.9 * top), -0.75 + 0.3 * top, -1.15 * step(0.0, 8.0, r.z) - 0.1);
                let way = (way - n * way.dot(n)).normalize_or(Vec3::NEG_Y);
                let long = ((r.y - 151.0) * 0.0125 + cut.long + dice.roll(-stray, stray)) * k;
                let lay = (0.003 + (0.012 * step(156.0, 171.0, r.y) + over) * cut.full) * k;
                if long > 0.02 {
                    grow(r, p, n, long, way, lay, dice.roll(wide[0], wide[1]) * k, 0.16, cut.wave, false, &mut dice);
                }
            }
        }
    }
    if cut.beard > 0.0 {
        for (r, p, n) in roots(&beard_weight, 0.55, &mut dice) {
            let x = r.x.abs();
            let lip = r.y > 155.8 && x < 3.8;
            let s = r.x.signum();
            let way = head * if lip { vec3(s * (0.55 + 0.22 * x), -0.6, 0.05) } else { vec3(-s * 0.10 * step(2.0, 6.0, x), -1.0, 0.42 * step(8.0, 13.0, r.z)) };
            let way = (way - n * way.dot(n) * 0.7).normalize_or(Vec3::NEG_Y);
            let long = if lip { 0.019 + 0.16 * cut.beard } else { cut.beard * (1.0 - 0.55 * step(1.5, 6.5, x)) + 0.012 + (r.y - 150.0) * 0.0035 } * k * dice.roll(0.8, 1.15);
            let lay = (0.002 + 0.0012 * (r.y - 149.0).clamp(0.0, 6.0)) * k;
            grow(r, p, n, long, way, lay, dice.roll(0.004, 0.011) * k, 0.10, cut.wave * 0.8, true, &mut dice);
        }
    }
    out
}
