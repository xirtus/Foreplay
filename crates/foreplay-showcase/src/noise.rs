//! Deterministic value/gradient noise used to shape the island (CPU side).

use bevy_math::Vec2;

#[inline]
fn hash2(ix: i32, iz: i32, seed: u32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(0x8da6_b343) ^ (iz as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

#[inline]
fn grad(ix: i32, iz: i32, seed: u32) -> Vec2 {
    let a = (hash2(ix, iz, seed) & 0xffff) as f32 / 65536.0 * std::f32::consts::TAU;
    Vec2::new(a.cos(), a.sin())
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Gradient noise in roughly [-0.7, 0.7].
pub fn perlin(p: Vec2, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let (ix, iz) = (i.x as i32, i.y as i32);
    let g00 = grad(ix, iz, seed).dot(f);
    let g10 = grad(ix + 1, iz, seed).dot(f - Vec2::new(1.0, 0.0));
    let g01 = grad(ix, iz + 1, seed).dot(f - Vec2::new(0.0, 1.0));
    let g11 = grad(ix + 1, iz + 1, seed).dot(f - Vec2::new(1.0, 1.0));
    let u = quintic(f.x);
    let v = quintic(f.y);
    let a = g00 + (g10 - g00) * u;
    let b = g01 + (g11 - g01) * u;
    a + (b - a) * v
}

/// Fractal sum, normalised to roughly [-1, 1].
pub fn fbm(p: Vec2, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut norm = 0.0;
    let mut q = p;
    for o in 0..octaves {
        sum += perlin(q, seed.wrapping_add(o * 101)) * amp;
        norm += amp;
        amp *= 0.5;
        // rotate to break grid alignment
        q = Vec2::new(q.x * 1.6 - q.y * 1.2, q.x * 1.2 + q.y * 1.6);
    }
    sum / norm * 1.6
}

/// Ridged fractal in [0, 1]: sharp crests, used for cliff buttresses and rock.
pub fn ridged(p: Vec2, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut q = p;
    let mut prev = 1.0;
    for o in 0..octaves {
        let n = 1.0 - (perlin(q, seed.wrapping_add(o * 77)) * 1.4).abs();
        let n = n * n * prev;
        prev = n;
        sum += n * amp;
        amp *= 0.5;
        q = Vec2::new(q.x * 1.7 - q.y * 1.1, q.x * 1.1 + q.y * 1.7);
    }
    sum.clamp(0.0, 1.0)
}

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
