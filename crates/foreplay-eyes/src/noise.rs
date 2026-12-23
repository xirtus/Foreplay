// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Small deterministic noise helpers (hash, value noise, fbm, a seeded RNG).

/// 32-bit integer hash (lowbias32 style).
#[must_use]
pub fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Hash of a lattice point to 0..1.
#[must_use]
pub fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash(
        (x as u32).wrapping_mul(0x9e37_79b1)
            ^ hash((y as u32).wrapping_mul(0x85eb_ca77) ^ hash((z as u32) ^ seed)),
    );
    (h >> 8) as f32 / 16_777_216.0
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Value noise in -1..1. `period_x` (if non-zero) wraps x, so noise around
/// an angle closes seamlessly.
#[must_use]
pub fn value_noise(x: f32, y: f32, z: f32, period_x: i32, seed: u32) -> f32 {
    let (xi, yi, zi) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
    let (fx, fy, fz) = (
        fade(x - xi as f32),
        fade(y - yi as f32),
        fade(z - zi as f32),
    );
    let wrap = |v: i32| {
        if period_x > 0 {
            v.rem_euclid(period_x)
        } else {
            v
        }
    };
    let c = |dx: i32, dy: i32, dz: i32| hash3(wrap(xi + dx), yi + dy, zi + dz, seed);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), fx);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), fx);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), fx);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), fx);
    lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz) * 2.0 - 1.0
}

/// Fractal value noise, roughly -1..1; x wraps with `period_x` at octave 0.
#[must_use]
pub fn fbm(x: f32, y: f32, z: f32, period_x: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, 1.0);
    for o in 0..octaves {
        let p = if period_x > 0 { period_x * f as i32 } else { 0 };
        sum += amp * value_noise(x * f, y * f, z * f, p, seed.wrapping_add(o * 0x1000_193));
        norm += amp;
        amp *= 0.5;
        f *= 2.0;
    }
    sum / norm
}

/// Hermite smoothstep from `a` to `b` (either order).
#[must_use]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Small seeded generator (PCG32).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// New generator from a seed.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut r = Self(u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d);
        r.next_u32();
        r
    }
    /// Next 32 random bits.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let xs = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xs.rotate_right(rot)
    }
    /// Uniform 0..1.
    pub fn f(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
    /// Uniform in a..b.
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    /// Roughly normal (sum of uniforms), mean 0, sd 1.
    pub fn normal(&mut self) -> f32 {
        (self.f() + self.f() + self.f() + self.f() - 2.0) * 1.732
    }
}
