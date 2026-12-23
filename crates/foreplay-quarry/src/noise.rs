// SPDX-License-Identifier: MPL-2.0
//! Seeded random numbers and gradient noise. Integer hashing and plain arithmetic only, so a
//! seed gives the same rock on every machine.

use bevy_math::Vec3;

/// SplitMix64.
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x51_7C_C1_B7_27_22_0A_95)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, 1)`.
    pub fn f(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 16_777_216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    /// Uniform in `[-1, 1)`.
    pub fn s(&mut self) -> f32 {
        self.f() * 2.0 - 1.0
    }
    /// Uniform direction.
    pub fn dir(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(self.s(), self.s(), self.s());
            let l = v.length_squared();
            if l > 1e-3 && l <= 1.0 {
                return v / l.sqrt();
            }
        }
    }
    /// A place in the noise far from any other.
    pub fn offset(&mut self) -> Vec3 {
        Vec3::new(self.f(), self.f(), self.f()) * 211.0
    }
}

pub(crate) fn hash(x: i32, y: i32, z: i32) -> u32 {
    let mut h = (x as u32)
        .wrapping_mul(0x8DA6_B343)
        .wrapping_add((y as u32).wrapping_mul(0xD816_3841))
        .wrapping_add((z as u32).wrapping_mul(0xCB1A_B31F));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// Gradient noise, about `-1..1`, wavelength 1.
#[must_use]
pub fn noise(p: Vec3) -> f32 {
    let f = p.floor();
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let r = p - f;
    let u = r * r * r * (r * (r * 6.0 - Vec3::splat(15.0)) + Vec3::splat(10.0));
    let g = |i: i32, j: i32, k: i32| {
        let d = r - Vec3::new(i as f32, j as f32, k as f32);
        let h = hash(x + i, y + j, z + k);
        // the twelve edge directions of a cube
        let (a, b) = match h % 3 {
            0 => (d.x, d.y),
            1 => (d.y, d.z),
            _ => (d.z, d.x),
        };
        let a = if h & 0x100 == 0 { a } else { -a };
        a + if h & 0x200 == 0 { b } else { -b }
    };
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = l(g(0, 0, 0), g(1, 0, 0), u.x);
    let x10 = l(g(0, 1, 0), g(1, 1, 0), u.x);
    let x01 = l(g(0, 0, 1), g(1, 0, 1), u.x);
    let x11 = l(g(0, 1, 1), g(1, 1, 1), u.x);
    l(l(x00, x10, u.y), l(x01, x11, u.y), u.z)
}

/// Octaves of [`noise`], each half as long and `gain` as strong.
#[must_use]
pub fn fbm(mut p: Vec3, octaves: u32, gain: f32) -> f32 {
    let (mut a, mut s) = (1.0, 0.0);
    for _ in 0..octaves {
        s += a * noise(p);
        a *= gain;
        // turn each octave so the lattices do not line up
        p = Vec3::new(
            1.6 * p.y + 1.2 * p.z,
            -1.6 * p.x + 0.72 * p.y - 0.96 * p.z,
            -1.2 * p.x - 0.96 * p.y + 1.28 * p.z,
        ) + Vec3::splat(17.3);
    }
    s
}

/// One random number per cell of a line.
#[must_use]
pub fn cell(i: i32, salt: u32) -> f32 {
    (hash(i, salt as i32, 7919) >> 8) as f32 / 16_777_216.0
}

#[must_use]
pub fn smooth(a: f32, b: f32, t: f32) -> f32 {
    let t = ((t - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
