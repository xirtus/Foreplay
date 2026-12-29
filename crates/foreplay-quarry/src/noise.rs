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
    let x0 = (x as u32).wrapping_mul(0x8DA6_B343);
    let x1 = (x.wrapping_add(1) as u32).wrapping_mul(0x8DA6_B343);
    let y0 = (y as u32).wrapping_mul(0xD816_3841);
    let y1 = (y.wrapping_add(1) as u32).wrapping_mul(0xD816_3841);
    let z0 = (z as u32).wrapping_mul(0xCB1A_B31F);
    let z1 = (z.wrapping_add(1) as u32).wrapping_mul(0xCB1A_B31F);
    let (rx, ry, rz) = (r.x, r.y, r.z);
    let (rx1, ry1, rz1) = (rx - 1.0, ry - 1.0, rz - 1.0);
    #[inline(always)]
    fn grad(hx: u32, hy: u32, hz: u32, dx: f32, dy: f32, dz: f32) -> f32 {
        let mut h = hx.wrapping_add(hy).wrapping_add(hz);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297A_2D39);
        h ^= h >> 15;
        let (a, b) = match h % 3 {
            0 => (dx, dy),
            1 => (dy, dz),
            _ => (dz, dx),
        };
        let a = if h & 0x100 == 0 { a } else { -a };
        a + if h & 0x200 == 0 { b } else { -b }
    }
    #[inline(always)]
    fn lerp(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }
    let x00 = lerp(
        grad(x0, y0, z0, rx, ry, rz),
        grad(x1, y0, z0, rx1, ry, rz),
        u.x,
    );
    let x10 = lerp(
        grad(x0, y1, z0, rx, ry1, rz),
        grad(x1, y1, z0, rx1, ry1, rz),
        u.x,
    );
    let x01 = lerp(
        grad(x0, y0, z1, rx, ry, rz1),
        grad(x1, y0, z1, rx1, ry, rz1),
        u.x,
    );
    let x11 = lerp(
        grad(x0, y1, z1, rx, ry1, rz1),
        grad(x1, y1, z1, rx1, ry1, rz1),
        u.x,
    );
    lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z)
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
