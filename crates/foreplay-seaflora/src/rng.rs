// SPDX-License-Identifier: MPL-2.0
//! Repeatable random numbers and smooth noise: the same seed always grows the same plant.

/// SplitMix64.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A generator of its own for part `n`, so that skipping a part changes no other.
    #[must_use]
    pub fn fork(&self, n: u64) -> Self {
        Self::new(
            self.0
                .wrapping_add(n.wrapping_mul(0xD6E8_FEB8_6659_FD93))
                .rotate_left(23),
        )
    }

    /// Even in [0, 1).
    pub fn f(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Even in [a, b).
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }

    /// Roughly normal, mean 0, spread about 1.
    pub fn gauss(&mut self) -> f32 {
        (self.f() + self.f() + self.f() - 1.5) * 2.0
    }
}

fn hash(i: i32, seed: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x8DA6_B343) ^ seed.wrapping_mul(0xCB1A_B31F);
    h = (h ^ (h >> 13)).wrapping_mul(0x5BD1_E995);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    ((h ^ (h >> 14)) & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Smooth noise along a line, in [-1, 1].
#[must_use]
pub fn wander(x: f32, seed: u32) -> f32 {
    let i = x.floor();
    let f = x - i;
    let f = f * f * (3.0 - 2.0 * f);
    let (a, b) = (hash(i as i32, seed), hash(i as i32 + 1, seed));
    (a + (b - a) * f) * 2.0 - 1.0
}

/// Smooth noise on a plane, in [0, 1].
#[must_use]
pub fn plane(x: f32, z: f32, seed: u32) -> f32 {
    let (i, j) = (x.floor(), z.floor());
    let ease = |f: f32| f * f * (3.0 - 2.0 * f);
    let (u, v) = (ease(x - i), ease(z - j));
    let at = |a: f32, b: f32| {
        hash(
            (i + a) as i32,
            seed ^ ((j + b) as i32 as u32).wrapping_mul(0x9E37_79B1),
        )
    };
    let low = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * u;
    let high = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * u;
    low + (high - low) * v
}
