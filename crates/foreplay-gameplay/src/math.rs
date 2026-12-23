//! Small shared math helpers (deterministic, allocation free).

use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Standard gravity (m/s²) used by vehicles, boards and aerodynamics.
pub const G: f32 = 9.81;

/// Horizontal unit forward for a yaw (0 = +Z, positive turns towards +X).
#[inline]
#[must_use]
pub fn yaw_fwd(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, yaw.cos())
}

/// Same as [`yaw_fwd`] in the xz plane.
#[inline]
#[must_use]
pub fn yaw_fwd2(yaw: f32) -> Vec2 {
    Vec2::new(yaw.sin(), yaw.cos())
}

/// Yaw of a horizontal direction (inverse of [`yaw_fwd2`]).
#[inline]
#[must_use]
pub fn yaw_of(d: Vec2) -> f32 {
    d.x.atan2(d.y)
}

/// xz components of a 3D vector.
#[inline]
#[must_use]
pub fn xz(v: Vec3) -> Vec2 {
    Vec2::new(v.x, v.z)
}

/// Horizontal part of a 3D vector.
#[inline]
#[must_use]
pub fn flat(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

/// Wrap an angle into (-pi, pi].
#[inline]
#[must_use]
pub fn wrap_pi(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

#[inline]
#[must_use]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
#[must_use]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Frame-rate independent exponential approach of `cur` towards `target` at `rate` (1/s).
#[inline]
#[must_use]
pub fn approach_exp(cur: f32, target: f32, rate: f32, dt: f32) -> f32 {
    cur + (target - cur) * (1.0 - (-rate * dt).exp())
}

/// Move `cur` towards `target` by at most `step`.
#[inline]
#[must_use]
pub fn approach(cur: f32, target: f32, step: f32) -> f32 {
    if cur < target {
        (cur + step).min(target)
    } else {
        (cur - step).max(target)
    }
}

/// Deterministic 0..1 hash.
#[inline]
#[must_use]
pub fn hash01(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// Deterministic -1..1 hash.
#[inline]
#[must_use]
pub fn hash11(seed: u32) -> f32 {
    hash01(seed) * 2.0 - 1.0
}

/// FNV-1a state digest helper for determinism tests.
#[derive(Clone, Copy, Debug)]
pub struct Digest(pub u64);

impl Default for Digest {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Digest {
    pub fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    pub fn f(&mut self, v: f32) {
        self.bytes(&v.to_bits().to_le_bytes());
    }
    pub fn v3(&mut self, v: Vec3) {
        self.f(v.x);
        self.f(v.y);
        self.f(v.z);
    }
}

/// Distance from `p` to segment `ab` and the segment parameter (0..1).
#[inline]
#[must_use]
pub fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 1e-9 {
        ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((a + ab * t).distance(p), t)
}
