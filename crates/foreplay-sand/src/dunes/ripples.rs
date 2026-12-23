// SPDX-License-Identifier: MPL-2.0
//! Wind ripples, grown rather than drawn.
//!
//! Hopping grains land hardest on slopes that face the wind and splash others out of them, and what
//! they splash comes down one hop further on (Nishimori and Ouchi 1993). From a rough patch this
//! grows long crests with a gentle windward side and a steep lee, which fork, end and heal.

use super::REPOSE;

/// A square patch of ripples that repeats, the wind along +X.
#[derive(Clone, Debug)]
pub struct Ripples {
    pub n: usize,
    /// Side of the patch, metres.
    pub size: f32,
    /// Heights in metres, mean 0, row by row along X.
    pub height: Vec<f32>,
}

impl Ripples {
    /// Grows a patch of `n` by `n` cells, `size` metres wide, with crests about `apart` metres from
    /// each other and `tall` metres high.
    pub fn grow(n: usize, size: f32, apart: f32, tall: f32, seed: u32) -> Self {
        let cell = size / n as f32;
        let mut h: Vec<f32> = (0..(n * n) as u32).map(|i| (noise(i ^ seed.wrapping_mul(0x9e37_79b9)) - 0.5) * 0.35).collect();
        // heights in units of the hop; the crests settle at about 1.6 hops from each other
        let hop = (apart / cell / 3.6).max(2.0);
        let mut next = h.clone();
        for step in 0..420 {
            // splash
            next.copy_from_slice(&h);
            for z in 0..n {
                for x in 0..n {
                    let i = z * n + x;
                    let slope = h[z * n + (x + 1) % n] - h[z * n + (x + n - 1) % n];
                    // more leaves a slope that faces the wind
                    let q = 0.05 * (1.0 + (2.6 * slope).clamp(-0.9, 1.6));
                    let l = hop * (1.0 + 0.55 * h[i].clamp(-0.8, 1.2)) + noise((i as u32).wrapping_mul(31) ^ step) * 0.6;
                    let (lo, f) = (l.floor(), l - l.floor());
                    let to = x + lo.max(1.0) as usize;
                    next[i] -= q;
                    next[z * n + to % n] += q * (1.0 - f);
                    next[z * n + (to + 1) % n] += q * f;
                }
            }
            // creep downhill
            for z in 0..n {
                let (up, down) = ((z + n - 1) % n * n, (z + 1) % n * n);
                for x in 0..n {
                    let (l, r) = ((x + n - 1) % n, (x + 1) % n);
                    let near = next[z * n + l] + next[z * n + r] + next[up + x] + next[down + x];
                    let far = next[up + l] + next[up + r] + next[down + l] + next[down + r];
                    h[z * n + x] = next[z * n + x] + 0.32 * (near / 6.0 + far / 12.0 - next[z * n + x]);
                }
            }
        }
        let mean = h.iter().sum::<f32>() / h.len() as f32;
        let spread = (h.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / h.len() as f32).sqrt();
        // a sawtooth of height 1 has a spread of 0.29
        h.iter_mut().for_each(|v| *v = (*v - mean) / spread.max(1e-6) * 0.29 * tall);
        // no lee steeper than sand can stand
        let most = REPOSE * cell;
        for _ in 0..12 {
            for z in 0..n {
                for x in 0..n {
                    let (i, j) = (z * n + x, z * n + (x + 1) % n);
                    let over = (h[i] - h[j]).abs() - most;
                    if over > 0.0 {
                        let d = (over * 0.5).copysign(h[i] - h[j]);
                        h[i] -= d;
                        h[j] += d;
                    }
                }
            }
        }
        Self { n, size, height: h }
    }
}

pub(super) fn noise(x: u32) -> f32 {
    let x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crests_stand_across_the_wind_at_the_asked_distance() {
        let r = Ripples::grow(256, 3.2, 0.11, 0.007, 4);
        let n = r.n;
        let rough = |dx: usize, dz: usize| (0..n * n).map(|i| (r.height[i] - r.height[(i / n + dz) % n * n + (i % n + dx) % n]).abs()).sum::<f32>();
        assert!(rough(1, 0) > 2.5 * rough(0, 1), "along {} across {}", rough(1, 0), rough(0, 1));
        // crests counted along the wind
        let ups = (0..n * n).filter(|&i| r.height[i] < 0.0 && r.height[i / n * n + (i + 1) % n] >= 0.0).count();
        let apart = r.size * n as f32 / ups as f32;
        assert!((0.07..0.18).contains(&apart), "{apart}");
        // the lee is the steep side
        let (mut rise, mut fall) = (0.0f32, 0.0f32);
        for i in 0..n * n {
            let d = r.height[i / n * n + (i + 1) % n] - r.height[i];
            rise = rise.max(d);
            fall = fall.max(-d);
        }
        assert!(fall > rise, "rise {rise} fall {fall}");
    }
}
