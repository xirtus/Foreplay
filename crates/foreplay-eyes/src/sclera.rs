// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The white of the eye: an off-white sclera under the clear conjunctiva,
//! with conjunctival vessels grown as branching walks from the corners and
//! the lid folds toward the limbus, thinning and fading as they go, plus a
//! blurred deeper (episcleral) layer and a pinker, warmer tint at the corners.
//!
//! Stored on an angular grid: polar angle `phi` from the gaze axis
//! (0 .. [`PHI_MAX`]) by azimuth (`az`, 0 = toward +X, i.e. temporal for the
//! left eye, nasal for the right).

use bevy_math::Vec3;

use crate::noise::{Rng, fbm, smoothstep};

/// Largest polar angle stored (beyond this nothing is visible in a socket).
pub const PHI_MAX: f32 = 2.2;

/// Recipe for the white of the eye.
#[derive(Debug, Clone, PartialEq)]
pub struct ScleraRecipe {
    /// Age in years: young whites are faintly blue, older ones yellower.
    pub age: f32,
    /// Vessel visibility 0 (very clean) .. 1 (tired/red eye).
    pub redness: f32,
    /// Number of root vessels.
    pub vessels: u32,
    /// Colour laid over it. White for people; many animals have a brown one.
    pub tint: Vec3,
    /// Random seed.
    pub seed: u32,
}

impl Default for ScleraRecipe {
    fn default() -> Self {
        Self {
            age: 30.0,
            redness: 0.6,
            vessels: 140,
            tint: Vec3::ONE,
            seed: 1,
        }
    }
}

/// Baked sclera layers.
#[derive(Debug, Clone, PartialEq)]
pub struct ScleraMaps {
    /// Azimuth samples (wraps).
    pub n_az: usize,
    /// Polar samples from 0 to [`PHI_MAX`].
    pub n_phi: usize,
    /// Linear albedo.
    pub albedo: Vec<Vec3>,
    /// Vessel bump (mm, tiny) for the wet specular.
    pub bump: Vec<f32>,
}

impl ScleraMaps {
    /// Grow the sclera for an eye whose limbus sits at polar angle `limbus_phi`.
    #[must_use]
    pub fn grow(r: &ScleraRecipe, limbus_phi: f32, n_az: usize, n_phi: usize) -> Self {
        let n = n_az * n_phi;
        let tau = std::f32::consts::TAU;
        let dphi = PHI_MAX / (n_phi - 1) as f32;
        let daz = tau / n_az as f32;
        let mut vessel = vec![0.0f32; n];
        let mut deep = vec![0.0f32; n];
        let mut rng = Rng::new(r.seed ^ 0x5c1e);

        // Branching walks. Each walker: position (phi, az), heading toward the
        // limbus, width, strength.
        struct Walker {
            phi: f32,
            az: f32,
            dir_az: f32,
            w: f32,
            s: f32,
            id: u32,
        }
        let mut stack: Vec<Walker> = Vec::new();
        for _ in 0..r.vessels {
            // Most vessels come from the corners (az 0 and pi), some from the folds.
            let az = match rng.next_u32() % 10 {
                0..=3 => rng.normal() * 0.35,
                4..=7 => std::f32::consts::PI + rng.normal() * 0.35,
                8 => std::f32::consts::FRAC_PI_2 + rng.normal() * 0.5,
                _ => -std::f32::consts::FRAC_PI_2 + rng.normal() * 0.5,
            };
            stack.push(Walker {
                phi: rng.range(1.2, 2.0),
                az,
                dir_az: rng.normal() * 0.3,
                w: rng.range(0.006, 0.014),
                s: rng.range(0.5, 1.0),
                id: rng.next_u32(),
            });
            // Deep diffuse vessels (blurred later by their width).
            let k = (rng.range(1.2, 2.0) / dphi) as usize * n_az
                + ((az.rem_euclid(tau)) / daz) as usize % n_az;
            if k < n {
                deep[k] += 1.0;
            }
        }
        let mut steps = 0;
        while let Some(mut wk) = stack.pop() {
            let stop = limbus_phi + rng.range(0.12, 0.45);
            while wk.phi > stop && wk.w > 0.0018 && wk.s > 0.08 && steps < 600_000 {
                steps += 1;
                let st = 0.004;
                // Tortuous: heading wanders with noise at two scales.
                wk.dir_az += (fbm(wk.phi * 20.0, wk.id as f32 * 1e-3, 0.0, 0, 2, wk.id) * 2.2
                    + fbm(wk.phi * 90.0, wk.id as f32 * 1e-3, 5.0, 0, 1, wk.id ^ 3) * 3.0)
                    * st
                    / wk.phi.sin();
                wk.dir_az *= 0.97;
                wk.phi -= st;
                wk.az += wk.dir_az * st * 4.0 / wk.phi.sin().max(0.2);
                // Splat: width in radians on the sphere.
                let sin_phi = wk.phi.sin().max(0.2);
                let j = (wk.phi / dphi).round() as isize;
                let rj = (wk.w * 2.0 / dphi).ceil() as isize;
                let ci = wk.az.rem_euclid(tau) / daz;
                let ri = (wk.w * 2.0 / (daz * sin_phi)).ceil() as isize;
                for dj in -rj..=rj {
                    let jj = j + dj;
                    if jj < 0 || jj >= n_phi as isize {
                        continue;
                    }
                    for di in -ri..=ri {
                        let ii = (ci.floor() as isize + di).rem_euclid(n_az as isize) as usize;
                        let dx = ((ci.floor() + di as f32) - ci) * daz * sin_phi;
                        let dy = jj as f32 * dphi - wk.phi;
                        let d2 = (dx * dx + dy * dy) / (wk.w * wk.w * 0.25);
                        let g = (-d2).exp() * wk.s;
                        let k = jj as usize * n_az + ii;
                        vessel[k] = vessel[k].max(g);
                    }
                }
                // Thin and fade toward the limbus.
                wk.w *= 0.997;
                wk.s *= 0.994;
                if rng.f() < 0.03 && wk.w > 0.003 {
                    stack.push(Walker {
                        phi: wk.phi,
                        az: wk.az,
                        dir_az: wk.dir_az + rng.normal() * 1.2,
                        w: wk.w * rng.range(0.45, 0.75),
                        s: wk.s * 0.75,
                        id: rng.next_u32(),
                    });
                }
            }
        }
        // Blur the deep layer widely.
        let deep = blur(&deep, n_az, n_phi, 40, 18);
        let deep_max = deep.iter().copied().fold(1e-6, f32::max);

        let blue = smoothstep(40.0, 15.0, r.age) * 0.5;
        let yellow = smoothstep(35.0, 75.0, r.age);
        let base = Vec3::new(0.74, 0.6, 0.55)
            .lerp(Vec3::new(0.66, 0.67, 0.68), blue)
            .lerp(Vec3::new(0.68, 0.60, 0.47), yellow * 0.55);
        let blood = Vec3::new(0.52, 0.10, 0.09);
        let mut albedo = vec![Vec3::ZERO; n];
        let mut bump = vec![0.0f32; n];
        for j in 0..n_phi {
            let phi = j as f32 * dphi;
            for i in 0..n_az {
                let az = i as f32 * daz;
                let k = j * n_az + i;
                // Corners (horizontal) warmer and pinker, more so deeper out.
                let corner = az.cos().abs().powf(3.0) * smoothstep(limbus_phi + 0.3, 1.6, phi);
                let mott = fbm(az / tau * 12.0, phi * 4.0, 0.0, 12, 4, r.seed ^ 0x707);
                let blush = fbm(az / tau * 30.0, phi * 10.0, 3.0, 30, 3, r.seed ^ 0x808).max(0.0)
                    * smoothstep(limbus_phi + 0.15, limbus_phi + 0.6, phi);
                let mut c = base * (1.0 + 0.05 * mott);
                c = c.lerp(Vec3::new(0.66, 0.50, 0.47), blush * (0.3 + 0.4 * r.redness));
                c = c.lerp(
                    Vec3::new(0.66, 0.42, 0.39),
                    corner * (0.35 + 0.35 * r.redness),
                );
                let dv = (deep[k] / deep_max).min(1.0);
                c = c.lerp(Vec3::new(0.62, 0.36, 0.33), dv * 0.25 * (0.4 + r.redness));
                let v = vessel[k] * (0.6 + 0.8 * r.redness);
                c = c.lerp(blood, v.min(1.0) * 0.9);
                // The sclera greys a touch toward the limbus (thin, translucent).
                c = c.lerp(
                    c * Vec3::new(0.88, 0.9, 0.95),
                    smoothstep(limbus_phi + 0.25, limbus_phi, phi),
                );
                albedo[k] = c * r.tint;
                bump[k] = vessel[k] * 0.01;
            }
        }
        Self {
            n_az,
            n_phi,
            albedo,
            bump,
        }
    }

    /// Sample at an eye-local direction (unit, gaze = +Z).
    #[must_use]
    pub fn sample_dir(&self, d: Vec3) -> Vec3 {
        let phi = d.z.clamp(-1.0, 1.0).acos();
        let az = d.y.atan2(d.x);
        self.sample(phi, az)
    }

    /// Bilinear sample by polar angle and azimuth.
    #[must_use]
    pub fn sample(&self, phi: f32, az: f32) -> Vec3 {
        let tau = std::f32::consts::TAU;
        let x = az.rem_euclid(tau) / tau * self.n_az as f32;
        let y = (phi / PHI_MAX).clamp(0.0, 1.0) * (self.n_phi - 1) as f32;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let i0 = (x0 as usize) % self.n_az;
        let i1 = (i0 + 1) % self.n_az;
        let j0 = (y0 as usize).min(self.n_phi - 1);
        let j1 = (j0 + 1).min(self.n_phi - 1);
        let a = |i: usize, j: usize| self.albedo[j * self.n_az + i];
        (a(i0, j0) * (1.0 - fx) + a(i1, j0) * fx) * (1.0 - fy)
            + (a(i0, j1) * (1.0 - fx) + a(i1, j1) * fx) * fy
    }
}

fn blur(src: &[f32], nx: usize, ny: usize, rx: usize, ry: usize) -> Vec<f32> {
    let mut out = src.to_vec();
    for _ in 0..3 {
        let mut tmp = vec![0.0f32; src.len()];
        for j in 0..ny {
            for i in 0..nx {
                let mut s = 0.0;
                for d in 0..=2 * rx {
                    s += out[j * nx + (i + nx + d - rx) % nx];
                }
                tmp[j * nx + i] = s / (2 * rx + 1) as f32;
            }
        }
        for i in 0..nx {
            for j in 0..ny {
                let (a, b) = (j.saturating_sub(ry), (j + ry).min(ny - 1));
                out[j * nx + i] =
                    (a..=b).map(|jj| tmp[jj * nx + i]).sum::<f32>() / (b - a + 1) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vessels_are_redder_than_the_white_and_fade_toward_the_limbus() {
        let m = ScleraMaps::grow(&ScleraRecipe::default(), 0.51, 256, 96);
        let reddest = m.albedo.iter().map(|c| c.x - c.y).fold(0.0, f32::max);
        assert!(reddest > 0.15, "{reddest}");
        let near = m.sample(0.6, 1.0);
        assert!(near.x > 0.4 && near.y > 0.4, "{near}");
    }
}
