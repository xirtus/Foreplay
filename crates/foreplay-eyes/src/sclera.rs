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
        Self { age: 30.0, redness: 0.6, vessels: 140, tint: Vec3::ONE, seed: 1 }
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
        if n_az == 0 || n_phi == 0 {
            return Self { n_az, n_phi, albedo: Vec::new(), bump: Vec::new() };
        }
        let n = n_az * n_phi;
        let tau = std::f32::consts::TAU;
        let dphi = PHI_MAX / n_phi.saturating_sub(1).max(1) as f32;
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
                    / wk.phi.sin().max(0.2);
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
        let corner_az: Vec<f32> = (0..n_az).map(|i| (i as f32 * daz).cos().abs().powf(3.0)).collect();
        for j in 0..n_phi {
            let phi = j as f32 * dphi;
            let corner_phi = smoothstep(limbus_phi + 0.3, 1.6, phi);
            let blush_phi = smoothstep(limbus_phi + 0.15, limbus_phi + 0.6, phi);
            let limbus_t = smoothstep(limbus_phi + 0.25, limbus_phi, phi);
            for (i, &c_az) in corner_az.iter().enumerate() {
                let az = i as f32 * daz;
                let k = j * n_az + i;
                // Corners (horizontal) warmer and pinker, more so deeper out.
                let corner = c_az * corner_phi;
                let mott = fbm(az / tau * 12.0, phi * 4.0, 0.0, 12, 4, r.seed ^ 0x707);
                let blush = fbm(az / tau * 30.0, phi * 10.0, 3.0, 30, 3, r.seed ^ 0x808).max(0.0) * blush_phi;
                let mut c = base * (1.0 + 0.05 * mott);
                c = c.lerp(Vec3::new(0.66, 0.50, 0.47), blush * (0.3 + 0.4 * r.redness));
                c = c.lerp(Vec3::new(0.66, 0.42, 0.39), corner * (0.35 + 0.35 * r.redness));
                let dv = (deep[k] / deep_max).min(1.0);
                c = c.lerp(Vec3::new(0.62, 0.36, 0.33), dv * 0.25 * (0.4 + r.redness));
                let v = vessel[k] * (0.6 + 0.8 * r.redness);
                c = c.lerp(blood, v.min(1.0) * 0.9);
                // The sclera greys a touch toward the limbus (thin, translucent).
                c = c.lerp(c * Vec3::new(0.88, 0.9, 0.95), limbus_t);
                albedo[k] = c * r.tint;
                bump[k] = vessel[k] * 0.01;
            }
        }
        Self { n_az, n_phi, albedo, bump }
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
        if self.n_az == 0 || self.n_phi == 0 {
            return Vec3::ZERO;
        }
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
        (a(i0, j0) * (1.0 - fx) + a(i1, j0) * fx) * (1.0 - fy) + (a(i0, j1) * (1.0 - fx) + a(i1, j1) * fx) * fy
    }
}

fn blur(src: &[f32], nx: usize, ny: usize, rx: usize, ry: usize) -> Vec<f32> {
    let mut out = src.to_vec();
    if nx == 0 || ny == 0 || src.len() < nx * ny {
        return out;
    }
    let mut tmp = vec![0.0f32; src.len()];
    let mut col_acc = vec![0.0f64; nx];
    let win_x = 2 * rx + 1;
    let inv_x = 1.0 / win_x as f64;
    let nx_i = nx as isize;
    let rx_i = rx as isize;
    let start_idx = (-rx_i).rem_euclid(nx_i) as usize;
    let enter_idx = (rx_i + 1).rem_euclid(nx_i) as usize;
    let full_wraps = win_x / nx;
    let rem_wraps = win_x % nx;

    for _ in 0..3 {
        for j in 0..ny {
            let row = &out[j * nx..(j + 1) * nx];
            let dst = &mut tmp[j * nx..(j + 1) * nx];
            let mut acc = if full_wraps > 0 {
                row.iter().map(|&v| f64::from(v)).sum::<f64>() * full_wraps as f64
            } else {
                0.0
            };
            let mut idx = start_idx;
            for _ in 0..rem_wraps {
                acc += f64::from(row[idx]);
                idx += 1;
                if idx == nx {
                    idx = 0;
                }
            }
            let mut rem_i = start_idx;
            let mut add_i = enter_idx;
            for out_px in dst.iter_mut() {
                *out_px = (acc * inv_x) as f32;
                acc += f64::from(row[add_i]) - f64::from(row[rem_i]);
                add_i += 1;
                if add_i == nx {
                    add_i = 0;
                }
                rem_i += 1;
                if rem_i == nx {
                    rem_i = 0;
                }
            }
        }

        col_acc.fill(0.0);
        let b0 = ry.min(ny - 1);
        for jj in 0..=b0 {
            let row = &tmp[jj * nx..(jj + 1) * nx];
            for (acc, &v) in col_acc.iter_mut().zip(row) {
                *acc += f64::from(v);
            }
        }
        let inv0 = 1.0 / (b0 + 1) as f64;
        for (dst, &acc) in out[..nx].iter_mut().zip(&col_acc) {
            *dst = (acc * inv0) as f32;
        }
        for j in 1..ny {
            if let Some(sub_row) = ry.checked_add(1).and_then(|s| j.checked_sub(s)) {
                let row = &tmp[sub_row * nx..(sub_row + 1) * nx];
                for (acc, &v) in col_acc.iter_mut().zip(row) {
                    *acc -= f64::from(v);
                }
            }
            if let Some(add_row) = j.checked_add(ry).filter(|&r| r < ny) {
                let row = &tmp[add_row * nx..(add_row + 1) * nx];
                for (acc, &v) in col_acc.iter_mut().zip(row) {
                    *acc += f64::from(v);
                }
            }
            let a = j.saturating_sub(ry);
            let b = j.saturating_add(ry).min(ny - 1);
            let inv = 1.0 / (b - a + 1) as f64;
            for (dst, &acc) in out[j * nx..(j + 1) * nx].iter_mut().zip(&col_acc) {
                *dst = (acc * inv) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blur_reference(src: &[f32], nx: usize, ny: usize, rx: usize, ry: usize) -> Vec<f32> {
        let mut out = src.to_vec();
        if nx == 0 || ny == 0 {
            return out;
        }
        let nx_i = nx as isize;
        let rx_i = rx as isize;
        for _ in 0..3 {
            let mut tmp = vec![0.0f32; src.len()];
            for j in 0..ny {
                for i in 0..nx {
                    let mut s = 0.0f32;
                    for d in 0..=2 * rx {
                        let ii = (i as isize + d as isize - rx_i).rem_euclid(nx_i) as usize;
                        s += out[j * nx + ii];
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

    #[test]
    fn vessels_are_redder_than_the_white_and_fade_toward_the_limbus() {
        let m = ScleraMaps::grow(&ScleraRecipe::default(), 0.51, 256, 96);
        let reddest = m.albedo.iter().map(|c| c.x - c.y).fold(0.0, f32::max);
        assert!(reddest > 0.15, "{reddest}");
        let near = m.sample(0.6, 1.0);
        assert!(near.x > 0.4 && near.y > 0.4, "{near}");
    }

    #[test]
    fn small_and_empty_grids_do_not_underflow() {
        let r = ScleraRecipe::default();
        let small = ScleraMaps::grow(&r, 0.51, 16, 16);
        assert_eq!(small.albedo.len(), 256);
        assert!(small.albedo.iter().all(|c| c.is_finite()));
        assert!(small.bump.iter().all(|b| b.is_finite()));
        assert!(small.sample(0.6, 1.0).is_finite());

        let zero_limbus = ScleraMaps::grow(&r, 0.0, 16, 16);
        assert!(zero_limbus.albedo.iter().all(|c| c.is_finite()));

        let unit = ScleraMaps::grow(&r, 0.51, 1, 1);
        assert_eq!(unit.albedo.len(), 1);
        assert!(unit.sample(0.5, 0.5).is_finite());

        for (w, h) in [(0, 16), (16, 0), (0, 0)] {
            let empty = ScleraMaps::grow(&r, 0.51, w, h);
            assert!(empty.albedo.is_empty());
            assert_eq!(empty.sample(0.5, 0.5), Vec3::ZERO);
        }
        assert!(blur(&[], 0, 0, 40, 18).is_empty());
        assert!(blur(&[], 16, 0, 40, 18).is_empty());
    }

    #[test]
    fn blur_matches_naive_reference_within_1e_5() {
        for (nx, ny, rx, ry) in [(128, 64, 40, 18), (16, 16, 40, 18), (5, 3, 7, 5)] {
            let src: Vec<f32> = (0..nx * ny)
                .map(|k| if k % 37 == 0 { 1.0 } else { (k % 11) as f32 * 0.03 })
                .collect();
            let got = blur(&src, nx, ny, rx, ry);
            let want = blur_reference(&src, nx, ny, rx, ry);
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "{nx}x{ny} r=({rx},{ry}) max_err={max_err}");
        }
    }
}
