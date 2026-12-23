// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Offline baking of original pore relief into Persona's skin texture inputs.

use std::f32::consts::TAU;
use thiserror::Error;

/// Authoring parameters for a tile or a region of a character's skin chart.
#[derive(Clone, Copy, Debug)]
pub struct SkinPoreProfile {
    pub seed: u32,
    /// Number of jittered follicle sites across each texture axis.
    pub cells: [u16; 2],
    /// Pore depth as a fraction of the local cell width.
    pub depth: f32,
    /// Major-to-minor pore radius ratio.
    pub elongation: f32,
    /// Major axis direction in texture space, in radians.
    pub angle: f32,
}

impl Default for SkinPoreProfile {
    fn default() -> Self {
        Self {
            seed: 1,
            cells: [120, 120],
            depth: 0.04,
            elongation: 1.35,
            angle: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SkinPoreMaps {
    /// Linear RGBA8 tangent-space normals in glTF convention.
    pub normal_rgba: Vec<u8>,
    /// Linear RGBA8, with specular, roughness, micro-cavity and flush channels.
    pub srmf_rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SkinPoreBakeError {
    #[error(
        "pore bake requires a 1–4096 pixel texture on each axis and at least four pixels per cell"
    )]
    InvalidDimensions,
    #[error("pore mask or base SRMF length does not match the requested resolution")]
    InvalidInputLength,
    #[error("pore depth, elongation, or angle is outside the supported range")]
    InvalidProfile,
}

impl SkinPoreProfile {
    /// Bakes one coherent relief field to normal, roughness and cavity maps.
    /// The optional mask attenuates relief per texel from zero to full depth.
    /// The optional base SRMF retains the author's specular and flush values.
    /// The unmasked field wraps in UV space.
    pub fn bake(
        &self,
        width: u32,
        height: u32,
        mask: Option<&[u8]>,
        base_srmf: Option<&[u8]>,
    ) -> Result<SkinPoreMaps, SkinPoreBakeError> {
        let [cells_x, cells_y] = self.cells.map(u32::from);
        if !(1..=4096).contains(&width)
            || !(1..=4096).contains(&height)
            || cells_x == 0
            || cells_y == 0
            || cells_x > width / 4
            || cells_y > height / 4
        {
            return Err(SkinPoreBakeError::InvalidDimensions);
        }
        let count = (width * height) as usize;
        if mask.is_some_and(|values| values.len() != count)
            || base_srmf.is_some_and(|values| values.len() != count * 4)
        {
            return Err(SkinPoreBakeError::InvalidInputLength);
        }
        if !(0.0..=0.12).contains(&self.depth)
            || !(1.0..=2.5).contains(&self.elongation)
            || !self.angle.is_finite()
        {
            return Err(SkinPoreBakeError::InvalidProfile);
        }

        let width = width as i32;
        let height = height as i32;
        let pitch_x = width as f32 / cells_x as f32;
        let pitch_y = height as f32 / cells_y as f32;
        let pitch = pitch_x.min(pitch_y);
        let wrapped =
            |x: i32, y: i32| (y.rem_euclid(height) * width + x.rem_euclid(width)) as usize;
        let mut relief = vec![0_f32; count];
        for y in 0..cells_y {
            for x in 0..cells_x {
                let mut rng = self.seed ^ x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0x85eb_ca6b);
                let cx = (x as f32 + 0.15 + 0.7 * sample(&mut rng)) * pitch_x;
                let cy = (y as f32 + 0.15 + 0.7 * sample(&mut rng)) * pitch_y;
                let minor = pitch * (0.10 + 0.12 * sample(&mut rng));
                let major = minor * self.elongation;
                let angle = self.angle + TAU * 0.15 * (sample(&mut rng) - 0.5);
                let (sin, cos) = angle.sin_cos();
                let depth = 0.45 + 0.55 * sample(&mut rng);
                for py in (cy - major).floor() as i32..=(cy + major).ceil() as i32 {
                    for px in (cx - major).floor() as i32..=(cx + major).ceil() as i32 {
                        let dx = px as f32 + 0.5 - cx;
                        let dy = py as f32 + 0.5 - cy;
                        let s = (dx * cos + dy * sin) / major;
                        let t = (dy * cos - dx * sin) / minor;
                        let profile = (1.0 - s * s - t * t).max(0.0);
                        relief[wrapped(px, py)] += depth * profile * profile;
                    }
                }
            }
        }
        for (i, h) in relief.iter_mut().enumerate() {
            let weight = mask.map_or(1.0, |alpha| f32::from(alpha[i]) / 255.0);
            *h = h.min(1.0) * weight;
        }

        let mut normal_rgba = Vec::with_capacity(count * 4);
        let mut srmf_rgba = Vec::with_capacity(count * 4);
        let depth_scale = 0.5 * pitch * self.depth;
        for y in 0..height {
            for x in 0..width {
                let i = wrapped(x, y);
                let gx = depth_scale * (relief[wrapped(x + 1, y)] - relief[wrapped(x - 1, y)]);
                let gy = depth_scale * (relief[wrapped(x, y - 1)] - relief[wrapped(x, y + 1)]);
                let inv_length = (gx * gx + gy * gy + 1.0).sqrt().recip();
                normal_rgba.extend([
                    quantize(0.5 + 0.5 * gx * inv_length),
                    quantize(0.5 + 0.5 * gy * inv_length),
                    quantize(0.5 + 0.5 * inv_length),
                    255,
                ]);
                let base =
                    base_srmf.map_or(&[128, 150, 255, 128][..], |src| &src[i * 4..i * 4 + 4]);
                let pore = (relief[i] * self.depth * 12.0).min(1.0);
                srmf_rgba.extend([
                    base[0],
                    base[1].saturating_add(quantize(0.10 * pore)),
                    quantize((f32::from(base[2]) / 255.0) * (1.0 - 0.24 * pore)),
                    base[3],
                ]);
            }
        }
        Ok(SkinPoreMaps {
            normal_rgba,
            srmf_rgba,
        })
    }
}

fn sample(state: &mut u32) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9);
    let mut bits = *state;
    bits = (bits ^ (bits >> 16)).wrapping_mul(0x7feb_352d);
    bits = (bits ^ (bits >> 15)).wrapping_mul(0x846c_a68b);
    ((bits ^ (bits >> 16)) >> 8) as f32 / 16_777_216.0
}

fn quantize(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baked_pores_share_normal_and_surface_detail_and_keep_base_channels() {
        let profile = SkinPoreProfile {
            cells: [12, 9],
            ..Default::default()
        };
        let base = [52, 160, 220, 111].repeat(128 * 96);
        let a = profile.bake(128, 96, None, Some(&base)).unwrap();
        let b = profile.bake(128, 96, None, Some(&base)).unwrap();
        assert_eq!(a.normal_rgba, b.normal_rgba);
        assert_eq!(a.srmf_rgba, b.srmf_rgba);
        assert!(a.normal_rgba.chunks_exact(4).any(|n| n[2] < 253));
        assert!(
            a.srmf_rgba
                .chunks_exact(4)
                .any(|p| p[1] > 160 && p[2] < 220)
        );
        assert!(
            a.srmf_rgba
                .chunks_exact(4)
                .all(|p| p[0] == 52 && p[3] == 111)
        );
        let masked = profile
            .bake(128, 96, Some(&[0; 128 * 96]), Some(&base))
            .unwrap();
        assert!(
            masked
                .normal_rgba
                .chunks_exact(4)
                .all(|n| n == [128, 128, 255, 255])
        );
        assert_eq!(masked.srmf_rgba, base);
    }
}
