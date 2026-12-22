// SPDX-License-Identifier: MPL-2.0
//! A snapped presentation window over one committed contact trail.

use super::{ContactTrail, TrailSample};

/// Dense, camera-local samples for a renderer. The immutable borrow lasts
/// through every rebase, so overlapping samples always share their source.
#[derive(Debug)]
pub struct TrailWindow<'a> {
    trail: &'a ContactTrail,
    support_id: u64,
    resolution: usize,
    texel_m: f32,
    origin: Option<[i32; 2]>,
    pixels: Vec<TrailSample>,
    scratch: Vec<TrailSample>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowChange {
    pub reused_texels: usize,
    pub sampled_texels: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrailAxis {
    pub centroid_xz_m: [f32; 2],
    /// Unoriented axis through the shear field. Its sign carries no heading.
    pub axis_xz: [f32; 2],
    /// Relative separation of the large and small covariance eigenvalues.
    pub anisotropy: f32,
}

impl<'a> TrailWindow<'a> {
    pub fn new(
        trail: &'a ContactTrail,
        support_id: u64,
        span_m: f32,
        resolution: usize,
    ) -> Result<Self, &'static str> {
        if !(0.25..=1024.0).contains(&span_m) || !(2..=1024).contains(&resolution) {
            return Err("trail window dimensions exceed the supported range");
        }
        Ok(Self {
            trail,
            support_id,
            resolution,
            texel_m: span_m / resolution as f32,
            origin: None,
            pixels: Vec::new(),
            scratch: Vec::new(),
        })
    }

    /// Moves by complete texels and copies only the overlap with the last view.
    pub fn recenter(&mut self, center_xz_m: [f32; 2]) -> Result<WindowChange, &'static str> {
        let center = center_xz_m.map(|coord| (coord / self.texel_m).floor());
        if center
            .iter()
            .any(|p| !(-8_000_000.0..=8_000_000.0).contains(p))
        {
            return Err("trail window center exceeds the addressable texel grid");
        }
        let side = self.resolution as i32;
        let origin = center.map(|p| p as i32 - side / 2);
        let total = self.resolution * self.resolution;
        if self.origin == Some(origin) {
            return Ok(WindowChange {
                reused_texels: total,
                sampled_texels: 0,
            });
        }
        self.scratch.clear();
        self.scratch.reserve(total);
        let mut reused_texels = 0;
        for z in origin[1]..origin[1] + side {
            for x in origin[0]..origin[0] + side {
                if let Some([old_x, old_z]) = self.origin
                    && (old_x..old_x + side).contains(&x)
                    && (old_z..old_z + side).contains(&z)
                {
                    let index = (z - old_z) as usize * self.resolution + (x - old_x) as usize;
                    self.scratch.push(self.pixels[index]);
                    reused_texels += 1;
                } else {
                    self.scratch.push(self.trail.sample(
                        self.support_id,
                        [x as f32 * self.texel_m, z as f32 * self.texel_m],
                    ));
                }
            }
        }
        std::mem::swap(&mut self.pixels, &mut self.scratch);
        self.origin = Some(origin);
        Ok(WindowChange {
            reused_texels,
            sampled_texels: total - reused_texels,
        })
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    pub fn texel_size_m(&self) -> f32 {
        self.texel_m
    }

    pub fn origin_xz_m(&self) -> Option<[f32; 2]> {
        self.origin
            .map(|origin| origin.map(|p| p as f32 * self.texel_m))
    }

    pub fn pixels(&self) -> &[TrailSample] {
        &self.pixels
    }

    /// Fit a line through marked shear. Mixed, curved and round marks may
    /// have low anisotropy, so callers choose their own confidence threshold.
    pub fn shear_axis(&self) -> Option<TrailAxis> {
        let origin = self.origin_xz_m()?;
        let mut total = 0.0;
        let mut mean = [0.0; 2];
        let mut spread = [0.0; 3];
        for (i, sample) in self.pixels.iter().enumerate() {
            let weight = f64::from(sample.shear);
            if weight <= 0.0 {
                continue;
            }
            let texel = f64::from(self.texel_m);
            let x = (i % self.resolution) as f64 * texel;
            let z = (i / self.resolution) as f64 * texel;
            total += weight;
            let dx = x - mean[0];
            let dz = z - mean[1];
            mean[0] += dx * weight / total;
            mean[1] += dz * weight / total;
            spread[0] += weight * dx * (x - mean[0]);
            spread[1] += weight * dx * (z - mean[1]);
            spread[2] += weight * dz * (z - mean[1]);
        }
        let [xx, xz, zz] = spread;
        let combined = xx + zz;
        if combined <= f64::EPSILON {
            return None;
        }
        let angle = (2.0 * xz).atan2(xx - zz) * 0.5;
        Some(TrailAxis {
            centroid_xz_m: [origin[0] + mean[0] as f32, origin[1] + mean[1] as f32],
            axis_xz: [angle.cos() as f32, angle.sin() as f32],
            anisotropy: ((xx - zz).hypot(2.0 * xz) / combined).clamp(0.0, 1.0) as f32,
        })
    }
}
