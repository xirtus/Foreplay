// SPDX-License-Identifier: MPL-2.0
//! Benches, and distortion that moves every layer together.

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use super::{fill_rows, fractal, smoothstep};
use crate::{
    HeightField, MaskField, Result, TerrainError,
    noise::{fold_seed_u64, hash2_unit},
};

/// Benches cut into a slope, for paddies, open pits and old shorelines.
/// Natural ledges come from [`super::carve_bedrock`] instead.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerraceConfig {
    pub seed: u64,
    pub step_m: f32,
    /// `0` gives equal steps.
    pub variation: f32,
    pub from_m: f32,
    pub to_m: f32,
    /// Share of a step taken by its rounded edge.
    pub edge: f32,
    /// Fall across a bench as a share of the step.
    pub bench_fall: f32,
}

impl Default for TerraceConfig {
    fn default() -> Self {
        Self {
            seed: 5,
            step_m: 20.0,
            variation: 0.3,
            from_m: f32::MIN,
            to_m: f32::MAX,
            edge: 0.12,
            bench_fall: 0.04,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TerraceOutput {
    pub height: HeightField,
    /// Bench floors.
    pub bench: MaskField,
    /// Risers between benches.
    pub riser: MaskField,
}

/// Cut benches. The ground is only ever lowered, so nothing floats.
pub fn terrace(height: &HeightField, config: &TerraceConfig) -> Result<TerraceOutput> {
    if !(config.step_m.is_finite() && config.step_m > 0.0) {
        return Err(TerrainError::InvalidParameter(
            "terrace step must be positive".into(),
        ));
    }
    let seed = fold_seed_u64(config.seed);
    let step = config.step_m;
    let line = |k: i32| {
        (k as f32 + (hash2_unit(k, 3, seed) - 0.5) * 0.8 * config.variation.clamp(0.0, 1.0)) * step
    };
    let edge = config.edge.clamp(0.005, 0.5);
    let mut out = height.clone();
    let mut bench = vec![0.0_f32; height.data.len()];
    let mut riser = vec![0.0_f32; height.data.len()];
    for (i, h) in out.data.iter_mut().enumerate() {
        let old = *h;
        if old <= config.from_m || old >= config.to_m {
            continue;
        }
        let mut k = libm::floorf(old / step) as i32 - 1;
        while line(k + 1) <= old {
            k += 1;
        }
        let (low, high) = (line(k), line(k + 1));
        let t = (old - low) / (high - low);
        let floor = t * config.bench_fall.clamp(0.0, 1.0);
        let climb = smoothstep(1.0 - edge, 1.0, t);
        *h = old.min(low + (high - low) * (floor + (1.0 - floor) * climb));
        bench[i] = 1.0 - climb;
        riser[i] = climb;
    }
    Ok(TerraceOutput {
        height: out,
        bench: MaskField::from_f32("bench", height.width, height.height, bench)?,
        riser: MaskField::from_f32("riser", height.width, height.height, riser)?,
    })
}

/// Swirl the ground sideways. The path follows a divergence-free flow in small
/// steps, which bends shapes without tearing or folding them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DistortConfig {
    pub seed: u64,
    pub amount_m: f32,
    pub size_m: f32,
    pub octaves: u32,
    pub substeps: u32,
}

impl Default for DistortConfig {
    fn default() -> Self {
        Self {
            seed: 11,
            amount_m: 14.0,
            size_m: 110.0,
            octaves: 3,
            substeps: 6,
        }
    }
}

impl DistortConfig {
    /// Where the value at `position` is read from.
    #[must_use]
    pub fn source_of(&self, position: Vec2) -> Vec2 {
        let seed = fold_seed_u64(self.seed);
        let steps = self.substeps.clamp(1, 64);
        let size = self.size_m.max(1e-3);
        let octaves = self.octaves.clamp(1, 8);
        let e = size / libm::exp2f(octaves as f32) * 0.05;
        let stream = |x: f32, z: f32| fractal(x, z, size, octaves, seed);
        let mut p = position;
        for _ in 0..steps {
            let dx = stream(p.x + e, p.y) - stream(p.x - e, p.y);
            let dz = stream(p.x, p.y + e) - stream(p.x, p.y - e);
            p += Vec2::new(dz, -dx) * (size / (2.0 * e) * 0.4 * self.amount_m / steps as f32);
        }
        p
    }
}

/// Move the ground and any number of masks through the same distortion.
pub fn distort_field(
    height: &HeightField,
    masks: &[&MaskField],
    config: &DistortConfig,
) -> Result<(HeightField, Vec<MaskField>)> {
    let w = height.width as usize;
    let mut source = vec![Vec2::ZERO; height.data.len()];
    fill_rows(w, &mut source, |z, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let p = config.source_of(height.cell_world_pos(x as u32, z as u32));
            *out = height.world_to_grid(p);
        }
    });
    let mut moved = height.clone();
    for (h, p) in moved.data.iter_mut().zip(&source) {
        *h = height.sample_bicubic_grid(p.x, p.y);
    }
    let span = Vec2::new(
        (height.width - 1).max(1) as f32,
        (height.height - 1).max(1) as f32,
    );
    let masks = masks
        .iter()
        .map(|mask| {
            let data = source
                .iter()
                .map(|p| {
                    let uv = (*p / span).clamp(Vec2::ZERO, Vec2::ONE);
                    mask.sample_bilinear_uv(uv.x, uv.y)
                })
                .collect();
            MaskField::from_f32(mask.name.clone(), height.width, height.height, data)
        })
        .collect::<Result<_>>()?;
    Ok((moved, masks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cone_gets_five_flat_benches_and_never_grows() {
        let mut cone = HeightField::new(401, 401, Vec2::splat(-200.0), 1.0).unwrap();
        for z in 0..401 {
            for x in 0..401 {
                let r = libm::hypotf(x as f32 - 200.0, z as f32 - 200.0);
                cone.set(x, z, (99.99 - r * 0.5).max(0.0));
            }
        }
        let config = TerraceConfig {
            variation: 0.0,
            ..Default::default()
        };
        let out = terrace(&cone, &config).unwrap();
        assert!(out.height.data.iter().zip(&cone.data).all(|(a, b)| a <= b));
        let (mut benches, mut on) = (0, false);
        for x in 200..400 {
            let flat = out.bench.get_f32(x, 200) > 0.99;
            if flat && !on {
                benches += 1;
            }
            on = flat;
            if out.bench.get_f32(x, 200) == 1.0
                && out.bench.get_f32(x + 1, 200) == 1.0
                && out.bench.get_f32(x - 1, 200) == 1.0
            {
                let slope = out.height.slope_degrees_at_cell(x, 200);
                assert!(slope < 2.0, "{x} {slope}");
            }
        }
        assert_eq!(benches, 5);
    }

    #[test]
    fn distortion_bends_without_folding() {
        let config = DistortConfig {
            amount_m: 30.0,
            size_m: 100.0,
            octaves: 1,
            substeps: 8,
            ..Default::default()
        };
        let mut moved = 0.0_f32;
        for z in 0..160 {
            for x in 0..160 {
                let p = Vec2::new(x as f32, z as f32) * 2.0;
                let o = config.source_of(p);
                let dx = (config.source_of(p + Vec2::X) - o) / 1.0;
                let dz = (config.source_of(p + Vec2::Y) - o) / 1.0;
                assert!(dx.x * dz.y - dx.y * dz.x > 0.0, "fold at {p}");
                moved = moved.max(o.distance(p));
            }
        }
        assert!(moved > 8.0, "{moved}");
    }

    #[test]
    fn masks_stay_registered_with_the_ground() {
        let mut f = HeightField::new(128, 128, Vec2::ZERO, 2.0).unwrap();
        for z in 0..128 {
            for x in 0..128 {
                f.set(x, z, 50.0 + 0.2 * x as f32 + 0.1 * z as f32);
            }
        }
        let mask = MaskField::from_f32("copy", 128, 128, f.data.clone()).unwrap();
        let (moved, masks) = distort_field(&f, &[&mask], &DistortConfig::default()).unwrap();
        for z in 20..108 {
            for x in 20..108 {
                let gap = moved.get(x, z).unwrap() - masks[0].get_f32(x, z);
                assert!(gap.abs() < 0.01, "{gap}");
            }
        }
    }
}
