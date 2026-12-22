// SPDX-License-Identifier: MPL-2.0
//! World-space snow atlases shared by the native geometry and material passes.

use bevy_math::Vec2;
use serde::Serialize;

pub(crate) const SIDE: u32 = 256;
pub(crate) const FULL_BOUNDS: [Vec2; 2] = [Vec2::new(-49.0, -68.0), Vec2::new(53.0, 66.0)];

pub(crate) struct SeasonAtlas {
    pub coordinates: [f32; 4],
    pub texels: Vec<[f32; 4]>,
    pub receipt: SeasonAtlasReceipt,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct SeasonAtlasReceipt {
    pub texels: usize,
    pub snow_texels: usize,
    pub mean_snow_depth_m: f64,
    pub peak_snow_depth_m: f32,
}

impl SeasonAtlas {
    /// The sampler receives the world center of each texel. Its four channels
    /// are snow depth in meters, compaction, liquid fraction and coverage.
    pub(crate) fn sample(mut sample: impl FnMut(Vec2) -> [f32; 4]) -> Self {
        let [min, max] = FULL_BOUNDS;
        let step = (max - min) / SIDE as f32;
        let mut texels = Vec::with_capacity(SIDE as usize * SIDE as usize);
        let mut total_depth = 0.0;
        let mut snow_texels = 0;
        let mut peak_snow_depth_m = 0.0_f32;
        for z in 0..SIDE {
            for x in 0..SIDE {
                let p = min + (Vec2::new(x as f32, z as f32) + Vec2::splat(0.5)) * step;
                let [depth, compaction, liquid, cover] =
                    sample(p).map(|v| if v.is_finite() { v } else { 0.0 });
                let depth = depth.max(0.0);
                total_depth += f64::from(depth);
                snow_texels += usize::from(depth > 0.005);
                peak_snow_depth_m = peak_snow_depth_m.max(depth);
                texels.push([
                    depth,
                    compaction.clamp(0.0, 1.0),
                    liquid.clamp(0.0, 1.0),
                    cover.clamp(0.0, 1.0),
                ]);
            }
        }
        let receipt = SeasonAtlasReceipt {
            texels: texels.len(),
            snow_texels,
            mean_snow_depth_m: total_depth / texels.len() as f64,
            peak_snow_depth_m,
        };
        Self {
            coordinates: atlas_coordinates(min, max),
            texels,
            receipt,
        }
    }
}

pub(crate) fn atlas_coordinates(min: Vec2, max: Vec2) -> [f32; 4] {
    let extent = max - min;
    [min.x, min.y, extent.x.recip(), extent.y.recip()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn season_atlas_uses_texel_centers_and_defined_snow_channels() {
        let [min, max] = FULL_BOUNDS;
        let atlas = SeasonAtlas::sample(|p| [(p.x - min.x) / (max.x - min.x), 1.2, 0.25, 0.7]);
        assert_eq!(atlas.texels[0], [0.5 / SIDE as f32, 1.0, 0.25, 0.7]);
        assert_eq!(atlas.texels[SIDE as usize - 1][0], 1.0 - 0.5 / SIDE as f32);
        assert_eq!(atlas.coordinates, atlas_coordinates(min, max));
        assert_eq!(atlas.receipt.mean_snow_depth_m, 0.5);
        assert_eq!(atlas.receipt.snow_texels, (SIDE * (SIDE - 1)) as usize);
    }
}
