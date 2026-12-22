// SPDX-License-Identifier: MPL-2.0
//! Masks that read the shape of the ground.

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use super::{fill_rows, smoothstep};
use crate::{HeightField, MaskField, Result};

/// Rays that land on whole cells, so no height is ever interpolated. Between
/// neighbouring rays the turn is 18 to 27 degrees.
const RAYS: [(i32, i32); 16] = [
    (1, 0),
    (2, 1),
    (1, 1),
    (1, 2),
    (0, 1),
    (-1, 2),
    (-1, 1),
    (-2, 1),
    (-1, 0),
    (-2, -1),
    (-1, -1),
    (-1, -2),
    (0, -1),
    (1, -2),
    (1, -1),
    (2, -1),
];

/// One minus the mean sine of the horizon over 16 directions. Rays march with
/// growing steps and stop at the map edge.
fn horizons(height: &HeightField, reach_m: f32, below: bool) -> Vec<f32> {
    let (w, h) = (height.width as i32, height.height as i32);
    let reach = (reach_m / height.cell_size).max(1.0);
    let rays = RAYS.map(|(dx, dz)| {
        let length = libm::hypotf(dx as f32, dz as f32);
        let mut steps = vec![1_i32];
        loop {
            let last = steps[steps.len() - 1];
            let next = (last + 1).max((last as f32 * 1.3) as i32);
            if next as f32 * length > reach {
                break;
            }
            steps.push(next);
        }
        let inverse = 1.0 / (length * height.cell_size);
        (
            dx,
            dz,
            steps
                .into_iter()
                .map(|k| (k, inverse / k as f32))
                .collect::<Vec<_>>(),
        )
    });
    let mut out = vec![1.0_f32; height.data.len()];
    fill_rows(w as usize, &mut out, |z, row| {
        for (x, value) in row.iter_mut().enumerate() {
            let (x, z) = (x as i32, z as i32);
            let base = height.data[(z * w + x) as usize];
            let (mut sum, mut used) = (0.0_f32, 0_u32);
            for (dx, dz, steps) in &rays {
                let mut steepest = if below { f32::NEG_INFINITY } else { 0.0 };
                let mut any = false;
                for &(k, inverse) in steps {
                    let (px, pz) = (x + dx * k, z + dz * k);
                    if px < 0 || pz < 0 || px >= w || pz >= h {
                        break;
                    }
                    any = true;
                    steepest = steepest.max((height.data[(pz * w + px) as usize] - base) * inverse);
                }
                // A ray that leaves at once says nothing about the ground.
                if any {
                    sum += steepest / libm::sqrtf(1.0 + steepest * steepest);
                    used += 1;
                }
            }
            if used > 0 {
                *value = 1.0 - sum / used as f32;
            }
        }
    });
    out
}

/// Share of the sky that is not hidden by ground within `reach_m`.
/// Level ground is `1`; the bottom of a 45 degree pit is about `0.29`.
pub fn openness_mask(height: &HeightField, reach_m: f32) -> Result<MaskField> {
    MaskField::from_f32(
        "openness",
        height.width,
        height.height,
        horizons(height, reach_m, false),
    )
}

/// Hollows against rises: `0.5` on any plane, toward `1` in pits, `0` on peaks.
pub fn concavity_mask(height: &HeightField, reach_m: f32) -> Result<MaskField> {
    let data = horizons(height, reach_m, true)
        .into_iter()
        .map(|open| (1.0 - 0.5 * open).clamp(0.0, 1.0))
        .collect();
    MaskField::from_f32("concavity", height.width, height.height, data)
}

/// `1` where the ground falls toward `azimuth_deg` (`0` is +X, `90` is +Z),
/// fading to `0` at `spread_deg` away from it. Level ground is `0`.
pub fn facing_mask(height: &HeightField, azimuth_deg: f32, spread_deg: f32) -> Result<MaskField> {
    let w = height.width as usize;
    let goal = Vec2::from_angle(azimuth_deg.to_radians());
    let limit = libm::cosf(spread_deg.clamp(1.0, 180.0).to_radians());
    let mut out = vec![0.0_f32; height.data.len()];
    fill_rows(w, &mut out, |z, row| {
        for (x, value) in row.iter_mut().enumerate() {
            let down = -height.gradient_at_cell(x as u32, z as u32);
            let slope = down.length();
            if slope > 1e-5 {
                *value =
                    smoothstep(limit, 1.0, down.dot(goal) / slope) * smoothstep(0.0, 0.05, slope);
            }
        }
    });
    MaskField::from_f32("facing", height.width, height.height, out)
}

/// Pick ground by several properties at once. Every range that is set must
/// hold, and with none set the mask is empty.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FeatureMaskConfig {
    /// Name of the mask this writes.
    pub name: String,
    pub slope_deg: Option<[f32; 2]>,
    pub height_m: Option<[f32; 2]>,
    /// Azimuth and spread, see [`facing_mask`].
    pub facing_deg: Option<[f32; 2]>,
    pub openness: Option<[f32; 2]>,
    pub concavity: Option<[f32; 2]>,
    pub reach_m: f32,
    /// Width of the soft border as a share of each range.
    pub softness: f32,
    pub invert: bool,
}

impl Default for FeatureMaskConfig {
    fn default() -> Self {
        Self {
            name: "feature".into(),
            slope_deg: Some([20.0, 70.0]),
            height_m: None,
            facing_deg: None,
            openness: None,
            concavity: None,
            reach_m: 120.0,
            softness: 0.2,
            invert: false,
        }
    }
}

pub fn feature_mask(height: &HeightField, config: &FeatureMaskConfig) -> Result<MaskField> {
    let (w, h) = (height.width, height.height);
    let mut out = vec![1.0_f32; height.data.len()];
    let mut any = false;
    let mut apply = |range: Option<[f32; 2]>, value: &dyn Fn(usize) -> f32| {
        let Some([low, high]) = range else { return };
        any = true;
        let soft = (high - low).abs() * config.softness.clamp(0.0, 0.5) + 1e-5;
        for (i, out) in out.iter_mut().enumerate() {
            let v = value(i);
            *out *= smoothstep(low - soft, low + soft, v)
                * (1.0 - smoothstep(high - soft, high + soft, v));
        }
    };
    let cell = |i: usize| (i as u32 % w, i as u32 / w);
    apply(config.slope_deg, &|i| {
        height.slope_degrees_at_cell(cell(i).0, cell(i).1)
    });
    apply(config.height_m, &|i| height.data[i]);
    if config.openness.is_some() {
        let mask = horizons(height, config.reach_m, false);
        apply(config.openness, &|i| mask[i]);
    }
    if config.concavity.is_some() {
        let mask = concavity_mask(height, config.reach_m)?;
        apply(config.concavity, &|i| mask.get_f32(cell(i).0, cell(i).1));
    }
    if let Some([azimuth, spread]) = config.facing_deg {
        any = true;
        let mask = facing_mask(height, azimuth, spread)?;
        for (i, out) in out.iter_mut().enumerate() {
            *out *= mask.get_f32(cell(i).0, cell(i).1);
        }
    }
    if !any {
        out.fill(0.0);
    }
    if config.invert {
        out.iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    MaskField::from_f32(config.name.clone(), w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(f: impl Fn(f32, f32) -> f32) -> HeightField {
        let mut out = HeightField::new(161, 161, Vec2::splat(-80.0), 1.0).unwrap();
        for z in 0..161 {
            for x in 0..161 {
                out.set(x, z, f(x as f32 - 80.0, z as f32 - 80.0));
            }
        }
        out
    }

    #[test]
    fn openness_matches_the_plane_and_the_cone_pit() {
        let flat = openness_mask(&field(|_, _| 5.0), 60.0).unwrap();
        assert!((flat.get_f32(80, 80) - 1.0).abs() < 1e-3);
        let pit = openness_mask(&field(libm::hypotf), 60.0).unwrap();
        let bottom = pit.get_f32(80, 80);
        assert!((bottom - 0.293).abs() < 0.02, "{bottom}");
    }

    #[test]
    fn concavity_is_neutral_on_any_plane() {
        for tilt in [0.0, 0.7] {
            let c = concavity_mask(&field(|x, _| x * tilt), 40.0).unwrap();
            assert!((c.get_f32(80, 80) - 0.5).abs() < 0.01);
        }
        let peak = concavity_mask(&field(|x, z| -libm::hypotf(x, z)), 40.0).unwrap();
        let pit = concavity_mask(&field(libm::hypotf), 40.0).unwrap();
        assert!(peak.get_f32(80, 80) < 0.2 && pit.get_f32(80, 80) > 0.8);
    }

    #[test]
    fn facing_and_feature_masks_select_the_right_side() {
        let hill = field(|x, z| 60.0 - libm::hypotf(x, z));
        let east = facing_mask(&hill, 0.0, 60.0).unwrap();
        assert!(east.get_f32(120, 80) > 0.95);
        assert_eq!(east.get_f32(40, 80), 0.0);
        let none = FeatureMaskConfig {
            slope_deg: None,
            ..Default::default()
        };
        assert_eq!(feature_mask(&hill, &none).unwrap().get_f32(120, 80), 0.0);
        let both = FeatureMaskConfig {
            facing_deg: Some([0.0, 60.0]),
            height_m: Some([0.0, 40.0]),
            ..Default::default()
        };
        let mask = feature_mask(&hill, &both).unwrap();
        assert!(mask.get_f32(120, 80) > 0.9);
        assert_eq!(mask.get_f32(40, 80), 0.0);
    }
}
