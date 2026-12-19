// SPDX-License-Identifier: MPL-2.0

use super::WaterProvider;
use crate::{SeaState, WaterSample};
use bevy_math::Vec3;

/// Provider based on Foreplay's existing deterministic CPU swell model.
#[derive(Debug, Clone)]
pub struct AnalyticOcean {
    pub sea_level: f32,
    pub swell: SeaState,
}

impl WaterProvider for AnalyticOcean {
    fn sample(&self, x: f32, z: f32, time: f32, bed: f32) -> Option<WaterSample> {
        let depth = self.sea_level - bed;
        if !depth.is_finite() || depth <= 0.0 {
            return None;
        }
        let wave = self.swell.sample(x, z, time, depth);
        let height = self.sea_level + wave.height;
        (height > bed).then(|| WaterSample {
            height,
            normal: Vec3::new(-wave.grad.x, 1.0, -wave.grad.y).normalize(),
            flow: wave.flow,
            breaking: wave.breaking,
        })
    }
}
