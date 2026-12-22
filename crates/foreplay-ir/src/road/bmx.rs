// SPDX-License-Identifier: MPL-2.0

use serde::{Deserialize, Serialize};

/// Metric features for a rolled, earthen singletrack.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BmxTrailProfile {
    /// Nominal center-to-center roller spacing, in metres.
    pub spacing_m: f32,
    /// Straight, level maximum roller rise above the fitted grade.
    pub roller_height_m: f32,
    /// Straight, level maximum grade-reversal depth.
    pub dip_depth_m: f32,
    /// Maximum outer-edge rise in a fully developed turn.
    pub berm_height_m: f32,
}

impl Default for BmxTrailProfile {
    fn default() -> Self {
        Self {
            spacing_m: 9.0,
            roller_height_m: 0.34,
            dip_depth_m: 0.15,
            berm_height_m: 0.34,
        }
    }
}

impl BmxTrailProfile {
    pub fn validate(self) -> Result<(), String> {
        if !(5.0..=25.0).contains(&self.spacing_m)
            || !(0.0..=0.65).contains(&self.roller_height_m)
            || !(0.0..=0.30).contains(&self.dip_depth_m)
            || !(0.0..=0.60).contains(&self.berm_height_m)
        {
            return Err("BMX spacing must be 5–25 m, roller rise 0–0.65 m, dip depth 0–0.30 m, and berm rise 0–0.60 m".into());
        }
        Ok(())
    }
}
