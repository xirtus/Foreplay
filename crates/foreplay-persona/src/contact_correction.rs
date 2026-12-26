// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persisted G5-4 contact-correction receipt apply hook (round 81).
//!
//! The receipt is produced by the bounded rest-pose geometry probe
//! (`hair_contact_probe.rs`) and serialized as
//! `foreplay.persona.g5-4-contact-correction-receipt/1`. This module makes it
//! consumable from non-test code: parse it and apply the per-point offsets to
//! `HairStrand`s and cloth vertex positions in the same index order used by
//! the probe. It does not change authored assets; callers own the geometry.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::hair_groom::HairStrand;

/// Schema tag for the persisted receipt.
pub const CONTACT_CORRECTION_SCHEMA: &str = "foreplay.persona.g5-4-contact-correction-receipt/1";

/// Offset (metres) applied to one hair control point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairPointOffset {
    pub strand: usize,
    pub point: usize,
    pub offset_m: [f32; 3],
}

/// Offset (metres) applied to one hair root.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RootOffset {
    pub strand: usize,
    pub offset_m: [f32; 3],
}

/// Offset (metres) applied to one cloth vertex (global top+shorts order).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClothOffset {
    pub vertex: usize,
    pub offset_m: [f32; 3],
}

/// Persisted per-point contact-correction receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactCorrectionReceipt {
    pub schema: String,
    pub round: u32,
    pub margin_mm: f32,
    pub hair_offsets: Vec<HairPointOffset>,
    pub root_offsets: Vec<RootOffset>,
    pub cloth_offsets: Vec<ClothOffset>,
    #[serde(default)]
    pub note: String,
}

impl ContactCorrectionReceipt {
    /// Parses and validates a persisted receipt.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let receipt: Self = serde_json::from_str(text).map_err(|error| error.to_string())?;
        receipt.validate()?;
        Ok(receipt)
    }

    /// Validates the schema and that every serialized offset is finite.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != CONTACT_CORRECTION_SCHEMA {
            return Err(format!(
                "unexpected contact-correction schema {:?}",
                self.schema
            ));
        }
        if !self.margin_mm.is_finite() || self.margin_mm < 0.0 {
            return Err("invalid contact-correction margin".into());
        }
        for offset in self
            .hair_offsets
            .iter()
            .flat_map(|offset| offset.offset_m.into_iter())
            .chain(self.root_offsets.iter().flat_map(|offset| offset.offset_m.into_iter()))
            .chain(self.cloth_offsets.iter().flat_map(|offset| offset.offset_m.into_iter()))
        {
            if !offset.is_finite() {
                return Err("non-finite contact-correction offset".into());
            }
        }
        Ok(())
    }

    /// Applies hair point and root offsets to the probe's sampled strand order.
    /// Out-of-range indices are an error (no silent skip).
    pub fn apply_to_strands(&self, strands: &mut [HairStrand]) -> Result<(), String> {
        for offset in &self.hair_offsets {
            let strand = strands
                .get_mut(offset.strand)
                .ok_or_else(|| format!("hair offset strand {} out of range", offset.strand))?;
            let point = strand
                .control_points
                .get_mut(offset.point)
                .ok_or_else(|| format!("hair offset point {} out of range", offset.point))?;
            *point += Vec3::from_array(offset.offset_m);
        }
        for offset in &self.root_offsets {
            let strand = strands
                .get_mut(offset.strand)
                .ok_or_else(|| format!("root offset strand {} out of range", offset.strand))?;
            strand.root_pos += Vec3::from_array(offset.offset_m);
        }
        Ok(())
    }

    /// Applies hair/root offsets when the preview sampled a different strand
    /// budget than the receipt's 1000-strand probe (for example the round-59
    /// L2 ladder: Hero 68005, Near 67005, Crowd 66005, Impostor 65005).
    /// Offset `strand` indices are in the receipt sample basis: source curve
    /// index = `strand * curve_count / sample_count`. That source curve is
    /// found in the current rendered budget by the same
    /// `index * curve_count / rendered_count` sampling rule as
    /// `AuthoredGroom::strands_at_pose`.
    ///
    /// Near-complete budgets (for example the 67,005/66,005/65,005 L2 tiers)
    /// have a sparse sampling grid: the exact `by_curve` intersection can be
    /// tiny (0 hair / 5 roots at L2) even though ~98.5% of source curves are
    /// present. When `rendered_count >= sample_count` and the exact index is
    /// absent, this maps to the nearest rendered source curve by binary
    /// search, keeping the receipt contact applied at those budgets. Lower
    /// budgets (< sample_count) keep the original exact-match-only behavior.
    /// Returns (hair point offsets, root offsets) actually applied.
    pub fn apply_to_sampled_strands(
        &self,
        strands: &mut [HairStrand],
        curve_count: usize,
    ) -> Result<(usize, usize), String> {
        let sample_count = self.root_offsets.len().max(
            self.hair_offsets.iter().map(|o| o.strand + 1).max().unwrap_or(0),
        );
        if strands.is_empty() || curve_count == 0 || sample_count == 0 {
            return Ok((0, 0));
        }
        let rendered_count = strands.len();
        let mut by_curve = std::collections::HashMap::with_capacity(rendered_count);
        let mut sorted_curves = Vec::with_capacity(rendered_count);
        for rendered_index in 0..rendered_count {
            let curve_index =
                (rendered_index as u64 * curve_count as u64 / rendered_count as u64) as usize;
            by_curve.insert(curve_index, rendered_index);
            sorted_curves.push(curve_index);
        }
        let rendered_index_for = |curve_index: usize| -> Option<usize> {
            if let Some(&rendered_index) = by_curve.get(&curve_index) {
                return Some(rendered_index);
            }
            if rendered_count < sample_count {
                return None;
            }
            match sorted_curves.binary_search(&curve_index) {
                Ok(position) => Some(position),
                Err(position) => {
                    let left = position.checked_sub(1).map(|i| (curve_index - sorted_curves[i], i));
                    let right = sorted_curves
                        .get(position)
                        .map(|&curve| (curve - curve_index, position));
                    match (left, right) {
                        (Some((left_distance, left_index)), Some((right_distance, right_index))) => {
                            if left_distance <= right_distance {
                                Some(left_index)
                            } else {
                                Some(right_index)
                            }
                        }
                        (Some((_, index)), None) | (None, Some((_, index))) => Some(index),
                        (None, None) => None,
                    }
                }
            }
        };
        let mut hair_applied = 0usize;
        let mut root_applied = 0usize;
        for offset in &self.hair_offsets {
            let curve_index = (offset.strand as u64 * curve_count as u64 / sample_count as u64) as usize;
            let Some(rendered_index) = rendered_index_for(curve_index) else { continue };
            let point = strands[rendered_index]
                .control_points
                .get_mut(offset.point)
                .ok_or_else(|| format!("hair offset point {} out of range", offset.point))?;
            *point += Vec3::from_array(offset.offset_m);
            hair_applied += 1;
        }
        for offset in &self.root_offsets {
            let curve_index = (offset.strand as u64 * curve_count as u64 / sample_count as u64) as usize;
            let Some(rendered_index) = rendered_index_for(curve_index) else { continue };
            strands[rendered_index].root_pos += Vec3::from_array(offset.offset_m);
            root_applied += 1;
        }
        Ok((hair_applied, root_applied))
    }

    /// Vec3 variant for the source-intake PreviewMesh positions.
    pub fn apply_to_cloth_vec3(&self, positions: &mut [Vec3]) -> Result<(), String> {
        for offset in &self.cloth_offsets {
            let point = positions
                .get_mut(offset.vertex)
                .ok_or_else(|| format!("cloth offset vertex {} out of range", offset.vertex))?;
            *point += Vec3::from_array(offset.offset_m);
        }
        Ok(())
    }

    /// Applies cloth vertex offsets to the probe's global top+shorts vertex order.
    pub fn apply_to_cloth_positions(&self, positions: &mut [[f32; 3]]) -> Result<(), String> {
        for offset in &self.cloth_offsets {
            let point = positions
                .get_mut(offset.vertex)
                .ok_or_else(|| format!("cloth offset vertex {} out of range", offset.vertex))?;
            let p = Vec3::from_array(*point) + Vec3::from_array(offset.offset_m);
            *point = p.to_array();
        }
        Ok(())
    }
}
