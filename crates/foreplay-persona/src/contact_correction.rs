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
        if receipt.schema != CONTACT_CORRECTION_SCHEMA {
            return Err(format!(
                "unexpected contact-correction schema {:?}",
                receipt.schema
            ));
        }
        Ok(receipt)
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
