// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Detail mesh: real toes, fingers and ankles on every learned body.
//!
//! The learned shape space ([`PersonaShapeSpace`]) has the right proportions
//! but was made for tracking bodies: its feet are mittens and its fingers
//! are partly fused, which breaks close-ups. The detail mesh is MakeHuman's
//! CC0 base mesh, wrapped once onto the shape space's mean body by
//! `scripts/persona/makehuman_detail.py` (non-rigid ICP), with a binding:
//! each detail vertex blends the displacement of its nearest learned-body
//! vertices. [`PersonaDetailMesh::transfer`] carries any learned body
//! (presets, fits, breast and age layers) onto the detail mesh.

#![forbid(unsafe_code)]

use crate::shape_layers::BodyRecipe;
use crate::shape_space::{PersonaShapeSpace, ShapeSpaceError};
use bevy_math::Vec3;

/// A detail mesh bound to a learned shape space.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonaDetailMesh {
    /// Rest positions on the mean body (metres, feet at y = 0).
    pub rest: Vec<Vec3>,
    /// Triangles.
    pub faces: Vec<[u32; 3]>,
    /// Per-vertex region, as in [`PersonaShapeSpace::regions`].
    pub regions: Vec<u8>,
    k: usize,
    idx: Vec<u32>,
    w: Vec<f32>,
}

impl PersonaDetailMesh {
    /// Reads a `.psdm` file.
    ///
    /// # Errors
    /// Returns a [`ShapeSpaceError`] for a malformed file.
    pub fn from_bytes(b: &[u8]) -> Result<Self, ShapeSpaceError> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], ShapeSpaceError> {
            let end = at.checked_add(n).ok_or(ShapeSpaceError::Truncated)?;
            let s = b.get(at..end).ok_or(ShapeSpaceError::Truncated)?;
            at = end;
            Ok(s)
        };
        if take(4)? != b"PSDM" {
            return Err(ShapeSpaceError::BadMagic);
        }
        let mut u = || -> Result<u32, ShapeSpaceError> {
            let s = take(4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let version = u()?;
        if version != 1 {
            return Err(ShapeSpaceError::Version(version));
        }
        let (nv, nf, k) = (u()? as usize, u()? as usize, u()? as usize);
        let f32s = |s: &[u8]| -> Vec<f32> {
            s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let u32s = |s: &[u8]| -> Vec<u32> {
            s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let rest = f32s(take(nv * 12)?).chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        let faces: Vec<[u32; 3]> = u32s(take(nf * 12)?).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let idx = u32s(take(nv * k * 4)?);
        let w = f32s(take(nv * k * 4)?);
        let regions = take(nv)?.to_vec();
        if faces.iter().flatten().any(|&i| i as usize >= nv) {
            return Err(ShapeSpaceError::BadIndex);
        }
        Ok(Self { rest, faces, regions, k, idx, w })
    }

    /// Whether this binding fits `space` (same learned-body vertex count or more).
    #[must_use]
    pub fn fits(&self, space: &PersonaShapeSpace) -> bool {
        self.idx.iter().all(|&i| (i as usize) < space.mean.len())
    }

    /// Carries a learned body (positions from `space`, any height, feet at
    /// y = 0) onto the detail mesh.
    ///
    /// # Panics
    /// Panics if the binding does not [`fit`](Self::fits) `space`.
    #[must_use]
    pub fn transfer(&self, space: &PersonaShapeSpace, body: &[Vec3]) -> Vec<Vec3> {
        assert!(self.fits(space), "detail binding does not match this shape space");
        let lo = space.mean.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let s = body.iter().map(|p| p.y).fold(0.0_f32, f32::max) / space.mean_height_m();
        let mut out: Vec<Vec3> = self.rest.iter().map(|p| *p * s).collect();
        for (vi, o) in out.iter_mut().enumerate() {
            let mut d = Vec3::ZERO;
            for j in 0..self.k {
                let t = self.idx[vi * self.k + j] as usize;
                let mean = (space.mean[t] - Vec3::Y * lo) * s;
                d += (body[t] - mean) * self.w[vi * self.k + j];
            }
            *o += d;
        }
        let ground = out.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        for p in &mut out {
            p.y -= ground;
        }
        out
    }

    /// Makes a body from a recipe on the detail mesh.
    #[must_use]
    pub fn make_body(&self, space: &PersonaShapeSpace, recipe: &BodyRecipe) -> Vec<Vec3> {
        self.transfer(space, &space.make_body(recipe))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_mhr::PersonaBodyPreset;

    #[test]
    fn rejects_bad_files() {
        assert_eq!(PersonaDetailMesh::from_bytes(b"PSSP"), Err(ShapeSpaceError::BadMagic));
        assert_eq!(PersonaDetailMesh::from_bytes(b"PSDM\x01"), Err(ShapeSpaceError::Truncated));
    }

    /// Runs when both data files exist (scripts/persona/fetch_mhr.sh, makehuman_detail.py).
    #[test]
    fn presets_carry_onto_the_detail_mesh() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/persona/");
        let (Ok(a), Ok(b)) = (
            std::fs::read(format!("{dir}mhr_lod1_body20.pssp")),
            std::fs::read(format!("{dir}makehuman_detail.psdm")),
        ) else {
            eprintln!("skipping: data files missing");
            return;
        };
        let space = PersonaShapeSpace::from_bytes(&a).expect("pssp");
        let detail = PersonaDetailMesh::from_bytes(&b).expect("psdm");
        for p in PersonaBodyPreset::ALL {
            let body = space.preset_body(p);
            let v = detail.transfer(&space, &body);
            let h = v.iter().map(|q| q.y).fold(0.0_f32, f32::max);
            let want = p.measurements().height_cm * 0.01;
            // The detail head differs a little from the learned head.
            assert!((h - want).abs() < 0.03, "{} {h} vs {want}", p.display_name());
            // Hips: widest x at hip height stays within 2.5 cm of the learned body.
            let width = |pts: &[Vec3]| {
                pts.iter()
                    .filter(|q| (q.y / want - 0.50).abs() < 0.01 && q.x.abs() < 0.3)
                    .map(|q| q.x.abs())
                    .fold(0.0_f32, f32::max)
            };
            assert!((width(&v) - width(&body)).abs() < 0.025, "{}", p.display_name());
        }
    }
}
