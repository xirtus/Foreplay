// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Build neutral identities by mixing artist-authored facial or body sculpts.
//! Evaluate expression and pose correctives on the resulting neutral mesh.

use bevy_math::Vec3;
use thiserror::Error;

use crate::body_mhr::{PersonaBodySolver, SparseShapeBasis};

/// The neutral mesh and its quantized regional identity controls.
#[derive(Debug)]
pub struct PersonaMorphSpace {
    rest: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    bases: Vec<SparseShapeBasis>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PersonaMorphError {
    #[error("expected matching vertex order, triangle indices and valid mesh topology")]
    TopologyMismatch,
    #[error("expected finite vertex positions and representable sculpt displacements")]
    InvalidGeometry,
    #[error("expected a finite mask in [0, 1] with one value per vertex")]
    InvalidMask,
    #[error("expected one finite weight in [-1, 1] per sculpt")]
    InvalidWeights,
}

impl PersonaMorphSpace {
    pub fn new(rest: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> Result<Self, PersonaMorphError> {
        if rest.is_empty()
            || u32::try_from(rest.len()).is_err()
            || triangles.is_empty()
            || triangles
                .iter()
                .flatten()
                .any(|&index| index as usize >= rest.len())
        {
            return Err(PersonaMorphError::TopologyMismatch);
        }
        if rest.iter().any(|p| !p.is_finite()) {
            return Err(PersonaMorphError::InvalidGeometry);
        }
        Ok(Self {
            rest,
            triangles,
            bases: Vec::new(),
        })
    }

    /// Appends one sculpt and returns its weight index. A mask of zero keeps
    /// that vertex anchored, for example around shared eye or neck seams.
    pub fn add_sculpt(
        &mut self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        mask: Option<&[f32]>,
    ) -> Result<usize, PersonaMorphError> {
        if self.triangles != triangles || self.rest.len() != positions.len() {
            return Err(PersonaMorphError::TopologyMismatch);
        }
        if mask.is_some_and(|values| {
            values.len() != positions.len() || values.iter().any(|x| !(0.0..=1.0).contains(x))
        }) {
            return Err(PersonaMorphError::InvalidMask);
        }
        let deltas: Vec<_> = positions
            .iter()
            .zip(&self.rest)
            .enumerate()
            .map(|(index, (&sculpt, &rest))| (sculpt - rest) * mask.map_or(1.0, |v| v[index]))
            .collect();
        if deltas.iter().any(|d| !d.length_squared().is_finite()) {
            return Err(PersonaMorphError::InvalidGeometry);
        }
        let index = self.bases.len();
        self.bases
            .push(PersonaBodySolver::quantize_dense_basis(&deltas, 1e-6));
        Ok(index)
    }

    /// Generates a neutral mesh with the original topology. Every evaluation
    /// starts from the authored base, which prevents cumulative edits.
    pub fn sample(&self, weights: &[f32]) -> Result<Vec<Vec3>, PersonaMorphError> {
        if weights.len() != self.bases.len() || weights.iter().any(|w| !(-1.0..=1.0).contains(w)) {
            return Err(PersonaMorphError::InvalidWeights);
        }
        let mut positions = self.rest.clone();
        for (basis, &weight) in self.bases.iter().zip(weights) {
            basis.accumulate(weight, &mut positions);
        }
        Ok(positions)
    }
}

/// Checks that a body base and a sculpt share the same vertex count and
/// triangle order before the sculpt can be added to an identity morph space.
///
/// This is the array-based entry point for callers (for example the
/// Super Persona facade) that validate topology without depending on the
/// glTF/mesh types. Vertex indices out of range, unequal vertex counts or a
/// different triangle list produce [`PersonaMorphError::TopologyMismatch`].
pub fn validate_identity_sculpt_topology(
    rest: &[[f32; 3]],
    triangles: &[[u32; 3]],
    sculpt_positions: &[[f32; 3]],
    sculpt_triangles: &[[u32; 3]],
) -> Result<(), PersonaMorphError> {
    let rest = rest
        .iter()
        .map(|position| Vec3::new(position[0], position[1], position[2]))
        .collect();
    let mut space = PersonaMorphSpace::new(rest, triangles.to_vec())?;
    let sculpt = sculpt_positions
        .iter()
        .map(|position| Vec3::new(position[0], position[1], position[2]))
        .collect::<Vec<_>>();
    space.add_sculpt(&sculpt, sculpt_triangles, None)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_independent_sculpts_while_preserving_seam_anchors() {
        let rest = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        let triangles = [[0, 1, 2]];
        let mut space = PersonaMorphSpace::new(rest.clone(), triangles.to_vec()).unwrap();
        let sculpt = [Vec3::Z * 0.01, Vec3::X + Vec3::Z * 0.03, Vec3::Y];
        let second = [Vec3::ZERO, Vec3::X, Vec3::Y + Vec3::Z * 0.02];
        assert_eq!(
            space
                .add_sculpt(&sculpt, &triangles, Some(&[0.0, 1.0, 1.0]))
                .unwrap(),
            0
        );
        assert_eq!(space.add_sculpt(&second, &triangles, None).unwrap(), 1);
        let result = space.sample(&[0.5, -0.5]).unwrap();
        assert_eq!(result[0], rest[0]);
        assert!((result[1].z - 0.015).abs() < 1e-6);
        assert!((result[2].z + 0.010).abs() < 1e-6);
        assert_eq!(space.sample(&[0.0, 0.0]).unwrap(), rest);
        assert_eq!(
            space.add_sculpt(&sculpt, &[[1, 0, 2]], None),
            Err(PersonaMorphError::TopologyMismatch)
        );
        assert_eq!(
            space.sample(&[f32::NAN, 0.0]),
            Err(PersonaMorphError::InvalidWeights)
        );
    }
}
