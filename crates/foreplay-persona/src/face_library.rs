// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona's original identity recipes on a shared, Apache-licensed MHR bust.

use std::sync::OnceLock;

use bevy_math::{Vec2, Vec3};
use foreplay_core::metahuman_contextual::FacsControl;
use serde::{Deserialize, Serialize};

use crate::{
    identity_morph::PersonaMorphSpace, rig_eval::RAW_EXPRESSION_COUNT,
    skin_optics::SkinComplexionParams,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum PersonaFaceId {
    #[default]
    Dario,
    Ellis,
    Malik,
}

impl PersonaFaceId {
    pub const ALL: [Self; 3] = [Self::Dario, Self::Ellis, Self::Malik];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Dario => "Dario",
            Self::Ellis => "Ellis",
            Self::Malik => "Malik",
        }
    }

    pub fn complexion(self) -> SkinComplexionParams {
        let (melanin, hemoglobin_flush, oil_sheen, freckle_density) = match self {
            Self::Dario => (0.34, 0.30, 0.20, 0.09),
            Self::Ellis => (0.17, 0.38, 0.15, 0.27),
            Self::Malik => (0.69, 0.25, 0.25, 0.05),
        };
        SkinComplexionParams {
            melanin,
            hemoglobin_flush,
            oil_sheen,
            freckle_density,
            ..Default::default()
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    pub fn identity_key(self, body_key: u64) -> u64 {
        (body_key ^ (self.index() as u64 + 1)).wrapping_mul(0x100_0000_01b3)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersonaFacePose {
    Neutral,
    Blink,
    Smile,
    JawOpen,
}

impl PersonaFacePose {
    pub const ALL: [Self; 4] = [Self::Neutral, Self::Blink, Self::Smile, Self::JawOpen];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Neutral => "Neutral",
            Self::Blink => "Blink",
            Self::Smile => "Smile",
            Self::JawOpen => "Jaw open",
        }
    }

    pub const fn channels(self) -> &'static [(FacsControl, f32)] {
        use FacsControl::*;
        match self {
            Self::Neutral => &[],
            Self::Blink => &[(EyeBlinkLeft, 1.0), (EyeBlinkRight, 1.0)],
            Self::Smile => &[
                (MouthSmileLeft, 0.82),
                (MouthSmileRight, 0.76),
                (CheekSquintLeft, 0.35),
                (CheekSquintRight, 0.30),
                (JawOpen, 0.16),
            ],
            Self::JawOpen => &[(JawOpen, 0.77)],
        }
    }

    pub fn weights(self) -> [f32; RAW_EXPRESSION_COUNT] {
        let mut weights = [0.0; RAW_EXPRESSION_COUNT];
        for &(control, weight) in self.channels() {
            weights[control.index()] = weight;
        }
        weights
    }
}

#[derive(Debug)]
pub struct PersonaFaceMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: &'static [Vec2],
    pub indices: &'static [u32],
}

struct FaceBasis {
    rest: Vec<Vec3>,
    indices: Vec<u32>,
    uvs: Vec<Vec2>,
    deltas: Vec<Vec<Vec3>>,
    identities: [Vec<Vec3>; 3],
}

const SHAPES: usize = 15;
const IDENTITY_SHAPES: usize = 8;
static BASIS: OnceLock<FaceBasis> = OnceLock::new();

impl PersonaFaceMesh {
    pub fn evaluate(id: PersonaFaceId, weights: &[f32; RAW_EXPRESSION_COUNT]) -> Self {
        use FacsControl::*;
        let basis = BASIS.get_or_init(load_basis);
        let neutral = &basis.identities[id.index()];
        let mut positions = neutral.clone();
        let controls = [
            EyeBlinkLeft,
            EyeBlinkRight,
            JawOpen,
            MouthSmileLeft,
            MouthSmileRight,
            CheekSquintLeft,
            CheekSquintRight,
        ];
        for (control, delta) in controls.into_iter().zip(&basis.deltas[IDENTITY_SHAPES..]) {
            let raw = weights[control.index()];
            let weight = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Relax the upper lids in the neutral face while keeping full closure
            // at a blink of one. This avoids the template's wide-eyed rest gaze.
            let weight = if matches!(control, EyeBlinkLeft | EyeBlinkRight) {
                0.20 + 0.80 * weight
            } else {
                weight
            };
            if weight > 0.0 {
                for (position, displacement) in positions.iter_mut().zip(delta) {
                    *position += *displacement * weight;
                }
            }
        }
        let normals = mesh_normals(&positions, &basis.indices);
        Self {
            positions,
            normals,
            uvs: &basis.uvs,
            indices: &basis.indices,
        }
    }

    pub fn rest_positions() -> &'static [Vec3] {
        &BASIS.get_or_init(load_basis).rest
    }
}

pub fn mesh_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| v as usize);
        let normal = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        normals[a] += normal;
        normals[b] += normal;
        normals[c] += normal;
    }
    for n in &mut normals {
        *n = n.normalize_or(Vec3::Z);
    }
    normals
}

fn load_basis() -> FaceBasis {
    let b = include_bytes!("../data/mhr-face/bust.pfb");
    assert_eq!(&b[..4], b"PFB1");
    let u32_le = |s: &[u8]| u32::from_le_bytes(s.try_into().expect("four bytes"));
    let vertices = u32_le(&b[4..8]) as usize;
    let triangles = u32_le(&b[8..12]) as usize;
    assert_eq!(b[12] as usize, SHAPES);
    let index_start = 13 + vertices * 12;
    let delta_start = index_start + triangles * 12;
    assert_eq!(b.len(), delta_start + vertices * 6 * SHAPES);

    let rest: Vec<_> = b[13..index_start]
        .chunks_exact(12)
        .map(|v| {
            Vec3::new(
                f32::from_bits(u32_le(&v[..4])),
                f32::from_bits(u32_le(&v[4..8])),
                f32::from_bits(u32_le(&v[8..])),
            )
        })
        .collect();
    let indices: Vec<_> = b[index_start..delta_start]
        .chunks_exact(4)
        .map(u32_le)
        .collect();
    let deltas: Vec<Vec<Vec3>> = b[delta_start..]
        .chunks_exact(vertices * 6)
        .map(|shape| {
            shape
                .chunks_exact(6)
                .map(|d| {
                    let axis = |i| f32::from(i16::from_le_bytes([d[i], d[i + 1]])) * 0.000002;
                    Vec3::new(axis(0), axis(2), axis(4))
                })
                .collect()
        })
        .collect();
    let topology = indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect::<Vec<_>>();
    let mut morphs = PersonaMorphSpace::new(rest.clone(), topology.clone()).expect("bust topology");
    for id in PersonaFaceId::ALL {
        let sculpt = sculpt_identity(id, &rest, &deltas);
        morphs
            .add_sculpt(&sculpt, &topology, None)
            .expect("authored sculpt");
    }
    let identities = std::array::from_fn(|i| {
        let mut weights = [0.0; 3];
        weights[i] = 1.0;
        morphs.sample(&weights).expect("valid sculpt weights")
    });
    let uvs = rest
        .iter()
        .map(|p| {
            // Keep the frontal proportions stable across identities and expressions.
            let back = 1.0 - smoothstep(0.045, 0.085, p.z);
            Vec2::new(0.5 + 3.55 * p.x, (1.75 - p.y) / 0.405 + back * 0.04)
                .clamp(Vec2::ZERO, Vec2::ONE)
        })
        .collect();
    FaceBasis {
        rest,
        indices,
        uvs,
        deltas,
        identities,
    }
}

fn sculpt_identity(id: PersonaFaceId, rest: &[Vec3], deltas: &[Vec<Vec3>]) -> Vec<Vec3> {
    // Independent lower-face, midface, bridge, and cranial proportions complement
    // the statistical directions. Distances below are measured in meters.
    let (coefficients, jaw, cheeks, bridge, cranial, chin) = match id {
        PersonaFaceId::Dario => (
            [0.62, -0.9, 0.52, -0.6, 0.22, -0.12, 0.18, -0.15],
            0.075,
            -0.030,
            0.005,
            -0.021,
            0.003,
        ),
        PersonaFaceId::Ellis => (
            [-0.83, 0.72, -0.79, 0.38, -0.22, 0.44, -0.19, 0.14],
            -0.091,
            -0.018,
            0.002,
            0.041,
            0.003,
        ),
        PersonaFaceId::Malik => (
            [0.06, 0.28, 0.34, 0.92, 0.34, -0.17, -0.25, 0.35],
            0.04,
            0.096,
            -0.004,
            0.005,
            -0.005,
        ),
    };
    rest.iter()
        .enumerate()
        .map(|(i, &p)| {
            let band = |center: f32, width: f32| (-(p.y - center).powi(2) / width.powi(2)).exp();
            let neck = smoothstep(1.475, 1.518, p.y);
            let eye_anchor =
                1.0 - 0.86 * band(1.616, 0.014) * (-((p.x.abs() - 0.032) / 0.017).powi(2)).exp();
            let d = coefficients
                .iter()
                .zip(deltas)
                .fold(Vec3::ZERO, |sum, (&c, delta)| sum + delta[i] * c);
            let side = p.x
                * (jaw * band(1.535, 0.028)
                    + cheeks * band(1.599, 0.026)
                    + cranial * band(1.671, 0.036));
            let nose =
                band(1.602, 0.03) * (-(p.x / 0.016).powi(2)).exp() * smoothstep(0.118, 0.142, p.z);
            let chin = chin * band(1.521, 0.022) * smoothstep(0.092, 0.129, p.z);
            let shoulders = (1.0 - smoothstep(1.402, 1.482, p.y)) * p.x * 0.067;
            p + Vec3::X * shoulders
                + (d * eye_anchor
                    + Vec3::new(side * eye_anchor, -chin * 0.50, bridge * nose + chin))
                    * neck
        })
        .collect()
}

fn smoothstep(start: f32, end: f32, x: f32) -> f32 {
    let t = ((x - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_identities_and_anatomical_pose_targets() {
        let neutral = PersonaFacePose::Neutral.weights();
        for (i, id) in PersonaFaceId::ALL.into_iter().enumerate() {
            let a = PersonaFaceMesh::evaluate(id, &neutral);
            for other in &PersonaFaceId::ALL[..i] {
                let b = PersonaFaceMesh::evaluate(*other, &neutral);
                let separated = a
                    .positions
                    .iter()
                    .zip(b.positions)
                    .filter(|(p, q)| p.distance(*q) > 0.004)
                    .count();
                assert!(
                    separated > 200,
                    "{} needs a distinct neutral shape",
                    id.name()
                );
            }
            for pose in [
                PersonaFacePose::Blink,
                PersonaFacePose::Smile,
                PersonaFacePose::JawOpen,
            ] {
                let b = PersonaFaceMesh::evaluate(id, &pose.weights());
                assert_eq!(a.indices, b.indices);
                assert!(
                    a.positions
                        .iter()
                        .zip(&b.positions)
                        .any(|(p, q)| p.distance(*q) > 0.005)
                );
                assert!(b.normals.iter().all(|n| n.is_finite()));
            }
        }
    }
}
