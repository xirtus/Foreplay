// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Parity kernels intentionally use indexed matrix loops and exact f32
// coefficients needed for the OpenRigLogic round-trip checks.
#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

//! Clean-room forward kinematics and linear blend skinning for decoded DNA
//! 2.8 geometry.
//!
//! [`skin_dna_v28`] combines the decoded neutral joint transforms with the
//! default 9-attributes-per-joint [`DnaV28Evaluation::joint_outputs`] buffer
//! and skins every LOD mesh exactly like the repository's
//! `scripts/persona_riglogic_mesh.cpp` pose exporter:
//!
//! 1. Local joint matrices: translation and scale deltas are additive
//!    (`neutral_translation + delta[0..3]`, `1.0 + delta[6..9]`); the Euler
//!    rotation delta is converted to a quaternion with the document's
//!    rotation sequence/signs and composed as
//!    `neutral_rotation_quaternion * delta_rotation_quaternion` (matching the
//!    quaternion-config exporter's `bindQuaternion * deltaQuaternion`).
//! 2. World matrices: `world[j] = world[parent[j]] * local[j]` in the
//!    parent-first joint order.
//! 3. Skinning: `skin[j] = world[j] * inverse(bind_world[j])`, then each
//!    vertex is `sum(weight_i * (skin[joint_i] * rest_vertex)) / sum(weight_i)`
//!    (rest vertex when the weight sum is zero).
//!
//! Positions are returned in the decoded DNA's native coordinate system and
//! translation unit (for the reference streams: `left/up/front`, centimetres).
//! The mesh exporter's preview conversion (`x = -x`, centimetres to metres)
//! is intentionally left to the caller/example so this core stays in DNA
//! units; use [`to_preview_meters`] for the exact exporter basis conversion.
//!
//! Normals are also skinned: each vertex-layout normal is transformed by the
//! inverse transpose of the vertex's blended 3x3 skin matrix and normalised.
//! This is a standard LBS normal rule; there is no OpenRigLogic normal oracle
//! because the upstream exporter only emits positions. Passing `None` for the
//! evaluation gives the neutral/bind pose. Euler angles use the document's
//! [`DnaV28RotationSequence`] and per-axis signs; all six upstream sequences
//! are supported (the reference face/body use xyz).

use thiserror::Error;

use crate::dna_v28::{DnaV28Document, DnaV28MeshGeometry, DnaV28RotationSequence};
use crate::dna_v28_eval::DnaV28Evaluation;

/// Errors raised while building or applying a DNA 2.8 skin pose.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum DnaV28SkinError {
    /// The document has no `geom` layer.
    #[error("DNA document has no decoded geometry layer")]
    MissingGeometry,
    /// The requested LOD does not exist in this document.
    #[error("LOD {lod} is out of range for a {lod_count}-LOD document")]
    LodOutOfRange { lod: u16, lod_count: u16 },
    /// The evaluation belongs to a different LOD than the requested one.
    #[error("evaluation is for LOD {evaluation_lod}, requested LOD {lod}")]
    LodMismatch { lod: u16, evaluation_lod: u16 },
    /// The evaluation has no joint output buffer.
    #[error("evaluation has no joint_outputs (joint evaluation was unavailable)")]
    MissingJointOutputs,
    /// The evaluation's joint output buffer is not `9 * joint_count` floats.
    #[error("joint_outputs has {got} value(s); expected {expected} (9 per joint)")]
    JointOutputCount { expected: usize, got: usize },
    /// The neutral joint arrays have inconsistent lengths.
    #[error(
        "neutral joint data has inconsistent lengths: translations {translations}, rotations {rotations}, hierarchy {hierarchy}, expected {joints}"
    )]
    JointDataCount {
        joints: usize,
        translations: usize,
        rotations: usize,
        hierarchy: usize,
    },
    /// A joint's parent is not a root (self) or an earlier joint.
    #[error("joint {joint} has parent {parent}, which is not a root or an earlier joint")]
    JointParentOrder { joint: usize, parent: usize },
    /// The document carries an unknown raw rotation-sequence ID (valid IDs
    /// are 0..=5, covering all six upstream sequences).
    #[error("unknown DNA rotation sequence id {0} (expected one of 0..=5)")]
    UnsupportedRotationSequence(u32),
    /// The LOD mesh mapping is absent for an in-range LOD.
    #[error("no mesh LOD mapping exists for LOD {0}")]
    MissingLodMeshMapping(u16),
    /// A mapped mesh index is outside the decoded geometry array.
    #[error("LOD {lod} references missing mesh {mesh}")]
    MissingMesh { lod: u16, mesh: u16 },
    /// A skin-weight set has different weight/joint-index lengths.
    #[error("mesh {mesh} vertex {vertex} has {weights} weight(s) but {joints} joint index(es)")]
    SkinWeightCountMismatch {
        mesh: u16,
        vertex: u32,
        weights: usize,
        joints: usize,
    },
    /// A skin joint index is outside the document's joint array.
    #[error("mesh {mesh} vertex {vertex} references missing joint {joint}")]
    MissingSkinJoint { mesh: u16, vertex: u32, joint: u16 },
}

/// One skinned mesh for a LOD.
#[derive(Clone, Debug, PartialEq)]
pub struct DnaV28SkinnedMesh {
    pub mesh_index: u16,
    /// Posed positions in DNA (`DnaV28MeshGeometry::positions`) order, in the
    /// document's native coordinate system and translation unit.
    pub positions: Vec<[f32; 3]>,
    /// Posed normals in vertex-layout order (one per
    /// `DnaV28MeshGeometry::vertex_layouts` entry), normalised.
    pub normals: Vec<[f32; 3]>,
}

impl DnaV28SkinnedMesh {
    /// Posed positions in vertex-layout order. Layouts can repeat a position
    /// index (split normals/UVs), so this is the render-facing order; the
    /// unexpanded `positions` field is the exporter-compatible order.
    #[must_use]
    pub fn layout_positions(&self, mesh: &DnaV28MeshGeometry) -> Vec<[f32; 3]> {
        mesh.vertex_layouts
            .iter()
            .filter_map(|layout| self.positions.get(layout.position_index as usize).copied())
            .collect()
    }
}

/// Result of [`skin_dna_v28`].
#[derive(Clone, Debug, PartialEq)]
pub struct DnaV28SkinnedGeometry {
    pub lod: u16,
    pub meshes: Vec<DnaV28SkinnedMesh>,
}

type Mat4 = [[f32; 4]; 4];
type Vec4 = [f32; 4];

const IDENTITY: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn quaternion_from_euler(
    angles: [f32; 3],
    rotation_sequence: DnaV28RotationSequence,
    rotation_sign: [i32; 3],
) -> Vec4 {
    let angles = [
        angles[0] * rotation_sign[0] as f32,
        angles[1] * rotation_sign[1] as f32,
        angles[2] * rotation_sign[2] as f32,
    ];
    let half = [angles[0] * 0.5, angles[1] * 0.5, angles[2] * 0.5];
    let cos = [half[0].cos(), half[1].cos(), half[2].cos()];
    let sin = [half[0].sin(), half[1].sin(), half[2].sin()];
    let (sx, sy, sz) = (sin[0], sin[1], sin[2]);
    let (cx, cy, cz) = (cos[0], cos[1], cos[2]);
    // Same formulas and order as the evaluator's Euler builders and the
    // OpenRigLogic `tdm::quat::from_euler<Order>` parity path.
    match rotation_sequence {
        DnaV28RotationSequence::Xyz => [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        DnaV28RotationSequence::Xzy => [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
        DnaV28RotationSequence::Yxz => [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
        DnaV28RotationSequence::Yzx => [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        DnaV28RotationSequence::Zxy => [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        DnaV28RotationSequence::Zyx => [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
    }
}

fn quaternion_multiply(lhs: Vec4, rhs: Vec4) -> Vec4 {
    let (lx, ly, lz, lw) = (lhs[0], lhs[1], lhs[2], lhs[3]);
    let (rx, ry, rz, rw) = (rhs[0], rhs[1], rhs[2], rhs[3]);
    [
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry + ly * rw + lz * rx - lx * rz,
        lw * rz + lz * rw + lx * ry - ly * rx,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ]
}

fn degrees_to_radians(value: f32) -> f32 {
    const CONVERSION: f32 = (std::f64::consts::PI / 180.0) as f32;
    value * CONVERSION
}

fn local_matrix(translation: [f32; 3], rotation: Vec4, scale: [f32; 3]) -> Mat4 {
    // Mirrors `transform` in scripts/persona_riglogic_mesh.cpp: a quaternion
    // rotation matrix with each column multiplied by the per-axis scale,
    // followed by the translation in the last column.
    let (x, y, z, w) = (rotation[0], rotation[1], rotation[2], rotation[3]);
    let (sx, sy, sz) = (scale[0], scale[1], scale[2]);
    [
        [
            (1.0 - 2.0 * (y * y + z * z)) * sx,
            2.0 * (x * y - z * w) * sy,
            2.0 * (x * z + y * w) * sz,
            translation[0],
        ],
        [
            2.0 * (x * y + z * w) * sx,
            (1.0 - 2.0 * (x * x + z * z)) * sy,
            2.0 * (y * z - x * w) * sz,
            translation[1],
        ],
        [
            2.0 * (x * z - y * w) * sx,
            2.0 * (y * z + x * w) * sy,
            (1.0 - 2.0 * (x * x + y * y)) * sz,
            translation[2],
        ],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn matrix_multiply(lhs: &Mat4, rhs: &Mat4) -> Mat4 {
    let mut result = [[0.0_f32; 4]; 4];
    for (row, output) in result.iter_mut().enumerate() {
        for (column, value) in output.iter_mut().enumerate() {
            *value = lhs[row][0] * rhs[0][column]
                + lhs[row][1] * rhs[1][column]
                + lhs[row][2] * rhs[2][column]
                + lhs[row][3] * rhs[3][column];
        }
    }
    result
}

fn transform_point3(matrix: &Mat4, point: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * point[0] + matrix[0][1] * point[1] + matrix[0][2] * point[2] + matrix[0][3],
        matrix[1][0] * point[0] + matrix[1][1] * point[1] + matrix[1][2] * point[2] + matrix[1][3],
        matrix[2][0] * point[0] + matrix[2][1] * point[1] + matrix[2][2] * point[2] + matrix[2][3],
    ]
}

fn minor_matrix(
    matrix: &Mat4,
    dimensions: usize,
    excluded_row: usize,
    excluded_column: usize,
) -> Mat4 {
    let mut output = [[0.0_f32; 4]; 4];
    let mut out_row = 0;
    let mut out_column = 0;
    for in_row in 0..dimensions {
        for in_column in 0..dimensions {
            if in_row == excluded_row || in_column == excluded_column {
                continue;
            }
            output[out_row][out_column] = matrix[in_row][in_column];
            out_column += 1;
            if out_column == dimensions - 1 {
                out_column = 0;
                out_row += 1;
            }
        }
    }
    output
}

fn determinant(matrix: &Mat4, dimensions: usize) -> f32 {
    if dimensions == 1 {
        return matrix[0][0];
    }
    let mut result = 0.0_f32;
    let mut sign = 1.0_f32;
    for column in 0..dimensions {
        let minor = minor_matrix(matrix, dimensions, 0, column);
        result += sign * matrix[0][column] * determinant(&minor, dimensions - 1);
        sign = -sign;
    }
    result
}

fn adjoint(matrix: &Mat4) -> Mat4 {
    let mut result = [[0.0_f32; 4]; 4];
    for row in 0..4 {
        for column in 0..4 {
            let minor = minor_matrix(matrix, 4, row, column);
            let sign = if (row + column) % 2 == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            result[column][row] = sign * determinant(&minor, 3);
        }
    }
    result
}

/// Inverts a 4x4 matrix with the same determinant/adjoint routine as
/// `tdm::inverse` (the exporter calls it on every bind world matrix).
fn invert_matrix(matrix: &Mat4) -> Mat4 {
    let det = determinant(matrix, 4);
    if det == 0.0 {
        return [[0.0_f32; 4]; 4];
    }
    let adj = adjoint(matrix);
    let mut inverse = [[0.0_f32; 4]; 4];
    for row in 0..4 {
        for column in 0..4 {
            inverse[row][column] = adj[row][column] / det;
        }
    }
    inverse
}

/// Precomputed bind-pose skeleton data for repeated [`skin_dna_v28_with_cache`] calls.
///
/// Caches each joint's neutral quaternion, neutral world matrix, and inverted
/// neutral world matrix (`inverse(bind_world[j])`) so per-frame skinning avoids
/// recomputing neutral Euler->quaternion trigonometry and 4x4 cofactor inversions.
#[derive(Clone, Debug, PartialEq)]
pub struct DnaV28SkinCache {
    joint_count: usize,
    rotation_unit: u16,
    sequence: DnaV28RotationSequence,
    signs: [i32; 3],
    neutral_quaternions: Vec<Vec4>,
    neutral_world: Vec<Mat4>,
    neutral_world_inv: Vec<Mat4>,
}

impl DnaV28SkinCache {
    /// Precomputes neutral quaternions, neutral world matrices, and their
    /// inverses for `document`.
    pub fn new(document: &DnaV28Document) -> Result<Self, DnaV28SkinError> {
        let definition = &document.definition;
        let joint_count = definition.joint_names.len();
        let translations = &definition.neutral_joint_translations;
        let rotations = &definition.neutral_joint_rotations;
        let hierarchy = &definition.joint_hierarchy;
        if translations.len() != joint_count
            || rotations.len() != joint_count
            || hierarchy.len() != joint_count
        {
            return Err(DnaV28SkinError::JointDataCount {
                joints: joint_count,
                translations: translations.len(),
                rotations: rotations.len(),
                hierarchy: hierarchy.len(),
            });
        }
        let (sequence, signs) = document_rotation_config(document)?;
        let rotation_unit = document.descriptor.rotation_unit;
        let conversion = |value: f32| {
            if rotation_unit == 0 {
                degrees_to_radians(value)
            } else {
                value
            }
        };

        let mut neutral_quaternions = Vec::with_capacity(joint_count);
        let mut neutral_world = vec![IDENTITY; joint_count];
        for joint in 0..joint_count {
            let neutral_rotation = rotations[joint];
            let neutral_quaternion = quaternion_from_euler(
                [
                    conversion(neutral_rotation[0]),
                    conversion(neutral_rotation[1]),
                    conversion(neutral_rotation[2]),
                ],
                sequence,
                signs,
            );
            neutral_quaternions.push(neutral_quaternion);
            let local = local_matrix(translations[joint], neutral_quaternion, [1.0, 1.0, 1.0]);
            let parent = usize::from(hierarchy[joint]);
            if parent == joint || parent >= joint_count {
                neutral_world[joint] = local;
            } else if parent < joint {
                neutral_world[joint] = matrix_multiply(&neutral_world[parent], &local);
            } else {
                return Err(DnaV28SkinError::JointParentOrder { joint, parent });
            }
        }
        let neutral_world_inv = neutral_world.iter().map(invert_matrix).collect();
        Ok(Self {
            joint_count,
            rotation_unit,
            sequence,
            signs,
            neutral_quaternions,
            neutral_world,
            neutral_world_inv,
        })
    }

    /// Number of joints stored in this cache.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Checks whether this cache's joint count and rotation metadata still match `document`.
    #[must_use]
    pub(crate) fn matches_document(&self, document: &DnaV28Document) -> bool {
        if self.joint_count != document.definition.joint_names.len()
            || self.rotation_unit != document.descriptor.rotation_unit
        {
            return false;
        }
        match document_rotation_config(document) {
            Ok((sequence, signs)) => self.sequence == sequence && self.signs == signs,
            Err(_) => false,
        }
    }
}

fn document_rotation_config(
    document: &DnaV28Document,
) -> Result<(DnaV28RotationSequence, [i32; 3]), DnaV28SkinError> {
    match document.descriptor_ext.as_ref() {
        None => Ok((DnaV28RotationSequence::Xyz, [1_i32, 1, 1])),
        Some(ext) => Ok((
            DnaV28RotationSequence::from_raw(ext.rotation_sequence).ok_or(
                DnaV28SkinError::UnsupportedRotationSequence(ext.rotation_sequence),
            )?,
            ext.rotation_sign,
        )),
    }
}

fn build_joint_worlds_with_neutral_quats(
    document: &DnaV28Document,
    neutral_quaternions: Option<&[Vec4]>,
    deltas: Option<&[f32]>,
) -> Result<Vec<Mat4>, DnaV28SkinError> {
    let definition = &document.definition;
    let joint_count = definition.joint_names.len();
    let translations = &definition.neutral_joint_translations;
    let rotations = &definition.neutral_joint_rotations;
    let hierarchy = &definition.joint_hierarchy;
    if translations.len() != joint_count
        || rotations.len() != joint_count
        || hierarchy.len() != joint_count
    {
        return Err(DnaV28SkinError::JointDataCount {
            joints: joint_count,
            translations: translations.len(),
            rotations: rotations.len(),
            hierarchy: hierarchy.len(),
        });
    }
    let (sequence, signs) = document_rotation_config(document)?;
    let rotation_unit = document.descriptor.rotation_unit;
    let conversion = |value: f32| {
        if rotation_unit == 0 {
            degrees_to_radians(value)
        } else {
            value
        }
    };

    let mut world = vec![IDENTITY; joint_count];
    for joint in 0..joint_count {
        let neutral_translation = translations[joint];
        let delta = deltas.map(|values| &values[joint * 9..joint * 9 + 9]);
        let delta_translation = delta.map_or([0.0_f32; 3], |value| [value[0], value[1], value[2]]);
        let delta_rotation = delta.map_or([0.0_f32; 3], |value| [value[3], value[4], value[5]]);
        let delta_scale = delta.map_or([0.0_f32; 3], |value| [value[6], value[7], value[8]]);

        let translation = [
            neutral_translation[0] + delta_translation[0],
            neutral_translation[1] + delta_translation[1],
            neutral_translation[2] + delta_translation[2],
        ];
        let neutral_quaternion = match neutral_quaternions.and_then(|q| q.get(joint).copied()) {
            Some(cached) => cached,
            None => {
                let neutral_rotation = rotations[joint];
                quaternion_from_euler(
                    [
                        conversion(neutral_rotation[0]),
                        conversion(neutral_rotation[1]),
                        conversion(neutral_rotation[2]),
                    ],
                    sequence,
                    signs,
                )
            }
        };
        let rotation = if delta_rotation == [0.0, 0.0, 0.0] {
            quaternion_multiply(neutral_quaternion, [0.0, 0.0, 0.0, 1.0])
        } else {
            let delta_quaternion = quaternion_from_euler(
                [
                    conversion(delta_rotation[0]),
                    conversion(delta_rotation[1]),
                    conversion(delta_rotation[2]),
                ],
                sequence,
                signs,
            );
            quaternion_multiply(neutral_quaternion, delta_quaternion)
        };
        let scale = [
            1.0 + delta_scale[0],
            1.0 + delta_scale[1],
            1.0 + delta_scale[2],
        ];
        let local = local_matrix(translation, rotation, scale);
        let parent = usize::from(hierarchy[joint]);
        if parent == joint || parent >= joint_count {
            world[joint] = local;
        } else if parent < joint {
            world[joint] = matrix_multiply(&world[parent], &local);
        } else {
            return Err(DnaV28SkinError::JointParentOrder { joint, parent });
        }
    }
    Ok(world)
}

fn build_joint_worlds(
    document: &DnaV28Document,
    deltas: Option<&[f32]>,
) -> Result<Vec<Mat4>, DnaV28SkinError> {
    build_joint_worlds_with_neutral_quats(document, None, deltas)
}

/// Computes the neutral world matrices from a document's neutral transforms.
/// Useful for previewing an unposed skeleton without constructing an
/// evaluator.
pub fn neutral_world_matrices(
    document: &DnaV28Document,
) -> Result<Vec<[f32; 16]>, DnaV28SkinError> {
    Ok(build_joint_worlds(document, None)?
        .into_iter()
        .map(flatten_matrix)
        .collect())
}

fn flatten_matrix(matrix: Mat4) -> [f32; 16] {
    let mut result = [0.0_f32; 16];
    for row in 0..4 {
        for column in 0..4 {
            result[row * 4 + column] = matrix[row][column];
        }
    }
    result
}

/// Skins the LOD meshes using a precomputed [`DnaV28SkinCache`] to avoid
/// recomputing neutral world matrices and their 4x4 inverses on every pose.
pub fn skin_dna_v28_with_cache(
    document: &DnaV28Document,
    cache: &DnaV28SkinCache,
    evaluation: Option<&DnaV28Evaluation>,
    lod: u16,
) -> Result<DnaV28SkinnedGeometry, DnaV28SkinError> {
    if let Some(evaluation) = evaluation
        && evaluation.lod != lod
    {
        return Err(DnaV28SkinError::LodMismatch {
            lod,
            evaluation_lod: evaluation.lod,
        });
    }
    let delta_values = match evaluation {
        Some(evaluation) => Some(
            evaluation
                .joint_outputs
                .as_deref()
                .ok_or(DnaV28SkinError::MissingJointOutputs)?,
        ),
        None => None,
    };
    skin_dna_v28_deltas(document, Some(cache), delta_values, lod)
}

/// Skins the LOD meshes directly from raw 9-float-per-joint `joint_outputs`
/// using an optional precomputed [`DnaV28SkinCache`].
pub(crate) fn skin_dna_v28_deltas(
    document: &DnaV28Document,
    cache: Option<&DnaV28SkinCache>,
    delta_values: Option<&[f32]>,
    lod: u16,
) -> Result<DnaV28SkinnedGeometry, DnaV28SkinError> {
    let lod_count = document.descriptor.lod_count;
    if lod >= lod_count {
        return Err(DnaV28SkinError::LodOutOfRange { lod, lod_count });
    }
    let geometry = document
        .geometry
        .as_ref()
        .ok_or(DnaV28SkinError::MissingGeometry)?;
    let joint_count = document.definition.joint_names.len();
    let expected_outputs = joint_count
        .checked_mul(9)
        .ok_or(DnaV28SkinError::JointOutputCount {
            expected: usize::MAX,
            got: 0,
        })?;
    if let Some(outputs) = delta_values
        && outputs.len() != expected_outputs
    {
        return Err(DnaV28SkinError::JointOutputCount {
            expected: expected_outputs,
            got: outputs.len(),
        });
    }

    let usable_cache = cache.filter(|c| c.matches_document(document));
    let skin_matrices: Vec<Mat4> = if let Some(cached) = usable_cache {
        if let Some(deltas) = delta_values {
            let posed_world = build_joint_worlds_with_neutral_quats(
                document,
                Some(&cached.neutral_quaternions),
                Some(deltas),
            )?;
            (0..joint_count)
                .map(|joint| matrix_multiply(&posed_world[joint], &cached.neutral_world_inv[joint]))
                .collect()
        } else {
            (0..joint_count)
                .map(|joint| {
                    matrix_multiply(&cached.neutral_world[joint], &cached.neutral_world_inv[joint])
                })
                .collect()
        }
    } else {
        let neutral_world = build_joint_worlds(document, None)?;
        let posed_world = if delta_values.is_some() {
            build_joint_worlds(document, delta_values)?
        } else {
            neutral_world.clone()
        };
        (0..joint_count)
            .map(|joint| matrix_multiply(&posed_world[joint], &invert_matrix(&neutral_world[joint])))
            .collect()
    };

    let mesh_indices = document
        .definition
        .mesh_indices_for_lod(usize::from(lod))
        .ok_or(DnaV28SkinError::MissingLodMeshMapping(lod))?;
    let mut meshes = Vec::with_capacity(mesh_indices.len());
    for &mesh_index in mesh_indices {
        let mesh =
            geometry
                .meshes
                .get(usize::from(mesh_index))
                .ok_or(DnaV28SkinError::MissingMesh {
                    lod,
                    mesh: mesh_index,
                })?;
        meshes.push(skin_mesh(mesh, mesh_index, &skin_matrices)?);
    }
    Ok(DnaV28SkinnedGeometry { lod, meshes })
}

/// Skins the LOD meshes with the default evaluator's 9-float-per-joint output.
///
/// `evaluation` may be `None` for the neutral pose (all deltas zero). When it
/// is present its `lod` must equal `lod`, and its `joint_outputs` must be
/// `9 * joint_count` floats in the default Euler-angle attribute layout
/// `[tx, ty, tz, rx, ry, rz, sx, sy, sz]` per joint.
///
/// The returned positions stay in the decoded DNA's native coordinate system
/// and translation unit. For the repo exporter's preview basis use
/// [`to_preview_meters`].
pub fn skin_dna_v28(
    document: &DnaV28Document,
    evaluation: Option<&DnaV28Evaluation>,
    lod: u16,
) -> Result<DnaV28SkinnedGeometry, DnaV28SkinError> {
    if let Some(evaluation) = evaluation
        && evaluation.lod != lod
    {
        return Err(DnaV28SkinError::LodMismatch {
            lod,
            evaluation_lod: evaluation.lod,
        });
    }
    let delta_values = match evaluation {
        Some(evaluation) => Some(
            evaluation
                .joint_outputs
                .as_deref()
                .ok_or(DnaV28SkinError::MissingJointOutputs)?,
        ),
        None => None,
    };
    skin_dna_v28_deltas(document, None, delta_values, lod)
}

fn skin_mesh(
    mesh: &DnaV28MeshGeometry,
    mesh_index: u16,
    skin_matrices: &[Mat4],
) -> Result<DnaV28SkinnedMesh, DnaV28SkinError> {
    let joint_count = skin_matrices.len();
    let mut positions = Vec::with_capacity(mesh.positions.len());
    // Precomputed 3x3 normal matrix (inverse transpose of blended linear skin
    // matrix) once per position vertex so split vertex-layout seams reuse it.
    let mut normal_matrices: Vec<[[f32; 3]; 3]> = Vec::with_capacity(mesh.positions.len());

    for (vertex_index, &rest) in mesh.positions.iter().enumerate() {
        let vertex_index_u32 = vertex_index as u32;
        let Some(weights_set) = mesh.skin_weights.get(vertex_index) else {
            positions.push(rest);
            normal_matrices.push([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
            continue;
        };
        if weights_set.weights.len() != weights_set.joint_indices.len() {
            return Err(DnaV28SkinError::SkinWeightCountMismatch {
                mesh: mesh_index,
                vertex: vertex_index_u32,
                weights: weights_set.weights.len(),
                joints: weights_set.joint_indices.len(),
            });
        }
        let mut accumulated = [0.0_f32; 3];
        let mut total = 0.0_f32;
        let mut blended_linear = [[0.0_f32; 3]; 3];
        for (weight, &joint) in weights_set
            .weights
            .iter()
            .zip(weights_set.joint_indices.iter())
        {
            let joint_index = usize::from(joint);
            if joint_index >= joint_count {
                return Err(DnaV28SkinError::MissingSkinJoint {
                    mesh: mesh_index,
                    vertex: vertex_index_u32,
                    joint,
                });
            }
            let matrix = &skin_matrices[joint_index];
            let transformed = transform_point3(matrix, rest);
            accumulated[0] += transformed[0] * *weight;
            accumulated[1] += transformed[1] * *weight;
            accumulated[2] += transformed[2] * *weight;
            total += *weight;
            for row in 0..3 {
                for column in 0..3 {
                    blended_linear[row][column] += matrix[row][column] * *weight;
                }
            }
        }
        let point = if total > 0.0 {
            [
                accumulated[0] / total,
                accumulated[1] / total,
                accumulated[2] / total,
            ]
        } else {
            rest
        };
        positions.push(point);
        if total > 0.0 {
            for row in &mut blended_linear {
                for value in row.iter_mut() {
                    *value /= total;
                }
            }
            normal_matrices.push(compute_normal_matrix(&blended_linear));
        } else {
            normal_matrices.push([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        }
    }

    let mut normals = Vec::with_capacity(mesh.vertex_layouts.len());
    for layout in &mesh.vertex_layouts {
        let layout_normal = mesh
            .normals
            .get(layout.normal_index as usize)
            .copied()
            .unwrap_or([0.0, 0.0, 1.0]);
        let position_index = layout.position_index as usize;
        let matrix = normal_matrices.get(position_index).copied().unwrap_or([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        normals.push(apply_normal_matrix(&matrix, layout_normal));
    }

    Ok(DnaV28SkinnedMesh {
        mesh_index,
        positions,
        normals,
    })
}

fn compute_normal_matrix(matrix: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut cofactor = [[0.0_f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            let r0 = (row + 1) % 3;
            let r1 = (row + 2) % 3;
            let c0 = (column + 1) % 3;
            let c1 = (column + 2) % 3;
            cofactor[row][column] =
                matrix[r0][c0] * matrix[r1][c1] - matrix[r0][c1] * matrix[r1][c0];
        }
    }
    let determinant = matrix[0][0] * cofactor[0][0]
        + matrix[0][1] * cofactor[0][1]
        + matrix[0][2] * cofactor[0][2];
    if determinant.abs() > 1.0e-12 {
        let scale = 1.0 / determinant;
        for row in &mut cofactor {
            for value in row.iter_mut() {
                *value *= scale;
            }
        }
        cofactor
    } else {
        *matrix
    }
}

#[inline]
fn apply_normal_matrix(matrix: &[[f32; 3]; 3], normal: [f32; 3]) -> [f32; 3] {
    let transformed = [
        matrix[0][0] * normal[0] + matrix[0][1] * normal[1] + matrix[0][2] * normal[2],
        matrix[1][0] * normal[0] + matrix[1][1] * normal[1] + matrix[1][2] * normal[2],
        matrix[2][0] * normal[0] + matrix[2][1] * normal[1] + matrix[2][2] * normal[2],
    ];
    let length = (transformed[0] * transformed[0]
        + transformed[1] * transformed[1]
        + transformed[2] * transformed[2])
        .sqrt();
    if length > 0.0 && length.is_finite() {
        [
            transformed[0] / length,
            transformed[1] / length,
            transformed[2] / length,
        ]
    } else {
        normal
    }
}

/// Applies the repository mesh exporter's preview basis conversion to skinned
/// positions: the decoded face/body streams are `left/up/front` centimetres,
/// while the exporter's GLB/OBJ preview writes `right/up/front` metres.
///
/// This flips X and multiplies by `0.01`. For a document whose axis system or
/// translation unit differs this function still applies only the reference
/// stream's exporter convention (use it only to compare against that exporter,
/// not as a general coordinate-system converter).
#[must_use]
pub fn to_preview_meters(document: &DnaV28Document, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let meters = if document.descriptor.translation_unit == 0 {
        0.01_f32
    } else {
        1.0_f32
    };
    let flip = document.descriptor.coordinate_system.x == 0;
    positions
        .iter()
        .map(|position| {
            [
                if flip { -position[0] } else { position[0] } * meters,
                position[1] * meters,
                position[2] * meters,
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dna_v28_eval::DnaV28Evaluator;
    use std::path::PathBuf;

    fn reference_face() -> Option<PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping real-file skinning assertion: {} is absent",
                path.display()
            );
            None
        }
    }

    fn reference_body() -> Option<PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna",
        );
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping real-file skinning assertion: {} is absent",
                path.display()
            );
            None
        }
    }

    fn export_pose_raw(document: &DnaV28Document, pose: &str) -> Vec<f32> {
        document
            .definition
            .raw_control_names
            .iter()
            .map(|name| match pose {
                "neutral" => 0.0,
                "blink" if name.ends_with(".eyeBlinkL") || name.ends_with(".eyeBlinkR") => 1.0,
                "smile" if name.ends_with(".mouthCornerPullL") => 0.82,
                "smile" if name.ends_with(".mouthCornerPullR") => 0.76,
                "smile" if name.ends_with(".jawOpen") => 0.16,
                "jaw-open" if name.ends_with(".jawOpen") => 0.77,
                _ => 0.0,
            })
            .collect()
    }

    fn fnv1a64(values: &[f32]) -> u64 {
        let mut hash = 14_695_981_039_346_656_037_u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(1_099_511_628_211);
            }
        }
        hash
    }

    fn scaled_positions(skinned: &DnaV28SkinnedGeometry) -> Vec<f32> {
        skinned
            .meshes
            .iter()
            .flat_map(|mesh| mesh.positions.iter())
            .flat_map(|position| [position[0] * 0.01, position[1] * 0.01, position[2] * 0.01])
            .collect()
    }

    #[test]
    fn matrix_inverse_and_quaternion_helpers_are_sane() {
        let q = quaternion_from_euler([0.2, -0.3, 0.4], DnaV28RotationSequence::Xyz, [1, 1, 1]);
        let identity = quaternion_multiply(q, [-q[0], -q[1], -q[2], q[3]]);
        assert!(identity[0].abs() < 1.0e-6);
        assert!(identity[1].abs() < 1.0e-6);
        assert!(identity[2].abs() < 1.0e-6);
        assert!((identity[3] - 1.0).abs() < 1.0e-6);

        let local = local_matrix([1.0, 2.0, 3.0], q, [1.1, 0.9, 1.2]);
        let inverse = invert_matrix(&local);
        let product = matrix_multiply(&local, &inverse);
        for row in 0..4 {
            for column in 0..4 {
                let expected = f32::from(u8::from(row == column));
                assert!(
                    (product[row][column] - expected).abs() < 1.0e-5,
                    "inverse mismatch at {row},{column}: {}",
                    product[row][column]
                );
            }
        }
    }

    #[test]
    fn real_face_skinning_poses_near_openriglogic_exported_obj() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();

        // Oracle sample positions from the full-precision OpenRigLogic oracle
        // probe (raw basis, metres): (pose, vertex, xyz).
        let samples: &[(&str, u32, [f32; 3])] = &[
            ("neutral", 0, [-0.017739773, 1.428673983, 0.108263306]),
            ("neutral", 10237, [0.052786816, 1.528989673, 0.075926624]),
            ("blink", 0, [-0.017739773, 1.428673983, 0.108263306]),
            ("blink", 10237, [0.052779511, 1.528976202, 0.075923063]),
            ("smile", 0, [-0.021627257, 1.43312645, 0.101983532]),
            ("smile", 10237, [0.052766681, 1.528981447, 0.075911447]),
            ("jaw-open", 0, [-0.01757261, 1.425662637, 0.106394261]),
            ("jaw-open", 10237, [0.052686442, 1.528949738, 0.075855188]),
        ];

        let expected_hashes = [
            ("neutral", 0x5e23_cb38_785f_730a_u64),
            ("blink", 0xc767_162d_a5c5_53c5_u64),
            ("smile", 0xfb53_964d_1b37_bb1e_u64),
            ("jaw-open", 0x6332_e24e_acf2_4d0e_u64),
        ];
        for (pose, expected_hash) in expected_hashes {
            let raw = export_pose_raw(&document, pose);
            let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
            let skinned = skin_dna_v28(&document, Some(&evaluation), 0).unwrap();
            assert_eq!(skinned.lod, 0);
            assert_eq!(skinned.meshes.len(), 9);
            let total = skinned
                .meshes
                .iter()
                .map(|mesh| mesh.positions.len())
                .sum::<usize>();
            assert_eq!(total, 33_845);
            let scaled = scaled_positions(&skinned);
            assert_eq!(scaled.len(), 101_535);
            // Scalar snapshot of this implementation. It differs from the
            // OpenRigLogic preview hash only at float-rounding scale (max
            // abs diff <= 5.96e-7 m for these poses).
            assert_eq!(fnv1a64(&scaled), expected_hash, "pose {pose}");
            for &(sample_pose, vertex, expected) in samples {
                if sample_pose != pose {
                    continue;
                }
                let got = &scaled[vertex as usize * 3..vertex as usize * 3 + 3];
                for (axis, want) in expected.iter().enumerate() {
                    assert!(
                        (got[axis] - want).abs() < 1.0e-6,
                        "pose {pose} vertex {vertex} axis {axis}: got {} want {want}",
                        got[axis]
                    );
                }
            }
            for mesh in &skinned.meshes {
                let geometry =
                    &document.geometry.as_ref().unwrap().meshes[mesh.mesh_index as usize];
                assert_eq!(mesh.normals.len(), geometry.vertex_layouts.len());
                assert!(
                    mesh.positions
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite())
                );
                assert!(mesh.normals.iter().flatten().all(|value| value.is_finite()));
                for normal in &mesh.normals {
                    let length =
                        (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                            .sqrt();
                    assert!((length - 1.0).abs() < 1.0e-5, "non-unit normal {length}");
                }
            }
        }
    }

    #[test]
    fn real_face_neutral_with_and_without_evaluation_agree() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        let raw = export_pose_raw(&document, "neutral");
        let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
        assert!(
            evaluation
                .joint_outputs
                .as_ref()
                .unwrap()
                .iter()
                .all(|&v| v == 0.0)
        );
        let with_evaluation = skin_dna_v28(&document, Some(&evaluation), 0).unwrap();
        let without_evaluation = skin_dna_v28(&document, None, 0).unwrap();
        assert_eq!(with_evaluation, without_evaluation);
    }

    #[test]
    fn real_body_skinning_uses_quaternion_and_twist_swing_joint_outputs() {
        let Some(path) = reference_body() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        let raw: Vec<f32> = (0..document.definition.raw_control_names.len())
            .map(|i| ((i as u64).wrapping_mul(2_654_435_761) >> 16 & 0xFFFF) as f32 / 65_535.0)
            .collect();
        let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
        assert_eq!(evaluation.joint_outputs.as_ref().unwrap().len(), 342 * 9);
        let skinned = skin_dna_v28(&document, Some(&evaluation), 0).unwrap();
        assert_eq!(skinned.meshes.len(), 1);
        assert_eq!(skinned.meshes[0].mesh_index, 0);
        assert_eq!(skinned.meshes[0].positions.len(), 30_455);
        assert_eq!(
            skinned.meshes[0].normals.len(),
            document.geometry.as_ref().unwrap().meshes[0]
                .vertex_layouts
                .len()
        );
        assert!(
            skinned.meshes[0]
                .positions
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
    }

    fn axis_angle_quaternion(axis: usize, angle: f32) -> Vec4 {
        let half = angle * 0.5;
        let sin = half.sin();
        let cos = half.cos();
        match axis {
            0 => [sin, 0.0, 0.0, cos],
            1 => [0.0, sin, 0.0, cos],
            2 => [0.0, 0.0, sin, cos],
            _ => unreachable!("Euler axis is 0, 1, or 2"),
        }
    }

    /// Independent reference for the upstream Euler formulas. The named matrix
    /// composition (for example Rx*Ry*Rz for Xyz) is the reverse axis order in
    /// our Hamilton `quaternion_multiply`.
    fn quaternion_from_euler_by_axis_product(
        angles: [f32; 3],
        sequence: DnaV28RotationSequence,
        rotation_sign: [i32; 3],
    ) -> Vec4 {
        let mut result = [0.0_f32, 0.0, 0.0, 1.0];
        for axis in sequence.axes().into_iter().rev() {
            let angle = angles[axis] * rotation_sign[axis] as f32;
            result = quaternion_multiply(result, axis_angle_quaternion(axis, angle));
        }
        result
    }

    fn assert_quaternions_equivalent(actual: Vec4, expected: Vec4, context: &str) {
        let dot = actual[0] * expected[0]
            + actual[1] * expected[1]
            + actual[2] * expected[2]
            + actual[3] * expected[3];
        let sign = if dot < 0.0 { -1.0_f32 } else { 1.0_f32 };
        for component in 0..4 {
            assert!(
                (actual[component] * sign - expected[component]).abs() < 2.0e-6,
                "{context}: component {component}: got {actual:?}, expected {expected:?}"
            );
        }
    }

    fn reference_neutral_worlds(
        document: &DnaV28Document,
        sequence: DnaV28RotationSequence,
    ) -> Vec<Mat4> {
        let definition = &document.definition;
        let signs = document
            .descriptor_ext
            .as_ref()
            .map_or([1_i32, 1, 1], |ext| ext.rotation_sign);
        let conversion = |value: f32| {
            if document.descriptor.rotation_unit == 0 {
                degrees_to_radians(value)
            } else {
                value
            }
        };
        let mut world = vec![IDENTITY; definition.joint_names.len()];
        for joint in 0..world.len() {
            let angles = [
                conversion(definition.neutral_joint_rotations[joint][0]),
                conversion(definition.neutral_joint_rotations[joint][1]),
                conversion(definition.neutral_joint_rotations[joint][2]),
            ];
            let rotation = quaternion_from_euler_by_axis_product(angles, sequence, signs);
            let local = local_matrix(
                definition.neutral_joint_translations[joint],
                rotation,
                [1.0, 1.0, 1.0],
            );
            let parent = usize::from(definition.joint_hierarchy[joint]);
            world[joint] = if parent == joint || parent >= world.len() {
                local
            } else {
                matrix_multiply(&world[parent], &local)
            };
        }
        world
    }

    #[test]
    fn all_six_euler_sequences_match_axis_quaternion_composition() {
        let angle_sets = [
            [0.1_f32, 0.2, 0.3],
            [-0.8, 0.4, -0.25],
            [1.3, -0.4, 0.7],
            [-2.1, 0.9, -1.2],
        ];
        let sign_sets = [
            [1_i32, 1, 1],
            [-1, 1, 1],
            [1, -1, 1],
            [1, 1, -1],
            [-1, -1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, -1],
        ];
        for sequence in DnaV28RotationSequence::ALL {
            for angles in angle_sets {
                for signs in sign_sets {
                    let actual = quaternion_from_euler(angles, sequence, signs);
                    let expected = quaternion_from_euler_by_axis_product(angles, sequence, signs);
                    assert_quaternions_equivalent(
                        actual,
                        expected,
                        &format!("{} {angles:?} {signs:?}", sequence.name()),
                    );
                }
            }
        }
        // The xyz path is the historical reference order; its constants and
        // multiplication order must remain unchanged.
        let xyz = quaternion_from_euler(
            [
                30.0_f32.to_radians(),
                (-45.0_f32).to_radians(),
                (-15.0_f32).to_radians(),
            ],
            DnaV28RotationSequence::Xyz,
            [1, 1, 1],
        );
        let expected = [0.188_823_7_f32, -0.397_692_6, -0.018_283, 0.897_692_6];
        assert_quaternions_equivalent(xyz, expected, "upstream xyz reference quaternion");
    }

    #[test]
    fn neutral_world_matrices_use_every_document_rotation_sequence() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        for sequence in DnaV28RotationSequence::ALL {
            let mut changed = document.clone();
            changed.descriptor_ext.as_mut().unwrap().rotation_sequence = sequence.raw();
            let actual = neutral_world_matrices(&changed).unwrap();
            let expected: Vec<[f32; 16]> = reference_neutral_worlds(&changed, sequence)
                .into_iter()
                .map(flatten_matrix)
                .collect();
            assert_eq!(actual.len(), expected.len());
            for (joint, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 2.0e-5,
                        "{} joint {joint} coefficient {index}: got {actual}, want {expected}",
                        sequence.name()
                    );
                }
            }
        }

        let mut unknown = document;
        unknown.descriptor_ext.as_mut().unwrap().rotation_sequence = 6;
        assert_eq!(
            neutral_world_matrices(&unknown).unwrap_err(),
            DnaV28SkinError::UnsupportedRotationSequence(6)
        );
    }

    #[test]
    fn skinning_accepts_an_alternate_document_rotation_sequence() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let mut document = DnaV28Document::parse(&bytes).unwrap();
        document.descriptor_ext.as_mut().unwrap().rotation_sequence =
            DnaV28RotationSequence::Zyx.raw();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        let raw = export_pose_raw(&document, "smile");
        let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
        let skinned = skin_dna_v28(&document, Some(&evaluation), 0).unwrap();
        assert_eq!(skinned.meshes.len(), 9);
        let total: usize = skinned.meshes.iter().map(|mesh| mesh.positions.len()).sum();
        assert_eq!(total, 33_845);
        assert!(
            skinned
                .meshes
                .iter()
                .flat_map(|mesh| mesh.positions.iter())
                .flatten()
                .all(|value| value.is_finite())
        );
    }

    #[test]
    fn skin_cache_matches_uncached_within_1e_6_and_reports_perf() {
        use crate::dna_v28::{
            DnaV28CoordinateSystem, DnaV28Definition, DnaV28Descriptor, DnaV28Geometry,
            DnaV28LodMapping, DnaV28SurjectiveMapping, DnaV28VertexLayout,
            DnaV28VertexSkinWeights,
        };
        use std::hint::black_box;
        use std::time::Instant;

        // Build a synthetic 256-joint, 2,000-vertex, 8,000-layout-corner mesh so
        // parity and speedup are always verified without external fixtures.
        let joint_count = 256_usize;
        let vert_count = 2_000_usize;
        let joint_names: Vec<String> = (0..joint_count).map(|j| format!("j_{j}")).collect();
        let joint_hierarchy: Vec<u16> = (0..joint_count)
            .map(|j| if j == 0 { 0 } else { (j / 2) as u16 })
            .collect();
        let neutral_joint_translations: Vec<[f32; 3]> = (0..joint_count)
            .map(|j| [0.5 * (j % 7) as f32, 0.25 * (j % 5) as f32, 0.1 * (j % 3) as f32])
            .collect();
        let neutral_joint_rotations: Vec<[f32; 3]> = (0..joint_count)
            .map(|j| [(j % 11) as f32 * 2.0, -((j % 7) as f32), (j % 5) as f32])
            .collect();
        let positions: Vec<[f32; 3]> = (0..vert_count)
            .map(|v| [v as f32 * 0.01, (v % 31) as f32 * 0.02, (v % 17) as f32 * 0.03])
            .collect();
        let normals: Vec<[f32; 3]> = (0..vert_count)
            .map(|v| {
                let x = ((v % 13) as f32 + 1.0) * 0.1;
                let y = ((v % 19) as f32 + 1.0) * 0.1;
                let z = 1.0_f32;
                let l = (x * x + y * y + z * z).sqrt();
                [x / l, y / l, z / l]
            })
            .collect();
        let skin_weights: Vec<DnaV28VertexSkinWeights> = (0..vert_count)
            .map(|v| DnaV28VertexSkinWeights {
                weights: vec![0.6, 0.3, 0.1],
                joint_indices: vec![
                    (v % joint_count) as u16,
                    ((v * 7 + 3) % joint_count) as u16,
                    ((v * 13 + 11) % joint_count) as u16,
                ],
            })
            .collect();
        let mut vertex_layouts = Vec::with_capacity(vert_count * 4);
        for v in 0..vert_count as u32 {
            for _ in 0..4 {
                vertex_layouts.push(DnaV28VertexLayout {
                    position_index: v,
                    texture_coordinate_index: 0,
                    normal_index: v,
                });
            }
        }
        let document = DnaV28Document {
            version: [2, 8],
            descriptor: DnaV28Descriptor {
                name: "synth_skin".to_owned(),
                archetype: 0,
                gender: 0,
                age: 25,
                metadata: Vec::new(),
                translation_unit: 0,
                rotation_unit: 0,
                coordinate_system: DnaV28CoordinateSystem { x: 0, y: 1, z: 2 },
                lod_count: 1,
                max_lod: 0,
                db_complexity: String::new(),
                db_name: String::new(),
            },
            definition: DnaV28Definition {
                lod_joint_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![(0..joint_count as u16).collect()],
                },
                lod_blend_shape_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![Vec::new()],
                },
                lod_animated_map_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![Vec::new()],
                },
                lod_mesh_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![vec![0]],
                },
                gui_control_names: Vec::new(),
                raw_control_names: Vec::new(),
                joint_names,
                blend_shape_channel_names: Vec::new(),
                animated_map_names: Vec::new(),
                mesh_names: vec!["mesh0".to_owned()],
                mesh_blend_shape_channel_mapping: DnaV28SurjectiveMapping {
                    from: Vec::new(),
                    to: Vec::new(),
                },
                joint_hierarchy,
                neutral_joint_translations,
                neutral_joint_rotations,
            },
            behavior: None,
            geometry: Some(DnaV28Geometry {
                meshes: vec![DnaV28MeshGeometry {
                    byte_size: 0,
                    vertex_position_count: positions.len() as u32,
                    vertex_texture_coordinate_count: 1,
                    vertex_normal_count: normals.len() as u32,
                    vertex_layout_count: vertex_layouts.len() as u32,
                    face_count: 0,
                    maximum_influence_per_vertex: 3,
                    skin_weight_count: skin_weights.len() as u32,
                    blend_shape_target_count: 0,
                    positions,
                    texture_coordinates: vec![[0.0, 0.0]],
                    normals,
                    vertex_layouts,
                    faces: Vec::new(),
                    skin_weights,
                    blend_shape_targets: Vec::new(),
                }],
            }),
            descriptor_ext: None,
            joint_behavior_metadata: None,
            twist_swing: None,
            rbf: None,
        };

        let mut joint_outputs = vec![0.0_f32; joint_count * 9];
        for j in 0..joint_count {
            if j % 8 == 0 {
                joint_outputs[j * 9] = 0.2;
                joint_outputs[j * 9 + 3] = 5.0;
                joint_outputs[j * 9 + 6] = 0.05;
            }
        }
        let evaluation = DnaV28Evaluation {
            lod: 0,
            rbf_values: Vec::new(),
            psd_values: Vec::new(),
            joint_outputs: Some(joint_outputs),
            blend_shape_outputs: None,
            animated_map_outputs: None,
            limitations: Vec::new(),
        };

        let cache = DnaV28SkinCache::new(&document).unwrap();
        let uncached = skin_dna_v28(&document, Some(&evaluation), 0).unwrap();
        let cached = skin_dna_v28_with_cache(&document, &cache, Some(&evaluation), 0).unwrap();
        assert_eq!(uncached.meshes.len(), cached.meshes.len());
        let mut max_pos_diff = 0.0_f32;
        let mut max_nrm_diff = 0.0_f32;
        for (a, b) in uncached.meshes.iter().zip(&cached.meshes) {
            for (pa, pb) in a.positions.iter().zip(&b.positions) {
                for k in 0..3 {
                    max_pos_diff = max_pos_diff.max((pa[k] - pb[k]).abs());
                }
            }
            for (na, nb) in a.normals.iter().zip(&b.normals) {
                for k in 0..3 {
                    max_nrm_diff = max_nrm_diff.max((na[k] - nb[k]).abs());
                }
            }
        }
        assert!(max_pos_diff < 1e-6, "pos diff {max_pos_diff}");
        assert!(max_nrm_diff < 1e-6, "nrm diff {max_nrm_diff}");

        let iters = 40;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(skin_dna_v28(black_box(&document), Some(black_box(&evaluation)), 0).unwrap());
        }
        let uncached_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(
                skin_dna_v28_with_cache(
                    black_box(&document),
                    black_box(&cache),
                    Some(black_box(&evaluation)),
                    0,
                )
                .unwrap(),
            );
        }
        let cached_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "DNA28_SKIN_BENCH (256j/2kv/8kl): uncached={uncached_us:.1}us -> cached={cached_us:.1}us ({:.2}x) max_pos_diff={max_pos_diff:.2e} max_nrm_diff={max_nrm_diff:.2e}",
            uncached_us / cached_us.max(1e-9)
        );
    }
}
