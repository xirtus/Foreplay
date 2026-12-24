// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![forbid(unsafe_code)]

//! Clean-room indexed OpenRigLogic DNA generation-2 version-2.8 metadata reader.
//!
//! Layout reference: EpicGames/OpenRigLogic (MIT), `src/dna/DNA.h`,
//! `src/dna/LODMapping.h`, `src/dna/SurjectiveMapping.h`, and the `terse`
//! binary archive (network byte order, `u32` length prefixes).
//!
//! The layer directory itself is read by [`DnaInterchangeIndex`]. This module
//! decodes the indexed metadata layers:
//!
//! * `desc` (1.1): name, raw archetype/gender/age IDs, metadata pairs,
//!   translation/rotation units, coordinate-system axes, LOD count, max LOD,
//!   DB complexity and DB name.
//! * `defn` (1.1): the four per-LOD index mappings, every control/joint/mesh/
//!   blend-shape/animated-map name, the mesh -> blend-shape mapping, joint
//!   parent indices, and the neutral joint translations and rotations.
//! * `dsce` (1.0, optional): rotation sequence, per-axis rotation signs, and
//!   face winding order.
//! * `bhvr` (1.1, optional): the raw behavior arrays — GUI-to-raw and
//!   animated-map conditional tables, the sparse PSD matrix, joint groups, and
//!   blend-shape channel index lists. [`DnaV28Behavior::summary`] exposes the
//!   corresponding counts without walking the arrays.
//!
//! * `rbfb` + `rbfe` (1.0, optional): solver recipes, RBF pose scales, pose
//!   extensions (input/output control indices and weights), and pose-control
//!   names.
//! * `jbmd` (1.0, optional): per-joint translation/rotation/scale
//!   representation metadata.
//! * `twsw` (1.0, optional): raw twist and swing setup arrays.
//!
//! In addition, when the optional `geom` (1.1) layer is present, the full
//! per-mesh payload is materialized: positions, texture coordinates, normals,
//! vertex layouts, faces, skin weights and blend-shape targets. The old count
//! summary fields remain on [`DnaV28MeshGeometry`], and
//! [`DnaV28Geometry::fingerprint`] provides category totals with FNV-1a64
//! fingerprints over every decoded value.
//!
//! This decoder does not evaluate behavior; see `crate::dna_v28_eval` for the
//! clean-room evaluation bridge. It does not decode the `mlbh` or `mlbe`
//! layers. Both MC Tina references carry those two layer tags with all-zero
//! 24-byte and 20-byte bodies: the upstream reader reports zero ML controls,
//! zero neural networks, zero ML types and zero ML-joint arrays for both.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::dna_interchange::{DnaInterchangeError, DnaInterchangeIndex};

/// Errors produced while decoding a DNA 2.8 metadata stream.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DnaV28Error {
    /// The indexed layer directory itself was invalid.
    #[error("invalid indexed DNA directory: {0}")]
    Index(#[from] DnaInterchangeError),
    /// Only generation 2, version 2.8 streams are supported by this decoder.
    #[error("unsupported DNA file version {0}.{1}; expected 2.8")]
    UnsupportedFileVersion(u16, u16),
    /// A layer required for metadata decoding was absent.
    #[error("missing required `{0}` DNA layer")]
    MissingLayer(&'static str),
    /// A layer exists but has a version this decoder does not understand.
    #[error(
        "`{layer}` layer has version {generation}.{version}; expected {expected_generation}.{expected_version}"
    )]
    UnsupportedLayerVersion {
        layer: &'static str,
        generation: u16,
        version: u16,
        expected_generation: u16,
        expected_version: u16,
    },
    /// The layer ended before a declared field could be read.
    #[error("truncated `{layer}` layer at byte {offset}: need {needed} more byte(s)")]
    Truncated {
        layer: &'static str,
        offset: usize,
        needed: usize,
    },
    /// A string field was not valid UTF-8.
    #[error("invalid UTF-8 in `{layer}` layer while reading `{field}`")]
    InvalidUtf8 {
        layer: &'static str,
        field: &'static str,
    },
    /// The x/y/z (or u/v) arrays of a vector were not the same length.
    #[error("`{layer}` layer `{field}` parallel arrays have lengths {expected} and {actual}")]
    AxisLengthMismatch {
        layer: &'static str,
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Decoding consumed every declared field but bytes remained.
    #[error("`{layer}` layer has {len} trailing byte(s) after decoding")]
    TrailingBytes { layer: &'static str, len: usize },
    /// A geometry mesh's declared byte size did not match the decoded fields.
    #[error("`geom` layer mesh {mesh} declares {declared} bytes but decoding consumed {consumed}")]
    MeshSizeMismatch {
        mesh: usize,
        declared: usize,
        consumed: usize,
    },
    /// A geometry mesh's declared byte size runs past the layer end.
    #[error("`geom` layer mesh {mesh} extends past the end of the layer")]
    MeshOutOfBounds { mesh: usize },
    /// An RBF solver's declared byte size did not match the decoded fields.
    #[error(
        "`rbfb` layer solver {solver} declares {declared} bytes but decoding consumed {consumed}"
    )]
    RbfSolverSizeMismatch {
        solver: usize,
        declared: usize,
        consumed: usize,
    },
    /// An RBF solver's declared byte size runs past the layer end.
    #[error("`rbfb` layer solver {solver} extends past the end of the layer")]
    RbfSolverOutOfBounds { solver: usize },
}

/// One `key -> value` pair from the descriptor metadata table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28MetadataPair {
    pub key: String,
    pub value: String,
}

/// The descriptor's coordinate-system axis IDs, exactly as stored (the
/// upstream `axis_dir` numbering: 0 left, 1 right, 2 up, 3 down, 4 front,
/// 5 back).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28CoordinateSystem {
    pub x: u16,
    pub y: u16,
    pub z: u16,
}

/// The human-readable name of an upstream `axis_dir` ID.
#[must_use]
pub const fn axis_name(axis: u16) -> &'static str {
    match axis {
        0 => "left",
        1 => "right",
        2 => "up",
        3 => "down",
        4 => "front",
        5 => "back",
        _ => "unknown",
    }
}

impl DnaV28CoordinateSystem {
    /// Axis names in x, y, z order, for example `("left", "up", "front")`.
    #[must_use]
    pub const fn axis_names(&self) -> (&'static str, &'static str, &'static str) {
        (axis_name(self.x), axis_name(self.y), axis_name(self.z))
    }
}

/// Decoded `desc` (version 1.1) layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28Descriptor {
    /// Descriptor/archetype name (`Archetype` for the reference face).
    pub name: String,
    /// Raw archetype ID; meaning is defined by the upstream `Archetype` enum.
    pub archetype: u16,
    /// Raw gender ID; meaning is defined by the upstream `Gender` enum.
    pub gender: u16,
    /// Age in years.
    pub age: u16,
    /// Ordered key/value metadata table.
    pub metadata: Vec<DnaV28MetadataPair>,
    /// Raw `TranslationUnit` ID (0 cm, 1 m).
    pub translation_unit: u16,
    /// Raw `RotationUnit` ID (0 degrees, 1 radians).
    pub rotation_unit: u16,
    /// Raw coordinate-system axis IDs.
    pub coordinate_system: DnaV28CoordinateSystem,
    /// Number of LODs declared by the descriptor.
    pub lod_count: u16,
    /// Maximum LOD index (stored after upstream LOD-constraint clamping).
    pub max_lod: u16,
    /// DB complexity string (`A1` for both reference streams).
    pub db_complexity: String,
    /// DB name (`MH.6` for the reference face, `MHB.1` for its body).
    pub db_name: String,
}

impl DnaV28Descriptor {
    /// Looks up one metadata value by key.
    #[must_use]
    pub fn metadata_value(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|pair| pair.key == key)
            .map(|pair| pair.value.as_str())
    }

    /// Name of the raw translation unit ID.
    #[must_use]
    pub const fn translation_unit_name(&self) -> &'static str {
        match self.translation_unit {
            0 => "cm",
            1 => "m",
            _ => "unknown",
        }
    }

    /// Name of the raw rotation unit ID.
    #[must_use]
    pub const fn rotation_unit_name(&self) -> &'static str {
        match self.rotation_unit {
            0 => "degrees",
            1 => "radians",
            _ => "unknown",
        }
    }
}

/// The six OpenRigLogic `tdm::rot_seq` Euler rotation sequences.
///
/// The upstream enum is deliberately limited to these six permutations; it
/// does not define a 24-order Tait-Bryan set. The numeric values are the
/// serialized `RotationSequence` IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DnaV28RotationSequence {
    Xyz,
    Xzy,
    Yxz,
    Yzx,
    Zxy,
    Zyx,
}

impl DnaV28RotationSequence {
    /// All sequences in their serialized order.
    pub const ALL: [Self; 6] = [
        Self::Xyz,
        Self::Xzy,
        Self::Yxz,
        Self::Yzx,
        Self::Zxy,
        Self::Zyx,
    ];

    /// Decodes a raw `RotationSequence` ID (0..=5).
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Xyz),
            1 => Some(Self::Xzy),
            2 => Some(Self::Yxz),
            3 => Some(Self::Yzx),
            4 => Some(Self::Zxy),
            5 => Some(Self::Zyx),
            _ => None,
        }
    }

    /// The serialized `RotationSequence` ID.
    #[must_use]
    pub const fn raw(self) -> u32 {
        match self {
            Self::Xyz => 0,
            Self::Xzy => 1,
            Self::Yxz => 2,
            Self::Yzx => 3,
            Self::Zxy => 4,
            Self::Zyx => 5,
        }
    }

    /// The lowercase sequence label used by `DnaV28DescriptorExt`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Xyz => "xyz",
            Self::Xzy => "xzy",
            Self::Yxz => "yxz",
            Self::Yzx => "yzx",
            Self::Zxy => "zxy",
            Self::Zyx => "zyx",
        }
    }

    /// Axis indices in the order of the upstream quaternion product
    /// (`Rx * Ry * Rz` for `Xyz`, etc.).
    #[must_use]
    pub const fn axes(self) -> [usize; 3] {
        match self {
            Self::Xyz => [0, 1, 2],
            Self::Xzy => [0, 2, 1],
            Self::Yxz => [1, 0, 2],
            Self::Yzx => [1, 2, 0],
            Self::Zxy => [2, 0, 1],
            Self::Zyx => [2, 1, 0],
        }
    }
}

/// Decoded `dsce` (version 1.0) descriptor extension layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28DescriptorExt {
    /// Raw `RotationSequence` ID (0 xyz, 1 xzy, 2 yxz, 3 yzx, 4 zxy, 5 zyx).
    pub rotation_sequence: u32,
    /// Per-axis rotation signs as stored on the wire (`1` positive, `-1`
    /// negative; the file stores these as `u32` bit patterns).
    pub rotation_sign: [i32; 3],
    /// Raw `FaceWindingOrder` byte (0 CCW, 1 CW).
    pub face_winding_order: u8,
}

impl DnaV28DescriptorExt {
    /// Typed form of the raw `RotationSequence` ID.
    #[must_use]
    pub const fn rotation_sequence_enum(&self) -> Option<DnaV28RotationSequence> {
        DnaV28RotationSequence::from_raw(self.rotation_sequence)
    }

    /// Name of the raw rotation-sequence ID.
    #[must_use]
    pub const fn rotation_sequence_name(&self) -> &'static str {
        match self.rotation_sequence_enum() {
            Some(sequence) => sequence.name(),
            None => "unknown",
        }
    }

    /// Name of the raw face-winding-order byte.
    #[must_use]
    pub const fn face_winding_order_name(&self) -> &'static str {
        match self.face_winding_order {
            0 => "ccw",
            1 => "cw",
            _ => "unknown",
        }
    }
}

/// One raw `RawLODMapping`: `lods[lod]` selects a row of `indices`.
///
/// Multiple LODs may share a row (the reference face's animated-map mapping
/// has one shared 82-entry row for LOD0/LOD1 and an empty row for the rest).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28LodMapping {
    /// Row index for every LOD.
    pub lods: Vec<u16>,
    /// Rows of indices; a row may be empty.
    pub indices: Vec<Vec<u16>>,
}

impl DnaV28LodMapping {
    /// Resolves the index row used by `lod`, if the mapping references a
    /// valid row.
    #[must_use]
    pub fn indices_for_lod(&self, lod: usize) -> Option<&[u16]> {
        let row = usize::from(*self.lods.get(lod)?);
        self.indices.get(row).map(Vec::as_slice)
    }

    /// The number of indices in `lod`, or zero if the LOD or its row is
    /// absent.
    #[must_use]
    pub fn count_for_lod(&self, lod: usize) -> usize {
        self.indices_for_lod(lod).map_or(0, <[u16]>::len)
    }
}

/// A raw surjective mapping (`from` and `to` arrays, independently
/// length-prefixed in the file).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28SurjectiveMapping {
    pub from: Vec<u16>,
    pub to: Vec<u16>,
}

impl DnaV28SurjectiveMapping {
    /// Number of complete (valid on both sides) pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.from.len().min(self.to.len())
    }

    /// Whether the mapping has no complete pair.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// One pair by index, if both arrays contain that index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<(u16, u16)> {
        Some((*self.from.get(index)?, *self.to.get(index)?))
    }

    /// Iterates over all complete pairs in file order.
    pub fn pairs(&self) -> impl Iterator<Item = (u16, u16)> + '_ {
        self.from.iter().copied().zip(self.to.iter().copied())
    }
}

/// Decoded `defn` (version 1.1) layer.
///
/// All names and index lists are data-driven; nothing is fixed to the
/// reference streams.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Definition {
    pub lod_joint_mapping: DnaV28LodMapping,
    pub lod_blend_shape_mapping: DnaV28LodMapping,
    pub lod_animated_map_mapping: DnaV28LodMapping,
    pub lod_mesh_mapping: DnaV28LodMapping,
    /// GUI control names, in definition order.
    pub gui_control_names: Vec<String>,
    /// Raw control names (inputs to the PSD graph), in definition order.
    pub raw_control_names: Vec<String>,
    /// Joint names, in definition order.
    pub joint_names: Vec<String>,
    /// Blend-shape channel names (empty for the reference streams).
    pub blend_shape_channel_names: Vec<String>,
    /// Animated-map names.
    pub animated_map_names: Vec<String>,
    /// Mesh names, in definition order.
    pub mesh_names: Vec<String>,
    /// Mesh -> blend-shape-channel mapping (both sides empty for the
    /// reference streams, which have no blend-shape channels).
    pub mesh_blend_shape_channel_mapping: DnaV28SurjectiveMapping,
    /// Parent joint index for every joint (the upstream `jointHierarchy`
    /// array). Root entries point at themselves.
    pub joint_hierarchy: Vec<u16>,
    /// Neutral joint translations, one `[x, y, z]` per joint.
    pub neutral_joint_translations: Vec<[f32; 3]>,
    /// Neutral joint rotations, one `[x, y, z]` per joint.
    pub neutral_joint_rotations: Vec<[f32; 3]>,
}

impl DnaV28Definition {
    /// Joints present in `lod` (resolved through `lod_joint_mapping`).
    #[must_use]
    pub fn joint_indices_for_lod(&self, lod: usize) -> Option<&[u16]> {
        self.lod_joint_mapping.indices_for_lod(lod)
    }

    /// Blend-shape channels present in `lod`.
    #[must_use]
    pub fn blend_shape_channel_indices_for_lod(&self, lod: usize) -> Option<&[u16]> {
        self.lod_blend_shape_mapping.indices_for_lod(lod)
    }

    /// Animated maps present in `lod`.
    #[must_use]
    pub fn animated_map_indices_for_lod(&self, lod: usize) -> Option<&[u16]> {
        self.lod_animated_map_mapping.indices_for_lod(lod)
    }

    /// Meshes present in `lod`.
    #[must_use]
    pub fn mesh_indices_for_lod(&self, lod: usize) -> Option<&[u16]> {
        self.lod_mesh_mapping.indices_for_lod(lod)
    }

    /// Alias for [`Self::joint_hierarchy`]: parent joint index per joint.
    #[must_use]
    pub fn joint_parent_indices(&self) -> &[u16] {
        &self.joint_hierarchy
    }
}

/// One decoded vertex layout: indices into the mesh's position, texture
/// coordinate and normal arrays (`RawVertexLayoutVector` fields).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28VertexLayout {
    pub position_index: u32,
    pub texture_coordinate_index: u32,
    pub normal_index: u32,
}

/// One decoded face: indices into the mesh's vertex layout array
/// (`RawFace::layoutIndices`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Face {
    pub layout_indices: Vec<u32>,
}

/// One decoded `RawVertexSkinWeights` record. `joint_indices` pairs with
/// `weights` positionally.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28VertexSkinWeights {
    pub weights: Vec<f32>,
    pub joint_indices: Vec<u16>,
}

/// One decoded `RawBlendShapeTarget` record: per-vertex deltas (position
/// offsets), the vertex indices they apply to, and the target's blend-shape
/// channel index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28BlendShapeTarget {
    pub deltas: Vec<[f32; 3]>,
    pub vertex_indices: Vec<u32>,
    pub blend_shape_channel_index: u16,
}

/// One fully decoded mesh from the `geom` (version 1.1) layer.
///
/// The count fields are kept for compatibility with the earlier count-only
/// summary API and always equal the corresponding payload lengths. Arrays
/// are stored in the same order as the upstream `RawMesh` fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28MeshGeometry {
    /// Declared byte size of this mesh record (bytes after the size field).
    pub byte_size: u32,
    /// Number of vertex positions.
    pub vertex_position_count: u32,
    /// Number of vertex texture coordinates.
    pub vertex_texture_coordinate_count: u32,
    /// Number of vertex normals.
    pub vertex_normal_count: u32,
    /// Number of vertex layouts (the size of each layout index array).
    pub vertex_layout_count: u32,
    /// Number of faces.
    pub face_count: u32,
    /// Maximum skin influences per vertex.
    pub maximum_influence_per_vertex: u16,
    /// Number of skin-weight sets.
    pub skin_weight_count: u32,
    /// Number of blend-shape targets.
    pub blend_shape_target_count: u32,
    /// Per-vertex XYZ positions (`RawVector3Vector`).
    pub positions: Vec<[f32; 3]>,
    /// Per-vertex UV texture coordinates (`RawTextureCoordinateVector`).
    pub texture_coordinates: Vec<[f32; 2]>,
    /// Per-vertex XYZ normals (`RawVector3Vector`).
    pub normals: Vec<[f32; 3]>,
    /// Vertex layout index triples (`RawVertexLayoutVector`).
    pub vertex_layouts: Vec<DnaV28VertexLayout>,
    /// Faces, each a list of layout indices (`RawFace`).
    pub faces: Vec<DnaV28Face>,
    /// Per-vertex skin weights and joint indices (`RawVertexSkinWeights`).
    pub skin_weights: Vec<DnaV28VertexSkinWeights>,
    /// Blend-shape targets (`RawBlendShapeTarget`).
    pub blend_shape_targets: Vec<DnaV28BlendShapeTarget>,
}

/// Backwards-compatible name for the count-only API this type replaced.
pub type DnaV28MeshSummary = DnaV28MeshGeometry;

/// Decoded `geom` (version 1.1) layer payloads for every mesh.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Geometry {
    pub meshes: Vec<DnaV28MeshGeometry>,
}

/// Counts and FNV-1a64 fingerprints over every decoded geometry value.
///
/// Hashing is category-wise over values in decoded (`RawMesh`) order:
/// positions as x/y/z f32 bit words, texture coordinates as u/v, normals as
/// x/y/z, layouts as three u32 indices, faces as a u32 length plus each u32
/// layout index, skin weights as per-set length-prefixed f32 weights and u16
/// joint indices, and blend-shape targets as channel index, delta list and
/// vertex-index list. This is the same canonical order used by the
/// OpenRigLogic geometry oracle probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28GeometryFingerprint {
    pub mesh_count: usize,
    pub position_count: usize,
    pub positions_fnv1a64: u64,
    pub texture_coordinate_count: usize,
    pub texture_coordinates_fnv1a64: u64,
    pub normal_count: usize,
    pub normals_fnv1a64: u64,
    pub vertex_layout_count: usize,
    pub vertex_layouts_fnv1a64: u64,
    pub face_count: usize,
    pub face_index_count: usize,
    pub faces_fnv1a64: u64,
    pub maximum_influence_per_vertex_sum: u64,
    pub skin_weight_set_count: usize,
    pub skin_weight_value_count: usize,
    pub skin_weight_joint_index_count: usize,
    pub skin_weights_fnv1a64: u64,
    pub blend_shape_target_count: usize,
    pub blend_shape_delta_count: usize,
    pub blend_shape_vertex_index_count: usize,
    pub blend_shape_targets_fnv1a64: u64,
}

const GEOMETRY_FNV1A64_OFFSET: u64 = 14_695_981_039_346_656_037;
const GEOMETRY_FNV1A64_PRIME: u64 = 1_099_511_628_211;

fn geometry_hash_byte(hash: &mut u64, byte: u8) {
    *hash ^= u64::from(byte);
    *hash = hash.wrapping_mul(GEOMETRY_FNV1A64_PRIME);
}

fn geometry_hash_u16(hash: &mut u64, value: u16) {
    geometry_hash_byte(hash, (value & 0xFF) as u8);
    geometry_hash_byte(hash, (value >> 8) as u8);
}

fn geometry_hash_u32(hash: &mut u64, value: u32) {
    for byte in value.to_le_bytes() {
        geometry_hash_byte(hash, byte);
    }
}

fn geometry_hash_f32(hash: &mut u64, value: f32) {
    geometry_hash_u32(hash, value.to_bits());
}

impl DnaV28Geometry {
    /// Hashes every decoded geometry payload value and returns category counts
    /// plus FNV-1a64 fingerprints. No data is skipped or approximated.
    pub fn fingerprint(&self) -> DnaV28GeometryFingerprint {
        let mut positions = GEOMETRY_FNV1A64_OFFSET;
        let mut texture_coordinates = GEOMETRY_FNV1A64_OFFSET;
        let mut normals = GEOMETRY_FNV1A64_OFFSET;
        let mut vertex_layouts = GEOMETRY_FNV1A64_OFFSET;
        let mut faces = GEOMETRY_FNV1A64_OFFSET;
        let mut skin_weights = GEOMETRY_FNV1A64_OFFSET;
        let mut blend_shape_targets = GEOMETRY_FNV1A64_OFFSET;
        let mut position_count = 0;
        let mut texture_coordinate_count = 0;
        let mut normal_count = 0;
        let mut vertex_layout_count = 0;
        let mut face_count = 0;
        let mut face_index_count = 0;
        let mut maximum_influence_per_vertex_sum = 0_u64;
        let mut skin_weight_set_count = 0;
        let mut skin_weight_value_count = 0;
        let mut skin_weight_joint_index_count = 0;
        let mut blend_shape_target_count = 0;
        let mut blend_shape_delta_count = 0;
        let mut blend_shape_vertex_index_count = 0;

        for mesh in &self.meshes {
            position_count += mesh.positions.len();
            for position in &mesh.positions {
                for component in position {
                    geometry_hash_f32(&mut positions, *component);
                }
            }
            texture_coordinate_count += mesh.texture_coordinates.len();
            for texture_coordinate in &mesh.texture_coordinates {
                for component in texture_coordinate {
                    geometry_hash_f32(&mut texture_coordinates, *component);
                }
            }
            normal_count += mesh.normals.len();
            for normal in &mesh.normals {
                for component in normal {
                    geometry_hash_f32(&mut normals, *component);
                }
            }
            vertex_layout_count += mesh.vertex_layouts.len();
            for layout in &mesh.vertex_layouts {
                geometry_hash_u32(&mut vertex_layouts, layout.position_index);
                geometry_hash_u32(&mut vertex_layouts, layout.texture_coordinate_index);
                geometry_hash_u32(&mut vertex_layouts, layout.normal_index);
            }
            face_count += mesh.faces.len();
            for face in &mesh.faces {
                geometry_hash_u32(&mut faces, face.layout_indices.len() as u32);
                face_index_count += face.layout_indices.len();
                for &index in &face.layout_indices {
                    geometry_hash_u32(&mut faces, index);
                }
            }
            maximum_influence_per_vertex_sum += u64::from(mesh.maximum_influence_per_vertex);
            skin_weight_set_count += mesh.skin_weights.len();
            for set in &mesh.skin_weights {
                geometry_hash_u32(&mut skin_weights, set.weights.len() as u32);
                skin_weight_value_count += set.weights.len();
                for &weight in &set.weights {
                    geometry_hash_f32(&mut skin_weights, weight);
                }
                geometry_hash_u32(&mut skin_weights, set.joint_indices.len() as u32);
                skin_weight_joint_index_count += set.joint_indices.len();
                for &joint_index in &set.joint_indices {
                    geometry_hash_u16(&mut skin_weights, joint_index);
                }
            }
            blend_shape_target_count += mesh.blend_shape_targets.len();
            for target in &mesh.blend_shape_targets {
                geometry_hash_u16(&mut blend_shape_targets, target.blend_shape_channel_index);
                geometry_hash_u32(&mut blend_shape_targets, target.deltas.len() as u32);
                blend_shape_delta_count += target.deltas.len();
                for delta in &target.deltas {
                    for component in delta {
                        geometry_hash_f32(&mut blend_shape_targets, *component);
                    }
                }
                geometry_hash_u32(&mut blend_shape_targets, target.vertex_indices.len() as u32);
                blend_shape_vertex_index_count += target.vertex_indices.len();
                for &vertex_index in &target.vertex_indices {
                    geometry_hash_u32(&mut blend_shape_targets, vertex_index);
                }
            }
        }

        DnaV28GeometryFingerprint {
            mesh_count: self.meshes.len(),
            position_count,
            positions_fnv1a64: positions,
            texture_coordinate_count,
            texture_coordinates_fnv1a64: texture_coordinates,
            normal_count,
            normals_fnv1a64: normals,
            vertex_layout_count,
            vertex_layouts_fnv1a64: vertex_layouts,
            face_count,
            face_index_count,
            faces_fnv1a64: faces,
            maximum_influence_per_vertex_sum,
            skin_weight_set_count,
            skin_weight_value_count,
            skin_weight_joint_index_count,
            skin_weights_fnv1a64: skin_weights,
            blend_shape_target_count,
            blend_shape_delta_count,
            blend_shape_vertex_index_count,
            blend_shape_targets_fnv1a64: blend_shape_targets,
        }
    }
}

/// One raw `RawConditionalTable`, used for GUI-to-raw mapping and animated
/// maps. Each array is independently length-prefixed in the file; valid
/// streams use one entry per conditional row in all six arrays.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaV28ConditionalTable {
    pub input_indices: Vec<u16>,
    pub output_indices: Vec<u16>,
    pub from_values: Vec<f32>,
    pub to_values: Vec<f32>,
    pub slope_values: Vec<f32>,
    pub cut_values: Vec<f32>,
}

/// The sparse PSD matrix: parallel row-index, column-index and weight arrays.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaV28PsdMatrix {
    pub rows: Vec<u16>,
    pub columns: Vec<u16>,
    pub values: Vec<f32>,
}

/// Raw `RawControls` behavior data: GUI-to-raw mapping plus PSD weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Controls {
    /// Number of distinct PSD expressions.
    pub psd_count: u16,
    /// GUI-to-raw control-mapping conditional table.
    pub conditionals: DnaV28ConditionalTable,
    /// Sparse PSD matrix.
    pub psds: DnaV28PsdMatrix,
}

/// One raw `RawJointGroup` of the compressed joint matrix.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaV28JointGroup {
    /// Row count per LOD (highest detail first).
    pub lods: Vec<u16>,
    /// Column indices into the entire uncompressed joint matrix.
    pub input_indices: Vec<u16>,
    /// Row indices into the entire uncompressed joint matrix.
    pub output_indices: Vec<u16>,
    /// Non-zero values of all sub-matrices.
    pub values: Vec<f32>,
    /// Joint indices this group drives.
    pub joint_indices: Vec<u16>,
}

/// Raw `RawJoints` behavior data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Joints {
    /// Number of rows in the entire uncompressed joint matrix.
    pub row_count: u16,
    /// Number of columns in the entire uncompressed joint matrix.
    pub col_count: u16,
    pub joint_groups: Vec<DnaV28JointGroup>,
}

/// Raw `RawBlendShapeChannels` behavior data.
// Reference streams have zero blend-shape channels; arrays are decoded
// generically for files that do.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaV28BlendShapeChannels {
    pub lods: Vec<u16>,
    pub input_indices: Vec<u16>,
    pub output_indices: Vec<u16>,
}

/// Raw `RawAnimatedMaps` behavior data (LOD bounds plus conditional table).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28AnimatedMaps {
    pub lods: Vec<u16>,
    pub conditionals: DnaV28ConditionalTable,
}

/// Decoded `bhvr` (version 1.1) layer: the raw, unevaluated behavior arrays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Behavior {
    pub controls: DnaV28Controls,
    pub joints: DnaV28Joints,
    pub blend_shape_channels: DnaV28BlendShapeChannels,
    pub animated_maps: DnaV28AnimatedMaps,
}

/// Convenient counts for every raw behavior array.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28BehaviorSummary {
    pub psd_count: u16,
    pub gui_to_raw_input_indices: usize,
    pub gui_to_raw_output_indices: usize,
    pub gui_to_raw_from_values: usize,
    pub gui_to_raw_to_values: usize,
    pub gui_to_raw_slope_values: usize,
    pub gui_to_raw_cut_values: usize,
    pub psd_row_indices: usize,
    pub psd_column_indices: usize,
    pub psd_values: usize,
    pub joint_row_count: u16,
    pub joint_column_count: u16,
    pub joint_group_count: usize,
    pub joint_group_lod_entries: usize,
    pub joint_group_input_indices: usize,
    pub joint_group_output_indices: usize,
    pub joint_group_values: usize,
    pub joint_group_joint_indices: usize,
    pub blend_shape_channel_lods: usize,
    pub blend_shape_channel_input_indices: usize,
    pub blend_shape_channel_output_indices: usize,
    pub animated_map_lods: usize,
    pub animated_map_input_indices: usize,
    pub animated_map_output_indices: usize,
    pub animated_map_from_values: usize,
    pub animated_map_to_values: usize,
    pub animated_map_slope_values: usize,
    pub animated_map_cut_values: usize,
}

impl DnaV28Behavior {
    /// Computes counts for all behavior arrays.
    #[must_use]
    pub fn summary(&self) -> DnaV28BehaviorSummary {
        let mut joint_group_lod_entries = 0_usize;
        let mut joint_group_input_indices = 0_usize;
        let mut joint_group_output_indices = 0_usize;
        let mut joint_group_values = 0_usize;
        let mut joint_group_joint_indices = 0_usize;
        for group in &self.joints.joint_groups {
            joint_group_lod_entries += group.lods.len();
            joint_group_input_indices += group.input_indices.len();
            joint_group_output_indices += group.output_indices.len();
            joint_group_values += group.values.len();
            joint_group_joint_indices += group.joint_indices.len();
        }

        let gui = &self.controls.conditionals;
        let animated = &self.animated_maps.conditionals;
        DnaV28BehaviorSummary {
            psd_count: self.controls.psd_count,
            gui_to_raw_input_indices: gui.input_indices.len(),
            gui_to_raw_output_indices: gui.output_indices.len(),
            gui_to_raw_from_values: gui.from_values.len(),
            gui_to_raw_to_values: gui.to_values.len(),
            gui_to_raw_slope_values: gui.slope_values.len(),
            gui_to_raw_cut_values: gui.cut_values.len(),
            psd_row_indices: self.controls.psds.rows.len(),
            psd_column_indices: self.controls.psds.columns.len(),
            psd_values: self.controls.psds.values.len(),
            joint_row_count: self.joints.row_count,
            joint_column_count: self.joints.col_count,
            joint_group_count: self.joints.joint_groups.len(),
            joint_group_lod_entries,
            joint_group_input_indices,
            joint_group_output_indices,
            joint_group_values,
            joint_group_joint_indices,
            blend_shape_channel_lods: self.blend_shape_channels.lods.len(),
            blend_shape_channel_input_indices: self.blend_shape_channels.input_indices.len(),
            blend_shape_channel_output_indices: self.blend_shape_channels.output_indices.len(),
            animated_map_lods: self.animated_maps.lods.len(),
            animated_map_input_indices: animated.input_indices.len(),
            animated_map_output_indices: animated.output_indices.len(),
            animated_map_from_values: animated.from_values.len(),
            animated_map_to_values: animated.to_values.len(),
            animated_map_slope_values: animated.slope_values.len(),
            animated_map_cut_values: animated.cut_values.len(),
        }
    }
}

/// One raw `RawRBFSolver` record from the `rbfb` (version 1.0) layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28RbfSolver {
    /// Declared byte size of this solver record (bytes after the size field).
    pub byte_size: u32,
    pub name: String,
    /// Indices of the raw controls used as solver inputs.
    pub raw_control_indices: Vec<u16>,
    /// Indices into the global RBF pose table.
    pub pose_indices: Vec<u16>,
    /// Solver target values, `pose_count * raw_control_count` floats.
    pub raw_control_values: Vec<f32>,
    /// Solver radius, stored in the DNA's rotation unit.
    pub radius: f32,
    pub weight_threshold: f32,
    /// Raw `RBFSolverType` ID (0 additive, 1 interpolative).
    pub solver_type: u16,
    /// Raw `AutomaticRadius` ID (0 on, 1 off).
    pub automatic_radius: u16,
    /// Raw `RBFDistanceMethod` ID (0 euclidean, 1 quaternion, 2 swing angle, 3 twist angle).
    pub distance_method: u16,
    /// Raw `RBFNormalizeMethod` ID (0 only normalize above one, 1 always normalize).
    pub normalize_method: u16,
    /// Raw `RBFFunctionType` ID (0 gaussian, 1 exponential, 2 linear, 3 cubic, 4 quintic).
    pub function_type: u16,
    /// Raw `TwistAxis` ID (0 X, 1 Y, 2 Z).
    pub twist_axis: u16,
}

/// One raw `RawRBFPose` record from `rbfb`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28RbfPose {
    pub name: String,
    pub scale: f32,
}

/// One raw `RawRBFPoseExt` record from the `rbfe` (version 1.0) layer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaV28RbfPoseExt {
    pub input_control_indices: Vec<u16>,
    pub output_control_indices: Vec<u16>,
    pub output_control_weights: Vec<f32>,
}

/// Decoded `rbfb` + `rbfe` (both version 1.0) RBF behavior layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28RbfBehavior {
    pub lod_solver_mapping: DnaV28LodMapping,
    pub solvers: Vec<DnaV28RbfSolver>,
    pub poses: Vec<DnaV28RbfPose>,
    /// Names of the RBF control block (`rbfe::poseControlNames`).
    pub pose_control_names: Vec<String>,
    /// Per-pose input/output control descriptors from `rbfe`.
    pub pose_ext: Vec<DnaV28RbfPoseExt>,
}

/// One raw `RawJointRepresentation` record from `jbmd` (version 1.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28JointRepresentation {
    /// Raw `TranslationRepresentation` (only Vector = 0 exists).
    pub translation: u16,
    /// Raw `RotationRepresentation` (0 EulerAngles, 1 Quaternion).
    pub rotation: u16,
    /// Raw `ScaleRepresentation` (only Vector = 0 exists).
    pub scale: u16,
}

/// Decoded per-joint behavior representation metadata from `jbmd` (version 1.0).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28JointBehaviorMetadata {
    pub joint_representations: Vec<DnaV28JointRepresentation>,
}

/// One raw `RawTwist` record from `twsw` (version 1.0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Twist {
    pub twist_blend_weights: Vec<f32>,
    pub twist_output_joint_indices: Vec<u16>,
    pub twist_input_control_indices: Vec<u16>,
    pub twist_axis: u16,
}

/// One raw `RawSwing` record from `twsw` (version 1.0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Swing {
    pub swing_blend_weights: Vec<f32>,
    pub swing_output_joint_indices: Vec<u16>,
    pub swing_input_control_indices: Vec<u16>,
    pub twist_axis: u16,
}

/// Decoded `twsw` (version 1.0) twist/swing behavior layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28TwistSwingBehavior {
    pub twists: Vec<DnaV28Twist>,
    pub swings: Vec<DnaV28Swing>,
}

/// Resolved per-LOD view over the definition index mappings and (when
/// geometry was decoded) the summed geometry counts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DnaV28LodSummary {
    pub lod: u16,
    /// Joint indices used by this LOD.
    pub joint_indices: Vec<u16>,
    /// Mesh indices used by this LOD (these are the mesh sections).
    pub mesh_indices: Vec<u16>,
    /// Blend-shape channel indices used by this LOD.
    pub blend_shape_channel_indices: Vec<u16>,
    /// Animated-map indices used by this LOD.
    pub animated_map_indices: Vec<u16>,
    /// `joint_indices.len()`.
    pub joint_count: usize,
    /// `mesh_indices.len()` (number of mesh sections in this LOD).
    pub mesh_count: usize,
    /// `blend_shape_channel_indices.len()`.
    pub blend_shape_channel_count: usize,
    /// `animated_map_indices.len()`.
    pub animated_map_count: usize,
    /// Sum of vertex positions over this LOD's mesh indices, if `geom` was
    /// decoded.
    pub vertex_position_count: Option<usize>,
    /// Sum of faces over this LOD's mesh indices, if `geom` was decoded.
    pub face_count: Option<usize>,
}

/// A decoded DNA 2.8 stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaV28Document {
    /// Indexed stream version, `[2, 8]`.
    pub version: [u16; 2],
    pub descriptor: DnaV28Descriptor,
    /// Present when the `dsce` layer is present.
    pub descriptor_ext: Option<DnaV28DescriptorExt>,
    pub definition: DnaV28Definition,
    /// Present when the `bhvr` layer is present and decodes fully.
    pub behavior: Option<DnaV28Behavior>,
    /// Present when both `rbfb` and `rbfe` layers are present and decode.
    pub rbf: Option<DnaV28RbfBehavior>,
    /// Present when the `jbmd` layer is present and decodes.
    pub joint_behavior_metadata: Option<DnaV28JointBehaviorMetadata>,
    /// Present when the `twsw` layer is present and decodes.
    pub twist_swing: Option<DnaV28TwistSwingBehavior>,
    /// Present when the `geom` layer is present and its count fields decode.
    pub geometry: Option<DnaV28Geometry>,
}

impl DnaV28Document {
    /// Decode an indexed DNA 2.8 stream. The stream may begin with the DNA
    /// signature or be a slice starting at it (trailing carrier bytes are
    /// tolerated because the layer directory defines the stream length).
    pub fn parse(bytes: &[u8]) -> Result<Self, DnaV28Error> {
        Self::parse_indexed(bytes, false)
    }

    /// Allows the validated 2.5 commercial DCC streams through the same per-layer
    /// version gates. The regular versioned decoder stays strict.
    pub(crate) fn parse_creator_dcc(bytes: &[u8]) -> Result<Self, DnaV28Error> {
        Self::parse_indexed(bytes, true)
    }

    fn parse_indexed(bytes: &[u8], allow_dcc_25: bool) -> Result<Self, DnaV28Error> {
        let index = DnaInterchangeIndex::read(bytes)?;
        if index.version != [2, 8] && !(allow_dcc_25 && index.version == [2, 5]) {
            return Err(DnaV28Error::UnsupportedFileVersion(
                index.version[0],
                index.version[1],
            ));
        }

        let (desc, desc_version) = required_layer(bytes, &index, b"desc", "desc")?;
        check_layer_version("desc", desc_version, [1, 1])?;
        let (defn, defn_version) = required_layer(bytes, &index, b"defn", "defn")?;
        check_layer_version("defn", defn_version, [1, 1])?;

        let descriptor = parse_descriptor(desc)?;
        let definition = parse_definition(defn)?;

        let descriptor_ext = match index.layers.iter().find(|layer| &layer.tag == b"dsce") {
            Some(layer) => {
                check_layer_version("dsce", layer.version, [1, 0])?;
                Some(parse_descriptor_ext(&bytes[layer.bytes.clone()])?)
            }
            None => None,
        };

        let behavior = match index.layers.iter().find(|layer| &layer.tag == b"bhvr") {
            Some(layer) => {
                check_layer_version("bhvr", layer.version, [1, 1])?;
                Some(parse_behavior(&bytes[layer.bytes.clone()])?)
            }
            None => None,
        };

        let rbf = match (
            index.layers.iter().find(|layer| &layer.tag == b"rbfb"),
            index.layers.iter().find(|layer| &layer.tag == b"rbfe"),
        ) {
            (Some(rbfb), Some(rbfe)) => {
                check_layer_version("rbfb", rbfb.version, [1, 0])?;
                check_layer_version("rbfe", rbfe.version, [1, 0])?;
                Some(parse_rbf_behavior(
                    &bytes[rbfb.bytes.clone()],
                    &bytes[rbfe.bytes.clone()],
                )?)
            }
            (Some(_), None) => return Err(DnaV28Error::MissingLayer("rbfe")),
            (None, Some(_)) => return Err(DnaV28Error::MissingLayer("rbfb")),
            (None, None) => None,
        };

        let twist_swing = match index.layers.iter().find(|layer| &layer.tag == b"twsw") {
            Some(layer) => {
                check_layer_version("twsw", layer.version, [1, 0])?;
                Some(parse_twist_swing(&bytes[layer.bytes.clone()])?)
            }
            None => None,
        };

        let joint_behavior_metadata = match index.layers.iter().find(|layer| &layer.tag == b"jbmd")
        {
            Some(layer) => {
                check_layer_version("jbmd", layer.version, [1, 0])?;
                Some(parse_joint_behavior_metadata(&bytes[layer.bytes.clone()])?)
            }
            None => None,
        };

        let geometry = match index.layers.iter().find(|layer| &layer.tag == b"geom") {
            Some(layer) => {
                check_layer_version("geom", layer.version, [1, 1])?;
                Some(parse_geometry(&bytes[layer.bytes.clone()])?)
            }
            None => None,
        };

        Ok(Self {
            version: index.version,
            descriptor,
            descriptor_ext,
            definition,
            behavior,
            rbf,
            joint_behavior_metadata,
            twist_swing,
            geometry,
        })
    }

    /// Count summary of the optional `bhvr` layer, when present.
    #[must_use]
    pub fn behavior_summary(&self) -> Option<DnaV28BehaviorSummary> {
        self.behavior.as_ref().map(DnaV28Behavior::summary)
    }

    /// Resolve every LOD's index lists and counts. Geometry totals are
    /// populated when the `geom` layer was decoded.
    #[must_use]
    pub fn lod_summaries(&self) -> Vec<DnaV28LodSummary> {
        let lod_count = usize::from(self.descriptor.lod_count);
        (0..lod_count)
            .map(|lod| {
                let joint_indices = self
                    .definition
                    .joint_indices_for_lod(lod)
                    .unwrap_or(&[])
                    .to_vec();
                let mesh_indices = self
                    .definition
                    .mesh_indices_for_lod(lod)
                    .unwrap_or(&[])
                    .to_vec();
                let blend_shape_channel_indices = self
                    .definition
                    .blend_shape_channel_indices_for_lod(lod)
                    .unwrap_or(&[])
                    .to_vec();
                let animated_map_indices = self
                    .definition
                    .animated_map_indices_for_lod(lod)
                    .unwrap_or(&[])
                    .to_vec();

                let (vertex_position_count, face_count) = match &self.geometry {
                    Some(geometry) => {
                        let mut positions = 0_usize;
                        let mut faces = 0_usize;
                        for &mesh in &mesh_indices {
                            if let Some(summary) = geometry.meshes.get(usize::from(mesh)) {
                                positions += summary.vertex_position_count as usize;
                                faces += summary.face_count as usize;
                            }
                        }
                        (Some(positions), Some(faces))
                    }
                    None => (None, None),
                };

                DnaV28LodSummary {
                    lod: lod as u16,
                    joint_count: joint_indices.len(),
                    mesh_count: mesh_indices.len(),
                    blend_shape_channel_count: blend_shape_channel_indices.len(),
                    animated_map_count: animated_map_indices.len(),
                    joint_indices,
                    mesh_indices,
                    blend_shape_channel_indices,
                    animated_map_indices,
                    vertex_position_count,
                    face_count,
                }
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Primitive big-endian reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    layer: &'static str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(layer: &'static str, bytes: &'a [u8]) -> Self {
        Self {
            layer,
            bytes,
            pos: 0,
        }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], DnaV28Error> {
        let end = self.pos.checked_add(len);
        if let Some(end) = end
            && end <= self.bytes.len()
        {
            let slice = &self.bytes[self.pos..end];
            self.pos = end;
            return Ok(slice);
        }
        Err(DnaV28Error::Truncated {
            layer: self.layer,
            offset: self.pos,
            needed: len,
        })
    }

    fn check_count(&self, count: usize, min_bytes_each: usize) -> Result<(), DnaV28Error> {
        let needed = count.saturating_mul(min_bytes_each);
        if needed > self.remaining() {
            return Err(DnaV28Error::Truncated {
                layer: self.layer,
                offset: self.pos,
                needed,
            });
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, DnaV28Error> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, DnaV28Error> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, DnaV28Error> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn f32(&mut self) -> Result<f32, DnaV28Error> {
        let bytes = self.take(4)?;
        Ok(f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Reads one `u32`-length-prefixed UTF-8 string.
    fn string(&mut self) -> Result<String, DnaV28Error> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        let value = std::str::from_utf8(bytes).map_err(|_| DnaV28Error::InvalidUtf8 {
            layer: self.layer,
            field: "string",
        })?;
        Ok(value.to_owned())
    }

    fn vec_u16(&mut self) -> Result<Vec<u16>, DnaV28Error> {
        let count = self.u32()? as usize;
        self.check_count(count, 2)?;
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(self.u16()?);
        }
        Ok(values)
    }

    fn vec_f32(&mut self) -> Result<Vec<f32>, DnaV28Error> {
        let count = self.u32()? as usize;
        self.check_count(count, 4)?;
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(self.f32()?);
        }
        Ok(values)
    }

    fn vec_u32(&mut self) -> Result<Vec<u32>, DnaV28Error> {
        let count = self.u32()? as usize;
        self.check_count(count, 4)?;
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(self.u32()?);
        }
        Ok(values)
    }

    /// Reads a `RawTextureCoordinateVector` (`us`, `vs` float arrays).
    fn vec_vector2(&mut self, field: &'static str) -> Result<Vec<[f32; 2]>, DnaV28Error> {
        let us = self.vec_f32()?;
        let vs = self.vec_f32()?;
        if vs.len() != us.len() {
            return Err(DnaV28Error::AxisLengthMismatch {
                layer: self.layer,
                field,
                expected: us.len(),
                actual: vs.len(),
            });
        }
        Ok(us.into_iter().zip(vs).map(|(u, v)| [u, v]).collect())
    }

    fn vec_strings(&mut self) -> Result<Vec<String>, DnaV28Error> {
        let count = self.u32()? as usize;
        // Every string is at least its 4-byte length prefix.
        self.check_count(count, 4)?;
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(self.string()?);
        }
        Ok(values)
    }

    /// Reads a `Vector<Vector<u16>>` (each row is itself length-prefixed).
    fn matrix_u16(&mut self) -> Result<Vec<Vec<u16>>, DnaV28Error> {
        let rows = self.u32()? as usize;
        self.check_count(rows, 4)?;
        let mut values = Vec::with_capacity(rows);
        for _ in 0..rows {
            values.push(self.vec_u16()?);
        }
        Ok(values)
    }

    /// Reads a `RawVector3Vector` (three parallel float arrays) into `[x, y, z]`.
    fn vec_vector3(&mut self, field: &'static str) -> Result<Vec<[f32; 3]>, DnaV28Error> {
        let xs = self.vec_f32()?;
        let ys = self.vec_f32()?;
        let zs = self.vec_f32()?;
        if ys.len() != xs.len() {
            return Err(DnaV28Error::AxisLengthMismatch {
                layer: self.layer,
                field,
                expected: xs.len(),
                actual: ys.len(),
            });
        }
        if zs.len() != xs.len() {
            return Err(DnaV28Error::AxisLengthMismatch {
                layer: self.layer,
                field,
                expected: xs.len(),
                actual: zs.len(),
            });
        }
        Ok(xs
            .into_iter()
            .zip(ys)
            .zip(zs)
            .map(|((x, y), z)| [x, y, z])
            .collect())
    }

    fn finish(&self) -> Result<(), DnaV28Error> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(DnaV28Error::TrailingBytes {
                layer: self.layer,
                len: self.remaining(),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Layer lookup / version checks
// ---------------------------------------------------------------------------

fn required_layer<'a>(
    bytes: &'a [u8],
    index: &DnaInterchangeIndex,
    tag: &[u8; 4],
    name: &'static str,
) -> Result<(&'a [u8], [u16; 2]), DnaV28Error> {
    let Some(layer) = index.layers.iter().find(|layer| &layer.tag == tag) else {
        return Err(DnaV28Error::MissingLayer(name));
    };
    Ok((&bytes[layer.bytes.clone()], layer.version))
}

fn check_layer_version(
    layer: &'static str,
    got: [u16; 2],
    expected: [u16; 2],
) -> Result<(), DnaV28Error> {
    if got == expected {
        Ok(())
    } else {
        Err(DnaV28Error::UnsupportedLayerVersion {
            layer,
            generation: got[0],
            version: got[1],
            expected_generation: expected[0],
            expected_version: expected[1],
        })
    }
}

// ---------------------------------------------------------------------------
// desc / dsce / defn / geom decoding
// ---------------------------------------------------------------------------

fn parse_descriptor(bytes: &[u8]) -> Result<DnaV28Descriptor, DnaV28Error> {
    let mut r = Reader::new("desc", bytes);
    let name = r.string()?;
    let archetype = r.u16()?;
    let gender = r.u16()?;
    let age = r.u16()?;

    let metadata_count = r.u32()? as usize;
    // Two length prefixes per pair.
    r.check_count(metadata_count, 8)?;
    let mut metadata = Vec::with_capacity(metadata_count);
    for _ in 0..metadata_count {
        metadata.push(DnaV28MetadataPair {
            key: r.string()?,
            value: r.string()?,
        });
    }

    let translation_unit = r.u16()?;
    let rotation_unit = r.u16()?;
    let coordinate_system = DnaV28CoordinateSystem {
        x: r.u16()?,
        y: r.u16()?,
        z: r.u16()?,
    };
    let lod_count = r.u16()?;
    let max_lod = r.u16()?;
    let db_complexity = r.string()?;
    let db_name = r.string()?;
    r.finish()?;

    Ok(DnaV28Descriptor {
        name,
        archetype,
        gender,
        age,
        metadata,
        translation_unit,
        rotation_unit,
        coordinate_system,
        lod_count,
        max_lod,
        db_complexity,
        db_name,
    })
}

fn parse_descriptor_ext(bytes: &[u8]) -> Result<DnaV28DescriptorExt, DnaV28Error> {
    let mut r = Reader::new("dsce", bytes);
    let rotation_sequence = r.u32()?;
    let rotation_sign = [r.u32()? as i32, r.u32()? as i32, r.u32()? as i32];
    let face_winding_order = r.u8()?;
    r.finish()?;
    Ok(DnaV28DescriptorExt {
        rotation_sequence,
        rotation_sign,
        face_winding_order,
    })
}

fn parse_lod_mapping(r: &mut Reader<'_>) -> Result<DnaV28LodMapping, DnaV28Error> {
    let lods = r.vec_u16()?;
    let indices = r.matrix_u16()?;
    Ok(DnaV28LodMapping { lods, indices })
}

fn parse_definition(bytes: &[u8]) -> Result<DnaV28Definition, DnaV28Error> {
    let mut r = Reader::new("defn", bytes);
    let lod_joint_mapping = parse_lod_mapping(&mut r)?;
    let lod_blend_shape_mapping = parse_lod_mapping(&mut r)?;
    let lod_animated_map_mapping = parse_lod_mapping(&mut r)?;
    let lod_mesh_mapping = parse_lod_mapping(&mut r)?;

    let gui_control_names = r.vec_strings()?;
    let raw_control_names = r.vec_strings()?;
    let joint_names = r.vec_strings()?;
    let blend_shape_channel_names = r.vec_strings()?;
    let animated_map_names = r.vec_strings()?;
    let mesh_names = r.vec_strings()?;

    let mesh_blend_shape_channel_mapping = DnaV28SurjectiveMapping {
        from: r.vec_u16()?,
        to: r.vec_u16()?,
    };
    let joint_hierarchy = r.vec_u16()?;
    let neutral_joint_translations = r.vec_vector3("neutralJointTranslations")?;
    let neutral_joint_rotations = r.vec_vector3("neutralJointRotations")?;
    r.finish()?;

    Ok(DnaV28Definition {
        lod_joint_mapping,
        lod_blend_shape_mapping,
        lod_animated_map_mapping,
        lod_mesh_mapping,
        gui_control_names,
        raw_control_names,
        joint_names,
        blend_shape_channel_names,
        animated_map_names,
        mesh_names,
        mesh_blend_shape_channel_mapping,
        joint_hierarchy,
        neutral_joint_translations,
        neutral_joint_rotations,
    })
}

fn parse_geometry(bytes: &[u8]) -> Result<DnaV28Geometry, DnaV28Error> {
    let mut r = Reader::new("geom", bytes);
    let mesh_count = r.u32()? as usize;
    r.check_count(mesh_count, 4)?;
    let mut meshes = Vec::with_capacity(mesh_count);

    for mesh in 0..mesh_count {
        let byte_size = r.u32()?;
        let base = r.pos;

        let positions = r.vec_vector3("positions")?;
        let texture_coordinates = r.vec_vector2("textureCoordinates")?;
        let normals = r.vec_vector3("normals")?;

        // RawVertexLayoutVector: three parallel u32 index arrays.
        let layout_positions = r.vec_u32()?;
        let layout_texture_coordinates = r.vec_u32()?;
        let layout_normals = r.vec_u32()?;
        if layout_texture_coordinates.len() != layout_positions.len() {
            return Err(DnaV28Error::AxisLengthMismatch {
                layer: "geom",
                field: "layouts",
                expected: layout_positions.len(),
                actual: layout_texture_coordinates.len(),
            });
        }
        if layout_normals.len() != layout_positions.len() {
            return Err(DnaV28Error::AxisLengthMismatch {
                layer: "geom",
                field: "layouts",
                expected: layout_positions.len(),
                actual: layout_normals.len(),
            });
        }
        let vertex_layouts: Vec<DnaV28VertexLayout> = layout_positions
            .into_iter()
            .zip(layout_texture_coordinates)
            .zip(layout_normals)
            .map(
                |((position_index, texture_coordinate_index), normal_index)| DnaV28VertexLayout {
                    position_index,
                    texture_coordinate_index,
                    normal_index,
                },
            )
            .collect();

        let face_count = r.u32()? as usize;
        r.check_count(face_count, 4)?;
        let mut faces = Vec::with_capacity(face_count);
        for _ in 0..face_count {
            // RawFace::layoutIndices
            faces.push(DnaV28Face {
                layout_indices: r.vec_u32()?,
            });
        }

        let maximum_influence_per_vertex = r.u16()?;

        let skin_weight_count = r.u32()? as usize;
        // Two length prefixes (at least) per RawVertexSkinWeights.
        r.check_count(skin_weight_count, 8)?;
        let mut skin_weights = Vec::with_capacity(skin_weight_count);
        for _ in 0..skin_weight_count {
            let weights = r.vec_f32()?;
            let joint_indices = r.vec_u16()?;
            skin_weights.push(DnaV28VertexSkinWeights {
                weights,
                joint_indices,
            });
        }

        let blend_shape_target_count = r.u32()? as usize;
        // RawBlendShapeTarget: three delta-array counts (12 bytes), a vertex
        // index vector count (4 bytes) and a u16 channel index.
        r.check_count(blend_shape_target_count, 18)?;
        let mut blend_shape_targets = Vec::with_capacity(blend_shape_target_count);
        for _ in 0..blend_shape_target_count {
            let deltas = r.vec_vector3("blendShapeTargetDeltas")?;
            let vertex_indices = r.vec_u32()?;
            let blend_shape_channel_index = r.u16()?;
            blend_shape_targets.push(DnaV28BlendShapeTarget {
                deltas,
                vertex_indices,
                blend_shape_channel_index,
            });
        }

        let consumed = r.pos - base;
        let end = base
            .checked_add(byte_size as usize)
            .filter(|&end| end <= bytes.len())
            .ok_or(DnaV28Error::MeshOutOfBounds { mesh })?;
        if r.pos != end {
            return Err(DnaV28Error::MeshSizeMismatch {
                mesh,
                declared: byte_size as usize,
                consumed,
            });
        }

        let vertex_position_count = positions.len() as u32;
        let vertex_texture_coordinate_count = texture_coordinates.len() as u32;
        let vertex_normal_count = normals.len() as u32;
        let vertex_layout_count = vertex_layouts.len() as u32;
        let face_count = faces.len() as u32;
        let skin_weight_count = skin_weights.len() as u32;
        let blend_shape_target_count = blend_shape_targets.len() as u32;
        meshes.push(DnaV28MeshGeometry {
            byte_size,
            vertex_position_count,
            vertex_texture_coordinate_count,
            vertex_normal_count,
            vertex_layout_count,
            face_count,
            maximum_influence_per_vertex,
            skin_weight_count,
            blend_shape_target_count,
            positions,
            texture_coordinates,
            normals,
            vertex_layouts,
            faces,
            skin_weights,
            blend_shape_targets,
        });
    }

    r.finish()?;
    Ok(DnaV28Geometry { meshes })
}

fn parse_conditional_table(r: &mut Reader<'_>) -> Result<DnaV28ConditionalTable, DnaV28Error> {
    Ok(DnaV28ConditionalTable {
        input_indices: r.vec_u16()?,
        output_indices: r.vec_u16()?,
        from_values: r.vec_f32()?,
        to_values: r.vec_f32()?,
        slope_values: r.vec_f32()?,
        cut_values: r.vec_f32()?,
    })
}

fn parse_behavior(bytes: &[u8]) -> Result<DnaV28Behavior, DnaV28Error> {
    let mut r = Reader::new("bhvr", bytes);

    let controls = DnaV28Controls {
        psd_count: r.u16()?,
        conditionals: parse_conditional_table(&mut r)?,
        psds: DnaV28PsdMatrix {
            rows: r.vec_u16()?,
            columns: r.vec_u16()?,
            values: r.vec_f32()?,
        },
    };

    let row_count = r.u16()?;
    let col_count = r.u16()?;
    let joint_group_count = r.u32()? as usize;
    // Each joint group starts with five array length prefixes.
    r.check_count(joint_group_count, 20)?;
    let mut joint_groups = Vec::with_capacity(joint_group_count);
    for _ in 0..joint_group_count {
        joint_groups.push(DnaV28JointGroup {
            lods: r.vec_u16()?,
            input_indices: r.vec_u16()?,
            output_indices: r.vec_u16()?,
            values: r.vec_f32()?,
            joint_indices: r.vec_u16()?,
        });
    }
    let joints = DnaV28Joints {
        row_count,
        col_count,
        joint_groups,
    };

    let blend_shape_channels = DnaV28BlendShapeChannels {
        lods: r.vec_u16()?,
        input_indices: r.vec_u16()?,
        output_indices: r.vec_u16()?,
    };

    let animated_maps = DnaV28AnimatedMaps {
        lods: r.vec_u16()?,
        conditionals: parse_conditional_table(&mut r)?,
    };

    r.finish()?;
    Ok(DnaV28Behavior {
        controls,
        joints,
        blend_shape_channels,
        animated_maps,
    })
}

fn parse_twist_swing(bytes: &[u8]) -> Result<DnaV28TwistSwingBehavior, DnaV28Error> {
    let mut r = Reader::new("twsw", bytes);
    let twist_count = r.u32()? as usize;
    // Four array/axis pieces per twist.
    r.check_count(twist_count, 16)?;
    let mut twists = Vec::with_capacity(twist_count);
    for _ in 0..twist_count {
        twists.push(DnaV28Twist {
            twist_blend_weights: r.vec_f32()?,
            twist_output_joint_indices: r.vec_u16()?,
            twist_input_control_indices: r.vec_u16()?,
            twist_axis: r.u16()?,
        });
    }
    let swing_count = r.u32()? as usize;
    r.check_count(swing_count, 16)?;
    let mut swings = Vec::with_capacity(swing_count);
    for _ in 0..swing_count {
        swings.push(DnaV28Swing {
            swing_blend_weights: r.vec_f32()?,
            swing_output_joint_indices: r.vec_u16()?,
            swing_input_control_indices: r.vec_u16()?,
            twist_axis: r.u16()?,
        });
    }
    r.finish()?;
    Ok(DnaV28TwistSwingBehavior { twists, swings })
}

fn parse_joint_behavior_metadata(bytes: &[u8]) -> Result<DnaV28JointBehaviorMetadata, DnaV28Error> {
    let mut r = Reader::new("jbmd", bytes);
    let count = r.u32()? as usize;
    // Three u16 representation IDs per joint.
    r.check_count(count, 6)?;
    let mut joint_representations = Vec::with_capacity(count);
    for _ in 0..count {
        joint_representations.push(DnaV28JointRepresentation {
            translation: r.u16()?,
            rotation: r.u16()?,
            scale: r.u16()?,
        });
    }
    r.finish()?;
    Ok(DnaV28JointBehaviorMetadata {
        joint_representations,
    })
}

fn parse_rbf_behavior(
    rbfb_bytes: &[u8],
    rbfe_bytes: &[u8],
) -> Result<DnaV28RbfBehavior, DnaV28Error> {
    let mut r = Reader::new("rbfb", rbfb_bytes);
    let lod_solver_mapping = parse_lod_mapping(&mut r)?;

    let solver_count = r.u32()? as usize;
    r.check_count(solver_count, 4)?;
    let mut solvers = Vec::with_capacity(solver_count);
    for solver in 0..solver_count {
        let byte_size = r.u32()?;
        let base = r.pos;
        let name = r.string()?;
        let raw_control_indices = r.vec_u16()?;
        let pose_indices = r.vec_u16()?;
        let raw_control_values = r.vec_f32()?;
        let radius = r.f32()?;
        let weight_threshold = r.f32()?;
        let solver_type = r.u16()?;
        let automatic_radius = r.u16()?;
        let distance_method = r.u16()?;
        let normalize_method = r.u16()?;
        let function_type = r.u16()?;
        let twist_axis = r.u16()?;

        let consumed = r.pos - base;
        let end = base
            .checked_add(byte_size as usize)
            .filter(|&end| end <= rbfb_bytes.len())
            .ok_or(DnaV28Error::RbfSolverOutOfBounds { solver })?;
        if r.pos != end {
            return Err(DnaV28Error::RbfSolverSizeMismatch {
                solver,
                declared: byte_size as usize,
                consumed,
            });
        }

        solvers.push(DnaV28RbfSolver {
            byte_size,
            name,
            raw_control_indices,
            pose_indices,
            raw_control_values,
            radius,
            weight_threshold,
            solver_type,
            automatic_radius,
            distance_method,
            normalize_method,
            function_type,
            twist_axis,
        });
    }

    let pose_count = r.u32()? as usize;
    // Every pose is a length-prefixed string plus an f32 scale.
    r.check_count(pose_count, 8)?;
    let mut poses = Vec::with_capacity(pose_count);
    for _ in 0..pose_count {
        poses.push(DnaV28RbfPose {
            name: r.string()?,
            scale: r.f32()?,
        });
    }
    r.finish()?;

    let mut e = Reader::new("rbfe", rbfe_bytes);
    let pose_control_names = e.vec_strings()?;
    let pose_ext_count = e.u32()? as usize;
    // Three array length prefixes per pose extension.
    e.check_count(pose_ext_count, 12)?;
    let mut pose_ext = Vec::with_capacity(pose_ext_count);
    for _ in 0..pose_ext_count {
        pose_ext.push(DnaV28RbfPoseExt {
            input_control_indices: e.vec_u16()?,
            output_control_indices: e.vec_u16()?,
            output_control_weights: e.vec_f32()?,
        });
    }
    e.finish()?;

    Ok(DnaV28RbfBehavior {
        lod_solver_mapping,
        solvers,
        poses,
        pose_control_names,
        pose_ext,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_be_bytes());
    }

    fn put_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_be_bytes());
    }

    fn put_str(out: &mut Vec<u8>, value: &str) {
        put_u32(out, value.len() as u32);
        out.extend_from_slice(value.as_bytes());
    }

    fn put_u16s(out: &mut Vec<u8>, values: &[u16]) {
        put_u32(out, values.len() as u32);
        for &value in values {
            put_u16(out, value);
        }
    }

    fn put_f32s(out: &mut Vec<u8>, values: &[f32]) {
        put_u32(out, values.len() as u32);
        for &value in values {
            out.extend_from_slice(&value.to_be_bytes());
        }
    }

    fn put_matrix(out: &mut Vec<u8>, rows: &[&[u16]]) {
        put_u32(out, rows.len() as u32);
        for row in rows {
            put_u16s(out, row);
        }
    }

    /// Builds a syntactically valid indexed DNA container.
    fn indexed_dna(layers: &[(&[u8; 4], [u16; 2], &[u8])]) -> Vec<u8> {
        let mut bytes = b"DNA\0\x02\0\x08".to_vec();
        bytes.extend_from_slice(&(layers.len() as u32).to_be_bytes());
        let mut offset = 11 + layers.len() * 16;
        for (tag, version, data) in layers {
            bytes.extend_from_slice(*tag);
            bytes.extend_from_slice(&version[0].to_be_bytes());
            bytes.extend_from_slice(&version[1].to_be_bytes());
            bytes.extend_from_slice(&(offset as u32).to_be_bytes());
            bytes.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += data.len();
        }
        for (_, _, data) in layers {
            bytes.extend_from_slice(data);
        }
        bytes
    }

    fn descriptor_bytes() -> Vec<u8> {
        let mut d = Vec::new();
        put_str(&mut d, "TestDescriptor");
        put_u16(&mut d, 7);
        put_u16(&mut d, 2);
        put_u16(&mut d, 33);
        put_u32(&mut d, 1);
        put_str(&mut d, "key");
        put_str(&mut d, "value");
        put_u16(&mut d, 1);
        put_u16(&mut d, 1);
        put_u16(&mut d, 1);
        put_u16(&mut d, 3);
        put_u16(&mut d, 5);
        put_u16(&mut d, 3);
        put_u16(&mut d, 1);
        put_str(&mut d, "C1");
        put_str(&mut d, "DB.2");
        d
    }

    fn definition_bytes() -> Vec<u8> {
        let mut d = Vec::new();
        // Four RawLODMappings.
        put_u16s(&mut d, &[0, 1]);
        put_matrix(&mut d, &[&[0, 2], &[1]]);
        put_u16s(&mut d, &[0, 0]);
        put_matrix(&mut d, &[&[], &[]]);
        put_u16s(&mut d, &[0, 1]);
        put_matrix(&mut d, &[&[0], &[]]);
        put_u16s(&mut d, &[0, 1]);
        put_matrix(&mut d, &[&[0], &[1]]);

        put_u32(&mut d, 1);
        put_str(&mut d, "gui0");
        put_u32(&mut d, 2);
        put_str(&mut d, "raw0");
        put_str(&mut d, "raw1");
        put_u32(&mut d, 2);
        put_str(&mut d, "joint0");
        put_str(&mut d, "joint1");
        put_u32(&mut d, 0);
        put_u32(&mut d, 1);
        put_str(&mut d, "anim0");
        put_u32(&mut d, 2);
        put_str(&mut d, "mesh0");
        put_str(&mut d, "mesh1");
        put_u16s(&mut d, &[0]);
        put_u16s(&mut d, &[1]);
        put_u16s(&mut d, &[0, 0]);
        put_f32s(&mut d, &[1.0, 2.0]);
        put_f32s(&mut d, &[3.0, 4.0]);
        put_f32s(&mut d, &[5.0, 6.0]);
        put_f32s(&mut d, &[10.0, 20.0]);
        put_f32s(&mut d, &[30.0, 40.0]);
        put_f32s(&mut d, &[50.0, 60.0]);
        d
    }

    /// A tiny single-mesh geometry layer matching the decoded schema.
    fn geometry_bytes() -> Vec<u8> {
        // Build the payload after the size field, then prepend its length.
        let mut body = Vec::new();
        // positions: 1 vertex (three f32 arrays of length 1)
        for axis in 0..3 {
            put_f32s(&mut body, &[axis as f32]);
        }
        // textureCoordinates: 1 uv pair
        put_f32s(&mut body, &[0.0]);
        put_f32s(&mut body, &[0.0]);
        // normals: 1 vertex
        for axis in 0..3 {
            put_f32s(&mut body, &[axis as f32]);
        }
        // layouts: three parallel u32 index arrays of length 1
        for _ in 0..3 {
            put_u32(&mut body, 1);
            put_u32(&mut body, 0);
        }
        // faces: 1 face with 3 u32 layout indices
        put_u32(&mut body, 1);
        put_u32(&mut body, 3);
        put_u32(&mut body, 0);
        put_u32(&mut body, 0);
        put_u32(&mut body, 0);
        put_u16(&mut body, 2); // maximumInfluencePerVertex
        put_u32(&mut body, 1); // skinWeights (one per-vertex influence set)
        put_f32s(&mut body, &[0.25, 0.75]);
        put_u16s(&mut body, &[2, 5]);
        put_u32(&mut body, 1); // blendShapeTargets
        // One target: deltas (x, y, z), vertex indices, channel index.
        put_f32s(&mut body, &[0.5]);
        put_f32s(&mut body, &[-1.0]);
        put_f32s(&mut body, &[2.0]);
        put_u32(&mut body, 1);
        put_u32(&mut body, 0);
        put_u16(&mut body, 3);

        let mut geom = Vec::new();
        put_u32(&mut geom, 1); // mesh count
        put_u32(&mut geom, body.len() as u32);
        geom.extend_from_slice(&body);
        geom
    }

    /// A small synthetic `bhvr` layer exercising every behavior array.
    fn behavior_bytes() -> Vec<u8> {
        let mut b = Vec::new();

        // RawControls: psdCount, conditionals, psds.
        put_u16(&mut b, 2);
        put_u16s(&mut b, &[0, 1]);
        put_u16s(&mut b, &[2, 3]);
        put_f32s(&mut b, &[0.0, 0.25]);
        put_f32s(&mut b, &[0.5, 1.0]);
        put_f32s(&mut b, &[1.0, 2.0]);
        put_f32s(&mut b, &[0.0, 0.1]);
        put_u16s(&mut b, &[0, 1, 2]);
        put_u16s(&mut b, &[3, 4, 5]);
        put_f32s(&mut b, &[0.5, 0.25, 1.0]);

        // RawJoints: rowCount, colCount, Vector<RawJointGroup>.
        put_u16(&mut b, 12);
        put_u16(&mut b, 4);
        put_u32(&mut b, 2);
        put_u16s(&mut b, &[2, 1]);
        put_u16s(&mut b, &[0, 1]);
        put_u16s(&mut b, &[2]);
        put_f32s(&mut b, &[0.1, 0.2]);
        put_u16s(&mut b, &[0, 1]);
        put_u16s(&mut b, &[0]);
        put_u16s(&mut b, &[]);
        put_u16s(&mut b, &[]);
        put_f32s(&mut b, &[]);
        put_u16s(&mut b, &[]);

        // RawBlendShapeChannels.
        put_u16s(&mut b, &[0, 0]);
        put_u16s(&mut b, &[]);
        put_u16s(&mut b, &[]);

        // RawAnimatedMaps: lods + conditionals.
        put_u16s(&mut b, &[1, 0]);
        put_u16s(&mut b, &[0]);
        put_u16s(&mut b, &[1]);
        put_f32s(&mut b, &[0.0]);
        put_f32s(&mut b, &[1.0]);
        put_f32s(&mut b, &[1.0]);
        put_f32s(&mut b, &[0.0]);
        b
    }

    #[test]
    fn primitive_reader_decodes_network_order_and_vectors() {
        let mut data = Vec::new();
        put_u16(&mut data, 0x1234);
        put_u32(&mut data, 0xDEAD_BEEF);
        put_str(&mut data, "hello");
        put_u16s(&mut data, &[1, 2, 3]);
        put_f32s(&mut data, &[1.5, -2.25]);
        put_u32(&mut data, 2);
        put_u16s(&mut data, &[4, 5]);
        put_u16s(&mut data, &[6]);
        put_f32s(&mut data, &[7.0]);
        put_f32s(&mut data, &[8.0]);
        put_f32s(&mut data, &[9.0]);

        let mut r = Reader::new("test", &data);
        assert_eq!(r.u16().unwrap(), 0x1234);
        assert_eq!(r.u32().unwrap(), 0xDEAD_BEEF);
        assert_eq!(r.string().unwrap(), "hello");
        assert_eq!(r.vec_u16().unwrap(), vec![1, 2, 3]);
        assert_eq!(r.vec_f32().unwrap(), vec![1.5, -2.25]);
        assert_eq!(r.matrix_u16().unwrap(), vec![vec![4, 5], vec![6]]);
        assert_eq!(r.vec_vector3("v").unwrap(), vec![[7.0_f32, 8.0, 9.0]]);
        assert_eq!(r.remaining(), 0);
        r.finish().unwrap();
    }

    #[test]
    fn primitive_reader_rejects_truncation_and_invalid_utf8() {
        let mut r = Reader::new("test", &[0, 1]);
        assert_eq!(r.u16().unwrap(), 1);
        let mut r = Reader::new("test", &[0, 0, 0]);
        assert!(matches!(
            r.u32(),
            Err(DnaV28Error::Truncated { layer: "test", .. })
        ));

        // A string length larger than the remaining bytes must not allocate
        // or panic.
        let mut r = Reader::new("test", &[0, 0, 0, 0x7F]);
        assert!(matches!(r.string(), Err(DnaV28Error::Truncated { .. })));

        let mut r = Reader::new("test", &[0, 0, 0, 1, 0xFF]);
        assert!(matches!(
            r.string(),
            Err(DnaV28Error::InvalidUtf8 { layer: "test", .. })
        ));

        let mut r = Reader::new("test", &[0, 0, 0, 5, 0]);
        assert!(matches!(r.vec_u16(), Err(DnaV28Error::Truncated { .. })));
    }

    #[test]
    fn rotation_sequence_enum_covers_the_six_upstream_rot_seq_values() {
        let expected = [
            ("xyz", [0, 1, 2]),
            ("xzy", [0, 2, 1]),
            ("yxz", [1, 0, 2]),
            ("yzx", [1, 2, 0]),
            ("zxy", [2, 0, 1]),
            ("zyx", [2, 1, 0]),
        ];
        for (raw, sequence) in DnaV28RotationSequence::ALL.into_iter().enumerate() {
            assert_eq!(DnaV28RotationSequence::from_raw(raw as u32), Some(sequence));
            assert_eq!(sequence.raw() as usize, raw);
            assert_eq!(sequence.name(), expected[raw].0);
            assert_eq!(sequence.axes(), expected[raw].1);
        }
        assert_eq!(DnaV28RotationSequence::from_raw(6), None);
        assert_eq!(DnaV28RotationSequence::from_raw(u32::MAX), None);
    }

    #[test]
    fn descriptor_decodes_all_fields_and_ext() {
        let descriptor = parse_descriptor(&descriptor_bytes()).unwrap();
        assert_eq!(descriptor.name, "TestDescriptor");
        assert_eq!(descriptor.archetype, 7);
        assert_eq!(descriptor.gender, 2);
        assert_eq!(descriptor.age, 33);
        assert_eq!(descriptor.metadata.len(), 1);
        assert_eq!(descriptor.metadata[0].key, "key");
        assert_eq!(descriptor.metadata_value("key"), Some("value"));
        assert_eq!(descriptor.metadata_value("missing"), None);
        assert_eq!(descriptor.translation_unit, 1);
        assert_eq!(descriptor.translation_unit_name(), "m");
        assert_eq!(descriptor.rotation_unit, 1);
        assert_eq!(descriptor.rotation_unit_name(), "radians");
        assert_eq!(
            descriptor.coordinate_system,
            DnaV28CoordinateSystem { x: 1, y: 3, z: 5 }
        );
        assert_eq!(
            descriptor.coordinate_system.axis_names(),
            ("right", "down", "back")
        );
        assert_eq!(descriptor.lod_count, 3);
        assert_eq!(descriptor.max_lod, 1);
        assert_eq!(descriptor.db_complexity, "C1");
        assert_eq!(descriptor.db_name, "DB.2");

        let mut ext = Vec::new();
        put_u32(&mut ext, 2);
        put_u32(&mut ext, 1);
        put_u32(&mut ext, 0xFFFF_FFFF);
        put_u32(&mut ext, 1);
        ext.push(1);
        let ext = parse_descriptor_ext(&ext).unwrap();
        assert_eq!(ext.rotation_sequence, 2);
        assert_eq!(ext.rotation_sequence_name(), "yxz");
        assert_eq!(ext.rotation_sign, [1, -1, 1]);
        assert_eq!(ext.face_winding_order, 1);
        assert_eq!(ext.face_winding_order_name(), "cw");
    }

    #[test]
    fn definition_decodes_names_mappings_hierarchy_and_neutral_vectors() {
        let definition = parse_definition(&definition_bytes()).unwrap();
        assert_eq!(definition.lod_joint_mapping.lods, vec![0, 1]);
        assert_eq!(
            definition.lod_joint_mapping.indices,
            vec![vec![0, 2], vec![1]]
        );
        assert_eq!(definition.joint_indices_for_lod(0), Some(&[0, 2][..]));
        assert_eq!(definition.joint_indices_for_lod(1), Some(&[1][..]));
        assert_eq!(definition.joint_indices_for_lod(9), None);
        assert_eq!(definition.lod_joint_mapping.count_for_lod(0), 2);
        assert_eq!(definition.joint_indices_for_lod(0).unwrap().len(), 2);

        assert_eq!(definition.blend_shape_channel_names.len(), 0);
        assert_eq!(definition.gui_control_names, vec!["gui0"]);
        assert_eq!(definition.raw_control_names, vec!["raw0", "raw1"]);
        assert_eq!(definition.joint_names, vec!["joint0", "joint1"]);
        assert_eq!(definition.animated_map_names, vec!["anim0"]);
        assert_eq!(definition.mesh_names, vec!["mesh0", "mesh1"]);
        assert_eq!(definition.mesh_indices_for_lod(0), Some(&[0][..]));
        assert_eq!(definition.mesh_indices_for_lod(1), Some(&[1][..]));
        assert_eq!(definition.animated_map_indices_for_lod(0), Some(&[0][..]));
        assert_eq!(definition.animated_map_indices_for_lod(1), Some(&[][..]));

        assert_eq!(definition.mesh_blend_shape_channel_mapping.from, vec![0]);
        assert_eq!(definition.mesh_blend_shape_channel_mapping.to, vec![1]);
        assert_eq!(
            definition
                .mesh_blend_shape_channel_mapping
                .pairs()
                .collect::<Vec<_>>(),
            vec![(0, 1)]
        );
        assert_eq!(definition.joint_parent_indices(), &[0, 0]);
        assert_eq!(
            definition.neutral_joint_translations,
            vec![[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
        );
        assert_eq!(
            definition.neutral_joint_rotations,
            vec![[10.0, 30.0, 50.0], [20.0, 40.0, 60.0]]
        );
    }

    #[test]
    fn geometry_summary_decodes_counts_and_lod_totals() {
        let geometry_bytes = geometry_bytes();
        let geometry = parse_geometry(&geometry_bytes).unwrap();
        assert_eq!(geometry.meshes.len(), 1);
        let mesh = &geometry.meshes[0];
        assert_eq!(mesh.vertex_position_count, 1);
        assert_eq!(mesh.vertex_texture_coordinate_count, 1);
        assert_eq!(mesh.vertex_normal_count, 1);
        assert_eq!(mesh.vertex_layout_count, 1);
        assert_eq!(mesh.face_count, 1);
        assert_eq!(mesh.maximum_influence_per_vertex, 2);
        assert_eq!(mesh.skin_weight_count, 1);
        assert_eq!(mesh.blend_shape_target_count, 1);
        assert_eq!(mesh.positions, vec![[0.0_f32, 1.0, 2.0]]);
        assert_eq!(mesh.texture_coordinates, vec![[0.0_f32, 0.0]]);
        assert_eq!(mesh.normals, vec![[0.0_f32, 1.0, 2.0]]);
        assert_eq!(
            mesh.vertex_layouts,
            vec![DnaV28VertexLayout {
                position_index: 0,
                texture_coordinate_index: 0,
                normal_index: 0,
            }]
        );
        assert_eq!(mesh.faces.len(), 1);
        assert_eq!(mesh.faces[0].layout_indices, vec![0, 0, 0]);
        assert_eq!(
            mesh.skin_weights[0],
            DnaV28VertexSkinWeights {
                weights: vec![0.25, 0.75],
                joint_indices: vec![2, 5],
            }
        );
        assert_eq!(
            mesh.blend_shape_targets[0],
            DnaV28BlendShapeTarget {
                deltas: vec![[0.5, -1.0, 2.0]],
                vertex_indices: vec![0],
                blend_shape_channel_index: 3,
            }
        );

        let desc = descriptor_bytes();
        let defn = definition_bytes();
        let mut ext = Vec::new();
        put_u32(&mut ext, 0);
        put_u32(&mut ext, 1);
        put_u32(&mut ext, 1);
        put_u32(&mut ext, 1);
        ext.push(0);
        let stream = indexed_dna(&[
            (b"desc", [1, 1], &desc),
            (b"defn", [1, 1], &defn),
            (b"dsce", [1, 0], &ext),
            (b"geom", [1, 1], &geometry_bytes),
        ]);
        let document = DnaV28Document::parse(&stream).unwrap();
        assert_eq!(document.version, [2, 8]);
        assert!(document.descriptor_ext.is_some());
        assert!(document.behavior.is_none());
        let summaries = document.lod_summaries();
        assert_eq!(summaries.len(), 3);
        assert_eq!(summaries[0].joint_count, 2);
        assert_eq!(summaries[0].mesh_count, 1);
        assert_eq!(summaries[0].animated_map_count, 1);
        assert_eq!(summaries[1].joint_count, 1);
        assert_eq!(summaries[1].mesh_count, 1);
        assert_eq!(summaries[1].animated_map_count, 0);
        assert_eq!(summaries[0].vertex_position_count, Some(1));
        assert_eq!(summaries[0].face_count, Some(1));
        // LOD2 has no mapping row and no mesh: empty lists, zero geometry.
        assert_eq!(summaries[2].joint_count, 0);
        assert_eq!(summaries[2].mesh_count, 0);
        assert_eq!(summaries[2].vertex_position_count, Some(0));
    }

    #[test]
    fn real_geometry_payload_fingerprints_match_openriglogic_oracle() {
        if let Some(path) = reference_stream("SKM_Face_DNA.dna") {
            let bytes = std::fs::read(&path).unwrap();
            let document = DnaV28Document::parse(&bytes).unwrap();
            let fingerprint = document.geometry.as_ref().unwrap().fingerprint();
            assert_eq!(fingerprint.mesh_count, 50);
            assert_eq!(fingerprint.position_count, 68_744);
            assert_eq!(fingerprint.positions_fnv1a64, 0x4483_6705_2c12_f275);
            assert_eq!(fingerprint.texture_coordinate_count, 71_170);
            assert_eq!(
                fingerprint.texture_coordinates_fnv1a64,
                0xc1a5_fa2e_44ed_8c33
            );
            assert_eq!(fingerprint.normal_count, 68_744);
            assert_eq!(fingerprint.normals_fnv1a64, 0xf635_46fa_2810_35a7);
            assert_eq!(fingerprint.vertex_layout_count, 71_170);
            assert_eq!(fingerprint.vertex_layouts_fnv1a64, 0x640d_d86b_cc5d_2474);
            assert_eq!(fingerprint.face_count, 65_820);
            assert_eq!(fingerprint.face_index_count, 260_488);
            assert_eq!(fingerprint.faces_fnv1a64, 0xda88_a194_8e1a_ace9);
            assert_eq!(fingerprint.maximum_influence_per_vertex_sum, 268);
            assert_eq!(fingerprint.skin_weight_set_count, 68_744);
            assert_eq!(fingerprint.skin_weight_value_count, 363_935);
            assert_eq!(fingerprint.skin_weight_joint_index_count, 363_935);
            assert_eq!(fingerprint.skin_weights_fnv1a64, 0x35a4_5f76_0977_b1d4);
            assert_eq!(fingerprint.blend_shape_target_count, 0);
            assert_eq!(fingerprint.blend_shape_delta_count, 0);
            assert_eq!(fingerprint.blend_shape_vertex_index_count, 0);
            assert_eq!(
                fingerprint.blend_shape_targets_fnv1a64,
                0xcbf2_9ce4_8422_2325
            );
        }
        if let Some(path) = reference_stream("SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna") {
            let bytes = std::fs::read(&path).unwrap();
            let document = DnaV28Document::parse(&bytes).unwrap();
            let fingerprint = document.geometry.as_ref().unwrap().fingerprint();
            assert_eq!(fingerprint.mesh_count, 4);
            assert_eq!(fingerprint.position_count, 42_390);
            assert_eq!(fingerprint.positions_fnv1a64, 0xadf6_3d57_b674_3f70);
            assert_eq!(fingerprint.texture_coordinate_count, 46_115);
            assert_eq!(
                fingerprint.texture_coordinates_fnv1a64,
                0x1c7d_8c68_a48e_1a1a
            );
            assert_eq!(fingerprint.normal_count, 42_390);
            assert_eq!(fingerprint.normals_fnv1a64, 0x73a1_58f7_e10f_9fad);
            assert_eq!(fingerprint.vertex_layout_count, 46_115);
            assert_eq!(fingerprint.vertex_layouts_fnv1a64, 0x6634_7f2c_697f_e0e2);
            assert_eq!(fingerprint.face_count, 42_376);
            assert_eq!(fingerprint.face_index_count, 169_348);
            assert_eq!(fingerprint.faces_fnv1a64, 0x9b5e_086f_f8ed_3752);
            assert_eq!(fingerprint.maximum_influence_per_vertex_sum, 32);
            assert_eq!(fingerprint.skin_weight_set_count, 42_390);
            assert_eq!(fingerprint.skin_weight_value_count, 226_426);
            assert_eq!(fingerprint.skin_weight_joint_index_count, 226_426);
            assert_eq!(fingerprint.skin_weights_fnv1a64, 0xc479_30cf_fb3c_0705);
            assert_eq!(fingerprint.blend_shape_target_count, 0);
            assert_eq!(fingerprint.blend_shape_delta_count, 0);
            assert_eq!(fingerprint.blend_shape_vertex_index_count, 0);
            assert_eq!(
                fingerprint.blend_shape_targets_fnv1a64,
                0xcbf2_9ce4_8422_2325
            );
        }
    }

    #[test]
    fn behavior_decodes_raw_arrays_and_summary() {
        let bytes = behavior_bytes();
        let behavior = parse_behavior(&bytes).unwrap();
        assert_eq!(behavior.controls.psd_count, 2);

        let cond = &behavior.controls.conditionals;
        assert_eq!(cond.input_indices, vec![0, 1]);
        assert_eq!(cond.output_indices, vec![2, 3]);
        assert_eq!(cond.from_values, vec![0.0_f32, 0.25]);
        assert_eq!(cond.to_values, vec![0.5_f32, 1.0]);
        assert_eq!(cond.slope_values, vec![1.0_f32, 2.0]);
        assert_eq!(cond.cut_values, vec![0.0_f32, 0.1]);
        assert_eq!(behavior.controls.psds.rows, vec![0, 1, 2]);
        assert_eq!(behavior.controls.psds.columns, vec![3, 4, 5]);
        assert_eq!(behavior.controls.psds.values, vec![0.5_f32, 0.25, 1.0]);

        assert_eq!(behavior.joints.row_count, 12);
        assert_eq!(behavior.joints.col_count, 4);
        assert_eq!(behavior.joints.joint_groups.len(), 2);
        let first = &behavior.joints.joint_groups[0];
        assert_eq!(first.lods, vec![2, 1]);
        assert_eq!(first.input_indices, vec![0, 1]);
        assert_eq!(first.output_indices, vec![2]);
        assert_eq!(first.values, vec![0.1_f32, 0.2]);
        assert_eq!(first.joint_indices, vec![0, 1]);
        let second = &behavior.joints.joint_groups[1];
        assert_eq!(second.lods, vec![0]);
        assert!(second.input_indices.is_empty());
        assert!(second.output_indices.is_empty());
        assert!(second.values.is_empty());
        assert!(second.joint_indices.is_empty());

        assert_eq!(behavior.blend_shape_channels.lods, vec![0, 0]);
        assert!(behavior.blend_shape_channels.input_indices.is_empty());
        assert!(behavior.blend_shape_channels.output_indices.is_empty());
        assert_eq!(behavior.animated_maps.lods, vec![1, 0]);
        assert_eq!(behavior.animated_maps.conditionals.input_indices, vec![0]);
        assert_eq!(behavior.animated_maps.conditionals.output_indices, vec![1]);
        assert_eq!(behavior.animated_maps.conditionals.from_values, vec![0.0]);
        assert_eq!(behavior.animated_maps.conditionals.to_values, vec![1.0]);

        let summary = behavior.summary();
        assert_eq!(summary.psd_count, 2);
        assert_eq!(summary.gui_to_raw_input_indices, 2);
        assert_eq!(summary.gui_to_raw_output_indices, 2);
        assert_eq!(summary.gui_to_raw_from_values, 2);
        assert_eq!(summary.gui_to_raw_to_values, 2);
        assert_eq!(summary.gui_to_raw_slope_values, 2);
        assert_eq!(summary.gui_to_raw_cut_values, 2);
        assert_eq!(summary.psd_row_indices, 3);
        assert_eq!(summary.psd_column_indices, 3);
        assert_eq!(summary.psd_values, 3);
        assert_eq!(summary.joint_row_count, 12);
        assert_eq!(summary.joint_column_count, 4);
        assert_eq!(summary.joint_group_count, 2);
        assert_eq!(summary.joint_group_lod_entries, 3);
        assert_eq!(summary.joint_group_input_indices, 2);
        assert_eq!(summary.joint_group_output_indices, 1);
        assert_eq!(summary.joint_group_values, 2);
        assert_eq!(summary.joint_group_joint_indices, 2);
        assert_eq!(summary.blend_shape_channel_lods, 2);
        assert_eq!(summary.blend_shape_channel_input_indices, 0);
        assert_eq!(summary.blend_shape_channel_output_indices, 0);
        assert_eq!(summary.animated_map_lods, 2);
        assert_eq!(summary.animated_map_input_indices, 1);
        assert_eq!(summary.animated_map_output_indices, 1);
        assert_eq!(summary.animated_map_from_values, 1);
        assert_eq!(summary.animated_map_to_values, 1);
        assert_eq!(summary.animated_map_slope_values, 1);
        assert_eq!(summary.animated_map_cut_values, 1);

        let desc = descriptor_bytes();
        let defn = definition_bytes();
        let stream = indexed_dna(&[
            (b"desc", [1, 1], &desc),
            (b"defn", [1, 1], &defn),
            (b"bhvr", [1, 1], &bytes),
        ]);
        let document = DnaV28Document::parse(&stream).unwrap();
        assert!(document.behavior.is_some());
        assert!(document.geometry.is_none());
        assert_eq!(document.behavior_summary(), Some(summary));
    }

    #[test]
    fn parse_rejects_wrong_file_version_and_missing_layers() {
        let mut stream = indexed_dna(&[(b"desc", [1, 1], &descriptor_bytes())]);
        stream[6] = 7;
        assert_eq!(
            DnaV28Document::parse(&stream),
            Err(DnaV28Error::UnsupportedFileVersion(2, 7))
        );

        let stream = indexed_dna(&[(b"dsce", [1, 0], &[0, 0, 0, 0])]);
        assert_eq!(
            DnaV28Document::parse(&stream),
            Err(DnaV28Error::MissingLayer("desc"))
        );
    }

    #[test]
    fn parse_rejects_wrong_layer_version_and_truncated_descriptor() {
        let stream = indexed_dna(&[
            (b"desc", [1, 0], &descriptor_bytes()),
            (b"defn", [1, 1], &definition_bytes()),
        ]);
        assert!(matches!(
            DnaV28Document::parse(&stream),
            Err(DnaV28Error::UnsupportedLayerVersion {
                layer: "desc",
                generation: 1,
                version: 0,
                expected_generation: 1,
                expected_version: 1,
            })
        ));

        let stream = indexed_dna(&[
            (b"desc", [1, 1], &[0, 0, 0, 9]),
            (b"defn", [1, 1], &definition_bytes()),
        ]);
        assert!(matches!(
            DnaV28Document::parse(&stream),
            Err(DnaV28Error::Truncated { layer: "desc", .. })
        ));
    }

    fn reference_stream(name: &str) -> Option<std::path::PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-dna")
            .join(name);
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping real-file DNA assertion: {} is absent",
                path.display()
            );
            None
        }
    }

    #[test]
    fn real_face_stream_matches_reference_metadata() {
        let Some(path) = reference_stream("SKM_Face_DNA.dna") else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        assert_eq!(document.version, [2, 8]);

        let d = &document.descriptor;
        assert_eq!(d.name, "Archetype");
        assert_eq!(d.archetype, 5);
        assert_eq!(d.gender, 1);
        assert_eq!(d.age, 24);
        assert_eq!(d.metadata.len(), 1);
        assert_eq!(d.metadata[0].key, "archetype");
        assert_eq!(d.metadata[0].value, "Eu");
        assert_eq!(d.metadata_value("archetype"), Some("Eu"));
        assert_eq!(d.translation_unit, 0);
        assert_eq!(d.rotation_unit, 0);
        assert_eq!(d.translation_unit_name(), "cm");
        assert_eq!(d.rotation_unit_name(), "degrees");
        assert_eq!(
            d.coordinate_system,
            DnaV28CoordinateSystem { x: 0, y: 2, z: 4 }
        );
        assert_eq!(d.coordinate_system.axis_names(), ("left", "up", "front"));
        assert_eq!(d.lod_count, 8);
        assert_eq!(d.max_lod, 0);
        assert_eq!(d.db_complexity, "A1");
        assert_eq!(d.db_name, "MH.6");

        let ext = document.descriptor_ext.expect("face DNA has a dsce layer");
        assert_eq!(ext.rotation_sequence, 0);
        assert_eq!(ext.rotation_sequence_name(), "xyz");
        assert_eq!(ext.rotation_sign, [1, 1, 1]);
        assert_eq!(ext.face_winding_order, 0);
        assert_eq!(ext.face_winding_order_name(), "ccw");

        let def = &document.definition;
        assert_eq!(def.gui_control_names.len(), 174);
        assert_eq!(def.raw_control_names.len(), 263);
        assert_eq!(def.joint_names.len(), 870);
        assert_eq!(def.blend_shape_channel_names.len(), 0);
        assert_eq!(def.animated_map_names.len(), 82);
        assert_eq!(def.mesh_names.len(), 50);
        assert_eq!(def.mesh_names[0], "head_lod0_mesh");
        assert_eq!(def.mesh_blend_shape_channel_mapping.len(), 0);
        assert_eq!(def.joint_hierarchy.len(), 870);
        assert_eq!(def.neutral_joint_translations.len(), 870);
        assert_eq!(def.neutral_joint_rotations.len(), 870);
        assert_eq!(def.raw_control_names[0], "CTRL_expressions.browDownL");
        assert!(def.raw_control_names.iter().any(|name| name == "head.qx"));
        assert!(def.joint_names.iter().any(|name| name == "neck_01"));

        let joint_counts: Vec<_> = (0..8)
            .map(|lod| def.joint_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(joint_counts, [840, 617, 413, 301, 84, 70, 41, 26]);
        let mesh_counts: Vec<_> = (0..8)
            .map(|lod| def.mesh_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(mesh_counts, [9, 9, 8, 7, 5, 4, 4, 4]);
        let animated_map_counts: Vec<_> = (0..8)
            .map(|lod| def.animated_map_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(animated_map_counts, [82, 82, 0, 0, 0, 0, 0, 0]);
        let blend_shape_counts: Vec<_> = (0..8)
            .map(|lod| def.blend_shape_channel_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(blend_shape_counts, [0, 0, 0, 0, 0, 0, 0, 0]);

        let summaries = document.lod_summaries();
        assert_eq!(summaries.len(), 8);
        assert_eq!(summaries[0].joint_count, 840);
        assert_eq!(summaries[0].mesh_count, 9);
        assert_eq!(summaries[0].animated_map_count, 82);
        assert_eq!(summaries[0].vertex_position_count, Some(33_845));
        assert_eq!(summaries[0].face_count, Some(32_231));
        assert_eq!(summaries[1].vertex_position_count, Some(18_649));
        assert_eq!(summaries[2].vertex_position_count, Some(9_283));
        assert_eq!(summaries[3].vertex_position_count, Some(3_789));
        assert_eq!(summaries[4].vertex_position_count, Some(1_796));
        assert_eq!(summaries[5].vertex_position_count, Some(788));
        assert_eq!(summaries[6].vertex_position_count, Some(383));
        assert_eq!(summaries[7].vertex_position_count, Some(211));

        let geometry = document.geometry.as_ref().expect("face DNA has geom");
        assert_eq!(geometry.meshes.len(), 50);
        assert_eq!(geometry.meshes[0].vertex_position_count, 24_049);
        assert_eq!(geometry.meshes[0].face_count, 24_002);
        assert_eq!(geometry.meshes[0].maximum_influence_per_vertex, 12);

        let metadata = document
            .joint_behavior_metadata
            .as_ref()
            .expect("face DNA has jbmd");
        assert_eq!(metadata.joint_representations.len(), 870);
        assert!(
            metadata
                .joint_representations
                .iter()
                .all(|representation| *representation
                    == DnaV28JointRepresentation {
                        translation: 0,
                        rotation: 0,
                        scale: 0,
                    })
        );
        let rbf = document.rbf.as_ref().expect("face DNA has rbfb/rbfe");
        assert_eq!(rbf.solvers.len(), 1);
        assert_eq!(rbf.poses.len(), 38);
        assert_eq!(rbf.pose_control_names.len(), 18);
        assert_eq!(rbf.pose_ext.len(), 38);
        assert_eq!(rbf.lod_solver_mapping.lods, vec![0; 8]);
        assert_eq!(rbf.lod_solver_mapping.indices_for_lod(0), Some(&[0][..]));
        let solver = &rbf.solvers[0];
        assert_eq!(solver.name, "neckCorr_f_med_nrw_UERBFSolver");
        assert_eq!(solver.raw_control_indices.len(), 12);
        assert_eq!(solver.raw_control_indices[0], 251);
        assert_eq!(solver.pose_indices.len(), 38);
        assert_eq!(solver.raw_control_values.len(), 456);
        assert_eq!(solver.radius, 45.0);
        assert!((solver.weight_threshold - 0.001).abs() < 1e-6);
        assert_eq!(solver.solver_type, 1);
        assert_eq!(solver.automatic_radius, 1);
        assert_eq!(solver.distance_method, 1);
        assert_eq!(solver.normalize_method, 0);
        assert_eq!(solver.function_type, 0);
        assert_eq!(solver.twist_axis, 0);
        let twist_swing = document.twist_swing.as_ref().expect("face DNA has twsw");
        assert!(twist_swing.twists.is_empty());
        assert!(twist_swing.swings.is_empty());

        // Cross-checked against OpenRigLogic BehaviorReader on this stream.
        let behavior = document.behavior.as_ref().expect("face DNA has bhvr");
        let summary = behavior.summary();
        assert_eq!(summary.psd_count, 545);
        assert_eq!(summary.gui_to_raw_input_indices, 259);
        assert_eq!(summary.gui_to_raw_output_indices, 259);
        assert_eq!(summary.gui_to_raw_from_values, 259);
        assert_eq!(summary.gui_to_raw_to_values, 259);
        assert_eq!(summary.gui_to_raw_slope_values, 259);
        assert_eq!(summary.gui_to_raw_cut_values, 259);
        assert_eq!(summary.psd_row_indices, 1_430);
        assert_eq!(summary.psd_column_indices, 1_430);
        assert_eq!(summary.psd_values, 1_430);
        assert_eq!(summary.joint_row_count, 7_830);
        assert_eq!(summary.joint_column_count, 814);
        assert_eq!(summary.joint_group_count, 122);
        assert_eq!(summary.joint_group_lod_entries, 976);
        assert_eq!(summary.joint_group_input_indices, 16_836);
        assert_eq!(summary.joint_group_output_indices, 4_873);
        assert_eq!(summary.joint_group_values, 945_107);
        assert_eq!(summary.joint_group_joint_indices, 870);
        assert_eq!(summary.blend_shape_channel_lods, 8);
        assert_eq!(summary.blend_shape_channel_input_indices, 0);
        assert_eq!(summary.blend_shape_channel_output_indices, 0);
        assert_eq!(summary.animated_map_lods, 8);
        assert_eq!(summary.animated_map_input_indices, 258);
        assert_eq!(summary.animated_map_output_indices, 258);
        assert_eq!(summary.animated_map_from_values, 258);
        assert_eq!(summary.animated_map_to_values, 258);
        assert_eq!(summary.animated_map_slope_values, 258);
        assert_eq!(summary.animated_map_cut_values, 258);

        let gui = &behavior.controls.conditionals;
        assert_eq!(&gui.input_indices[..8], &[0_u16, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&gui.output_indices[..8], &[0_u16, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(gui.from_values[0], 0.0);
        assert_eq!(gui.to_values[0], 1.0);
        assert_eq!(gui.slope_values[0], 1.0);
        assert_eq!(gui.cut_values[0], 0.0);
        assert_eq!(
            &behavior.controls.psds.rows[..8],
            &[263_u16, 263, 264, 264, 267, 267, 267, 268]
        );
        assert_eq!(
            &behavior.controls.psds.columns[..8],
            &[0_u16, 2, 1, 3, 0, 2, 4, 1]
        );
        assert_eq!(behavior.controls.psds.values[0], 1.0);

        let first_group = &behavior.joints.joint_groups[0];
        assert_eq!(first_group.lods, vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(first_group.input_indices.is_empty());
        assert!(first_group.output_indices.is_empty());
        assert!(first_group.values.is_empty());
        assert_eq!(first_group.joint_indices.len(), 30);
        assert_eq!(
            &first_group.joint_indices[..8],
            &[0_u16, 1, 6, 15, 2, 3, 4, 5]
        );
        let second_group = &behavior.joints.joint_groups[1];
        assert_eq!(second_group.lods, vec![18, 18, 6, 6, 0, 0, 0, 0]);
        assert_eq!(second_group.input_indices.len(), 176);
        assert_eq!(second_group.output_indices.len(), 18);
        assert_eq!(second_group.values.len(), 3_168);
        assert_eq!(second_group.joint_indices, vec![31, 32, 26]);
        assert_eq!(
            &second_group.input_indices[..8],
            &[212_u16, 499, 768, 678, 679, 498, 726, 727]
        );
        assert_eq!(
            &second_group.output_indices[..8],
            &[234_u16, 235, 236, 237, 238, 239, 279, 280]
        );

        assert_eq!(
            behavior.animated_maps.lods,
            vec![258, 258, 0, 0, 0, 0, 0, 0]
        );
        let animated = &behavior.animated_maps.conditionals;
        assert_eq!(
            &animated.input_indices[..8],
            &[0_u16, 265, 20, 324, 1, 266, 21, 325]
        );
        assert_eq!(&animated.output_indices[..8], &[0_u16, 0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(
            &animated.slope_values[..8],
            &[
                1.0_f32,
                -1.0,
                1.0,
                0.266_666_68,
                1.0,
                -1.0,
                1.0,
                0.266_666_68,
            ]
        );
        assert_eq!(animated.from_values[3], 0.25);
        assert_eq!(animated.to_values[0], 1.0);
        assert_eq!(animated.cut_values[3], -0.066_666_67);
    }

    #[test]
    fn real_body_stream_matches_reference_metadata() {
        let Some(path) = reference_stream("SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna") else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        assert_eq!(document.version, [2, 8]);

        let d = &document.descriptor;
        assert_eq!(d.name, "");
        assert_eq!(d.archetype, 0);
        assert_eq!(d.gender, 2);
        assert_eq!(d.age, 0);
        assert!(d.metadata.is_empty());
        assert_eq!(d.translation_unit, 0);
        assert_eq!(d.rotation_unit, 0);
        assert_eq!(
            d.coordinate_system,
            DnaV28CoordinateSystem { x: 0, y: 2, z: 4 }
        );
        assert_eq!(d.lod_count, 4);
        assert_eq!(d.max_lod, 0);
        assert_eq!(d.db_complexity, "A1");
        assert_eq!(d.db_name, "MHB.1");

        let ext = document.descriptor_ext.expect("body DNA has a dsce layer");
        assert_eq!(ext.rotation_sequence, 0);
        assert_eq!(ext.rotation_sign, [1, 1, 1]);
        assert_eq!(ext.face_winding_order, 0);

        let def = &document.definition;
        assert_eq!(def.gui_control_names.len(), 0);
        assert_eq!(def.raw_control_names.len(), 176);
        assert_eq!(def.joint_names.len(), 342);
        assert_eq!(def.blend_shape_channel_names.len(), 0);
        assert_eq!(def.animated_map_names.len(), 0);
        assert_eq!(def.mesh_names.len(), 4);
        assert_eq!(def.mesh_names[0], "body_lod0_mesh");
        assert_eq!(def.joint_hierarchy.len(), 342);
        assert_eq!(def.neutral_joint_translations.len(), 342);
        assert_eq!(def.neutral_joint_rotations.len(), 342);
        assert_eq!(def.raw_control_names[0], "calf_l.qx");
        assert_eq!(def.joint_names[0], "root");

        let joint_counts: Vec<_> = (0..4)
            .map(|lod| def.joint_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(joint_counts, [342, 198, 108, 40]);
        let mesh_counts: Vec<_> = (0..4)
            .map(|lod| def.mesh_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(mesh_counts, [1, 1, 1, 1]);
        let animated_map_counts: Vec<_> = (0..4)
            .map(|lod| def.animated_map_indices_for_lod(lod).unwrap().len())
            .collect();
        assert_eq!(animated_map_counts, [0, 0, 0, 0]);

        let summaries = document.lod_summaries();
        assert_eq!(summaries.len(), 4);
        assert_eq!(summaries[0].vertex_position_count, Some(30_455));
        assert_eq!(summaries[0].face_count, Some(30_408));
        assert_eq!(summaries[1].vertex_position_count, Some(7_622));
        assert_eq!(summaries[1].face_count, Some(7_606));
        assert_eq!(summaries[2].vertex_position_count, Some(3_328));
        assert_eq!(summaries[2].face_count, Some(3_364));
        assert_eq!(summaries[3].vertex_position_count, Some(985));
        assert_eq!(summaries[3].face_count, Some(998));

        let geometry = document.geometry.as_ref().expect("body DNA has geom");
        assert_eq!(geometry.meshes.len(), 4);
        assert_eq!(geometry.meshes[0].vertex_position_count, 30_455);
        assert_eq!(geometry.meshes[0].face_count, 30_408);

        let metadata = document
            .joint_behavior_metadata
            .as_ref()
            .expect("body DNA has jbmd");
        assert_eq!(metadata.joint_representations.len(), 342);
        assert!(metadata.joint_representations.iter().all(|representation| {
            representation.translation == 0
                && representation.rotation == 1
                && representation.scale == 0
        }));
        let rbf = document.rbf.as_ref().expect("body DNA has rbfb/rbfe");
        assert_eq!(rbf.solvers.len(), 72);
        assert_eq!(rbf.poses.len(), 215);
        assert_eq!(rbf.pose_control_names.len(), 215);
        assert_eq!(rbf.pose_ext.len(), 215);
        assert_eq!(rbf.lod_solver_mapping.lods, vec![0, 1, 2, 2]);
        assert_eq!(
            rbf.lod_solver_mapping
                .indices
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            vec![72, 42, 0]
        );
        assert_eq!(rbf.lod_solver_mapping.indices_for_lod(3), Some(&[][..]));
        let solver = &rbf.solvers[0];
        assert_eq!(solver.name, "calf_l_UERBFSolver");
        assert_eq!(solver.raw_control_indices, vec![0, 1, 2, 3]);
        assert_eq!(solver.pose_indices.len(), 6);
        assert_eq!(solver.raw_control_values.len(), 24);
        assert_eq!(solver.radius, 50.0);
        assert_eq!(solver.solver_type, 1);
        assert_eq!(solver.automatic_radius, 1);
        assert_eq!(solver.distance_method, 2);
        assert_eq!(solver.normalize_method, 1);
        assert_eq!(solver.function_type, 0);
        assert_eq!(solver.twist_axis, 0);
        let twist_swing = document.twist_swing.as_ref().expect("body DNA has twsw");
        assert_eq!(twist_swing.twists.len(), 8);
        assert_eq!(twist_swing.swings.len(), 8);
        assert_eq!(
            twist_swing.twists[4].twist_input_control_indices,
            vec![136, 137, 138, 139]
        );
        assert_eq!(
            twist_swing.twists[4].twist_output_joint_indices,
            vec![331, 333]
        );
        assert_eq!(twist_swing.swings[4].swing_output_joint_indices, vec![335]);

        // Cross-checked against OpenRigLogic BehaviorReader on this stream.
        let behavior = document.behavior.as_ref().expect("body DNA has bhvr");
        let summary = behavior.summary();
        assert_eq!(summary.psd_count, 0);
        assert_eq!(summary.gui_to_raw_input_indices, 0);
        assert_eq!(summary.gui_to_raw_output_indices, 0);
        assert_eq!(summary.gui_to_raw_from_values, 0);
        assert_eq!(summary.gui_to_raw_to_values, 0);
        assert_eq!(summary.gui_to_raw_slope_values, 0);
        assert_eq!(summary.gui_to_raw_cut_values, 0);
        assert_eq!(summary.psd_row_indices, 0);
        assert_eq!(summary.psd_column_indices, 0);
        assert_eq!(summary.psd_values, 0);
        assert_eq!(summary.joint_row_count, 3_078);
        assert_eq!(summary.joint_column_count, 390);
        assert_eq!(summary.joint_group_count, 72);
        assert_eq!(summary.joint_group_lod_entries, 288);
        assert_eq!(summary.joint_group_input_indices, 214);
        assert_eq!(summary.joint_group_output_indices, 1_702);
        assert_eq!(summary.joint_group_values, 6_034);
        assert_eq!(summary.joint_group_joint_indices, 234);
        assert_eq!(summary.blend_shape_channel_lods, 0);
        assert_eq!(summary.blend_shape_channel_input_indices, 0);
        assert_eq!(summary.blend_shape_channel_output_indices, 0);
        assert_eq!(summary.animated_map_lods, 0);
        assert_eq!(summary.animated_map_input_indices, 0);
        assert_eq!(summary.animated_map_output_indices, 0);
        assert_eq!(summary.animated_map_from_values, 0);
        assert_eq!(summary.animated_map_to_values, 0);
        assert_eq!(summary.animated_map_slope_values, 0);
        assert_eq!(summary.animated_map_cut_values, 0);

        let first_group = &behavior.joints.joint_groups[0];
        assert_eq!(first_group.lods, vec![40, 40, 0, 0]);
        assert_eq!(first_group.input_indices, vec![177, 178, 179, 180, 181]);
        assert_eq!(
            &first_group.output_indices[..8],
            &[2970_u16, 2971, 2972, 2973, 2974, 2975, 2976, 2977]
        );
        assert_eq!(first_group.values.len(), 200);
        assert_eq!(first_group.joint_indices, vec![330, 329, 326, 332, 334]);
        let second_group = &behavior.joints.joint_groups[1];
        assert_eq!(second_group.lods, vec![45, 45, 0, 0]);
        assert_eq!(second_group.input_indices, vec![182, 183, 184, 185, 186]);
        assert_eq!(
            &second_group.output_indices[..8],
            &[2673_u16, 2674, 2675, 2676, 2677, 2678, 2679, 2680]
        );
        assert_eq!(second_group.values.len(), 225);
        assert_eq!(second_group.joint_indices, vec![297, 296, 293, 299, 301]);
    }
}
