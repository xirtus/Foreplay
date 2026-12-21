// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reference-character DNA Gen 2 v5 binary codec (big-endian legacy and UE 5.8
//! little-endian `DNA\0` auto-detection) and coordinate-space conversion
//! helpers for `foreplay-persona`.
//!
//! DNA files store joint neutral transforms in parent-local centimetres and
//! intrinsic ZYX Euler degrees (`DnaParentCmZyxDeg`), whereas Foreplay uses
//! metres and unit quaternions (`ForeplayWorldMetresQuat`).

#![forbid(unsafe_code)]

use bevy_math::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Magic header bytes for DNA Gen 2 binary streams.
pub const DNA_MAGIC: [u8; 3] = *b"DNA";

/// NUL-terminated magic header bytes used by `DNA\0` binary streams (including UE 5.8 `.uasset` embeds).
const DNA_MAGIC_NUL: [u8; 4] = *b"DNA\0";

/// Default DNA Gen 2 format version major.
pub const DNA_VERSION_MAJOR: u16 = 2;

/// Default DNA Gen 2 format version minor.
pub const DNA_VERSION_MINOR: u16 = 5;

/// Byte order used by a DNA Gen 2 binary header and payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DnaEndianness {
    /// Big-endian DNA Gen 2 encoding (`DNA\0` followed by `00 02 00 05`, or legacy 3-byte `DNA`).
    #[default]
    Big,
    /// Little-endian DNA encoding as embedded in UE 5.8 `.uasset` streams (`DNA\0` followed by `02 00 05 00`).
    Little,
}

/// Detects a NUL-terminated `DNA\0` header at the start of `bytes` and returns
/// `(version_major, version_minor, endianness)`.
///
/// Recognizes both canonical big-endian (`00 02 00 05`) and UE 5.8 little-endian
/// (`02 00 05 00`) version fields (as well as other DNA v2.x minor versions).
#[must_use]
pub fn detect_dna_header(bytes: &[u8]) -> Option<(u16, u16, DnaEndianness)> {
    if bytes.len() < 8 || bytes[..4] != DNA_MAGIC_NUL {
        return None;
    }
    let ver = [bytes[4], bytes[5], bytes[6], bytes[7]];
    match ver {
        [0x00, 0x02, 0x00, 0x05] => Some((2, 5, DnaEndianness::Big)),
        [0x02, 0x00, 0x05, 0x00] => Some((2, 5, DnaEndianness::Little)),
        _ => {
            let be_major = u16::from_be_bytes([ver[0], ver[1]]);
            let be_minor = u16::from_be_bytes([ver[2], ver[3]]);
            if be_major == DNA_VERSION_MAJOR && be_minor <= 32 {
                return Some((be_major, be_minor, DnaEndianness::Big));
            }
            let le_major = u16::from_le_bytes([ver[0], ver[1]]);
            let le_minor = u16::from_le_bytes([ver[2], ver[3]]);
            if le_major == DNA_VERSION_MAJOR && le_minor <= 32 {
                return Some((le_major, le_minor, DnaEndianness::Little));
            }
            None
        }
    }
}

/// Safety cap on joint count when parsing untrusted DNA streams.
const MAX_DNA_JOINTS: usize = 65_536;

/// Safety cap on layer directory entries when parsing untrusted DNA streams.
const MAX_DNA_LAYERS: usize = 256;

/// Safety cap on string byte length when parsing untrusted DNA streams.
const MAX_DNA_TEXT_LEN: usize = 1_048_576;

/// Safety cap on mesh count when parsing untrusted DNA streams.
const MAX_DNA_MESHES: usize = 4_096;

/// Safety cap on PSD entries when parsing untrusted DNA streams.
const MAX_DNA_PSD_ENTRIES: usize = 1_048_576;

/// Safety cap on joint drive entries when parsing untrusted DNA streams.
const MAX_DNA_JOINT_DRIVES: usize = 1_048_576;

/// Safety cap on blendshape drive entries when parsing untrusted DNA streams.
const MAX_DNA_BLENDSHAPE_DRIVES: usize = 1_048_576;

/// Safety cap on wrinkle curve mappings when parsing untrusted DNA streams.
const MAX_DNA_WRINKLE_CURVES: usize = 65_536;

/// Safety cap on sparse blendshape geometry deltas when parsing untrusted DNA streams.
const MAX_DNA_GEOM_DELTAS: usize = 16_777_216;

/// Number of raw GUI/FACS expression channels in DNA Gen 2 v5.
const DNA_RAW_EXPRESSION_COUNT: usize = 263;

/// Coordinate-space convention for skeletal and facial rig transforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DnaCoordinateSpace {
    /// Epic DNA native convention: parent-local centimetres, ZYX Euler degrees.
    #[default]
    DnaParentCmZyxDeg,
    /// Foreplay Engine convention: metres and unit quaternions.
    ForeplayWorldMetresQuat,
}

/// Errors produced while decoding or validating a DNA Gen 2 v5 binary stream.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum DnaError {
    #[error(
        "unexpected end of DNA stream at offset {offset}: needed {needed} bytes, {remaining} remaining"
    )]
    UnexpectedEof {
        offset: usize,
        needed: usize,
        remaining: usize,
    },
    #[error("invalid DNA magic header: expected {expected:?}, found {found:?}")]
    InvalidMagic { expected: [u8; 3], found: [u8; 3] },
    #[error("unsupported DNA version {major}.{minor}")]
    UnsupportedVersion { major: u16, minor: u16 },
    #[error("non-finite f32 value encountered at offset {offset}")]
    NonFiniteFloat { offset: usize },
    #[error("f32 value {value} out of bounds [{min}, {max}] at offset {offset}")]
    FloatOutOfBounds {
        value: f32,
        min: f32,
        max: f32,
        offset: usize,
    },
    #[error("invalid UTF-8 string in DNA stream at offset {offset}")]
    InvalidUtf8 { offset: usize },
    #[error("count {count} exceeds safety limit {limit} for {context}")]
    CountExceedsLimit {
        context: &'static str,
        count: usize,
        limit: usize,
    },
    #[error("layer {index} range [{offset}..{end}) exceeds stream length {stream_len}")]
    LayerOutOfBounds {
        index: usize,
        offset: usize,
        end: usize,
        stream_len: usize,
    },
    #[error("invalid parent index {parent} for joint {joint} (joint_count={joint_count})")]
    InvalidParentIndex {
        joint: usize,
        parent: i32,
        joint_count: usize,
    },
    #[error("index {index} out of bounds for {context} (limit={limit})")]
    IndexOutOfBounds {
        context: &'static str,
        index: usize,
        limit: usize,
    },
}

/// Logical section/layer kinds in a DNA Gen 2 v5 container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DnaLayerKind {
    Descriptor,
    Definition,
    Behavior,
    Geometry,
    JointBehaviorMetadata,
    Unknown(u32),
}

impl DnaLayerKind {
    /// Converts a raw big-endian `u32` layer tag into [`DnaLayerKind`].
    #[must_use]
    pub const fn from_raw(id: u32) -> Self {
        match id {
            0 => Self::Descriptor,
            1 => Self::Definition,
            2 => Self::Behavior,
            3 => Self::Geometry,
            4 => Self::JointBehaviorMetadata,
            other => Self::Unknown(other),
        }
    }

    /// Converts this [`DnaLayerKind`] into its raw `u32` tag.
    #[must_use]
    pub const fn to_raw(self) -> u32 {
        match self {
            Self::Descriptor => 0,
            Self::Definition => 1,
            Self::Behavior => 2,
            Self::Geometry => 3,
            Self::JointBehaviorMetadata => 4,
            Self::Unknown(other) => other,
        }
    }
}

/// Directory entry describing a layer's byte range inside a DNA stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DnaLayerSummary {
    pub kind: DnaLayerKind,
    pub offset: usize,
    pub byte_len: usize,
}

/// Parsed DNA header, layer directory, and rest-pose joint transforms in Foreplay space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DnaParsedFile {
    pub version_major: u16,
    pub version_minor: u16,
    pub joint_count: usize,
    pub rest_positions_m: Vec<Vec3>,
    pub rest_rotations: Vec<Quat>,
    pub parent_indices: Vec<i32>,
    pub layers: Vec<DnaLayerSummary>,
}

/// Decoded DNA Definition layer: joint names, mesh names, parent indices, and rest transforms.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaDefinitionData {
    /// Ordered joint names declared in the Definition layer.
    pub joint_names: Vec<String>,
    /// Ordered mesh names declared in the Definition layer.
    pub mesh_names: Vec<String>,
    /// Parent joint index per joint (`-1` for root joints).
    pub parent_indices: Vec<i32>,
    /// Neutral rest-pose joint positions in Foreplay metres (local space).
    pub rest_positions_m: Vec<Vec3>,
    /// Neutral rest-pose joint rotations in Foreplay space (local space).
    pub rest_rotations: Vec<Quat>,
}

/// Sparse multiplicative PSD entry `(psd_row, raw_col, weight)` decoded from DNA Behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaPsdEntry {
    pub psd_row: u16,
    pub raw_col: u16,
    pub weight: f32,
}

/// Sparse 9-DOF joint drive decoded from DNA Behavior.
///
/// `control_channel` in `0..263` selects a raw GUI/FACS expression, while `263..` selects a PSD row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaJointDrive {
    pub joint_index: u16,
    pub control_channel: u16,
    pub translation_m: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
}

/// Sparse linear blendshape drive decoded from DNA Behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaBlendshapeDrive {
    pub blendshape_index: u16,
    pub control_channel: u16,
    pub weight: f32,
}

/// Conditional piecewise-linear animated wrinkle curve mapping (`ConditionalTable`).
///
/// Active when `from_value <= input <= to_value`, contributing `(slope * input + cut).clamp(0.0, 1.0)`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaWrinkleCurveMapping {
    pub curve_name: String,
    pub wrinkle_map_index: u16,
    pub control_channel: u16,
    pub from_value: f32,
    pub to_value: f32,
    pub slope: f32,
    pub cut: f32,
}

/// Decoded DNA Behavior layer: PSD matrix, joint/blendshape drives, and animated wrinkle curves.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaBehaviorData {
    /// Sparse multiplicative `(psd_row, raw_col, weight)` entries.
    pub psd_entries: Vec<DnaPsdEntry>,
    /// Sparse 9-DOF joint drives.
    pub joint_drives: Vec<DnaJointDrive>,
    /// Number of blendshape outputs referenced by `blendshape_drives`.
    pub blendshape_count: usize,
    /// Sparse linear blendshape drives.
    pub blendshape_drives: Vec<DnaBlendshapeDrive>,
    /// Animated wrinkle / animated-map piecewise-linear curve mappings.
    pub wrinkle_mappings: Vec<DnaWrinkleCurveMapping>,
}

impl DnaBehaviorData {
    /// Evaluates animated wrinkle map weights from `raw_expressions` and `psd_values`.
    #[must_use]
    pub fn evaluate_wrinkle_curves(&self, raw_expressions: &[f32], psd_values: &[f32]) -> Vec<f32> {
        let max_map = self
            .wrinkle_mappings
            .iter()
            .map(|m| m.wrinkle_map_index as usize + 1)
            .max()
            .unwrap_or(0);
        let mut weights = vec![0.0_f32; max_map];

        for mapping in &self.wrinkle_mappings {
            let ch = mapping.control_channel as usize;
            let input = if ch < DNA_RAW_EXPRESSION_COUNT {
                raw_expressions
                    .get(ch)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0)
            } else {
                psd_values
                    .get(ch - DNA_RAW_EXPRESSION_COUNT)
                    .copied()
                    .unwrap_or(0.0)
            };
            if input >= mapping.from_value && input <= mapping.to_value {
                let contrib = mapping.slope * input + mapping.cut;
                let idx = mapping.wrinkle_map_index as usize;
                weights[idx] = (weights[idx] + contrib).clamp(0.0, 1.0);
            }
        }

        weights
    }
}

/// Single sparse vertex delta for a blendshape target in DNA Geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaBlendshapeVertexDelta {
    pub mesh_index: u16,
    pub blendshape_index: u16,
    pub vertex_index: u32,
    /// Vertex displacement in Foreplay metres.
    pub delta_m: Vec3,
}

/// Decoded DNA Geometry layer: per-mesh vertex counts and sparse blendshape deltas.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DnaGeometryData {
    /// Total vertex count per mesh.
    pub mesh_vertex_counts: Vec<u32>,
    /// Sparse blendshape vertex displacement entries.
    pub blendshape_deltas: Vec<DnaBlendshapeVertexDelta>,
}

/// Bounds-checked DNA Gen 2 v5 binary reader supporting big-endian (default)
/// and auto-detected UE 5.8 little-endian `DNA\0` streams.
#[derive(Clone, Debug)]
pub struct DnaReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
    endianness: DnaEndianness,
}

impl<'a> DnaReader<'a> {
    /// Creates a new [`DnaReader`] positioned at byte 0 of `bytes` using [`DnaEndianness::Big`].
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            cursor: 0,
            endianness: DnaEndianness::Big,
        }
    }

    /// Creates a new [`DnaReader`] positioned at byte 0 of `bytes` with an explicit [`DnaEndianness`].
    #[must_use]
    pub const fn with_endianness(bytes: &'a [u8], endianness: DnaEndianness) -> Self {
        Self {
            bytes,
            cursor: 0,
            endianness,
        }
    }

    /// Active byte order used when decoding numeric fields.
    #[must_use]
    pub const fn endianness(&self) -> DnaEndianness {
        self.endianness
    }

    /// Current byte offset within the stream.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.cursor
    }

    /// Number of unread bytes remaining in the stream.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.cursor)
    }

    /// Reads `len` raw bytes without copying, advancing the cursor.
    fn take(&mut self, len: usize) -> Result<&'a [u8], DnaError> {
        let remaining = self.remaining();
        if remaining < len {
            return Err(DnaError::UnexpectedEof {
                offset: self.cursor,
                needed: len,
                remaining,
            });
        }
        let slice = &self.bytes[self.cursor..self.cursor + len];
        self.cursor += len;
        Ok(slice)
    }

    /// Reads a `u16` using the reader's active [`DnaEndianness`].
    pub fn u16(&mut self) -> Result<u16, DnaError> {
        let b = self.take(2)?;
        let arr = [b[0], b[1]];
        Ok(match self.endianness {
            DnaEndianness::Big => u16::from_be_bytes(arr),
            DnaEndianness::Little => u16::from_le_bytes(arr),
        })
    }

    /// Reads a `u32` using the reader's active [`DnaEndianness`].
    pub fn u32(&mut self) -> Result<u32, DnaError> {
        let b = self.take(4)?;
        let arr = [b[0], b[1], b[2], b[3]];
        Ok(match self.endianness {
            DnaEndianness::Big => u32::from_be_bytes(arr),
            DnaEndianness::Little => u32::from_le_bytes(arr),
        })
    }

    /// Reads an `i32` using the reader's active [`DnaEndianness`].
    pub fn i32(&mut self) -> Result<i32, DnaError> {
        let b = self.take(4)?;
        let arr = [b[0], b[1], b[2], b[3]];
        Ok(match self.endianness {
            DnaEndianness::Big => i32::from_be_bytes(arr),
            DnaEndianness::Little => i32::from_le_bytes(arr),
        })
    }

    /// Reads an `f32` using the reader's active [`DnaEndianness`], verifying finiteness and `[min, max]` bounds.
    pub fn f32_bounded(&mut self, min: f32, max: f32) -> Result<f32, DnaError> {
        let offset = self.cursor;
        let b = self.take(4)?;
        let arr = [b[0], b[1], b[2], b[3]];
        let value = match self.endianness {
            DnaEndianness::Big => f32::from_be_bytes(arr),
            DnaEndianness::Little => f32::from_le_bytes(arr),
        };
        if !value.is_finite() {
            return Err(DnaError::NonFiniteFloat { offset });
        }
        if value < min || value > max {
            return Err(DnaError::FloatOutOfBounds {
                value,
                min,
                max,
                offset,
            });
        }
        Ok(value)
    }

    /// Reads a length-prefixed (`u32` in the active [`DnaEndianness`]) UTF-8 string.
    pub fn text(&mut self) -> Result<&'a str, DnaError> {
        let len = self.u32()? as usize;
        if len > MAX_DNA_TEXT_LEN {
            return Err(DnaError::CountExceedsLimit {
                context: "text",
                count: len,
                limit: MAX_DNA_TEXT_LEN,
            });
        }
        let start = self.cursor;
        let raw = self.take(len)?;
        std::str::from_utf8(raw).map_err(|_| DnaError::InvalidUtf8 { offset: start })
    }

    /// Reads `count` 3D vectors stored in DNA planar SoA layout (`[x0..xn, y0..yn, z0..zn]`).
    pub fn xyz_planar(&mut self, count: usize) -> Result<Vec<Vec3>, DnaError> {
        if count > MAX_DNA_JOINTS {
            return Err(DnaError::CountExceedsLimit {
                context: "xyz_planar",
                count,
                limit: MAX_DNA_JOINTS,
            });
        }
        let byte_count = count.checked_mul(12).ok_or(DnaError::CountExceedsLimit {
            context: "xyz_planar_bytes",
            count,
            limit: usize::MAX / 12,
        })?;
        let remaining = self.remaining();
        if remaining < byte_count {
            return Err(DnaError::UnexpectedEof {
                offset: self.cursor,
                needed: byte_count,
                remaining,
            });
        }

        let mut xs = Vec::with_capacity(count);
        for _ in 0..count {
            xs.push(self.f32_bounded(-1.0e6, 1.0e6)?);
        }
        let mut ys = Vec::with_capacity(count);
        for _ in 0..count {
            ys.push(self.f32_bounded(-1.0e6, 1.0e6)?);
        }
        let mut zs = Vec::with_capacity(count);
        for _ in 0..count {
            zs.push(self.f32_bounded(-1.0e6, 1.0e6)?);
        }

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(Vec3::new(xs[i], ys[i], zs[i]));
        }
        Ok(out)
    }

    /// Parses the DNA Gen 2 v5 header, layer directory, joint hierarchy, and rest-pose transforms.
    ///
    /// Auto-detects `DNA\0` little-endian (`02 00 05 00`, as found in UE 5.8 `.uasset` streams)
    /// versus big-endian (`00 02 00 05`, or legacy 3-byte `DNA` big-endian streams).
    pub fn parse_header_and_transforms(&mut self) -> Result<DnaParsedFile, DnaError> {
        let start = self.cursor;
        let rem = &self.bytes[start..];
        if rem.len() < 3 {
            return Err(DnaError::UnexpectedEof {
                offset: start,
                needed: 3,
                remaining: rem.len(),
            });
        }
        let found = [rem[0], rem[1], rem[2]];
        if found != DNA_MAGIC {
            return Err(DnaError::InvalidMagic {
                expected: DNA_MAGIC,
                found,
            });
        }

        let mut has_nul_magic = false;
        if let Some((_, _, detected_endian)) = detect_dna_header(rem) {
            match detected_endian {
                DnaEndianness::Big => {
                    self.endianness = DnaEndianness::Big;
                    has_nul_magic = true;
                }
                DnaEndianness::Little => {
                    // `DNA\0\x02\x00\x05\x00` matches both 4-byte `DNA\0` + LE (2, 5)
                    // and legacy 3-byte `DNA` + BE (2, 5) followed by a BE `u32` layer count
                    // whose leading byte is `0x00`. Disambiguate using the count field.
                    let prefer_legacy_be = if rem.len() >= 12 {
                        let be_layers =
                            u32::from_be_bytes([rem[7], rem[8], rem[9], rem[10]]) as usize;
                        let le_layers =
                            u32::from_le_bytes([rem[8], rem[9], rem[10], rem[11]]) as usize;
                        if be_layers <= MAX_DNA_LAYERS && le_layers > MAX_DNA_LAYERS {
                            true
                        } else if le_layers <= MAX_DNA_LAYERS && be_layers > MAX_DNA_LAYERS {
                            false
                        } else if be_layers == 0 && le_layers == 0 && rem.len() >= 16 {
                            let be_joints =
                                u32::from_be_bytes([rem[11], rem[12], rem[13], rem[14]]) as usize;
                            let le_joints =
                                u32::from_le_bytes([rem[12], rem[13], rem[14], rem[15]]) as usize;
                            be_joints <= MAX_DNA_JOINTS
                                && (le_joints > MAX_DNA_JOINTS || (rem[12] == 0 && rem[14] != 0))
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if prefer_legacy_be {
                        self.endianness = DnaEndianness::Big;
                        has_nul_magic = false;
                    } else {
                        self.endianness = DnaEndianness::Little;
                        has_nul_magic = true;
                    }
                }
            }
        } else {
            self.endianness = DnaEndianness::Big;
        }

        let _ = self.take(if has_nul_magic { 4 } else { 3 })?;

        let version_major = self.u16()?;
        let version_minor = self.u16()?;
        if version_major != DNA_VERSION_MAJOR {
            return Err(DnaError::UnsupportedVersion {
                major: version_major,
                minor: version_minor,
            });
        }

        let layer_count = self.u32()? as usize;
        if layer_count > MAX_DNA_LAYERS {
            return Err(DnaError::CountExceedsLimit {
                context: "layers",
                count: layer_count,
                limit: MAX_DNA_LAYERS,
            });
        }

        let stream_len = self.bytes.len();
        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
            let kind = DnaLayerKind::from_raw(self.u32()?);
            let offset = self.u32()? as usize;
            let byte_len = self.u32()? as usize;
            let end = offset
                .checked_add(byte_len)
                .ok_or(DnaError::LayerOutOfBounds {
                    index,
                    offset,
                    end: usize::MAX,
                    stream_len,
                })?;
            if end > stream_len {
                return Err(DnaError::LayerOutOfBounds {
                    index,
                    offset,
                    end,
                    stream_len,
                });
            }
            layers.push(DnaLayerSummary {
                kind,
                offset,
                byte_len,
            });
        }

        let joint_count = self.u32()? as usize;
        if joint_count > MAX_DNA_JOINTS {
            return Err(DnaError::CountExceedsLimit {
                context: "joints",
                count: joint_count,
                limit: MAX_DNA_JOINTS,
            });
        }

        let mut parent_indices = Vec::with_capacity(joint_count);
        for joint in 0..joint_count {
            let parent = self.i32()?;
            if parent < -1 || parent >= joint_count as i32 {
                return Err(DnaError::InvalidParentIndex {
                    joint,
                    parent,
                    joint_count,
                });
            }
            parent_indices.push(parent);
        }

        let positions_cm = self.xyz_planar(joint_count)?;
        let rotations_zyx_deg = self.xyz_planar(joint_count)?;

        let mut rest_positions_m = Vec::with_capacity(joint_count);
        let mut rest_rotations = Vec::with_capacity(joint_count);
        for i in 0..joint_count {
            let (pos_m, quat) = dna_to_foreplay_pose(positions_cm[i], rotations_zyx_deg[i]);
            rest_positions_m.push(pos_m);
            rest_rotations.push(quat);
        }

        Ok(DnaParsedFile {
            version_major,
            version_minor,
            joint_count,
            rest_positions_m,
            rest_rotations,
            parent_indices,
            layers,
        })
    }

    /// Parses header, neutral transforms, and full Definition, Behavior, and Geometry layers.
    pub fn parse_full_layers(
        &mut self,
    ) -> Result<
        (
            DnaParsedFile,
            DnaDefinitionData,
            DnaBehaviorData,
            DnaGeometryData,
        ),
        DnaError,
    > {
        let parsed = self.parse_header_and_transforms()?;

        let mut definition = DnaDefinitionData {
            joint_names: Vec::new(),
            mesh_names: Vec::new(),
            parent_indices: parsed.parent_indices.clone(),
            rest_positions_m: parsed.rest_positions_m.clone(),
            rest_rotations: parsed.rest_rotations.clone(),
        };
        let mut behavior = DnaBehaviorData::default();
        let mut geometry = DnaGeometryData::default();

        for layer in &parsed.layers {
            if layer.byte_len == 0 {
                continue;
            }
            let slice = &self.bytes[layer.offset..layer.offset + layer.byte_len];
            let mut sub = DnaReader::with_endianness(slice, self.endianness);
            match layer.kind {
                DnaLayerKind::Definition => {
                    let mut parsed_def = sub.parse_definition_layer(parsed.joint_count)?;
                    parsed_def.rest_positions_m = parsed.rest_positions_m.clone();
                    parsed_def.rest_rotations = parsed.rest_rotations.clone();
                    if parsed_def.parent_indices.is_empty() {
                        parsed_def.parent_indices = parsed.parent_indices.clone();
                    }
                    definition = parsed_def;
                }
                DnaLayerKind::Behavior => {
                    behavior = sub.parse_behavior_layer(parsed.joint_count)?;
                }
                DnaLayerKind::Geometry => {
                    geometry = sub.parse_geometry_layer()?;
                }
                DnaLayerKind::Descriptor
                | DnaLayerKind::JointBehaviorMetadata
                | DnaLayerKind::Unknown(_) => {}
            }
        }

        Ok((parsed, definition, behavior, geometry))
    }

    fn parse_definition_layer(
        &mut self,
        header_joint_count: usize,
    ) -> Result<DnaDefinitionData, DnaError> {
        let joint_name_count = self.u32()? as usize;
        if joint_name_count > MAX_DNA_JOINTS {
            return Err(DnaError::CountExceedsLimit {
                context: "definition.joint_names",
                count: joint_name_count,
                limit: MAX_DNA_JOINTS,
            });
        }
        let mut joint_names = Vec::with_capacity(joint_name_count);
        for _ in 0..joint_name_count {
            joint_names.push(self.text()?.to_owned());
        }

        let mesh_name_count = self.u32()? as usize;
        if mesh_name_count > MAX_DNA_MESHES {
            return Err(DnaError::CountExceedsLimit {
                context: "definition.mesh_names",
                count: mesh_name_count,
                limit: MAX_DNA_MESHES,
            });
        }
        let mut mesh_names = Vec::with_capacity(mesh_name_count);
        for _ in 0..mesh_name_count {
            mesh_names.push(self.text()?.to_owned());
        }

        let parent_count = self.u32()? as usize;
        if parent_count > MAX_DNA_JOINTS {
            return Err(DnaError::CountExceedsLimit {
                context: "definition.parent_indices",
                count: parent_count,
                limit: MAX_DNA_JOINTS,
            });
        }
        let effective_joints = if header_joint_count > 0 {
            header_joint_count
        } else {
            parent_count
        };
        let mut parent_indices = Vec::with_capacity(parent_count);
        for joint in 0..parent_count {
            let parent = self.i32()?;
            if parent < -1 || parent >= effective_joints as i32 {
                return Err(DnaError::InvalidParentIndex {
                    joint,
                    parent,
                    joint_count: effective_joints,
                });
            }
            parent_indices.push(parent);
        }

        Ok(DnaDefinitionData {
            joint_names,
            mesh_names,
            parent_indices,
            rest_positions_m: Vec::new(),
            rest_rotations: Vec::new(),
        })
    }

    fn parse_behavior_layer(&mut self, joint_count: usize) -> Result<DnaBehaviorData, DnaError> {
        let psd_count = self.u32()? as usize;
        if psd_count > MAX_DNA_PSD_ENTRIES {
            return Err(DnaError::CountExceedsLimit {
                context: "behavior.psd_entries",
                count: psd_count,
                limit: MAX_DNA_PSD_ENTRIES,
            });
        }
        let mut psd_entries = Vec::with_capacity(psd_count);
        for _ in 0..psd_count {
            let psd_row = self.u16()?;
            let raw_col = self.u16()?;
            let weight = self.f32_bounded(-1.0e4, 1.0e4)?;
            psd_entries.push(DnaPsdEntry {
                psd_row,
                raw_col,
                weight,
            });
        }

        let joint_drive_count = self.u32()? as usize;
        if joint_drive_count > MAX_DNA_JOINT_DRIVES {
            return Err(DnaError::CountExceedsLimit {
                context: "behavior.joint_drives",
                count: joint_drive_count,
                limit: MAX_DNA_JOINT_DRIVES,
            });
        }
        let mut joint_drives = Vec::with_capacity(joint_drive_count);
        for _ in 0..joint_drive_count {
            let joint_index = self.u16()?;
            if joint_count > 0 && (joint_index as usize) >= joint_count {
                return Err(DnaError::IndexOutOfBounds {
                    context: "behavior.joint_drive.joint_index",
                    index: joint_index as usize,
                    limit: joint_count,
                });
            }
            let control_channel = self.u16()?;
            let tx_m = self.f32_bounded(-1.0e6, 1.0e6)? * 0.01;
            let ty_m = self.f32_bounded(-1.0e6, 1.0e6)? * 0.01;
            let tz_m = self.f32_bounded(-1.0e6, 1.0e6)? * 0.01;
            let rx = self.f32_bounded(-3.6e4, 3.6e4)?;
            let ry = self.f32_bounded(-3.6e4, 3.6e4)?;
            let rz = self.f32_bounded(-3.6e4, 3.6e4)?;
            let sx = self.f32_bounded(-1.0e4, 1.0e4)?;
            let sy = self.f32_bounded(-1.0e4, 1.0e4)?;
            let sz = self.f32_bounded(-1.0e4, 1.0e4)?;
            joint_drives.push(DnaJointDrive {
                joint_index,
                control_channel,
                translation_m: [tx_m, ty_m, tz_m],
                rotation_deg: [rx, ry, rz],
                scale: [sx, sy, sz],
            });
        }

        let blendshape_count = self.u32()? as usize;
        if blendshape_count > MAX_DNA_JOINTS {
            return Err(DnaError::CountExceedsLimit {
                context: "behavior.blendshape_count",
                count: blendshape_count,
                limit: MAX_DNA_JOINTS,
            });
        }
        let bs_drive_count = self.u32()? as usize;
        if bs_drive_count > MAX_DNA_BLENDSHAPE_DRIVES {
            return Err(DnaError::CountExceedsLimit {
                context: "behavior.blendshape_drives",
                count: bs_drive_count,
                limit: MAX_DNA_BLENDSHAPE_DRIVES,
            });
        }
        let mut blendshape_drives = Vec::with_capacity(bs_drive_count);
        for _ in 0..bs_drive_count {
            let blendshape_index = self.u16()?;
            if blendshape_count > 0 && (blendshape_index as usize) >= blendshape_count {
                return Err(DnaError::IndexOutOfBounds {
                    context: "behavior.blendshape_drive.blendshape_index",
                    index: blendshape_index as usize,
                    limit: blendshape_count,
                });
            }
            let control_channel = self.u16()?;
            let weight = self.f32_bounded(-1.0e4, 1.0e4)?;
            blendshape_drives.push(DnaBlendshapeDrive {
                blendshape_index,
                control_channel,
                weight,
            });
        }

        let wrinkle_count = self.u32()? as usize;
        if wrinkle_count > MAX_DNA_WRINKLE_CURVES {
            return Err(DnaError::CountExceedsLimit {
                context: "behavior.wrinkle_mappings",
                count: wrinkle_count,
                limit: MAX_DNA_WRINKLE_CURVES,
            });
        }
        let mut wrinkle_mappings = Vec::with_capacity(wrinkle_count);
        for _ in 0..wrinkle_count {
            let curve_name = self.text()?.to_owned();
            let wrinkle_map_index = self.u16()?;
            let control_channel = self.u16()?;
            let from_value = self.f32_bounded(-1.0e4, 1.0e4)?;
            let to_value = self.f32_bounded(-1.0e4, 1.0e4)?;
            let slope = self.f32_bounded(-1.0e4, 1.0e4)?;
            let cut = self.f32_bounded(-1.0e4, 1.0e4)?;
            wrinkle_mappings.push(DnaWrinkleCurveMapping {
                curve_name,
                wrinkle_map_index,
                control_channel,
                from_value,
                to_value,
                slope,
                cut,
            });
        }

        Ok(DnaBehaviorData {
            psd_entries,
            joint_drives,
            blendshape_count,
            blendshape_drives,
            wrinkle_mappings,
        })
    }

    fn parse_geometry_layer(&mut self) -> Result<DnaGeometryData, DnaError> {
        let mesh_count = self.u32()? as usize;
        if mesh_count > MAX_DNA_MESHES {
            return Err(DnaError::CountExceedsLimit {
                context: "geometry.mesh_vertex_counts",
                count: mesh_count,
                limit: MAX_DNA_MESHES,
            });
        }
        let mut mesh_vertex_counts = Vec::with_capacity(mesh_count);
        for _ in 0..mesh_count {
            mesh_vertex_counts.push(self.u32()?);
        }

        let delta_count = self.u32()? as usize;
        if delta_count > MAX_DNA_GEOM_DELTAS {
            return Err(DnaError::CountExceedsLimit {
                context: "geometry.blendshape_deltas",
                count: delta_count,
                limit: MAX_DNA_GEOM_DELTAS,
            });
        }
        let mut blendshape_deltas = Vec::with_capacity(delta_count);
        for _ in 0..delta_count {
            let mesh_index = self.u16()?;
            if !mesh_vertex_counts.is_empty() && (mesh_index as usize) >= mesh_vertex_counts.len() {
                return Err(DnaError::IndexOutOfBounds {
                    context: "geometry.delta.mesh_index",
                    index: mesh_index as usize,
                    limit: mesh_vertex_counts.len(),
                });
            }
            let blendshape_index = self.u16()?;
            let vertex_index = self.u32()?;
            if let Some(&vert_limit) = mesh_vertex_counts.get(mesh_index as usize)
                && vertex_index >= vert_limit
            {
                return Err(DnaError::IndexOutOfBounds {
                    context: "geometry.delta.vertex_index",
                    index: vertex_index as usize,
                    limit: vert_limit as usize,
                });
            }
            let dx_m = self.f32_bounded(-1.0e6, 1.0e6)? * 0.01;
            let dy_m = self.f32_bounded(-1.0e6, 1.0e6)? * 0.01;
            let dz_m = self.f32_bounded(-1.0e6, 1.0e6)? * 0.01;
            blendshape_deltas.push(DnaBlendshapeVertexDelta {
                mesh_index,
                blendshape_index,
                vertex_index,
                delta_m: Vec3::new(dx_m, dy_m, dz_m),
            });
        }

        Ok(DnaGeometryData {
            mesh_vertex_counts,
            blendshape_deltas,
        })
    }

    /// Builds a synthetic DNA Gen 2 v5 binary payload for tests and fixtures.
    #[must_use]
    pub fn build_synthetic_test_dna(
        positions_cm: &[Vec3],
        rotations_zyx_deg: &[Vec3],
        parent_indices: &[i32],
    ) -> Vec<u8> {
        let joint_count = positions_cm
            .len()
            .min(rotations_zyx_deg.len())
            .min(parent_indices.len());
        let mut w = DnaWriter::new();
        w.bytes(&DNA_MAGIC)
            .u16(DNA_VERSION_MAJOR)
            .u16(DNA_VERSION_MINOR)
            .u32(2); // 2 summary layers

        // Layer 0: Descriptor, Layer 1: Definition (placed at offset 0 with 0 len as metadata)
        w.u32(DnaLayerKind::Descriptor.to_raw())
            .u32(0)
            .u32(7)
            .u32(DnaLayerKind::Definition.to_raw())
            .u32(7)
            .u32(0);

        w.u32(joint_count as u32);
        for &p in &parent_indices[..joint_count] {
            w.i32(p);
        }
        w.xyz_planar(&positions_cm[..joint_count]);
        w.xyz_planar(&rotations_zyx_deg[..joint_count]);
        w.finish()
    }
}

/// Big-endian DNA Gen 2 v5 binary writer.
#[derive(Clone, Debug, Default)]
pub struct DnaWriter {
    buf: Vec<u8>,
}

impl DnaWriter {
    /// Creates an empty [`DnaWriter`].
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Appends raw bytes to the stream.
    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(data);
        self
    }

    /// Writes a big-endian `u16`.
    pub fn u16(&mut self, value: u16) -> &mut Self {
        self.buf.extend_from_slice(&value.to_be_bytes());
        self
    }

    /// Writes a big-endian `u32`.
    pub fn u32(&mut self, value: u32) -> &mut Self {
        self.buf.extend_from_slice(&value.to_be_bytes());
        self
    }

    /// Writes a big-endian `i32`.
    pub fn i32(&mut self, value: i32) -> &mut Self {
        self.buf.extend_from_slice(&value.to_be_bytes());
        self
    }

    /// Writes a big-endian `f32`.
    pub fn f32(&mut self, value: f32) -> &mut Self {
        self.buf.extend_from_slice(&value.to_be_bytes());
        self
    }

    /// Writes a length-prefixed (`u32` big-endian) UTF-8 string.
    pub fn text(&mut self, value: &str) -> &mut Self {
        let raw = value.as_bytes();
        self.u32(raw.len() as u32);
        self.buf.extend_from_slice(raw);
        self
    }

    /// Writes `Vec3` slices in DNA planar SoA layout (`[x0..xn, y0..yn, z0..zn]`).
    pub fn xyz_planar(&mut self, vectors: &[Vec3]) -> &mut Self {
        self.buf.reserve(vectors.len() * 12);
        for v in vectors {
            self.f32(v.x);
        }
        for v in vectors {
            self.f32(v.y);
        }
        for v in vectors {
            self.f32(v.z);
        }
        self
    }

    /// Consumes the writer and returns the encoded big-endian byte buffer.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        self.buf
    }

    fn patch_u32(&mut self, offset: usize, value: u32) {
        self.buf[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
    }

    /// Encodes a synthetic full-layer DNA Gen 2 v5 binary stream (Descriptor,
    /// Definition, Behavior, and Geometry layers) using Foreplay transforms in
    /// `definition`.
    #[must_use]
    pub fn write_synthetic_full_dna(
        definition: &DnaDefinitionData,
        behavior: &DnaBehaviorData,
        geometry: &DnaGeometryData,
    ) -> Vec<u8> {
        let joint_count = definition
            .parent_indices
            .len()
            .max(definition.joint_names.len())
            .max(definition.rest_positions_m.len())
            .max(definition.rest_rotations.len());

        let mut positions_cm = Vec::with_capacity(joint_count);
        let mut rotations_zyx_deg = Vec::with_capacity(joint_count);
        for i in 0..joint_count {
            let pos_m = definition
                .rest_positions_m
                .get(i)
                .copied()
                .unwrap_or(Vec3::ZERO);
            let rot = definition
                .rest_rotations
                .get(i)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let (pos_cm, euler_deg) = foreplay_to_dna_pose(pos_m, rot);
            positions_cm.push(pos_cm);
            rotations_zyx_deg.push(euler_deg);
        }

        Self::write_synthetic_full_dna_with_cm_poses(
            &positions_cm,
            &rotations_zyx_deg,
            definition,
            behavior,
            geometry,
        )
    }

    /// Encodes a synthetic full-layer DNA Gen 2 v5 binary stream using explicit
    /// DNA-space `(positions_cm, rotations_zyx_deg)` rest poses.
    #[must_use]
    pub fn write_synthetic_full_dna_with_cm_poses(
        positions_cm: &[Vec3],
        rotations_zyx_deg: &[Vec3],
        definition: &DnaDefinitionData,
        behavior: &DnaBehaviorData,
        geometry: &DnaGeometryData,
    ) -> Vec<u8> {
        let joint_count = definition
            .parent_indices
            .len()
            .max(definition.joint_names.len())
            .max(positions_cm.len())
            .max(rotations_zyx_deg.len());

        let mut parents = Vec::with_capacity(joint_count);
        let mut pos_buf = Vec::with_capacity(joint_count);
        let mut rot_buf = Vec::with_capacity(joint_count);
        for i in 0..joint_count {
            parents.push(definition.parent_indices.get(i).copied().unwrap_or(-1));
            pos_buf.push(positions_cm.get(i).copied().unwrap_or(Vec3::ZERO));
            rot_buf.push(rotations_zyx_deg.get(i).copied().unwrap_or(Vec3::ZERO));
        }

        let mut w = Self::new();
        w.bytes(&DNA_MAGIC)
            .u16(DNA_VERSION_MAJOR)
            .u16(DNA_VERSION_MINOR)
            .u32(4);

        let dir_start = w.buf.len();
        let layer_kinds = [
            DnaLayerKind::Descriptor,
            DnaLayerKind::Definition,
            DnaLayerKind::Behavior,
            DnaLayerKind::Geometry,
        ];
        for kind in layer_kinds {
            w.u32(kind.to_raw()).u32(0).u32(0);
        }

        w.u32(joint_count as u32);
        for &p in &parents {
            w.i32(p);
        }
        w.xyz_planar(&pos_buf);
        w.xyz_planar(&rot_buf);

        // Layer 0: Descriptor
        let desc_off = w.buf.len();
        w.text("ForeplayPersonaDNA25")
            .u32(DnaCoordinateSpace::DnaParentCmZyxDeg as u32);
        let desc_len = w.buf.len() - desc_off;

        // Layer 1: Definition
        let def_off = w.buf.len();
        w.u32(definition.joint_names.len() as u32);
        for name in &definition.joint_names {
            w.text(name);
        }
        w.u32(definition.mesh_names.len() as u32);
        for name in &definition.mesh_names {
            w.text(name);
        }
        w.u32(parents.len() as u32);
        for &p in &parents {
            w.i32(p);
        }
        let def_len = w.buf.len() - def_off;

        // Layer 2: Behavior
        let behv_off = w.buf.len();
        w.u32(behavior.psd_entries.len() as u32);
        for entry in &behavior.psd_entries {
            w.u16(entry.psd_row).u16(entry.raw_col).f32(entry.weight);
        }
        w.u32(behavior.joint_drives.len() as u32);
        for drive in &behavior.joint_drives {
            w.u16(drive.joint_index)
                .u16(drive.control_channel)
                .f32(drive.translation_m[0] * 100.0)
                .f32(drive.translation_m[1] * 100.0)
                .f32(drive.translation_m[2] * 100.0)
                .f32(drive.rotation_deg[0])
                .f32(drive.rotation_deg[1])
                .f32(drive.rotation_deg[2])
                .f32(drive.scale[0])
                .f32(drive.scale[1])
                .f32(drive.scale[2]);
        }
        let effective_bs_count = behavior.blendshape_count.max(
            behavior
                .blendshape_drives
                .iter()
                .map(|d| d.blendshape_index as usize + 1)
                .max()
                .unwrap_or(0),
        );
        w.u32(effective_bs_count as u32);
        w.u32(behavior.blendshape_drives.len() as u32);
        for drive in &behavior.blendshape_drives {
            w.u16(drive.blendshape_index)
                .u16(drive.control_channel)
                .f32(drive.weight);
        }
        w.u32(behavior.wrinkle_mappings.len() as u32);
        for mapping in &behavior.wrinkle_mappings {
            w.text(&mapping.curve_name)
                .u16(mapping.wrinkle_map_index)
                .u16(mapping.control_channel)
                .f32(mapping.from_value)
                .f32(mapping.to_value)
                .f32(mapping.slope)
                .f32(mapping.cut);
        }
        let behv_len = w.buf.len() - behv_off;

        // Layer 3: Geometry
        let geom_off = w.buf.len();
        w.u32(geometry.mesh_vertex_counts.len() as u32);
        for &vc in &geometry.mesh_vertex_counts {
            w.u32(vc);
        }
        w.u32(geometry.blendshape_deltas.len() as u32);
        for delta in &geometry.blendshape_deltas {
            w.u16(delta.mesh_index)
                .u16(delta.blendshape_index)
                .u32(delta.vertex_index)
                .f32(delta.delta_m.x * 100.0)
                .f32(delta.delta_m.y * 100.0)
                .f32(delta.delta_m.z * 100.0);
        }
        let geom_len = w.buf.len() - geom_off;

        let ranges = [
            (desc_off, desc_len),
            (def_off, def_len),
            (behv_off, behv_len),
            (geom_off, geom_len),
        ];
        for (idx, (off, len)) in ranges.into_iter().enumerate() {
            let entry_base = dir_start + idx * 12;
            w.patch_u32(entry_base + 4, off as u32);
            w.patch_u32(entry_base + 8, len as u32);
        }

        w.finish()
    }
}

/// Converts a DNA pose `(pos_cm, euler_zyx_deg)` into Foreplay `(pos_m, quat)`.
///
/// `euler_zyx_deg` stores `(x_deg, y_deg, z_deg)` applied in intrinsic ZYX order
/// (`Rz(z) * Ry(y) * Rx(x)`).
#[must_use]
pub fn dna_to_foreplay_pose(pos_cm: Vec3, euler_zyx_deg: Vec3) -> (Vec3, Quat) {
    let pos_m = pos_cm * 0.01;
    let rot = Quat::from_euler(
        EulerRot::ZYX,
        euler_zyx_deg.z.to_radians(),
        euler_zyx_deg.y.to_radians(),
        euler_zyx_deg.x.to_radians(),
    )
    .normalize();
    (pos_m, rot)
}

/// Converts a Foreplay pose `(pos_m, rot)` into DNA `(pos_cm, euler_zyx_deg)`
/// using gimbal-safe `atan2` ZYX Euler decomposition.
#[must_use]
pub fn foreplay_to_dna_pose(pos_m: Vec3, rot: Quat) -> (Vec3, Vec3) {
    let pos_cm = pos_m * 100.0;
    let q = rot.normalize();

    let sinp = 2.0 * (q.w * q.y - q.z * q.x);
    let (rx, ry, rz) = if sinp.abs() >= 1.0 - 1.0e-6 {
        let pitch = std::f32::consts::FRAC_PI_2.copysign(sinp);
        let yaw = 2.0 * q.z.atan2(q.w);
        (0.0, pitch, yaw)
    } else {
        let roll = (2.0 * (q.w * q.x + q.y * q.z)).atan2(1.0 - 2.0 * (q.x * q.x + q.y * q.y));
        let pitch = sinp.clamp(-1.0, 1.0).asin();
        let yaw = (2.0 * (q.w * q.z + q.x * q.y)).atan2(1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        (roll, pitch, yaw)
    };

    (
        pos_cm,
        Vec3::new(rx.to_degrees(), ry.to_degrees(), rz.to_degrees()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_reader_roundtrip_primitives_and_planar() {
        let pts = vec![
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(-4.5, 5.25, 6.75),
            Vec3::new(0.0, -10.0, 12.5),
        ];
        let mut w = DnaWriter::new();
        w.u16(0x1234)
            .u32(0xDEAD_BEEF)
            .f32(42.5)
            .text("SKM_Persona")
            .xyz_planar(&pts);
        let bytes = w.finish();

        let mut r = DnaReader::new(&bytes);
        assert_eq!(r.u16().unwrap(), 0x1234);
        assert_eq!(r.u32().unwrap(), 0xDEAD_BEEF);
        assert!((r.f32_bounded(0.0, 100.0).unwrap() - 42.5).abs() < 1e-6);
        assert_eq!(r.text().unwrap(), "SKM_Persona");
        assert_eq!(r.xyz_planar(3).unwrap(), pts);
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn synthetic_dna_header_and_transforms_roundtrip() {
        let positions_cm = vec![
            Vec3::new(0.0, 150.0, 0.0),
            Vec3::new(2.5, 10.0, -1.5),
            Vec3::new(0.0, 8.0, 3.0),
        ];
        let rotations_deg = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(15.0, -25.0, 40.0),
            Vec3::new(-10.0, 90.0, 30.0),
        ];
        let parents = vec![-1, 0, 1];

        let bytes = DnaReader::build_synthetic_test_dna(&positions_cm, &rotations_deg, &parents);
        let mut reader = DnaReader::new(&bytes);
        let parsed = reader.parse_header_and_transforms().unwrap();

        assert_eq!(parsed.version_major, DNA_VERSION_MAJOR);
        assert_eq!(parsed.version_minor, DNA_VERSION_MINOR);
        assert_eq!(parsed.joint_count, 3);
        assert_eq!(parsed.parent_indices, parents);
        assert_eq!(parsed.layers.len(), 2);
        assert_eq!(parsed.layers[0].kind, DnaLayerKind::Descriptor);
        assert_eq!(parsed.layers[1].kind, DnaLayerKind::Definition);

        for i in 0..3 {
            let (expected_m, expected_q) = dna_to_foreplay_pose(positions_cm[i], rotations_deg[i]);
            assert!((parsed.rest_positions_m[i] - expected_m).length() < 1e-6);
            assert!(parsed.rest_rotations[i].dot(expected_q).abs() > 1.0 - 1e-6);
        }
    }

    #[test]
    fn pose_conversion_roundtrip_including_gimbal_lock() {
        let cases = [
            (Vec3::new(12.5, -40.0, 3.25), Vec3::new(18.0, -32.0, 67.0)),
            (Vec3::new(0.0, 100.0, 0.0), Vec3::new(0.0, 90.0, 42.0)),
            (Vec3::new(-5.0, 20.0, 1.0), Vec3::new(0.0, -90.0, -75.0)),
            (Vec3::ZERO, Vec3::new(-120.0, 45.0, 135.0)),
        ];

        for (pos_cm, euler_deg) in cases {
            let (pos_m, q1) = dna_to_foreplay_pose(pos_cm, euler_deg);
            let (rt_cm, rt_deg) = foreplay_to_dna_pose(pos_m, q1);
            let (rt_m, q2) = dna_to_foreplay_pose(rt_cm, rt_deg);

            assert!((rt_cm - pos_cm).length() < 1e-3);
            assert!((rt_m - pos_m).length() < 1e-5);
            assert!(
                q1.dot(q2).abs() > 1.0 - 1.0e-5,
                "quaternion mismatch for {euler_deg:?}: q1={q1:?}, q2={q2:?}, rt_deg={rt_deg:?}"
            );
        }
    }

    #[test]
    fn reader_rejects_bounds_and_corrupt_streams() {
        // Truncated stream
        let mut r = DnaReader::new(&[0x00]);
        assert!(matches!(r.u16(), Err(DnaError::UnexpectedEof { .. })));

        // Out-of-bounds f32
        let mut w = DnaWriter::new();
        w.f32(150.0).f32(f32::NAN);
        let bytes = w.finish();
        let mut r = DnaReader::new(&bytes);
        assert!(matches!(
            r.f32_bounded(-100.0, 100.0),
            Err(DnaError::FloatOutOfBounds { .. })
        ));
        assert!(matches!(
            r.f32_bounded(-100.0, 100.0),
            Err(DnaError::NonFiniteFloat { .. })
        ));

        // Bad magic
        let mut r = DnaReader::new(b"BAD\x00\x02\x00\x05");
        assert!(matches!(
            r.parse_header_and_transforms(),
            Err(DnaError::InvalidMagic { .. })
        ));

        // Invalid parent index
        let bad_dna = DnaReader::build_synthetic_test_dna(&[Vec3::ZERO], &[Vec3::ZERO], &[5]);
        let mut r = DnaReader::new(&bad_dna);
        assert!(matches!(
            r.parse_header_and_transforms(),
            Err(DnaError::InvalidParentIndex { .. })
        ));
    }

    #[test]
    fn full_layers_roundtrip_definition_behavior_and_geometry() {
        let def = DnaDefinitionData {
            joint_names: vec![
                "FACIAL_C_Skull".into(),
                "FACIAL_C_Jaw".into(),
                "FACIAL_L_LipCorner".into(),
            ],
            mesh_names: vec!["head_lod0_mesh".into(), "teeth_lod0_mesh".into()],
            parent_indices: vec![-1, 0, 0],
            rest_positions_m: vec![
                Vec3::new(0.0, 1.65, 0.0),
                Vec3::new(0.0, -0.05, 0.04),
                Vec3::new(0.03, -0.04, 0.08),
            ],
            rest_rotations: vec![
                Quat::IDENTITY,
                Quat::from_euler(EulerRot::ZYX, 0.2, -0.1, 0.15).normalize(),
                Quat::from_euler(EulerRot::ZYX, -0.3, 0.1, 0.05).normalize(),
            ],
        };

        let behv = DnaBehaviorData {
            psd_entries: vec![
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 17,
                    weight: 1.0,
                },
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 23,
                    weight: 1.25,
                },
            ],
            joint_drives: vec![
                DnaJointDrive {
                    joint_index: 1,
                    control_channel: 17,
                    translation_m: [0.0, -0.025, 0.005],
                    rotation_deg: [18.0, 0.0, 0.0],
                    scale: [0.0, 0.0, 0.0],
                },
                DnaJointDrive {
                    joint_index: 2,
                    control_channel: 263,
                    translation_m: [0.012, 0.008, -0.003],
                    rotation_deg: [0.0, 4.0, -6.0],
                    scale: [0.0, 0.0, 0.0],
                },
            ],
            blendshape_count: 2,
            blendshape_drives: vec![
                DnaBlendshapeDrive {
                    blendshape_index: 0,
                    control_channel: 17,
                    weight: 1.0,
                },
                DnaBlendshapeDrive {
                    blendshape_index: 1,
                    control_channel: 263,
                    weight: 0.75,
                },
            ],
            wrinkle_mappings: vec![DnaWrinkleCurveMapping {
                curve_name: "wrinkle_forehead".into(),
                wrinkle_map_index: 0,
                control_channel: 43,
                from_value: 0.1,
                to_value: 1.0,
                slope: 1.1,
                cut: -0.1,
            }],
        };

        let geom = DnaGeometryData {
            mesh_vertex_counts: vec![24_000, 3_200],
            blendshape_deltas: vec![
                DnaBlendshapeVertexDelta {
                    mesh_index: 0,
                    blendshape_index: 0,
                    vertex_index: 1200,
                    delta_m: Vec3::new(0.004, -0.012, 0.002),
                },
                DnaBlendshapeVertexDelta {
                    mesh_index: 1,
                    blendshape_index: 1,
                    vertex_index: 42,
                    delta_m: Vec3::new(0.0, -0.005, 0.001),
                },
            ],
        };

        let bytes = DnaWriter::write_synthetic_full_dna(&def, &behv, &geom);
        let mut reader = DnaReader::new(&bytes);
        let (parsed, def2, behv2, geom2) = reader.parse_full_layers().unwrap();

        assert_eq!(parsed.joint_count, 3);
        assert_eq!(parsed.layers.len(), 4);
        assert_eq!(def2.joint_names, def.joint_names);
        assert_eq!(def2.mesh_names, def.mesh_names);
        assert_eq!(def2.parent_indices, def.parent_indices);

        for i in 0..3 {
            assert!((def2.rest_positions_m[i] - def.rest_positions_m[i]).length() < 1e-5);
            assert!(def2.rest_rotations[i].dot(def.rest_rotations[i]).abs() > 1.0 - 1e-5);
        }

        assert_eq!(behv2.psd_entries, behv.psd_entries);
        assert_eq!(behv2.blendshape_count, 2);
        assert_eq!(behv2.blendshape_drives, behv.blendshape_drives);
        assert_eq!(behv2.wrinkle_mappings, behv.wrinkle_mappings);
        assert_eq!(behv2.joint_drives.len(), behv.joint_drives.len());
        for (a, b) in behv2.joint_drives.iter().zip(behv.joint_drives.iter()) {
            assert_eq!(a.joint_index, b.joint_index);
            assert_eq!(a.control_channel, b.control_channel);
            for k in 0..3 {
                assert!((a.translation_m[k] - b.translation_m[k]).abs() < 1e-5);
                assert!((a.rotation_deg[k] - b.rotation_deg[k]).abs() < 1e-5);
                assert!((a.scale[k] - b.scale[k]).abs() < 1e-5);
            }
        }

        assert_eq!(geom2.mesh_vertex_counts, geom.mesh_vertex_counts);
        assert_eq!(geom2.blendshape_deltas.len(), geom.blendshape_deltas.len());
        for (a, b) in geom2
            .blendshape_deltas
            .iter()
            .zip(geom.blendshape_deltas.iter())
        {
            assert_eq!(a.mesh_index, b.mesh_index);
            assert_eq!(a.blendshape_index, b.blendshape_index);
            assert_eq!(a.vertex_index, b.vertex_index);
            assert!((a.delta_m - b.delta_m).length() < 1e-5);
        }

        let mut raw = [0.0_f32; DNA_RAW_EXPRESSION_COUNT];
        raw[43] = 0.6;
        let wrinkles = behv2.evaluate_wrinkle_curves(&raw, &[]);
        assert_eq!(wrinkles.len(), 1);
        assert!((wrinkles[0] - 0.56).abs() < 1e-5);
    }

    #[test]
    fn parse_full_layers_rejects_out_of_bounds_layer_indices() {
        let def = DnaDefinitionData {
            joint_names: vec!["root".into()],
            mesh_names: vec!["head".into()],
            parent_indices: vec![-1],
            rest_positions_m: vec![Vec3::ZERO],
            rest_rotations: vec![Quat::IDENTITY],
        };
        let bad_geom = DnaGeometryData {
            mesh_vertex_counts: vec![10],
            blendshape_deltas: vec![DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 0,
                vertex_index: 10, // out of bounds for vertex_count=10
                delta_m: Vec3::X,
            }],
        };
        let bytes =
            DnaWriter::write_synthetic_full_dna(&def, &DnaBehaviorData::default(), &bad_geom);
        let mut reader = DnaReader::new(&bytes);
        assert!(matches!(
            reader.parse_full_layers(),
            Err(DnaError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn detects_big_and_ue58_little_endian_dna_nul_headers() {
        let be_header = [b'D', b'N', b'A', 0x00, 0x00, 0x02, 0x00, 0x05];
        assert_eq!(
            detect_dna_header(&be_header),
            Some((2, 5, DnaEndianness::Big))
        );

        let le_header = [b'D', b'N', b'A', 0x00, 0x02, 0x00, 0x05, 0x00];
        assert_eq!(
            detect_dna_header(&le_header),
            Some((2, 5, DnaEndianness::Little))
        );

        // Reject truncated, wrong-magic, and invalid-version headers.
        assert_eq!(detect_dna_header(b"DNA\0\x02\x00"), None);
        assert_eq!(detect_dna_header(b"BAD\0\x02\x00\x05\x00"), None);
        assert_eq!(detect_dna_header(b"DNA\0\xff\xff\xff\xff"), None);

        // Verify DnaReader auto-detects and parses a full UE 5.8 little-endian `DNA\0` stream.
        let mut le_stream = Vec::new();
        le_stream.extend_from_slice(&le_header);
        le_stream.extend_from_slice(&1_u32.to_le_bytes()); // layer_count = 1
        le_stream.extend_from_slice(&DnaLayerKind::Descriptor.to_raw().to_le_bytes());
        le_stream.extend_from_slice(&0_u32.to_le_bytes()); // offset = 0
        le_stream.extend_from_slice(&8_u32.to_le_bytes()); // byte_len = 8
        le_stream.extend_from_slice(&1_u32.to_le_bytes()); // joint_count = 1
        le_stream.extend_from_slice(&(-1_i32).to_le_bytes()); // root parent
        // Planar position (0, 150, 0 cm) and rotation (0, 0, 0 deg) in little-endian f32.
        for v in [0.0_f32, 150.0, 0.0, 0.0, 0.0, 0.0] {
            le_stream.extend_from_slice(&v.to_le_bytes());
        }

        let mut reader = DnaReader::new(&le_stream);
        assert_eq!(reader.endianness(), DnaEndianness::Big);
        let parsed = reader
            .parse_header_and_transforms()
            .expect("UE 5.8 little-endian DNA\\0 stream should parse");
        assert_eq!(reader.endianness(), DnaEndianness::Little);
        assert_eq!(parsed.version_major, 2);
        assert_eq!(parsed.version_minor, 5);
        assert_eq!(parsed.joint_count, 1);
        assert_eq!(parsed.parent_indices, vec![-1]);
        assert!((parsed.rest_positions_m[0] - Vec3::new(0.0, 1.5, 0.0)).length() < 1e-6);

        // Verify DnaReader also parses 4-byte `DNA\0` big-endian streams.
        let mut be_stream = Vec::new();
        be_stream.extend_from_slice(&be_header);
        be_stream.extend_from_slice(&1_u32.to_be_bytes());
        be_stream.extend_from_slice(&DnaLayerKind::Descriptor.to_raw().to_be_bytes());
        be_stream.extend_from_slice(&0_u32.to_be_bytes());
        be_stream.extend_from_slice(&8_u32.to_be_bytes());
        be_stream.extend_from_slice(&1_u32.to_be_bytes());
        be_stream.extend_from_slice(&(-1_i32).to_be_bytes());
        for v in [0.0_f32, 120.0, 0.0, 0.0, 0.0, 0.0] {
            be_stream.extend_from_slice(&v.to_be_bytes());
        }

        let mut be_reader = DnaReader::new(&be_stream);
        let be_parsed = be_reader
            .parse_header_and_transforms()
            .expect("4-byte big-endian DNA\\0 stream should parse");
        assert_eq!(be_reader.endianness(), DnaEndianness::Big);
        assert_eq!(be_parsed.joint_count, 1);
        assert!((be_parsed.rest_positions_m[0] - Vec3::new(0.0, 1.2, 0.0)).length() < 1e-6);
    }
}
