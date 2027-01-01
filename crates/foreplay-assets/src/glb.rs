//! Binary glTF 2.0 (`.glb`) and JSON (`.gltf`) Runtime Rigged Asset Loader (`MPL-2.0`).
//!
//! Parses self-contained `.glb` containers and `.gltf` documents with embedded
//! `data:` base64 buffers, extracting:
//! - Mesh primitives (`positions`, `normals`, `uvs`, `tangents`, `indices`, `JOINTS_0`, `WEIGHTS_0`)
//! - PBR Metallic-Roughness materials
//! - Node hierarchy TRS transforms (plus cycle-safe world transform evaluation)
//! - Skin joint indices and inverse-bind matrices
//! - Keyframed animation clips (`Translation`, `Rotation`, `Scale`, `MorphWeights`)
//! - Conversion to canonical [`foreplay_ir::IrScene`]

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use thiserror::Error;

/// Errors returned by [`load_glb_or_gltf_bytes`].
#[derive(Debug, Error)]
pub enum GlbLoadError {
    /// Underlying `gltf` crate parse or validation failure.
    #[error("glTF parse error: {0}")]
    Gltf(#[from] gltf::Error),
    /// Malformed binary `.glb` header or chunk framing.
    #[error("invalid GLB container framing: {0}")]
    InvalidGlbFraming(String),
    /// Accessor metadata violates glTF 2.0 bounds/types required by `gltf` readers.
    #[error("invalid glTF accessor metadata: {0}")]
    InvalidAccessor(String),
    /// A glTF buffer references the GLB binary chunk, but no BIN chunk is present.
    #[error("missing GLB binary chunk referenced by buffer {0}")]
    MissingBinaryChunk(usize),
    /// An embedded `data:` buffer URI could not be decoded.
    #[error("invalid embedded data URI in buffer {buffer_index}: {reason}")]
    InvalidEmbeddedBuffer { buffer_index: usize, reason: String },
    /// An external `.bin` file URI was encountered in a memory-only loader.
    #[error(
        "unsupported external buffer URI `{0}` (only GLB BIN chunks and embedded data URIs are supported)"
    )]
    UnsupportedExternalBuffer(String),
    /// Actual buffer payload is shorter than declared `byteLength`.
    #[error("buffer {buffer_index} truncated: declared {expected} bytes, got {actual}")]
    TruncatedBuffer {
        buffer_index: usize,
        expected: usize,
        actual: usize,
    },
}

/// Topology primitive mode for a glTF mesh primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlbPrimitiveMode {
    Points,
    Lines,
    LineLoop,
    LineStrip,
    Triangles,
    TriangleStrip,
    TriangleFan,
}

impl From<gltf::mesh::Mode> for GlbPrimitiveMode {
    fn from(mode: gltf::mesh::Mode) -> Self {
        match mode {
            gltf::mesh::Mode::Points => Self::Points,
            gltf::mesh::Mode::Lines => Self::Lines,
            gltf::mesh::Mode::LineLoop => Self::LineLoop,
            gltf::mesh::Mode::LineStrip => Self::LineStrip,
            gltf::mesh::Mode::Triangles => Self::Triangles,
            gltf::mesh::Mode::TriangleStrip => Self::TriangleStrip,
            gltf::mesh::Mode::TriangleFan => Self::TriangleFan,
        }
    }
}

/// Alpha blending mode on a glTF PBR material.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GlbAlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Extracted PBR Metallic-Roughness material properties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbMaterial {
    pub name: Option<String>,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_factor: [f32; 3],
    pub alpha_mode: GlbAlphaMode,
    pub double_sided: bool,
    pub unlit: bool,
}

/// Vertex attributes and optional index buffer for one glTF primitive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbPrimitive {
    pub material_index: Option<usize>,
    pub mode: GlbPrimitiveMode,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    pub joints_0: Vec<[u16; 4]>,
    pub weights_0: Vec<[f32; 4]>,
    pub indices: Option<Vec<u32>>,
}

/// Extracted glTF mesh containing one or more primitives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbMesh {
    pub name: Option<String>,
    pub primitives: Vec<GlbPrimitive>,
}

/// Node in a glTF scene hierarchy with local TRS transform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbNode {
    pub index: usize,
    pub name: Option<String>,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub translation: [f32; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub mesh_index: Option<usize>,
    pub skin_index: Option<usize>,
    pub camera_index: Option<usize>,
}

impl GlbNode {
    /// Constructs the local `Mat4` transform from `scale`, `rotation`, and `translation`.
    #[must_use]
    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            Quat::from_array(self.rotation).normalize(),
            Vec3::from_array(self.translation),
        )
    }
}

/// Scene descriptor listing root node indices.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlbScene {
    pub name: Option<String>,
    pub root_nodes: Vec<usize>,
}

/// Skinning skeleton mapping glTF joint node indices to inverse-bind matrices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbSkin {
    pub name: Option<String>,
    pub skeleton_root: Option<usize>,
    pub joints: Vec<usize>,
    /// Column-major 4x4 inverse-bind matrices (`[[f32; 4]; 4]`).
    pub inverse_bind_matrices: Vec<[[f32; 4]; 4]>,
}

impl GlbSkin {
    /// Converts stored inverse-bind matrices to `bevy_math::Mat4`.
    ///
    /// Per the glTF 2.0 spec, if `inverseBindMatrices` is omitted, each joint
    /// defaults to `Mat4::IDENTITY`.
    #[must_use]
    pub fn inverse_bind_mat4s(&self) -> Vec<Mat4> {
        if self.inverse_bind_matrices.is_empty() {
            return vec![Mat4::IDENTITY; self.joints.len()];
        }
        self.inverse_bind_matrices
            .iter()
            .map(Mat4::from_cols_array_2d)
            .collect()
    }
}

/// Target node transform/morph property driven by an animation track.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlbAnimationProperty {
    Translation,
    Rotation,
    Scale,
    MorphWeights,
}

/// Keyframe interpolation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlbInterpolation {
    Linear,
    Step,
    CubicSpline,
}

/// Sampled keyframe values for one animation channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GlbTrackValues {
    Translations(Vec<[f32; 3]>),
    /// Quaternions `[x, y, z, w]`.
    Rotations(Vec<[f32; 4]>),
    Scales(Vec<[f32; 3]>),
    MorphWeights(Vec<f32>),
}

/// Single keyframed animation channel targeting one node property.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbAnimationTrack {
    pub target_node: usize,
    pub property: GlbAnimationProperty,
    pub interpolation: GlbInterpolation,
    pub timestamps: Vec<f32>,
    pub values: GlbTrackValues,
}

/// Extracted keyframed animation clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbAnimationClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<GlbAnimationTrack>,
}

/// Complete parsed runtime asset loaded from `.glb` or embedded `.gltf` bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadedGlbAsset {
    pub default_scene: Option<usize>,
    pub scenes: Vec<GlbScene>,
    pub nodes: Vec<GlbNode>,
    pub meshes: Vec<GlbMesh>,
    pub materials: Vec<GlbMaterial>,
    pub skins: Vec<GlbSkin>,
    pub animations: Vec<GlbAnimationClip>,
}

impl LoadedGlbAsset {
    /// Computes world-space `Mat4` transforms for every node in [`Self::nodes`].
    ///
    /// Safe against arbitrary node ordering and malformed parent cycles.
    #[must_use]
    pub fn compute_node_world_matrices(&self) -> Vec<Mat4> {
        let mut cache: Vec<Option<Mat4>> = vec![None; self.nodes.len()];
        let mut visiting = vec![false; self.nodes.len()];

        for idx in 0..self.nodes.len() {
            resolve_world_matrix(&self.nodes, idx, &mut cache, &mut visiting);
        }

        cache
            .into_iter()
            .map(|m| m.unwrap_or(Mat4::IDENTITY))
            .collect()
    }

    /// Converts the parsed glTF hierarchy into a canonical [`foreplay_ir::IrScene`].
    #[must_use]
    pub fn to_ir_scene(&self, scene_name_override: Option<&str>) -> IrScene {
        let scene_name = scene_name_override
            .map(ToOwned::to_owned)
            .or_else(|| {
                self.default_scene
                    .and_then(|idx| self.scenes.get(idx))
                    .and_then(|s| s.name.clone())
            })
            .unwrap_or_else(|| "LoadedGlbAsset".to_owned());

        let mut ir_scene = IrScene::new(scene_name.clone());
        let root_id = NodeId {
            index: 1,
            generation: NonZeroU32::MIN,
        };
        ir_scene.nodes.insert(
            root_id,
            IrNode {
                id: root_id,
                name: scene_name,
                class_name: "Node3D".to_owned(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec!["gltf_root".to_owned()],
            },
        );

        let mut node_ids: Vec<NodeId> = Vec::with_capacity(self.nodes.len());
        let mut next_id: u32 = 2;
        for _ in &self.nodes {
            node_ids.push(NodeId {
                index: next_id,
                generation: NonZeroU32::MIN,
            });
            next_id += 1;
        }

        let mut skin_roots: BTreeMap<usize, usize> = BTreeMap::new();
        for (skin_idx, skin) in self.skins.iter().enumerate() {
            if let Some(skel) = skin.skeleton_root {
                skin_roots.insert(skel, skin_idx);
            } else if let Some(&first_joint) = skin.joints.first() {
                skin_roots.insert(first_joint, skin_idx);
            }
        }

        for (idx, node) in self.nodes.iter().enumerate() {
            let node_id = node_ids[idx];
            let parent = node
                .parent
                .and_then(|p| node_ids.get(p).copied())
                .or(Some(root_id));
            let name = node
                .name
                .clone()
                .unwrap_or_else(|| format!("Node_{}", node.index));

            let mut properties = BTreeMap::new();
            properties.insert("position".to_owned(), IrValue::Vec3(node.translation));
            properties.insert("rotation".to_owned(), IrValue::Quat(node.rotation));
            properties.insert("scale".to_owned(), IrValue::Vec3(node.scale));

            let class_name = if let Some(mesh_idx) = node.mesh_index {
                if let Some(mesh) = self.meshes.get(mesh_idx) {
                    let mesh_name = mesh.name.as_deref().unwrap_or("UnnamedMesh");
                    properties.insert(
                        "mesh_name".to_owned(),
                        IrValue::String(mesh_name.to_owned()),
                    );
                    properties.insert(
                        "primitive_count".to_owned(),
                        IrValue::I64(mesh.primitives.len() as i64),
                    );
                }
                if let Some(skin_idx) = node.skin_index {
                    properties.insert("skin_index".to_owned(), IrValue::I64(skin_idx as i64));
                    if let Some(skin) = self.skins.get(skin_idx) {
                        let skel_name = skin.name.as_deref().unwrap_or("UnnamedSkin");
                        properties.insert(
                            "skin_name".to_owned(),
                            IrValue::String(skel_name.to_owned()),
                        );
                    }
                }
                "MeshInstance3D"
            } else if let Some(&skin_idx) = skin_roots.get(&idx) {
                if let Some(skin) = self.skins.get(skin_idx) {
                    properties.insert(
                        "bone_count".to_owned(),
                        IrValue::I64(skin.joints.len() as i64),
                    );
                    let joints = skin
                        .joints
                        .iter()
                        .map(|&j| IrValue::I64(j as i64))
                        .collect();
                    properties.insert("joints".to_owned(), IrValue::Array(joints));
                }
                "Skeleton3D"
            } else if node.camera_index.is_some() {
                "Camera3D"
            } else {
                "Node3D"
            };

            ir_scene.nodes.insert(
                node_id,
                IrNode {
                    id: node_id,
                    name,
                    class_name: class_name.to_owned(),
                    parent,
                    instance_scene: None,
                    properties,
                    groups: Vec::new(),
                },
            );
        }

        if !self.animations.is_empty() {
            let anim_id = NodeId {
                index: next_id,
                generation: NonZeroU32::MIN,
            };
            let mut props = BTreeMap::new();
            props.insert(
                "animation_count".to_owned(),
                IrValue::I64(self.animations.len() as i64),
            );
            let names = self
                .animations
                .iter()
                .map(|a| IrValue::String(a.name.clone()))
                .collect();
            props.insert("animations".to_owned(), IrValue::Array(names));
            if let Some(first) = self.animations.first() {
                props.insert(
                    "current_animation".to_owned(),
                    IrValue::String(first.name.clone()),
                );
            }
            ir_scene.nodes.insert(
                anim_id,
                IrNode {
                    id: anim_id,
                    name: "AnimationPlayer".to_owned(),
                    class_name: "AnimationPlayer".to_owned(),
                    parent: Some(root_id),
                    instance_scene: None,
                    properties: props,
                    groups: vec!["animation_controller".to_owned()],
                },
            );
        }

        ir_scene
    }
}

fn resolve_world_matrix(
    nodes: &[GlbNode],
    idx: usize,
    cache: &mut [Option<Mat4>],
    visiting: &mut [bool],
) -> Mat4 {
    if let Some(mat) = cache[idx] {
        return mat;
    }
    if visiting[idx] {
        return nodes[idx].local_matrix();
    }
    visiting[idx] = true;
    let local = nodes[idx].local_matrix();
    let world = match nodes[idx].parent {
        Some(parent_idx) if parent_idx < nodes.len() => {
            resolve_world_matrix(nodes, parent_idx, cache, visiting) * local
        }
        _ => local,
    };
    visiting[idx] = false;
    cache[idx] = Some(world);
    world
}

/// Decodes an embedded RFC 2397 `data:[<mediatype>];base64,<data>` URI into raw bytes.
fn decode_data_uri(uri: &str, buffer_index: usize) -> Result<Vec<u8>, GlbLoadError> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Err(GlbLoadError::InvalidEmbeddedBuffer {
            buffer_index,
            reason: "URI does not start with `data:`".to_owned(),
        });
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(GlbLoadError::InvalidEmbeddedBuffer {
            buffer_index,
            reason: "missing `,` separator in data URI".to_owned(),
        });
    };
    if !header.to_ascii_lowercase().ends_with(";base64") {
        return Err(GlbLoadError::InvalidEmbeddedBuffer {
            buffer_index,
            reason: "only `;base64` data URIs are supported".to_owned(),
        });
    }
    decode_base64_str(payload).map_err(|reason| GlbLoadError::InvalidEmbeddedBuffer {
        buffer_index,
        reason,
    })
}

fn decode_base64_str(input: &str) -> Result<Vec<u8>, String> {
    let mut clean = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if !clean.len().is_multiple_of(4) {
        return Err(format!(
            "base64 length {} is not a multiple of 4",
            clean.len()
        ));
    }
    if clean.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for (chunk_idx, chunk) in clean.chunks_exact(4).enumerate() {
        let is_last = (chunk_idx + 1) * 4 == clean.len();
        let pad_count = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad_count > 2 || (pad_count > 0 && !is_last) {
            return Err("invalid base64 padding".to_owned());
        }

        let mut vals = [0u8; 4];
        for (i, &b) in chunk.iter().enumerate() {
            if b == b'=' {
                if i < 4 - pad_count {
                    return Err("misplaced `=` in base64 chunk".to_owned());
                }
                vals[i] = 0;
            } else {
                vals[i] = decode_base64_char(b)
                    .ok_or_else(|| format!("invalid base64 byte 0x{b:02x}"))?;
            }
        }

        let triple = (u32::from(vals[0]) << 18)
            | (u32::from(vals[1]) << 12)
            | (u32::from(vals[2]) << 6)
            | u32::from(vals[3]);

        out.push(((triple >> 16) & 0xFF) as u8);
        if pad_count < 2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if pad_count == 0 {
            out.push((triple & 0xFF) as u8);
        }
    }

    Ok(out)
}

const fn decode_base64_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Validates binary `.glb` container framing before passing bytes to `gltf::Gltf::from_slice`.
///
/// Returns the validated `total_len` from the 12-byte GLB header so callers can slice
/// `&bytes[..total_len]` without exposing `gltf-1.4.1/src/binary.rs` to:
/// - arithmetic underflow (`header.length - 12` when `total_len < 12`),
/// - OOB/overflowing chunk lengths, or
/// - unvalidated trailing bytes after `total_len`.
pub fn validate_glb_framing(bytes: &[u8]) -> Result<usize, GlbLoadError> {
    if bytes.len() < 12 {
        return Err(GlbLoadError::InvalidGlbFraming(format!(
            "GLB input truncated: {} bytes (minimum 12-byte header required)",
            bytes.len()
        )));
    }
    if &bytes[..4] != b"glTF" {
        return Err(GlbLoadError::InvalidGlbFraming(
            "missing `glTF` magic header".to_owned(),
        ));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(GlbLoadError::InvalidGlbFraming(format!(
            "unsupported GLB version {version} (expected 2)"
        )));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len < 12 {
        return Err(GlbLoadError::InvalidGlbFraming(format!(
            "invalid GLB total_len {total_len} (< 12-byte header)"
        )));
    }
    if total_len > bytes.len() {
        return Err(GlbLoadError::InvalidGlbFraming(format!(
            "GLB total_len {total_len} exceeds input size {}",
            bytes.len()
        )));
    }
    if !total_len.is_multiple_of(4) {
        return Err(GlbLoadError::InvalidGlbFraming(format!(
            "GLB total_len {total_len} is not 4-byte aligned"
        )));
    }

    let mut offset = 12usize;
    let mut chunk_index = 0usize;
    while offset < total_len {
        let header_end = offset.checked_add(8).ok_or_else(|| {
            GlbLoadError::InvalidGlbFraming("GLB chunk header offset overflow".to_owned())
        })?;
        if header_end > total_len {
            return Err(GlbLoadError::InvalidGlbFraming(format!(
                "truncated GLB chunk {chunk_index} header at offset {offset} (total_len {total_len})"
            )));
        }
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        if !chunk_len.is_multiple_of(4) {
            return Err(GlbLoadError::InvalidGlbFraming(format!(
                "GLB chunk {chunk_index} length {chunk_len} is not 4-byte aligned"
            )));
        }
        let chunk_type = &bytes[offset + 4..header_end];
        if chunk_index == 0 && chunk_type != b"JSON" {
            return Err(GlbLoadError::InvalidGlbFraming(
                "first GLB chunk must have type `JSON`".to_owned(),
            ));
        }
        if chunk_index == 1 && chunk_type != b"BIN\0" {
            return Err(GlbLoadError::InvalidGlbFraming(
                "second GLB chunk must have type `BIN\\0`".to_owned(),
            ));
        }
        let chunk_end = header_end.checked_add(chunk_len).ok_or_else(|| {
            GlbLoadError::InvalidGlbFraming(format!(
                "GLB chunk {chunk_index} length {chunk_len} overflows offset"
            ))
        })?;
        if chunk_end > total_len {
            return Err(GlbLoadError::InvalidGlbFraming(format!(
                "GLB chunk {chunk_index} end {chunk_end} exceeds total_len {total_len}"
            )));
        }
        offset = chunk_end;
        chunk_index += 1;
    }

    if chunk_index == 0 {
        return Err(GlbLoadError::InvalidGlbFraming(
            "GLB container contains no chunks (missing mandatory JSON chunk)".to_owned(),
        ));
    }

    Ok(total_len)
}

/// Validates indices that `gltf-json-1.4.1`'s `Validate` either unwraps/indexes unchecked
/// (`mesh.rs:151` `root.accessors[pos_accessor_index]`) or omits (`animation.rs:160`
/// `Animation.channels[i].target.node` and `target.path`).
fn validate_gltf_document_links(doc: &gltf::Document) -> Result<(), GlbLoadError> {
    let root = doc.as_json();
    let accessor_count = root.accessors.len();
    for (mesh_idx, mesh) in root.meshes.iter().enumerate() {
        for (prim_idx, prim) in mesh.primitives.iter().enumerate() {
            if let Some(pos_idx) = prim
                .attributes
                .get(&gltf::json::validation::Checked::Valid(
                    gltf::Semantic::Positions,
                ))
                && pos_idx.value() >= accessor_count
            {
                return Err(GlbLoadError::InvalidAccessor(format!(
                    "meshes[{mesh_idx}].primitives[{prim_idx}].attributes.POSITION accessor {} out of bounds (accessors={accessor_count})",
                    pos_idx.value()
                )));
            }
        }
    }
    let node_count = root.nodes.len();
    for (anim_idx, anim) in root.animations.iter().enumerate() {
        for (ch_idx, channel) in anim.channels.iter().enumerate() {
            if channel.target.node.value() >= node_count {
                return Err(GlbLoadError::InvalidAccessor(format!(
                    "animation[{anim_idx}].channels[{ch_idx}].target.node {} out of bounds (nodes={node_count})",
                    channel.target.node.value()
                )));
            }
            if !matches!(
                channel.target.path,
                gltf::json::validation::Checked::Valid(_)
            ) {
                return Err(GlbLoadError::InvalidAccessor(format!(
                    "animation[{anim_idx}].channels[{ch_idx}].target.path is invalid"
                )));
            }
        }
    }
    Ok(())
}

/// Validates binary `.glb` container framing and parses the container without exposing
/// `gltf-1.4.1/src/binary.rs` to underflow or OOB chunk slicing.
pub fn parse_glb_from_slice_checked(bytes: &[u8]) -> Result<gltf::binary::Glb<'_>, GlbLoadError> {
    let total_len = validate_glb_framing(bytes)?;
    Ok(gltf::binary::Glb::from_slice(&bytes[..total_len])?)
}

/// Parses a binary `.glb` or JSON `.gltf` slice after enforcing GLB container framing invariants.
///
/// Use this instead of raw `gltf::Gltf::from_slice` so malformed `b"glTF"` headers cannot
/// trigger debug arithmetic underflow (`total_len < 12`) or OOB chunk slicing in `gltf-1.4.1`,
/// and out-of-bounds `POSITION`/animation links cannot panic `gltf-json-1.4.1` validation.
pub fn parse_gltf_from_slice_checked(bytes: &[u8]) -> Result<gltf::Gltf, GlbLoadError> {
    let gltf = if bytes.starts_with(b"glTF") {
        let total_len = validate_glb_framing(bytes)?;
        gltf::Gltf::from_slice_without_validation(&bytes[..total_len])?
    } else {
        gltf::Gltf::from_slice_without_validation(bytes)?
    };
    validate_gltf_document_links(&gltf.document)?;
    use gltf::json::validation::Validate;
    let root = gltf.document.as_json();
    let mut errors = Vec::new();
    root.validate(root, gltf::json::Path::new, &mut |path, error| {
        errors.push((path(), error));
    });
    if !errors.is_empty() {
        return Err(GlbLoadError::Gltf(gltf::Error::Validation(errors)));
    }
    Ok(gltf)
}

fn validate_accessor_view_span(
    view: &gltf::buffer::View<'_>,
    offset: usize,
    count: usize,
    elem_size: usize,
    label: &str,
) -> Result<(), GlbLoadError> {
    view.offset().checked_add(view.length()).ok_or_else(|| {
        GlbLoadError::InvalidAccessor(format!("{label}: bufferView offset+length overflow"))
    })?;
    let stride = view.stride().unwrap_or(elem_size);
    if stride < elem_size {
        return Err(GlbLoadError::InvalidAccessor(format!(
            "{label}: bufferView stride {stride} < element size {elem_size}"
        )));
    }
    let tail_steps = count.checked_sub(1).ok_or_else(|| {
        GlbLoadError::InvalidAccessor(format!("{label}: accessor count must be >= 1"))
    })?;
    let span = stride
        .checked_mul(tail_steps)
        .and_then(|s| s.checked_add(elem_size))
        .and_then(|s| offset.checked_add(s))
        .ok_or_else(|| {
            GlbLoadError::InvalidAccessor(format!("{label}: accessor byte span overflow"))
        })?;
    let _ = span;
    Ok(())
}

/// Guards `gltf-1.4.1/src/accessor/util.rs` readers against debug `debug_assert_eq!`,
/// `unreachable!()`, `count - 1` underflow, and `usize` span overflow on malformed glTF JSON.
fn validate_accessor(
    accessor: &gltf::Accessor<'_>,
    allowed_types: &[gltf::accessor::DataType],
    expected_dims: gltf::accessor::Dimensions,
    label: &str,
) -> Result<(), GlbLoadError> {
    if !allowed_types.contains(&accessor.data_type()) {
        return Err(GlbLoadError::InvalidAccessor(format!(
            "{label}: unsupported component data type {:?}",
            accessor.data_type()
        )));
    }
    if accessor.dimensions() != expected_dims {
        return Err(GlbLoadError::InvalidAccessor(format!(
            "{label}: expected {:?} dimensions, got {:?}",
            expected_dims,
            accessor.dimensions()
        )));
    }
    let count = accessor.count();
    if count == 0 {
        return Err(GlbLoadError::InvalidAccessor(format!(
            "{label}: accessor count is 0"
        )));
    }
    let elem_size = accessor.size();
    if elem_size == 0 {
        return Err(GlbLoadError::InvalidAccessor(format!(
            "{label}: accessor element size is 0"
        )));
    }
    if let Some(view) = accessor.view() {
        validate_accessor_view_span(&view, accessor.offset(), count, elem_size, label)?;
    }
    if let Some(sparse) = accessor.sparse() {
        let sparse_count = sparse.count();
        if sparse_count == 0 {
            return Err(GlbLoadError::InvalidAccessor(format!(
                "{label}: sparse accessor count is 0"
            )));
        }
        let indices = sparse.indices();
        validate_accessor_view_span(
            &indices.view(),
            indices.offset(),
            sparse_count,
            indices.index_type().size(),
            label,
        )?;
        let values = sparse.values();
        validate_accessor_view_span(&values.view(), values.offset(), sparse_count, elem_size, label)?;
    }
    Ok(())
}

/// Parses binary `.glb` or JSON `.gltf` (with embedded `data:` buffers) into [`LoadedGlbAsset`].
pub fn load_glb_or_gltf_bytes(bytes: &[u8]) -> Result<LoadedGlbAsset, GlbLoadError> {
    let gltf = parse_gltf_from_slice_checked(bytes)?;
    let doc = gltf.document;
    let blob = gltf.blob;

    // Resolve all declared buffers upfront so both GLB BIN chunks and embedded data URIs work.
    let mut resolved_buffers: Vec<Vec<u8>> = Vec::with_capacity(doc.buffers().len());
    for buffer in doc.buffers() {
        let idx = buffer.index();
        let data = match buffer.source() {
            gltf::buffer::Source::Bin => {
                blob.clone().ok_or(GlbLoadError::MissingBinaryChunk(idx))?
            }
            gltf::buffer::Source::Uri(uri) => {
                if uri.starts_with("data:") {
                    decode_data_uri(uri, idx)?
                } else {
                    return Err(GlbLoadError::UnsupportedExternalBuffer(uri.to_owned()));
                }
            }
        };
        if data.len() < buffer.length() {
            return Err(GlbLoadError::TruncatedBuffer {
                buffer_index: idx,
                expected: buffer.length(),
                actual: data.len(),
            });
        }
        resolved_buffers.push(data);
    }

    let get_buffer_data = |buffer: gltf::Buffer<'_>| -> Option<&[u8]> {
        resolved_buffers.get(buffer.index()).map(Vec::as_slice)
    };

    // 1. Materials
    let mut materials = Vec::new();
    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let alpha_mode = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => GlbAlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => GlbAlphaMode::Mask {
                cutoff: mat.alpha_cutoff().unwrap_or(0.5),
            },
            gltf::material::AlphaMode::Blend => GlbAlphaMode::Blend,
        };
        materials.push(GlbMaterial {
            name: mat.name().map(ToOwned::to_owned),
            base_color_factor: pbr.base_color_factor(),
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            emissive_factor: mat.emissive_factor(),
            alpha_mode,
            double_sided: mat.double_sided(),
            unlit: mat.unlit(),
        });
    }

    // 2. Meshes & Primitives
    let mut meshes = Vec::new();
    for mesh in doc.meshes() {
        let mut primitives = Vec::new();
        for prim in mesh.primitives() {
            use gltf::Semantic;
            use gltf::accessor::{DataType, Dimensions};
            if let Some(acc) = prim.get(&Semantic::Positions) {
                validate_accessor(&acc, &[DataType::F32], Dimensions::Vec3, "POSITION")?;
            }
            if let Some(acc) = prim.get(&Semantic::Normals) {
                validate_accessor(&acc, &[DataType::F32], Dimensions::Vec3, "NORMAL")?;
            }
            if let Some(acc) = prim.get(&Semantic::TexCoords(0)) {
                validate_accessor(
                    &acc,
                    &[DataType::U8, DataType::U16, DataType::F32],
                    Dimensions::Vec2,
                    "TEXCOORD_0",
                )?;
            }
            if let Some(acc) = prim.get(&Semantic::Tangents) {
                validate_accessor(&acc, &[DataType::F32], Dimensions::Vec4, "TANGENT")?;
            }
            if let Some(acc) = prim.get(&Semantic::Joints(0)) {
                validate_accessor(
                    &acc,
                    &[DataType::U8, DataType::U16],
                    Dimensions::Vec4,
                    "JOINTS_0",
                )?;
            }
            if let Some(acc) = prim.get(&Semantic::Weights(0)) {
                validate_accessor(
                    &acc,
                    &[DataType::U8, DataType::U16, DataType::F32],
                    Dimensions::Vec4,
                    "WEIGHTS_0",
                )?;
            }
            if let Some(acc) = prim.indices() {
                validate_accessor(
                    &acc,
                    &[DataType::U8, DataType::U16, DataType::U32],
                    Dimensions::Scalar,
                    "indices",
                )?;
            }

            let reader = prim.reader(get_buffer_data);
            let positions = reader
                .read_positions()
                .map(|iter| iter.collect())
                .unwrap_or_default();
            let normals = reader
                .read_normals()
                .map(|iter| iter.collect())
                .unwrap_or_default();
            let uvs = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_default();
            let tangents = reader
                .read_tangents()
                .map(|iter| iter.collect())
                .unwrap_or_default();
            let joints_0 = reader
                .read_joints(0)
                .map(|iter| iter.into_u16().collect())
                .unwrap_or_default();
            let weights_0 = reader
                .read_weights(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_default();
            let indices = reader.read_indices().map(|iter| iter.into_u32().collect());

            primitives.push(GlbPrimitive {
                material_index: prim.material().index(),
                mode: GlbPrimitiveMode::from(prim.mode()),
                positions,
                normals,
                uvs,
                tangents,
                joints_0,
                weights_0,
                indices,
            });
        }
        meshes.push(GlbMesh {
            name: mesh.name().map(ToOwned::to_owned),
            primitives,
        });
    }

    // 3. Node hierarchy & TRS transforms
    let node_count = doc.nodes().len();
    let mut parent_map: Vec<Option<usize>> = vec![None; node_count];
    let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    for node in doc.nodes() {
        let parent_idx = node.index();
        for child in node.children() {
            let child_idx = child.index();
            if child_idx < node_count {
                parent_map[child_idx] = Some(parent_idx);
                children_map[parent_idx].push(child_idx);
            }
        }
    }

    let mut nodes = Vec::with_capacity(node_count);
    for node in doc.nodes() {
        let idx = node.index();
        let (translation, rotation, scale) = node.transform().decomposed();
        nodes.push(GlbNode {
            index: idx,
            name: node.name().map(ToOwned::to_owned),
            parent: parent_map[idx],
            children: std::mem::take(&mut children_map[idx]),
            translation,
            rotation,
            scale,
            mesh_index: node.mesh().map(|m| m.index()),
            skin_index: node.skin().map(|s| s.index()),
            camera_index: node.camera().map(|c| c.index()),
        });
    }

    // 4. Scenes
    let default_scene = doc.default_scene().map(|s| s.index());
    let scenes = doc
        .scenes()
        .map(|scene| GlbScene {
            name: scene.name().map(ToOwned::to_owned),
            root_nodes: scene.nodes().map(|n| n.index()).collect(),
        })
        .collect();

    // 5. Skins
    let mut skins = Vec::new();
    for skin in doc.skins() {
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let skeleton_root = skin.skeleton().map(|s| s.index());
        if let Some(acc) = skin.inverse_bind_matrices() {
            validate_accessor(
                &acc,
                &[gltf::accessor::DataType::F32],
                gltf::accessor::Dimensions::Mat4,
                "inverseBindMatrices",
            )?;
        }
        let reader = skin.reader(get_buffer_data);
        let inverse_bind_matrices = reader
            .read_inverse_bind_matrices()
            .map(|iter| iter.collect())
            .unwrap_or_default();

        skins.push(GlbSkin {
            name: skin.name().map(ToOwned::to_owned),
            skeleton_root,
            joints,
            inverse_bind_matrices,
        });
    }

    // 6. Animations
    let mut animations = Vec::new();
    for anim in doc.animations() {
        let name = anim
            .name()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Animation_{}", anim.index()));
        let mut tracks = Vec::new();
        let mut duration: f32 = 0.0;

        for channel in anim.channels() {
            let target_node = channel.target().node().index();
            let property = match channel.target().property() {
                gltf::animation::Property::Translation => GlbAnimationProperty::Translation,
                gltf::animation::Property::Rotation => GlbAnimationProperty::Rotation,
                gltf::animation::Property::Scale => GlbAnimationProperty::Scale,
                gltf::animation::Property::MorphTargetWeights => GlbAnimationProperty::MorphWeights,
            };
            let interpolation = match channel.sampler().interpolation() {
                gltf::animation::Interpolation::Linear => GlbInterpolation::Linear,
                gltf::animation::Interpolation::Step => GlbInterpolation::Step,
                gltf::animation::Interpolation::CubicSpline => GlbInterpolation::CubicSpline,
            };

            let input_acc = channel.sampler().input();
            validate_accessor(
                &input_acc,
                &[gltf::accessor::DataType::F32],
                gltf::accessor::Dimensions::Scalar,
                "animation.input",
            )?;
            let output_acc = channel.sampler().output();
            {
                use gltf::accessor::{DataType, Dimensions};
                match channel.target().property() {
                    gltf::animation::Property::Translation | gltf::animation::Property::Scale => {
                        validate_accessor(
                            &output_acc,
                            &[DataType::F32],
                            Dimensions::Vec3,
                            "animation.output",
                        )?;
                    }
                    gltf::animation::Property::Rotation => {
                        validate_accessor(
                            &output_acc,
                            &[
                                DataType::I8,
                                DataType::U8,
                                DataType::I16,
                                DataType::U16,
                                DataType::F32,
                            ],
                            Dimensions::Vec4,
                            "animation.output",
                        )?;
                    }
                    gltf::animation::Property::MorphTargetWeights => {
                        validate_accessor(
                            &output_acc,
                            &[
                                DataType::I8,
                                DataType::U8,
                                DataType::I16,
                                DataType::U16,
                                DataType::F32,
                            ],
                            Dimensions::Scalar,
                            "animation.output",
                        )?;
                    }
                }
            }

            let reader = channel.reader(get_buffer_data);
            let timestamps: Vec<f32> = reader
                .read_inputs()
                .map(|iter| {
                    let ts: Vec<f32> = iter.collect();
                    for &t in &ts {
                        if t.is_finite() && t > duration {
                            duration = t;
                        }
                    }
                    ts
                })
                .unwrap_or_default();

            if let Some(outputs) = reader.read_outputs() {
                let values = match outputs {
                    gltf::animation::util::ReadOutputs::Translations(iter) => {
                        GlbTrackValues::Translations(iter.collect())
                    }
                    gltf::animation::util::ReadOutputs::Rotations(iter) => {
                        GlbTrackValues::Rotations(iter.into_f32().collect())
                    }
                    gltf::animation::util::ReadOutputs::Scales(iter) => {
                        GlbTrackValues::Scales(iter.collect())
                    }
                    gltf::animation::util::ReadOutputs::MorphTargetWeights(iter) => {
                        GlbTrackValues::MorphWeights(iter.into_f32().collect())
                    }
                };

                tracks.push(GlbAnimationTrack {
                    target_node,
                    property,
                    interpolation,
                    timestamps,
                    values,
                });
            }
        }

        animations.push(GlbAnimationClip {
            name,
            duration,
            tracks,
        });
    }

    Ok(LoadedGlbAsset {
        default_scene,
        scenes,
        nodes,
        meshes,
        materials,
        skins,
        animations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
            let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
            let triple = (b0 << 16) | (b1 << 8) | b2;

            out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(triple & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn build_synthetic_rigged_glb_and_json() -> (Vec<u8>, String) {
        let mut bin = Vec::new();

        // 0: Positions (4 vertices)
        let pos_offset = bin.len();
        let positions: [[f32; 3]; 4] = [
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 2.0, 0.0],
            [-0.5, 2.0, 0.0],
        ];
        for p in &positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_offset;

        // 1: Normals (4 vertices)
        let norm_offset = bin.len();
        for _ in 0..4 {
            for f in [0.0f32, 0.0, 1.0] {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let norm_len = bin.len() - norm_offset;

        // 2: UVs (4 vertices)
        let uv_offset = bin.len();
        let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for uv in &uvs {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let uv_len = bin.len() - uv_offset;

        // 3: JOINTS_0 (4 * [u16; 4])
        let joints_offset = bin.len();
        let joints: [[u16; 4]; 4] = [[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]];
        for j in &joints {
            for u in j {
                bin.extend_from_slice(&u.to_le_bytes());
            }
        }
        let joints_len = bin.len() - joints_offset;

        // 4: WEIGHTS_0 (4 * [f32; 4])
        let weights_offset = bin.len();
        let weights: [[f32; 4]; 4] = [
            [0.75, 0.25, 0.0, 0.0],
            [0.75, 0.25, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ];
        for w in &weights {
            for f in w {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let weights_len = bin.len() - weights_offset;

        // 5: Indices (6 * u16)
        let idx_offset = bin.len();
        for idx in [0u16, 1, 2, 0, 2, 3] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_len = bin.len() - idx_offset;

        // Align to 4 bytes before f32 MAT4 accessors
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        // 6: Inverse Bind Matrices (2 * MAT4)
        let ibm_offset = bin.len();
        let ibm_0: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let ibm_1: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
        ];
        for f in ibm_0.iter().chain(ibm_1.iter()) {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let ibm_len = bin.len() - ibm_offset;

        // 7: Animation timestamps (3 * f32)
        let time_offset = bin.len();
        for t in [0.0f32, 0.5, 1.0] {
            bin.extend_from_slice(&t.to_le_bytes());
        }
        let time_len = bin.len() - time_offset;

        // 8: Animation rotations (3 * VEC4)
        let rot_offset = bin.len();
        let rots: [[f32; 4]; 3] = [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.258_819, 0.965_926],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for r in &rots {
            for f in r {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let rot_len = bin.len() - rot_offset;

        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total_bin_len = bin.len();

        let make_json = |buffer_uri: Option<&str>| -> String {
            let buffer_json = match buffer_uri {
                Some(uri) => format!(r#"{{ "uri": "{uri}", "byteLength": {total_bin_len} }}"#),
                None => format!(r#"{{ "byteLength": {total_bin_len} }}"#),
            };
            format!(
                r#"{{
  "asset": {{ "version": "2.0", "generator": "foreplay-assets-test" }},
  "scene": 0,
  "scenes": [{{ "name": "HeroScene", "nodes": [0] }}],
  "nodes": [
    {{ "name": "CharacterRoot", "translation": [2.0, 0.0, 0.0], "children": [1, 3] }},
    {{ "name": "Hips", "translation": [0.0, 0.5, 0.0], "children": [2] }},
    {{ "name": "Spine", "translation": [0.0, 1.0, 0.0] }},
    {{ "name": "HeroMesh", "mesh": 0, "skin": 0 }}
  ],
  "meshes": [
    {{
      "name": "HeroBody",
      "primitives": [
        {{
          "attributes": {{
            "POSITION": 0,
            "NORMAL": 1,
            "TEXCOORD_0": 2,
            "JOINTS_0": 3,
            "WEIGHTS_0": 4
          }},
          "indices": 5,
          "material": 0
        }}
      ]
    }}
  ],
  "materials": [
    {{
      "name": "HeroArmor",
      "pbrMetallicRoughness": {{
        "baseColorFactor": [0.2, 0.4, 0.9, 1.0],
        "metallicFactor": 0.6,
        "roughnessFactor": 0.35
      }},
      "alphaMode": "MASK",
      "alphaCutoff": 0.4,
      "doubleSided": true
    }}
  ],
  "skins": [
    {{
      "name": "HeroSkeleton",
      "inverseBindMatrices": 6,
      "joints": [1, 2],
      "skeleton": 1
    }}
  ],
  "animations": [
    {{
      "name": "IdleTwist",
      "channels": [
        {{ "sampler": 0, "target": {{ "node": 2, "path": "rotation" }} }}
      ],
      "samplers": [
        {{ "input": 7, "interpolation": "LINEAR", "output": 8 }}
      ]
    }}
  ],
  "buffers": [{buffer_json}],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": {pos_offset}, "byteLength": {pos_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {norm_offset}, "byteLength": {norm_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {uv_offset}, "byteLength": {uv_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {joints_offset}, "byteLength": {joints_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {weights_offset}, "byteLength": {weights_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {idx_offset}, "byteLength": {idx_len}, "target": 34963 }},
    {{ "buffer": 0, "byteOffset": {ibm_offset}, "byteLength": {ibm_len} }},
    {{ "buffer": 0, "byteOffset": {time_offset}, "byteLength": {time_len} }},
    {{ "buffer": 0, "byteOffset": {rot_offset}, "byteLength": {rot_len} }}
  ],
  "accessors": [
    {{ "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, 0.0, 0.0], "max": [0.5, 2.0, 0.0] }},
    {{ "bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC3" }},
    {{ "bufferView": 2, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC2" }},
    {{ "bufferView": 3, "byteOffset": 0, "componentType": 5123, "count": 4, "type": "VEC4" }},
    {{ "bufferView": 4, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC4" }},
    {{ "bufferView": 5, "byteOffset": 0, "componentType": 5123, "count": 6, "type": "SCALAR" }},
    {{ "bufferView": 6, "byteOffset": 0, "componentType": 5126, "count": 2, "type": "MAT4" }},
    {{ "bufferView": 7, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [1.0] }},
    {{ "bufferView": 8, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC4" }}
  ]
}}"#
            )
        };

        let mut json_bytes = make_json(None).into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let json_chunk_len = json_bytes.len() as u32;
        let bin_chunk_len = bin.len() as u32;
        let total_len = 12 + 8 + json_chunk_len + 8 + bin_chunk_len;

        let mut glb = Vec::with_capacity(total_len as usize);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
        glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
        glb.extend_from_slice(&total_len.to_le_bytes());
        glb.extend_from_slice(&json_chunk_len.to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&bin_chunk_len.to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        glb.extend_from_slice(&bin);

        let data_uri = format!(
            "data:application/octet-stream;base64,{}",
            encode_base64(&bin)
        );
        let embedded_gltf = make_json(Some(&data_uri));

        (glb, embedded_gltf)
    }

    #[test]
    fn parses_synthetic_binary_glb_and_embedded_gltf_identically() {
        let (glb_bytes, gltf_json) = build_synthetic_rigged_glb_and_json();

        let from_glb = load_glb_or_gltf_bytes(&glb_bytes).expect("valid GLB should load");
        let from_gltf =
            load_glb_or_gltf_bytes(gltf_json.as_bytes()).expect("embedded glTF should load");

        assert_eq!(from_glb, from_gltf);
        assert_eq!(from_glb.default_scene, Some(0));
        assert_eq!(from_glb.scenes.len(), 1);
        assert_eq!(from_glb.scenes[0].name.as_deref(), Some("HeroScene"));
        assert_eq!(from_glb.nodes.len(), 4);
        assert_eq!(from_glb.nodes[2].parent, Some(1));
        assert_eq!(from_glb.nodes[2].translation, [0.0, 1.0, 0.0]);

        let world = from_glb.compute_node_world_matrices();
        // Node 2 (Spine) = Root(2,0,0) + Hips(0,0.5,0) + Spine(0,1.0,0) = (2.0, 1.5, 0.0)
        assert!((world[2].w_axis.truncate() - Vec3::new(2.0, 1.5, 0.0)).length() < 1e-5);

        let prim = &from_glb.meshes[0].primitives[0];
        assert_eq!(prim.positions.len(), 4);
        assert_eq!(prim.normals.len(), 4);
        assert_eq!(prim.uvs.len(), 4);
        assert_eq!(
            prim.joints_0,
            vec![[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
        );
        assert_eq!(prim.weights_0[0], [0.75, 0.25, 0.0, 0.0]);
        assert_eq!(prim.indices, Some(vec![0, 1, 2, 0, 2, 3]));

        let mat = &from_glb.materials[0];
        assert_eq!(mat.alpha_mode, GlbAlphaMode::Mask { cutoff: 0.4 });
        assert!(mat.double_sided);

        let skin = &from_glb.skins[0];
        assert_eq!(skin.joints, vec![1, 2]);
        assert_eq!(skin.skeleton_root, Some(1));
        let ibms = skin.inverse_bind_mat4s();
        assert_eq!(ibms[0], Mat4::IDENTITY);
        assert_eq!(ibms[1].col(3), bevy_math::Vec4::new(0.0, -1.0, 0.0, 1.0));

        let anim = &from_glb.animations[0];
        assert_eq!(anim.name, "IdleTwist");
        assert!((anim.duration - 1.0).abs() < 1e-6);
        assert_eq!(anim.tracks.len(), 1);
        assert_eq!(anim.tracks[0].target_node, 2);
        assert_eq!(anim.tracks[0].property, GlbAnimationProperty::Rotation);
        assert_eq!(anim.tracks[0].interpolation, GlbInterpolation::Linear);
        assert_eq!(anim.tracks[0].timestamps, vec![0.0, 0.5, 1.0]);

        let ir = from_glb.to_ir_scene(None);
        assert_eq!(ir.name, "HeroScene");
        assert!(ir.nodes.values().any(|n| n.class_name == "Skeleton3D"));
        assert!(ir.nodes.values().any(|n| n.class_name == "MeshInstance3D"));
        assert!(ir.nodes.values().any(|n| n.class_name == "AnimationPlayer"));
    }

    #[test]
    fn rejects_corrupt_glb_and_external_uri_cleanly() {
        assert!(load_glb_or_gltf_bytes(b"not gltf").is_err());
        assert!(load_glb_or_gltf_bytes(b"glTF\x02\x00\x00\x00\xFF\x00\x00\x00").is_err());

        let external_gltf = br#"{
          "asset": { "version": "2.0" },
          "buffers": [{ "uri": "external.bin", "byteLength": 16 }]
        }"#;
        let err = load_glb_or_gltf_bytes(external_gltf).expect_err("external URI must fail");
        assert!(matches!(err, GlbLoadError::UnsupportedExternalBuffer(_)));

        let bad_base64_gltf = br#"{
          "asset": { "version": "2.0" },
          "buffers": [{ "uri": "data:application/octet-stream;base64,!!!", "byteLength": 4 }]
        }"#;
        let err2 = load_glb_or_gltf_bytes(bad_base64_gltf).expect_err("bad base64 must fail");
        assert!(matches!(err2, GlbLoadError::InvalidEmbeddedBuffer { .. }));
    }

    fn build_minimal_valid_glb() -> Vec<u8> {
        let json =
            br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"name":"Root"}]}"#;
        let json_padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + json_padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_padded_len as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(json);
        while out.len() < total_len {
            out.push(b' ');
        }
        out
    }

    #[test]
    fn wave14_glb_underflow_witness_never_panics() {
        // Witness A: minimal GLB (len=100) with byte 8 XOR 96 => total_len = 4 < 12.
        let mut mutated_100 = build_minimal_valid_glb();
        assert_eq!(mutated_100.len(), 100);
        mutated_100[8] ^= 96;
        assert_eq!(
            u32::from_le_bytes([
                mutated_100[8],
                mutated_100[9],
                mutated_100[10],
                mutated_100[11]
            ]),
            4
        );
        let err_100 = load_glb_or_gltf_bytes(&mutated_100)
            .expect_err("total_len < 12 must return Err without panicking");
        assert!(
            matches!(err_100, GlbLoadError::InvalidGlbFraming(_)),
            "{err_100:?}"
        );

        // Witness B: 104-byte GLB (Shard 9/12 repro: 104 ^ 96 = 8 < 12).
        let mut mutated_104 = build_minimal_valid_glb();
        mutated_104.extend_from_slice(b"    ");
        mutated_104[8..12].copy_from_slice(&104u32.to_le_bytes());
        mutated_104[12..16].copy_from_slice(&84u32.to_le_bytes());
        mutated_104[8] ^= 96;
        assert_eq!(
            u32::from_le_bytes([
                mutated_104[8],
                mutated_104[9],
                mutated_104[10],
                mutated_104[11]
            ]),
            8
        );
        let err_104 = load_glb_or_gltf_bytes(&mutated_104)
            .expect_err("total_len=8 < 12 must return Err without panicking");
        assert!(
            matches!(err_104, GlbLoadError::InvalidGlbFraming(_)),
            "{err_104:?}"
        );
        assert!(matches!(
            parse_glb_from_slice_checked(&mutated_104),
            Err(GlbLoadError::InvalidGlbFraming(_))
        ));
        assert!(matches!(
            parse_gltf_from_slice_checked(&mutated_104),
            Err(GlbLoadError::InvalidGlbFraming(_))
        ));
        assert!(crate::fernbank_cook::extract_embedded_png_from_glb(&mutated_104).is_err());
    }

    #[test]
    fn systematic_glb_header_and_chunk_edge_cases_never_panic() {
        let base = build_minimal_valid_glb();

        // 1. Truncated prefixes from 0..=20 bytes starting with "glTF".
        for prefix_len in 0..=20 {
            let res = load_glb_or_gltf_bytes(&base[..prefix_len]);
            assert!(res.is_err(), "prefix_len {prefix_len} should fail cleanly");
        }

        // 2. total_len edge values: 0..=19 (including < 12 and unaligned), bytes.len() + 4, u32::MAX.
        for total_len in (0..=19u32)
            .chain([base.len() as u32 + 4, u32::MAX - 3, u32::MAX])
        {
            let mut buf = base.clone();
            buf[8..12].copy_from_slice(&total_len.to_le_bytes());
            assert!(
                load_glb_or_gltf_bytes(&buf).is_err(),
                "total_len={total_len} must fail cleanly"
            );
        }

        // 3. Invalid GLB versions.
        for version in [0u32, 1, 3, u32::MAX] {
            let mut buf = base.clone();
            buf[4..8].copy_from_slice(&version.to_le_bytes());
            assert!(
                load_glb_or_gltf_bytes(&buf).is_err(),
                "version={version} must fail cleanly"
            );
        }

        // 4. Chunk 0 edge cases: u32::MAX, overflow, unaligned, wrong type, truncated chunk header.
        for chunk_len in [1u32, 2, 3, 5, 85, u32::MAX - 3, u32::MAX] {
            let mut buf = base.clone();
            buf[12..16].copy_from_slice(&chunk_len.to_le_bytes());
            assert!(
                load_glb_or_gltf_bytes(&buf).is_err(),
                "chunk0_len={chunk_len} must fail cleanly"
            );
        }
        for bad_type in [*b"BIN\0", *b"JUNK", *b"\0\0\0\0"] {
            let mut buf = base.clone();
            buf[16..20].copy_from_slice(&bad_type);
            assert!(load_glb_or_gltf_bytes(&buf).is_err());
        }

        // Truncated chunk header (total_len = 16 leaves only 4 bytes after 12-byte GLB header).
        let mut trunc_chunk_hdr = base.clone();
        trunc_chunk_hdr[8..12].copy_from_slice(&16u32.to_le_bytes());
        assert!(load_glb_or_gltf_bytes(&trunc_chunk_hdr).is_err());

        // 5. Chunk 1 (BIN) edge cases on a rigged GLB with BIN chunk.
        let (rigged_glb, rigged_json) = build_synthetic_rigged_glb_and_json();
        let json_len = u32::from_le_bytes([
            rigged_glb[12],
            rigged_glb[13],
            rigged_glb[14],
            rigged_glb[15],
        ]) as usize;
        let chunk1_off = 20 + json_len;
        for chunk1_len in [1u32, 2, 3, 999_999, u32::MAX - 3, u32::MAX] {
            let mut buf = rigged_glb.clone();
            buf[chunk1_off..chunk1_off + 4].copy_from_slice(&chunk1_len.to_le_bytes());
            assert!(load_glb_or_gltf_bytes(&buf).is_err());
        }
        let mut bad_chunk1_type = rigged_glb.clone();
        bad_chunk1_type[chunk1_off + 4..chunk1_off + 8].copy_from_slice(b"JSON");
        assert!(load_glb_or_gltf_bytes(&bad_chunk1_type).is_err());

        // 6. Exhaustive single-byte XOR corruption sweep across every byte of minimal & rigged GLB.
        for fixture in [&base, &rigged_glb] {
            for offset in 0..fixture.len() {
                for xor in [0x01u8, 0x04, 0x20, 0x60, 0x80, 0xFF] {
                    let mut mutated = fixture.clone();
                    mutated[offset] ^= xor;
                    let _ = load_glb_or_gltf_bytes(&mutated);
                }
            }
        }

        // 7. Valid GLB (including trailing bytes past total_len) and JSON glTF still load.
        assert!(load_glb_or_gltf_bytes(&base).is_ok());
        let mut with_trailing = base.clone();
        with_trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(load_glb_or_gltf_bytes(&with_trailing).is_ok());
        assert!(load_glb_or_gltf_bytes(&rigged_glb).is_ok());
        assert!(load_glb_or_gltf_bytes(rigged_json.as_bytes()).is_ok());
    }
}
