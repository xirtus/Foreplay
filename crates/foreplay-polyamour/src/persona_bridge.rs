//! Position-only character sculpt exchange. The mesh handed to Polymour uses
//! primitive-local, glTF Y-up coordinates. Persona retains the original GLB
//! and patches only the selected mesh's position stream.

use std::{borrow::Cow, fmt::Write as _};

use bevy_math::Vec3;
use foreplay_assets::{parse_glb_from_slice_checked, parse_gltf_from_slice_checked};
use gltf::{
    accessor::{DataType, Dimensions},
    binary::Glb,
    mesh::Mode,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{live_link::fnv1a_64, mesh::PolyMesh};

mod tissue;
pub use tissue::{attach_secondary_motion, inspect_secondary_motion};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SculptOrigin {
    pub mesh: usize,
    pub primitive: usize,
    pub revision: u64,
    pub source_fingerprint: String,
    pub topology_fingerprint: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VertexOffset {
    pub vertex: u32,
    pub offset: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SculptProposal {
    pub origin: SculptOrigin,
    pub offsets: Vec<VertexOffset>,
}

/// Identity of an authored guide on the source card primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroomGuideId {
    pub cards: GroomCardPrimitive,
    pub card: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroomCardPrimitive {
    pub node: u32,
    pub primitive: u32,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct GroomGuideAnchor {
    pub guide: GroomGuideId,
    /// Root offset in meters in the bound triangle's tangent frame.
    pub offset_m: [f32; 3],
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroomRootProposal {
    pub revision: u64,
    pub source_fingerprint: String,
    pub anchor: GroomGuideAnchor,
}

#[derive(Debug, Serialize)]
pub struct SculptComponent {
    pub mesh: usize,
    pub primitive: usize,
    pub mesh_name: Option<String>,
    pub material_name: Option<String>,
    pub vertices: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum SculptError {
    #[error("Invalid source GLB: {0}")]
    InvalidSource(String),
    #[error("Mesh {mesh}, primitive {primitive} was not found")]
    MissingPrimitive { mesh: usize, primitive: usize },
    #[error("This edit requires a triangle mesh with embedded floating-point positions")]
    UnsupportedGeometry,
    #[error("The edit changed vertex order, faces, UVs, or mesh connectivity")]
    ChangedTopology,
    #[error("The character source or revision changed; check out the current source")]
    Stale,
    #[error("The vertex proposal contains an invalid index, order, or offset")]
    InvalidEdit,
    #[error("The source has no saved Persona groom or the guide identity is invalid")]
    InvalidGroom,
    #[error("The groom root offset must be finite and within 65 mm of its bound scalp point")]
    InvalidGroomOffset,
}

const GROOM_BINDINGS: &str = "/extras/foreplayProceduralGroom/bindings";
const MAX_GROOM_OFFSET_M: f32 = 0.065;

pub fn groom_guides(bytes: &[u8]) -> Result<Vec<GroomGuideAnchor>, SculptError> {
    let glb = source_glb(bytes)?;
    let document: Value = serde_json::from_slice(&glb.json).map_err(invalid)?;
    let bindings = document
        .pointer(GROOM_BINDINGS)
        .and_then(Value::as_array)
        .filter(|bindings| !bindings.is_empty())
        .ok_or(SculptError::InvalidGroom)?;
    bindings
        .iter()
        .map(|binding| serde_json::from_value(binding.clone()).map_err(invalid))
        .collect()
}

/// Propose adjusting one existing guide root in its current scalp binding.
pub fn propose_groom_root(
    bytes: &[u8],
    revision: u64,
    anchor: GroomGuideAnchor,
) -> Result<GroomRootProposal, SculptError> {
    validate_groom_offset(anchor.offset_m)?;
    let guides = groom_guides(bytes)?;
    if guides
        .iter()
        .filter(|item| item.guide == anchor.guide)
        .count()
        != 1
    {
        return Err(SculptError::InvalidGroom);
    }
    Ok(GroomRootProposal {
        revision,
        source_fingerprint: format!("{:016x}", fnv1a_64(bytes)),
        anchor,
    })
}

/// Write a new GLB with the selected guide's local offset. The card and scalp
/// IDs, barycentric coordinates, guide density, and all binary streams survive.
pub fn apply_groom_root(
    bytes: &[u8],
    revision: u64,
    proposal: &GroomRootProposal,
) -> Result<Vec<u8>, SculptError> {
    if proposal.revision != revision
        || proposal.source_fingerprint != format!("{:016x}", fnv1a_64(bytes))
    {
        return Err(SculptError::Stale);
    }
    validate_groom_offset(proposal.anchor.offset_m)?;
    let mut glb = source_glb(bytes)?;
    let mut document: Value = serde_json::from_slice(&glb.json).map_err(invalid)?;
    let bindings = document
        .pointer_mut(GROOM_BINDINGS)
        .and_then(Value::as_array_mut)
        .ok_or(SculptError::InvalidGroom)?;
    let mut matching = bindings.iter_mut().filter(|binding| {
        serde_json::from_value::<GroomGuideId>(binding["guide"].clone())
            .is_ok_and(|id| id == proposal.anchor.guide)
    });
    let binding = matching.next().ok_or(SculptError::InvalidGroom)?;
    if matching.next().is_some() {
        return Err(SculptError::InvalidGroom);
    }
    let previous: [f32; 3] =
        serde_json::from_value(binding["offset_m"].clone()).map_err(invalid)?;
    if previous == proposal.anchor.offset_m {
        return Ok(bytes.to_vec());
    }
    binding["offset_m"] = json!(proposal.anchor.offset_m);
    glb.json = Cow::Owned(serde_json::to_vec(&document).map_err(invalid)?);
    if 20 + glb.json.len().next_multiple_of(4) + glb.bin.as_ref().map_or(0, |bin| 8 + bin.len())
        > u32::MAX as usize
    {
        return Err(invalid("edited character exceeds GLB length"));
    }
    let _ = parse_gltf_from_slice_checked(&glb.json).map_err(invalid)?;
    glb.to_vec().map_err(invalid)
}

fn validate_groom_offset(offset_m: [f32; 3]) -> Result<(), SculptError> {
    let length_squared = Vec3::from_array(offset_m).length_squared();
    if (0.0..=MAX_GROOM_OFFSET_M.powi(2)).contains(&length_squared) {
        Ok(())
    } else {
        Err(SculptError::InvalidGroomOffset)
    }
}

#[derive(Debug)]
pub struct PersonaSculpt {
    origin: SculptOrigin,
    proxy: PolyMesh,
    // Compact local vertices map back to the ordered glTF accessor indices.
    source_vertices: Vec<u32>,
    positions: Vec<Vec3>,
}

impl PersonaSculpt {
    pub fn components(bytes: &[u8]) -> Result<Vec<SculptComponent>, SculptError> {
        let glb = source_glb(bytes)?;
        let gltf = parse_gltf_from_slice_checked(&glb.json).map_err(invalid)?;
        let mut components = Vec::new();
        for mesh in gltf.meshes() {
            for primitive in mesh
                .primitives()
                .filter(|part| part.mode() == Mode::Triangles)
            {
                let Some(positions) = primitive.get(&gltf::Semantic::Positions) else {
                    continue;
                };
                if positions.data_type() != DataType::F32 || positions.sparse().is_some() {
                    continue;
                }
                components.push(SculptComponent {
                    mesh: mesh.index(),
                    primitive: primitive.index(),
                    mesh_name: mesh.name().map(str::to_owned),
                    material_name: primitive.material().name().map(str::to_owned),
                    vertices: positions.count(),
                });
            }
        }
        Ok(components)
    }

    pub fn open(
        bytes: &[u8],
        mesh: usize,
        primitive: usize,
        revision: u64,
    ) -> Result<Self, SculptError> {
        let glb = source_glb(bytes)?;
        let bin = glb.bin.as_deref().ok_or(SculptError::UnsupportedGeometry)?;
        let gltf = parse_gltf_from_slice_checked(&glb.json).map_err(invalid)?;
        let buffer = gltf
            .buffers()
            .next()
            .ok_or(SculptError::UnsupportedGeometry)?;
        if !matches!(buffer.source(), gltf::buffer::Source::Bin)
            || buffer.length() > bin.len()
            || gltf.buffers().len() != 1 || gltf.images().any(|image| {
            matches!(
                image.source(), gltf::image::Source::Uri { uri, .. } if !uri.starts_with("data:")
            )
        }) {
            return Err(invalid("the edit source must be a self-contained GLB"));
        }
        let target = gltf
            .meshes()
            .nth(mesh)
            .and_then(|mesh| mesh.primitives().nth(primitive))
            .ok_or(SculptError::MissingPrimitive { mesh, primitive })?;
        let positions = target
            .get(&gltf::Semantic::Positions)
            .ok_or(SculptError::UnsupportedGeometry)?;
        if target.mode() != Mode::Triangles
            || positions.data_type() != DataType::F32
            || positions.dimensions() != Dimensions::Vec3
            || positions.normalized()
        {
            return Err(SculptError::UnsupportedGeometry);
        }
        validate_accessor(&positions, buffer.length())?;
        let indices = target.indices();
        if let Some(indices) = &indices {
            if indices.dimensions() != Dimensions::Scalar
                || !matches!(
                    indices.data_type(),
                    DataType::U8 | DataType::U16 | DataType::U32
                )
            {
                return Err(invalid("invalid index accessor"));
            }
            validate_accessor(indices, buffer.length())?;
        }
        let texcoords = target.get(&gltf::Semantic::TexCoords(0));
        if let Some(texcoords) = &texcoords {
            if texcoords.dimensions() != Dimensions::Vec2
                || !matches!(
                    texcoords.data_type(),
                    DataType::U8 | DataType::U16 | DataType::F32
                )
            {
                return Err(invalid("invalid TEXCOORD_0 accessor"));
            }
            validate_accessor(texcoords, buffer.length())?;
        }

        let reader = target
            .reader(|buffer| matches!(buffer.source(), gltf::buffer::Source::Bin).then_some(bin));
        let positions: Vec<_> = reader
            .read_positions()
            .ok_or(SculptError::UnsupportedGeometry)?
            .map(Vec3::from_array)
            .collect();
        if positions.is_empty()
            || positions.len() > u32::MAX as usize
            || positions.iter().any(|value| !value.is_finite())
        {
            return Err(invalid("invalid POSITION values"));
        }
        let indices = match indices {
            Some(_) => reader
                .read_indices()
                .ok_or_else(|| invalid("missing indices"))?
                .into_u32()
                .collect::<Vec<_>>(),
            None => (0..positions.len() as u32).collect(),
        };
        if indices.is_empty()
            || indices.len() % 3 != 0
            || indices
                .iter()
                .any(|index| *index as usize >= positions.len())
        {
            return Err(invalid("invalid triangle indices"));
        }
        let texcoords = texcoords
            .map(|_| {
                let uvs = reader
                    .read_tex_coords(0)
                    .ok_or_else(|| invalid("missing TEXCOORD_0"))?
                    .into_f32()
                    .collect::<Vec<_>>();
                if uvs.len() != positions.len() || uvs.iter().flatten().any(|uv| !uv.is_finite()) {
                    return Err(invalid("invalid TEXCOORD_0 values"));
                }
                Ok(uvs)
            })
            .transpose()?;

        let topology_fingerprint = format!(
            "{:016x}",
            fnv1a_64(
                &(positions.len() as u32)
                    .to_le_bytes()
                    .into_iter()
                    .chain(indices.iter().flat_map(|index| index.to_le_bytes()))
                    .collect::<Vec<_>>()
            )
        );
        let mut source_vertices = indices.clone();
        source_vertices.sort_unstable();
        source_vertices.dedup();
        let mut remap = vec![0; positions.len()];
        let mut proxy = PolyMesh::new();
        for &vertex in &source_vertices {
            remap[vertex as usize] = proxy.add_vertex(positions[vertex as usize]);
        }
        for triangle in indices.chunks_exact(3) {
            let uv = texcoords.as_ref().map_or_else(
                || vec![[0.0; 2]; 3],
                |uvs| {
                    triangle
                        .iter()
                        .map(|&vertex| uvs[vertex as usize])
                        .collect()
                },
            );
            proxy.add_face(
                triangle
                    .iter()
                    .map(|&vertex| remap[vertex as usize])
                    .collect(),
                uv,
                true,
                0,
            );
        }
        Ok(Self {
            origin: SculptOrigin {
                mesh,
                primitive,
                revision,
                source_fingerprint: format!("{:016x}", fnv1a_64(bytes)),
                topology_fingerprint,
            },
            proxy,
            source_vertices,
            positions,
        })
    }

    pub fn origin(&self) -> &SculptOrigin {
        &self.origin
    }

    pub fn mesh(&self) -> &PolyMesh {
        &self.proxy
    }

    /// OBJ handoff with enough precision to return a no-op bit-exactly.
    pub fn checkout_obj(&self) -> String {
        let mut obj = String::from("# Persona position-only sculpt\no PersonaSculpt\ns 1\n");
        for point in &self.proxy.positions {
            let _ = writeln!(obj, "v {} {} {}", point.x, point.y, point.z);
        }
        let mut uvs = vec![[0.0; 2]; self.proxy.positions.len()];
        for face in &self.proxy.faces {
            for (&vertex, &uv) in face.verts.iter().zip(&face.uvs) {
                uvs[vertex as usize] = uv;
            }
        }
        for [u, v] in uvs {
            let _ = writeln!(obj, "vt {u} {v}");
        }
        for face in &self.proxy.faces {
            obj.push('f');
            for &vertex in &face.verts {
                let index = vertex as usize + 1;
                let _ = write!(obj, " {index}/{index}");
            }
            obj.push('\n');
        }
        obj
    }

    pub fn propose(&self, edited: &PolyMesh) -> Result<SculptProposal, SculptError> {
        let same_faces = self.proxy.faces.len() == edited.faces.len()
            && self
                .proxy
                .faces
                .iter()
                .zip(&edited.faces)
                .all(|(base, edited)| base.verts == edited.verts && base.uvs == edited.uvs);
        if !same_faces
            || self.proxy.positions.len() != edited.positions.len()
            || self.proxy.loose_edges != edited.loose_edges
        {
            return Err(SculptError::ChangedTopology);
        }
        if edited
            .positions
            .iter()
            .any(|position| !position.is_finite())
        {
            return Err(SculptError::InvalidEdit);
        }
        let offsets = self
            .proxy
            .positions
            .iter()
            .zip(&edited.positions)
            .zip(&self.source_vertices)
            .filter(|((base, edited), _)| base != edited)
            .map(|((base, edited), &vertex)| VertexOffset {
                vertex,
                offset: (edited.as_dvec3() - base.as_dvec3()).to_array(),
            })
            .collect();
        Ok(SculptProposal {
            origin: self.origin.clone(),
            offsets,
        })
    }

    /// Apply in a new GLB. The source stays untouched, including original binary
    /// accessors retained for any other mesh referencing the same position data.
    pub fn apply(
        &self,
        current_bytes: &[u8],
        current_revision: u64,
        proposal: &SculptProposal,
    ) -> Result<Vec<u8>, SculptError> {
        if proposal.origin != self.origin
            || current_revision != self.origin.revision
            || format!("{:016x}", fnv1a_64(current_bytes)) != self.origin.source_fingerprint
        {
            return Err(SculptError::Stale);
        }
        if proposal.offsets.is_empty() {
            return Ok(current_bytes.to_vec());
        }

        let mut positions = self.positions.clone();
        let mut previous = None;
        for edit in &proposal.offsets {
            if previous.is_some_and(|vertex| vertex >= edit.vertex)
                || self.source_vertices.binary_search(&edit.vertex).is_err()
                || edit.offset.iter().any(|value| !value.is_finite())
            {
                return Err(SculptError::InvalidEdit);
            }
            let position = &mut positions[edit.vertex as usize];
            *position = (position.as_dvec3() + bevy_math::DVec3::from_array(edit.offset)).as_vec3();
            if !position.is_finite() {
                return Err(SculptError::InvalidEdit);
            }
            previous = Some(edit.vertex);
        }
        self.write_positions(current_bytes, &positions)
    }

    fn write_positions(&self, bytes: &[u8], positions: &[Vec3]) -> Result<Vec<u8>, SculptError> {
        let mut glb = source_glb(bytes)?;
        let mut document: Value = serde_json::from_slice(&glb.json).map_err(invalid)?;
        let original_bin = glb.bin.as_deref().ok_or(SculptError::UnsupportedGeometry)?;
        let offset = original_bin.len().next_multiple_of(4);
        let data_len = positions.len() * 12;
        let length = offset
            .checked_add(data_len)
            .filter(|length| *length <= u32::MAX as usize)
            .ok_or_else(|| invalid("edited buffer exceeds GLB length"))?;
        let mut bin = Vec::with_capacity(length);
        bin.extend_from_slice(original_bin);
        bin.resize(offset, 0);
        let mut min = positions[0];
        let mut max = positions[0];
        for position in positions {
            min = min.min(*position);
            max = max.max(*position);
            for coordinate in position.to_array() {
                bin.extend_from_slice(&coordinate.to_le_bytes());
            }
        }
        document["buffers"][0]["byteLength"] = json!(bin.len());

        let views = document["bufferViews"]
            .as_array_mut()
            .ok_or_else(|| invalid("missing bufferViews"))?;
        let view = views.len();
        views.push(json!({
            "buffer":0, "byteOffset":offset, "byteLength":data_len, "target":34962
        }));
        let accessors = document["accessors"]
            .as_array_mut()
            .ok_or_else(|| invalid("missing accessors"))?;
        let accessor = accessors.len();
        accessors.push(json!({
            "bufferView":view, "componentType":5126, "count":positions.len(),
            "type":"VEC3", "min":min.to_array(), "max":max.to_array()
        }));
        let primitives = document["meshes"][self.origin.mesh]["primitives"]
            .as_array_mut()
            .ok_or_else(|| invalid("missing mesh primitives"))?;
        let original = primitives[self.origin.primitive]["attributes"]["POSITION"].clone();
        // Sibling material groups using the same vertex store retain shared
        // boundaries. Other meshes, even with the same accessor, are untouched.
        for primitive in primitives {
            if primitive["attributes"]["POSITION"] == original {
                primitive["attributes"]["POSITION"] = json!(accessor);
            }
        }

        glb.json = Cow::Owned(serde_json::to_vec(&document).map_err(invalid)?);
        if 28 + glb.json.len().next_multiple_of(4) + bin.len() > u32::MAX as usize {
            return Err(invalid("edited character exceeds GLB length"));
        }
        glb.bin = Some(Cow::Owned(bin));
        let _ = parse_gltf_from_slice_checked(&glb.json).map_err(invalid)?;
        glb.to_vec().map_err(invalid)
    }
}

fn source_glb(bytes: &[u8]) -> Result<Glb<'_>, SculptError> {
    let glb = parse_glb_from_slice_checked(bytes).map_err(invalid)?;
    let chunk_size = 20 + glb.json.len() + glb.bin.as_ref().map_or(0, |bin| 8 + bin.len());
    if chunk_size != bytes.len() {
        return Err(invalid("unexpected GLB chunks"));
    }
    Ok(glb)
}

fn validate_accessor(accessor: &gltf::Accessor<'_>, buffer_len: usize) -> Result<(), SculptError> {
    let view = accessor.view().ok_or(SculptError::UnsupportedGeometry)?;
    if accessor.sparse().is_some() {
        return Err(SculptError::UnsupportedGeometry);
    }
    let element = accessor.size();
    let stride = view.stride().unwrap_or(element);
    let end = accessor
        .count()
        .checked_sub(1)
        .and_then(|previous| previous.checked_mul(stride))
        .and_then(|previous| previous.checked_add(accessor.offset()))
        .and_then(|previous| previous.checked_add(element));
    if stride < element
        || end.is_none_or(|end| end > view.length())
        || view
            .offset()
            .checked_add(view.length())
            .is_none_or(|end| end > buffer_len)
    {
        return Err(invalid("invalid geometry accessor range"));
    }
    Ok(())
}

fn invalid(error: impl std::fmt::Display) -> SculptError {
    SculptError::InvalidSource(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        io::import_obj,
        sculpt_rig::{SculptBrush, SculptStroke, SymmetryAxes, apply_sculpt_stroke},
    };

    fn fixture() -> Vec<u8> {
        let mut bin = Vec::new();
        let mut views = Vec::new();
        let mut add_view = |bytes: Vec<u8>| {
            let offset = bin.len().next_multiple_of(4);
            let view = views.len();
            views.push(json!({"buffer":0, "byteOffset":offset, "byteLength":bytes.len()}));
            bin.resize(offset, 0);
            bin.extend(bytes);
            view
        };
        let encode = |values: &[f32]| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let position_view = add_view(encode(&[0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.]));
        let uv_view = add_view(encode(&[0.12345678, 0., 1., 0., 1., 1., 0., 1.]));
        let first_faces = add_view(vec![1, 2, 3]);
        let second_faces = add_view(vec![0, 1, 2]);
        let joint_view = add_view(vec![0; 16]);
        let weight_view = add_view(encode(&[1., 0., 0., 0.].repeat(4)));
        let morph_view = add_view(encode(&[0., 0., 0.125].repeat(4)));
        let image_view = add_view(vec![137, 80, 78, 71]);
        let section = |indices| {
            json!({
                "attributes":{"POSITION":0, "TEXCOORD_0":1,"JOINTS_0":4,"WEIGHTS_0":5},
                "indices":indices, "material":0, "targets":[{"POSITION":6}]
            })
        };
        let source = json!({
            "asset":{"version":"2.0"},
            "scene":0, "scenes":[{"nodes":[0,1,2]}],
            "nodes":[{"mesh":0,"skin":0,"weights":[0.25]},{"mesh":1,"skin":0},{"name":"Root"}],
            "meshes":[
                {"name":"Body","primitives":[section(2),section(3)],"extras":{"targetNames":["blink"]}},
                {"name":"Outfit","primitives":[section(3)]}
            ],
            "skins":[{"joints":[2]}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":views,
            "accessors":[
                {"bufferView":position_view,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                {"bufferView":uv_view,"componentType":5126,"count":4,"type":"VEC2"},
                {"bufferView":first_faces,"componentType":5121,"count":3,"type":"SCALAR"},
                {"bufferView":second_faces,"componentType":5121,"count":3,"type":"SCALAR"},
                {"bufferView":joint_view,"componentType":5121,"count":4,"type":"VEC4"},
                {"bufferView":weight_view,"componentType":5126,"count":4,"type":"VEC4"},
                {"bufferView":morph_view,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0.125],"max":[0,0,0.125]}
            ],
            "materials":[{"name":"Skin","pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
            "textures":[{"source":0}],
            "images":[{"bufferView":image_view,"mimeType":"image/png"}]
        });
        let source = serde_json::to_string(&source).unwrap().replace(
            r#""name":"Root""#,
            r#""name":"Root","extras":{"marker":0.123456789012345678901}"#,
        );
        Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(source.into_bytes()),
            bin: Some(Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap()
    }

    fn tissue_profile() -> foreplay_persona::secondary_motion::SecondaryMotionProfile {
        serde_json::from_value(json!({
            "version":1,
            "regions":[{
                "id":"glute_left", "anchor_node":2, "anchor_offset_m":[0,0,0],
                "frequency_hz":[4,4,4], "damping_ratio":[0.35,0.35,0.35],
                "max_offset_m":0.05,
                "targets":[{"node":0, "primitive":0, "weights":[{"vertex":1,"weight":0.75}]}]
            }]
        }))
        .unwrap()
    }

    #[test]
    fn persona_tissue_secondary_motion_attachment_preserves_geometry_and_existing_extras() {
        use foreplay_persona::secondary_motion::SECONDARY_MOTION_EXTRAS_KEY;

        let bytes = fixture();
        let mut glb = source_glb(&bytes).unwrap();
        let mut original: Value = serde_json::from_slice(&glb.json).unwrap();
        original["extras"] = json!({"groom":{"density":0.42},"other":[true,2]});
        glb.json = Cow::Owned(serde_json::to_vec(&original).unwrap());
        let source = glb.to_vec().unwrap();
        assert!(inspect_secondary_motion(&source).unwrap().is_none());

        let profile = tissue_profile();
        let edited = attach_secondary_motion(&source, &profile).unwrap();
        let reopened = source_glb(&edited).unwrap();
        assert_eq!(glb.bin, reopened.bin);
        let mut document: Value = serde_json::from_slice(&reopened.json).unwrap();
        let stored = document["extras"]
            .as_object_mut()
            .unwrap()
            .remove(SECONDARY_MOTION_EXTRAS_KEY)
            .unwrap();
        assert_eq!(stored, serde_json::to_value(&profile).unwrap());
        assert_eq!(document, original);
        assert_eq!(
            inspect_secondary_motion(&edited).unwrap().as_ref(),
            Some(&profile)
        );
        assert_eq!(attach_secondary_motion(&edited, &profile).unwrap(), edited);
    }

    #[test]
    fn persona_tissue_secondary_motion_attachment_rejects_invalid_scene_bindings() {
        let source = fixture();
        let mut profile = tissue_profile();
        profile.regions[0].anchor_node = 0;
        assert!(attach_secondary_motion(&source, &profile).is_err());
        profile.regions[0].anchor_node = 2;
        profile.regions[0].targets[0].weights[0].vertex = 4;
        assert!(attach_secondary_motion(&source, &profile).is_err());

        profile.regions[0].targets[0].weights[0].vertex = 1;
        let mut glb = source_glb(&source).unwrap();
        let mut document: Value = serde_json::from_slice(&glb.json).unwrap();
        document["scenes"] = json!([{"nodes":[1,2]}, {"nodes":[0,2]}]);
        glb.json = Cow::Owned(serde_json::to_vec(&document).unwrap());
        assert!(attach_secondary_motion(&glb.to_vec().unwrap(), &profile).is_err());
    }

    #[test]
    fn persona_sculpt_guide_edit_preserves_bound_topology_and_glb_bytes() {
        let source_bytes = fixture();
        let mut source = source_glb(&source_bytes).unwrap();
        let mut document: Value = serde_json::from_slice(&source.json).unwrap();
        document["extras"]["foreplayProceduralGroom"] = json!({
            "version":1, "body_density":0.85, "fringe_density":0.65,
            "bindings":[{
                "guide":{"cards":{"node":1, "primitive":0},"card":0},
                "triangle":{"surface":{"node":0,"primitive":0},"vertices":[1,2,3]},
                "weights":[0.5,0.3,0.2],
                "offset_m":[0,0,0]
            },{
                "guide":{"cards":{"node":1, "primitive":0},"card":1},
                "triangle":{"surface":{"node":0,"primitive":0},"vertices":[1,2,3]},
                "weights":[0.5,0.2,0.3],
                "offset_m":[0,0,0.001]
            }]
        });
        source.json = Cow::Owned(serde_json::to_vec(&document).unwrap());
        let source = source.to_vec().unwrap();
        let guides = groom_guides(&source).unwrap();
        let guide = guides[0].guide;
        let proposal = propose_groom_root(
            &source,
            9,
            GroomGuideAnchor {
                guide,
                offset_m: [0.0, 0.0, 0.004],
            },
        )
        .unwrap();
        let updated = apply_groom_root(&source, 9, &proposal).unwrap();
        let bin = source_glb(&source).unwrap().bin;
        let updated_glb = source_glb(&updated).unwrap();
        assert_eq!(updated_glb.bin, bin);
        let after: Value = serde_json::from_slice(&updated_glb.json).unwrap();
        document["extras"]["foreplayProceduralGroom"]["bindings"][0]["offset_m"] =
            json!([0.0_f32, 0.0, 0.004]);
        assert_eq!(after, document);
        assert!(matches!(
            apply_groom_root(&source, 10, &proposal),
            Err(SculptError::Stale)
        ));
        assert!(matches!(
            apply_groom_root(&updated, 9, &proposal),
            Err(SculptError::Stale)
        ));
        let invalid = propose_groom_root(
            &source,
            9,
            GroomGuideAnchor {
                guide,
                offset_m: [0.0, 0.0, 0.07],
            },
        );
        assert!(matches!(invalid, Err(SculptError::InvalidGroomOffset)));
        let noop = propose_groom_root(
            &source,
            9,
            GroomGuideAnchor {
                guide,
                offset_m: [0.0, 0.0, 0.0],
            },
        )
        .unwrap();
        assert_eq!(apply_groom_root(&source, 9, &noop).unwrap(), source);
    }

    #[test]
    fn persona_sculpt_preserves_rig_texture_and_unedited_mesh() {
        let source = fixture();
        let session = PersonaSculpt::open(&source, 0, 0, 3).unwrap();
        let candidates = PersonaSculpt::components(&source).unwrap();
        assert_eq!(candidates.len(), 3);
        assert_eq!(candidates[0].material_name.as_deref(), Some("Skin"));
        let mut mesh = import_obj(&session.checkout_obj()).unwrap();
        // Checkout keeps only vertices referenced by this material section.
        assert_eq!(mesh.positions.len(), 3);
        let before = session.propose(&mesh).unwrap();
        assert!(before.offsets.is_empty());
        assert_eq!(session.apply(&source, 3, &before).unwrap(), source);
        apply_sculpt_stroke(
            &mut mesh,
            &SculptStroke {
                brush: SculptBrush::Grab,
                hit_point: Vec3::X,
                hit_normal: Vec3::Z,
                radius: 0.25,
                strength: 1.0,
                symmetry: SymmetryAxes::none(),
                stroke_delta: Some(Vec3::Z * 0.125),
            },
        );

        let proposal = session.propose(&mesh).unwrap();
        assert_eq!(
            proposal.offsets,
            vec![VertexOffset {
                vertex: 1,
                offset: [0., 0., 0.125]
            }]
        );
        let edited = session.apply(&source, 3, &proposal).unwrap();
        let before = source_glb(&source).unwrap();
        let after = source_glb(&edited).unwrap();
        assert!(
            std::str::from_utf8(&after.json)
                .unwrap()
                .contains("0.123456789012345678901")
        );
        assert!(
            after
                .bin
                .as_deref()
                .unwrap()
                .starts_with(before.bin.as_deref().unwrap())
        );
        let before: Value = serde_json::from_slice(&before.json).unwrap();
        let after: Value = serde_json::from_slice(&after.json).unwrap();
        for section in ["nodes", "skins", "textures", "materials", "images"] {
            assert_eq!(before[section], after[section], "changed {section}");
        }
        assert_eq!(before["meshes"][1], after["meshes"][1]);
        assert_eq!(
            before["meshes"][0]["primitives"][0]["targets"],
            after["meshes"][0]["primitives"][0]["targets"]
        );
        assert_eq!(
            after["meshes"][0]["primitives"][0]["attributes"]["POSITION"],
            after["meshes"][0]["primitives"][1]["attributes"]["POSITION"]
        );
        let target = PersonaSculpt::open(&edited, 0, 0, 4).unwrap();
        let sibling = PersonaSculpt::open(&edited, 0, 1, 4).unwrap();
        let outfit = PersonaSculpt::open(&edited, 1, 0, 4).unwrap();
        assert_eq!(target.mesh().positions, mesh.positions);
        assert_eq!(sibling.mesh().positions[1], Vec3::new(1., 0., 0.125));
        assert_eq!(outfit.mesh().positions[1], Vec3::X);
        assert_eq!(outfit.mesh().faces[0].uvs[0], [0.12345678, 0.]);
    }

    #[test]
    fn persona_sculpt_rejects_stale_or_non_position_edits() {
        let source = fixture();
        let session = PersonaSculpt::open(&source, 0, 1, 3).unwrap();
        let mut mesh = session.mesh().clone();
        mesh.faces[0].verts.reverse();
        assert!(matches!(
            session.propose(&mesh),
            Err(SculptError::ChangedTopology)
        ));
        mesh = session.mesh().clone();
        mesh.faces[0].uvs[0][0] += 0.1;
        assert!(matches!(
            session.propose(&mesh),
            Err(SculptError::ChangedTopology)
        ));
        mesh = session.mesh().clone();
        mesh.positions[0].x = f32::NAN;
        assert!(matches!(
            session.propose(&mesh),
            Err(SculptError::InvalidEdit)
        ));
        mesh.positions[0].x = 0.125;
        let mut proposal = session.propose(&mesh).unwrap();
        let alternate = session.apply(&source, 3, &proposal).unwrap();
        assert!(matches!(
            session.apply(&source, 4, &proposal),
            Err(SculptError::Stale)
        ));
        assert!(matches!(
            session.apply(&alternate, 3, &proposal),
            Err(SculptError::Stale)
        ));
        proposal.offsets[0].vertex = 3;
        assert!(matches!(
            session.apply(&source, 3, &proposal),
            Err(SculptError::InvalidEdit)
        ));
    }

    #[test]
    fn persona_sculpt_rejects_invalid_container_without_panicking() {
        let mut source = fixture();
        source[8..12].copy_from_slice(&1_u32.to_le_bytes());
        assert!(matches!(
            PersonaSculpt::open(&source, 0, 0, 0),
            Err(SculptError::InvalidSource(_))
        ));

        // Wave-14 total_len < 12 witness (104 ^ 96 = 8 < 12) and truncated prefixes.
        let mut minimal = Vec::with_capacity(104);
        let json = br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"name":"Root"}]}"#;
        let padded = json.len().next_multiple_of(4) + 4;
        minimal.extend_from_slice(b"glTF");
        minimal.extend_from_slice(&2u32.to_le_bytes());
        minimal.extend_from_slice(&((12 + 8 + padded) as u32).to_le_bytes());
        minimal.extend_from_slice(&(padded as u32).to_le_bytes());
        minimal.extend_from_slice(b"JSON");
        minimal.extend_from_slice(json);
        while minimal.len() < 12 + 8 + padded {
            minimal.push(b' ');
        }
        assert_eq!(minimal.len(), 104);
        let mut mutated = minimal.clone();
        mutated[8] ^= 96;
        assert_eq!(
            u32::from_le_bytes([mutated[8], mutated[9], mutated[10], mutated[11]]),
            8
        );
        let profile = tissue_profile();
        assert!(matches!(
            PersonaSculpt::open(&mutated, 0, 0, 0),
            Err(SculptError::InvalidSource(_))
        ));
        assert!(matches!(
            PersonaSculpt::components(&mutated),
            Err(SculptError::InvalidSource(_))
        ));
        assert!(matches!(
            inspect_secondary_motion(&mutated),
            Err(SculptError::InvalidSource(_))
        ));
        assert!(matches!(
            attach_secondary_motion(&mutated, &profile),
            Err(SculptError::InvalidSource(_))
        ));

        // Truncated prefixes, chunk length overflow, bad version, bad chunk type, and chunkless header.
        for prefix_len in 0..=20 {
            assert!(PersonaSculpt::components(&minimal[..prefix_len]).is_err());
        }
        for total_len in [12u32, 13, 14, 15, 20, 108, u32::MAX] {
            let mut bad = minimal.clone();
            bad[8..12].copy_from_slice(&total_len.to_le_bytes());
            assert!(PersonaSculpt::open(&bad, 0, 0, 0).is_err());
        }
        for bad_chunk_len in [1u32, 88, u32::MAX - 3, u32::MAX] {
            let mut bad = minimal.clone();
            bad[12..16].copy_from_slice(&bad_chunk_len.to_le_bytes());
            assert!(PersonaSculpt::components(&bad).is_err());
        }
        let mut bad_version = minimal.clone();
        bad_version[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(PersonaSculpt::components(&bad_version).is_err());
        let mut bad_chunk_type = minimal.clone();
        bad_chunk_type[16..20].copy_from_slice(b"BIN\0");
        assert!(PersonaSculpt::components(&bad_chunk_type).is_err());

        // Hostile JSON chunks: `b"glTF"` magic with total_len < 12, and OOB POSITION/animation links.
        let hostile_json_payloads: &[&[u8]] = &[
            b"glTF\x02\x00\x00\x00\x04\x00\x00\x00",
            br#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":9}}]}]}"#,
            br#"{"asset":{"version":"2.0"},"animations":[{"samplers":[{"input":0,"output":0}],"channels":[{"sampler":0,"target":{"node":7,"path":"translation"}}]}]}"#,
        ];
        for payload in hostile_json_payloads {
            let mut glb_json = payload.to_vec();
            while !glb_json.len().is_multiple_of(4) {
                glb_json.push(b' ');
            }
            let total = (20 + glb_json.len()) as u32;
            let mut hostile = Vec::with_capacity(total as usize);
            hostile.extend_from_slice(b"glTF");
            hostile.extend_from_slice(&2u32.to_le_bytes());
            hostile.extend_from_slice(&total.to_le_bytes());
            hostile.extend_from_slice(&(glb_json.len() as u32).to_le_bytes());
            hostile.extend_from_slice(b"JSON");
            hostile.extend_from_slice(&glb_json);
            assert!(PersonaSculpt::components(&hostile).is_err());
            assert!(PersonaSculpt::open(&hostile, 0, 0, 0).is_err());
            assert!(inspect_secondary_motion(&hostile).is_err());
            assert!(attach_secondary_motion(&hostile, &profile).is_err());
        }
    }
}
