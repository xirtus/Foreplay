// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A local commercial DCC package pair to a skinned LOD0 glTF preview.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::path::{Component, Path};

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::dna_v28::{DnaV28Document, DnaV28Error};
use crate::dna_v28_eval::{DnaV28EvalError, DnaV28Evaluator};
use crate::dna_v28_skin::{DnaV28SkinError, skin_dna_v28, to_preview_meters};
use crate::mhpkg::{MhpkgArchiveIndex, MhpkgError, MhpkgInspection};
use crate::mhpkg_plan::{MhpkgCharacterPlan, MhpkgDnaRole};

mod skin;

use skin::{NECK_CLIP, PreviewRig};

const MAX_DNA_BYTES: usize = 128 * 1024 * 1024;
const MAX_MAP_BYTES: usize = 32 * 1024 * 1024;
const MAX_BINARY_BYTES: usize = 224 * 1024 * 1024;
const MAX_MANIFEST_BYTES: usize = 64 * 1024;
const MAX_ZIP_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ZIP_ENTRIES: usize = 4096;

const FACIAL_TARGETS: &[(&str, &[&str])] = &[
    ("Blink both", &["eyeBlinkL", "eyeBlinkR"]),
    ("Jaw open", &["jawOpen"]),
    ("Gaze left", &["eyeLookLeftL", "eyeLookLeftR"]),
    ("Gaze right", &["eyeLookRightL", "eyeLookRightR"]),
    ("Gaze up", &["eyeLookUpL", "eyeLookUpR"]),
    ("Gaze down", &["eyeLookDownL", "eyeLookDownR"]),
];

#[derive(Debug, Error)]
pub enum DccError {
    #[error("{path}: {error}")]
    File { path: String, error: io::Error },
    #[error("DCC path must be a regular file within its import folder: {0}")]
    Path(String),
    #[error("{0} exceeds the DCC import size limit")]
    Limit(String),
    #[error("invalid DCC material manifest: {0}")]
    Manifest(#[from] serde_json::Error),
    #[error("{part} DNA: {error}")]
    Dna {
        part: &'static str,
        error: DnaV28Error,
    },
    #[error(transparent)]
    Evaluation(#[from] DnaV28EvalError),
    #[error(transparent)]
    Skin(#[from] DnaV28SkinError),
    #[error("{0} DNA must use metres or centimetres with ±X, +Y, +Z axes")]
    Basis(&'static str),
    #[error("{0} DNA has no usable LOD0 mesh")]
    NoGeometry(&'static str),
    #[error("invalid vertex data in DCC mesh {0}")]
    Mesh(String),
    #[error("invalid neutral bind transform for {part} joint {joint}")]
    Joint { part: &'static str, joint: String },
    #[error("DCC material specifies an unknown LOD0 mesh {0}")]
    UnknownMesh(String),
    #[error("DCC material image must be a PNG with dimensions up to 4096 × 4096: {0}")]
    Image(String),
    #[error("package must contain one unambiguous indexed DNA stream for the {0} role")]
    PackagePair(&'static str),
    #[error(transparent)]
    Package(#[from] MhpkgError),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error("DCC ZIP must contain a single head.dna and body.dna in the same folder")]
    ZipPair,
}

#[derive(Debug, Serialize)]
pub struct DccReport {
    /// Head DNA version. Kept as `version` in the JSON report for callers.
    pub version: [u16; 2],
    pub body_version: [u16; 2],
    pub head_lods: u16,
    pub body_lods: u16,
    pub head_joints: usize,
    pub body_joints: usize,
    pub meshes: Vec<DccMeshReport>,
    pub face_controls: Vec<String>,
    pub source_face_blend_shape_channels: usize,
    pub body_pose_clips: Vec<&'static str>,
    pub shared_bind_joints: usize,
    pub assembly_warning: Option<&'static str>,
    pub omitted_shader_meshes: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct DccMeshReport {
    pub name: String,
    pub vertices: usize,
    pub triangles: usize,
    pub texture_roles: Vec<&'static str>,
}

#[derive(Debug)]
pub struct DccPreview {
    pub glb: Vec<u8>,
    pub report: DccReport,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaterialManifest {
    meshes: BTreeMap<String, MaterialFiles>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaterialFiles {
    base_color: Option<String>,
    normal: Option<String>,
    metallic_roughness: Option<String>,
    alpha_cutoff: Option<f32>,
}

fn file_error(path: &Path, error: io::Error) -> DccError {
    DccError::File {
        path: path.display().to_string(),
        error,
    }
}

fn read_file(path: &Path, limit: usize) -> Result<Vec<u8>, DccError> {
    let file = File::open(path).map_err(|error| file_error(path, error))?;
    let metadata = file.metadata().map_err(|error| file_error(path, error))?;
    if !metadata.is_file() {
        return Err(DccError::Path(path.display().to_string()));
    }
    if metadata.len() > limit as u64 {
        return Err(DccError::Limit(path.display().to_string()));
    }
    let mut data = Vec::new();
    file.take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|error| file_error(path, error))?;
    if data.len() > limit {
        return Err(DccError::Limit(path.display().to_string()));
    }
    Ok(data)
}

fn local_path(root: &Path, relative: &str) -> Result<std::path::PathBuf, DccError> {
    let path = Path::new(relative);
    if relative.contains(['\\', ':'])
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(DccError::Path(relative.into()));
    }
    let path = root.join(path);
    let canonical = fs::canonicalize(&path).map_err(|error| file_error(&path, error))?;
    if !canonical.starts_with(root) || !canonical.is_file() {
        return Err(DccError::Path(relative.into()));
    }
    Ok(canonical)
}

fn decode(part: &'static str, bytes: &[u8]) -> Result<DnaV28Document, DccError> {
    let document =
        DnaV28Document::parse_creator_dcc(bytes).map_err(|error| DccError::Dna { part, error })?;
    let axis = &document.descriptor.coordinate_system;
    if axis.x > 1 || axis.y != 2 || axis.z != 4 || document.descriptor.translation_unit > 1 {
        return Err(DccError::Basis(part));
    }
    Ok(document)
}

/// Imports a commercial DCC folder containing `head.dna` and `body.dna`. Optional
/// `persona-materials.json` binds exported PNG maps by exact DNA mesh name.
/// Originals are read only. Returned bytes are a self-contained GLB with
/// LOD0 DNA skins and baked facial targets.
pub fn import_dcc(root: &Path) -> Result<DccPreview, DccError> {
    let root = fs::canonicalize(root).map_err(|error| file_error(root, error))?;
    import_dna_files(
        &local_path(&root, "head.dna")?,
        &local_path(&root, "body.dna")?,
        &root,
    )
}

/// Reads the exact DNA pair from a local commercial DCC ZIP without extracting any
/// archive member to disk. Explicit material bindings use the folder path.
pub fn import_dcc_zip(path: &Path) -> Result<DccPreview, DccError> {
    let file = File::open(path).map_err(|error| file_error(path, error))?;
    let metadata = file.metadata().map_err(|error| file_error(path, error))?;
    if !metadata.is_file() {
        return Err(DccError::Path(path.display().to_string()));
    }
    if metadata.len() > MAX_ZIP_BYTES {
        return Err(DccError::Limit(path.display().to_string()));
    }
    let mut archive = zip::ZipArchive::new(file)?;
    if archive.len() > MAX_ZIP_ENTRIES {
        return Err(DccError::Limit("DCC ZIP entry count".into()));
    }
    let mut head = None;
    let mut body = None;
    for index in 0..archive.len() {
        let entry = archive.by_index_data(index)?;
        if entry.is_dir() {
            continue;
        }
        let entry_name = entry.name()?;
        let name = entry
            .enclosed_name()
            .filter(|name| {
                name.components()
                    .all(|part| matches!(part, Component::Normal(_)))
            })
            .ok_or_else(|| DccError::Path(entry_name.into_owned()))?;
        let target = match name.file_name().and_then(|name| name.to_str()) {
            Some("head.dna") => &mut head,
            Some("body.dna") => &mut body,
            _ => continue,
        };
        if target.is_some()
            || entry
                .unix_mode()
                .is_some_and(|mode| mode & 0o170000 == 0o120000)
        {
            return Err(DccError::ZipPair);
        }
        if entry.size() > MAX_DNA_BYTES as u64 {
            return Err(DccError::Limit(name.display().to_string()));
        }
        drop(entry);
        let mut bytes = Vec::new();
        archive
            .by_index(index)?
            .take(MAX_DNA_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| file_error(&name, error))?;
        if bytes.len() > MAX_DNA_BYTES {
            return Err(DccError::Limit(name.display().to_string()));
        }
        *target = Some((name.parent().ok_or(DccError::ZipPair)?.to_owned(), bytes));
    }
    match (head, body) {
        (Some((head_folder, head)), Some((body_folder, body))) if head_folder == body_folder => {
            import_preview(&head, &body, None)
        }
        _ => Err(DccError::ZipPair),
    }
}

/// Reads an explicitly selected DNA pair with the same file budgets as a
/// commercial DCC folder.
pub fn import_dna_files(head: &Path, body: &Path, root: &Path) -> Result<DccPreview, DccError> {
    let head = read_file(head, MAX_DNA_BYTES)?;
    let body = read_file(body, MAX_DNA_BYTES)?;
    import_with_materials(&head, &body, root)
}

/// Imports selected head and body streams with optional PNGs under the
/// material directory. Use for a pair extracted from an authorized export.
pub fn import_with_materials(
    head: &[u8],
    body: &[u8],
    root: &Path,
) -> Result<DccPreview, DccError> {
    import_preview(head, body, Some(root))
}

/// Builds a clay preview directly from the validated DNA pair in a local MHPKG.
/// Package materials, hair and garments remain separate inspection records.
pub fn import_package_preview(
    reader: &mut (impl Read + Seek),
    inspection: &MhpkgInspection,
) -> Result<DccPreview, DccError> {
    let plan = MhpkgCharacterPlan::from_inspection(inspection);
    let archive = MhpkgArchiveIndex::open(reader)?;
    let mut extract = |role, label| {
        let mut assets = plan.dna_assets.iter().filter(|asset| asset.role == role);
        let asset = assets.next().ok_or(DccError::PackagePair(label))?;
        let path = asset.asset.path.as_str();
        let mut streams = inspection
            .dna_streams
            .iter()
            .filter(|stream| stream.asset_path == path);
        let stream = streams.next().ok_or(DccError::PackagePair(label))?;
        if assets.next().is_some() || streams.next().is_some() {
            return Err(DccError::PackagePair(label));
        }
        let entry = archive.entry(path).ok_or(DccError::PackagePair(label))?;
        if entry.uncompressed_size > MAX_DNA_BYTES as u64 {
            return Err(DccError::Limit(path.into()));
        }
        let bytes = archive.read_entry(reader, path)?;
        let end = stream
            .offset
            .checked_add(stream.byte_len)
            .ok_or(DccError::PackagePair(label))?;
        Ok(bytes
            .get(stream.offset..end)
            .ok_or(DccError::PackagePair(label))?
            .to_vec())
    };
    let head = extract(MhpkgDnaRole::Face, "face")?;
    let body = extract(MhpkgDnaRole::Body, "body")?;
    let mut preview = import_preview(&head, &body, None)?;
    preview.report.assembly_warning = Some(if preview.report.shared_bind_joints == 0 {
        "Package DNA may describe dependencies. These head and body binds differ. Export the character DNA from the commercial character authoring tool for the authored assembly."
    } else {
        "Package DNA may describe dependencies. Export the character DNA from the commercial character authoring tool to confirm the authored assembly."
    });
    Ok(preview)
}

fn import_preview(head: &[u8], body: &[u8], root: Option<&Path>) -> Result<DccPreview, DccError> {
    if head.len().max(body.len()) > MAX_DNA_BYTES {
        return Err(DccError::Limit("DNA stream".into()));
    }
    let head = decode("Head", head)?;
    let body = decode("Body", body)?;
    let root = root
        .map(|path| fs::canonicalize(path).map_err(|error| file_error(path, error)))
        .transpose()?;
    let manifest = if let Some(root) = &root {
        match local_path(root, "persona-materials.json") {
            Ok(path) => serde_json::from_slice(&read_file(&path, MAX_MANIFEST_BYTES)?)?,
            Err(DccError::File { error, .. }) if error.kind() == io::ErrorKind::NotFound => {
                MaterialManifest::default()
            }
            Err(error) => return Err(error),
        }
    } else {
        MaterialManifest::default()
    };
    let mut report = DccReport {
        version: head.version,
        body_version: body.version,
        head_lods: head.descriptor.lod_count,
        body_lods: body.descriptor.lod_count,
        head_joints: head.definition.joint_names.len(),
        body_joints: body.definition.joint_names.len(),
        meshes: Vec::new(),
        face_controls: Vec::new(),
        source_face_blend_shape_channels: head.definition.blend_shape_channel_names.len(),
        body_pose_clips: Vec::new(),
        shared_bind_joints: 0,
        assembly_warning: None,
        omitted_shader_meshes: Vec::new(),
    };
    let mut builder = PreviewGlb::default();
    let evaluator = DnaV28Evaluator::new(&head)?;
    let neutral_raw = vec![0.0; head.definition.raw_control_names.len()];
    let neutral_evaluation = evaluator.evaluate_lod(&neutral_raw, 0)?;
    let neutral_head = skin_dna_v28(&head, Some(&neutral_evaluation), 0)?;
    let mut evaluations = Vec::new();
    for &(label, inputs) in FACIAL_TARGETS {
        let control_indices = inputs
            .iter()
            .map(|name| {
                let raw = format!("CTRL_expressions.{name}");
                head.definition
                    .raw_control_names
                    .iter()
                    .position(|name| name == &raw)
            })
            .collect::<Option<Vec<_>>>();
        if let Some(indices) = control_indices {
            let mut raw = neutral_raw.clone();
            for index in indices {
                raw[index] = 1.0;
            }
            let evaluation = evaluator.evaluate_lod(&raw, 0)?;
            evaluations.push(skin_dna_v28(&head, Some(&evaluation), 0)?);
            report.face_controls.push(label.into());
        }
    }

    for (part, document) in [("Head", &head), ("Body", &body)] {
        let first = builder.meshes.len();
        let mut rig = PreviewRig::new(part, document)?;
        let mut facial_primitives = Vec::new();
        let geom = document
            .geometry
            .as_ref()
            .ok_or(DccError::NoGeometry(part))?;
        let lod = document
            .definition
            .lod_mesh_mapping
            .indices_for_lod(0)
            .ok_or(DccError::NoGeometry(part))?;
        for &mesh_index in lod {
            let index = usize::from(mesh_index);
            let mesh = geom.meshes.get(index).ok_or(DccError::NoGeometry(part))?;
            if mesh.vertex_layouts.is_empty() || mesh.faces.is_empty() {
                continue;
            }
            let name = document
                .definition
                .mesh_names
                .get(index)
                .ok_or(DccError::NoGeometry(part))?;
            let lower_name = name.to_ascii_lowercase();
            if ["eyeshell_", "eyeedge_", "saliva_"]
                .iter()
                .any(|prefix| lower_name.starts_with(prefix))
                || lower_name.starts_with("eyelashes_")
                    && !manifest.meshes.get(name).is_some_and(|material| {
                        material.base_color.is_some() && material.alpha_cutoff.is_some()
                    })
            {
                report.omitted_shader_meshes.push(name.clone());
                continue;
            }
            let invalid = || DccError::Mesh(name.clone());
            let source_positions = to_preview_meters(document, &mesh.positions);
            let mut positions = Vec::with_capacity(mesh.vertex_layouts.len());
            let mut normals = Vec::with_capacity(mesh.vertex_layouts.len());
            let mut uvs = Vec::with_capacity(mesh.vertex_layouts.len());
            for layout in &mesh.vertex_layouts {
                let position = source_positions
                    .get(layout.position_index as usize)
                    .ok_or_else(invalid)?;
                let mut normal = *mesh
                    .normals
                    .get(layout.normal_index as usize)
                    .ok_or_else(invalid)?;
                if document.descriptor.coordinate_system.x == 0 {
                    normal[0] = -normal[0];
                }
                let normal = Vec3::from_array(normal)
                    .try_normalize()
                    .ok_or_else(invalid)?;
                let &[u, v] = mesh
                    .texture_coordinates
                    .get(layout.texture_coordinate_index as usize)
                    .ok_or_else(invalid)?;
                if !position.iter().all(|f| f.is_finite()) || !u.is_finite() || !v.is_finite() {
                    return Err(invalid());
                }
                positions.push(*position);
                normals.push(normal.to_array());
                uvs.push([u, 1.0 - v]);
            }
            let indices = triangulate(&positions, &normals, &mesh.faces).ok_or_else(invalid)?;
            if indices.is_empty() {
                continue;
            }

            let position = builder.float_accessor(&positions, true)?;
            let normal = builder.float_accessor(&normals, false)?;
            let uv = builder.float_accessor(&uvs, false)?;
            let index_accessor = builder.index_accessor(&indices)?;
            let mut primitive = json!({"attributes":{"POSITION":position,"NORMAL":normal,"TEXCOORD_0":uv}, "indices":index_accessor});
            rig.add_attributes(&mut builder, &mut primitive["attributes"], mesh, name)?;
            primitive["extras"] = json!({"sourceMeshName":name});
            let mut targets = Vec::new();
            if part == "Head" {
                // Deltas between evaluations keep the authored bind shape and
                // avoid accumulating the rig's zero-control offset per slider.
                let neutral = neutral_head
                    .meshes
                    .iter()
                    .find(|mesh| mesh.mesh_index == mesh_index)
                    .ok_or_else(invalid)?;
                let neutral = to_preview_meters(document, &neutral.positions);
                for evaluation in &evaluations {
                    let target = evaluation
                        .meshes
                        .iter()
                        .find(|mesh| mesh.mesh_index == mesh_index)
                        .ok_or_else(invalid)?;
                    let posed = to_preview_meters(document, &target.positions);
                    let deltas = mesh
                        .vertex_layouts
                        .iter()
                        .map(|layout| {
                            let position = posed
                                .get(layout.position_index as usize)
                                .ok_or_else(invalid)?;
                            let base = neutral
                                .get(layout.position_index as usize)
                                .ok_or_else(invalid)?;
                            Ok((Vec3::from_array(*position) - Vec3::from_array(*base)).to_array())
                        })
                        .collect::<Result<Vec<_>, DccError>>()?;
                    targets.push(json!({"POSITION":builder.float_accessor(&deltas, true)?}));
                }
                if !targets.is_empty() {
                    primitive["targets"] = json!(targets);
                }
            }

            let roles = if let Some((files, root)) = manifest.meshes.get(name).zip(root.as_deref())
            {
                builder.material(&mut primitive, name, files, root)?
            } else {
                Vec::new()
            };
            report.meshes.push(DccMeshReport {
                name: name.clone(),
                vertices: positions.len(),
                triangles: indices.len() / 3,
                texture_roles: roles,
            });

            if part == "Head" {
                facial_primitives.push(primitive);
            } else {
                builder
                    .meshes
                    .push(json!({"name":name,"primitives":[primitive]}));
            }
        }
        if !facial_primitives.is_empty() {
            let mut facial_mesh = json!({"name":"Head","primitives":facial_primitives});
            if !report.face_controls.is_empty() {
                facial_mesh["weights"] = json!(vec![0.0; report.face_controls.len()]);
                facial_mesh["extras"] = json!({"targetNames":report.face_controls});
            }
            builder.meshes.push(facial_mesh);
        }
        if builder.meshes.len() == first {
            return Err(DccError::NoGeometry(part));
        }
        if let Some(clip) = rig.pose_clip_name() {
            report.body_pose_clips.push(clip);
        }
        builder.rigs.push((first..builder.meshes.len(), rig));
    }
    for name in manifest.meshes.keys() {
        if !report.meshes.iter().any(|mesh| &mesh.name == name) {
            return Err(DccError::UnknownMesh(name.clone()));
        }
    }
    let glb = builder.finish(&mut report)?;
    Ok(DccPreview { glb, report })
}

fn triangulate(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    faces: &[crate::dna_v28::DnaV28Face],
) -> Option<Vec<u32>> {
    let mut output = Vec::new();
    let mut alignment = 0_i64;
    for face in faces {
        let Some((&first, edges)) = face.layout_indices.split_first() else {
            continue;
        };
        for edge in edges.windows(2) {
            let triangle = [first, edge[0], edge[1]];
            let [a, b, c] =
                triangle.map(|index| positions.get(index as usize).copied().map(Vec3::from_array));
            let (a, b, c) = (a?, b?, c?);
            let authored = triangle
                .iter()
                .map(|&index| Vec3::from_array(normals[index as usize]))
                .sum::<Vec3>();
            let agreement = (b - a).cross(c - a).dot(authored);
            if agreement.abs() > 1e-12 {
                alignment += if agreement > 0.0 { 1 } else { -1 };
            }
            output.extend(triangle);
        }
    }
    if alignment < 0 {
        for triangle in output.chunks_exact_mut(3) {
            triangle.swap(1, 2);
        }
    }
    Some(output)
}

#[derive(Default)]
struct PreviewGlb {
    binary: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    meshes: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    materials: Vec<Value>,
    rigs: Vec<(std::ops::Range<usize>, PreviewRig)>,
}

impl PreviewGlb {
    fn view(&mut self, data: &[u8]) -> Result<usize, DccError> {
        let padded_offset = (self.binary.len() + 3) & !3;
        if data.len() > MAX_BINARY_BYTES.saturating_sub(padded_offset) {
            return Err(DccError::Limit("preview GLB".into()));
        }
        self.binary.resize(padded_offset, 0);
        let index = self.views.len();
        self.views
            .push(json!({"buffer":0,"byteOffset":padded_offset,"byteLength":data.len()}));
        self.binary.extend(data);
        Ok(index)
    }

    fn float_accessor<const N: usize>(
        &mut self,
        values: &[[f32; N]],
        bounds: bool,
    ) -> Result<usize, DccError> {
        let data = values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let view = self.view(&data)?;
        let shape = match N {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            16 => "MAT4",
            _ => unreachable!("unsupported preview accessor shape"),
        };
        let mut metadata =
            json!({"bufferView":view,"componentType":5126,"count":values.len(),"type":shape});
        if bounds {
            let (mut low, mut high) = ([f32::INFINITY; N], [f32::NEG_INFINITY; N]);
            for value in values {
                for axis in 0..N {
                    if !value[axis].is_finite() {
                        return Err(DccError::Mesh("non-finite position or target".into()));
                    }
                    low[axis] = low[axis].min(value[axis]);
                    high[axis] = high[axis].max(value[axis]);
                }
            }
            metadata["min"] = json!(&low[..]);
            metadata["max"] = json!(&high[..]);
        }
        let index = self.accessors.len();
        self.accessors.push(metadata);
        Ok(index)
    }

    fn index_accessor(&mut self, indices: &[u32]) -> Result<usize, DccError> {
        let bytes = indices
            .iter()
            .flat_map(|index| index.to_le_bytes())
            .collect::<Vec<_>>();
        let view = self.view(&bytes)?;
        let accessor = self.accessors.len();
        self.accessors.push(
            json!({"bufferView":view,"componentType":5125,"count":indices.len(),"type":"SCALAR"}),
        );
        Ok(accessor)
    }

    fn png(&mut self, root: &Path, path: &str) -> Result<Value, DccError> {
        let data = read_file(&local_path(root, path)?, MAX_MAP_BYTES)?;
        if !data.starts_with(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")
            || data.len() < 33
            || data[16..24]
                .chunks_exact(4)
                .any(|value| !(1..=4096).contains(&u32::from_be_bytes(value.try_into().unwrap())))
        {
            return Err(DccError::Image(path.into()));
        }
        let image = self.images.len();
        let view = self.view(&data)?;
        self.images
            .push(json!({"bufferView":view,"mimeType":"image/png"}));
        let texture = self.textures.len();
        self.textures.push(json!({"source":image}));
        Ok(json!({"index":texture}))
    }

    fn material(
        &mut self,
        primitive: &mut Value,
        name: &str,
        files: &MaterialFiles,
        root: &Path,
    ) -> Result<Vec<&'static str>, DccError> {
        let mut material =
            json!({"name":name,"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":0.65}});
        let mut roles = Vec::new();
        if let Some(path) = &files.base_color {
            material["pbrMetallicRoughness"]["baseColorTexture"] = self.png(root, path)?;
            roles.push("base_color");
        }
        if let Some(path) = &files.normal {
            material["normalTexture"] = self.png(root, path)?;
            roles.push("normal");
        }
        if let Some(path) = &files.metallic_roughness {
            material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = self.png(root, path)?;
            material["pbrMetallicRoughness"]["roughnessFactor"] = json!(1.0);
            roles.push("metallic_roughness");
        }
        if let Some(cutoff) = files.alpha_cutoff {
            if !(0.0..=1.0).contains(&cutoff) {
                return Err(DccError::Mesh(format!("{name}: invalid alpha cutoff")));
            }
            material["alphaMode"] = json!("MASK");
            material["alphaCutoff"] = json!(cutoff);
        }
        primitive["material"] = json!(self.materials.len());
        self.materials.push(material);
        Ok(roles)
    }

    fn finish(mut self, report: &mut DccReport) -> Result<Vec<u8>, DccError> {
        let mut nodes = (0..self.meshes.len())
            .map(|i| json!({"mesh":i,"name":self.meshes[i]["name"]}))
            .collect::<Vec<_>>();
        let mut scene_nodes = (0..nodes.len()).collect::<Vec<_>>();
        let [(head_meshes, head), (body_meshes, body)] =
            <[_; 2]>::try_from(std::mem::take(&mut self.rigs))
                .ok()
                .expect("one head and one body");
        let shared = head.shared_binds(&body);
        if let Some(joints) = &shared {
            report.shared_bind_joints = joints.iter().flatten().count();
            report.body_pose_clips.push(NECK_CLIP);
        } else {
            report.assembly_warning = Some(
                "Head and body bind transforms differ. Persona preserved the two rigs separately.",
            );
        }
        let (body_nodes, body_skin) = body.append(&mut self, &mut nodes, &mut scene_nodes, None)?;
        let (_, head_skin) = head.append(
            &mut self,
            &mut nodes,
            &mut scene_nodes,
            shared.as_deref().map(|joints| (&body_nodes, joints)),
        )?;
        let animations = body.animation(&mut self, &body_nodes, shared.is_some())?;
        let skins = [head_skin, body_skin];
        for (mesh_ids, skin) in [(head_meshes, 0), (body_meshes, 1)] {
            for mesh in mesh_ids {
                nodes[mesh]["skin"] = json!(skin);
            }
        }
        self.binary.resize((self.binary.len() + 3) & !3, 0);
        let mut root = json!({
            "asset":{"version":"2.0","generator":"Persona commercial DCC preview"},
            "scene":0, "scenes":[{"nodes":scene_nodes}],
            "nodes":nodes, "skins":skins, "meshes":self.meshes, "buffers":[{"byteLength":self.binary.len()}],
            "bufferViews":self.views, "accessors":self.accessors,
        });
        if !animations.is_empty() {
            root["animations"] = json!(animations);
        }
        if !self.images.is_empty() {
            root["images"] = json!(self.images);
            root["textures"] = json!(self.textures);
        }
        if !self.materials.is_empty() {
            root["materials"] = json!(self.materials);
        }
        let mut data = serde_json::to_vec(&root)?;
        data.resize((data.len() + 3) & !3, b' ');
        let total = 28 + data.len() + self.binary.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend(b"glTF");
        glb.extend(2_u32.to_le_bytes());
        glb.extend((total as u32).to_le_bytes());
        glb.extend((data.len() as u32).to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(data);
        glb.extend((self.binary.len() as u32).to_le_bytes());
        glb.extend(b"BIN\0");
        glb.extend(self.binary);
        Ok(glb)
    }
}
