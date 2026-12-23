// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shared (MPL-2.0) rest-pose body base for `body_controls` evaluation.
//!
//! [`evaluate_body_controls`] works on a [`BodyControlBase`]: rest-pose
//! vertices in metres plus their reference anthropometry. The documented
//! base in this workspace is the Apache-2.0 MHR v1.2.2 Full Body Starter GLB
//! (`MHR Full Body Starter.glb`, 19,455 rest-pose vertices, 36,874
//! triangles). Both the single-mesh, single-primitive POSITION/NORMAL/
//! TEXCOORD_0/index layout and the reference anthropometry
//! (`BodyMeasurements::default()`) match what the Studio preview evaluates.
//!
//! This module is deliberately read-only and dependency-light so a runtime
//! crate can use the same base the Editor preview uses without depending on
//! the GPL editor crate. It parses the GLB itself with bounds-checked accessor
//! spans; it never executes the source and never writes to it.
//!
//! The canonical starter geometry is identified by
//! [`MHR_STARTER_POSITION_SHA256`] / [`MHR_STARTER_INDICES_SHA256`] over the
//! accessor values, so a consumer can reject an unrelated mesh before
//! applying body-control displacements to it. [`BodyControlBaseMesh::load`]
//! and [`BodyControlBaseMesh::from_glb_bytes`] are generic over a single
//! primitive triangle mesh; [`BodyControlBaseMesh::is_documented_mhr_starter`]
//! is the opt-in canonical identity check.
//!
//! [`BodyControlBaseMesh::find_documented_mhr_starter`] additionally locates
//! the canonical body primitive inside a multi-mesh / multi-primitive GLB (for
//! example `MHR Full Body Starter - Studio Shorts.glb`) by matching the
//! POSITION and index digests. Other primitives stay untouched by this reader;
//! [`BodyControlBaseMesh::nearest_vertex_displacements`] offers the optional
//! approximate rest-vertex displacement transfer used for attached garments.

use std::{
    fs,
    path::{Path, PathBuf},
};

use bevy_math::{Vec2, Vec3};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::body_controls::{
    BodyControlBase, BodyControlEvaluation, BodyControlState, evaluate_body_controls,
};
use crate::body_mhr::BodyMeasurements;

/// Canonical file name of the MHR v1.2.2 Full Body Starter rest-pose GLB.
pub const MHR_STARTER_FILE_NAME: &str = "MHR Full Body Starter.glb";

/// Environment override for the local MHR starter path.
pub const MHR_STARTER_ENV: &str = "FOREPLAY_PERSONA_MHR_STARTER";

/// Read cap for a body base GLB. The starter is ~9.2 MB.
pub const MAX_STARTER_GLB_BYTES: u64 = 64 * 1024 * 1024;

/// Upper bound on body base vertex count (the starter has 19,455).
pub const MAX_BODY_BASE_VERTICES: usize = 500_000;

/// Upper bound on body base index count (the starter has 110,622).
pub const MAX_BODY_BASE_INDICES: usize = 1_500_000;

/// Number of rest-pose vertices in the MHR v1.2.2 starter body mesh.
pub const MHR_STARTER_VERTEX_COUNT: usize = 19_455;

/// Number of triangles in the MHR v1.2.2 starter body mesh.
pub const MHR_STARTER_TRIANGLE_COUNT: usize = 36_874;

/// SHA-256 of the starter `POSITION` values as little-endian `f32` triples in
/// accessor order.
pub const MHR_STARTER_POSITION_SHA256: &str =
    "c3a8ed7dae194804a3384fd59c900895658c0ab0f405b57934ff2137e5259640";

/// SHA-256 of the starter triangle indices widened to little-endian `u32` in
/// accessor order (`110,622` values).
pub const MHR_STARTER_INDICES_SHA256: &str =
    "b061ad310a82895683b6991a441f8a6231d407c50123cf300290ac4fb1589293";

const GLB_JSON_CHUNK: u32 = 0x4E4F_534A;
const GLB_BIN_CHUNK: u32 = 0x004E_4942;

/// The canonical MHR v1.2.2 Full Body Starter body primitive found inside a
/// (possibly multi-mesh / multi-primitive) GLB.
#[derive(Clone, Debug)]
pub struct LocatedBodyControlBase {
    /// glTF mesh index containing the canonical body primitive.
    pub mesh_index: usize,
    /// Primitive index inside [`Self::mesh_index`].
    pub primitive_index: usize,
    /// The canonical rest-pose body base parsed from that primitive.
    pub base: BodyControlBaseMesh,
}

/// One loaded single-primitive rest-pose body mesh and its evaluation base.
///
/// The `POSITION` values are in metres, Y-up, in accessor order (same
/// convention as the MHR starter and the Studio preview). Node transforms,
/// materials, skin weights and morph targets are intentionally not part of
/// this base: body controls deform the neutral rest vertices.
#[derive(Clone, Debug)]
pub struct BodyControlBaseMesh {
    source_path: PathBuf,
    source_bytes: usize,
    mesh_name: String,
    indices: Vec<u32>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    body: BodyControlBase,
}

impl BodyControlBaseMesh {
    /// Loads a local rest-pose body GLB read-only.
    ///
    /// The path is canonicalised, must be a regular `.glb` file within
    /// [`MAX_STARTER_GLB_BYTES`], and its contents are parsed with
    /// bounds-checked accessor spans.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let canonical = fs::canonicalize(path)
            .map_err(|error| format!("body base '{}': {error}", path.display()))?;
        let metadata = fs::metadata(&canonical)
            .map_err(|error| format!("body base '{}': {error}", canonical.display()))?;
        if !metadata.is_file() {
            return Err(format!(
                "body base '{}' is not a regular file",
                canonical.display()
            ));
        }
        if metadata.len() > MAX_STARTER_GLB_BYTES {
            return Err(format!(
                "body base '{}' is {} bytes; the read cap is {} bytes",
                canonical.display(),
                metadata.len(),
                MAX_STARTER_GLB_BYTES
            ));
        }
        if !canonical
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
        {
            return Err(format!(
                "body base '{}' must be a .glb binary glTF",
                canonical.display()
            ));
        }
        let bytes = fs::read(&canonical)
            .map_err(|error| format!("body base '{}': {error}", canonical.display()))?;
        let mut base = Self::from_glb_bytes(&bytes)
            .map_err(|error| format!("body base '{}': {error}", canonical.display()))?;
        base.source_path = canonical;
        Ok(base)
    }

    /// Parses a GLB byte slice (no filesystem access) into a body base.
    ///
    /// Only the single tri-list primitive of a single-mesh GLB is accepted by
    /// this strict constructor (the exact shape of `MHR Full Body Starter.glb`).
    /// Use [`Self::find_documented_mhr_starter`] to locate the canonical body
    /// inside a multi-mesh / multi-primitive GLB.
    pub fn from_glb_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (json, bin) = split_glb(bytes)?;
        let meshes = json["meshes"]
            .as_array()
            .ok_or_else(|| "body base GLB has no meshes".to_owned())?;
        if meshes.len() != 1 {
            return Err(format!(
                "body base GLB must contain exactly one mesh (found {}); body controls \
                 read the single-primitive Full Body Starter body mesh",
                meshes.len()
            ));
        }
        let primitives = meshes[0]["primitives"]
            .as_array()
            .ok_or_else(|| "body base GLB mesh has no primitives".to_owned())?;
        if primitives.len() != 1 {
            return Err(format!(
                "body base GLB must contain exactly one primitive (found {}); split or \
                 garment primitives are not part of the body-control base",
                primitives.len()
            ));
        }
        let mesh_name = meshes[0]["name"].as_str().unwrap_or("mesh");
        read_primitive(&json, bin, bytes.len(), mesh_name, &primitives[0])
    }

    /// Scans every primitive of every mesh in a GLB for the canonical MHR
    /// v1.2.2 Full Body Starter body.
    ///
    /// A primitive matches only when its `POSITION` digest and its
    /// triangle-index digest are both the canonical starter values, so a
    /// multi-mesh document (for example `MHR Full Body Starter - Studio
    /// Shorts.glb`) is accepted without applying body controls to unrelated
    /// geometry. Returns `Ok(None)` when the GLB contains no canonical body
    /// primitive.
    pub fn find_documented_mhr_starter(
        bytes: &[u8],
    ) -> Result<Option<LocatedBodyControlBase>, String> {
        let (json, bin) = split_glb(bytes)?;
        let Some(meshes) = json["meshes"].as_array() else {
            return Ok(None);
        };
        for (mesh_index, mesh) in meshes.iter().enumerate() {
            let Some(primitives) = mesh["primitives"].as_array() else {
                continue;
            };
            let mesh_name = mesh["name"].as_str().unwrap_or("mesh");
            for (primitive_index, primitive) in primitives.iter().enumerate() {
                // Cheap pre-filter: only the canonical starter's accessor
                // sizes can possibly match its digests.
                if primitive["mode"].as_u64().unwrap_or(4) != 4 {
                    continue;
                }
                let Some(position_index) = primitive["attributes"]["POSITION"].as_u64() else {
                    continue;
                };
                if json["accessors"][position_index as usize]["count"].as_u64()
                    != Some(MHR_STARTER_VERTEX_COUNT as u64)
                {
                    continue;
                }
                let Some(indices_index) = primitive.get("indices").and_then(Value::as_u64) else {
                    continue;
                };
                if json["accessors"][indices_index as usize]["count"].as_u64()
                    != Some((MHR_STARTER_TRIANGLE_COUNT * 3) as u64)
                {
                    continue;
                }
                let Ok(base) = read_primitive(&json, bin, bytes.len(), mesh_name, primitive) else {
                    continue;
                };
                if base.is_documented_mhr_starter() {
                    return Ok(Some(LocatedBodyControlBase {
                        mesh_index,
                        primitive_index,
                        base,
                    }));
                }
            }
        }
        Ok(None)
    }

    /// Path the base was loaded from (canonical absolute path for [`Self::load`]).
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Size in bytes of the source GLB that was parsed.
    #[must_use]
    pub fn source_bytes(&self) -> usize {
        self.source_bytes
    }

    /// Name of the single GLB mesh.
    #[must_use]
    pub fn mesh_name(&self) -> &str {
        &self.mesh_name
    }

    /// Number of rest-pose vertices in the base.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.body.rest_vertices.len()
    }

    /// Number of triangles in the base index buffer.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Triangle list index buffer of the base.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Rest-pose `NORMAL` accessor (empty when the GLB has none).
    #[must_use]
    pub fn normals(&self) -> &[Vec3] {
        &self.normals
    }

    /// `TEXCOORD_0` UVs (empty when the GLB has none).
    #[must_use]
    pub fn uvs(&self) -> &[Vec2] {
        &self.uvs
    }

    /// Whether the base has a full-length `TEXCOORD_0` attribute.
    #[must_use]
    pub fn has_uvs(&self) -> bool {
        self.uvs.len() == self.vertex_count()
    }

    /// Rest-pose vertex positions in metres, Y-up.
    #[must_use]
    pub fn rest_vertices(&self) -> &[Vec3] {
        &self.body.rest_vertices
    }

    /// The `foreplay-persona` evaluation base (rest vertices plus the default
    /// reference anthropometry the Studio preview assumes).
    #[must_use]
    pub fn body_control_base(&self) -> &BodyControlBase {
        &self.body
    }

    /// SHA-256 of the rest `POSITION` values as little-endian `f32` triples.
    #[must_use]
    pub fn position_sha256(&self) -> String {
        position_sha256(&self.body.rest_vertices)
    }

    /// SHA-256 of the index buffer as little-endian `u32` values.
    #[must_use]
    pub fn indices_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        for &index in &self.indices {
            hasher.update(index.to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    /// Whether this base is the documented MHR v1.2.2 Full Body Starter body
    /// mesh (vertex count, triangle count, rest positions and indices).
    #[must_use]
    pub fn is_documented_mhr_starter(&self) -> bool {
        self.vertex_count() == MHR_STARTER_VERTEX_COUNT
            && self.triangle_count() == MHR_STARTER_TRIANGLE_COUNT
            && self.position_sha256() == MHR_STARTER_POSITION_SHA256
            && self.indices_sha256() == MHR_STARTER_INDICES_SHA256
    }

    /// Evaluates a body-control state against this base.
    ///
    /// Neutral states return the rest vertices bit-for-bit; every non-default
    /// state evaluates through [`evaluate_body_controls`]. The result has the
    /// same vertex count and order as [`Self::rest_vertices`].
    pub fn evaluate(&self, state: &BodyControlState) -> Result<BodyControlEvaluation, String> {
        let evaluation = evaluate_body_controls(&self.body, state)
            .map_err(|error| format!("body-control evaluation failed: {error}"))?;
        if evaluation.vertices.len() != self.vertex_count() {
            return Err(format!(
                "body-control evaluation returned {} vertices for a {}-vertex base",
                evaluation.vertices.len(),
                self.vertex_count()
            ));
        }
        Ok(evaluation)
    }

    /// Approximate body-control displacement transfer for attached secondary
    /// geometry (for example garment primitives that share the body's skin).
    ///
    /// For each target rest position in the same GLB-local space as
    /// [`Self::rest_vertices`], returns the displacement of the nearest
    /// canonical body rest vertex. This is a nearest-vertex approximation (no
    /// skin weights, seam or collision handling); callers add it to the
    /// target's rest positions. The evaluation must be for this base.
    pub fn nearest_vertex_displacements(
        &self,
        evaluation: &BodyControlEvaluation,
        targets: &[Vec3],
    ) -> Result<Vec<Vec3>, String> {
        if evaluation.vertices.len() != self.vertex_count() {
            return Err(format!(
                "body-control displacement transfer needs {} evaluated vertices for a \
                 {}-vertex base",
                evaluation.vertices.len(),
                self.vertex_count()
            ));
        }
        Ok(nearest_rest_vertex_displacements(
            &self.body.rest_vertices,
            &evaluation.vertices,
            targets,
        ))
    }

    /// Skin-weight guided displacement transfer for attached secondary
    /// geometry (garments) sharing the canonical body's skin.
    ///
    /// Each target rest vertex is matched against its 32 nearest canonical
    /// body rest vertices; of those, the eight with the strongest skin-weight
    /// overlap (and positive overlap) supply displacements weighted by
    /// `overlap / (distance² + 1e-6)`. Joint indices in both weight lists must
    /// use the same skin palette. A target with no overlapping anchor falls
    /// back to the nearest-vertex displacement.
    ///
    /// Still an approximation: no seam matching, contact solve, collision or
    /// cloth simulation. Returns one displacement per target (same order).
    pub fn skin_weighted_vertex_displacements(
        &self,
        evaluation: &BodyControlEvaluation,
        targets: &[Vec3],
        target_skin_weights: &[Vec<(usize, f32)>],
        body_skin_weights: &[Vec<(usize, f32)>],
    ) -> Result<Vec<Vec3>, String> {
        if evaluation.vertices.len() != self.vertex_count() {
            return Err(format!(
                "body-control displacement transfer needs {} evaluated vertices for a \
                 {}-vertex base",
                evaluation.vertices.len(),
                self.vertex_count()
            ));
        }
        if target_skin_weights.len() != targets.len() {
            return Err(
                "body-control skin-weighted transfer needs one weight list per target".into(),
            );
        }
        if body_skin_weights.len() != self.vertex_count() {
            return Err(format!(
                "body-control skin-weighted transfer needs {} body weight lists, got {}",
                self.vertex_count(),
                body_skin_weights.len()
            ));
        }
        Ok(skin_weighted_rest_displacements(
            &self.body.rest_vertices,
            &evaluation.vertices,
            targets,
            target_skin_weights,
            body_skin_weights,
        ))
    }
}

fn skin_weight_overlap(target: &[(usize, f32)], body: &[(usize, f32)]) -> f32 {
    let mut overlap = 0.0_f32;
    for &(joint, weight) in target {
        for &(body_joint, body_weight) in body {
            if joint == body_joint {
                overlap += weight * body_weight;
            }
        }
    }
    overlap
}

/// The `count` nearest body rest vertices by Euclidean distance, sorted
/// nearest-first. Uses the Y-sorted two-sided expansion bound.
fn nearest_k_rest_indices(
    rest: &[Vec3],
    order: &[u32],
    ys: &[f32],
    target: Vec3,
    count: usize,
) -> Vec<(f32, usize)> {
    let mut best: Vec<(f32, usize)> = Vec::with_capacity(count + 1);
    if order.is_empty() || count == 0 {
        return best;
    }
    let mut low = ys.partition_point(|&y| y < target.y);
    let mut high = low;
    loop {
        let mut advanced = false;
        if high < order.len() {
            let index = order[high] as usize;
            let dy = rest[index].y - target.y;
            if best.len() < count || dy * dy <= best[count - 1].0 {
                let distance = (rest[index] - target).length_squared();
                best.push((distance, index));
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
                best.truncate(count);
                high += 1;
                advanced = true;
            }
        }
        if low > 0 {
            let index = order[low - 1] as usize;
            let dy = target.y - rest[index].y;
            if best.len() < count || dy * dy <= best[count - 1].0 {
                let distance = (rest[index] - target).length_squared();
                best.push((distance, index));
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
                best.truncate(count);
                low -= 1;
                advanced = true;
            }
        }
        if !advanced {
            break;
        }
    }
    best
}

fn skin_weighted_rest_displacements(
    rest: &[Vec3],
    evaluated: &[Vec3],
    targets: &[Vec3],
    target_skin_weights: &[Vec<(usize, f32)>],
    body_skin_weights: &[Vec<(usize, f32)>],
) -> Vec<Vec3> {
    if rest.is_empty() {
        return vec![Vec3::ZERO; targets.len()];
    }
    const CANDIDATES: usize = 32;
    const ANCHORS: usize = 8;
    let mut order: Vec<u32> = (0..rest.len() as u32).collect();
    order.sort_by(|&a, &b| rest[a as usize].y.total_cmp(&rest[b as usize].y));
    let ys: Vec<f32> = order.iter().map(|&index| rest[index as usize].y).collect();
    targets
        .iter()
        .zip(target_skin_weights)
        .map(|(&target, weights)| {
            let candidates = nearest_k_rest_indices(rest, &order, &ys, target, CANDIDATES);
            let nearest = candidates
                .first()
                .map_or(Vec3::ZERO, |&(_, index)| evaluated[index] - rest[index]);
            let mut anchors: Vec<(f32, usize)> = Vec::new();
            for &(distance_squared, index) in &candidates {
                let overlap = skin_weight_overlap(weights, &body_skin_weights[index]);
                if overlap > 0.02 {
                    anchors.push((overlap / (distance_squared + 1e-6), index));
                }
            }
            if anchors.is_empty() {
                return nearest;
            }
            anchors.sort_by(|a, b| b.0.total_cmp(&a.0));
            anchors.truncate(ANCHORS);
            let mut sum = Vec3::ZERO;
            let mut total = 0.0_f32;
            for &(weight, index) in &anchors {
                sum += (evaluated[index] - rest[index]) * weight;
                total += weight;
            }
            if total > 0.0 { sum / total } else { nearest }
        })
        .collect()
}

/// For each target, the evaluated-minus-rest displacement of its nearest rest
/// vertex. `rest` is sorted by Y once; the two-sided expansion is exact for
/// Euclidean distance and stops when the Y bound cannot beat the current best.
fn nearest_rest_vertex_displacements(
    rest: &[Vec3],
    evaluated: &[Vec3],
    targets: &[Vec3],
) -> Vec<Vec3> {
    if rest.is_empty() {
        return vec![Vec3::ZERO; targets.len()];
    }
    let mut order: Vec<u32> = (0..rest.len() as u32).collect();
    order.sort_by(|&a, &b| rest[a as usize].y.total_cmp(&rest[b as usize].y));
    let ys: Vec<f32> = order.iter().map(|&index| rest[index as usize].y).collect();
    targets
        .iter()
        .map(|&target| {
            let split = ys.partition_point(|&y| y < target.y);
            let mut low = split;
            let mut high = split;
            let mut best = f32::INFINITY;
            let mut best_index = order[0] as usize;
            loop {
                let mut advanced = false;
                if high < order.len() {
                    let index = order[high] as usize;
                    let dy = rest[index].y - target.y;
                    if dy * dy < best {
                        let distance = (rest[index] - target).length_squared();
                        if distance < best {
                            best = distance;
                            best_index = index;
                        }
                        high += 1;
                        advanced = true;
                    } else {
                        high = order.len();
                    }
                }
                if low > 0 {
                    let index = order[low - 1] as usize;
                    let dy = target.y - rest[index].y;
                    if dy * dy < best {
                        let distance = (rest[index] - target).length_squared();
                        if distance < best {
                            best = distance;
                            best_index = index;
                        }
                        low -= 1;
                        advanced = true;
                    } else {
                        low = 0;
                    }
                }
                if !advanced || best == 0.0 {
                    break;
                }
            }
            if best.is_finite() {
                evaluated[best_index] - rest[best_index]
            } else {
                Vec3::ZERO
            }
        })
        .collect()
}

/// SHA-256 of `POSITION` values as little-endian `f32` triples in vertex order.
#[must_use]
pub fn position_sha256(positions: &[Vec3]) -> String {
    let mut hasher = Sha256::new();
    for position in positions {
        for component in position.to_array() {
            hasher.update(component.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

/// Finds a local MHR Full Body Starter without prompting: the
/// `FOREPLAY_PERSONA_MHR_STARTER` override, then the workspace-adjacent
/// `persona/Persona-Native-Starter` checkout (the same lookup the Studio
/// preview uses).
#[must_use]
pub fn locate_local_mhr_starter() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(MHR_STARTER_ENV) {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../persona/Persona-Native-Starter")
        .join(MHR_STARTER_FILE_NAME);
    candidate.is_file().then_some(candidate)
}

fn read_primitive(
    json: &Value,
    bin: &[u8],
    source_bytes: usize,
    mesh_name: &str,
    primitive: &Value,
) -> Result<BodyControlBaseMesh, String> {
    let mode = primitive["mode"].as_u64().unwrap_or(4);
    if mode != 4 {
        return Err(format!(
            "body base primitive mode {mode} is not a triangle list (mode 4)"
        ));
    }
    let position_accessor = primitive["attributes"]["POSITION"]
        .as_u64()
        .ok_or_else(|| "body base first primitive has no POSITION accessor".to_owned())?
        as usize;
    let positions = read_vec3(json, bin, position_accessor, "POSITION")?;
    let vertex_count = positions.len();
    if vertex_count < 3 {
        return Err(format!(
            "body base POSITION accessor has {vertex_count} vertices; a triangle mesh \
             needs at least 3"
        ));
    }
    if vertex_count > MAX_BODY_BASE_VERTICES {
        return Err(format!(
            "body base POSITION accessor has {vertex_count} vertices; the cap is \
             {MAX_BODY_BASE_VERTICES}"
        ));
    }
    let normals = match primitive["attributes"]["NORMAL"].as_u64() {
        Some(index) => {
            let normals = read_vec3(json, bin, index as usize, "NORMAL")?;
            if normals.len() != vertex_count {
                return Err(format!(
                    "body base NORMAL accessor has {} vertices but POSITION has \
                     {vertex_count}",
                    normals.len()
                ));
            }
            normals
        }
        None => Vec::new(),
    };
    let uvs = match primitive["attributes"]["TEXCOORD_0"].as_u64() {
        Some(index) => {
            let uvs = read_texcoords(json, bin, index as usize)?;
            if uvs.len() != vertex_count {
                return Err(format!(
                    "body base TEXCOORD_0 accessor has {} vertices but POSITION has \
                     {vertex_count}",
                    uvs.len()
                ));
            }
            uvs
        }
        None => Vec::new(),
    };
    let indices = match primitive.get("indices").and_then(Value::as_u64) {
        Some(index) => read_indices(json, bin, index as usize, vertex_count)?,
        None => (0..vertex_count as u32).collect(),
    };
    if indices.len() % 3 != 0 {
        return Err(format!(
            "body base index count {} is not a multiple of three",
            indices.len()
        ));
    }
    if indices.len() > MAX_BODY_BASE_INDICES {
        return Err(format!(
            "body base index count {} exceeds the cap of {MAX_BODY_BASE_INDICES}",
            indices.len()
        ));
    }
    Ok(BodyControlBaseMesh {
        source_path: PathBuf::new(),
        source_bytes,
        mesh_name: mesh_name.to_owned(),
        indices,
        normals,
        uvs,
        body: BodyControlBase::new(positions, BodyMeasurements::default()),
    })
}

// ---------------------------------------------------------------------------
// Minimal bounds-checked GLB 2.0 / accessor reader
// ---------------------------------------------------------------------------

fn read_u32_le(bytes: &[u8], at: usize) -> Result<u32, String> {
    let end = at
        .checked_add(4)
        .ok_or_else(|| "GLB header offset overflows".to_owned())?;
    let slice = bytes
        .get(at..end)
        .ok_or_else(|| "GLB header is truncated".to_owned())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn split_glb(bytes: &[u8]) -> Result<(Value, &[u8]), String> {
    if bytes.len() < 20 {
        return Err("GLB file is truncated (shorter than 20 bytes)".to_owned());
    }
    if &bytes[0..4] != b"glTF" {
        return Err("not a binary glTF (magic != glTF)".to_owned());
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 2 {
        return Err(format!("unsupported glTF version {version}"));
    }
    let declared = read_u32_le(bytes, 8)? as usize;
    if declared != bytes.len() {
        return Err(format!(
            "GLB length header says {declared} bytes but the file is {} bytes",
            bytes.len()
        ));
    }
    let mut at = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while at < declared {
        let header_end = at
            .checked_add(8)
            .ok_or_else(|| "GLB chunk header overflows".to_owned())?;
        if header_end > declared {
            return Err("GLB chunk header is truncated".to_owned());
        }
        let length = read_u32_le(bytes, at)? as usize;
        let kind = read_u32_le(bytes, at + 4)?;
        let start = header_end;
        let end = start
            .checked_add(length)
            .ok_or_else(|| "GLB chunk length overflows".to_owned())?;
        if end > declared {
            return Err("GLB chunk exceeds the declared file length".to_owned());
        }
        let chunk = &bytes[start..end];
        match kind {
            GLB_JSON_CHUNK => {
                if json_chunk.is_some() {
                    return Err("GLB has more than one JSON chunk".to_owned());
                }
                json_chunk = Some(chunk);
            }
            GLB_BIN_CHUNK => {
                if bin_chunk.is_some() {
                    return Err("GLB has more than one BIN chunk".to_owned());
                }
                bin_chunk = Some(chunk);
            }
            _ => {}
        }
        at = end;
    }
    let json_chunk = json_chunk.ok_or_else(|| "GLB has no JSON chunk".to_owned())?;
    let bin_chunk = bin_chunk.ok_or_else(|| "GLB has no BIN chunk".to_owned())?;
    let json: Value = serde_json::from_slice(json_chunk)
        .map_err(|error| format!("body base GLB JSON: {error}"))?;
    Ok((json, bin_chunk))
}

struct AccessorSpan {
    count: usize,
    start: usize,
    stride: usize,
}

/// Bounds-checks one non-sparse accessor against its bufferView and the BIN
/// chunk, returning its vertex count, start offset and stride in bytes.
fn accessor_span(
    json: &Value,
    bin_len: usize,
    accessor: &Value,
    element_size: usize,
) -> Result<AccessorSpan, String> {
    if accessor
        .get("sparse")
        .is_some_and(|sparse| !sparse.is_null())
    {
        return Err("sparse accessors are not supported by the body base reader".to_owned());
    }
    let count = accessor["count"]
        .as_u64()
        .ok_or_else(|| "body base accessor has no count".to_owned())?;
    let count =
        usize::try_from(count).map_err(|_| "body base accessor count does not fit usize")?;
    if count == 0 {
        return Err("body base accessor has an empty count".to_owned());
    }
    let view_index = accessor["bufferView"]
        .as_u64()
        .ok_or_else(|| "body base accessor has no bufferView".to_owned())?;
    let view_index =
        usize::try_from(view_index).map_err(|_| "body base bufferView index overflows")?;
    let view = json["bufferViews"]
        .get(view_index)
        .ok_or_else(|| format!("body base accessor bufferView {view_index} is missing"))?;
    let buffer_index = view["buffer"].as_u64().unwrap_or(0);
    if buffer_index != 0 {
        return Err(format!(
            "body base accessor bufferView {view_index} points at buffer {buffer_index}; \
             only the embedded GLB BIN buffer is supported"
        ));
    }
    let view_len = view["byteLength"].as_u64().unwrap_or(bin_len as u64);
    let view_len =
        usize::try_from(view_len).map_err(|_| "body base bufferView byteLength overflows")?;
    let view_offset = view["byteOffset"].as_u64().unwrap_or(0);
    let view_offset =
        usize::try_from(view_offset).map_err(|_| "body base bufferView byteOffset overflows")?;
    let accessor_offset = accessor["byteOffset"].as_u64().unwrap_or(0);
    let accessor_offset =
        usize::try_from(accessor_offset).map_err(|_| "body base accessor byteOffset overflows")?;
    let stride = match view["byteStride"].as_u64() {
        Some(value) => {
            usize::try_from(value).map_err(|_| "body base bufferView byteStride overflows")?
        }
        None => element_size,
    };
    if stride < element_size {
        return Err(format!(
            "body base accessor stride {stride} is smaller than the {element_size}-byte element"
        ));
    }
    let span = (count - 1)
        .checked_mul(stride)
        .and_then(|value| value.checked_add(element_size))
        .ok_or_else(|| "body base accessor span overflows".to_owned())?;
    if accessor_offset
        .checked_add(span)
        .is_none_or(|end| end > view_len)
    {
        return Err("body base accessor span exceeds its bufferView".to_owned());
    }
    let start = view_offset
        .checked_add(accessor_offset)
        .ok_or_else(|| "body base accessor start overflows".to_owned())?;
    let end = start
        .checked_add(span)
        .ok_or_else(|| "body base accessor end overflows".to_owned())?;
    if end > bin_len {
        return Err("body base accessor span exceeds the GLB BIN chunk".to_owned());
    }
    Ok(AccessorSpan {
        count,
        start,
        stride,
    })
}

fn f32_at(slice: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([slice[at], slice[at + 1], slice[at + 2], slice[at + 3]])
}

fn read_vec3(
    json: &Value,
    bin: &[u8],
    accessor_index: usize,
    label: &str,
) -> Result<Vec<Vec3>, String> {
    let accessor = json["accessors"]
        .get(accessor_index)
        .ok_or_else(|| format!("body base {label} accessor {accessor_index} is missing"))?;
    if accessor["componentType"].as_u64() != Some(5126) {
        return Err(format!(
            "body base {label} accessor is not FLOAT (componentType 5126)"
        ));
    }
    if accessor["type"].as_str() != Some("VEC3") {
        return Err(format!("body base {label} accessor is not VEC3"));
    }
    let span = accessor_span(json, bin.len(), accessor, 12)?;
    if span.count > MAX_BODY_BASE_VERTICES {
        return Err(format!(
            "body base {label} accessor has {} values; the cap is {MAX_BODY_BASE_VERTICES}",
            span.count
        ));
    }
    let mut values = Vec::with_capacity(span.count);
    for index in 0..span.count {
        let at = span.start + index * span.stride;
        let slice = bin
            .get(at..at + 12)
            .ok_or_else(|| format!("body base {label} accessor is truncated at vertex {index}"))?;
        let value = Vec3::new(f32_at(slice, 0), f32_at(slice, 4), f32_at(slice, 8));
        if !value.is_finite() {
            return Err(format!("body base {label} vertex {index} is not finite"));
        }
        values.push(value);
    }
    Ok(values)
}

fn read_texcoords(json: &Value, bin: &[u8], accessor_index: usize) -> Result<Vec<Vec2>, String> {
    let accessor = json["accessors"]
        .get(accessor_index)
        .ok_or_else(|| format!("body base TEXCOORD_0 accessor {accessor_index} is missing"))?;
    if accessor["componentType"].as_u64() != Some(5126) {
        return Err("body base TEXCOORD_0 accessor is not FLOAT (componentType 5126)".to_owned());
    }
    if accessor["type"].as_str() != Some("VEC2") {
        return Err("body base TEXCOORD_0 accessor is not VEC2".to_owned());
    }
    let span = accessor_span(json, bin.len(), accessor, 8)?;
    if span.count > MAX_BODY_BASE_VERTICES {
        return Err(format!(
            "body base TEXCOORD_0 accessor has {} values; the cap is {MAX_BODY_BASE_VERTICES}",
            span.count
        ));
    }
    let mut uvs = Vec::with_capacity(span.count);
    for index in 0..span.count {
        let at = span.start + index * span.stride;
        let slice = bin
            .get(at..at + 8)
            .ok_or_else(|| format!("body base TEXCOORD_0 is truncated at vertex {index}"))?;
        let uv = Vec2::new(f32_at(slice, 0), f32_at(slice, 4));
        if !uv.is_finite() {
            return Err(format!("body base TEXCOORD_0 vertex {index} is not finite"));
        }
        uvs.push(uv);
    }
    Ok(uvs)
}

fn read_indices(
    json: &Value,
    bin: &[u8],
    accessor_index: usize,
    vertex_count: usize,
) -> Result<Vec<u32>, String> {
    let accessor = json["accessors"]
        .get(accessor_index)
        .ok_or_else(|| format!("body base index accessor {accessor_index} is missing"))?;
    if accessor["type"].as_str() != Some("SCALAR") {
        return Err("body base index accessor is not SCALAR".to_owned());
    }
    let component_type = accessor["componentType"].as_u64().unwrap_or(0);
    let element_size = match component_type {
        5121 => 1usize,
        5123 => 2,
        5125 => 4,
        other => {
            return Err(format!(
                "body base index accessor componentType {other} is not \
                 UNSIGNED_BYTE/SHORT/INT"
            ));
        }
    };
    let span = accessor_span(json, bin.len(), accessor, element_size)?;
    if span.count % 3 != 0 {
        return Err(format!(
            "body base index accessor has {} indices, not a multiple of three",
            span.count
        ));
    }
    if span.count > MAX_BODY_BASE_INDICES {
        return Err(format!(
            "body base index accessor has {} indices; the cap is {MAX_BODY_BASE_INDICES}",
            span.count
        ));
    }
    let mut indices = Vec::with_capacity(span.count);
    for index in 0..span.count {
        let at = span.start + index * span.stride;
        let slice = bin
            .get(at..at + element_size)
            .ok_or_else(|| format!("body base index accessor is truncated at index {index}"))?;
        let value = match component_type {
            5121 => u32::from(slice[0]),
            5123 => u32::from(u16::from_le_bytes([slice[0], slice[1]])),
            _ => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
        };
        if value as usize >= vertex_count {
            return Err(format!(
                "body base index {index} points at vertex {value} but the base has \
                 {vertex_count} vertices"
            ));
        }
        indices.push(value);
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_controls::{BodyControlId, BodyControlSymmetry};

    /// Four-vertex triangle GLB with POSITION/NORMAL/TEXCOORD_0/indices.
    fn test_glb() -> Vec<u8> {
        let positions: [f32; 12] = [-0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.1];
        let normals: [f32; 12] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs: [f32; 8] = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0, 0.25, 0.5];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let mut bin = Vec::new();
        for value in positions.into_iter().chain(normals).chain(uvs) {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        for index in indices {
            bin.extend_from_slice(&index.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{
                "name": "body",
                "primitives": [{
                    "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                    "indices": 3
                }]
            }],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 48},
                {"buffer": 0, "byteOffset": 48, "byteLength": 48},
                {"buffer": 0, "byteOffset": 96, "byteLength": 32},
                {"buffer": 0, "byteOffset": 128, "byteLength": 12}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}
            ]
        });
        gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: std::borrow::Cow::Owned(serde_json::to_vec(&json).unwrap()),
            bin: Some(std::borrow::Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap()
    }

    #[test]
    fn loads_a_single_primitive_base_with_positions_normals_uvs_and_indices() {
        let bytes = test_glb();
        let base = BodyControlBaseMesh::from_glb_bytes(&bytes).unwrap();
        assert_eq!(base.mesh_name(), "body");
        assert_eq!(base.vertex_count(), 4);
        assert_eq!(base.triangle_count(), 2);
        assert_eq!(base.rest_vertices()[1], Vec3::new(0.2, 0.0, 0.0));
        assert_eq!(base.normals().len(), 4);
        assert_eq!(base.uvs().len(), 4);
        assert!(base.has_uvs());
        assert_eq!(base.indices(), &[0, 1, 2, 0, 2, 3]);
        assert_eq!(base.body_control_base().rest_vertices, base.rest_vertices());
        assert_eq!(
            base.body_control_base().reference_measurements,
            BodyMeasurements::default()
        );
        assert!(!base.is_documented_mhr_starter());
        assert_eq!(base.source_bytes(), bytes.len());
        assert_eq!(base.source_path(), Path::new(""));
    }

    #[test]
    fn neutral_evaluation_is_identity_and_a_control_changes_vertices() {
        let base = BodyControlBaseMesh::from_glb_bytes(&test_glb()).unwrap();
        let neutral = base.evaluate(&BodyControlState::default()).unwrap();
        assert_eq!(neutral.vertices, base.rest_vertices());
        assert_eq!(neutral.moved_vertices, 0);
        assert_eq!(neutral.max_displacement_m, 0.0);

        let mut state = BodyControlState::default();
        state.set(BodyControlId::ProportionHeight, 4.0).unwrap();
        let evaluation = base.evaluate(&state).unwrap();
        assert_eq!(evaluation.vertices.len(), 4);
        assert!(evaluation.vertices != base.rest_vertices());
        assert!(evaluation.moved_vertices > 0);
        assert!(evaluation.max_displacement_m > 0.0);
    }

    #[test]
    fn asymmetric_state_is_evaluated_with_the_same_policy_api() {
        let base = BodyControlBaseMesh::from_glb_bytes(&test_glb()).unwrap();
        let mut state = BodyControlState::default();
        state
            .set_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        state
            .set(BodyControlId::BreastLeftProjection, 20.0)
            .unwrap();
        let evaluation = base.evaluate(&state).unwrap();
        assert_eq!(evaluation.vertices.len(), 4);
    }

    #[test]
    fn malformed_bases_are_rejected_before_evaluation() {
        let bytes = test_glb();
        let source = gltf::binary::Glb::from_slice(&bytes).unwrap();
        let json: Value = serde_json::from_slice(&source.json).unwrap();

        // Two primitives are not the documented single-primitive base.
        let mut two = json.clone();
        let primitive = two["meshes"][0]["primitives"][0].clone();
        two["meshes"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .push(primitive);
        let mut glb = gltf::binary::Glb {
            header: source.header,
            json: std::borrow::Cow::Owned(serde_json::to_vec(&two).unwrap()),
            bin: Some(std::borrow::Cow::Owned(
                source.bin.clone().unwrap().into_owned(),
            )),
        }
        .to_vec()
        .unwrap();
        assert!(
            BodyControlBaseMesh::from_glb_bytes(&glb)
                .unwrap_err()
                .contains("exactly one primitive")
        );

        // A NORMAL accessor whose count differs from POSITION is rejected.
        let mut mismatched = json.clone();
        mismatched["accessors"][1]["count"] = 3.into();
        mismatched["accessors"][0]["count"] = 4.into();
        glb = gltf::binary::Glb {
            header: source.header,
            json: std::borrow::Cow::Owned(serde_json::to_vec(&mismatched).unwrap()),
            bin: Some(std::borrow::Cow::Owned(
                source.bin.clone().unwrap().into_owned(),
            )),
        }
        .to_vec()
        .unwrap();
        let error = BodyControlBaseMesh::from_glb_bytes(&glb).unwrap_err();
        assert!(error.contains("NORMAL"), "{error}");

        // Truncation is rejected by the GLB header check.
        assert!(BodyControlBaseMesh::from_glb_bytes(&bytes[..32]).is_err());
    }

    #[test]
    fn the_documented_starter_matches_its_canonical_digests_when_present() {
        let Some(path) = locate_local_mhr_starter() else {
            eprintln!(
                "skipping MHR starter base test: set {MHR_STARTER_ENV} or check out \
                 persona/Persona-Native-Starter/{MHR_STARTER_FILE_NAME}"
            );
            return;
        };
        let base = BodyControlBaseMesh::load(&path).unwrap();
        assert_eq!(base.vertex_count(), MHR_STARTER_VERTEX_COUNT);
        assert_eq!(base.triangle_count(), MHR_STARTER_TRIANGLE_COUNT);
        assert_eq!(base.position_sha256(), MHR_STARTER_POSITION_SHA256);
        assert_eq!(base.indices_sha256(), MHR_STARTER_INDICES_SHA256);
        assert!(base.is_documented_mhr_starter());
        assert!(base.has_uvs());
        let neutral = base.evaluate(&BodyControlState::default()).unwrap();
        assert_eq!(neutral.vertices, base.rest_vertices());
        let mut state = BodyControlState::default();
        state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
        let evaluation = base.evaluate(&state).unwrap();
        assert!(evaluation.moved_vertices > 100);
        assert!(evaluation.max_displacement_m > 0.0);

        let bytes = fs::read(&path).unwrap();
        let located = BodyControlBaseMesh::find_documented_mhr_starter(&bytes)
            .unwrap()
            .expect("the single-mesh starter contains its canonical body primitive");
        assert_eq!((located.mesh_index, located.primitive_index), (0, 0));
        assert!(located.base.is_documented_mhr_starter());
        assert_eq!(located.base.vertex_count(), MHR_STARTER_VERTEX_COUNT);
    }

    #[test]
    fn finds_no_canonical_body_in_an_unrelated_glb() {
        assert!(
            BodyControlBaseMesh::find_documented_mhr_starter(&test_glb())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn nearest_vertex_displacement_matches_the_euclidean_nearest_rest_vertex() {
        let rest = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.1, 0.0, 0.0),
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(0.0, 0.0, 0.3),
            Vec3::new(0.3, 0.4, 0.1),
            Vec3::new(-0.2, 0.1, 0.05),
        ];
        let evaluated: Vec<Vec3> = rest
            .iter()
            .enumerate()
            .map(|(index, point)| {
                *point + Vec3::new(0.01 * index as f32, -0.002 * index as f32, 0.003)
            })
            .collect();
        let targets = [
            Vec3::new(0.01, 0.01, 0.01),
            Vec3::new(0.25, 0.3, 0.05),
            Vec3::new(-0.1, 0.05, 0.02),
            Vec3::new(0.6, 0.6, 0.6),
        ];
        let displacements = nearest_rest_vertex_displacements(&rest, &evaluated, &targets);
        assert_eq!(displacements.len(), targets.len());
        for (target, displacement) in targets.iter().zip(&displacements) {
            let mut brute = 0usize;
            let mut best = f32::INFINITY;
            for (index, point) in rest.iter().enumerate() {
                let distance = (*point - *target).length_squared();
                if distance < best {
                    best = distance;
                    brute = index;
                }
            }
            assert_eq!(
                *displacement,
                evaluated[brute] - rest[brute],
                "target {target:?} should take the nearest body vertex's displacement"
            );
        }
        assert!(
            nearest_rest_vertex_displacements(&[], &[], &[Vec3::ZERO])
                .iter()
                .all(|displacement| *displacement == Vec3::ZERO)
        );
    }

    #[test]
    fn finds_the_canonical_body_inside_the_studio_shorts_variant_when_present() {
        let Some(starter) = locate_local_mhr_starter() else {
            eprintln!(
                "skipping Studio Shorts multi-mesh base test: MHR starter not found via \
                 {MHR_STARTER_ENV} or workspace checkout"
            );
            return;
        };
        let Some(shorts) = starter
            .parent()
            .map(|dir| dir.join("MHR Full Body Starter - Studio Shorts.glb"))
            .filter(|path| path.is_file())
        else {
            eprintln!(
                "skipping Studio Shorts multi-mesh base test: \
                 'MHR Full Body Starter - Studio Shorts.glb' not found beside the starter"
            );
            return;
        };
        let bytes = fs::read(&shorts).unwrap();
        let located = BodyControlBaseMesh::find_documented_mhr_starter(&bytes)
            .unwrap()
            .expect("Studio Shorts contains the canonical body primitive");
        assert_eq!((located.mesh_index, located.primitive_index), (0, 0));
        assert!(located.base.is_documented_mhr_starter());
        assert_eq!(located.base.vertex_count(), MHR_STARTER_VERTEX_COUNT);
        assert_eq!(located.base.triangle_count(), MHR_STARTER_TRIANGLE_COUNT);
        // The strict single-primitive constructor still rejects this multi-mesh GLB.
        assert!(BodyControlBaseMesh::from_glb_bytes(&bytes).is_err());
    }

    #[test]
    fn skin_weighted_transfer_validates_and_falls_back_to_nearest() {
        let base = BodyControlBaseMesh::from_glb_bytes(&test_glb()).unwrap();
        let mut state = BodyControlState::default();
        state.set(BodyControlId::ProportionHeight, 4.0).unwrap();
        let evaluation = base.evaluate(&state).unwrap();
        let targets = base.rest_vertices().to_vec();
        let no_weights = vec![Vec::new(); 4];
        let fallback = base
            .skin_weighted_vertex_displacements(&evaluation, &targets, &no_weights, &no_weights)
            .unwrap();
        let nearest = base
            .nearest_vertex_displacements(&evaluation, &targets)
            .unwrap();
        assert_eq!(fallback, nearest);

        let body_weights = vec![vec![(0usize, 1.0f32)]; 4];
        let weighted = base
            .skin_weighted_vertex_displacements(&evaluation, &targets, &body_weights, &body_weights)
            .unwrap();
        assert_eq!(weighted.len(), 4);
        assert!(weighted.iter().all(|displacement| displacement.is_finite()));
        assert!(
            weighted
                .iter()
                .zip(targets.iter())
                .any(|(displacement, target)| *target + *displacement != *target)
        );

        let short_targets = vec![Vec::new(); 3];
        assert!(
            base.skin_weighted_vertex_displacements(
                &evaluation,
                &targets,
                &short_targets,
                &no_weights
            )
            .is_err()
        );
        assert!(
            base.skin_weighted_vertex_displacements(
                &evaluation,
                &targets,
                &no_weights,
                &no_weights[..3]
            )
            .is_err()
        );
    }
}
