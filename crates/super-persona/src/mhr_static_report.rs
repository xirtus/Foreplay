// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Aggregate report for evaluating a persisted `CharacterDocument.humanoit_macro`
//! state with the native MHR static evaluator.
//!
//! Report is derived only: no state is written back to the document. The
//! `vertex_sha256` hashes the evaluator's metres output as little-endian f32
//! (x,y,z per vertex, official LOD1 order). `vertex_quantized_sha256` uses
//! integer 10-micrometre units (round(x·100_000)) as a local, unit-explicit
//! implementation fingerprint. It is not a cross-language equality proof:
//! Rust f32 vs Python float64 noise still flipped coordinates at rounding
//! boundaries in the round-22 CLI test.

use crate::CharacterDocument;
use foreplay_persona::{MhrStaticEvaluation, MhrStaticModel};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Serialisable aggregate produced by [`evaluate_document_macro`].
#[derive(Clone, Debug, Serialize)]
pub struct MhrMacroStaticReport {
    /// Character document revision carrying the macro snapshot.
    pub document_revision: u64,
    /// Number of explicit Humanoit macro overrides in the evaluated state.
    pub macro_override_count: usize,
    /// 18,439 official LOD1 vertices.
    pub vertex_count: usize,
    /// 127 official MHR joints.
    pub joint_count: usize,
    /// 36,874 triangles in the LOD1 face index buffer.
    pub triangle_count: usize,
    /// Hex SHA-256 of every metre coordinate as little-endian f32 (LOD1 order).
    pub vertex_sha256: String,
    /// Hex SHA-256 of 10 µm-quantised integer coordinates (round(x·100_000)).
    pub vertex_quantized_sha256: String,
    /// Minimum of evaluated vertices (metres).
    pub bbox_min_m: [f32; 3],
    /// Maximum of evaluated vertices (metres).
    pub bbox_max_m: [f32; 3],
    /// 19,455 UV-split GLB-order vertices derived from the LOD1 evaluation.
    pub uv_split_vertex_count: usize,
    /// Distinct LOD1 source vertices used by the UV-split map (18,439).
    pub uv_split_source_distinct: usize,
    /// UV-split extra seam copies (1,016).
    pub uv_split_extra_copies: usize,
    /// Maximum number of GLB vertices sharing one LOD1 source (4).
    pub uv_split_max_copies: usize,
    /// Hex SHA-256 of the UV-split vertex coordinates as little-endian f32.
    pub uv_split_vertex_sha256: String,
    /// Hex SHA-256 of the sorted source index map (u32 little endian).
    pub uv_split_source_map_sha256: String,
}

/// Hex SHA-256 of the evaluated vertices in official LOD1 order, as
/// little-endian f32 (metres, x/y/z per vertex).
#[must_use]
pub fn vertex_sha256(evaluation: &MhrStaticEvaluation) -> String {
    let mut hasher = Sha256::new();
    for vertex in &evaluation.vertices_m {
        for component in vertex.to_array() {
            hasher.update(component.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

/// 10 µm-quantised vertex digest (LOD1 order): each coordinate is
/// `round(metre * 100_000)` as little-endian i64. Local implementation
/// fingerprint only: even at this scale the Python reference can differ at
/// rounding boundaries, so parity is checked by sampled vertices with a
/// tolerance, not by this digest.
#[must_use]
pub fn vertex_quantized_sha256(evaluation: &MhrStaticEvaluation) -> String {
    let mut hasher = Sha256::new();
    for vertex in &evaluation.vertices_m {
        for component in vertex.to_array() {
            let um = (f64::from(component) * 100_000.0).round() as i64;
            hasher.update(um.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

/// Evaluates the document's attached Humanoit macro with `model`. Returns
/// `Ok(None)` when the document has no macro snapshot. Document revision and
/// override count are read from the same snapshot; nothing is mutated.
pub fn evaluate_document_macro(
    document: &CharacterDocument,
    model: &MhrStaticModel,
) -> Result<Option<MhrMacroStaticReport>, String> {
    let Some(evaluation) = document
        .evaluate_humanoit_macro(model)
        .map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let mut bbox_min = [f32::INFINITY; 3];
    let mut bbox_max = [f32::NEG_INFINITY; 3];
    for vertex in &evaluation.vertices_m {
        let point = vertex.to_array();
        for i in 0..3 {
            bbox_min[i] = bbox_min[i].min(point[i]);
            bbox_max[i] = bbox_max[i].max(point[i]);
        }
    }
    let uv_split = model.expand_vertices_to_uv_split(&evaluation.vertices_m)?;
    let mut uv_hasher = Sha256::new();
    for vertex in &uv_split {
        for component in vertex.to_array() {
            uv_hasher.update(component.to_le_bytes());
        }
    }
    let mut source_hasher = Sha256::new();
    for &source in model.uv_split_source_indices() {
        source_hasher.update(source.to_le_bytes());
    }
    let distinct: BTreeSet<u32> = model.uv_split_source_indices().iter().copied().collect();
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    for &source in model.uv_split_source_indices() {
        *counts.entry(source).or_insert(0) += 1;
    }

    Ok(Some(MhrMacroStaticReport {
        document_revision: document.revision(),
        macro_override_count: document.humanoit_macro().map_or(
            0,
            foreplay_persona::humanoit_macro::HumanoitMacroState::override_count,
        ),
        vertex_count: evaluation.vertex_count(),
        joint_count: evaluation.joint_states_cm.len(),
        triangle_count: model.triangle_indices().len() / 3,
        vertex_sha256: vertex_sha256(&evaluation),
        vertex_quantized_sha256: vertex_quantized_sha256(&evaluation),
        bbox_min_m: bbox_min,
        bbox_max_m: bbox_max,
        uv_split_vertex_count: uv_split.len(),
        uv_split_source_distinct: distinct.len(),
        uv_split_extra_copies: uv_split.len().saturating_sub(distinct.len()),
        uv_split_max_copies: counts.values().copied().max().unwrap_or(0),
        uv_split_vertex_sha256: format!("{:x}", uv_hasher.finalize()),
        uv_split_source_map_sha256: format!("{:x}", source_hasher.finalize()),
    }))
}

/// Writes a Wavefront OBJ for the LOD1-order evaluation. 18,439 positions and
/// 36,874 `f` triangles; caller-owned path, no document mutation.
pub fn write_lod1_obj(
    model: &MhrStaticModel,
    evaluation: &MhrStaticEvaluation,
    path: impl AsRef<std::path::Path>,
) -> Result<(), String> {
    if evaluation.vertices_m.len() != foreplay_persona::MHR_STATIC_VERTEX_COUNT {
        return Err(format!(
            "expected {} vertices, got {}",
            foreplay_persona::MHR_STATIC_VERTEX_COUNT,
            evaluation.vertices_m.len()
        ));
    }
    let mut out = String::new();
    out.push_str("# super-persona MHR LOD1 static evaluation (metres, Y-up)\n");
    for vertex in &evaluation.vertices_m {
        out.push_str(&format!("v {} {} {}\n", vertex.x, vertex.y, vertex.z));
    }
    for triangle in model.triangle_indices().chunks_exact(3) {
        out.push_str(&format!(
            "f {} {} {}\n",
            triangle[0] + 1,
            triangle[1] + 1,
            triangle[2] + 1
        ));
    }
    std::fs::write(path.as_ref(), out)
        .map_err(|error| format!("write {}: {error}", path.as_ref().display()))
}

/// Writes a Wavefront OBJ in the 19,455-vertex UV-split GLB order (the order
/// the Studio preview's `TEXCOORD_0`/base mesh uses).
pub fn write_uv_split_obj(
    model: &MhrStaticModel,
    evaluation: &MhrStaticEvaluation,
    path: impl AsRef<std::path::Path>,
) -> Result<(), String> {
    let expanded = model.expand_vertices_to_uv_split(&evaluation.vertices_m)?;
    let mut out = String::new();
    out.push_str("# super-persona MHR UV-split static evaluation (19,455, metres, Y-up)\n");
    for vertex in expanded {
        out.push_str(&format!("v {} {} {}\n", vertex.x, vertex.y, vertex.z));
    }
    for triangle in model.uv_split_triangle_indices().chunks_exact(3) {
        out.push_str(&format!(
            "f {} {} {}\n",
            triangle[0] + 1,
            triangle[1] + 1,
            triangle[2] + 1
        ));
    }
    std::fs::write(path.as_ref(), out)
        .map_err(|error| format!("write {}: {error}", path.as_ref().display()))
}
