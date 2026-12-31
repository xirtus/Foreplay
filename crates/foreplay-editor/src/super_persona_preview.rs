// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Derived, read-only MHR preview for the revisioned Super Persona Studio
//! body controls.
//!
//! The Studio authors body controls through `SuperPersonaProgram::apply`
//! (append-only revisions). Those controls used to be persisted but never
//! evaluated against geometry. This module closes that gap for the one
//! source the engine already owns: the Apache-2.0 MHR v1.2.2 Full Body
//! Starter GLB (19,455 rest-pose vertices, 36,874 triangles).
//!
//! The preview is a pure derivation:
//!
//! * the base GLB is loaded and evaluated through the shared MPL-2.0
//!   [`BodyControlBaseMesh`] (`foreplay_persona::body_controls_base`, the
//!   same type the Player uses): canonicalised read-only path, bounds-checked
//!   accessors, and `BodyControlBaseMesh::evaluate` for the project's current
//!   [`BodyControlState`];
//! * the resulting [`SuperPersonaPreview`] (deformed vertices, moved-vertex
//!   count, max displacement, bounds) lives only in editor memory and is
//!   never written into `SuperPersonaProgram` or the project JSON.
//!
//! [`render_preview_rgba`] renders the deformed geometry headlessly through
//! the existing Persona character renderer (the same wgpu path the source
//! preview uses); [`write_preview_obj`] and [`write_preview_png`] emit the
//! vertex/triangle preview artifacts for tools and tests.

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use bevy_math::{Vec2, Vec3};
use foreplay_persona::body_controls::{BodyControlBase, BodyControlState, BodyControlSymmetry};
use foreplay_persona::body_mhr::BodyMeasurements;
use foreplay_persona::humanoit_macro::HumanoitMacroState;
use foreplay_persona::mhr_static::{
    MHR_STATIC_IDENTITY_COEFFICIENTS, MHR_STATIC_MODEL_PARAMETERS, MhrStaticModel,
};
pub use foreplay_persona::mhr_static::{
    MHR_STATIC_TRIANGLE_COUNT, MHR_STATIC_UV_SPLIT_VERTEX_COUNT, MHR_STATIC_VERTEX_COUNT,
};
use foreplay_persona::runtime_look::{RuntimeLookDocument, RuntimeLookPreviewParams};
use foreplay_persona::{
    PersonaLodTier, PersonaSkinAlbedoSwatch, PersonaSkinRegion, PersonaSkinSurfaceSpec,
    SkinComplexionParams,
};
use foreplay_render::{
    PersonaAuthoredSkinChannels, PersonaCameraOverride, PersonaGpuFrameDispatch, PersonaMeshInput,
    PersonaStudioLightingOverride, WgpuRenderDevice,
    persona_person_gpu::{PersonGpuRenderOptions, render_person_surface_maps_rgba},
    persona_portrait::PortraitLookdevPreset,
};

/// The canonical MPL-2.0 body-base loader/evaluator also used by the Player
/// (`foreplay-player/src/portable_persona/glb.rs`). The Studio preview
/// delegates to this exact type: same GLB parse, same `BodyControlBase`, same
/// `BodyControlBaseMesh::evaluate` (`evaluate_body_controls`) as the runtime.
pub use foreplay_persona::body_controls_base::{
    BodyControlBaseMesh, MAX_BODY_BASE_INDICES, MAX_BODY_BASE_VERTICES, MAX_STARTER_GLB_BYTES,
    MHR_STARTER_ENV, MHR_STARTER_FILE_NAME, MHR_STARTER_INDICES_SHA256,
    MHR_STARTER_POSITION_SHA256, MHR_STARTER_TRIANGLE_COUNT, MHR_STARTER_VERTEX_COUNT,
    locate_local_mhr_starter,
};

/// Default edge length in pixels of the headless Studio preview render.
pub const PREVIEW_RENDER_SIZE: u32 = 768;

/// Default edge length in pixels of the deterministic procedural skin tile.
pub const SKIN_PREVIEW_TEXTURE_SIZE: u32 = 512;

/// The generated skin tile is repeated this many times across the MHR
/// `TEXCOORD_0` atlas (the Persona mesh sampler is Repeat). One 8 cm tile
/// roughly matches body-surface scale at this repeat.
pub const SKIN_PREVIEW_UV_TILE_REPEAT: f32 = 16.0;

/// Deterministic seed of the skin-surface synthesis used by the preview.
pub const SKIN_PREVIEW_SEED: u64 = 0x5EED_5B0D_7A11_0001;

/// A loaded MHR starter rest-pose base plus the renderer's triangle index
/// buffer. Thin newtype over the shared MPL-2.0 [`BodyControlBaseMesh`]: the
/// preview adds only Studio presentation data (the derived frame, bounds and
/// UV bounds); GLB parsing and body-control evaluation are delegated, not
/// duplicated.
#[derive(Clone, Debug)]
pub struct MhrPreviewBase {
    shared: BodyControlBaseMesh,
}

impl MhrPreviewBase {
    /// Loads a local MHR starter GLB read-only through the shared
    /// [`BodyControlBaseMesh::load`] (canonical path, `.glb` extension, size
    /// cap and bounds-checked accessors). Nothing is written to the path.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        BodyControlBaseMesh::load(path)
            .map(|shared| Self { shared })
            .map_err(|error| format!("MHR preview base: {error}"))
    }

    /// Parses a GLB byte slice through the shared
    /// [`BodyControlBaseMesh::from_glb_bytes`] (single mesh, single triangle
    /// primitive; POSITION/NORMAL/TEXCOORD_0 count-checked).
    pub fn from_glb_bytes(bytes: &[u8]) -> Result<Self, String> {
        BodyControlBaseMesh::from_glb_bytes(bytes).map(|shared| Self { shared })
    }

    /// The shared MPL-2.0 body base this preview delegates to. Alignment
    /// tests and tools can hash/compare it without going through the Studio
    /// wrapper.
    #[must_use]
    pub fn shared(&self) -> &BodyControlBaseMesh {
        &self.shared
    }

    /// Path the base was loaded from.
    #[must_use]
    pub fn source_path(&self) -> &Path {
        self.shared.source_path()
    }

    /// Size in bytes of the source GLB that was parsed.
    #[must_use]
    pub fn source_bytes(&self) -> usize {
        self.shared.source_bytes()
    }

    /// Name of the single GLB mesh (the starter calls it `mesh`).
    #[must_use]
    pub fn mesh_name(&self) -> &str {
        self.shared.mesh_name()
    }

    /// Number of rest-pose vertices in the base.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.shared.vertex_count()
    }

    /// Number of triangles in the base.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.shared.triangle_count()
    }

    /// Triangle list index buffer of the base.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        self.shared.indices()
    }

    /// Rest-pose `NORMAL` accessor (empty when the GLB has no normals).
    #[must_use]
    pub fn normals(&self) -> &[Vec3] {
        self.shared.normals()
    }

    /// `TEXCOORD_0` UVs in glTF top-left origin (empty when the GLB has none).
    #[must_use]
    pub fn uvs(&self) -> &[Vec2] {
        self.shared.uvs()
    }

    /// Whether the base has a full-length `TEXCOORD_0` attribute, which the
    /// procedural skin-look path needs.
    #[must_use]
    pub fn has_uvs(&self) -> bool {
        self.shared.has_uvs()
    }

    /// Bounding box of the `TEXCOORD_0` UVs, if present (Studio-only helper;
    /// the shared base only exposes the raw UVs).
    #[must_use]
    pub fn uv_bounds(&self) -> Option<(Vec2, Vec2)> {
        if !self.has_uvs() {
            return None;
        }
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        for &uv in self.uvs() {
            min = min.min(uv);
            max = max.max(uv);
        }
        Some((min, max))
    }

    /// Rest-pose vertex positions in metres, Y-up.
    #[must_use]
    pub fn rest_vertices(&self) -> &[Vec3] {
        self.shared.rest_vertices()
    }

    /// The `foreplay-persona` evaluation base (rest vertices + the reference
    /// anthropometry the probe assumed, `BodyMeasurements::default()`).
    #[must_use]
    pub fn body_control_base(&self) -> &BodyControlBase {
        self.shared.body_control_base()
    }

    /// Evaluates a body-control state through the shared
    /// [`BodyControlBaseMesh::evaluate`] (the same call Player uses) and
    /// wraps the result in the derived Studio preview frame.
    ///
    /// This is read-only: it never touches a project, a revision ledger or
    /// the source GLB.
    pub fn evaluate_preview(
        &self,
        state: &BodyControlState,
        revision: u64,
    ) -> Result<SuperPersonaPreview, String> {
        let evaluation = self.shared.evaluate(state)?;
        let (bounds_min, bounds_max) = vertex_bounds(&evaluation.vertices);
        Ok(SuperPersonaPreview {
            revision,
            source_path: self.shared.source_path().to_path_buf(),
            mesh_name: self.shared.mesh_name().to_owned(),
            triangle_count: self.shared.triangle_count(),
            vertices: evaluation.vertices,
            measurements: evaluation.measurements,
            moved_vertices: evaluation.moved_vertices,
            max_displacement_m: evaluation.max_displacement_m,
            bounds_min,
            bounds_max,
            override_count: state.override_count(),
            symmetry: state.symmetry(),
        })
    }
}

impl From<BodyControlBaseMesh> for MhrPreviewBase {
    fn from(shared: BodyControlBaseMesh) -> Self {
        Self { shared }
    }
}

impl AsRef<BodyControlBaseMesh> for MhrPreviewBase {
    fn as_ref(&self) -> &BodyControlBaseMesh {
        &self.shared
    }
}

/// One derived Studio preview frame: the current project body controls
/// evaluated on the MHR base. Editor memory only; never serialised into the
/// authored project.
#[derive(Clone, Debug)]
pub struct SuperPersonaPreview {
    /// Program revision this frame was derived from.
    pub revision: u64,
    /// Canonical path of the MHR base GLB (empty for synthetic byte tests).
    pub source_path: PathBuf,
    /// GLB mesh name (`mesh` for the starter).
    pub mesh_name: String,
    /// Number of triangles in the base index buffer.
    pub triangle_count: usize,
    /// Deformed neutral vertex positions in metres (same order/count as base).
    pub vertices: Vec<Vec3>,
    /// Anthropometric measurements after phenotype/proportion evaluation.
    pub measurements: BodyMeasurements,
    /// Vertices displaced by more than 1e-9 m from the rest base.
    pub moved_vertices: usize,
    /// Largest per-vertex displacement from the rest base, in metres.
    pub max_displacement_m: f32,
    /// Bounds of the deformed vertices, metres.
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Number of explicit body-control overrides in the evaluated state.
    pub override_count: usize,
    /// Bilateral symmetry policy of the evaluated state.
    pub symmetry: BodyControlSymmetry,
}

impl SuperPersonaPreview {
    /// Biggest per-vertex displacement in millimetres.
    #[must_use]
    pub fn max_displacement_mm(&self) -> f32 {
        self.max_displacement_m * 1000.0
    }

    /// Fraction (0..=1) of base vertices the evaluated controls moved.
    #[must_use]
    pub fn moved_fraction(&self) -> f32 {
        if self.vertices.is_empty() {
            0.0
        } else {
            self.moved_vertices as f32 / self.vertices.len() as f32
        }
    }

    /// A derived triangle iterator borrowing the deformed vertices.
    pub fn triangles<'a>(&'a self, indices: &'a [u32]) -> impl Iterator<Item = [Vec3; 3]> + 'a {
        indices.chunks_exact(3).map(move |tri| {
            [
                self.vertices[tri[0] as usize],
                self.vertices[tri[1] as usize],
                self.vertices[tri[2] as usize],
            ]
        })
    }
}

// ---------------------------------------------------------------------------
// Persisted Humanoit macro → official MHR v1.2.2 static evaluator preview
// ---------------------------------------------------------------------------

/// Environment variable naming the local official MHR v1.2.2 `rig.npz`.
pub const MHR_RIG_NPZ_ENV: &str = "FOREPLAY_MHR_RIG_NPZ";

/// Environment variable naming the local official MHR v1.2.2 `lod1.npz`.
pub const MHR_LOD1_NPZ_ENV: &str = "FOREPLAY_MHR_LOD1_NPZ";

/// Both official NPZ paths from the environment, when both are set and
/// non-empty. The files remain caller-owned local assets (never shipped).
#[must_use]
pub fn mhr_static_env_paths() -> Option<(PathBuf, PathBuf)> {
    let rig = std::env::var_os(MHR_RIG_NPZ_ENV).filter(|value| !value.is_empty())?;
    let lod1 = std::env::var_os(MHR_LOD1_NPZ_ENV).filter(|value| !value.is_empty())?;
    Some((PathBuf::from(rig), PathBuf::from(lod1)))
}

/// Derived mapping from the Studio GLB's 19,455-vertex order (`MhrPreviewBase`
/// POSITION/TEXCOORD_0 order for the MHR Full Body Starter) onto the official
/// MHR v1.2.2 LOD1 18,439-vertex order that [`MhrStaticModel`] evaluates.
///
/// The official NPZ `texcoord_faces` / `uv_split_source_indices()` order is the
/// official TEXCOORD vertex order, which is **not** the local starter GLB's
/// vertex order (the GLB UV multiset equals the NPZ texcoord set, at a
/// different permutation). This map is derived from rest positions with the
/// round-13 probe algorithm (1e-5 m quantised key hash + neighbour/nearest
/// fallback) and is checked against the official triangle list and full LOD1
/// vertex coverage before use.
#[derive(Clone, Debug)]
pub struct MhrStaticGlbOrderMap {
    glb_to_lod1: Vec<u32>,
    max_position_error_m: f32,
    neighbor_fallback_vertices: usize,
}

impl MhrStaticGlbOrderMap {
    /// For every Studio GLB vertex, the official LOD1 source vertex.
    #[must_use]
    pub fn glb_to_lod1(&self) -> &[u32] {
        &self.glb_to_lod1
    }

    /// Largest rest-position match error of the map, in metres.
    #[must_use]
    pub fn max_position_error_m(&self) -> f32 {
        self.max_position_error_m
    }

    /// Number of GLB vertices that needed the neighbouring-quantisation-cell
    /// fallback (a rounding boundary at 1e-5 m).
    #[must_use]
    pub fn neighbor_fallback_vertices(&self) -> usize {
        self.neighbor_fallback_vertices
    }
}

/// Loaded official MHR v1.2.2 static evaluator arrays plus the derived map
/// from one Studio preview GLB vertex order to the official LOD1 order.
///
/// Editor-side derived data only; never persisted, never written into the
/// project or the base GLB.
#[derive(Clone, Debug)]
pub struct MhrStaticPreviewModel {
    model: MhrStaticModel,
    glb_map: MhrStaticGlbOrderMap,
    rig_npz: PathBuf,
    lod1_npz: PathBuf,
}

impl MhrStaticPreviewModel {
    /// Loads caller-supplied official `rig.npz` / `lod1.npz` and derives the
    /// GLB-order map against `base` (the Studio preview base).
    pub fn load(
        rig_npz: impl AsRef<Path>,
        lod1_npz: impl AsRef<Path>,
        base: &MhrPreviewBase,
    ) -> Result<Self, String> {
        let rig_npz = rig_npz.as_ref();
        let lod1_npz = lod1_npz.as_ref();
        let model = MhrStaticModel::load(rig_npz, lod1_npz)
            .map_err(|error| format!("MHR static model: {error}"))?;
        let glb_map = map_mhr_static_to_glb_order(base, &model)?;
        Ok(Self {
            model,
            glb_map,
            rig_npz: rig_npz.to_path_buf(),
            lod1_npz: lod1_npz.to_path_buf(),
        })
    }

    /// The native MHR static evaluator.
    #[must_use]
    pub fn model(&self) -> &MhrStaticModel {
        &self.model
    }

    /// The derived GLB-order vertex map.
    #[must_use]
    pub fn glb_map(&self) -> &MhrStaticGlbOrderMap {
        &self.glb_map
    }

    #[must_use]
    pub fn rig_npz(&self) -> &Path {
        &self.rig_npz
    }

    #[must_use]
    pub fn lod1_npz(&self) -> &Path {
        &self.lod1_npz
    }
}

/// One derived Studio preview frame from the persisted Humanoit 29-control
/// macro state, evaluated by the native MHR v1.2.2 static evaluator and
/// expressed in the Studio GLB vertex order used by the clay/skin renderer.
#[derive(Clone, Debug)]
pub struct SuperPersonaMacroPreview {
    /// Program revision this frame was derived from.
    pub revision: u64,
    /// Canonical path of the MHR starter GLB carrying the preview UVs/triangles.
    pub source_path: PathBuf,
    /// GLB mesh name (`mesh` for the starter).
    pub mesh_name: String,
    /// Number of triangles in the GLB index buffer.
    pub triangle_count: usize,
    /// 19,455 macro-evaluated vertices in the Studio GLB vertex order (metres).
    pub vertices: Vec<Vec3>,
    /// Explicit macro overrides in the evaluated state.
    pub override_count: usize,
    /// Vertices displaced from the GLB starter rest vertices.
    pub moved_vertices: usize,
    /// Largest per-vertex displacement from the GLB starter rest vertices, m.
    pub max_displacement_m: f32,
    /// Bounds of the deformed vertices, metres.
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Official LOD1 vertex count before the GLB-order expansion (18,439).
    pub lod1_vertex_count: usize,
    /// Extra seam-copy vertices in the 19,455 GLB order (1,016).
    pub uv_split_extra_vertices: usize,
    /// Rest-position error of the derived GLB → LOD1 vertex map, metres.
    pub mapping_max_error_m: f32,
}

impl SuperPersonaMacroPreview {
    /// Biggest per-vertex displacement in millimetres.
    #[must_use]
    pub fn max_displacement_mm(&self) -> f32 {
        self.max_displacement_m * 1000.0
    }

    /// Fraction (0..=1) of base vertices the macro moved.
    #[must_use]
    pub fn moved_fraction(&self) -> f32 {
        if self.vertices.is_empty() {
            0.0
        } else {
            self.moved_vertices as f32 / self.vertices.len() as f32
        }
    }
}

/// Derives the Studio-GLB-order → official-LOD1-order map and validates it
/// against the official triangle list and full LOD1 vertex coverage.
pub fn map_mhr_static_to_glb_order(
    base: &MhrPreviewBase,
    model: &MhrStaticModel,
) -> Result<MhrStaticGlbOrderMap, String> {
    if base.vertex_count() != MHR_STATIC_UV_SPLIT_VERTEX_COUNT
        || base.triangle_count() != MHR_STATIC_TRIANGLE_COUNT
    {
        return Err(format!(
            "Humanoit macro preview needs the MHR Full Body Starter shape \
             ({MHR_STATIC_UV_SPLIT_VERTEX_COUNT} GLB vertices / \
             {MHR_STATIC_TRIANGLE_COUNT} triangles); the loaded base has {} / {}",
            base.vertex_count(),
            base.triangle_count()
        ));
    }
    // Zero identity + zero model parameters is the official neutral LOD1 rest
    // shape (the same comparison the round-13 vertex-map probe made with GLB
    // POSITION).
    let neutral = model.evaluate(
        &[0.0f32; MHR_STATIC_IDENTITY_COEFFICIENTS],
        &[0.0f32; MHR_STATIC_MODEL_PARAMETERS],
    )?;
    if neutral.vertices_m.len() != MHR_STATIC_VERTEX_COUNT {
        return Err(format!(
            "MHR static model returned {} vertices, expected {MHR_STATIC_VERTEX_COUNT}",
            neutral.vertices_m.len()
        ));
    }
    let lod1 = &neutral.vertices_m;
    let quantize = |position: Vec3| -> [i64; 3] {
        [
            (position.x as f64 * 1.0e5).round() as i64,
            (position.y as f64 * 1.0e5).round() as i64,
            (position.z as f64 * 1.0e5).round() as i64,
        ]
    };
    let mut lookup: HashMap<[i64; 3], u32> = HashMap::with_capacity(lod1.len());
    for (index, &vertex) in lod1.iter().enumerate() {
        lookup.entry(quantize(vertex)).or_insert(index as u32);
    }
    if lookup.len() != MHR_STATIC_VERTEX_COUNT {
        return Err(format!(
            "MHR static LOD1 rest positions are not unique on the 1e-5 m grid \
             ({} keys for {MHR_STATIC_VERTEX_COUNT} vertices)",
            lookup.len()
        ));
    }
    let mut glb_to_lod1 = vec![0u32; base.vertex_count()];
    let mut max_position_error_m = 0.0f32;
    let mut neighbor_fallback_vertices = 0usize;
    for (index, &vertex) in base.rest_vertices().iter().enumerate() {
        let key = quantize(vertex);
        let source = if let Some(&source) = lookup.get(&key) {
            source
        } else {
            neighbor_fallback_vertices += 1;
            let mut best: Option<(f32, u32)> = None;
            for dx in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dz in -1..=1i64 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        if let Some(&candidate) =
                            lookup.get(&[key[0] + dx, key[1] + dy, key[2] + dz])
                        {
                            let distance = lod1[candidate as usize].distance_squared(vertex);
                            if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                                best = Some((distance, candidate));
                            }
                        }
                    }
                }
            }
            match best {
                Some((_, candidate)) => candidate,
                None => {
                    // Last-resort full nearest scan (still bounded and rare).
                    let mut best_index = 0u32;
                    let mut best_distance = f32::INFINITY;
                    for (candidate, &position) in lod1.iter().enumerate() {
                        let distance = position.distance_squared(vertex);
                        if distance < best_distance {
                            best_distance = distance;
                            best_index = candidate as u32;
                        }
                    }
                    best_index
                }
            }
        };
        glb_to_lod1[index] = source;
        max_position_error_m = max_position_error_m.max(lod1[source as usize].distance(vertex));
    }
    if !(max_position_error_m <= 1.0e-4) {
        return Err(format!(
            "MHR static GLB→LOD1 vertex map has rest-position error \
             {max_position_error_m:.3e} m (tolerance 1e-4 m)"
        ));
    }
    let mut covered = vec![false; lod1.len()];
    for &source in &glb_to_lod1 {
        covered[source as usize] = true;
    }
    if covered.iter().any(|&seen| !seen) {
        return Err(format!(
            "MHR static GLB→LOD1 vertex map covers {} of {MHR_STATIC_VERTEX_COUNT} LOD1 vertices",
            covered.iter().filter(|&&seen| seen).count()
        ));
    }
    let official = model.triangle_indices();
    if official.len() != base.indices().len() {
        return Err(format!(
            "MHR static triangle count {} differs from the GLB index count {}",
            official.len(),
            base.indices().len()
        ));
    }
    for (corner, (&glb_index, &lod1_index)) in
        base.indices().iter().zip(official.iter()).enumerate()
    {
        if glb_to_lod1[glb_index as usize] != lod1_index {
            return Err(format!(
                "MHR static GLB→LOD1 vertex map fails the official topology check at \
                 triangle corner {corner}: GLB vertex {glb_index} maps to LOD1 {} but the \
                 official face expects {lod1_index}",
                glb_to_lod1[glb_index as usize]
            ));
        }
    }
    Ok(MhrStaticGlbOrderMap {
        glb_to_lod1,
        max_position_error_m,
        neighbor_fallback_vertices,
    })
}

/// Evaluates the persisted Humanoit macro state through the native MHR static
/// evaluator (`MhrStaticModel::evaluate_mapping` — the same evaluation that
/// `CharacterDocument::evaluate_humanoit_macro` performs) and maps the 18,439
/// LOD1 vertices into the 19,455 Studio GLB order used by the existing clay
/// and skin preview renderer.
pub fn evaluate_humanoit_macro_preview(
    base: &MhrPreviewBase,
    model: &MhrStaticPreviewModel,
    state: &HumanoitMacroState,
    revision: u64,
) -> Result<SuperPersonaMacroPreview, String> {
    let evaluation = model.model.evaluate_mapping(&state.mhr_mapping())?;
    if evaluation.vertices_m.len() != MHR_STATIC_VERTEX_COUNT {
        return Err(format!(
            "MHR static evaluation returned {} vertices, expected {MHR_STATIC_VERTEX_COUNT}",
            evaluation.vertices_m.len()
        ));
    }
    let glb_to_lod1 = model.glb_map.glb_to_lod1();
    if glb_to_lod1.len() != base.vertex_count() {
        return Err(format!(
            "MHR static GLB→LOD1 map has {} entries for a {}-vertex base",
            glb_to_lod1.len(),
            base.vertex_count()
        ));
    }
    let vertices: Vec<Vec3> = glb_to_lod1
        .iter()
        .map(|&source| evaluation.vertices_m[source as usize])
        .collect();
    let (bounds_min, bounds_max) = vertex_bounds(&vertices);
    let mut moved_vertices = 0usize;
    let mut max_displacement_m = 0.0f32;
    for (&before, &after) in base.rest_vertices().iter().zip(&vertices) {
        let distance = before.distance(after);
        if distance > 1.0e-9 {
            moved_vertices += 1;
        }
        max_displacement_m = max_displacement_m.max(distance);
    }
    Ok(SuperPersonaMacroPreview {
        revision,
        source_path: base.source_path().to_path_buf(),
        mesh_name: base.mesh_name().to_owned(),
        triangle_count: base.triangle_count(),
        vertices,
        override_count: state.override_count(),
        moved_vertices,
        max_displacement_m,
        bounds_min,
        bounds_max,
        lod1_vertex_count: MHR_STATIC_VERTEX_COUNT,
        uv_split_extra_vertices: MHR_STATIC_UV_SPLIT_VERTEX_COUNT - MHR_STATIC_VERTEX_COUNT,
        mapping_max_error_m: model.glb_map.max_position_error_m(),
    })
}

/// Recomputes area-weighted vertex normals from deformed triangles so the
/// headless renderer shades the evaluated surface rather than the rest pose.
#[must_use]
pub fn recompute_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for triangle in indices.chunks_exact(3) {
        let (a, b, c) = (
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        );
        let (Some(&pa), Some(&pb), Some(&pc)) =
            (positions.get(a), positions.get(b), positions.get(c))
        else {
            continue;
        };
        let area_normal = (pb - pa).cross(pc - pa);
        if area_normal.is_finite() {
            normals[a] += area_normal;
            normals[b] += area_normal;
            normals[c] += area_normal;
        }
    }
    for normal in &mut normals {
        *normal = normal.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

// ---------------------------------------------------------------------------
// Procedural skin look (`foreplay-persona::skin_synthesis` maps)
// ---------------------------------------------------------------------------

/// Which surface inputs the preview renderer supplies to [`PersonaMeshInput`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreviewLook {
    /// Untextured Persona clay (no albedo/normal/SRMF maps).
    #[default]
    Clay,
    /// Deterministic `foreplay-persona::skin_synthesis` tile mapped across the
    /// MHR `TEXCOORD_0` atlas: albedo + normal + SRMF.
    Skin,
}

impl PreviewLook {
    /// Stable label used in reports/status text.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clay => "clay",
            Self::Skin => "skin",
        }
    }
}

/// Deterministic CPU-generated skin maps for the procedural Studio look.
#[derive(Clone, Debug)]
pub struct SkinPreviewTextures {
    /// Square edge length in pixels.
    pub size: u32,
    /// sRGB RGBA8 albedo derived from [`PersonaSkinAlbedoSwatch`] + masks.
    pub albedo_rgba: Vec<u8>,
    /// Linear RGBA8 OpenGL/glTF tangent-space normal map (+Y up).
    pub normal_rgba: Vec<u8>,
    /// Linear RGBA8: R specular, G roughness, B microcavity, A flush.
    pub srmf_rgba: Vec<u8>,
    /// Linear RGBA8: R vellus peach-fuzz sheen mask (`t_authored_fuzz`).
    pub fuzz_rgba: Vec<u8>,
    /// Linear RGBA8: RGB dermal scatter mean free path scale (`t_authored_mfp`).
    pub mean_free_path_rgba: Vec<u8>,
    /// Digest of the underlying `PersonaSkinSurface` manifest (source of truth
    /// for the synthesized channels).
    pub surface_digest_sha256: String,
    /// Jittered pore grid used by the synthesis.
    pub pore_grid: [u32; 2],
    pub seed: u64,
    pub region: PersonaSkinRegion,
}

/// Returns the cached deterministic skin maps for `size` (64..=1024 px).
///
/// The tile is synthesized once per process per size by
/// `foreplay-persona::skin_synthesis` (`PersonaSkinSurfaceSpec::synthesize`)
/// and converted with `PersonaSkinSurface::albedo_with_swatch`, the surface
/// `normal_xyz` and its specular/roughness/microcavity/flush channels. No
/// file is read or written; nothing here is an authored texture.
pub fn skin_preview_textures(size: u32) -> Result<Arc<SkinPreviewTextures>, String> {
    if !(64..=1024).contains(&size) {
        return Err(format!(
            "skin preview texture size {size} is outside 64..=1024"
        ));
    }
    static CACHE: OnceLock<Mutex<HashMap<u32, Arc<SkinPreviewTextures>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(textures) = cache.get(&size) {
        return Ok(Arc::clone(textures));
    }
    let textures = Arc::new(synthesize_skin_preview_textures(size, None)?);
    cache.insert(size, Arc::clone(&textures));
    Ok(textures)
}

/// Round-38 preview consumer for [`RuntimeLookPreviewParams`]: same
/// deterministic skin maps, synthesized with the authored skin roughness,
/// accent-flush mean and foundation tint applied where the existing Persona
/// preview path supports them. `None` / empty params return the exact legacy
/// `skin_preview_textures(size)` cache entry (default behavior unchanged).
pub fn skin_preview_textures_with_look(
    size: u32,
    params: Option<&RuntimeLookPreviewParams>,
) -> Result<Arc<SkinPreviewTextures>, String> {
    if !(64..=1024).contains(&size) {
        return Err(format!(
            "skin preview texture size {size} is outside 64..=1024"
        ));
    }
    let Some(params) = params else {
        return skin_preview_textures(size);
    };
    if params.is_empty() {
        return skin_preview_textures(size);
    }
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<SkinPreviewTextures>>>> = OnceLock::new();
    let key = format!(
        "{size}|{:?}|{:?}|{:?}|{:?}",
        params.skin_roughness,
        params.accent_redness_mean,
        params.foundation_linear_rgb,
        params.foundation_intensity
    );
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(textures) = cache.get(&key) {
        return Ok(Arc::clone(textures));
    }
    let textures = Arc::new(synthesize_skin_preview_textures(size, Some(params))?);
    cache.insert(key, Arc::clone(&textures));
    Ok(textures)
}

fn look_surface_spec(size: u32, params: &RuntimeLookPreviewParams) -> PersonaSkinSurfaceSpec {
    let mut spec = PersonaSkinSurfaceSpec::new(
        size,
        size,
        [0.08, 0.08],
        PersonaSkinRegion::Body,
        SKIN_PREVIEW_SEED,
    );
    if let Some(roughness) = params.skin_roughness {
        spec.base_roughness = roughness.clamp(0.0, 1.0);
    }
    if let Some(flush) = params.accent_redness_mean {
        spec.base_flush = flush.clamp(0.0, 1.0);
    }
    spec
}

fn look_albedo_swatch(params: &RuntimeLookPreviewParams) -> PersonaSkinAlbedoSwatch {
    let mut swatch = PersonaSkinAlbedoSwatch::default();
    if let (Some(rgb), Some(intensity)) =
        (params.foundation_linear_rgb, params.foundation_intensity)
    {
        let t = intensity.clamp(0.0, 1.0);
        for (base, tint) in swatch.base_linear_rgb.iter_mut().zip(rgb) {
            *base = *base * (1.0 - t) + tint.clamp(0.0, 1.0) * t;
        }
    }
    swatch
}

/// The `SkinComplexionParams` the preview shader consumes for a look:
/// authored `freckles.density` -> `freckle_density`, mean accent redness ->
/// `hemoglobin_flush`; all other fields stay the legacy defaults.
#[must_use]
pub fn preview_look_complexion(params: Option<&RuntimeLookPreviewParams>) -> SkinComplexionParams {
    let mut complexion = SkinComplexionParams::default();
    let Some(params) = params else {
        return complexion;
    };
    if let Some(density) = params.freckle_density {
        complexion.freckle_density = density.clamp(0.0, 1.0);
    }
    if let Some(flush) = params.accent_redness_mean {
        complexion.hemoglobin_flush = flush.clamp(0.0, 1.0);
    }
    complexion
}

fn synthesize_skin_preview_textures(
    size: u32,
    params: Option<&RuntimeLookPreviewParams>,
) -> Result<SkinPreviewTextures, String> {
    let spec = match params {
        Some(params) => look_surface_spec(size, params),
        None => PersonaSkinSurfaceSpec::new(
            size,
            size,
            [0.08, 0.08],
            PersonaSkinRegion::Body,
            SKIN_PREVIEW_SEED,
        ),
    };
    let surface = spec
        .synthesize()
        .map_err(|error| format!("skin synthesis failed: {error}"))?;
    let swatch = match params {
        Some(params) => look_albedo_swatch(params),
        None => PersonaSkinAlbedoSwatch::default(),
    };
    let albedo = surface
        .albedo_with_swatch(&swatch)
        .map_err(|error| format!("skin albedo swatch failed: {error}"))?;
    let count = (size as usize) * (size as usize);
    if surface.pixel_count() != count
        || albedo.len() != count
        || surface.channels.normal_xyz.len() != count
        || surface.channels.specular.len() != count
        || surface.channels.roughness.len() != count
        || surface.channels.microcavity.len() != count
        || surface.channels.flush.len() != count
        || surface.channels.vellus.len() != count
        || surface.channels.microsulci.len() != count
    {
        return Err(
            "skin synthesis returned channel lengths that do not match its size".to_owned(),
        );
    }
    let mut albedo_rgba = Vec::with_capacity(count * 4);
    for color in &albedo {
        albedo_rgba.extend_from_slice(&[
            linear_to_srgb_byte(color[0]),
            linear_to_srgb_byte(color[1]),
            linear_to_srgb_byte(color[2]),
            255,
        ]);
    }
    let mut normal_rgba = Vec::with_capacity(count * 4);
    for normal in &surface.channels.normal_xyz {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        let inverse = if length.is_finite() && length > 1.0e-6 {
            1.0 / length
        } else {
            0.0
        };
        let (x, y, z) = if inverse == 0.0 {
            (0.0, 0.0, 1.0)
        } else {
            (
                normal[0] * inverse,
                normal[1] * inverse,
                normal[2] * inverse,
            )
        };
        normal_rgba.extend_from_slice(&[
            quantize_byte(0.5 + 0.5 * x),
            quantize_byte(0.5 + 0.5 * y),
            quantize_byte(0.5 + 0.5 * z),
            255,
        ]);
    }
    let mut srmf_rgba = Vec::with_capacity(count * 4);
    let mut fuzz_rgba = Vec::with_capacity(count * 4);
    let mut mean_free_path_rgba = Vec::with_capacity(count * 4);
    for index in 0..count {
        let cavity = surface.channels.microcavity[index].clamp(0.0, 1.0);
        let flush = surface.channels.flush[index].clamp(0.0, 1.0);
        let sulci = surface.channels.microsulci[index].clamp(0.0, 1.0);
        srmf_rgba.extend_from_slice(&[
            quantize_byte(surface.channels.specular[index]),
            quantize_byte(surface.channels.roughness[index]),
            quantize_byte(cavity),
            quantize_byte(flush),
        ]);
        fuzz_rgba.extend_from_slice(&[quantize_byte(surface.channels.vellus[index]), 0, 0, 255]);
        let mfp_base = (0.94 - 0.16 * cavity - 0.08 * sulci + 0.06 * flush).clamp(0.55, 1.0);
        mean_free_path_rgba.extend_from_slice(&[
            quantize_byte((mfp_base * 1.04).clamp(0.55, 1.0)),
            quantize_byte((mfp_base * 0.88).clamp(0.45, 1.0)),
            quantize_byte((mfp_base * 0.72).clamp(0.35, 1.0)),
            255,
        ]);
    }
    let manifest = surface.manifest();
    Ok(SkinPreviewTextures {
        size,
        albedo_rgba,
        normal_rgba,
        srmf_rgba,
        fuzz_rgba,
        mean_free_path_rgba,
        surface_digest_sha256: manifest.digest_sha256,
        pore_grid: surface.pore_grid,
        seed: spec.seed,
        region: spec.region,
    })
}

fn quantize_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Linear-light → sRGB byte (the renderer uploads albedo as
/// `Rgba8UnormSrgb`, so the swatch's linear RGB must be encoded here).
fn linear_to_srgb_byte(value: f32) -> u8 {
    let value = value.clamp(0.0, 1.0);
    let encoded = if value <= 0.0031308 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    quantize_byte(encoded)
}

/// Renders the deformed preview geometry headlessly with the Persona
/// character renderer used by the source preview (untextured clay look).
///
/// Returns tightly packed RGBA8 pixels (`width * height * 4` bytes). The
/// result is deterministic for a given base/frame/size and does not write
/// anything.
pub fn render_preview_rgba(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    render_preview_rgba_look(
        base,
        preview,
        width,
        height,
        PreviewLook::Clay,
        SKIN_PREVIEW_TEXTURE_SIZE,
    )
}

/// Renders the deformed preview geometry with the default procedural skin
/// look (512 px tile, 16× UV repeat; see [`PreviewLook::Skin`]).
pub fn render_preview_skin_rgba(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    render_preview_rgba_look(
        base,
        preview,
        width,
        height,
        PreviewLook::Skin,
        SKIN_PREVIEW_TEXTURE_SIZE,
    )
}

/// Renders the deformed preview geometry with the selected look.
///
/// `PreviewLook::Skin` requires the base `TEXCOORD_0` UVs (the MHR starter
/// has them); the generated tile is sampled through `uv *
/// SKIN_PREVIEW_UV_TILE_REPEAT` on the renderer's Repeat sampler. The clay
/// look ignores UVs and keeps the round-5 untextured path available as a
/// fallback.
pub fn render_preview_rgba_look(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
) -> Result<Vec<u8>, String> {
    if preview.triangle_count != base.triangle_count() {
        return Err(format!(
            "preview has {} triangles but the base has {}",
            preview.triangle_count,
            base.triangle_count()
        ));
    }
    render_preview_vertices_look(
        base,
        &preview.vertices,
        width,
        height,
        look,
        skin_texture_size,
        None,
    )
}

/// Round-38 preview consumer: same as [`render_preview_rgba_look`] but feeds
/// the authored RuntimeLook-derived parameters into the Persona skin dispatch
/// (`SkinComplexionParams::freckle_density` / `hemoglobin_flush`) and into the
/// synthesized skin maps (`base_roughness`, `base_flush`, foundation tint).
/// `None` is byte-identical to the legacy path.
pub fn render_preview_rgba_look_with_look_params(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    look_params: Option<&RuntimeLookPreviewParams>,
) -> Result<Vec<u8>, String> {
    if preview.triangle_count != base.triangle_count() {
        return Err(format!(
            "preview has {} triangles but the base has {}",
            preview.triangle_count,
            base.triangle_count()
        ));
    }
    render_preview_vertices_look(
        base,
        &preview.vertices,
        width,
        height,
        look,
        skin_texture_size,
        look_params,
    )
}

/// Round-38 production consumer: build the preview parameter subset from a
/// typed [`RuntimeLookDocument`] and render the MHR preview with it applied
/// (skin roughness, freckle density, accent-flush mean, foundation tint).
pub fn render_preview_rgba_look_from_runtime_look(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    document: &RuntimeLookDocument,
) -> Result<Vec<u8>, String> {
    let params = document.preview_params();
    render_preview_rgba_look_with_look_params(
        base,
        preview,
        width,
        height,
        look,
        skin_texture_size,
        Some(&params),
    )
}

fn preview_gpu_device() -> &'static WgpuRenderDevice {
    static GPU: OnceLock<WgpuRenderDevice> = OnceLock::new();
    GPU.get_or_init(WgpuRenderDevice::new_or_fallback)
}

/// Renders a macro-derived preview frame (Humanoit macro evaluation in Studio
/// GLB vertex order) through the same clay/skin renderer.
pub fn render_macro_preview_rgba_look(
    base: &MhrPreviewBase,
    preview: &SuperPersonaMacroPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
) -> Result<Vec<u8>, String> {
    if preview.triangle_count != base.triangle_count() {
        return Err(format!(
            "macro preview has {} triangles but the base has {}",
            preview.triangle_count,
            base.triangle_count()
        ));
    }
    render_preview_vertices_look(
        base,
        &preview.vertices,
        width,
        height,
        look,
        skin_texture_size,
        None,
    )
}

/// Renders a macro-derived preview frame with explicit camera and studio
/// lighting overrides.
#[allow(clippy::too_many_arguments)]
pub fn render_macro_preview_rgba_with_lookdev(
    base: &MhrPreviewBase,
    preview: &SuperPersonaMacroPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    camera: Option<&PersonaCameraOverride>,
    lighting: Option<&PersonaStudioLightingOverride>,
) -> Result<Vec<u8>, String> {
    if preview.triangle_count != base.triangle_count() {
        return Err(format!(
            "macro preview has {} triangles but the base has {}",
            preview.triangle_count,
            base.triangle_count()
        ));
    }
    render_preview_vertices_look_with_pelvis(
        base,
        &preview.vertices,
        width,
        height,
        look,
        skin_texture_size,
        None,
        None,
        None,
        camera,
        lighting,
    )
}

fn render_preview_vertices_look(
    base: &MhrPreviewBase,
    vertices: &[Vec3],
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    look_params: Option<&RuntimeLookPreviewParams>,
) -> Result<Vec<u8>, String> {
    render_preview_vertices_look_with_pelvis(
        base,
        vertices,
        width,
        height,
        look,
        skin_texture_size,
        look_params,
        None,
        None,
        None,
        None,
    )
}

/// Renders a body preview with an optional opt-in Catmull-Clark pelvic surface
/// stitched directly onto the deformed MHR crotch and passed to `WgpuRenderDevice`.
pub fn render_preview_rgba_with_pelvis(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    look_params: Option<&RuntimeLookPreviewParams>,
    pelvis: Option<(
        &crate::super_persona_pelvis::StudioPelvicSurfaceConfig,
        &foreplay_physiology::PelvicTissueDrive,
        Option<&[(bevy_math::Quat, Option<Vec3>)]>,
    )>,
) -> Result<Vec<u8>, String> {
    render_preview_rgba_with_pelvis_and_complexion(
        base,
        preview,
        width,
        height,
        look,
        skin_texture_size,
        look_params,
        pelvis,
        None,
    )
}

/// Renders a body preview with optional opt-in pelvic stitching and optional
/// live physiology-modulated [`SkinComplexionParams`].
#[allow(clippy::too_many_arguments)]
pub fn render_preview_rgba_with_pelvis_and_complexion(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    look_params: Option<&RuntimeLookPreviewParams>,
    pelvis: Option<(
        &crate::super_persona_pelvis::StudioPelvicSurfaceConfig,
        &foreplay_physiology::PelvicTissueDrive,
        Option<&[(bevy_math::Quat, Option<Vec3>)]>,
    )>,
    complexion_override: Option<&SkinComplexionParams>,
) -> Result<Vec<u8>, String> {
    render_preview_rgba_with_lookdev(
        base,
        preview,
        width,
        height,
        look,
        skin_texture_size,
        look_params,
        pelvis,
        complexion_override,
        None,
        None,
    )
}

/// Renders a body preview with optional pelvic stitching, live complexion, and
/// explicit GPU camera and studio lighting overrides.
#[allow(clippy::too_many_arguments)]
pub fn render_preview_rgba_with_lookdev(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    look_params: Option<&RuntimeLookPreviewParams>,
    pelvis: Option<(
        &crate::super_persona_pelvis::StudioPelvicSurfaceConfig,
        &foreplay_physiology::PelvicTissueDrive,
        Option<&[(bevy_math::Quat, Option<Vec3>)]>,
    )>,
    complexion_override: Option<&SkinComplexionParams>,
    camera: Option<&PersonaCameraOverride>,
    lighting: Option<&PersonaStudioLightingOverride>,
) -> Result<Vec<u8>, String> {
    if preview.triangle_count != base.triangle_count() {
        return Err(format!(
            "preview has {} triangles but the base has {}",
            preview.triangle_count,
            base.triangle_count()
        ));
    }
    render_preview_vertices_look_with_pelvis(
        base,
        &preview.vertices,
        width,
        height,
        look,
        skin_texture_size,
        look_params,
        pelvis,
        complexion_override,
        camera,
        lighting,
    )
}

/// Renders a live [`foreplay_people::Person`] directly through the Persona GPU
/// pipeline without requiring a local MHR starter GLB.
pub fn render_biological_person_preview_rgba(
    person: &foreplay_people::Person,
    flex: Option<&foreplay_people::VoluntaryFlex>,
    complexion: &SkinComplexionParams,
    camera: &PersonaCameraOverride,
    lighting: &PersonaStudioLightingOverride,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return Err(format!(
            "biological preview render size {width}x{height} is outside 1..=4096"
        ));
    }
    let opts = PersonGpuRenderOptions {
        width,
        height,
        camera: *camera,
        lookdev: PortraitLookdevPreset::StudioNeutral,
        lighting_override: Some(*lighting),
        complexion: *complexion,
        disp_scale: 1.0,
    };
    let rgba = render_person_surface_maps_rgba(preview_gpu_device(), person, flex, None, &opts)?;
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(format!(
            "biological preview renderer returned {} RGBA bytes, expected {expected}",
            rgba.len()
        ));
    }
    Ok(rgba)
}

#[allow(clippy::too_many_arguments)]
fn render_preview_vertices_look_with_pelvis(
    base: &MhrPreviewBase,
    vertices: &[Vec3],
    width: u32,
    height: u32,
    look: PreviewLook,
    skin_texture_size: u32,
    look_params: Option<&RuntimeLookPreviewParams>,
    pelvis: Option<(
        &crate::super_persona_pelvis::StudioPelvicSurfaceConfig,
        &foreplay_physiology::PelvicTissueDrive,
        Option<&[(bevy_math::Quat, Option<Vec3>)]>,
    )>,
    complexion_override: Option<&SkinComplexionParams>,
    camera: Option<&PersonaCameraOverride>,
    lighting: Option<&PersonaStudioLightingOverride>,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return Err(format!(
            "preview render size {width}x{height} is outside 1..=4096"
        ));
    }
    if vertices.len() != base.vertex_count() {
        return Err(format!(
            "preview has {} vertices but the base has {}",
            vertices.len(),
            base.vertex_count()
        ));
    }
    let textures = match look {
        PreviewLook::Clay => None,
        PreviewLook::Skin => {
            if !base.has_uvs() {
                return Err(
                    "skin look needs TEXCOORD_0 UVs on the MHR preview base; the clay look \
                     remains available as the fallback"
                        .to_owned(),
                );
            }
            Some(skin_preview_textures_with_look(
                skin_texture_size,
                look_params,
            )?)
        }
    };
    let stitched = pelvis.and_then(|(cfg, drive, bus)| {
        if !cfg.enabled {
            return None;
        }
        Some(
            crate::super_persona_pelvis::stitch_pelvic_surface_onto_preview_mesh(
                vertices,
                base.indices(),
                base.uvs(),
                cfg,
                drive,
                bus,
            ),
        )
    });
    let (render_pos, render_idx, base_uvs) = match stitched.as_ref() {
        Some(s) => (s.positions.as_slice(), s.indices.as_slice(), s.uvs.as_slice()),
        None => (vertices, base.indices(), base.uvs()),
    };
    let normals = recompute_normals(render_pos, render_idx);
    let uvs: Vec<Vec2> = match textures {
        Some(_) => base_uvs
            .iter()
            .map(|uv| *uv * SKIN_PREVIEW_UV_TILE_REPEAT)
            .collect(),
        None => vec![Vec2::ZERO; render_pos.len()],
    };
    let complexion = complexion_override
        .copied()
        .unwrap_or_else(|| preview_look_complexion(look_params));
    let dispatch = PersonaGpuFrameDispatch::from_persona(
        &complexion,
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    );
    let mesh = PersonaMeshInput {
        positions: render_pos,
        normals: &normals,
        uvs: &uvs,
        indices: render_idx,
        albedo_rgba: textures.as_ref().map(|textures| {
            (
                textures.albedo_rgba.as_slice(),
                textures.size,
                textures.size,
            )
        }),
        normal_rgba: textures.as_ref().map(|textures| {
            (
                textures.normal_rgba.as_slice(),
                textures.size,
                textures.size,
            )
        }),
        srmf_rgba: textures
            .as_ref()
            .map(|textures| (textures.srmf_rgba.as_slice(), textures.size, textures.size)),
        authored_skin: textures
            .as_ref()
            .map(|textures| PersonaAuthoredSkinChannels {
                metallic_rgba: None,
                fuzz_rgba: Some((textures.fuzz_rgba.as_slice(), textures.size, textures.size)),
                mean_free_path_rgba: Some((
                    textures.mean_free_path_rgba.as_slice(),
                    textures.size,
                    textures.size,
                )),
            }),
    };
    let rgba = preview_gpu_device().render_persona_mesh_with_camera_and_lighting_rgba(
        &dispatch,
        &mesh,
        width,
        height,
        camera,
        lighting,
    )?;
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(format!(
            "preview renderer returned {} RGBA bytes, expected {expected}",
            rgba.len()
        ));
    }
    Ok(rgba)
}

/// Writes a rendered preview as PNG (explicit caller-owned output path).
pub fn write_preview_png(
    path: impl AsRef<Path>,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(format!(
            "PNG buffer is {} bytes, expected {expected} for {width}x{height} RGBA8",
            rgba.len()
        ));
    }
    image::save_buffer(path.as_ref(), rgba, width, height, image::ColorType::Rgba8)
        .map_err(|error| format!("write {}: {error}", path.as_ref().display()))
}

/// Writes the evaluated triangle preview as Wavefront OBJ (explicit
/// caller-owned output path): `v x y z` for every deformed vertex and
/// 1-based `f` triangles from the base index buffer.
pub fn write_preview_obj(
    base: &MhrPreviewBase,
    preview: &SuperPersonaPreview,
    path: impl AsRef<Path>,
) -> Result<(), String> {
    if preview.vertices.len() != base.vertex_count() {
        return Err(format!(
            "preview has {} vertices but the base has {}",
            preview.vertices.len(),
            base.vertex_count()
        ));
    }
    write_obj_vertices(
        &preview.vertices,
        base.indices(),
        preview.revision,
        "super_persona_preview",
        path.as_ref(),
    )
}

/// Writes the macro preview's evaluated triangle mesh (19,455 Studio-GLB-order
/// vertices, 36,874 triangles) as Wavefront OBJ.
pub fn write_macro_preview_obj(
    base: &MhrPreviewBase,
    preview: &SuperPersonaMacroPreview,
    path: impl AsRef<Path>,
) -> Result<(), String> {
    if preview.vertices.len() != base.vertex_count() {
        return Err(format!(
            "macro preview has {} vertices but the base has {}",
            preview.vertices.len(),
            base.vertex_count()
        ));
    }
    write_obj_vertices(
        &preview.vertices,
        base.indices(),
        preview.revision,
        "super_persona_humanoit_macro_preview",
        path.as_ref(),
    )
}

fn write_obj_vertices(
    vertices: &[Vec3],
    indices: &[u32],
    revision: u64,
    object_name: &str,
    path: &Path,
) -> Result<(), String> {
    let file =
        fs::File::create(path).map_err(|error| format!("create {}: {error}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let write = |writer: &mut BufWriter<fs::File>| -> std::io::Result<()> {
        writeln!(
            writer,
            "# Super Persona derived MHR preview, program revision {revision}"
        )?;
        writeln!(writer, "o {object_name}")?;
        for vertex in vertices {
            writeln!(writer, "v {} {} {}", vertex.x, vertex.y, vertex.z)?;
        }
        for triangle in indices.chunks_exact(3) {
            writeln!(
                writer,
                "f {} {} {}",
                triangle[0] + 1,
                triangle[1] + 1,
                triangle[2] + 1
            )?;
        }
        Ok(())
    };
    write(&mut writer).map_err(|error| format!("write {}: {error}", path.display()))?;
    writer
        .flush()
        .map_err(|error| format!("write {}: {error}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared vertex bounds helper

// ---------------------------------------------------------------------------

fn vertex_bounds(vertices: &[Vec3]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for &vertex in vertices {
        min = min.min(vertex);
        max = max.max(vertex);
    }
    (min, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_persona::body_controls::BodyControlId;

    const GLB_JSON_CHUNK: u32 = 0x4E4F_534A;
    const GLB_BIN_CHUNK: u32 = 0x004E_4942;

    fn encode_glb(json: &serde_json::Value, mut bin: Vec<u8>) -> Vec<u8> {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut json = serde_json::to_vec(json).unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_JSON_CHUNK.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_BIN_CHUNK.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    /// Builds a minimal valid single-primitive triangle-list GLB from
    /// positions + u16 indices, optionally with NORMAL and TEXCOORD_0.
    fn synthetic_glb_with_attributes(
        positions: &[[f32; 3]],
        indices: &[u16],
        normals: Option<&[[f32; 3]]>,
        uvs: Option<&[[f32; 2]]>,
    ) -> Vec<u8> {
        let mut bin = Vec::new();
        let mut views: Vec<serde_json::Value> = Vec::new();
        let mut accessors: Vec<serde_json::Value> = Vec::new();

        for position in positions {
            for value in position {
                bin.extend_from_slice(&value.to_le_bytes());
            }
        }
        views.push(serde_json::json!({
            "buffer": 0, "byteOffset": 0, "byteLength": positions.len() * 12, "target": 34962
        }));
        accessors.push(serde_json::json!({
            "bufferView": 0,
            "componentType": 5126,
            "count": positions.len(),
            "type": "VEC3"
        }));
        let mut attributes = serde_json::json!({ "POSITION": 0 });
        let mut next_view = views.len();
        let mut next_accessor = accessors.len();

        if let Some(normals) = normals {
            let start = bin.len();
            for normal in normals {
                for value in normal {
                    bin.extend_from_slice(&value.to_le_bytes());
                }
            }
            views.push(serde_json::json!({
                "buffer": 0, "byteOffset": start, "byteLength": normals.len() * 12,
                "target": 34962
            }));
            accessors.push(serde_json::json!({
                "bufferView": next_view,
                "componentType": 5126,
                "count": normals.len(),
                "type": "VEC3"
            }));
            attributes["NORMAL"] = serde_json::json!(next_accessor);
            next_view += 1;
            next_accessor += 1;
        }
        if let Some(uvs) = uvs {
            let start = bin.len();
            for uv in uvs {
                for value in uv {
                    bin.extend_from_slice(&value.to_le_bytes());
                }
            }
            views.push(serde_json::json!({
                "buffer": 0, "byteOffset": start, "byteLength": uvs.len() * 8,
                "target": 34962
            }));
            accessors.push(serde_json::json!({
                "bufferView": next_view,
                "componentType": 5126,
                "count": uvs.len(),
                "type": "VEC2"
            }));
            attributes["TEXCOORD_0"] = serde_json::json!(next_accessor);
            next_view += 1;
            next_accessor += 1;
        }
        let index_offset = bin.len();
        for index in indices {
            bin.extend_from_slice(&index.to_le_bytes());
        }
        views.push(serde_json::json!({
            "buffer": 0, "byteOffset": index_offset, "byteLength": indices.len() * 2,
            "target": 34963
        }));
        accessors.push(serde_json::json!({
            "bufferView": next_view,
            "componentType": 5123,
            "count": indices.len(),
            "type": "SCALAR"
        }));
        let index_accessor = next_accessor;
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{
                "name": "synthetic-mesh",
                "primitives": [{
                    "attributes": attributes,
                    "indices": index_accessor,
                    "mode": 4
                }]
            }],
            "accessors": accessors,
            "bufferViews": views,
            "buffers": [{ "byteLength": bin.len() }]
        });
        encode_glb(&json, bin)
    }

    fn synthetic_glb(positions: &[[f32; 3]], indices: &[u16]) -> Vec<u8> {
        synthetic_glb_with_attributes(positions, indices, None, None)
    }

    #[test]
    fn synthetic_glb_parses_positions_and_triangles() {
        let glb = synthetic_glb(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            &[0, 1, 2, 1, 3, 2],
        );
        let base = MhrPreviewBase::from_glb_bytes(&glb).unwrap();
        assert_eq!(base.vertex_count(), 4);
        assert_eq!(base.triangle_count(), 2);
        assert_eq!(base.mesh_name(), "synthetic-mesh");
        assert_eq!(base.indices(), &[0, 1, 2, 1, 3, 2]);
        assert_eq!(base.rest_vertices()[1], Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(base.body_control_base().rest_vertices.len(), 4);

        // A default state returns the base untouched.
        let neutral = base
            .evaluate_preview(&BodyControlState::default(), 0)
            .unwrap();
        assert_eq!(neutral.revision, 0);
        assert_eq!(neutral.vertices, base.rest_vertices());
        assert_eq!(neutral.moved_vertices, 0);
        assert_eq!(neutral.max_displacement_m, 0.0);

        // A real control traverses the same evaluation path on this tiny mesh.
        let mut state = BodyControlState::default();
        state.set(BodyControlId::ProportionHeight, 4.0).unwrap();
        let evaluated = base.evaluate_preview(&state, 7).unwrap();
        assert_eq!(evaluated.revision, 7);
        assert_eq!(evaluated.override_count, 1);
        assert_eq!(evaluated.vertices.len(), 4);
        assert!(evaluated.moved_vertices > 0);
        assert!(evaluated.max_displacement_m > 0.0);
    }

    #[test]
    fn synthetic_glb_reads_normal_and_texcoord_accessors() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let normals = [[0.0, 0.0, 1.0]; 4];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let glb = synthetic_glb_with_attributes(
            &positions,
            &[0, 1, 2, 1, 3, 2],
            Some(&normals),
            Some(&uvs),
        );
        let base = MhrPreviewBase::from_glb_bytes(&glb).unwrap();
        assert_eq!(base.normals(), &normals.map(Vec3::from_array));
        assert_eq!(base.uvs(), &uvs.map(Vec2::from_array));
        assert!(base.has_uvs());
        let (min, max) = base.uv_bounds().unwrap();
        assert_eq!(min, Vec2::ZERO);
        assert_eq!(max, Vec2::ONE);

        // A base without TEXCOORD_0 rejects the skin look (clay stays the
        // fallback); no GPU work is reached because UV validation comes first.
        let no_uv = MhrPreviewBase::from_glb_bytes(&synthetic_glb(&positions, &[0, 1, 2, 1, 3, 2]))
            .unwrap();
        assert!(!no_uv.has_uvs());
        assert_eq!(no_uv.uv_bounds(), None);
        let preview = no_uv
            .evaluate_preview(&BodyControlState::default(), 0)
            .unwrap();
        let error = render_preview_skin_rgba(&no_uv, &preview, 64, 64).unwrap_err();
        assert!(error.contains("TEXCOORD_0"), "{error}");

        // NORMAL/TEXCOORD_0 counts must match POSITION.
        let bad_normal =
            synthetic_glb_with_attributes(&positions, &[0, 1, 2], Some(&normals[..3]), Some(&uvs));
        let error = MhrPreviewBase::from_glb_bytes(&bad_normal).unwrap_err();
        assert!(error.contains("NORMAL accessor has 3"), "{error}");
        let bad_uv = synthetic_glb_with_attributes(&positions, &[0, 1, 2], None, Some(&uvs[..3]));
        let error = MhrPreviewBase::from_glb_bytes(&bad_uv).unwrap_err();
        assert!(error.contains("TEXCOORD_0 accessor has 3"), "{error}");
    }

    #[test]
    fn skin_textures_are_deterministic_non_empty_and_match_the_renderer_layout() {
        let small = skin_preview_textures(128).unwrap();
        assert_eq!(small.size, 128);
        let count = 128 * 128;
        assert_eq!(small.albedo_rgba.len(), count * 4);
        assert_eq!(small.normal_rgba.len(), count * 4);
        assert_eq!(small.srmf_rgba.len(), count * 4);
        assert_eq!(small.fuzz_rgba.len(), count * 4);
        assert_eq!(small.mean_free_path_rgba.len(), count * 4);
        assert!(
            small
                .fuzz_rgba
                .chunks_exact(4)
                .any(|pixel| pixel[0] != small.fuzz_rgba[0])
        );
        assert!(
            small
                .mean_free_path_rgba
                .chunks_exact(4)
                .any(|pixel| pixel[0] != small.mean_free_path_rgba[0])
        );
        for pixel in small.fuzz_rgba.chunks_exact(4) {
            assert_eq!(pixel[3], 255);
        }
        for pixel in small.mean_free_path_rgba.chunks_exact(4) {
            assert_eq!(pixel[3], 255);
        }
        assert!(
            small
                .albedo_rgba
                .chunks_exact(4)
                .any(|pixel| pixel[0] != small.albedo_rgba[0])
        );
        assert!(
            small
                .srmf_rgba
                .chunks_exact(4)
                .any(|pixel| pixel[1] != small.srmf_rgba[1])
        );
        for pixel in small.albedo_rgba.chunks_exact(4) {
            assert_eq!(pixel[3], 255);
        }
        for pixel in small.normal_rgba.chunks_exact(4) {
            assert_eq!(pixel[3], 255);
            let z = f32::from(pixel[2]) / 255.0 * 2.0 - 1.0;
            assert!(z > 0.0, "normal map must stay front-facing, z={z}");
        }
        assert!(!small.surface_digest_sha256.is_empty());
        assert_eq!(small.seed, SKIN_PREVIEW_SEED);
        assert_eq!(small.region, PersonaSkinRegion::Body);
        assert!(small.pore_grid[0] > 1 && small.pore_grid[1] > 1);

        // Cached deterministic: the same size returns the same digest/maps.
        let again = skin_preview_textures(128).unwrap();
        assert!(Arc::ptr_eq(&small, &again));
        assert_eq!(small.surface_digest_sha256, again.surface_digest_sha256);
        assert_eq!(small.albedo_rgba, again.albedo_rgba);
        assert_eq!(small.normal_rgba, again.normal_rgba);
        assert_eq!(small.srmf_rgba, again.srmf_rgba);
        assert_eq!(small.fuzz_rgba, again.fuzz_rgba);
        assert_eq!(small.mean_free_path_rgba, again.mean_free_path_rgba);

        // Sizes outside 64..=1024 are rejected (sane memory/time bound).
        assert!(skin_preview_textures(32).is_err());
        assert!(skin_preview_textures(2048).is_err());
    }

    #[test]
    fn glb_reader_rejects_malformed_or_unsupported_inputs_without_panicking() {
        let good = synthetic_glb(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 2]);
        assert!(MhrPreviewBase::from_glb_bytes(&good).is_ok());

        assert!(MhrPreviewBase::from_glb_bytes(b"not a glb").is_err());
        assert!(MhrPreviewBase::from_glb_bytes(&good[..good.len() - 4]).is_err());
        let mut wrong_magic = good.clone();
        wrong_magic[0] = b'X';
        assert!(MhrPreviewBase::from_glb_bytes(&wrong_magic).is_err());
        let mut wrong_version = good.clone();
        wrong_version[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert!(MhrPreviewBase::from_glb_bytes(&wrong_version).is_err());

        // Out-of-range index: the third index points at vertex 9 of 3.
        let bad_indices = synthetic_glb(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 9]);
        let error = MhrPreviewBase::from_glb_bytes(&bad_indices).unwrap_err();
        assert!(error.contains("points at vertex 9"), "{error}");

        // A second primitive is rejected instead of silently previewing part of it.
        let json_len = u32::from_le_bytes([good[12], good[13], good[14], good[15]]) as usize;
        let mut json: serde_json::Value = serde_json::from_slice(&good[20..20 + json_len]).unwrap();
        let duplicate = json["meshes"][0]["primitives"][0].clone();
        json["meshes"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .push(duplicate);
        let multi = encode_glb(&json, vec![0u8; 8]);
        let error = MhrPreviewBase::from_glb_bytes(&multi).unwrap_err();
        assert!(error.contains("exactly one primitive"), "{error}");
    }

    #[test]
    fn mhr_base_load_is_read_only_and_validates_the_path() {
        let dir = std::env::temp_dir().join(format!(
            "foreplay-mhr-preview-base-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let glb_path = dir.join("base.glb");
        fs::write(
            &glb_path,
            synthetic_glb(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 2]),
        )
        .unwrap();
        let before = fs::read(&glb_path).unwrap();
        let base = MhrPreviewBase::load(&glb_path).unwrap();
        assert_eq!(base.source_path(), glb_path.canonicalize().unwrap());
        assert_eq!(base.source_bytes(), before.len());
        assert_eq!(
            fs::read(&glb_path).unwrap(),
            before,
            "base must not be modified"
        );

        // Non-.glb, directory and missing paths fail cleanly and never write.
        let other = dir.join("base.txt");
        fs::write(&other, &before).unwrap();
        assert!(MhrPreviewBase::load(&other).is_err());
        assert!(MhrPreviewBase::load(&dir).is_err());
        assert!(MhrPreviewBase::load(dir.join("missing.glb")).is_err());
        assert_eq!(fs::read(&glb_path).unwrap(), before);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The real MHR Full Body Starter test is opportunistic: it skips (with a
    /// message) when the local Apache-2.0 asset is not checked out.
    fn local_mhr_starter_for_test() -> Option<PathBuf> {
        match locate_local_mhr_starter() {
            Some(path) => Some(path),
            None => {
                eprintln!(
                    "skipping real MHR starter test: set {MHR_STARTER_ENV} or check out \
                     persona/Persona-Native-Starter/MHR Full Body Starter.glb"
                );
                None
            }
        }
    }

    #[test]
    fn real_mhr_starter_evaluates_project_body_controls_into_real_geometry() {
        let Some(path) = local_mhr_starter_for_test() else {
            return;
        };
        let base = MhrPreviewBase::load(&path).unwrap();
        assert_eq!(base.vertex_count(), 19_455);
        assert_eq!(base.triangle_count(), 36_874);
        assert_eq!(base.indices().len(), 110_622);
        assert_eq!(base.mesh_name(), "mesh");
        let (rest_min, rest_max) = vertex_bounds(base.rest_vertices());
        assert!((rest_max.y - rest_min.y - 1.7268).abs() < 0.01);
        assert_eq!(base.rest_vertices()[0].is_finite(), true);

        // NORMAL and TEXCOORD_0 are parsed at the same 19,455-vertex count.
        assert_eq!(base.normals().len(), 19_455);
        assert_eq!(base.uvs().len(), 19_455);
        assert!(base.has_uvs());
        assert!((base.normals()[0] - Vec3::new(0.8814667, -0.2089921, 0.42348403)).length() < 1e-5);
        assert!((base.normals()[1] - Vec3::new(0.7394091, 0.53660667, 0.40660498)).length() < 1e-5);
        assert!((base.uvs()[0] - Vec2::new(0.410656, 0.250982)).length() < 1e-5);
        assert!((base.uvs()[1] - Vec2::new(0.420541, 0.175961)).length() < 1e-5);
        let (uv_min, uv_max) = base.uv_bounds().unwrap();
        assert!(uv_min.x >= 0.0 && uv_min.y >= 0.0, "{uv_min:?}");
        assert!(uv_max.x <= 1.0 && uv_max.y <= 1.0, "{uv_max:?}");
        assert!((uv_max.x - 0.996752).abs() < 1e-4);
        assert!((uv_max.y - 0.996693).abs() < 1e-4);
        assert!(
            base.normals()
                .iter()
                .all(|normal| (normal.length() - 1.0).abs() < 1e-3),
            "MHR NORMAL accessor must be unit length"
        );

        let neutral = base
            .evaluate_preview(&BodyControlState::default(), 0)
            .unwrap();
        assert_eq!(neutral.moved_vertices, 0);
        assert_eq!(neutral.max_displacement_m, 0.0);
        assert_eq!(neutral.vertices, base.rest_vertices());

        // Probe-report expectation: build.muscle_mass = 1.0 moves all 19,455
        // vertices with a ~26.885 mm maximum displacement.
        let mut state = BodyControlState::default();
        state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
        let arm = base.evaluate_preview(&state, 1).unwrap();
        assert_eq!(arm.moved_vertices, 19_455);
        assert!((arm.max_displacement_m * 1000.0 - 26.885).abs() < 0.05);
        assert_eq!(arm.vertices.len(), 19_455);
        assert_eq!(arm.revision, 1);
        assert_eq!(arm.override_count, 1);
        // The evaluated triangle preview path exposes the deformed mesh:
        // every base triangle resolves to deformed vertex positions.
        assert_eq!(arm.triangles(base.indices()).count(), 36_874);
        let first = arm.triangles(base.indices()).next().unwrap();
        assert_eq!(first[0], arm.vertices[base.indices()[0] as usize]);

        // Bilateral controls mirror in Linked mode and move only one side in
        // Independent mode (probe: 190 left / 0 right moved at 20 mm).
        let mut linked = BodyControlState::default();
        linked
            .set(BodyControlId::BreastLeftProjection, 20.0)
            .unwrap();
        let symmetric = base.evaluate_preview(&linked, 2).unwrap();
        assert_eq!(symmetric.moved_vertices, 380);
        let mut independent = BodyControlState::default();
        independent
            .set_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        independent
            .set(BodyControlId::BreastLeftProjection, 20.0)
            .unwrap();
        let asymmetric = base.evaluate_preview(&independent, 2).unwrap();
        // BodyControlBase documents `-X` as anatomical left.
        let moved_on_left = |&vertex: &Vec3| vertex.x < 0.0;
        let left_moved = base
            .rest_vertices()
            .iter()
            .zip(&asymmetric.vertices)
            .filter(|(before, after)| moved_on_left(before) && (**after - **before).length() > 1e-6)
            .count();
        let right_moved = base
            .rest_vertices()
            .iter()
            .zip(&asymmetric.vertices)
            .filter(|(before, after)| {
                !moved_on_left(before) && (**after - **before).length() > 1e-6
            })
            .count();
        assert_eq!((left_moved, right_moved), (190, 0));
    }

    #[test]
    fn real_mhr_preview_renders_headless_and_deformation_changes_pixels() {
        let Some(path) = local_mhr_starter_for_test() else {
            return;
        };
        let base = MhrPreviewBase::load(&path).unwrap();
        let neutral = base
            .evaluate_preview(&BodyControlState::default(), 0)
            .unwrap();
        let mut state = BodyControlState::default();
        state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
        let deformed = base.evaluate_preview(&state, 1).unwrap();

        let size = 384;
        let neutral_rgba = match render_preview_rgba(&base, &neutral, size, size) {
            Ok(rgba) => rgba,
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping headless MHR render assertion (no wgpu device?): {error}"));
                return;
            }
        };
        let deformed_rgba = render_preview_rgba(&base, &deformed, size, size).unwrap();
        assert_eq!(neutral_rgba.len(), (size * size * 4) as usize);
        assert_eq!(deformed_rgba.len(), neutral_rgba.len());
        assert!(deformed_rgba.iter().any(|&byte| byte != 0));
        let changed = neutral_rgba
            .chunks_exact(4)
            .zip(deformed_rgba.chunks_exact(4))
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            changed > 100,
            "body controls must change rendered preview pixels (changed {changed})"
        );

        // The triangle preview path is real geometry, not a label: OBJ output
        // carries every deformed vertex plus every base triangle.
        let out = std::env::temp_dir().join(format!(
            "foreplay-mhr-preview-render-{}-{}.png",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        write_preview_png(&out, &deformed_rgba, size, size).unwrap();
        assert!(fs::metadata(&out).unwrap().len() > 1_000);
        let _ = fs::remove_file(&out);
        let obj = out.with_extension("obj");
        write_preview_obj(&base, &deformed, &obj).unwrap();
        let obj_text = fs::read_to_string(&obj).unwrap();
        assert_eq!(
            obj_text
                .lines()
                .filter(|line| line.starts_with("v "))
                .count(),
            19_455
        );
        assert_eq!(
            obj_text
                .lines()
                .filter(|line| line.starts_with("f "))
                .count(),
            36_874
        );
        let _ = fs::remove_file(&obj);
    }

    #[test]
    fn real_mhr_skin_look_renders_textured_deformed_preview_distinct_from_clay() {
        let Some(path) = local_mhr_starter_for_test() else {
            return;
        };
        let base = MhrPreviewBase::load(&path).unwrap();
        assert!(base.has_uvs());
        let mut state = BodyControlState::default();
        state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
        let deformed = base.evaluate_preview(&state, 1).unwrap();

        let size = 384;
        let clay = match render_preview_rgba(&base, &deformed, size, size) {
            Ok(rgba) => rgba,
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping headless skin render assertion (no wgpu device?): {error}"));
                return;
            }
        };
        let skin =
            render_preview_rgba_look(&base, &deformed, size, size, PreviewLook::Skin, 256).unwrap();
        assert_eq!(skin.len(), clay.len());
        assert!(skin.iter().any(|&byte| byte != 0));
        let changed = clay
            .chunks_exact(4)
            .zip(skin.chunks_exact(4))
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            changed > 500,
            "skin maps must change the rendered body visibly (changed {changed} pixels)"
        );

        // Explicit Clay is byte-identical to the round-5 render entry point.
        let clay_explicit =
            render_preview_rgba_look(&base, &deformed, size, size, PreviewLook::Clay, 256).unwrap();
        assert_eq!(clay, clay_explicit);
        // The skin look does not change the displacement summary/revision.
        assert_eq!(deformed.revision, 1);
        assert_eq!(deformed.moved_vertices, 19_455);
        assert_eq!(deformed.vertices.len(), 19_455);
    }

    #[test]
    fn studio_preview_and_player_evaluate_the_same_character_document_body_controls() {
        use foreplay_ir::{IrScene, IrValue, NodeId};
        use foreplay_player::portable_persona::{PersonaBodyControlSummary, PortablePersonaScene};
        use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

        let Some(starter) = local_mhr_starter_for_test() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "foreplay-studio-player-alignment-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let glb_path = dir.join("Hero.glb");
        fs::copy(&starter, &glb_path).unwrap();
        let document_path = dir.join("Hero.persona.json");
        CharacterDocument::create(
            &document_path,
            &glb_path,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "Studio/Player body-control alignment".into(),
            },
        )
        .unwrap();
        let mut state = BodyControlState::default();
        state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
        state.set(BodyControlId::ProportionHeight, 4.0).unwrap();
        let published =
            CharacterDocument::publish_body_controls(&document_path, 0, state.clone()).unwrap();
        assert_eq!(published.body_controls(), Some(&state));
        let document = CharacterDocument::open(&document_path).unwrap();
        let document_state = document
            .body_controls()
            .expect("published body_controls")
            .clone();

        // Studio: the preview base delegates to the shared MPL loader/evaluator.
        let base = MhrPreviewBase::load(&glb_path).unwrap();
        assert!(base.shared().is_documented_mhr_starter());
        assert_eq!(base.shared().position_sha256(), MHR_STARTER_POSITION_SHA256);
        assert_eq!(base.shared().indices_sha256(), MHR_STARTER_INDICES_SHA256);
        let studio = base
            .evaluate_preview(&document_state, document.revision())
            .unwrap();

        // Player: stage the same pinned CharacterDocument revision.
        let id = NodeId::new(1, 1).unwrap();
        let mut actor = foreplay_player::runtime::create_ir_node(id, "Hero", "MeshInstance3D");
        actor.properties.insert(
            "persona_document".into(),
            IrValue::String("Hero.persona.json".into()),
        );
        actor.properties.insert(
            "persona_document_revision".into(),
            IrValue::I64(document.revision() as i64),
        );
        let mut scene = IrScene::new("Studio/Player body-control alignment");
        scene.nodes.insert(id, actor);
        let scene_path = dir.join("Cast.fscn");
        let staged = PortablePersonaScene::load(&scene_path, &scene).unwrap();
        let instance = &staged.instances()[&id];

        assert_eq!(instance.body_controls.as_ref(), Some(&document_state));
        let player_summary = instance
            .body_control_summary
            .expect("Player body-control summary");
        assert_eq!(
            player_summary,
            PersonaBodyControlSummary {
                moved_vertices: studio.moved_vertices,
                max_displacement_m: studio.max_displacement_m,
            }
        );
        let player_positions = instance
            .body_control_rest_positions()
            .expect("Player evaluated rest positions");
        assert_eq!(player_positions.len(), studio.vertices.len());
        assert_eq!(
            player_positions,
            studio.vertices.as_slice(),
            "Studio preview and Player must evaluate identical rest positions"
        );

        // The Studio frame is exactly the shared evaluator's output.
        let shared_eval = base.shared().evaluate(&document_state).unwrap();
        assert_eq!(shared_eval.vertices, studio.vertices);
        assert_eq!(shared_eval.moved_vertices, studio.moved_vertices);
        assert_eq!(
            shared_eval.max_displacement_m.to_bits(),
            studio.max_displacement_m.to_bits()
        );
        let studio_max = base
            .rest_vertices()
            .iter()
            .zip(&studio.vertices)
            .map(|(rest, after)| rest.distance(*after))
            .fold(0.0f32, f32::max);
        assert_eq!(studio_max.to_bits(), studio.max_displacement_m.to_bits());

        let _ = fs::remove_dir_all(&dir);
    }

    fn local_mhr_static_paths_for_test() -> Option<(PathBuf, PathBuf)> {
        match mhr_static_env_paths() {
            Some(paths) => Some(paths),
            None => {
                eprintln!(
                    "skipping Humanoit macro preview test: set {MHR_RIG_NPZ_ENV} and \
                     {MHR_LOD1_NPZ_ENV} to the local official MHR v1.2.2 NPZ files"
                );
                None
            }
        }
    }

    #[test]
    fn humanoit_macro_preview_maps_lod1_into_glb_order_and_renders() {
        use foreplay_persona::humanoit_macro::HumanoitMacroId;
        use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

        let Some(starter) = local_mhr_starter_for_test() else {
            return;
        };
        let Some((rig_npz, lod1_npz)) = local_mhr_static_paths_for_test() else {
            return;
        };
        let base = MhrPreviewBase::load(&starter).unwrap();
        let static_model = MhrStaticPreviewModel::load(&rig_npz, &lod1_npz, &base).unwrap();
        assert_eq!(static_model.rig_npz(), rig_npz.as_path());
        assert_eq!(static_model.lod1_npz(), lod1_npz.as_path());
        let map = static_model.glb_map();
        assert_eq!(map.glb_to_lod1().len(), MHR_STATIC_UV_SPLIT_VERTEX_COUNT);
        assert_eq!(map.glb_to_lod1().len(), 19_455);
        assert!(
            map.max_position_error_m() < 1.0e-5,
            "GLB→LOD1 rest-position map error {} m",
            map.max_position_error_m()
        );
        let mut covered = vec![false; MHR_STATIC_VERTEX_COUNT];
        for &source in map.glb_to_lod1() {
            covered[source as usize] = true;
        }
        assert!(
            covered.iter().all(|&seen| seen),
            "the GLB→LOD1 map must cover all 18,439 official LOD1 vertices"
        );

        // Official UV-split source map: 19,455 texcoord-order vertices map to
        // 18,439 LOD1 sources with 1,016 seam copies (max 4 copies/source).
        let uv_source = static_model.model().uv_split_source_indices();
        assert_eq!(uv_source.len(), MHR_STATIC_UV_SPLIT_VERTEX_COUNT);
        let mut copies = vec![0u8; MHR_STATIC_VERTEX_COUNT];
        for &source in uv_source {
            copies[source as usize] += 1;
        }
        assert_eq!(copies.iter().filter(|&&count| count > 0).count(), 18_439);
        assert_eq!(copies.iter().filter(|&&count| count > 1).count(), 1_003);
        assert_eq!(copies.iter().copied().max(), Some(4));
        assert_eq!(
            copies
                .iter()
                .map(|&count| usize::from(count))
                .sum::<usize>()
                - 18_439,
            1_016
        );

        let mut state = HumanoitMacroState::default();
        state.set(HumanoitMacroId::Frame, 50.0).unwrap();
        state.set(HumanoitMacroId::Muscle, 30.0).unwrap();
        let preview = evaluate_humanoit_macro_preview(&base, &static_model, &state, 7).unwrap();
        assert_eq!(preview.revision, 7);
        assert_eq!(preview.override_count, 2);
        assert_eq!(preview.vertices.len(), 19_455);
        assert_eq!(preview.triangle_count, 36_874);
        assert_eq!(preview.lod1_vertex_count, 18_439);
        assert_eq!(preview.uv_split_extra_vertices, 1_016);
        assert!(preview.moved_vertices > 0);
        assert!(preview.max_displacement_m > 0.0);
        assert!(preview.bounds_min.is_finite() && preview.bounds_max.is_finite());

        // geometry == macro evaluation: every Studio-order vertex is the
        // LOD1 evaluation result at the mapped official source vertex.
        let official = static_model
            .model()
            .evaluate_mapping(&state.mhr_mapping())
            .unwrap();
        assert_eq!(official.vertex_count(), 18_439);
        for (glb, &value) in preview.vertices.iter().enumerate() {
            let source = map.glb_to_lod1()[glb] as usize;
            assert_eq!(
                value, official.vertices_m[source],
                "GLB-order preview vertex {glb} differs from LOD1 source {source}"
            );
        }

        // CharacterDocument.evaluate_humanoit_macro is the same macro
        // evaluation; compare against the same GLB-order vertices.
        let dir = std::env::temp_dir().join(format!(
            "foreplay-humanoit-macro-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let glb_path = dir.join("Hero.glb");
        fs::copy(&starter, &glb_path).unwrap();
        let document_path = dir.join("Hero.persona.json");
        CharacterDocument::create(
            &document_path,
            &glb_path,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "Humanoit macro preview parity".into(),
            },
        )
        .unwrap();
        let document =
            CharacterDocument::publish_humanoit_macro(&document_path, 0, state.clone()).unwrap();
        assert_eq!(document.humanoit_macro(), Some(&state));
        let document_evaluation = document
            .evaluate_humanoit_macro(static_model.model())
            .unwrap()
            .expect("document carries the published macro state");
        assert_eq!(document_evaluation.vertices_m, official.vertices_m);
        for (glb, &value) in preview.vertices.iter().enumerate() {
            assert_eq!(
                value,
                document_evaluation.vertices_m[map.glb_to_lod1()[glb] as usize],
                "GLB-order preview vertex {glb} differs from the CharacterDocument macro eval"
            );
        }

        // Existing clay/skin renderer consumes the macro GLB-order vertices;
        // decode the written PNG to confirm the pixel readback.
        let size = 384;
        let clay = match render_macro_preview_rgba_look(
            &base,
            &preview,
            size,
            size,
            PreviewLook::Clay,
            256,
        ) {
            Ok(rgba) => rgba,
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping wgpu macro render assertion (no wgpu adapter?): {error}"));
                let _ = fs::remove_dir_all(&dir);
                return;
            }
        };
        assert_eq!(clay.len(), (size * size * 4) as usize);
        assert!(clay.iter().any(|&byte| byte != 0));
        let skin =
            render_macro_preview_rgba_look(&base, &preview, size, size, PreviewLook::Skin, 256)
                .unwrap();
        assert_eq!(skin.len(), clay.len());
        assert!(skin.iter().any(|&byte| byte != 0));
        let changed = clay
            .chunks_exact(4)
            .zip(skin.chunks_exact(4))
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            changed > 500,
            "macro skin look must be visibly distinct from clay (changed {changed} px)"
        );

        let png_path = dir.join("macro-preview.png");
        write_preview_png(&png_path, &clay, size, size).unwrap();
        let decoded = image::load_from_memory(&fs::read(&png_path).unwrap())
            .unwrap()
            .to_rgba8();
        assert_eq!((decoded.width(), decoded.height()), (size, size));
        assert_eq!(
            decoded.as_raw().as_slice(),
            clay.as_slice(),
            "PNG readback must equal the rendered RGBA frame"
        );
        let obj_path = dir.join("macro-preview.obj");
        write_macro_preview_obj(&base, &preview, &obj_path).unwrap();
        let obj = fs::read_to_string(&obj_path).unwrap();
        assert_eq!(
            obj.lines().filter(|line| line.starts_with("v ")).count(),
            19_455
        );
        assert_eq!(
            obj.lines().filter(|line| line.starts_with("f ")).count(),
            36_874
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_look_params_apply_the_runtime_look_to_skin_textures_complexion_and_render() {
        let params = RuntimeLookPreviewParams {
            skin_roughness: Some(1.0),
            freckle_density: Some(0.72),
            accent_redness_mean: Some(0.81),
            foundation_linear_rgb: Some([0.22, 0.12, 0.08]),
            foundation_intensity: Some(0.55),
        };
        let default = preview_look_complexion(None);
        assert_eq!(default, SkinComplexionParams::default());
        let complexion = preview_look_complexion(Some(&params));
        assert!((complexion.freckle_density - 0.72).abs() < 1e-6);
        assert!((complexion.hemoglobin_flush - 0.81).abs() < 1e-6);
        assert_eq!(complexion.melanin, default.melanin);
        assert_eq!(complexion.ior, default.ior);

        let base_textures = skin_preview_textures_with_look(128, None).unwrap();
        let look_textures = skin_preview_textures_with_look(128, Some(&params)).unwrap();
        assert_ne!(
            base_textures.srmf_rgba, look_textures.srmf_rgba,
            "roughness/base_flush must change SRMF"
        );
        assert_ne!(
            base_textures.albedo_rgba, look_textures.albedo_rgba,
            "foundation tint must change albedo"
        );

        let Some(starter) = local_mhr_starter_for_test() else {
            return;
        };
        let base = MhrPreviewBase::load(&starter).unwrap();
        let preview = base
            .evaluate_preview(&BodyControlState::default(), 1)
            .unwrap();
        let legacy =
            render_preview_rgba_look(&base, &preview, 128, 128, PreviewLook::Skin, 128).unwrap();
        let with_none = render_preview_rgba_look_with_look_params(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Skin,
            128,
            Some(&RuntimeLookPreviewParams::default()),
        )
        .unwrap();
        assert_eq!(legacy, with_none, "empty params must equal the legacy path");
        let with_params = render_preview_rgba_look_with_look_params(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Skin,
            128,
            Some(&params),
        )
        .unwrap();
        let changed = legacy
            .chunks_exact(4)
            .zip(with_params.chunks_exact(4))
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            changed > 500,
            "authored look must visibly change the preview (changed {changed} px)"
        );

        let document = look_document_for_params_test();
        let from_document = render_preview_rgba_look_from_runtime_look(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Skin,
            128,
            &document,
        )
        .unwrap();
        assert_eq!(from_document.len(), legacy.len());
    }

    fn look_document_for_params_test() -> RuntimeLookDocument {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        let json = std::fs::read_to_string(&path).unwrap();
        let spec = foreplay_persona::mhpkg_look::MhpkgLookSpec::from_json_str(&json).unwrap();
        spec.to_runtime_look()
    }

    fn synthetic_cube_preview_base() -> MhrPreviewBase {
        let (hx, hy, hz) = (0.32_f32, 0.45_f32, 0.36_f32);
        let cy = 0.90_f32;
        let positions = [
            // Front (+Z)
            [-hx, cy - hy, hz], [hx, cy - hy, hz], [hx, cy + hy, hz], [-hx, cy + hy, hz],
            // Back (-Z)
            [hx, cy - hy, -hz], [-hx, cy - hy, -hz], [-hx, cy + hy, -hz], [hx, cy + hy, -hz],
            // Right (+X)
            [hx, cy - hy, hz], [hx, cy - hy, -hz], [hx, cy + hy, -hz], [hx, cy + hy, hz],
            // Left (-X)
            [-hx, cy - hy, -hz], [-hx, cy - hy, hz], [-hx, cy + hy, hz], [-hx, cy + hy, -hz],
            // Top (+Y)
            [-hx, cy + hy, hz], [hx, cy + hy, hz], [hx, cy + hy, -hz], [-hx, cy + hy, -hz],
            // Bottom (-Y)
            [-hx, cy - hy, -hz], [hx, cy - hy, -hz], [hx, cy - hy, hz], [-hx, cy - hy, hz],
        ];
        let normals = [
            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0],
        ];
        let uvs = [
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
        ];
        let indices: [u16; 36] = [
            0, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7,
            8, 9, 10, 8, 10, 11,
            12, 13, 14, 12, 14, 15,
            16, 17, 18, 16, 18, 19,
            20, 21, 22, 20, 22, 23,
        ];
        let glb = synthetic_glb_with_attributes(&positions, &indices, Some(&normals), Some(&uvs));
        MhrPreviewBase::from_glb_bytes(&glb).expect("synthetic cube GLB parses")
    }

    #[test]
    fn lookdev_camera_and_lighting_change_preview_gpu_pixels() {
        use crate::super_persona_lookdev::{StudioLensPreset, StudioLightRigPreset, StudioLookdevRig};

        let base = match local_mhr_starter_for_test() {
            Some(path) => MhrPreviewBase::load(&path).expect("load MHR starter"),
            None => synthetic_cube_preview_base(),
        };
        let preview = base
            .evaluate_preview(&BodyControlState::default(), 1)
            .expect("evaluate preview");

        let mut rig = StudioLookdevRig::default();
        rig.yaw_deg = 22.0;
        rig.pitch_deg = 8.0;

        rig.set_lens_preset(StudioLensPreset::Wide35mm);
        let cam_35 = rig.to_camera_override();
        let light_default = rig.to_lighting_override();
        let rgba_35 = render_preview_rgba_with_lookdev(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Clay,
            128,
            None,
            None,
            None,
            Some(&cam_35),
            Some(&light_default),
        )
        .expect("render 35mm preview");

        rig.set_lens_preset(StudioLensPreset::Telephoto135mm);
        let cam_135 = rig.to_camera_override();
        let rgba_135 = render_preview_rgba_with_lookdev(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Clay,
            128,
            None,
            None,
            None,
            Some(&cam_135),
            Some(&light_default),
        )
        .expect("render 135mm preview");

        let lens_changed = rgba_35
            .chunks_exact(4)
            .zip(rgba_135.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            lens_changed > 20,
            "35mm vs 135mm must change preview GPU pixels (changed {lens_changed} px)"
        );

        rig.set_light_preset(StudioLightRigPreset::RembrandtWarm);
        let light_rembrandt = rig.to_lighting_override();
        let rgba_rembrandt = render_preview_rgba_with_lookdev(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Clay,
            128,
            None,
            None,
            None,
            Some(&cam_135),
            Some(&light_rembrandt),
        )
        .expect("render RembrandtWarm preview");

        rig.set_light_preset(StudioLightRigPreset::DaylightNeutral);
        let light_daylight = rig.to_lighting_override();
        let rgba_daylight = render_preview_rgba_with_lookdev(
            &base,
            &preview,
            128,
            128,
            PreviewLook::Clay,
            128,
            None,
            None,
            None,
            Some(&cam_135),
            Some(&light_daylight),
        )
        .expect("render DaylightNeutral preview");

        let light_changed = rgba_rembrandt
            .chunks_exact(4)
            .zip(rgba_daylight.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            light_changed > 100,
            "RembrandtWarm vs DaylightNeutral must change preview GPU pixels (changed {light_changed} px)"
        );
    }

    #[test]
    fn biological_person_preview_renders_distinct_archetype_and_flex() {
        use crate::super_persona_body_studio::BiologicalBodyStudioState;
        use crate::super_persona_lookdev::StudioLookdevRig;
        use foreplay_people::{BodyArchetype, VoluntaryFlex};

        let rig = StudioLookdevRig::default();
        let camera = rig.to_camera_override();
        let lighting = rig.to_lighting_override();
        let complexion = SkinComplexionParams::default();

        let mut power_state = BiologicalBodyStudioState::default();
        power_state.apply_archetype(BodyArchetype::Powerlifter);
        power_state.apply_flex_preset(VoluntaryFlex::DOUBLE_BICEPS);
        let power_person = power_state
            .build_preview_person(1)
            .expect("build Powerlifter preview person");
        let power_flex = power_state.to_voluntary_flex();
        let power_rgba = render_biological_person_preview_rgba(
            &power_person,
            Some(&power_flex),
            &complexion,
            &camera,
            &lighting,
            128,
            128,
        )
        .expect("render Powerlifter biological preview");

        let mut lean_state = BiologicalBodyStudioState::default();
        lean_state.apply_archetype(BodyArchetype::LeanEndurance);
        lean_state.apply_flex_preset(VoluntaryFlex::RELAXED);
        let lean_person = lean_state
            .build_preview_person(1)
            .expect("build LeanEndurance preview person");
        let lean_flex = lean_state.to_voluntary_flex();
        let lean_rgba = render_biological_person_preview_rgba(
            &lean_person,
            Some(&lean_flex),
            &complexion,
            &camera,
            &lighting,
            128,
            128,
        )
        .expect("render LeanEndurance biological preview");

        assert_eq!(power_rgba.len(), 128 * 128 * 4);
        assert_eq!(lean_rgba.len(), 128 * 128 * 4);
        let distinct_power: std::collections::BTreeSet<[u8; 3]> = power_rgba
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        let distinct_lean: std::collections::BTreeSet<[u8; 3]> = lean_rgba
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        assert!(distinct_power.len() > 16, "Powerlifter render must be non-blank");
        assert!(distinct_lean.len() > 16, "LeanEndurance render must be non-blank");

        let changed = power_rgba
            .chunks_exact(4)
            .zip(lean_rgba.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            changed > 100,
            "Powerlifter+DOUBLE_BICEPS vs LeanEndurance+RELAXED must produce distinct GPU pixels (changed {changed} px)"
        );
    }
}
