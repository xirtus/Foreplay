//! Compact 4-Tool Headless Polyamour MCP Profile (`foreplay-harness::poly_mcp`).
//!
//! Inspired by `sculta`'s minimal agentic 3D modeling surface, this module exposes
//! exactly 4 focused MCP tools over [`foreplay_polyamour::PolySceneCow`]:
//! 1. `foreplay_eval` — declarative modeling ops (`box`, `cylinder`, `quarterpipe`,
//!    `rail`, `move`, `auto_tag`) returning delta-first `observe_delta()` + craftsmanship lint.
//! 2. `foreplay_inspect` — part bounds, semantic face/edge selector counts, semantic tags,
//!    and [`ContactGraph`] craftsmanship diagnostics.
//! 3. `foreplay_tx` — O(1) copy-on-write `checkpoint`, `rollback`, and `undo`.
//! 4. `foreplay_export` — root-confined JSON/OBJ export rejecting `..` traversal and symlink escapes.
//!
//! Licensed under `GPL-3.0-only`.

use crate::parse_attr_domain;
use crate::rpc::{MAX_POLY_SEGMENTS, RpcError};
use bevy_math::Vec3;
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail, SpreadsheetSlice, SpreadsheetTable};
use foreplay_polyamour::{
    AutoTagReport, ContactGraph, ContactLintConfig, EdgeSelector, FaceSelector, PartTransform,
    PolyMesh, PolySceneCow, PolyamourSemanticAttributes, SceneCowError, SceneDelta,
    auto_tag_level_geometry, export_obj, primitive_cube, primitive_cylinder, primitive_quarterpipe,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

/// Canonical names of the 4 tools in the compact Polyamour MCP profile.
pub const COMPACT_POLY_MCP_TOOLS: [&str; 4] = [
    "foreplay_eval",
    "foreplay_inspect",
    "foreplay_tx",
    "foreplay_export",
];

/// Errors returned by [`PolyMcpSession`] tool calls.
#[derive(Debug, Error)]
pub enum PolyMcpError {
    #[error("scene error: {0}")]
    Scene(#[from] SceneCowError),
    #[error("invalid modeling op: {0}")]
    InvalidOp(String),
    #[error("unknown MCP tool '{0}'")]
    UnknownTool(String),
    #[error("invalid tool parameters: {0}")]
    InvalidParams(String),
    #[error("export path traversal rejected: {0}")]
    PathTraversal(String),
    #[error("export symlink escape rejected: {0}")]
    SymlinkEscape(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("serialization error: {0}")]
    Serialization(String),
}

fn default_segments() -> u32 {
    12
}

fn default_rail_radius() -> f32 {
    0.04
}

/// Declarative modeling operations accepted by `foreplay_eval`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PolyEvalOp {
    /// Creates an axis-aligned box with dimensions `[sx, sy, sz]` centered at `position`.
    Box {
        name: String,
        size: [f32; 3],
        #[serde(default)]
        position: [f32; 3],
    },
    /// Creates a Y-up cylinder centered at `position`.
    Cylinder {
        name: String,
        radius: f32,
        height: f32,
        #[serde(default = "default_segments")]
        segments: u32,
        #[serde(default)]
        position: [f32; 3],
    },
    /// Creates a skate transition quarterpipe positioned at `position`.
    Quarterpipe {
        name: String,
        radius: f32,
        width: f32,
        #[serde(default = "default_segments")]
        segments: u32,
        #[serde(default)]
        position: [f32; 3],
    },
    /// Creates a grindable rail beam spanning `start` to `end` with cross-section `radius`.
    Rail {
        name: String,
        start: [f32; 3],
        end: [f32; 3],
        #[serde(default = "default_rail_radius")]
        radius: f32,
    },
    /// Translates an existing part by `delta` (`[dx, dy, dz]`) without cloning its mesh.
    Move { name: String, delta: [f32; 3] },
    /// Automatically tags a part's `walkable_nav`, `collision_convex`, and `grind_edge` geometry.
    AutoTag {
        name: String,
        #[serde(default)]
        grind_min_y: f32,
    },
}

/// Serializable summary of an `auto_tag` operation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoTagSummary {
    pub walkable_faces: usize,
    pub convex_faces: usize,
    pub grind_edges: usize,
}

impl From<AutoTagReport> for AutoTagSummary {
    fn from(r: AutoTagReport) -> Self {
        Self {
            walkable_faces: r.walkable_faces,
            convex_faces: r.convex_faces,
            grind_edges: r.grind_edges,
        }
    }
}

/// Delta-first response returned by `foreplay_eval`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalResponse {
    pub revision: u64,
    pub ops_executed: usize,
    pub delta: SceneDelta,
    pub delta_compact: String,
    pub lint_clean: bool,
    /// Empty string (`""`) when the scene has zero craftsmanship lint warnings.
    pub lint_summary: String,
    pub auto_tag_reports: BTreeMap<String, AutoTagSummary>,
}

/// Counts of Y-up semantic face and edge selectors on a part.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectorCounts {
    pub top_faces: usize,
    pub bottom_faces: usize,
    pub vertical_faces: usize,
    pub horizontal_faces: usize,
    pub top_rim_edges: usize,
    pub bottom_rim_edges: usize,
    pub vertical_edges: usize,
    pub seam_edges: usize,
    pub grindable_horizontal_edges: usize,
}

/// Aggregated semantic tag counts for a part.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticTagSummary {
    pub edge_tag_counts: BTreeMap<String, usize>,
    pub face_tag_counts: BTreeMap<String, usize>,
}

impl SemanticTagSummary {
    fn from_attrs(attrs: &PolyamourSemanticAttributes) -> Self {
        let mut edge_tag_counts: BTreeMap<String, usize> = BTreeMap::new();
        for tags in attrs.edge_tags.values() {
            for t in tags {
                *edge_tag_counts.entry(t.clone()).or_insert(0) += 1;
            }
        }
        let mut face_tag_counts: BTreeMap<String, usize> = BTreeMap::new();
        for tags in attrs.face_tags.values() {
            for t in tags {
                *face_tag_counts.entry(t.clone()).or_insert(0) += 1;
            }
        }
        Self {
            edge_tag_counts,
            face_tag_counts,
        }
    }
}

/// Inspection record for a single scene part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartInspectReport {
    pub name: String,
    pub vertex_count: usize,
    pub face_count: usize,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub group: Option<String>,
    pub revision: u64,
    pub selectors: SelectorCounts,
    pub semantic_tags: SemanticTagSummary,
}

/// Response returned by `foreplay_inspect`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InspectResponse {
    pub revision: u64,
    pub part_count: usize,
    pub parts: Vec<PartInspectReport>,
    pub contact_graph: ContactGraph,
    pub lint_clean: bool,
    pub lint_summary: String,
}

/// Transaction action accepted by `foreplay_tx`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum TxAction {
    Checkpoint { tag: String },
    Rollback { tag: String },
    Undo,
}

/// Response returned by `foreplay_tx`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TxResponse {
    pub action: String,
    pub revision: u64,
    pub part_count: usize,
}

/// Output format supported by `foreplay_export`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Json,
    Obj,
}

/// Response returned by `foreplay_export`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportResponse {
    pub format: ExportFormat,
    pub relative_path: String,
    pub resolved_path: String,
    pub bytes_written: usize,
    pub part_count: usize,
    pub total_vertices: usize,
    pub total_faces: usize,
}

/// Compact 4-tool headless Polyamour MCP session backed by [`PolySceneCow`].
#[derive(Clone, Debug)]
pub struct PolyMcpSession {
    scene: PolySceneCow,
    export_root: PathBuf,
    lint_config: ContactLintConfig,
    /// Per-part semantic attributes kept in lockstep with `PolySceneCow` checkpoints/undo.
    semantics: BTreeMap<String, PolyamourSemanticAttributes>,
    semantics_checkpoints: BTreeMap<String, BTreeMap<String, PolyamourSemanticAttributes>>,
    semantics_undo_stack: Vec<BTreeMap<String, PolyamourSemanticAttributes>>,
}

impl PolyMcpSession {
    /// Creates a new headless Polyamour MCP session confined to `export_root`.
    #[must_use]
    pub fn new(export_root: impl Into<PathBuf>) -> Self {
        Self {
            scene: PolySceneCow::new(),
            export_root: export_root.into(),
            lint_config: ContactLintConfig::default(),
            semantics: BTreeMap::new(),
            semantics_checkpoints: BTreeMap::new(),
            semantics_undo_stack: Vec::new(),
        }
    }

    /// Overrides the craftsmanship [`ContactLintConfig`] used by `eval` and `inspect`.
    #[must_use]
    pub fn with_lint_config(mut self, config: ContactLintConfig) -> Self {
        self.lint_config = config;
        self
    }

    /// Returns the canonical 4 MCP tool names supported by this profile.
    #[must_use]
    pub const fn tool_names() -> [&'static str; 4] {
        COMPACT_POLY_MCP_TOOLS
    }

    /// Read-only access to the underlying [`PolySceneCow`].
    #[must_use]
    pub fn scene(&self) -> &PolySceneCow {
        &self.scene
    }

    /// Returns the configured `--root` export confinement directory.
    #[must_use]
    pub fn export_root(&self) -> &Path {
        &self.export_root
    }

    /// Tool 1 (`foreplay_eval`): executes declarative modeling ops on [`PolySceneCow`]
    /// and returns delta-first `observe_delta()` + craftsmanship lint summary (empty on clean).
    pub fn foreplay_eval(&mut self, ops: &[PolyEvalOp]) -> Result<EvalResponse, PolyMcpError> {
        let mut auto_tag_reports = BTreeMap::new();

        for op in ops {
            match op {
                PolyEvalOp::Box {
                    name,
                    size,
                    position,
                } => {
                    validate_part_name(name)?;
                    validate_positive_vec3(*size, "box size")?;
                    validate_finite_vec3(*position, "box position")?;

                    let mut mesh = primitive_cube(1.0);
                    for p in &mut mesh.positions {
                        p.x *= size[0];
                        p.y *= size[1];
                        p.z *= size[2];
                    }
                    self.semantics_undo_stack.push(self.semantics.clone());
                    self.scene.insert_part(
                        name.clone(),
                        Arc::new(mesh),
                        PartTransform::from_translation(Vec3::from_array(*position)),
                    );
                    self.semantics.remove(name);
                }
                PolyEvalOp::Cylinder {
                    name,
                    radius,
                    height,
                    segments,
                    position,
                } => {
                    validate_part_name(name)?;
                    if !radius.is_finite() || *radius <= 0.0 {
                        return Err(PolyMcpError::InvalidOp(
                            "cylinder radius must be finite and > 0".into(),
                        ));
                    }
                    if !height.is_finite() || *height <= 0.0 {
                        return Err(PolyMcpError::InvalidOp(
                            "cylinder height must be finite and > 0".into(),
                        ));
                    }
                    if *segments > MAX_POLY_SEGMENTS {
                        return Err(PolyMcpError::InvalidOp(format!(
                            "cylinder segments ({segments}) exceeds RpcBudget maximum ({MAX_POLY_SEGMENTS})"
                        )));
                    }
                    validate_finite_vec3(*position, "cylinder position")?;

                    let mesh = primitive_cylinder(*radius, *height, (*segments).max(3));
                    self.semantics_undo_stack.push(self.semantics.clone());
                    self.scene.insert_part(
                        name.clone(),
                        Arc::new(mesh),
                        PartTransform::from_translation(Vec3::from_array(*position)),
                    );
                    self.semantics.remove(name);
                }
                PolyEvalOp::Quarterpipe {
                    name,
                    radius,
                    width,
                    segments,
                    position,
                } => {
                    validate_part_name(name)?;
                    if !radius.is_finite() || *radius <= 0.0 {
                        return Err(PolyMcpError::InvalidOp(
                            "quarterpipe radius must be finite and > 0".into(),
                        ));
                    }
                    if !width.is_finite() || *width <= 0.0 {
                        return Err(PolyMcpError::InvalidOp(
                            "quarterpipe width must be finite and > 0".into(),
                        ));
                    }
                    if *segments > MAX_POLY_SEGMENTS {
                        return Err(PolyMcpError::InvalidOp(format!(
                            "quarterpipe segments ({segments}) exceeds RpcBudget maximum ({MAX_POLY_SEGMENTS})"
                        )));
                    }
                    validate_finite_vec3(*position, "quarterpipe position")?;

                    let mesh = primitive_quarterpipe(*radius, *width, (*segments).max(3));
                    self.semantics_undo_stack.push(self.semantics.clone());
                    self.scene.insert_part(
                        name.clone(),
                        Arc::new(mesh),
                        PartTransform::from_translation(Vec3::from_array(*position)),
                    );
                    self.semantics.remove(name);
                }
                PolyEvalOp::Rail {
                    name,
                    start,
                    end,
                    radius,
                } => {
                    validate_part_name(name)?;
                    validate_finite_vec3(*start, "rail start")?;
                    validate_finite_vec3(*end, "rail end")?;
                    if !radius.is_finite() || *radius <= 0.0 {
                        return Err(PolyMcpError::InvalidOp(
                            "rail radius must be finite and > 0".into(),
                        ));
                    }
                    let s = Vec3::from_array(*start);
                    let e = Vec3::from_array(*end);
                    let axis = e - s;
                    let length = axis.length();
                    if length <= 1e-4 {
                        return Err(PolyMcpError::InvalidOp(
                            "rail start and end must be distinct points".into(),
                        ));
                    }

                    let (mesh, center) = build_rail_mesh(s, e, *radius);
                    self.semantics_undo_stack.push(self.semantics.clone());
                    self.scene.insert_part(
                        name.clone(),
                        Arc::new(mesh),
                        PartTransform::from_translation(center),
                    );
                    self.semantics.remove(name);
                }
                PolyEvalOp::Move { name, delta } => {
                    validate_finite_vec3(*delta, "move delta")?;
                    let current = self
                        .scene
                        .get_part(name)
                        .ok_or_else(|| SceneCowError::PartNotFound(name.clone()))?
                        .transform;
                    let next = PartTransform {
                        translation: [
                            current.translation[0] + delta[0],
                            current.translation[1] + delta[1],
                            current.translation[2] + delta[2],
                        ],
                        scale: current.scale,
                    };
                    self.semantics_undo_stack.push(self.semantics.clone());
                    self.scene.set_part_transform(name, next)?;
                }
                PolyEvalOp::AutoTag { name, grind_min_y } => {
                    if !grind_min_y.is_finite() {
                        return Err(PolyMcpError::InvalidOp(
                            "auto_tag grind_min_y must be finite".into(),
                        ));
                    }
                    let part = self
                        .scene
                        .get_part(name)
                        .ok_or_else(|| SceneCowError::PartNotFound(name.clone()))?;
                    let local_min_y = *grind_min_y - part.transform.translation[1];
                    let mut attrs = self.semantics.get(name).cloned().unwrap_or_default();
                    let report = auto_tag_level_geometry(&part.mesh, &mut attrs, local_min_y);
                    self.semantics.insert(name.clone(), attrs);
                    auto_tag_reports.insert(name.clone(), report.into());
                }
            }
        }

        let delta = self.scene.observe_delta();
        let delta_compact = delta.to_compact_string();
        let graph = self.scene.contact_graph(self.lint_config);
        let lint_clean = graph.is_clean();
        let lint_summary = graph.format_lint_report();

        Ok(EvalResponse {
            revision: self.scene.revision(),
            ops_executed: ops.len(),
            delta,
            delta_compact,
            lint_clean,
            lint_summary,
            auto_tag_reports,
        })
    }

    /// Tool 2 (`foreplay_inspect`): returns part bounds, face/edge selector counts,
    /// semantic tag counts, and [`ContactGraph`] craftsmanship lint.
    pub fn foreplay_inspect(
        &self,
        part_filter: Option<&str>,
    ) -> Result<InspectResponse, PolyMcpError> {
        if let Some(name) = part_filter
            && self.scene.get_part(name).is_none()
        {
            return Err(SceneCowError::PartNotFound(name.to_string()).into());
        }

        let mut parts = Vec::new();
        for (name, part) in self.scene.parts() {
            if let Some(filter) = part_filter
                && name != filter
            {
                continue;
            }
            let mesh = &part.mesh;
            let selectors = SelectorCounts {
                top_faces: FaceSelector::Top.select(mesh).len(),
                bottom_faces: FaceSelector::Bottom.select(mesh).len(),
                vertical_faces: FaceSelector::Vertical.select(mesh).len(),
                horizontal_faces: FaceSelector::Horizontal.select(mesh).len(),
                top_rim_edges: EdgeSelector::TopRim.select(mesh).len(),
                bottom_rim_edges: EdgeSelector::BottomRim.select(mesh).len(),
                vertical_edges: EdgeSelector::Vertical.select(mesh).len(),
                seam_edges: EdgeSelector::Seam.select(mesh).len(),
                grindable_horizontal_edges: EdgeSelector::GrindableHorizontal {
                    min_y: f32::NEG_INFINITY,
                }
                .select(mesh)
                .len(),
            };

            let semantic_tags = self
                .semantics
                .get(name)
                .map(SemanticTagSummary::from_attrs)
                .unwrap_or_else(|| SemanticTagSummary::from_attrs(&part.semantics));

            parts.push(PartInspectReport {
                name: part.name.clone(),
                vertex_count: mesh.positions.len(),
                face_count: mesh.faces.len(),
                aabb_min: part.world_aabb.0.to_array(),
                aabb_max: part.world_aabb.1.to_array(),
                group: part.group.clone(),
                revision: part.revision,
                selectors,
                semantic_tags,
            });
        }

        let contact_graph = self.scene.contact_graph(self.lint_config);
        let lint_clean = contact_graph.is_clean();
        let lint_summary = contact_graph.format_lint_report();

        Ok(InspectResponse {
            revision: self.scene.revision(),
            part_count: self.scene.part_count(),
            parts,
            contact_graph,
            lint_clean,
            lint_summary,
        })
    }

    /// Tool 3 (`foreplay_tx`): O(1) copy-on-write `checkpoint`, `rollback`, and `undo`.
    pub fn foreplay_tx(&mut self, action: TxAction) -> Result<TxResponse, PolyMcpError> {
        match action {
            TxAction::Checkpoint { tag } => {
                if tag.trim().is_empty() {
                    return Err(PolyMcpError::InvalidParams(
                        "checkpoint tag cannot be empty".into(),
                    ));
                }
                let rev = self.scene.checkpoint(tag.clone());
                self.semantics_checkpoints
                    .insert(tag, self.semantics.clone());
                Ok(TxResponse {
                    action: "checkpoint".into(),
                    revision: rev,
                    part_count: self.scene.part_count(),
                })
            }
            TxAction::Rollback { tag } => {
                let rev = self.scene.rollback(&tag)?;
                if let Some(sem) = self.semantics_checkpoints.get(&tag).cloned() {
                    self.semantics = sem;
                }
                Ok(TxResponse {
                    action: "rollback".into(),
                    revision: rev,
                    part_count: self.scene.part_count(),
                })
            }
            TxAction::Undo => {
                let rev = self.scene.undo()?;
                if let Some(prev_sem) = self.semantics_undo_stack.pop() {
                    self.semantics = prev_sem;
                }
                Ok(TxResponse {
                    action: "undo".into(),
                    revision: rev,
                    part_count: self.scene.part_count(),
                })
            }
        }
    }

    /// Tool 4 (`foreplay_export`): exports the scene as JSON or OBJ strictly confined
    /// inside `self.export_root`, rejecting `..` path traversal and symlink escapes.
    pub fn foreplay_export(
        &self,
        relative_path: &str,
        format: ExportFormat,
    ) -> Result<ExportResponse, PolyMcpError> {
        let target_path = resolve_confined_export_path(&self.export_root, relative_path)?;

        let mut total_vertices = 0usize;
        let mut total_faces = 0usize;
        for (_, part) in self.scene.parts() {
            total_vertices += part.mesh.positions.len();
            total_faces += part.mesh.faces.len();
        }

        let payload = match format {
            ExportFormat::Json => {
                let parts_json: Vec<Value> = self
                    .scene
                    .parts()
                    .map(|(name, part)| {
                        let sem = self.semantics.get(name).unwrap_or(&part.semantics);
                        json!({
                            "name": part.name,
                            "vertex_count": part.mesh.positions.len(),
                            "face_count": part.mesh.faces.len(),
                            "transform": part.transform,
                            "aabb_min": part.world_aabb.0.to_array(),
                            "aabb_max": part.world_aabb.1.to_array(),
                            "group": part.group,
                            "revision": part.revision,
                            "semantic_tags": SemanticTagSummary::from_attrs(sem),
                        })
                    })
                    .collect();
                let doc = json!({
                    "format": "foreplay.poly_scene/1",
                    "revision": self.scene.revision(),
                    "part_count": self.scene.part_count(),
                    "total_vertices": total_vertices,
                    "total_faces": total_faces,
                    "parts": parts_json,
                });
                serde_json::to_string_pretty(&doc)
                    .map_err(|e| PolyMcpError::Serialization(e.to_string()))?
            }
            ExportFormat::Obj => {
                let mut combined = PolyMesh::new();
                for (_, part) in self.scene.parts() {
                    let base = combined.positions.len() as u32;
                    let scale = Vec3::from_array(part.transform.scale);
                    let trans = Vec3::from_array(part.transform.translation);
                    for &p in &part.mesh.positions {
                        combined.add_vertex(p * scale + trans);
                    }
                    for face in &part.mesh.faces {
                        let shifted: Vec<u32> = face.verts.iter().map(|&v| v + base).collect();
                        combined.add_face(
                            shifted,
                            face.uvs.clone(),
                            face.smooth,
                            face.material_slot,
                        );
                    }
                }
                export_obj(&combined)
            }
        };

        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent).map_err(|e| PolyMcpError::Io(e.to_string()))?;
            let canon_root =
                fs::canonicalize(&self.export_root).map_err(|e| PolyMcpError::Io(e.to_string()))?;
            let canon_parent =
                fs::canonicalize(parent).map_err(|e| PolyMcpError::Io(e.to_string()))?;
            if !canon_parent.starts_with(&canon_root) {
                return Err(PolyMcpError::SymlinkEscape(format!(
                    "resolved parent '{}' escapes root '{}'",
                    canon_parent.display(),
                    canon_root.display()
                )));
            }
        }

        // Reject overwriting a pre-existing symlink at the target location.
        if let Ok(meta) = fs::symlink_metadata(&target_path)
            && meta.file_type().is_symlink()
        {
            return Err(PolyMcpError::SymlinkEscape(format!(
                "target '{}' is a symlink",
                target_path.display()
            )));
        }

        let bytes = payload.as_bytes();
        fs::write(&target_path, bytes).map_err(|e| PolyMcpError::Io(e.to_string()))?;

        Ok(ExportResponse {
            format,
            relative_path: relative_path.to_string(),
            resolved_path: target_path.display().to_string(),
            bytes_written: bytes.len(),
            part_count: self.scene.part_count(),
            total_vertices,
            total_faces,
        })
    }

    /// Converts a part inside [`PolySceneCow`] into a [`GeoDetail`] preserving semantic attributes.
    pub fn part_to_geo_detail(&self, part_name: &str) -> Result<GeoDetail, PolyMcpError> {
        let part = self
            .scene
            .get_part(part_name)
            .ok_or_else(|| SceneCowError::PartNotFound(part_name.to_string()))?;
        let sem = self.semantics.get(part_name).unwrap_or(&part.semantics);
        let mut geo = GeoDetail::from_polymesh_with_semantics(&part.mesh, sem);
        let scale = Vec3::from_array(part.transform.scale);
        let trans = Vec3::from_array(part.transform.translation);
        if (scale - Vec3::ONE).length_squared() > 1e-12 || trans.length_squared() > 1e-12 {
            for i in 0..geo.point_count {
                let p = geo.point_position(i);
                geo.set_point_position(i, p * scale + trans);
            }
        }
        Ok(geo)
    }

    /// Inspects a part inside [`PolySceneCow`] as a [`SpreadsheetTable`] via [`GeoDetail::inspect_spreadsheet`].
    pub fn inspect_spreadsheet(
        &self,
        part_name: &str,
        slice: &SpreadsheetSlice,
    ) -> Result<SpreadsheetTable, PolyMcpError> {
        let geo = self.part_to_geo_detail(part_name)?;
        Ok(geo.inspect_spreadsheet(slice))
    }

    /// JSON dispatcher for the 4 compact Polyamour MCP tools.
    pub fn dispatch_tool(
        &mut self,
        tool_name: &str,
        params: &Value,
    ) -> Result<Value, PolyMcpError> {
        match tool_name {
            "foreplay_eval" => {
                let ops_val = params
                    .get("ops")
                    .ok_or_else(|| PolyMcpError::InvalidParams("missing 'ops' array".into()))?;
                let ops: Vec<PolyEvalOp> = serde_json::from_value(ops_val.clone())
                    .map_err(|e| PolyMcpError::InvalidParams(e.to_string()))?;
                let resp = self.foreplay_eval(&ops)?;
                serde_json::to_value(resp).map_err(|e| PolyMcpError::Serialization(e.to_string()))
            }
            "foreplay_inspect" => {
                let part = params.get("part").and_then(Value::as_str);
                let resp = self.foreplay_inspect(part)?;
                serde_json::to_value(resp).map_err(|e| PolyMcpError::Serialization(e.to_string()))
            }
            "foreplay_tx" => {
                let action: TxAction = serde_json::from_value(params.clone())
                    .map_err(|e| PolyMcpError::InvalidParams(e.to_string()))?;
                let resp = self.foreplay_tx(action)?;
                serde_json::to_value(resp).map_err(|e| PolyMcpError::Serialization(e.to_string()))
            }
            "foreplay_export" => {
                let path = params
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| PolyMcpError::InvalidParams("missing 'path' string".into()))?;
                let format = match params.get("format").and_then(Value::as_str) {
                    Some("obj") => ExportFormat::Obj,
                    Some("json") | None => ExportFormat::Json,
                    Some(other) => {
                        return Err(PolyMcpError::InvalidParams(format!(
                            "unsupported export format '{other}'"
                        )));
                    }
                };
                let resp = self.foreplay_export(path, format)?;
                serde_json::to_value(resp).map_err(|e| PolyMcpError::Serialization(e.to_string()))
            }
            other => Err(PolyMcpError::UnknownTool(other.to_string())),
        }
    }
}

/// Parses a [`SpreadsheetSlice`] from either native serde layout (`{ domain, row_range: { start, end }, ... }`)
/// or ergonomic MCP arguments (`{ domain, row_start, row_end, columns, group_filters }`).
pub fn parse_spreadsheet_slice_params(params: &Value) -> Result<SpreadsheetSlice, RpcError> {
    if let Some(slice_val) = params.get("spreadsheet_slice")
        && let Ok(slice) = serde_json::from_value::<SpreadsheetSlice>(slice_val.clone())
    {
        return Ok(slice);
    }
    if let Ok(slice) = serde_json::from_value::<SpreadsheetSlice>(params.clone()) {
        return Ok(slice);
    }

    let domain = match params.get("domain").and_then(Value::as_str) {
        Some(raw) => parse_attr_domain(raw).ok_or_else(|| {
            RpcError::invalid_params(format!(
                "invalid AttrDomain '{raw}'; expected Point, Vertex, Primitive, or Detail"
            ))
        })?,
        None => AttrDomain::Point,
    };

    let (row_start, row_end) = if let Some(rr) = params.get("row_range") {
        if let Some(arr) = rr.as_array() {
            let s = arr.first().and_then(Value::as_u64).unwrap_or(0) as usize;
            let e = arr
                .get(1)
                .and_then(Value::as_u64)
                .unwrap_or((s + 64) as u64) as usize;
            (s, e.max(s))
        } else if let Some(obj) = rr.as_object() {
            let s = obj.get("start").and_then(Value::as_u64).unwrap_or(0) as usize;
            let e = obj
                .get("end")
                .and_then(Value::as_u64)
                .unwrap_or((s + 64) as u64) as usize;
            (s, e.max(s))
        } else {
            return Err(RpcError::invalid_params(
                "row_range must be [start, end] or { start, end }",
            ));
        }
    } else {
        let s = params.get("row_start").and_then(Value::as_u64).unwrap_or(0) as usize;
        let e = params
            .get("row_end")
            .and_then(Value::as_u64)
            .unwrap_or((s + 64) as u64) as usize;
        (s, e.max(s))
    };

    let columns: Vec<String> = params
        .get("columns")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let group_filters: Vec<String> = params
        .get("group_filters")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    Ok(SpreadsheetSlice {
        domain,
        row_range: row_start..row_end,
        columns,
        group_filters,
    })
}

/// Dispatches a compact Polyamour MCP tool (`foreplay_eval`, `foreplay_inspect`, `foreplay_tx`, `foreplay_export`)
/// and converts any [`PolyMcpError`] into an [`RpcError`].
pub fn dispatch_poly_mcp_rpc(
    session: &mut PolyMcpSession,
    tool_name: &str,
    params: &Value,
) -> Result<Value, RpcError> {
    let short = tool_name.strip_prefix("foreplay/").unwrap_or(tool_name);
    session
        .dispatch_tool(short, params)
        .map_err(|err| match err {
            PolyMcpError::UnknownTool(_) => RpcError::method_not_found(tool_name),
            PolyMcpError::InvalidParams(msg)
            | PolyMcpError::InvalidOp(msg)
            | PolyMcpError::PathTraversal(msg)
            | PolyMcpError::SymlinkEscape(msg) => RpcError::invalid_params(msg),
            PolyMcpError::Scene(e) => RpcError::invalid_params(e.to_string()),
            PolyMcpError::Io(msg) | PolyMcpError::Serialization(msg) => RpcError::internal(msg),
        })
}

/// Canonical JSON Schemas for the transactional MandalaEffect, CausalField, Offline Causal Compiler,
/// Spreadsheet, and compact Polyamour MCP tools exposed via `tools/list`.
#[must_use]
pub fn mandala_mcp_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "name": "foreplay/sop_graph_patch",
            "description": "Create/insert/rewire/parameterize SopDag nodes, toggle Display/Template/Bypass, cook with 256-bit MerkleHash cache telemetry, and return SpreadsheetSlice + atomic inverse_undo_commands + blast radius.",
            "inputSchema": {
                "type": "object",
                "required": ["actions"],
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "graph_name": { "type": "string" },
                    "initial_dag": { "type": ["object", "null"] },
                    "actions": { "type": "array" },
                    "spreadsheet_slice": { "type": ["object", "null"] }
                }
            }
        }),
        json!({
            "name": "foreplay/wrangle_compile_and_run",
            "description": "Parse sandboxed WrangleVM source -> EGraph (M-003) simplify -> validate WGSL with naga -> execute over GeoDetail, returning WGSL preview, parameter diff, geometry diff, and SpreadsheetTable.",
            "inputSchema": {
                "type": "object",
                "required": ["source_code"],
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "wrangle_name": { "type": "string" },
                    "target_geo": { "type": ["string", "null"] },
                    "domain": { "type": "string", "enum": ["Point", "Vertex", "Primitive", "Detail"] },
                    "source_code": { "type": "string" },
                    "params": { "type": "object" },
                    "previous_params": { "type": "object" },
                    "time": { "type": "number" },
                    "seed": { "type": "integer" },
                    "validate_wgsl_with_naga": { "type": "boolean" },
                    "preview_geo": { "type": ["object", "null"] }
                }
            }
        }),
        json!({
            "name": "foreplay/cop_graph_patch",
            "description": "Mutate PolyCopGraph nodes and cables (WorleyCell, CurlWarp, SlopeBlur, StrataRamp, WgslCopNode with naga check) and return 256-bit MerkleHash cache metrics.",
            "inputSchema": {
                "type": "object",
                "required": ["actions"],
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "graph_name": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "initial_graph": { "type": ["object", "null"] },
                    "target_output_node": { "type": ["object", "null"] },
                    "actions": { "type": "array" }
                }
            }
        }),
        json!({
            "name": "foreplay/fhda_instantiate",
            "description": "Instantiate a .fhda digital asset with typed Proc3D slider parameter overrides and atomic undo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "asset": { "type": "object" },
                    "asset_json": { "type": "string" },
                    "asset_name": { "type": "string" },
                    "param_overrides": { "type": "object" },
                    "world_position": { "type": "array" }
                }
            }
        }),
        json!({
            "name": "foreplay/fhda_tune",
            "description": "Tune typed Proc3D slider parameters on an instantiated .fhda node and re-cook deterministically.",
            "inputSchema": {
                "type": "object",
                "required": ["param_overrides"],
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "asset_name": { "type": "string" },
                    "asset": { "type": "object" },
                    "param_overrides": { "type": "object" },
                    "world_position": { "type": "array" }
                }
            }
        }),
        json!({
            "name": "foreplay/fhda_invert_from_target",
            "description": "Invert a captured scan via ScanToFhdaCompiler (ProcGen3D MCTS + autodiff Wrangle) and VompPhysGsEstimator to emit < 4 KiB .fhda + ResponseCard + aleatoric/epistemic uncertainty report, or run TopScheduler wedge inversion.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "name": { "type": "string" },
                    "samples": { "type": "array" },
                    "height_scan": { "type": "object" },
                    "depth_scan": { "type": "object" },
                    "beam_config": { "type": "object" },
                    "vomp_config": { "type": "object" },
                    "asset": { "type": "object" },
                    "target_spec": { "type": "object" },
                    "max_workers": { "type": "integer" }
                }
            }
        }),
        json!({
            "name": "foreplay/phystalk_causal_intervention",
            "description": "Execute bounded PhysTalkCommand interventions (InjectHeat, InjectMoisture, ApplyImpulse, PaintResponseCard, IgniteStimulus, CarveTrench) on WorldField plus LangSplat V2 open-vocab spatial query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_scene_node": { "type": ["object", "integer", "null"] },
                    "label": { "type": "string" },
                    "semantic_query": { "type": "object" },
                    "commands": { "type": "array" },
                    "step_after_apply_s": { "type": "number" },
                    "sample_positions": { "type": "array" }
                }
            }
        }),
        json!({
            "name": "foreplay/spreadsheet_slice",
            "description": "Inspect live GeoDetail (Point, Vertex, Primitive, Detail) attribute tables cleanly.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": { "type": "string" },
                    "node_id": { "type": ["object", "integer", "null"] },
                    "domain": { "type": "string", "enum": ["Point", "Vertex", "Primitive", "Detail"] },
                    "row_start": { "type": "integer" },
                    "row_end": { "type": "integer" },
                    "columns": { "type": "array" },
                    "group_filters": { "type": "array" }
                }
            }
        }),
        json!({
            "name": "foreplay_eval",
            "description": "Execute declarative Polyamour modeling ops (box, cylinder, quarterpipe, rail, move, auto_tag) returning observe_delta() + craftsmanship lint.",
            "inputSchema": {
                "type": "object",
                "required": ["ops"],
                "properties": { "ops": { "type": "array" } }
            }
        }),
        json!({
            "name": "foreplay_inspect",
            "description": "Inspect PolySceneCow part bounds, selector counts, semantic tags, and ContactGraph craftsmanship lint.",
            "inputSchema": {
                "type": "object",
                "properties": { "part": { "type": "string" } }
            }
        }),
        json!({
            "name": "foreplay_tx",
            "description": "O(1) copy-on-write checkpoint, rollback, and undo over PolySceneCow.",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["checkpoint", "rollback", "undo"] },
                    "tag": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "foreplay_export",
            "description": "Root-confined JSON or OBJ export over PolySceneCow.",
            "inputSchema": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": { "type": "string" },
                    "format": { "type": "string", "enum": ["json", "obj"] }
                }
            }
        }),
    ]
}

fn validate_part_name(name: &str) -> Result<(), PolyMcpError> {
    if name.trim().is_empty() {
        return Err(PolyMcpError::InvalidOp("part name cannot be empty".into()));
    }
    Ok(())
}

fn validate_finite_vec3(v: [f32; 3], label: &str) -> Result<(), PolyMcpError> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(PolyMcpError::InvalidOp(format!(
            "{label} contains non-finite values"
        )))
    }
}

fn validate_positive_vec3(v: [f32; 3], label: &str) -> Result<(), PolyMcpError> {
    if v.iter().all(|c| c.is_finite() && *c > 0.0) {
        Ok(())
    } else {
        Err(PolyMcpError::InvalidOp(format!(
            "{label} components must be finite and > 0"
        )))
    }
}

/// Builds an oriented rectangular bar mesh spanning `start` to `end` centered at their midpoint.
fn build_rail_mesh(start: Vec3, end: Vec3, radius: f32) -> (PolyMesh, Vec3) {
    let center = (start + end) * 0.5;
    let delta = end - start;
    let half_len = delta.length() * 0.5;
    let forward = delta.normalize();
    let up_hint = if forward.y.abs() < 0.99 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let right = forward.cross(up_hint).normalize();
    let up = right.cross(forward).normalize();

    let mut mesh = primitive_cube(1.0);
    for p in &mut mesh.positions {
        let local = right * (p.x * radius * 2.0)
            + up * (p.y * radius * 2.0)
            + forward * (p.z * half_len * 2.0);
        *p = local;
    }
    (mesh, center)
}

/// Resolves `relative_path` strictly inside `export_root`, rejecting `..` traversal,
/// absolute paths, and symlink escapes at any component along the path.
fn resolve_confined_export_path(
    export_root: &Path,
    relative_path: &str,
) -> Result<PathBuf, PolyMcpError> {
    if relative_path.trim().is_empty() {
        return Err(PolyMcpError::PathTraversal(
            "export path cannot be empty".into(),
        ));
    }

    let rel = Path::new(relative_path);
    if rel.is_absolute() {
        return Err(PolyMcpError::PathTraversal(format!(
            "absolute path '{relative_path}' is not allowed"
        )));
    }

    let mut normal_segments = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => normal_segments.push(seg.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(PolyMcpError::PathTraversal(format!(
                    "path '{relative_path}' escapes export root"
                )));
            }
        }
    }

    if normal_segments.is_empty() {
        return Err(PolyMcpError::PathTraversal(
            "export path must name a file".into(),
        ));
    }

    fs::create_dir_all(export_root).map_err(|e| PolyMcpError::Io(e.to_string()))?;
    let canon_root = fs::canonicalize(export_root).map_err(|e| PolyMcpError::Io(e.to_string()))?;

    let mut current = canon_root.clone();
    for seg in &normal_segments {
        current.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&current) {
            if meta.file_type().is_symlink() {
                return Err(PolyMcpError::SymlinkEscape(format!(
                    "symlink component '{}' rejected",
                    current.display()
                )));
            }
            let canon_cur =
                fs::canonicalize(&current).map_err(|e| PolyMcpError::Io(e.to_string()))?;
            if !canon_cur.starts_with(&canon_root) {
                return Err(PolyMcpError::SymlinkEscape(format!(
                    "component '{}' resolves outside root",
                    current.display()
                )));
            }
        }
    }

    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "foreplay_poly_mcp_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn eval_creates_primitives_moves_auto_tags_and_reports_delta_and_lint() {
        let root = unique_temp_dir("eval");
        let mut session = PolyMcpSession::new(&root);

        // Grounded deck + quarterpipe + rail resting flush on deck.
        let resp = session
            .foreplay_eval(&[
                PolyEvalOp::Box {
                    name: "deck".into(),
                    size: [4.0, 1.0, 4.0],
                    position: [0.0, 0.5, 0.0],
                },
                PolyEvalOp::Cylinder {
                    name: "pillar".into(),
                    radius: 0.25,
                    height: 1.0,
                    segments: 8,
                    position: [1.5, 1.5, 0.0],
                },
                PolyEvalOp::Quarterpipe {
                    name: "ramp".into(),
                    radius: 1.5,
                    width: 2.0,
                    segments: 6,
                    position: [-4.0, 0.0, 0.0],
                },
                PolyEvalOp::Rail {
                    name: "flat_rail".into(),
                    start: [-1.0, 1.04, 0.0],
                    end: [1.0, 1.04, 0.0],
                    radius: 0.04,
                },
                PolyEvalOp::AutoTag {
                    name: "flat_rail".into(),
                    grind_min_y: 1.0,
                },
            ])
            .expect("eval succeeds");

        assert_eq!(resp.ops_executed, 5);
        assert_eq!(resp.delta.created.len(), 4);
        assert!(!resp.delta_compact.is_empty());
        assert!(
            resp.lint_clean,
            "grounded scene should be clean, got: {}",
            resp.lint_summary
        );
        assert!(
            resp.lint_summary.is_empty(),
            "clean scene must emit empty lint summary"
        );
        assert!(resp.auto_tag_reports["flat_rail"].grind_edges > 0);

        // Move pillar up into the air -> delta reports only modified pillar + FLOATING lint!
        let resp2 = session
            .foreplay_eval(&[PolyEvalOp::Move {
                name: "pillar".into(),
                delta: [0.0, 2.0, 0.0],
            }])
            .expect("move succeeds");

        assert!(resp2.delta.created.is_empty());
        assert_eq!(resp2.delta.modified.len(), 1);
        assert_eq!(resp2.delta.modified[0].name, "pillar");
        assert!(!resp2.lint_clean);
        assert!(resp2.lint_summary.contains("FLOATING"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn inspect_returns_bounds_selector_counts_semantic_tags_and_contact_graph() {
        let root = unique_temp_dir("inspect");
        let mut session = PolyMcpSession::new(&root);

        session
            .foreplay_eval(&[
                PolyEvalOp::Box {
                    name: "ledge".into(),
                    size: [2.0, 1.0, 2.0],
                    position: [0.0, 0.5, 0.0],
                },
                PolyEvalOp::AutoTag {
                    name: "ledge".into(),
                    grind_min_y: 0.9,
                },
            ])
            .expect("eval");

        let inspect = session.foreplay_inspect(Some("ledge")).expect("inspect");
        assert_eq!(inspect.part_count, 1);
        assert_eq!(inspect.parts.len(), 1);
        assert!(inspect.lint_clean);

        let ledge = &inspect.parts[0];
        assert_eq!(ledge.selectors.top_faces, 1);
        assert_eq!(ledge.selectors.bottom_faces, 1);
        assert_eq!(ledge.selectors.vertical_faces, 4);
        assert_eq!(ledge.selectors.top_rim_edges, 4);
        assert_eq!(
            ledge.semantic_tags.face_tag_counts.get("walkable_nav"),
            Some(&1)
        );
        assert_eq!(
            ledge.semantic_tags.face_tag_counts.get("collision_convex"),
            Some(&6)
        );
        assert_eq!(
            ledge.semantic_tags.edge_tag_counts.get("grind_edge"),
            Some(&4)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tx_checkpoint_rollback_and_undo_restore_scene_in_o1() {
        let root = unique_temp_dir("tx");
        let mut session = PolyMcpSession::new(&root);

        session
            .foreplay_eval(&[PolyEvalOp::Box {
                name: "base".into(),
                size: [2.0, 1.0, 2.0],
                position: [0.0, 0.5, 0.0],
            }])
            .expect("eval base");

        let cp = session
            .foreplay_tx(TxAction::Checkpoint { tag: "v1".into() })
            .expect("checkpoint");
        assert_eq!(cp.part_count, 1);

        session
            .foreplay_eval(&[PolyEvalOp::Box {
                name: "extra".into(),
                size: [1.0, 1.0, 1.0],
                position: [0.0, 1.5, 0.0],
            }])
            .expect("eval extra");
        assert_eq!(session.scene().part_count(), 2);

        // Undo removes "extra"
        let undo_resp = session.foreplay_tx(TxAction::Undo).expect("undo");
        assert_eq!(undo_resp.part_count, 1);
        assert!(session.scene().get_part("extra").is_none());

        // Add again and rollback to checkpoint "v1"
        session
            .foreplay_eval(&[PolyEvalOp::Box {
                name: "temp".into(),
                size: [1.0, 1.0, 1.0],
                position: [5.0, 0.5, 0.0],
            }])
            .expect("eval temp");
        assert_eq!(session.scene().part_count(), 2);

        let rb = session
            .foreplay_tx(TxAction::Rollback { tag: "v1".into() })
            .expect("rollback");
        assert_eq!(rb.part_count, 1);
        assert_eq!(rb.revision, cp.revision);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn export_writes_json_and_obj_and_blocks_traversal_and_symlinks() {
        let root = unique_temp_dir("export_root");
        let outside = unique_temp_dir("export_outside");
        let mut session = PolyMcpSession::new(&root);

        session
            .foreplay_eval(&[PolyEvalOp::Box {
                name: "cube".into(),
                size: [2.0, 2.0, 2.0],
                position: [0.0, 1.0, 0.0],
            }])
            .expect("eval");

        // Valid JSON & OBJ exports inside root
        let json_res = session
            .foreplay_export("out/scene.json", ExportFormat::Json)
            .expect("json export");
        assert!(json_res.bytes_written > 0);
        assert_eq!(json_res.total_vertices, 8);
        assert_eq!(json_res.total_faces, 6);

        let obj_res = session
            .foreplay_export("out/scene.obj", ExportFormat::Obj)
            .expect("obj export");
        assert!(obj_res.bytes_written > 0);
        let obj_text = fs::read_to_string(&obj_res.resolved_path).expect("read obj");
        assert!(obj_text.contains("v "));

        // Reject `..` path traversal
        let traversal = session.foreplay_export("../escape.json", ExportFormat::Json);
        assert!(matches!(traversal, Err(PolyMcpError::PathTraversal(_))));

        // Reject absolute paths
        let abs = session.foreplay_export("/tmp/escape.json", ExportFormat::Json);
        assert!(matches!(abs, Err(PolyMcpError::PathTraversal(_))));

        // Reject symlink escape on Unix
        #[cfg(unix)]
        {
            let link_dir = root.join("sneaky_link");
            std::os::unix::fs::symlink(&outside, &link_dir).expect("create symlink");
            let sym_res = session.foreplay_export("sneaky_link/pwn.json", ExportFormat::Json);
            assert!(matches!(sym_res, Err(PolyMcpError::SymlinkEscape(_))));
        }

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn dispatch_tool_routes_all_four_compact_mcp_tools() {
        let root = unique_temp_dir("dispatch");
        let mut session = PolyMcpSession::new(&root);
        assert_eq!(PolyMcpSession::tool_names().len(), 4);

        let eval_out = session
            .dispatch_tool(
                "foreplay_eval",
                &json!({
                    "ops": [
                        { "op": "box", "name": "floor_pad", "size": [4.0, 0.5, 4.0], "position": [0.0, 0.25, 0.0] }
                    ]
                }),
            )
            .expect("dispatch eval");
        assert_eq!(eval_out["lint_clean"], true);

        let tx_out = session
            .dispatch_tool(
                "foreplay_tx",
                &json!({ "action": "checkpoint", "tag": "clean_pad" }),
            )
            .expect("dispatch tx");
        assert_eq!(tx_out["action"], "checkpoint");

        let inspect_out = session
            .dispatch_tool("foreplay_inspect", &json!({ "part": "floor_pad" }))
            .expect("dispatch inspect");
        assert_eq!(inspect_out["part_count"], 1);

        let export_out = session
            .dispatch_tool(
                "foreplay_export",
                &json!({ "path": "pad.json", "format": "json" }),
            )
            .expect("dispatch export");
        assert_eq!(export_out["part_count"], 1);

        let unknown = session.dispatch_tool("foreplay_nonexistent", &json!({}));
        assert!(matches!(unknown, Err(PolyMcpError::UnknownTool(_))));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn part_to_geo_detail_and_spreadsheet_inspection_preserves_semantics() {
        let root = unique_temp_dir("geo_sheet");
        let mut session = PolyMcpSession::new(&root);
        session
            .foreplay_eval(&[
                PolyEvalOp::Box {
                    name: "curb".into(),
                    size: [2.0, 0.5, 1.0],
                    position: [0.0, 0.25, 0.0],
                },
                PolyEvalOp::AutoTag {
                    name: "curb".into(),
                    grind_min_y: 0.4,
                },
            ])
            .expect("eval");

        let table = session
            .inspect_spreadsheet(
                "curb",
                &SpreadsheetSlice {
                    domain: AttrDomain::Point,
                    row_range: 0..16,
                    columns: Vec::new(),
                    group_filters: Vec::new(),
                },
            )
            .expect("spreadsheet");
        assert_eq!(table.total_rows, 8);
        assert!(table.column_names.iter().any(|c| c == "P"));
        assert_eq!(mandala_mcp_tool_schemas().len(), 12);

        let _ = fs::remove_dir_all(&root);
    }
}
