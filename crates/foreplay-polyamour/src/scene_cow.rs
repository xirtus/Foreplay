//! Clean-Room O(1) Copy-on-Write Scene, Contact-Graph Craftsmanship Lint & Delta Observer
//! (`foreplay-polyamour::scene_cow`).
//!
//! Designed for headless agentic 3D worldbuilding:
//! - [`PolySceneCow`]: stores parts as `Arc<CowPart>` wrapping `Arc<PolyMesh>` for O(1)
//!   `checkpoint()` / `rollback()` transactions with true copy-on-write mesh sharing.
//! - Hierarchical groups (`"city/plaza/bench"` automatically links parent groups).
//! - [`ContactGraph`]: pairwise world-AABB proximity & support-graph craftsmanship lint
//!   detecting overlapping parts, near-gaps, and floating props, with zero-token clean output.
//! - [`SceneDelta`]: delta-first `observe_delta()` diff summary reporting only created,
//!   modified, and deleted parts since the previous observation.
//!
//! Licensed under `MPL-2.0` (100% clean-room Rust implementation).

use crate::mesh::PolyMesh;
use crate::semantic_tags::PolyamourSemanticAttributes;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by [`PolySceneCow`] operations.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum SceneCowError {
    #[error("part '{0}' not found in scene")]
    PartNotFound(String),
    #[error("group '{0}' not found in scene")]
    GroupNotFound(String),
    #[error("checkpoint '{0}' not found")]
    CheckpointNotFound(String),
    #[error("no transaction history available to undo")]
    NothingToUndo,
}

/// Spatial transform applied to a [`CowPart`] when computing world bounds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartTransform {
    pub translation: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for PartTransform {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl PartTransform {
    /// Creates a translation-only transform.
    pub fn from_translation(t: Vec3) -> Self {
        Self {
            translation: t.to_array(),
            scale: [1.0, 1.0, 1.0],
        }
    }

    /// Transforms an axis-aligned local bounding box into world space.
    pub fn transform_aabb(&self, local_min: Vec3, local_max: Vec3) -> (Vec3, Vec3) {
        let s = Vec3::from_array(self.scale);
        let t = Vec3::from_array(self.translation);
        let a = local_min * s + t;
        let b = local_max * s + t;
        (a.min(b), a.max(b))
    }
}

/// Immutable copy-on-write part stored inside [`PolySceneCow`].
#[derive(Clone, Debug, PartialEq)]
pub struct CowPart {
    pub name: String,
    pub mesh: Arc<PolyMesh>,
    pub transform: PartTransform,
    pub semantics: PolyamourSemanticAttributes,
    pub group: Option<String>,
    pub revision: u64,
    /// Cached world-space AABB `(min, max)`.
    pub world_aabb: (Vec3, Vec3),
}

impl CowPart {
    /// Constructs a new [`CowPart`] from an `Arc<PolyMesh>`.
    pub fn new(name: impl Into<String>, mesh: Arc<PolyMesh>, revision: u64) -> Self {
        let transform = PartTransform::default();
        let (lmin, lmax) = mesh.bounding_box();
        let world_aabb = transform.transform_aabb(lmin, lmax);
        Self {
            name: name.into(),
            mesh,
            transform,
            semantics: PolyamourSemanticAttributes::new(),
            group: None,
            revision,
            world_aabb,
        }
    }

    /// Recomputes `world_aabb` from the current `mesh` and `transform`.
    pub fn recompute_bounds(&mut self) {
        let (lmin, lmax) = self.mesh.bounding_box();
        self.world_aabb = self.transform.transform_aabb(lmin, lmax);
    }

    /// Builds a compact [`PartSummary`] for delta observation.
    pub fn summary(&self) -> PartSummary {
        PartSummary {
            name: self.name.clone(),
            vertex_count: self.mesh.positions.len(),
            face_count: self.mesh.faces.len(),
            aabb_min: self.world_aabb.0.to_array(),
            aabb_max: self.world_aabb.1.to_array(),
            group: self.group.clone(),
            revision: self.revision,
        }
    }
}

/// Hierarchical group node inside [`PolySceneCow`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CowGroup {
    pub path: String,
    pub parent: Option<String>,
    pub members: BTreeSet<String>,
    pub pivot: [f32; 3],
}

/// O(1)-per-mesh snapshot of scene state (clones only `Arc` handles and small maps).
#[derive(Clone, Debug)]
struct SceneSnapshot {
    parts: BTreeMap<String, Arc<CowPart>>,
    groups: BTreeMap<String, CowGroup>,
    revision: u64,
}

/// Copy-on-write multi-part 3D scene with hierarchical groups, O(1) checkpoints,
/// craftsmanship linting, and delta-first observation.
#[derive(Clone, Debug)]
pub struct PolySceneCow {
    parts: BTreeMap<String, Arc<CowPart>>,
    groups: BTreeMap<String, CowGroup>,
    revision: u64,
    checkpoints: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
    last_observed_revision: u64,
    last_observed_parts: BTreeMap<String, u64>,
    last_observed_groups: BTreeSet<String>,
}

impl Default for PolySceneCow {
    fn default() -> Self {
        Self::new()
    }
}

impl PolySceneCow {
    /// Creates an empty copy-on-write scene at revision `0`.
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            groups: BTreeMap::new(),
            revision: 0,
            checkpoints: BTreeMap::new(),
            undo_stack: Vec::new(),
            last_observed_revision: 0,
            last_observed_parts: BTreeMap::new(),
            last_observed_groups: BTreeSet::new(),
        }
    }

    /// Current monotonic scene revision.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Number of parts currently in the scene.
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// Number of groups currently in the scene.
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Returns a shared reference to a part by name.
    pub fn get_part(&self, name: &str) -> Option<&Arc<CowPart>> {
        self.parts.get(name)
    }

    /// Returns a shared reference to a group by path.
    pub fn get_group(&self, path: &str) -> Option<&CowGroup> {
        self.groups.get(path)
    }

    /// Iterates over all parts in deterministic name order.
    pub fn parts(&self) -> impl Iterator<Item = (&String, &Arc<CowPart>)> {
        self.parts.iter()
    }

    /// Iterates over all groups in deterministic path order.
    pub fn groups(&self) -> impl Iterator<Item = (&String, &CowGroup)> {
        self.groups.iter()
    }

    fn capture_snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            parts: self.parts.clone(),
            groups: self.groups.clone(),
            revision: self.revision,
        }
    }

    fn push_undo(&mut self) {
        self.undo_stack.push(self.capture_snapshot());
    }

    /// Saves a named O(1) copy-on-write checkpoint of the current scene state.
    pub fn checkpoint(&mut self, tag: impl Into<String>) -> u64 {
        let snap = self.capture_snapshot();
        self.checkpoints.insert(tag.into(), snap);
        self.revision
    }

    /// Rolls back the scene to a previously saved named checkpoint in O(1) per mesh.
    pub fn rollback(&mut self, tag: &str) -> Result<u64, SceneCowError> {
        let Some(snap) = self.checkpoints.get(tag).cloned() else {
            return Err(SceneCowError::CheckpointNotFound(tag.to_string()));
        };
        self.parts = snap.parts;
        self.groups = snap.groups;
        self.revision = snap.revision;
        Ok(self.revision)
    }

    /// Undoes the most recent mutation, restoring the previous snapshot.
    pub fn undo(&mut self) -> Result<u64, SceneCowError> {
        let Some(snap) = self.undo_stack.pop() else {
            return Err(SceneCowError::NothingToUndo);
        };
        self.parts = snap.parts;
        self.groups = snap.groups;
        self.revision = snap.revision;
        Ok(self.revision)
    }

    /// Inserts or replaces a named part from an `Arc<PolyMesh>`.
    pub fn insert_part(
        &mut self,
        name: impl Into<String>,
        mesh: Arc<PolyMesh>,
        transform: PartTransform,
    ) -> u64 {
        self.push_undo();
        self.revision += 1;
        let name = name.into();
        let mut part = CowPart::new(name.clone(), mesh, self.revision);
        part.transform = transform;
        part.recompute_bounds();
        self.parts.insert(name, Arc::new(part));
        self.revision
    }

    /// Mutates a part's underlying [`PolyMesh`] copy-on-write (`Arc::make_mut`).
    /// Other parts and checkpoints remain untouched with zero mesh cloning.
    pub fn mutate_part_mesh<F>(&mut self, name: &str, f: F) -> Result<u64, SceneCowError>
    where
        F: FnOnce(&mut PolyMesh),
    {
        if !self.parts.contains_key(name) {
            return Err(SceneCowError::PartNotFound(name.to_string()));
        }
        self.push_undo();
        self.revision += 1;
        let rev = self.revision;
        if let Some(arc_part) = self.parts.get_mut(name) {
            let part = Arc::make_mut(arc_part);
            let mesh = Arc::make_mut(&mut part.mesh);
            f(mesh);
            part.revision = rev;
            part.recompute_bounds();
        }
        Ok(rev)
    }

    /// Updates a part's spatial transform copy-on-write without cloning its mesh vertices.
    pub fn set_part_transform(
        &mut self,
        name: &str,
        transform: PartTransform,
    ) -> Result<u64, SceneCowError> {
        if !self.parts.contains_key(name) {
            return Err(SceneCowError::PartNotFound(name.to_string()));
        }
        self.push_undo();
        self.revision += 1;
        let rev = self.revision;
        if let Some(arc_part) = self.parts.get_mut(name) {
            let part = Arc::make_mut(arc_part);
            part.transform = transform;
            part.revision = rev;
            part.recompute_bounds();
        }
        Ok(rev)
    }

    /// Removes a part from the scene and detaches it from any group membership.
    pub fn remove_part(&mut self, name: &str) -> Result<Arc<CowPart>, SceneCowError> {
        if !self.parts.contains_key(name) {
            return Err(SceneCowError::PartNotFound(name.to_string()));
        }
        self.push_undo();
        self.revision += 1;
        let removed = self.parts.remove(name).expect("verified key exists");
        for group in self.groups.values_mut() {
            group.members.remove(name);
        }
        Ok(removed)
    }

    /// Creates a hierarchical group (e.g. `"city/plaza"` automatically ensures `"city"` exists)
    /// and optionally assigns existing parts as members.
    pub fn create_group(
        &mut self,
        path: impl Into<String>,
        members: &[&str],
        pivot: Vec3,
    ) -> Result<u64, SceneCowError> {
        for &m in members {
            if !self.parts.contains_key(m) {
                return Err(SceneCowError::PartNotFound(m.to_string()));
            }
        }
        self.push_undo();
        self.revision += 1;
        let rev = self.revision;
        let full_path = path.into();

        // Ensure all ancestor groups exist for slash-delimited hierarchical paths.
        let segments: Vec<&str> = full_path.split('/').filter(|s| !s.is_empty()).collect();
        let mut accum = String::new();
        let mut parent: Option<String> = None;
        for (idx, seg) in segments.iter().enumerate() {
            if idx > 0 {
                accum.push('/');
            }
            accum.push_str(seg);
            let is_leaf = idx + 1 == segments.len();
            let entry = self
                .groups
                .entry(accum.clone())
                .or_insert_with(|| CowGroup {
                    path: accum.clone(),
                    parent: parent.clone(),
                    members: BTreeSet::new(),
                    pivot: [0.0, 0.0, 0.0],
                });
            if is_leaf {
                entry.pivot = pivot.to_array();
            }
            parent = Some(accum.clone());
        }

        if let Some(group) = self.groups.get_mut(&full_path) {
            for &m in members {
                group.members.insert(m.to_string());
            }
        }
        for &m in members {
            if let Some(arc_part) = self.parts.get_mut(m) {
                let part = Arc::make_mut(arc_part);
                part.group = Some(full_path.clone());
                part.revision = rev;
            }
        }

        Ok(rev)
    }

    /// Returns all direct child group paths under `parent_path`.
    pub fn child_groups(&self, parent_path: &str) -> Vec<String> {
        self.groups
            .values()
            .filter(|g| g.parent.as_deref() == Some(parent_path))
            .map(|g| g.path.clone())
            .collect()
    }

    /// Builds a [`ContactGraph`] and evaluates craftsmanship lint rules across all parts.
    pub fn contact_graph(&self, config: ContactLintConfig) -> ContactGraph {
        ContactGraph::build(self, config)
    }

    /// Computes a delta-first diff of parts/groups created, modified, or deleted since the
    /// previous call to `observe_delta()`, and advances the observation cursor.
    pub fn observe_delta(&mut self) -> SceneDelta {
        let mut created = Vec::new();
        let mut modified = Vec::new();
        let mut deleted = Vec::new();

        for (name, part) in &self.parts {
            match self.last_observed_parts.get(name) {
                None => created.push(part.summary()),
                Some(&prev_rev) if prev_rev != part.revision => modified.push(part.summary()),
                Some(_) => {}
            }
        }

        for prev_name in self.last_observed_parts.keys() {
            if !self.parts.contains_key(prev_name) {
                deleted.push(prev_name.clone());
            }
        }

        let current_groups: BTreeSet<String> = self.groups.keys().cloned().collect();
        let groups_added: Vec<String> = current_groups
            .difference(&self.last_observed_groups)
            .cloned()
            .collect();
        let groups_removed: Vec<String> = self
            .last_observed_groups
            .difference(&current_groups)
            .cloned()
            .collect();

        let delta = SceneDelta {
            from_revision: self.last_observed_revision,
            to_revision: self.revision,
            created,
            modified,
            deleted,
            groups_added,
            groups_removed,
        };

        // Advance observer cursor.
        self.last_observed_revision = self.revision;
        self.last_observed_parts = self
            .parts
            .iter()
            .map(|(k, v)| (k.clone(), v.revision))
            .collect();
        self.last_observed_groups = current_groups;

        delta
    }
}

/// Compact metadata for a single part inside [`SceneDelta`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartSummary {
    pub name: String,
    pub vertex_count: usize,
    pub face_count: usize,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub group: Option<String>,
    pub revision: u64,
}

/// Delta-first diff returned by [`PolySceneCow::observe_delta`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SceneDelta {
    pub from_revision: u64,
    pub to_revision: u64,
    pub created: Vec<PartSummary>,
    pub modified: Vec<PartSummary>,
    pub deleted: Vec<String>,
    pub groups_added: Vec<String>,
    pub groups_removed: Vec<String>,
}

impl SceneDelta {
    /// Returns true if no parts or groups changed since the previous observation.
    pub fn is_empty(&self) -> bool {
        self.created.is_empty()
            && self.modified.is_empty()
            && self.deleted.is_empty()
            && self.groups_added.is_empty()
            && self.groups_removed.is_empty()
    }

    /// Formats a token-efficient compact diff summary (empty string when unchanged).
    pub fn to_compact_string(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut lines = Vec::new();
        lines.push(format!("rev {}->{}", self.from_revision, self.to_revision));
        for p in &self.created {
            lines.push(format!(
                "+ {} (v={} f={} y=[{:.2},{:.2}])",
                p.name, p.vertex_count, p.face_count, p.aabb_min[1], p.aabb_max[1]
            ));
        }
        for p in &self.modified {
            lines.push(format!(
                "~ {} (v={} f={} y=[{:.2},{:.2}])",
                p.name, p.vertex_count, p.face_count, p.aabb_min[1], p.aabb_max[1]
            ));
        }
        for name in &self.deleted {
            lines.push(format!("- {name}"));
        }
        for g in &self.groups_added {
            lines.push(format!("+group {g}"));
        }
        for g in &self.groups_removed {
            lines.push(format!("-group {g}"));
        }
        lines.join("\n")
    }
}

/// Threshold configuration for [`ContactGraph`] craftsmanship linting.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactLintConfig {
    /// Ground/floor plane Y coordinate (`0.0` in Y-up worlds).
    pub floor_y: f32,
    /// Distance within which two AABBs (or a part and the floor) are considered in flush contact.
    pub contact_epsilon: f32,
    /// Penetration depth above which overlapping AABBs emit an `OVERLAP` warning.
    pub overlap_tolerance: f32,
    /// Gap upper bound above `contact_epsilon` that triggers a `NEAR_GAP` warning.
    pub near_gap_threshold: f32,
}

impl Default for ContactLintConfig {
    fn default() -> Self {
        Self {
            floor_y: 0.0,
            contact_epsilon: 0.01,
            overlap_tolerance: 0.01,
            near_gap_threshold: 0.05,
        }
    }
}

/// Pairwise spatial relation between two parts' world-space AABBs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ContactRelation {
    /// AABBs penetrate each other along all three axes.
    Intersecting { penetration_depth: f32 },
    /// AABBs touch flush within `contact_epsilon`.
    Contact { gap: f32 },
    /// AABBs are suspiciously close without touching (`contact_epsilon < gap <= near_gap_threshold`).
    NearGap { gap: f32 },
    /// AABBs are clearly separated.
    Disjoint { gap: f32 },
}

/// A pairwise entry in [`ContactGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactEdge {
    pub part_a: String,
    pub part_b: String,
    pub relation: ContactRelation,
}

/// Severity level for a craftsmanship lint diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LintSeverity {
    Warning,
    Error,
}

/// Actionable craftsmanship lint diagnostic (floating part, overlap, near-gap).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LintDiagnostic {
    pub severity: LintSeverity,
    pub code: String,
    pub parts: Vec<String>,
    pub message: String,
}

/// Pairwise AABB proximity graph and craftsmanship lint report for a [`PolySceneCow`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ContactGraph {
    pub edges: Vec<ContactEdge>,
    pub diagnostics: Vec<LintDiagnostic>,
}

impl ContactGraph {
    /// Evaluates pairwise AABB proximity and support-graph grounding across all parts in `scene`.
    pub fn build(scene: &PolySceneCow, config: ContactLintConfig) -> Self {
        let parts: Vec<(&String, &Arc<CowPart>)> = scene.parts().collect();
        let mut edges = Vec::new();
        let mut diagnostics = Vec::new();
        let mut support_adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

        for i in 0..parts.len() {
            for j in (i + 1)..parts.len() {
                let (name_a, part_a) = parts[i];
                let (name_b, part_b) = parts[j];
                let rel = classify_aabb_pair(part_a.world_aabb, part_b.world_aabb, config);

                match rel {
                    ContactRelation::Intersecting { penetration_depth } => {
                        support_adj
                            .entry(name_a.as_str())
                            .or_default()
                            .push(name_b.as_str());
                        support_adj
                            .entry(name_b.as_str())
                            .or_default()
                            .push(name_a.as_str());
                        if penetration_depth > config.overlap_tolerance {
                            diagnostics.push(LintDiagnostic {
                                severity: LintSeverity::Warning,
                                code: "OVERLAP".to_string(),
                                parts: vec![name_a.clone(), name_b.clone()],
                                message: format!(
                                    "parts '{name_a}' and '{name_b}' overlap by {penetration_depth:.4}m"
                                ),
                            });
                        }
                    }
                    ContactRelation::Contact { .. } => {
                        support_adj
                            .entry(name_a.as_str())
                            .or_default()
                            .push(name_b.as_str());
                        support_adj
                            .entry(name_b.as_str())
                            .or_default()
                            .push(name_a.as_str());
                    }
                    ContactRelation::NearGap { gap } => {
                        diagnostics.push(LintDiagnostic {
                            severity: LintSeverity::Warning,
                            code: "NEAR_GAP".to_string(),
                            parts: vec![name_a.clone(), name_b.clone()],
                            message: format!(
                                "parts '{name_a}' and '{name_b}' have a near-gap of {gap:.4}m"
                            ),
                        });
                    }
                    ContactRelation::Disjoint { .. } => {}
                }

                edges.push(ContactEdge {
                    part_a: name_a.clone(),
                    part_b: name_b.clone(),
                    relation: rel,
                });
            }
        }

        // BFS from floor-resting parts across Contact/Intersecting edges to detect floating parts.
        let mut grounded: BTreeSet<&str> = BTreeSet::new();
        let mut queue: VecDeque<&str> = VecDeque::new();
        for (name, part) in &parts {
            if part.world_aabb.0.y <= config.floor_y + config.contact_epsilon {
                grounded.insert(name.as_str());
                queue.push_back(name.as_str());
            }
        }
        while let Some(curr) = queue.pop_front() {
            if let Some(neighbors) = support_adj.get(curr) {
                for &nbr in neighbors {
                    if grounded.insert(nbr) {
                        queue.push_back(nbr);
                    }
                }
            }
        }

        for (name, part) in &parts {
            if !grounded.contains(name.as_str()) {
                let height = part.world_aabb.0.y - config.floor_y;
                diagnostics.push(LintDiagnostic {
                    severity: LintSeverity::Warning,
                    code: "FLOATING".to_string(),
                    parts: vec![(*name).clone()],
                    message: format!(
                        "part '{name}' is floating {height:.4}m above floor (y={:.2}) with no support contact",
                        config.floor_y
                    ),
                });
            }
        }

        Self { edges, diagnostics }
    }

    /// Returns true if zero craftsmanship warnings or errors were detected.
    pub fn is_clean(&self) -> bool {
        self.diagnostics.is_empty()
    }

    /// Formats the craftsmanship lint report.
    /// Emits **zero bytes / zero tokens** (`""`) when the scene is clean.
    pub fn format_lint_report(&self) -> String {
        if self.diagnostics.is_empty() {
            return String::new();
        }
        self.diagnostics
            .iter()
            .map(|d| format!("[{}] {}", d.code, d.message))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Classifies the signed separation/penetration between two world-space AABBs.
fn classify_aabb_pair(
    a: (Vec3, Vec3),
    b: (Vec3, Vec3),
    config: ContactLintConfig,
) -> ContactRelation {
    let sep_x = (a.0.x - b.1.x).max(b.0.x - a.1.x);
    let sep_y = (a.0.y - b.1.y).max(b.0.y - a.1.y);
    let sep_z = (a.0.z - b.1.z).max(b.0.z - a.1.z);

    let max_sep = sep_x.max(sep_y).max(sep_z);
    if max_sep < -config.contact_epsilon {
        // Strictly overlapping on all three axes; minimum overlap axis is penetration depth.
        let penetration = (-sep_x).min(-sep_y).min(-sep_z);
        return ContactRelation::Intersecting {
            penetration_depth: penetration,
        };
    }

    // Euclidean distance between AABBs when separated (0.0 when touching/overlapping).
    let dx = sep_x.max(0.0);
    let dy = sep_y.max(0.0);
    let dz = sep_z.max(0.0);
    let gap = (dx * dx + dy * dy + dz * dz).sqrt();

    if gap <= config.contact_epsilon {
        ContactRelation::Contact { gap }
    } else if gap <= config.near_gap_threshold {
        ContactRelation::NearGap { gap }
    } else {
        ContactRelation::Disjoint { gap }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_cube;

    #[test]
    fn cow_checkpoint_rollback_shares_untouched_meshes_o1() {
        let mut scene = PolySceneCow::new();
        let base_mesh = Arc::new(primitive_cube(2.0));
        let prop_mesh = Arc::new(primitive_cube(1.0));

        scene.insert_part(
            "floor",
            Arc::clone(&base_mesh),
            PartTransform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        scene.insert_part(
            "crate",
            Arc::clone(&prop_mesh),
            PartTransform::from_translation(Vec3::new(0.0, 2.5, 0.0)),
        );

        let rev_cp = scene.checkpoint("before_edit");
        let floor_ptr_before = Arc::clone(&scene.get_part("floor").unwrap().mesh);

        // Mutate only "crate" -> "floor" must remain pointer-identical (true O(1) CoW).
        scene
            .mutate_part_mesh("crate", |m| {
                for p in &mut m.positions {
                    p.y += 5.0;
                }
            })
            .expect("mutate crate");

        let floor_ptr_after = Arc::clone(&scene.get_part("floor").unwrap().mesh);
        assert!(
            Arc::ptr_eq(&floor_ptr_before, &floor_ptr_after),
            "untouched part mesh must share the exact same Arc allocation"
        );
        assert!(scene.get_part("crate").unwrap().world_aabb.0.y > 6.0);

        // Rollback restores "crate" to its pre-edit geometry and revision.
        let restored_rev = scene.rollback("before_edit").expect("rollback");
        assert_eq!(restored_rev, rev_cp);
        assert!((scene.get_part("crate").unwrap().world_aabb.0.y - 2.0).abs() < 1e-4);
    }

    #[test]
    fn hierarchical_groups_link_parents_and_members() {
        let mut scene = PolySceneCow::new();
        let cube = Arc::new(primitive_cube(1.0));
        scene.insert_part("bench_a", Arc::clone(&cube), PartTransform::default());
        scene.insert_part("bench_b", cube, PartTransform::default());

        scene
            .create_group("city/plaza/seating", &["bench_a", "bench_b"], Vec3::ZERO)
            .expect("create group");

        assert!(scene.get_group("city").is_some());
        assert!(scene.get_group("city/plaza").is_some());
        assert_eq!(scene.child_groups("city"), vec!["city/plaza".to_string()]);
        assert_eq!(
            scene.child_groups("city/plaza"),
            vec!["city/plaza/seating".to_string()]
        );
        assert_eq!(
            scene.get_part("bench_a").unwrap().group.as_deref(),
            Some("city/plaza/seating")
        );
    }

    #[test]
    fn contact_graph_clean_stack_emits_zero_tokens_and_flags_floating_or_overlap() {
        let mut scene = PolySceneCow::new();
        let cube = Arc::new(primitive_cube(2.0)); // local Y in [-1, 1]

        // Bottom box resting flush on y=0 (world Y in [0, 2])
        scene.insert_part(
            "pedestal",
            Arc::clone(&cube),
            PartTransform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        // Top box resting flush on pedestal (world Y in [2, 4])
        scene.insert_part(
            "statue",
            Arc::clone(&cube),
            PartTransform::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        );

        let clean_graph = scene.contact_graph(ContactLintConfig::default());
        assert!(clean_graph.is_clean(), "flush grounded stack must be clean");
        assert_eq!(
            clean_graph.format_lint_report(),
            "",
            "clean lint report must emit zero bytes / zero tokens"
        );

        // Add a floating box at y in [5, 7]
        scene.insert_part(
            "drone_prop",
            Arc::clone(&cube),
            PartTransform::from_translation(Vec3::new(10.0, 6.0, 0.0)),
        );
        let float_graph = scene.contact_graph(ContactLintConfig::default());
        assert!(!float_graph.is_clean());
        assert!(float_graph.diagnostics.iter().any(|d| d.code == "FLOATING"));
        assert!(float_graph.format_lint_report().contains("[FLOATING]"));

        // Add an overlapping box intersecting pedestal by 0.5m
        scene.insert_part(
            "clipping_wall",
            cube,
            PartTransform::from_translation(Vec3::new(1.5, 1.0, 0.0)),
        );
        let overlap_graph = scene.contact_graph(ContactLintConfig::default());
        assert!(
            overlap_graph
                .diagnostics
                .iter()
                .any(|d| d.code == "OVERLAP")
        );
    }

    #[test]
    fn observe_delta_reports_only_incremental_changes() {
        let mut scene = PolySceneCow::new();
        let cube = Arc::new(primitive_cube(1.0));

        scene.insert_part("a", Arc::clone(&cube), PartTransform::default());
        scene.insert_part("b", Arc::clone(&cube), PartTransform::default());

        let d1 = scene.observe_delta();
        assert_eq!(d1.created.len(), 2);
        assert!(d1.modified.is_empty());
        assert!(d1.deleted.is_empty());
        assert!(d1.to_compact_string().contains("+ a"));

        // Second observation without changes must be empty (0 tokens).
        let d2 = scene.observe_delta();
        assert!(d2.is_empty());
        assert_eq!(d2.to_compact_string(), "");

        // Modify "a" and delete "b"
        scene
            .set_part_transform("a", PartTransform::from_translation(Vec3::Y))
            .expect("move a");
        scene.remove_part("b").expect("remove b");

        let d3 = scene.observe_delta();
        assert!(d3.created.is_empty());
        assert_eq!(d3.modified.len(), 1);
        assert_eq!(d3.modified[0].name, "a");
        assert_eq!(d3.deleted, vec!["b".to_string()]);
        let compact = d3.to_compact_string();
        assert!(compact.contains("~ a"));
        assert!(compact.contains("- b"));
    }
}
