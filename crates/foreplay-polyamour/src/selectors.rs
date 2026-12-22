//! Clean-Room Y-Up Semantic Face & Edge Selectors (`foreplay-polyamour::selectors`).
//!
//! Replaces fragile raw integer face/edge indices with deterministic, Y-up geometric
//! predicates so AI agents and procedural scripts can select and tag `grind_edge`,
//! `walkable_nav`, `collision_convex`, and UV/material seams reliably across edits.
//!
//! Licensed under `MPL-2.0` (100% clean-room Rust implementation).

use crate::mesh::PolyMesh;
use crate::selection_raycast::canonical_edge;
use crate::semantic_tags::{
    PolyamourSemanticAttributes, TAG_COLLISION_CONVEX, TAG_GRIND_EDGE, TAG_WALKABLE_NAV,
};
use bevy_math::Vec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};

/// Cosine of 45 degrees (`1 / sqrt(2)`), used as the default threshold for
/// classifying Y-up horizontal (`Top` / `Bottom`) vs. vertical surfaces and edges.
pub const HORIZONTAL_NORMAL_DOT: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Maximum `|normal.y|` for a face to be considered `Vertical` (~20 degrees from horizontal normal).
pub const VERTICAL_FACE_MAX_NY: f32 = 0.35;

/// Maximum `|dir.y|` for an edge to be considered horizontal (~14.5 degrees slope).
pub const HORIZONTAL_EDGE_MAX_DY: f32 = 0.25;

/// Minimum `|dir.y|` for an edge to be considered `Vertical` (45 degrees or steeper).
pub const VERTICAL_EDGE_MIN_DY: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Cosine threshold below which two adjacent face normals are considered non-coplanar
/// (used to filter out flat interior mesh subdivisions from grindable edges).
const COPLANAR_NORMAL_DOT: f32 = 0.98;

/// UV discontinuity epsilon used to detect UV seams across shared edges.
const UV_SEAM_EPSILON_SQ: f32 = 1e-6;

mod vec3_serde {
    use super::*;

    pub fn serialize<S: Serializer>(v: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec3, D::Error> {
        let arr = <[f32; 3]>::deserialize(deserializer)?;
        Ok(Vec3::from_array(arr))
    }
}

/// Y-up semantic selector for polygon faces on a [`PolyMesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FaceSelector {
    /// Upward-facing faces (`normal.y >= FRAC_1_SQRT_2`).
    Top,
    /// Downward-facing faces (`normal.y <= -FRAC_1_SQRT_2`).
    Bottom,
    /// Side/wall faces whose normal is nearly perpendicular to +Y (`|normal.y| < 0.35`).
    Vertical,
    /// Horizontal faces pointing either up or down (`|normal.y| >= FRAC_1_SQRT_2`).
    Horizontal,
    /// Faces whose unit normal satisfies `normal.dot(dir.normalize()) >= min_dot`.
    Facing {
        #[serde(with = "vec3_serde")]
        dir: Vec3,
        min_dot: f32,
    },
    /// Faces whose centroid Y coordinate falls within `[min, max]` (inclusive).
    WithinY { min: f32, max: f32 },
    /// Matches every face in the mesh.
    All,
    /// Boolean intersection of two selectors.
    And(Box<FaceSelector>, Box<FaceSelector>),
    /// Boolean union of two selectors.
    Or(Box<FaceSelector>, Box<FaceSelector>),
    /// Boolean negation of a selector.
    Not(Box<FaceSelector>),
}

impl FaceSelector {
    /// Evaluates whether face `face_idx` satisfies this selector.
    pub fn matches_face(&self, mesh: &PolyMesh, face_idx: usize) -> bool {
        let Some(face) = mesh.faces.get(face_idx) else {
            return false;
        };
        match self {
            Self::Top => mesh.compute_face_normal(face).y >= HORIZONTAL_NORMAL_DOT,
            Self::Bottom => mesh.compute_face_normal(face).y <= -HORIZONTAL_NORMAL_DOT,
            Self::Vertical => mesh.compute_face_normal(face).y.abs() < VERTICAL_FACE_MAX_NY,
            Self::Horizontal => mesh.compute_face_normal(face).y.abs() >= HORIZONTAL_NORMAL_DOT,
            Self::Facing { dir, min_dot } => {
                let unit_dir = dir.normalize_or_zero();
                if unit_dir == Vec3::ZERO {
                    return false;
                }
                mesh.compute_face_normal(face).dot(unit_dir) >= *min_dot
            }
            Self::WithinY { min, max } => {
                let cy = mesh.compute_face_center(face).y;
                cy >= *min && cy <= *max
            }
            Self::All => true,
            Self::And(a, b) => a.matches_face(mesh, face_idx) && b.matches_face(mesh, face_idx),
            Self::Or(a, b) => a.matches_face(mesh, face_idx) || b.matches_face(mesh, face_idx),
            Self::Not(inner) => !inner.matches_face(mesh, face_idx),
        }
    }

    /// Evaluates this selector over all faces in `mesh`, returning sorted `u32` face indices.
    pub fn select(&self, mesh: &PolyMesh) -> Vec<u32> {
        (0..mesh.faces.len())
            .filter(|&idx| self.matches_face(mesh, idx))
            .map(|idx| idx as u32)
            .collect()
    }
}

/// Y-up semantic selector for canonical edges (`[min_v, max_v]`) on a [`PolyMesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EdgeSelector {
    /// Rim edges bordering a `Top` face and either a non-`Top` face or an open mesh boundary.
    TopRim,
    /// Rim edges bordering a `Bottom` face and either a non-`Bottom` face or an open mesh boundary.
    BottomRim,
    /// Edges aligned predominantly with the Y axis (`|dir.y| >= FRAC_1_SQRT_2`).
    Vertical,
    /// UV seam, material-slot seam, or open boundary edge.
    Seam,
    /// Exposed horizontal edges (`|dir.y| <= 0.25`) with midpoint `y >= min_y`, suitable for
    /// skate/parkour `grind_edge` splines (excludes flat coplanar interior subdivision edges).
    GrindableHorizontal { min_y: f32 },
}

/// Incident face metadata for a canonical edge during evaluation.
struct EdgeIncidence {
    /// Face indices incident to this edge.
    faces: Vec<usize>,
    /// Whether the edge also appears in `mesh.loose_edges`.
    is_loose: bool,
}

impl EdgeSelector {
    /// Evaluates this selector over `mesh`, returning sorted, deduplicated canonical edges.
    pub fn select(&self, mesh: &PolyMesh) -> Vec<[u32; 2]> {
        let incidence = build_edge_incidence(mesh);
        let face_normals: Vec<Vec3> = mesh
            .faces
            .iter()
            .map(|f| mesh.compute_face_normal(f))
            .collect();

        let mut selected = BTreeSet::new();

        for (&edge, info) in &incidence {
            let Some(p0) = mesh.positions.get(edge[0] as usize).copied() else {
                continue;
            };
            let Some(p1) = mesh.positions.get(edge[1] as usize).copied() else {
                continue;
            };
            let delta = p1 - p0;
            let len_sq = delta.length_squared();
            if len_sq <= 1e-10 {
                continue;
            }
            let dir = delta / len_sq.sqrt();

            let matched = match self {
                Self::TopRim => is_cap_rim(info, &face_normals, true),
                Self::BottomRim => is_cap_rim(info, &face_normals, false),
                Self::Vertical => dir.y.abs() >= VERTICAL_EDGE_MIN_DY,
                Self::Seam => is_seam_edge(mesh, edge, info),
                Self::GrindableHorizontal { min_y } => {
                    let mid_y = 0.5 * (p0.y + p1.y);
                    dir.y.abs() <= HORIZONTAL_EDGE_MAX_DY
                        && mid_y >= *min_y
                        && is_exposed_edge(info, &face_normals)
                }
            };

            if matched {
                selected.insert(edge);
            }
        }

        selected.into_iter().collect()
    }
}

/// Builds a deterministic map from canonical edge `[min, max]` to its incident faces.
fn build_edge_incidence(mesh: &PolyMesh) -> BTreeMap<[u32; 2], EdgeIncidence> {
    let mut map: BTreeMap<[u32; 2], EdgeIncidence> = BTreeMap::new();

    for (face_idx, face) in mesh.faces.iter().enumerate() {
        let n = face.verts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let a = face.verts[i];
            let b = face.verts[(i + 1) % n];
            if a == b {
                continue;
            }
            let key = canonical_edge(a, b);
            let entry = map.entry(key).or_insert_with(|| EdgeIncidence {
                faces: Vec::new(),
                is_loose: false,
            });
            if !entry.faces.contains(&face_idx) {
                entry.faces.push(face_idx);
            }
        }
    }

    for &[a, b] in &mesh.loose_edges {
        if a == b {
            continue;
        }
        let key = canonical_edge(a, b);
        let entry = map.entry(key).or_insert_with(|| EdgeIncidence {
            faces: Vec::new(),
            is_loose: false,
        });
        entry.is_loose = true;
    }

    map
}

/// Returns true if an edge borders a `Top` (`is_top == true`) or `Bottom` (`is_top == false`)
/// face and either a non-cap face or an open boundary.
fn is_cap_rim(info: &EdgeIncidence, face_normals: &[Vec3], is_top: bool) -> bool {
    if info.faces.is_empty() {
        return false;
    }
    let mut has_cap = false;
    let mut has_non_cap = false;

    for &fi in &info.faces {
        let ny = face_normals[fi].y;
        let is_cap_face = if is_top {
            ny >= HORIZONTAL_NORMAL_DOT
        } else {
            ny <= -HORIZONTAL_NORMAL_DOT
        };
        if is_cap_face {
            has_cap = true;
        } else {
            has_non_cap = true;
        }
    }

    has_cap && (has_non_cap || info.faces.len() == 1)
}

/// Returns true if an edge is an open boundary, a material-slot boundary, or a UV seam.
fn is_seam_edge(mesh: &PolyMesh, edge: [u32; 2], info: &EdgeIncidence) -> bool {
    if info.faces.len() == 1 {
        return true;
    }
    if info.faces.len() < 2 {
        return false;
    }

    let first_face = &mesh.faces[info.faces[0]];
    let first_mat = first_face.material_slot;
    let first_uv0 = face_vertex_uv(first_face, edge[0]);
    let first_uv1 = face_vertex_uv(first_face, edge[1]);

    for &fi in &info.faces[1..] {
        let other = &mesh.faces[fi];
        if other.material_slot != first_mat {
            return true;
        }
        if let (Some(u0), Some(v0)) = (first_uv0, face_vertex_uv(other, edge[0])) {
            let dx = u0[0] - v0[0];
            let dy = u0[1] - v0[1];
            if dx * dx + dy * dy > UV_SEAM_EPSILON_SQ {
                return true;
            }
        }
        if let (Some(u1), Some(v1)) = (first_uv1, face_vertex_uv(other, edge[1])) {
            let dx = u1[0] - v1[0];
            let dy = u1[1] - v1[1];
            if dx * dx + dy * dy > UV_SEAM_EPSILON_SQ {
                return true;
            }
        }
    }

    false
}

/// Extracts the UV coordinate for `vert_idx` inside `face`, if present.
fn face_vertex_uv(face: &crate::mesh::PolyFace, vert_idx: u32) -> Option<[f32; 2]> {
    face.verts
        .iter()
        .position(|&v| v == vert_idx)
        .and_then(|pos| face.uvs.get(pos).copied())
}

/// Returns true if an edge is geometrically exposed (loose, boundary, or non-coplanar crease).
fn is_exposed_edge(info: &EdgeIncidence, face_normals: &[Vec3]) -> bool {
    if info.is_loose || info.faces.len() <= 1 {
        return true;
    }
    let n0 = face_normals[info.faces[0]];
    for &fi in &info.faces[1..] {
        if n0.dot(face_normals[fi]) < COPLANAR_NORMAL_DOT {
            return true;
        }
    }
    false
}

/// Applies `tag` to every face matched by `selector`, returning the number of tagged faces.
pub fn tag_faces_by_selector(
    mesh: &PolyMesh,
    attrs: &mut PolyamourSemanticAttributes,
    selector: &FaceSelector,
    tag: &str,
) -> usize {
    let faces = selector.select(mesh);
    let count = faces.len();
    for f in faces {
        attrs.tag_face(f, tag);
    }
    count
}

/// Applies `tag` to every edge matched by `selector`, returning the number of tagged edges.
pub fn tag_edges_by_selector(
    mesh: &PolyMesh,
    attrs: &mut PolyamourSemanticAttributes,
    selector: &EdgeSelector,
    tag: &str,
) -> usize {
    let edges = selector.select(mesh);
    let count = edges.len();
    for e in edges {
        attrs.tag_edge(e, tag);
    }
    count
}

/// Summary of automatic semantic tags applied to a level-design mesh.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoTagReport {
    pub walkable_faces: usize,
    pub convex_faces: usize,
    pub grind_edges: usize,
}

/// Automatically tags a level-design mesh without any integer indices:
/// - `walkable_nav` on [`FaceSelector::Top`]
/// - `collision_convex` on [`FaceSelector::All`]
/// - `grind_edge` on [`EdgeSelector::GrindableHorizontal { min_y: grind_min_y }`]
pub fn auto_tag_level_geometry(
    mesh: &PolyMesh,
    attrs: &mut PolyamourSemanticAttributes,
    grind_min_y: f32,
) -> AutoTagReport {
    let walkable_faces = tag_faces_by_selector(mesh, attrs, &FaceSelector::Top, TAG_WALKABLE_NAV);
    let convex_faces = tag_faces_by_selector(mesh, attrs, &FaceSelector::All, TAG_COLLISION_CONVEX);
    let grind_edges = tag_edges_by_selector(
        mesh,
        attrs,
        &EdgeSelector::GrindableHorizontal { min_y: grind_min_y },
        TAG_GRIND_EDGE,
    );
    AutoTagReport {
        walkable_faces,
        convex_faces,
        grind_edges,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{primitive_cube, primitive_grid, primitive_quarterpipe};
    use crate::semantic_tags::compile_polyamour_game_bundle;

    #[test]
    fn face_selectors_classify_y_up_cube_faces() {
        let cube = primitive_cube(2.0); // centered at origin, Y in [-1, 1]

        let top = FaceSelector::Top.select(&cube);
        let bottom = FaceSelector::Bottom.select(&cube);
        let vertical = FaceSelector::Vertical.select(&cube);
        let horizontal = FaceSelector::Horizontal.select(&cube);

        assert_eq!(top.len(), 1, "cube has exactly 1 top (+Y) face");
        assert_eq!(bottom.len(), 1, "cube has exactly 1 bottom (-Y) face");
        assert_eq!(vertical.len(), 4, "cube has exactly 4 vertical side faces");
        assert_eq!(
            horizontal.len(),
            2,
            "cube has 2 horizontal faces (top + bottom)"
        );

        let facing_pos_z = FaceSelector::Facing {
            dir: Vec3::Z,
            min_dot: 0.9,
        }
        .select(&cube);
        assert_eq!(facing_pos_z.len(), 1);

        let upper_half = FaceSelector::WithinY { min: 0.5, max: 1.5 }.select(&cube);
        assert_eq!(upper_half, top);

        // Combinators: Horizontal AND NOT Bottom == Top
        let top_via_comb = FaceSelector::And(
            Box::new(FaceSelector::Horizontal),
            Box::new(FaceSelector::Not(Box::new(FaceSelector::Bottom))),
        )
        .select(&cube);
        assert_eq!(top_via_comb, top);
    }

    #[test]
    fn edge_selectors_classify_rims_verticals_and_grindables() {
        let cube = primitive_cube(2.0); // Y in [-1, 1]

        let top_rim = EdgeSelector::TopRim.select(&cube);
        let bottom_rim = EdgeSelector::BottomRim.select(&cube);
        let vertical = EdgeSelector::Vertical.select(&cube);
        let grindable = EdgeSelector::GrindableHorizontal { min_y: 0.5 }.select(&cube);

        assert_eq!(top_rim.len(), 4, "cube top rim has 4 edges");
        assert_eq!(bottom_rim.len(), 4, "cube bottom rim has 4 edges");
        assert_eq!(vertical.len(), 4, "cube has 4 vertical edges");
        assert_eq!(
            grindable, top_rim,
            "grindable horizontal edges above y=0.5 match top rim"
        );

        // Flat interior grid edges must NOT be marked as grindable (only the perimeter rim).
        let grid = primitive_grid(4.0, 4.0, 2, 2); // 4 quads, 4 interior edges, 8 perimeter edges
        let grid_grind = EdgeSelector::GrindableHorizontal { min_y: -0.1 }.select(&grid);
        assert_eq!(
            grid_grind.len(),
            8,
            "2x2 grid has 8 exposed boundary edges and 4 coplanar interior edges"
        );
    }

    #[test]
    fn edge_selector_seam_detects_uv_and_material_discontinuities() {
        // Two coplanar quads sharing edge [1, 2] with continuous UVs and same material -> not a seam.
        let mut mesh = PolyMesh::new();
        let v0 = mesh.add_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.add_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.add_vertex(Vec3::new(1.0, 0.0, 1.0));
        let v3 = mesh.add_vertex(Vec3::new(0.0, 0.0, 1.0));
        let v4 = mesh.add_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.add_vertex(Vec3::new(2.0, 0.0, 1.0));

        mesh.add_face(
            vec![v0, v1, v2, v3],
            vec![[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
            false,
            0,
        );
        mesh.add_face(
            vec![v1, v4, v5, v2],
            vec![[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
            false,
            0,
        );

        let seams_clean = EdgeSelector::Seam.select(&mesh);
        let shared = canonical_edge(v1, v2);
        assert!(
            !seams_clean.contains(&shared),
            "continuous UV & material shared edge must not be a seam"
        );
        assert_eq!(
            seams_clean.len(),
            6,
            "only the 6 open boundary edges are seams"
        );

        // Break material slot on face 1 -> shared edge becomes a seam.
        mesh.faces[1].material_slot = 1;
        let seams_mat = EdgeSelector::Seam.select(&mesh);
        assert!(seams_mat.contains(&shared));

        // Restore material slot but break UV on face 1 -> shared edge is still a UV seam.
        mesh.faces[1].material_slot = 0;
        mesh.faces[1].uvs[0] = [0.9, 0.0];
        let seams_uv = EdgeSelector::Seam.select(&mesh);
        assert!(seams_uv.contains(&shared));
    }

    #[test]
    fn semantic_selectors_drive_game_bundle_without_integer_indices() {
        let qpipe = primitive_quarterpipe(2.0, 4.0, 6);
        let (_, max_b) = qpipe.bounding_box();
        let mut attrs = PolyamourSemanticAttributes::new();

        let report = auto_tag_level_geometry(&qpipe, &mut attrs, max_b.y - 0.05);
        assert!(report.convex_faces == qpipe.faces.len());
        assert!(
            report.grind_edges > 0,
            "quarterpipe coping should produce grind_edge tags"
        );

        let bundle = compile_polyamour_game_bundle(&qpipe, &attrs);
        assert!(
            !bundle.grind_rail_splines.is_empty(),
            "tagged grind edges must compile into grind rail splines"
        );
        assert!(!bundle.convex_hull_points.is_empty());
    }
}
