//! Real-Time Procedural Mesh Plane Slicing & Watertight Capping (`foreplay-polyamour::mesh_slicer`).
//!
//! Clean-room `MPL-2.0` blade-mode solid slicer inspired by Unreal's `UKismetProceduralMeshLibrary::SliceProceduralMesh`
//! (`SliceMeshShootMatrixSlowB` / `BP_Slice_SM` / `BP_blade`) with exact half-edge cut-loop extraction,
//! bridge-merged hole support, planar-projected UV cap triangulation, semantic cap tagging, and
//! rigid-body separation impulses:
//! - [`SlicePlane`]: Arbitrary 3D cutting plane (`origin`, `normal`) with right-handed planar basis.
//! - [`SliceOptions`]: Configurable capping, `cap_material_slot`, `cap_material_tag`, weld epsilon,
//!   and opposing/tangential separation impulses.
//! - [`slice_polymesh_by_plane`]: Splits every straddling polygon, partitions into `(above, below)`,
//!   welds cut-plane boundary vertices, caps both cut cross-sections with outward-wound triangulated
//!   faces so closed solids stay watertight 2-manifolds, and emits separation impulses + cut loops.

use crate::mesh::{HalfEdgeMesh, PolyFace, PolyMesh};
use crate::semantic_tags::PolyamourSemanticAttributes;
use bevy_math::Vec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};

const PLANE_EPS: f32 = 1e-5;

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

/// Cutting plane in local or world mesh space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlicePlane {
    /// Any point lying on the cutting plane.
    #[serde(with = "vec3_serde")]
    pub origin: Vec3,
    /// Plane normal pointing toward the `above` half-space.
    #[serde(with = "vec3_serde")]
    pub normal: Vec3,
}

impl Default for SlicePlane {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            normal: Vec3::Y,
        }
    }
}

impl SlicePlane {
    /// Construct a `SlicePlane`, normalizing `normal` (falling back to `+Y` if degenerate).
    #[must_use]
    pub fn new(origin: Vec3, normal: Vec3) -> Self {
        let n = normal.normalize_or_zero();
        Self {
            origin,
            normal: if n.length_squared() > 1e-6 {
                n
            } else {
                Vec3::Y
            },
        }
    }

    /// Return the unit plane normal (guaranteed non-zero, defaults to `+Y`).
    #[must_use]
    pub fn unit_normal(&self) -> Vec3 {
        let n = self.normal.normalize_or_zero();
        if n.length_squared() > 1e-6 {
            n
        } else {
            Vec3::Y
        }
    }

    /// Signed distance of `point` along [`Self::unit_normal`].
    #[must_use]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        self.unit_normal().dot(point - self.origin)
    }

    /// Build a right-handed orthonormal basis `(u_axis, v_axis, normal)` where `u_axis × v_axis == normal`.
    #[must_use]
    pub fn plane_basis(&self) -> (Vec3, Vec3, Vec3) {
        let n = self.unit_normal();
        let ref_up = if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let u = ref_up.cross(n).normalize_or_zero();
        let v = n.cross(u).normalize_or_zero();
        (u, v, n)
    }
}

/// Configuration parameters for [`slice_polymesh_by_plane`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SliceOptions {
    /// Whether to generate planar-projected triangulated cap faces on cut cross-sections.
    pub cap_cross_section: bool,
    /// Material slot index assigned to newly generated cap faces.
    pub cap_material_slot: u16,
    /// Semantic face tag applied to generated cap faces in [`SliceResult::above_semantic_tags`]
    /// and [`SliceResult::below_semantic_tags`].
    pub cap_material_tag: String,
    /// World-to-UV scale factor for planar projection onto the cut cross-section.
    pub cap_uv_scale: f32,
    /// Distance threshold for welding coincident cut-plane boundary vertices.
    pub weld_epsilon: f32,
    /// Separation impulse magnitude applied along `±plane.unit_normal()`.
    pub separation_impulse_strength: f32,
    /// Optional tangential blade swipe impulse added onto the separation impulses.
    #[serde(with = "vec3_serde")]
    pub blade_tangent_impulse: Vec3,
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self {
            cap_cross_section: true,
            cap_material_slot: 1,
            cap_material_tag: "slice_cap".to_string(),
            cap_uv_scale: 0.5,
            weld_epsilon: 1e-4,
            separation_impulse_strength: 5.0,
            blade_tangent_impulse: Vec3::ZERO,
        }
    }
}

impl SliceOptions {
    /// Construct options with a custom `cap_material_tag` and `cap_material_slot`.
    #[must_use]
    pub fn with_cap_tag(mut self, tag: impl Into<String>, slot: u16) -> Self {
        self.cap_material_tag = tag.into();
        self.cap_material_slot = slot;
        self
    }
}

/// Output produced by [`slice_polymesh_by_plane`].
#[derive(Clone, Debug, PartialEq)]
pub struct SliceResult {
    /// Mesh portion lying on the `+normal` side of the plane, or the unsplit mesh if completely above/coplanar.
    pub above: Option<PolyMesh>,
    /// Mesh portion lying on the `-normal` side of the plane, or the unsplit mesh if completely below.
    pub below: Option<PolyMesh>,
    /// Semantic face tags for `above` (each cap triangle tagged with `cap_material_tag`).
    pub above_semantic_tags: PolyamourSemanticAttributes,
    /// Semantic face tags for `below` (each cap triangle tagged with `cap_material_tag`).
    pub below_semantic_tags: PolyamourSemanticAttributes,
    /// Material tag applied to cap faces.
    pub cap_material_tag: String,
    /// Material slot applied to cap faces.
    pub cap_material_slot: u16,
    /// Number of cap triangles generated on the `above` half.
    pub above_cap_triangles: usize,
    /// Number of cap triangles generated on the `below` half.
    pub below_cap_triangles: usize,
    /// Linear separation impulse vector recommended for the `above` rigid body.
    pub above_separation_impulse: Vec3,
    /// Linear separation impulse vector recommended for the `below` rigid body.
    pub below_separation_impulse: Vec3,
    /// Signed fraction of total volume belonging to `above` (`0.0..=1.0`).
    pub above_volume_ratio: f32,
    /// Signed fraction of total volume belonging to `below` (`0.0..=1.0`).
    pub below_volume_ratio: f32,
    /// Closed 3D boundary loops extracted along the cut plane.
    pub cut_loops: Vec<Vec<Vec3>>,
}

impl SliceResult {
    /// Returns `true` when the mesh was cleanly split into two non-empty halves.
    #[must_use]
    pub fn is_sliced(&self) -> bool {
        self.above.is_some() && self.below.is_some()
    }

    /// Collapse the result into `(primary_mesh, optional_other_half)`.
    ///
    /// When the plane does not bisect the mesh (coplanar or completely on one side),
    /// returns `(original_or_surviving_mesh, None)`.
    #[must_use]
    pub fn into_pair(self) -> (PolyMesh, Option<PolyMesh>) {
        match (self.above, self.below) {
            (Some(a), Some(b)) => (a, Some(b)),
            (Some(a), None) => (a, None),
            (None, Some(b)) => (b, None),
            (None, None) => (PolyMesh::new(), None),
        }
    }
}

/// Slice a [`PolyMesh`] by an arbitrary 3D [`SlicePlane`], welding cut-loop vertices and capping
/// both cross-sections with outward-wound triangulated cap faces tagged with `options.cap_material_tag`.
#[must_use]
pub fn slice_polymesh_by_plane(
    mesh: &PolyMesh,
    plane: SlicePlane,
    options: &SliceOptions,
) -> SliceResult {
    let n = plane.unit_normal();
    let (u_axis, v_axis, _) = plane.plane_basis();

    if mesh.positions.is_empty() || mesh.faces.is_empty() {
        return SliceResult {
            above: Some(mesh.clone()),
            below: None,
            above_semantic_tags: PolyamourSemanticAttributes::new(),
            below_semantic_tags: PolyamourSemanticAttributes::new(),
            cap_material_tag: options.cap_material_tag.clone(),
            cap_material_slot: options.cap_material_slot,
            above_cap_triangles: 0,
            below_cap_triangles: 0,
            above_separation_impulse: Vec3::ZERO,
            below_separation_impulse: Vec3::ZERO,
            above_volume_ratio: 1.0,
            below_volume_ratio: 0.0,
            cut_loops: Vec::new(),
        };
    }

    let dists: Vec<f32> = mesh
        .positions
        .iter()
        .map(|&p| n.dot(p - plane.origin))
        .collect();

    let has_above = dists.iter().any(|&d| d > PLANE_EPS);
    let has_below = dists.iter().any(|&d| d < -PLANE_EPS);

    // Non-intersecting or completely coplanar plane -> 1 mesh + None.
    if !has_above || !has_below {
        let (above, below, ratio_a, ratio_b) = if has_below && !has_above {
            (None, Some(mesh.clone()), 0.0, 1.0)
        } else {
            (Some(mesh.clone()), None, 1.0, 0.0)
        };
        return SliceResult {
            above,
            below,
            above_semantic_tags: PolyamourSemanticAttributes::new(),
            below_semantic_tags: PolyamourSemanticAttributes::new(),
            cap_material_tag: options.cap_material_tag.clone(),
            cap_material_slot: options.cap_material_slot,
            above_cap_triangles: 0,
            below_cap_triangles: 0,
            above_separation_impulse: Vec3::ZERO,
            below_separation_impulse: Vec3::ZERO,
            above_volume_ratio: ratio_a,
            below_volume_ratio: ratio_b,
            cut_loops: Vec::new(),
        };
    }

    let mut above_mesh = PolyMesh::new();
    let mut below_mesh = PolyMesh::new();
    let mut above_vert_map: Vec<Option<u32>> = vec![None; mesh.positions.len()];
    let mut below_vert_map: Vec<Option<u32>> = vec![None; mesh.positions.len()];
    // Canonical undirected original edge [min, max] -> (above_split_vert, below_split_vert)
    let mut split_cache: BTreeMap<[u32; 2], (u32, u32)> = BTreeMap::new();

    for face in &mesh.faces {
        if face.verts.len() < 3 {
            continue;
        }
        split_or_assign_face(
            mesh,
            face,
            &dists,
            n,
            &mut above_mesh,
            &mut below_mesh,
            &mut above_vert_map,
            &mut below_vert_map,
            &mut split_cache,
        );
    }

    // Partition loose edges cleanly as well.
    for &[e0, e1] in &mesh.loose_edges {
        let d0 = dists.get(e0 as usize).copied().unwrap_or(0.0);
        let d1 = dists.get(e1 as usize).copied().unwrap_or(0.0);
        if d0 >= -PLANE_EPS && d1 >= -PLANE_EPS {
            let a0 =
                get_or_insert_orig_vert(e0, &mesh.positions, &mut above_mesh, &mut above_vert_map);
            let a1 =
                get_or_insert_orig_vert(e1, &mesh.positions, &mut above_mesh, &mut above_vert_map);
            if a0 != a1 {
                above_mesh.loose_edges.push([a0, a1]);
            }
        } else if d0 <= PLANE_EPS && d1 <= PLANE_EPS {
            let b0 =
                get_or_insert_orig_vert(e0, &mesh.positions, &mut below_mesh, &mut below_vert_map);
            let b1 =
                get_or_insert_orig_vert(e1, &mesh.positions, &mut below_mesh, &mut below_vert_map);
            if b0 != b1 {
                below_mesh.loose_edges.push([b0, b1]);
            }
        } else {
            let (sa, sb) = get_or_create_split_verts(
                e0,
                e1,
                &mesh.positions,
                &dists,
                &mut above_mesh,
                &mut below_mesh,
                &mut split_cache,
            );
            if d0 > d1 {
                let a0 = get_or_insert_orig_vert(
                    e0,
                    &mesh.positions,
                    &mut above_mesh,
                    &mut above_vert_map,
                );
                let b1 = get_or_insert_orig_vert(
                    e1,
                    &mesh.positions,
                    &mut below_mesh,
                    &mut below_vert_map,
                );
                if a0 != sa {
                    above_mesh.loose_edges.push([a0, sa]);
                }
                if sb != b1 {
                    below_mesh.loose_edges.push([sb, b1]);
                }
            } else {
                let b0 = get_or_insert_orig_vert(
                    e0,
                    &mesh.positions,
                    &mut below_mesh,
                    &mut below_vert_map,
                );
                let a1 = get_or_insert_orig_vert(
                    e1,
                    &mesh.positions,
                    &mut above_mesh,
                    &mut above_vert_map,
                );
                if sb != b0 {
                    below_mesh.loose_edges.push([b0, sb]);
                }
                if sa != a1 {
                    above_mesh.loose_edges.push([sa, a1]);
                }
            }
        }
    }

    if above_mesh.faces.is_empty() || below_mesh.faces.is_empty() {
        let surviving = if !above_mesh.faces.is_empty() {
            (Some(mesh.clone()), None, 1.0, 0.0)
        } else {
            (None, Some(mesh.clone()), 0.0, 1.0)
        };
        return SliceResult {
            above: surviving.0,
            below: surviving.1,
            above_semantic_tags: PolyamourSemanticAttributes::new(),
            below_semantic_tags: PolyamourSemanticAttributes::new(),
            cap_material_tag: options.cap_material_tag.clone(),
            cap_material_slot: options.cap_material_slot,
            above_cap_triangles: 0,
            below_cap_triangles: 0,
            above_separation_impulse: Vec3::ZERO,
            below_separation_impulse: Vec3::ZERO,
            above_volume_ratio: surviving.2,
            below_volume_ratio: surviving.3,
            cut_loops: Vec::new(),
        };
    }

    // Weld vertices sitting on the cut plane within `weld_epsilon` so boundary loops close cleanly.
    let weld_eps = options.weld_epsilon.max(1e-5);
    let plane_tol = (weld_eps * 2.0).max(1e-4);
    weld_cut_plane_vertices(&mut above_mesh, &plane, plane_tol, weld_eps);
    weld_cut_plane_vertices(&mut below_mesh, &plane, plane_tol, weld_eps);

    let mut above_tags = PolyamourSemanticAttributes::new();
    let mut below_tags = PolyamourSemanticAttributes::new();
    let mut above_cap_triangles = 0usize;
    let mut below_cap_triangles = 0usize;
    let mut cut_loops = Vec::new();

    if options.cap_cross_section {
        // Above cap outward normal is -n; basis (u_axis, -v_axis) satisfies u_axis × (-v_axis) == -n.
        let (above_cap_tris, loops_a) = cap_cut_boundary_loops(
            &mut above_mesh,
            &plane,
            u_axis,
            -v_axis,
            plane_tol,
            options,
            &mut above_tags,
        );
        above_cap_triangles = above_cap_tris;

        // Below cap outward normal is +n; basis (u_axis, +v_axis) satisfies u_axis × v_axis == +n.
        let (below_cap_tris, loops_b) = cap_cut_boundary_loops(
            &mut below_mesh,
            &plane,
            u_axis,
            v_axis,
            plane_tol,
            options,
            &mut below_tags,
        );
        below_cap_triangles = below_cap_tris;

        cut_loops = if !loops_a.is_empty() {
            loops_a
        } else {
            loops_b
        };
    }

    let vol_a = compute_signed_volume(&above_mesh).abs();
    let vol_b = compute_signed_volume(&below_mesh).abs();
    let total_vol = vol_a + vol_b;
    let (above_volume_ratio, below_volume_ratio) = if total_vol > 1e-6 {
        (vol_a / total_vol, vol_b / total_vol)
    } else {
        (0.5, 0.5)
    };

    let above_separation_impulse =
        n * options.separation_impulse_strength + options.blade_tangent_impulse;
    let below_separation_impulse =
        -n * options.separation_impulse_strength - options.blade_tangent_impulse * 0.25;

    SliceResult {
        above: Some(above_mesh),
        below: Some(below_mesh),
        above_semantic_tags: above_tags,
        below_semantic_tags: below_tags,
        cap_material_tag: options.cap_material_tag.clone(),
        cap_material_slot: options.cap_material_slot,
        above_cap_triangles,
        below_cap_triangles,
        above_separation_impulse,
        below_separation_impulse,
        above_volume_ratio,
        below_volume_ratio,
        cut_loops,
    }
}

/// Computes the signed enclosed volume of a closed [`PolyMesh`] via the divergence theorem.
#[must_use]
pub fn compute_signed_volume(mesh: &PolyMesh) -> f32 {
    let tri = mesh.triangulate();
    let mut sum = 0.0_f64;
    for chunk in tri.indices.chunks_exact(3) {
        let p0 = tri.positions[chunk[0] as usize].as_dvec3();
        let p1 = tri.positions[chunk[1] as usize].as_dvec3();
        let p2 = tri.positions[chunk[2] as usize].as_dvec3();
        sum += p0.dot(p1.cross(p2));
    }
    (sum / 6.0) as f32
}

/// Returns `true` when `mesh` has at least one face, is 2-manifold, and has zero open boundary edges.
#[must_use]
pub fn is_watertight_manifold(mesh: &PolyMesh) -> bool {
    if mesh.faces.is_empty() {
        return false;
    }
    let he = HalfEdgeMesh::from_polymesh(mesh);
    he.is_manifold() && he.boundary_edges().is_empty()
}

fn get_or_insert_orig_vert(
    orig_idx: u32,
    orig_positions: &[Vec3],
    target_mesh: &mut PolyMesh,
    map: &mut [Option<u32>],
) -> u32 {
    if let Some(existing) = map[orig_idx as usize] {
        return existing;
    }
    let pos = orig_positions[orig_idx as usize];
    let new_idx = target_mesh.add_vertex(pos);
    map[orig_idx as usize] = Some(new_idx);
    new_idx
}

fn get_or_create_split_verts(
    v0: u32,
    v1: u32,
    orig_positions: &[Vec3],
    dists: &[f32],
    above_mesh: &mut PolyMesh,
    below_mesh: &mut PolyMesh,
    split_cache: &mut BTreeMap<[u32; 2], (u32, u32)>,
) -> (u32, u32) {
    let (lo, hi) = if v0 < v1 { (v0, v1) } else { (v1, v0) };
    let key = [lo, hi];
    if let Some(&cached) = split_cache.get(&key) {
        return cached;
    }

    let p_lo = orig_positions[lo as usize];
    let p_hi = orig_positions[hi as usize];
    let d_lo = dists[lo as usize];
    let d_hi = dists[hi as usize];

    let denom = d_hi - d_lo;
    let t = if denom.abs() > 1e-8 {
        (-d_lo / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let pos_hit = p_lo.lerp(p_hi, t);

    let above_idx = above_mesh.add_vertex(pos_hit);
    let below_idx = below_mesh.add_vertex(pos_hit);
    split_cache.insert(key, (above_idx, below_idx));
    (above_idx, below_idx)
}

#[allow(clippy::too_many_arguments)]
fn split_or_assign_face(
    orig_mesh: &PolyMesh,
    face: &PolyFace,
    dists: &[f32],
    plane_normal: Vec3,
    above_mesh: &mut PolyMesh,
    below_mesh: &mut PolyMesh,
    above_vert_map: &mut [Option<u32>],
    below_vert_map: &mut [Option<u32>],
    split_cache: &mut BTreeMap<[u32; 2], (u32, u32)>,
) {
    let k = face.verts.len();
    let mut above_cnt = 0usize;
    let mut below_cnt = 0usize;
    for &v in &face.verts {
        let d = dists[v as usize];
        if d > PLANE_EPS {
            above_cnt += 1;
        } else if d < -PLANE_EPS {
            below_cnt += 1;
        }
    }

    // Coplanar face on a straddling solid: assign according to outward face normal alignment.
    if above_cnt == 0 && below_cnt == 0 {
        let face_n = orig_mesh.compute_face_normal(face);
        if face_n.dot(plane_normal) < 0.0 {
            copy_face_to_half(face, &orig_mesh.positions, above_mesh, above_vert_map);
        } else {
            copy_face_to_half(face, &orig_mesh.positions, below_mesh, below_vert_map);
        }
        return;
    }

    if below_cnt == 0 {
        copy_face_to_half(face, &orig_mesh.positions, above_mesh, above_vert_map);
        return;
    }

    if above_cnt == 0 {
        copy_face_to_half(face, &orig_mesh.positions, below_mesh, below_vert_map);
        return;
    }

    // Face straddles the plane! Check if it crosses the plane more than twice (concave n-gon).
    let sign_runs = count_strict_side_runs(&face.verts, dists);
    if k >= 4 && sign_runs > 2 {
        // Decompose concave straddling n-gon into triangles first, then split each sub-triangle.
        let face_normal = orig_mesh.compute_face_normal(face);
        let tris = triangulate_ngon_indices(&face.verts, &orig_mesh.positions, face_normal);
        for [i0, i1, i2] in tris {
            let sub_face = PolyFace {
                verts: vec![face.verts[i0], face.verts[i1], face.verts[i2]],
                uvs: vec![
                    face.uvs.get(i0).copied().unwrap_or([0.0, 0.0]),
                    face.uvs.get(i1).copied().unwrap_or([0.0, 0.0]),
                    face.uvs.get(i2).copied().unwrap_or([0.0, 0.0]),
                ],
                smooth: face.smooth,
                material_slot: face.material_slot,
            };
            split_single_convex_or_tri_face(
                &sub_face,
                &orig_mesh.positions,
                dists,
                plane_normal,
                above_mesh,
                below_mesh,
                above_vert_map,
                below_vert_map,
                split_cache,
            );
        }
    } else {
        split_single_convex_or_tri_face(
            face,
            &orig_mesh.positions,
            dists,
            plane_normal,
            above_mesh,
            below_mesh,
            above_vert_map,
            below_vert_map,
            split_cache,
        );
    }
}

fn count_strict_side_runs(verts: &[u32], dists: &[f32]) -> usize {
    let mut last_sign: i8 = 0;
    let mut first_sign: i8 = 0;
    let mut transitions = 0usize;
    for &v in verts {
        let d = dists[v as usize];
        let s = if d > PLANE_EPS {
            1
        } else if d < -PLANE_EPS {
            -1
        } else {
            0
        };
        if s != 0 {
            if first_sign == 0 {
                first_sign = s;
            }
            if last_sign != 0 && s != last_sign {
                transitions += 1;
            }
            last_sign = s;
        }
    }
    if first_sign != 0 && last_sign != 0 && first_sign != last_sign {
        transitions += 1;
    }
    transitions
}

fn copy_face_to_half(
    face: &PolyFace,
    orig_positions: &[Vec3],
    target_mesh: &mut PolyMesh,
    vert_map: &mut [Option<u32>],
) {
    let verts: Vec<u32> = face
        .verts
        .iter()
        .map(|&v| get_or_insert_orig_vert(v, orig_positions, target_mesh, vert_map))
        .collect();
    target_mesh.add_face(verts, face.uvs.clone(), face.smooth, face.material_slot);
}

#[allow(clippy::too_many_arguments)]
fn split_single_convex_or_tri_face(
    face: &PolyFace,
    orig_positions: &[Vec3],
    dists: &[f32],
    plane_normal: Vec3,
    above_mesh: &mut PolyMesh,
    below_mesh: &mut PolyMesh,
    above_vert_map: &mut [Option<u32>],
    below_vert_map: &mut [Option<u32>],
    split_cache: &mut BTreeMap<[u32; 2], (u32, u32)>,
) {
    let k = face.verts.len();
    let mut above_verts: Vec<u32> = Vec::with_capacity(k + 1);
    let mut above_uvs: Vec<[f32; 2]> = Vec::with_capacity(k + 1);
    let mut below_verts: Vec<u32> = Vec::with_capacity(k + 1);
    let mut below_uvs: Vec<[f32; 2]> = Vec::with_capacity(k + 1);

    let mut strict_a = 0usize;
    let mut strict_b = 0usize;
    for &v in &face.verts {
        if dists[v as usize] > PLANE_EPS {
            strict_a += 1;
        } else if dists[v as usize] < -PLANE_EPS {
            strict_b += 1;
        }
    }
    if strict_a == 0 && strict_b == 0 {
        let mut norm = Vec3::ZERO;
        for i in 0..k {
            let p0 = orig_positions[face.verts[i] as usize];
            let p1 = orig_positions[face.verts[(i + 1) % k] as usize];
            norm.x += (p0.y - p1.y) * (p0.z + p1.z);
            norm.y += (p0.z - p1.z) * (p0.x + p1.x);
            norm.z += (p0.x - p1.x) * (p0.y + p1.y);
        }
        if norm.dot(plane_normal) < 0.0 {
            copy_face_to_half(face, orig_positions, above_mesh, above_vert_map);
        } else {
            copy_face_to_half(face, orig_positions, below_mesh, below_vert_map);
        }
        return;
    }
    if strict_b == 0 {
        copy_face_to_half(face, orig_positions, above_mesh, above_vert_map);
        return;
    }
    if strict_a == 0 {
        copy_face_to_half(face, orig_positions, below_mesh, below_vert_map);
        return;
    }

    for i in 0..k {
        let next_i = (i + 1) % k;
        let vi = face.verts[i];
        let vj = face.verts[next_i];
        let uvi = face.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let uvj = face.uvs.get(next_i).copied().unwrap_or([0.0, 0.0]);
        let di = dists[vi as usize];
        let dj = dists[vj as usize];

        if di >= -PLANE_EPS {
            let av = get_or_insert_orig_vert(vi, orig_positions, above_mesh, above_vert_map);
            push_dedup_vert(&mut above_verts, &mut above_uvs, av, uvi);
        }
        if di <= PLANE_EPS {
            let bv = get_or_insert_orig_vert(vi, orig_positions, below_mesh, below_vert_map);
            push_dedup_vert(&mut below_verts, &mut below_uvs, bv, uvi);
        }

        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let denom = dj - di;
            let t_face = if denom.abs() > 1e-8 {
                (-di / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let uv_hit = [
                uvi[0] + (uvj[0] - uvi[0]) * t_face,
                uvi[1] + (uvj[1] - uvi[1]) * t_face,
            ];
            let (sa, sb) = get_or_create_split_verts(
                vi,
                vj,
                orig_positions,
                dists,
                above_mesh,
                below_mesh,
                split_cache,
            );
            push_dedup_vert(&mut above_verts, &mut above_uvs, sa, uv_hit);
            push_dedup_vert(&mut below_verts, &mut below_uvs, sb, uv_hit);
        }
    }

    cleanup_wraparound(&mut above_verts, &mut above_uvs);
    cleanup_wraparound(&mut below_verts, &mut below_uvs);

    if above_verts.len() >= 3 {
        above_mesh.add_face(above_verts, above_uvs, face.smooth, face.material_slot);
    }
    if below_verts.len() >= 3 {
        below_mesh.add_face(below_verts, below_uvs, face.smooth, face.material_slot);
    }
}

fn push_dedup_vert(verts: &mut Vec<u32>, uvs: &mut Vec<[f32; 2]>, v: u32, uv: [f32; 2]) {
    if verts.last().copied() != Some(v) {
        verts.push(v);
        uvs.push(uv);
    }
}

fn cleanup_wraparound(verts: &mut Vec<u32>, uvs: &mut Vec<[f32; 2]>) {
    if verts.len() > 1 && verts.first() == verts.last() {
        verts.pop();
        uvs.pop();
    }
}

/// Welds vertices lying within `plane_tol` of `plane` if they are within `weld_eps` of one another.
fn weld_cut_plane_vertices(mesh: &mut PolyMesh, plane: &SlicePlane, plane_tol: f32, weld_eps: f32) {
    if mesh.positions.is_empty() {
        return;
    }
    let weld_sq = weld_eps * weld_eps;
    let on_plane: Vec<bool> = mesh
        .positions
        .iter()
        .map(|&p| plane.signed_distance(p).abs() <= plane_tol)
        .collect();

    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    let mut new_positions: Vec<Vec3> = Vec::with_capacity(mesh.positions.len());
    let mut new_on_plane: Vec<bool> = Vec::with_capacity(mesh.positions.len());

    for (idx, &pos) in mesh.positions.iter().enumerate() {
        if on_plane[idx] {
            let mut found = None;
            for (new_idx, &existing) in new_positions.iter().enumerate() {
                if new_on_plane[new_idx] && pos.distance_squared(existing) <= weld_sq {
                    found = Some(new_idx as u32);
                    break;
                }
            }
            if let Some(target) = found {
                remap.push(target);
            } else {
                let new_idx = new_positions.len() as u32;
                new_positions.push(pos);
                new_on_plane.push(true);
                remap.push(new_idx);
            }
        } else {
            let new_idx = new_positions.len() as u32;
            new_positions.push(pos);
            new_on_plane.push(false);
            remap.push(new_idx);
        }
    }

    mesh.positions = new_positions;

    for face in &mut mesh.faces {
        let mut rv = Vec::with_capacity(face.verts.len());
        let mut ruv = Vec::with_capacity(face.uvs.len());
        for (i, &v) in face.verts.iter().enumerate() {
            let mapped = remap[v as usize];
            let uv = face.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            push_dedup_vert(&mut rv, &mut ruv, mapped, uv);
        }
        cleanup_wraparound(&mut rv, &mut ruv);
        face.verts = rv;
        face.uvs = ruv;
    }
    mesh.faces.retain(|f| f.verts.len() >= 3);

    for edge in &mut mesh.loose_edges {
        edge[0] = remap[edge[0] as usize];
        edge[1] = remap[edge[1] as usize];
    }
    mesh.loose_edges.retain(|e| e[0] != e[1]);
}

/// Extracts all open boundary edges lying on `plane`, chains closed loops, merges enclosed holes,
/// and adds planar-projected triangulated cap faces with outward winding (`u_cap × v_cap`).
fn cap_cut_boundary_loops(
    mesh: &mut PolyMesh,
    plane: &SlicePlane,
    u_cap: Vec3,
    v_cap: Vec3,
    plane_tol: f32,
    options: &SliceOptions,
    semantic_tags: &mut PolyamourSemanticAttributes,
) -> (usize, Vec<Vec<Vec3>>) {
    let mut directed_edges: BTreeSet<[u32; 2]> = BTreeSet::new();
    for face in &mesh.faces {
        let n = face.verts.len();
        for i in 0..n {
            let a = face.verts[i];
            let b = face.verts[(i + 1) % n];
            if a != b {
                directed_edges.insert([a, b]);
            }
        }
    }

    let on_plane: Vec<bool> = mesh
        .positions
        .iter()
        .map(|&p| plane.signed_distance(p).abs() <= plane_tol)
        .collect();

    // Missing twin edges [b, a] where [a, b] exists on the cut plane and [b, a] is absent.
    let mut cap_adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut remaining_edges: BTreeSet<[u32; 2]> = BTreeSet::new();
    for &[a, b] in &directed_edges {
        if on_plane[a as usize] && on_plane[b as usize] && !directed_edges.contains(&[b, a]) {
            cap_adj.entry(b).or_default().push(a);
            remaining_edges.insert([b, a]);
        }
    }

    if remaining_edges.is_empty() {
        return (0, Vec::new());
    }

    let project_2d = |v: u32| -> [f32; 2] {
        let rel = mesh.positions[v as usize] - plane.origin;
        [rel.dot(u_cap), rel.dot(v_cap)]
    };

    // Chain closed loops deterministically.
    let mut raw_loops: Vec<Vec<u32>> = Vec::new();
    while let Some(&first_edge) = remaining_edges.iter().next() {
        remaining_edges.remove(&first_edge);
        let start = first_edge[0];
        let mut loop_verts = vec![start];
        let mut prev = start;
        let mut curr = first_edge[1];
        let mut closed = false;

        let max_steps = directed_edges.len() + 4;
        for _ in 0..max_steps {
            if curr == start {
                closed = true;
                break;
            }
            loop_verts.push(curr);

            let candidates = cap_adj
                .get(&curr)
                .map(|v| {
                    v.iter()
                        .copied()
                        .filter(|&nxt| remaining_edges.contains(&[curr, nxt]))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();

            let Some(next) = pick_next_loop_vertex(prev, curr, &candidates, &project_2d) else {
                break;
            };
            remaining_edges.remove(&[curr, next]);
            prev = curr;
            curr = next;
        }

        if closed && loop_verts.len() >= 3 {
            raw_loops.push(loop_verts);
        }
    }

    if raw_loops.is_empty() {
        return (0, Vec::new());
    }

    let cut_loops_3d: Vec<Vec<Vec3>> = raw_loops
        .iter()
        .map(|lp| lp.iter().map(|&v| mesh.positions[v as usize]).collect())
        .collect();

    // Separate outer CCW loops (signed area > 0) from inner CW hole loops (signed area < 0).
    let mut outer_loops: Vec<(Vec<u32>, f32)> = Vec::new();
    let mut hole_loops: Vec<Vec<u32>> = Vec::new();

    for lp in raw_loops {
        let pts: Vec<[f32; 2]> = lp.iter().map(|&v| project_2d(v)).collect();
        let area = signed_area_2d(&pts);
        if area >= 0.0 {
            outer_loops.push((lp, area));
        } else {
            hole_loops.push(lp);
        }
    }

    // Sort outer loops ascending by area so each hole binds to its tightest enclosing outer polygon.
    outer_loops.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut outer_with_holes: Vec<(Vec<u32>, Vec<Vec<u32>>)> = outer_loops
        .into_iter()
        .map(|(lp, _)| (lp, Vec::new()))
        .collect();

    for hole in hole_loops {
        let test_pt = project_2d(hole[0]);
        let mut assigned = false;
        for (outer, attached_holes) in &mut outer_with_holes {
            let outer_2d: Vec<[f32; 2]> = outer.iter().map(|&v| project_2d(v)).collect();
            if point_in_polygon_2d(test_pt, &outer_2d) {
                attached_holes.push(hole.clone());
                assigned = true;
                break;
            }
        }
        if !assigned {
            // If degenerate winding flipped an isolated loop, treat it reversed as an outer loop.
            let mut flipped = hole;
            flipped.reverse();
            outer_with_holes.push((flipped, Vec::new()));
        }
    }

    let mut pending_cap_faces: Vec<(Vec<u32>, Vec<[f32; 2]>)> = Vec::new();
    let uv_scale = options.cap_uv_scale;
    for (outer, holes) in outer_with_holes {
        let merged = merge_holes_into_outer(outer, holes, &project_2d);
        let pts_2d: Vec<[f32; 2]> = merged.iter().map(|&v| project_2d(v)).collect();
        let tris = ear_clip_2d(&pts_2d);

        for [i0, i1, i2] in tris {
            let v0 = merged[i0];
            let v1 = merged[i1];
            let v2 = merged[i2];
            if v0 == v1 || v1 == v2 || v2 == v0 {
                continue;
            }
            let p0 = project_2d(v0);
            let p1 = project_2d(v1);
            let p2 = project_2d(v2);
            let uvs = vec![
                [p0[0] * uv_scale + 0.5, p0[1] * uv_scale + 0.5],
                [p1[0] * uv_scale + 0.5, p1[1] * uv_scale + 0.5],
                [p2[0] * uv_scale + 0.5, p2[1] * uv_scale + 0.5],
            ];
            pending_cap_faces.push((vec![v0, v1, v2], uvs));
        }
    }

    let total_cap_tris = pending_cap_faces.len();
    for (verts, uvs) in pending_cap_faces {
        let face_idx = mesh.add_face(verts, uvs, false, options.cap_material_slot);
        if !options.cap_material_tag.is_empty() {
            semantic_tags.tag_face(face_idx as u32, &options.cap_material_tag);
        }
    }

    (total_cap_tris, cut_loops_3d)
}

fn pick_next_loop_vertex(
    prev: u32,
    curr: u32,
    candidates: &[u32],
    project_2d: &impl Fn(u32) -> [f32; 2],
) -> Option<u32> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    let p_prev = project_2d(prev);
    let p_curr = project_2d(curr);
    let back = [p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]];
    let back_angle = back[1].atan2(back[0]);

    let mut best_v = candidates[0];
    let mut best_delta = f32::INFINITY;
    for &cand in candidates {
        let p_cand = project_2d(cand);
        let fwd = [p_cand[0] - p_curr[0], p_cand[1] - p_curr[1]];
        let fwd_angle = fwd[1].atan2(fwd[0]);
        let mut delta = fwd_angle - back_angle;
        while delta <= 0.0 {
            delta += std::f32::consts::TAU;
        }
        if delta < best_delta {
            best_delta = delta;
            best_v = cand;
        }
    }
    Some(best_v)
}

fn signed_area_2d(pts: &[[f32; 2]]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f32;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
    }
    0.5 * sum
}

fn point_in_polygon_2d(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let a = poly[i];
        let b = poly[j];
        let cond_y = (a[1] > p[1]) != (b[1] > p[1]);
        if cond_y {
            let x_int = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Bridges CW hole loops into a CCW outer loop using Eberly's mutually-visible vertex heuristic.
fn merge_holes_into_outer(
    mut outer: Vec<u32>,
    mut holes: Vec<Vec<u32>>,
    project_2d: &impl Fn(u32) -> [f32; 2],
) -> Vec<u32> {
    if holes.is_empty() {
        return outer;
    }

    // Sort holes descending by rightmost X so inner bridges never intersect earlier holes.
    holes.sort_by(|h_a, h_b| {
        let max_a = h_a
            .iter()
            .map(|&v| project_2d(v)[0])
            .fold(f32::NEG_INFINITY, f32::max);
        let max_b = h_b
            .iter()
            .map(|&v| project_2d(v)[0])
            .fold(f32::NEG_INFINITY, f32::max);
        max_b.total_cmp(&max_a)
    });

    for hole in holes {
        if hole.is_empty() {
            continue;
        }
        // Rightmost vertex M in hole.
        let (m_idx_in_hole, m_pt) = hole
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, project_2d(v)))
            .max_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .unwrap();

        // Cast +X ray from M to find closest intersection with outer boundary.
        let n = outer.len();
        let mut best_x = f32::INFINITY;
        let mut best_edge_idx = 0usize;
        for i in 0..n {
            let j = (i + 1) % n;
            let a = project_2d(outer[i]);
            let b = project_2d(outer[j]);
            if (a[1] <= m_pt[1] && b[1] > m_pt[1]) || (b[1] <= m_pt[1] && a[1] > m_pt[1]) {
                let t = (m_pt[1] - a[1]) / (b[1] - a[1]);
                let ix = a[0] + t * (b[0] - a[0]);
                if ix >= m_pt[0] - 1e-6 && ix < best_x {
                    best_x = ix;
                    best_edge_idx = i;
                }
            }
        }

        let candidate_a = best_edge_idx;
        let candidate_b = (best_edge_idx + 1) % n;
        let pa = project_2d(outer[candidate_a]);
        let pb = project_2d(outer[candidate_b]);
        let mut p_idx = if pa[0] >= pb[0] {
            candidate_a
        } else {
            candidate_b
        };
        let p_pt = project_2d(outer[p_idx]);

        // Check if any reflex outer vertex inside triangle (M, I, P) blocks visibility; pick minimum angle.
        let ray_hit = [best_x, m_pt[1]];
        let mut best_angle = f32::INFINITY;
        let mut best_dist_sq = f32::INFINITY;
        for (i, &ov) in outer.iter().enumerate() {
            if i == p_idx {
                continue;
            }
            let q = project_2d(ov);
            if q[0] >= m_pt[0] - 1e-6 && point_in_triangle_2d_inclusive(q, m_pt, ray_hit, p_pt) {
                let dx = q[0] - m_pt[0];
                let dy = (q[1] - m_pt[1]).abs();
                let ang = dy.atan2(dx.max(1e-6));
                let d2 = dx * dx + dy * dy;
                if ang < best_angle - 1e-6
                    || ((ang - best_angle).abs() <= 1e-6 && d2 < best_dist_sq)
                {
                    best_angle = ang;
                    best_dist_sq = d2;
                    p_idx = i;
                }
            }
        }

        // Splice hole at p_idx: ... -> outer[p_idx] -> hole[m..len] -> hole[0..m] -> hole[m] -> outer[p_idx] -> ...
        let mut spliced = Vec::with_capacity(outer.len() + hole.len() + 2);
        spliced.extend_from_slice(&outer[..=p_idx]);
        for offset in 0..=hole.len() {
            spliced.push(hole[(m_idx_in_hole + offset) % hole.len()]);
        }
        spliced.push(outer[p_idx]);
        spliced.extend_from_slice(&outer[(p_idx + 1)..]);
        outer = spliced;
    }

    outer
}

/// Robust 2D ear-clipping triangulation for CCW planar loops (preserving all boundary vertices).
fn ear_clip_2d(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }

    let is_ccw = signed_area_2d(pts) >= 0.0;
    let mut remaining: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let max_iters = n * n + 4;
    let mut iters = 0usize;

    while remaining.len() > 3 && iters < max_iters {
        iters += 1;
        let m = remaining.len();
        let mut clipped = false;

        // Pass 1: strictly convex ear with no interior vertices.
        // Pass 2: allow collinear/near-zero-area ears only if no strict ear exists.
        for allow_collinear in [false, true] {
            for i in 0..m {
                let prev = remaining[(i + m - 1) % m];
                let curr = remaining[i];
                let next = remaining[(i + 1) % m];

                let a = pts[prev];
                let b = pts[curr];
                let c = pts[next];
                let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

                let convex = if is_ccw {
                    if allow_collinear {
                        cross >= -1e-7
                    } else {
                        cross > 1e-7
                    }
                } else if allow_collinear {
                    cross <= 1e-7
                } else {
                    cross < -1e-7
                };
                if !convex {
                    continue;
                }

                let mut any_inside = false;
                if cross.abs() > 1e-8 {
                    for &test_idx in &remaining {
                        if test_idx == prev || test_idx == curr || test_idx == next {
                            continue;
                        }
                        let pt = pts[test_idx];
                        // Bridge duplicate vertices share coordinates with a/b/c; skip exact coincidences.
                        if (pt[0] - a[0]).abs() < 1e-6 && (pt[1] - a[1]).abs() < 1e-6
                            || (pt[0] - b[0]).abs() < 1e-6 && (pt[1] - b[1]).abs() < 1e-6
                            || (pt[0] - c[0]).abs() < 1e-6 && (pt[1] - c[1]).abs() < 1e-6
                        {
                            continue;
                        }
                        if point_in_triangle_2d_inclusive(pt, a, b, c) {
                            any_inside = true;
                            break;
                        }
                    }
                }

                if !any_inside {
                    tris.push(if is_ccw {
                        [prev, curr, next]
                    } else {
                        [prev, next, curr]
                    });
                    remaining.remove(i);
                    clipped = true;
                    break;
                }
            }
            if clipped {
                break;
            }
        }

        if !clipped {
            break;
        }
    }

    if remaining.len() >= 3 {
        for i in 1..(remaining.len() - 1) {
            tris.push(if is_ccw {
                [remaining[0], remaining[i], remaining[i + 1]]
            } else {
                [remaining[0], remaining[i + 1], remaining[i]]
            });
        }
    }

    tris
}

fn triangulate_ngon_indices(verts: &[u32], positions: &[Vec3], normal: Vec3) -> Vec<[usize; 3]> {
    let up = if normal.y.abs() > 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let u = up.cross(normal).normalize_or_zero();
    let v = normal.cross(u).normalize_or_zero();
    let pts_2d: Vec<[f32; 2]> = verts
        .iter()
        .map(|&vi| {
            let p = positions.get(vi as usize).copied().unwrap_or(Vec3::ZERO);
            [p.dot(u), p.dot(v)]
        })
        .collect();
    ear_clip_2d(&pts_2d)
}

fn point_in_triangle_2d_inclusive(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let cross = |p1: [f32; 2], p2: [f32; 2], p3: [f32; 2]| {
        (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    };
    let d1 = cross(p, a, b);
    let d2 = cross(p, b, c);
    let d3 = cross(p, c, a);
    let has_neg = d1 < -1e-6 || d2 < -1e-6 || d3 < -1e-6;
    let has_pos = d1 > 1e-6 || d2 > 1e-6 || d3 > 1e-6;
    !(has_neg && has_pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{
        primitive_cube, primitive_cylinder, primitive_plane, primitive_quarterpipe,
    };

    /// Builds a watertight concave L-shaped solid (2m wide, 2m tall, 2m deep, notched corner).
    fn make_watertight_concave_l_block() -> PolyMesh {
        let mut m = PolyMesh::new();
        // Profile in XY plane (CCW when viewed from +Z):
        // 0:(0,0), 1:(2,0), 2:(2,1), 3:(1,1), 4:(1,2), 5:(0,2)
        let profile = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        // Front (+Z = 1) vertices 0..6, Back (-Z = -1) vertices 6..12
        for &[x, y] in &profile {
            m.add_vertex(Vec3::new(x, y, 1.0));
        }
        for &[x, y] in &profile {
            m.add_vertex(Vec3::new(x, y, -1.0));
        }
        // Front concave n-gon (+Z)
        m.add_face((0..6).collect(), vec![[0.0, 0.0]; 6], false, 0);
        // Back concave n-gon (-Z)
        m.add_face((6..12).rev().collect(), vec![[0.0, 0.0]; 6], false, 0);
        // 6 side quads
        for i in 0..6u32 {
            let next = (i + 1) % 6;
            m.add_face(
                vec![i, 6 + i, 6 + next, next],
                vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                false,
                0,
            );
        }
        m
    }

    /// Builds a watertight hollow square tube (annular cross-section when sliced at Y = 0).
    fn make_watertight_hollow_tube() -> PolyMesh {
        let mut m = PolyMesh::new();
        // Outer [-2, 2] x [-2, 2] in XZ, Inner [-1, 1] x [-1, 1] in XZ, Y in [-1, 1]
        let outer = [[-2.0, 2.0], [2.0, 2.0], [2.0, -2.0], [-2.0, -2.0]];
        let inner = [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]];
        // Top (+Y = 1): 0..4 outer, 4..8 inner
        for &[x, z] in &outer {
            m.add_vertex(Vec3::new(x, 1.0, z));
        }
        for &[x, z] in &inner {
            m.add_vertex(Vec3::new(x, 1.0, z));
        }
        // Bottom (-Y = -1): 8..12 outer, 12..16 inner
        for &[x, z] in &outer {
            m.add_vertex(Vec3::new(x, -1.0, z));
        }
        for &[x, z] in &inner {
            m.add_vertex(Vec3::new(x, -1.0, z));
        }
        for i in 0..4u32 {
            let next = (i + 1) % 4;
            // Outer wall (outward)
            m.add_face(
                vec![8 + i, 8 + next, next, i],
                vec![[0.0, 0.0]; 4],
                false,
                0,
            );
            // Inner wall (inward toward hole center)
            m.add_face(
                vec![4 + i, 4 + next, 12 + next, 12 + i],
                vec![[0.0, 0.0]; 4],
                false,
                0,
            );
            // Top ring quad (+Y)
            m.add_face(
                vec![i, next, 4 + next, 4 + i],
                vec![[0.0, 0.0]; 4],
                false,
                0,
            );
            // Bottom ring quad (-Y)
            m.add_face(
                vec![12 + i, 12 + next, 8 + next, 8 + i],
                vec![[0.0, 0.0]; 4],
                false,
                0,
            );
        }
        m
    }

    #[test]
    fn cube_sliced_diagonally_produces_two_watertight_capped_halves() {
        let cube = primitive_cube(2.0); // [-1, 1]^3, volume = 8.0
        let orig_vol = compute_signed_volume(&cube);
        assert!((orig_vol - 8.0).abs() < 1e-4);

        // Diagonal plane passing through vertices (1,-1,±1) and (-1,1,±1)
        let plane = SlicePlane::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.0));
        let opts = SliceOptions::default().with_cap_tag("blade_cut_cap", 2);
        let res = slice_polymesh_by_plane(&cube, plane, &opts);

        assert!(res.is_sliced());
        let above = res.above.as_ref().expect("above mesh");
        let below = res.below.as_ref().expect("below mesh");

        assert!(
            is_watertight_manifold(above),
            "above half must be watertight manifold"
        );
        assert!(
            is_watertight_manifold(below),
            "below half must be watertight manifold"
        );
        assert!(res.above_cap_triangles >= 2);
        assert!(res.below_cap_triangles >= 2);

        // Volumes must sum to original cube volume (8.0)
        let vol_a = compute_signed_volume(above);
        let vol_b = compute_signed_volume(below);
        assert!(
            (vol_a - 4.0).abs() < 1e-3,
            "expected above volume 4.0, got {vol_a}"
        );
        assert!(
            (vol_b - 4.0).abs() < 1e-3,
            "expected below volume 4.0, got {vol_b}"
        );
        assert!((vol_a + vol_b - orig_vol).abs() < 1e-3);

        // Combined AABB must cover original cube bounds [-1, 1]^3
        let (amin, amax) = above.bounding_box();
        let (bmin, bmax) = below.bounding_box();
        let union_min = amin.min(bmin);
        let union_max = amax.max(bmax);
        let (omin, omax) = cube.bounding_box();
        assert!((union_min - omin).length() < 1e-4);
        assert!((union_max - omax).length() < 1e-4);

        // Verify cap face normals point outward (-n for above, +n for below) and carry cap tag
        let unit_n = plane.unit_normal();
        let above_cap_faces = res.above_semantic_tags.get_faces_with_tag("blade_cut_cap");
        assert_eq!(above_cap_faces.len(), res.above_cap_triangles);
        for f_idx in above_cap_faces {
            let f = &above.faces[f_idx as usize];
            assert_eq!(f.material_slot, 2);
            let fn_out = above.compute_face_normal(f);
            assert!(
                (fn_out - (-unit_n)).length() < 1e-3,
                "above cap normal {fn_out:?} must equal -n {:?}",
                -unit_n
            );
        }

        let below_cap_faces = res.below_semantic_tags.get_faces_with_tag("blade_cut_cap");
        assert_eq!(below_cap_faces.len(), res.below_cap_triangles);
        for f_idx in below_cap_faces {
            let f = &below.faces[f_idx as usize];
            assert_eq!(f.material_slot, 2);
            let fn_out = below.compute_face_normal(f);
            assert!(
                (fn_out - unit_n).length() < 1e-3,
                "below cap normal {fn_out:?} must equal +n {:?}",
                unit_n
            );
        }

        // Separation impulses point in opposite directions along plane normal
        assert!(res.above_separation_impulse.dot(unit_n) > 0.0);
        assert!(res.below_separation_impulse.dot(unit_n) < 0.0);
    }

    #[test]
    fn cube_sliced_through_three_axes_hexagon_cap_watertight() {
        let cube = primitive_cube(2.0);
        // Plane x + y + z = 0.2 (asymmetric corner diagonal producing hexagonal cross-section)
        let plane = SlicePlane::new(Vec3::new(0.2, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
        let res = slice_polymesh_by_plane(&cube, plane, &SliceOptions::default());

        assert!(res.is_sliced());
        let above = res.above.as_ref().unwrap();
        let below = res.below.as_ref().unwrap();
        assert!(is_watertight_manifold(above));
        assert!(is_watertight_manifold(below));

        let total_vol = compute_signed_volume(above) + compute_signed_volume(below);
        assert!((total_vol - 8.0).abs() < 1e-3);
        assert_eq!(res.cut_loops.len(), 1);
        assert_eq!(res.cut_loops[0].len(), 6);
    }

    #[test]
    fn coplanar_and_non_intersecting_planes_return_one_mesh_and_none() {
        let cube = primitive_cube(2.0);
        let opts = SliceOptions::default();

        // 1. Completely non-intersecting plane far above cube
        let res_miss_above = slice_polymesh_by_plane(
            &cube,
            SlicePlane::new(Vec3::new(0.0, 5.0, 0.0), Vec3::Y),
            &opts,
        );
        assert!(!res_miss_above.is_sliced());
        let (single, other) = res_miss_above.into_pair();
        assert!(other.is_none());
        assert_eq!(single.faces.len(), 6);

        // 2. Tangent plane touching cube bottom face at Y = -1
        let res_tangent = slice_polymesh_by_plane(
            &cube,
            SlicePlane::new(Vec3::new(0.0, -1.0, 0.0), Vec3::Y),
            &opts,
        );
        assert!(!res_tangent.is_sliced());
        let (single_t, other_t) = res_tangent.into_pair();
        assert!(other_t.is_none());
        assert_eq!(single_t.faces.len(), 6);

        // 3. Completely coplanar 2D plane sliced along its own plane Y = 0
        let flat_plane = primitive_plane(4.0);
        let res_coplanar =
            slice_polymesh_by_plane(&flat_plane, SlicePlane::new(Vec3::ZERO, Vec3::Y), &opts);
        assert!(!res_coplanar.is_sliced());
        let (single_c, other_c) = res_coplanar.into_pair();
        assert!(other_c.is_none());
        assert_eq!(single_c.faces.len(), 1);
    }

    #[test]
    fn cylinder_quarterpipe_and_concave_l_block_slice_remain_watertight() {
        let cyl = primitive_cylinder(1.0, 4.0, 12);
        let plane = SlicePlane::new(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.2, 1.0, 0.0));
        let res_cyl = slice_polymesh_by_plane(&cyl, plane, &SliceOptions::default());
        assert!(res_cyl.is_sliced());
        let a = res_cyl.above.as_ref().unwrap();
        let b = res_cyl.below.as_ref().unwrap();
        assert!(is_watertight_manifold(a));
        assert!(is_watertight_manifold(b));
        assert!(
            (compute_signed_volume(a) + compute_signed_volume(b) - compute_signed_volume(&cyl))
                .abs()
                < 1e-2
        );

        // Concave L-block sliced diagonally across notch (exercises concave n-gon splitting + capping)
        let l_block = make_watertight_concave_l_block();
        assert!(is_watertight_manifold(&l_block));
        let res_l = slice_polymesh_by_plane(
            &l_block,
            SlicePlane::new(Vec3::new(0.5, 0.5, 0.0), Vec3::new(1.0, 1.0, 0.0)),
            &SliceOptions::default(),
        );
        assert!(res_l.is_sliced());
        let la = res_l.above.as_ref().unwrap();
        let lb = res_l.below.as_ref().unwrap();
        assert!(
            is_watertight_manifold(la),
            "concave above half must be watertight"
        );
        assert!(
            is_watertight_manifold(lb),
            "concave below half must be watertight"
        );
        assert!(
            (compute_signed_volume(la) + compute_signed_volume(lb)
                - compute_signed_volume(&l_block))
            .abs()
                < 1e-3
        );

        // Concave quarterpipe ramp sliced horizontally
        let qpipe = primitive_quarterpipe(2.0, 3.0, 8);
        assert!(is_watertight_manifold(&qpipe));
        let res_qp = slice_polymesh_by_plane(
            &qpipe,
            SlicePlane::new(Vec3::new(0.0, 0.8, 0.0), Vec3::Y),
            &SliceOptions::default(),
        );
        assert!(res_qp.is_sliced());
        assert!(is_watertight_manifold(res_qp.above.as_ref().unwrap()));
        assert!(is_watertight_manifold(res_qp.below.as_ref().unwrap()));
    }

    #[test]
    fn hollow_tube_slice_caps_annular_cross_section_with_hole_watertight() {
        let tube = make_watertight_hollow_tube();
        assert!(is_watertight_manifold(&tube));
        let orig_vol = compute_signed_volume(&tube); // (4*4 - 2*2) * 2 = 24.0
        assert!((orig_vol - 24.0).abs() < 1e-3);

        let res = slice_polymesh_by_plane(
            &tube,
            SlicePlane::new(Vec3::new(0.0, 0.2, 0.0), Vec3::Y),
            &SliceOptions::default(),
        );
        assert!(res.is_sliced());
        let above = res.above.as_ref().unwrap();
        let below = res.below.as_ref().unwrap();
        assert!(
            is_watertight_manifold(above),
            "annular capped above half must be watertight"
        );
        assert!(
            is_watertight_manifold(below),
            "annular capped below half must be watertight"
        );

        let vol_a = compute_signed_volume(above); // (16 - 4) * 0.8 = 9.6
        let vol_b = compute_signed_volume(below); // (16 - 4) * 1.2 = 14.4
        assert!((vol_a - 9.6).abs() < 1e-2, "expected 9.6, got {vol_a}");
        assert!((vol_b - 14.4).abs() < 1e-2, "expected 14.4, got {vol_b}");
        assert!((vol_a + vol_b - orig_vol).abs() < 1e-2);
    }

    #[test]
    fn recursive_blade_mode_multi_slice_preserves_watertight_volume() {
        let cube = primitive_cube(2.0);
        let opts = SliceOptions::default();

        // First slice along X = 0
        let first = slice_polymesh_by_plane(&cube, SlicePlane::new(Vec3::ZERO, Vec3::X), &opts);
        let right_half = first.above.unwrap();
        let left_half = first.below.unwrap();

        // Second slice of right_half along Y = 0.25
        let second = slice_polymesh_by_plane(
            &right_half,
            SlicePlane::new(Vec3::new(0.0, 0.25, 0.0), Vec3::Y),
            &opts,
        );
        assert!(second.is_sliced());
        let top_right = second.above.unwrap();
        let bot_right = second.below.unwrap();

        assert!(is_watertight_manifold(&left_half));
        assert!(is_watertight_manifold(&top_right));
        assert!(is_watertight_manifold(&bot_right));

        let sum_vol = compute_signed_volume(&left_half)
            + compute_signed_volume(&top_right)
            + compute_signed_volume(&bot_right);
        assert!((sum_vol - 8.0).abs() < 1e-3);
    }
}
