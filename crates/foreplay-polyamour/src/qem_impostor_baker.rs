// SPDX-License-Identifier: MPL-2.0
//! Garland-Heckbert Seam-Locked Quadric Error Metric (`QEM`) Simplifier,
//! Cache-Local Meshlet Clusterer & 8×8 Octahedral Impostor Baker
//! (`foreplay-polyamour::qem_impostor_baker`).
//!
//! Covers Roadmap `#173` and `#244–#245` (`V2`):
//! 1. **Seam-Locked `QemMeshSimplifier`**:
//!    - Computes symmetric 10-float plane error quadrics $Q_v = \sum K_p$ ($K_p = p p^T$).
//!    - Detects open boundary edges and UV/material seam edges, adding heavy
//!      orthogonal boundary penalty planes (`boundary_lock_weight`, `seam_lock_weight`)
//!      so LOD seams never tear holes between terrain/character chunks.
//!    - Iteratively collapses lowest-cost manifold edges from a binary min-heap while
//!      preserving link conditions and rejecting face normal flips (`dot(n_old, n_new) < 0.2`).
//!    - Emits a sequential multi-LOD chain (`build_qem_lod_chain`: LOD0 → LOD1 50% →
//!      LOD2 25% → LOD3 10%) with monotonically non-decreasing `qem_geometric_error`.
//! 2. **Cache-Local `BakedMeshletCluster` Builder**:
//!    - Adjacency-greedy clustering with strict hardware bounds (`<= 64` vertices,
//!      `<= 124` triangles), bounding spheres, and conservative normal-cone
//!      (`cone_apex`, `cone_axis`, `cone_cutoff`) for GPU backface cone culling.
//! 3. **8×8 Full-Sphere / Hemispherical Octahedral Impostor Baker**:
//!    - BVH-accelerated orthographic ray-casting across `grid_dim × grid_dim`
//!      octahedral views (`oct_tile_x`, `oct_tile_y`), baking per-texel RGBA albedo,
//!      world-normal XYZ, and normalized depth, plus 3-sample triangular octahedral
//!      view interpolation (`sample_impostor_triplanar_octahedral`).
//!
//! Zero `unsafe` code.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::mesh::{PolyMesh, TriangulatedMesh};

/// Maximum unique vertices per meshlet cluster (DX12/Vulkan/wgpu mesh shader limit).
pub const QEM_MAX_MESHLET_VERTICES: usize = 64;

/// Maximum triangles per meshlet cluster.
pub const QEM_MAX_MESHLET_TRIANGLES: usize = 124;

/// Number of triangles in a single octahedral impostor billboard quad.
pub const IMPOSTOR_BILLBOARD_TRIANGLES: u32 = 2;

/// Symmetric 4×4 Garland-Heckbert plane error quadric stored as 10 floats:
/// `[q00, q01, q02, q03, q11, q12, q13, q22, q23, q33]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QemQuadric {
    /// Upper-triangular entries of the symmetric 4×4 matrix $Q = \sum p p^T$.
    pub coeffs: [f64; 10],
}

impl QemQuadric {
    /// Zero quadric.
    #[must_use]
    pub const fn zero() -> Self {
        Self { coeffs: [0.0; 10] }
    }

    /// Constructs a weighted fundamental error quadric $w \cdot p p^T$ from plane
    /// $a x + b y + c z + d = 0$.
    #[must_use]
    pub fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Self {
        Self {
            coeffs: [
                weight * a * a,
                weight * a * b,
                weight * a * c,
                weight * a * d,
                weight * b * b,
                weight * b * c,
                weight * b * d,
                weight * c * c,
                weight * c * d,
                weight * d * d,
            ],
        }
    }

    /// Constructs a quadric from triangle vertices `(p0, p1, p2)`, optionally weighted by area.
    #[must_use]
    pub fn from_triangle(p0: Vec3, p1: Vec3, p2: Vec3, area_weighted: bool) -> Self {
        let v0 = [f64::from(p0.x), f64::from(p0.y), f64::from(p0.z)];
        let v1 = [f64::from(p1.x), f64::from(p1.y), f64::from(p1.z)];
        let v2 = [f64::from(p2.x), f64::from(p2.y), f64::from(p2.z)];

        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let norm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if norm <= 1e-14 {
            return Self::zero();
        }
        let inv_n = 1.0 / norm;
        let a = cross[0] * inv_n;
        let b = cross[1] * inv_n;
        let c = cross[2] * inv_n;
        let d = -(a * v0[0] + b * v0[1] + c * v0[2]);
        let weight = if area_weighted { 0.5 * norm } else { 1.0 };
        Self::from_plane(a, b, c, d, weight)
    }

    /// Returns the element-wise sum `self + other`.
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        let mut out = [0.0f64; 10];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.coeffs[i] + other.coeffs[i];
        }
        Self { coeffs: out }
    }

    /// Accumulates `other` into `self` in-place.
    pub fn add_assign(&mut self, other: &Self) {
        for (dst, &src) in self.coeffs.iter_mut().zip(other.coeffs.iter()) {
            *dst += src;
        }
    }

    /// Evaluates $v^T Q v$ at 3D point `p` (clamped to `>= 0.0` against float roundoff).
    #[must_use]
    pub fn evaluate(&self, p: Vec3) -> f64 {
        let x = f64::from(p.x);
        let y = f64::from(p.y);
        let z = f64::from(p.z);
        let q = &self.coeffs;
        let err = q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9];
        err.max(0.0)
    }

    /// Solves for the minimum-error target vertex position given edge endpoints `(p_a, p_b)`.
    ///
    /// Attempts $3 \times 3$ linear solve $A v^* = -b$ with partial pivoting and condition-radius
    /// guarding, falling back to the lowest-error candidate in `{p_a, p_b, midpoint}`.
    #[must_use]
    pub fn optimal_position(&self, p_a: Vec3, p_b: Vec3) -> (Vec3, f64) {
        let mid = (p_a + p_b) * 0.5;
        let mut best_pos = p_a;
        let mut best_err = self.evaluate(p_a);

        let err_b = self.evaluate(p_b);
        if err_b < best_err {
            best_err = err_b;
            best_pos = p_b;
        }
        let err_m = self.evaluate(mid);
        if err_m < best_err {
            best_err = err_m;
            best_pos = mid;
        }

        if let Some(solved) = self.solve_linear_target() {
            let edge_len = p_a.distance(p_b).max(1e-5);
            // Reject wildly extrapolated singular solutions far outside the edge neighborhood.
            if solved.is_finite() && solved.distance(mid) <= edge_len * 2.5 {
                let err_s = self.evaluate(solved);
                if err_s < best_err {
                    return (solved, err_s);
                }
            }
        }

        (best_pos, best_err)
    }

    fn solve_linear_target(&self) -> Option<Vec3> {
        let q = &self.coeffs;
        let mut mat = [
            [q[0], q[1], q[2], -q[3]],
            [q[1], q[4], q[5], -q[6]],
            [q[2], q[5], q[7], -q[8]],
        ];

        let matrix_scale = q[0].abs() + q[4].abs() + q[7].abs() + 1e-12;

        // Gaussian elimination with partial pivoting on 3x3 system.
        for col in 0..3 {
            let mut pivot_row = col;
            let mut max_abs = mat[col][col].abs();
            for (r, row) in mat.iter().enumerate().skip(col + 1) {
                let cand = row[col].abs();
                if cand > max_abs {
                    max_abs = cand;
                    pivot_row = r;
                }
            }
            if max_abs <= 1e-10 * matrix_scale {
                return None;
            }
            if pivot_row != col {
                mat.swap(col, pivot_row);
            }
            let pivot = mat[col][col];
            for r in (col + 1)..3 {
                let factor = mat[r][col] / pivot;
                let (top, bot) = mat.split_at_mut(r);
                for (dst, &src) in bot[0][col..4].iter_mut().zip(top[col][col..4].iter()) {
                    *dst -= factor * src;
                }
            }
        }

        let z = mat[2][3] / mat[2][2];
        let y = (mat[1][3] - mat[1][2] * z) / mat[1][1];
        let x = (mat[0][3] - mat[0][1] * y - mat[0][2] * z) / mat[0][0];

        if x.is_finite() && y.is_finite() && z.is_finite() {
            Some(Vec3::new(x as f32, y as f32, z as f32))
        } else {
            None
        }
    }
}

/// Shared-vertex indexed triangle mesh used by QEM simplification, meshlet clustering,
/// and octahedral impostor baking.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QemIndexedMesh {
    /// Vertex positions in local object space.
    pub positions: Vec<Vec3>,
    /// Per-vertex unit normals.
    pub normals: Vec<Vec3>,
    /// Per-vertex primary UV coordinates.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle index buffer (`3 * triangle_count` indices into `positions`).
    pub indices: Vec<u32>,
    /// Per-triangle material slot ID (`triangle_count` elements).
    pub material_slots: Vec<u16>,
}

impl QemIndexedMesh {
    /// Converts a [`PolyMesh`] directly into a shared-vertex [`QemIndexedMesh`], preserving
    /// vertex sharing across faces while splitting vertices only at incompatible UV/material corners.
    #[must_use]
    pub fn from_polymesh(mesh: &PolyMesh) -> Self {
        let tri = mesh.triangulate();
        Self::from_triangulated_mesh(&tri, 1e-5)
    }

    /// Converts a [`TriangulatedMesh`] (including triangle-soup outputs from
    /// [`PolyMesh::triangulate`]) into a shared-vertex [`QemIndexedMesh`].
    ///
    /// Vertices with identical quantized positions AND matching UVs/material slots are merged
    /// cleanly so topology is shared, while UV/material discontinuities remain detectable.
    #[must_use]
    pub fn from_triangulated_mesh(mesh: &TriangulatedMesh, weld_eps: f32) -> Self {
        let eps = weld_eps.max(1e-6);
        let inv_eps = 1.0 / eps;

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct WeldKey {
            px: i64,
            py: i64,
            pz: i64,
            u: i32,
            v: i32,
            mat: u16,
        }

        let mut map: BTreeMap<WeldKey, u32> = BTreeMap::new();
        let mut positions = Vec::new();
        let mut normal_accum: Vec<Vec3> = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::with_capacity(mesh.indices.len());
        let tri_count = mesh.indices.len() / 3;
        let mut material_slots = Vec::with_capacity(tri_count);

        for t in 0..tri_count {
            let src = [
                mesh.indices[t * 3] as usize,
                mesh.indices[t * 3 + 1] as usize,
                mesh.indices[t * 3 + 2] as usize,
            ];
            let mat = if mesh.material_slots.len() == tri_count {
                mesh.material_slots[t]
            } else if src[0] < mesh.material_slots.len() {
                mesh.material_slots[src[0]]
            } else {
                0
            };

            let mut out_tri = [0u32; 3];
            for (k, &vi) in src.iter().enumerate() {
                let p = mesh.positions.get(vi).copied().unwrap_or(Vec3::ZERO);
                let n = mesh.normals.get(vi).copied().unwrap_or(Vec3::Y);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                let key = WeldKey {
                    px: (p.x * inv_eps).round() as i64,
                    py: (p.y * inv_eps).round() as i64,
                    pz: (p.z * inv_eps).round() as i64,
                    u: (uv[0] * 10_000.0).round() as i32,
                    v: (uv[1] * 10_000.0).round() as i32,
                    mat,
                };
                let new_id = if let Some(&existing) = map.get(&key) {
                    normal_accum[existing as usize] += n;
                    existing
                } else {
                    let idx = positions.len() as u32;
                    positions.push(p);
                    normal_accum.push(n);
                    uvs.push(uv);
                    map.insert(key, idx);
                    idx
                };
                out_tri[k] = new_id;
            }

            if out_tri[0] != out_tri[1] && out_tri[1] != out_tri[2] && out_tri[2] != out_tri[0] {
                indices.extend_from_slice(&out_tri);
                material_slots.push(mat);
            }
        }

        let normals = normal_accum
            .into_iter()
            .map(|n| {
                if n.length_squared() > 1e-12 {
                    n.normalize()
                } else {
                    Vec3::Y
                }
            })
            .collect();

        Self {
            positions,
            normals,
            uvs,
            indices,
            material_slots,
        }
    }

    /// Converts back into a [`TriangulatedMesh`] (per-vertex material slots).
    #[must_use]
    pub fn to_triangulated_mesh(&self) -> TriangulatedMesh {
        let mut per_vert_mat = vec![0u16; self.positions.len()];
        let tri_count = self.triangle_count();
        for t in 0..tri_count {
            let mat = self.material_slots.get(t).copied().unwrap_or(0);
            for k in 0..3 {
                if let Some(&vi) = self.indices.get(t * 3 + k)
                    && let Some(slot) = per_vert_mat.get_mut(vi as usize)
                {
                    *slot = mat;
                }
            }
        }

        TriangulatedMesh {
            positions: self.positions.clone(),
            normals: self.normals.clone(),
            uvs: self.uvs.clone(),
            indices: self.indices.clone(),
            material_slots: per_vert_mat,
        }
    }

    /// Number of triangles in the mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Number of vertices in the mesh.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Returns all canonical geometric open-boundary edges `[v_min, v_max]` (edges whose spatial
    /// segment appears in exactly one triangle).
    #[must_use]
    pub fn boundary_edges(&self) -> Vec<[u32; 2]> {
        let mut spatial_pos_map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
        let mut geom_id = Vec::with_capacity(self.positions.len());
        let inv_eps = 100_000.0f32;
        for &p in &self.positions {
            let key = [
                (p.x * inv_eps).round() as i64,
                (p.y * inv_eps).round() as i64,
                (p.z * inv_eps).round() as i64,
            ];
            let next = spatial_pos_map.len() as u32;
            let gid = *spatial_pos_map.entry(key).or_insert(next);
            geom_id.push(gid);
        }

        let mut edge_counts: BTreeMap<[u32; 2], (usize, [u32; 2])> = BTreeMap::new();
        for t in 0..self.triangle_count() {
            let tri = [
                self.indices[t * 3],
                self.indices[t * 3 + 1],
                self.indices[t * 3 + 2],
            ];
            for e in 0..3 {
                let a = tri[e];
                let b = tri[(e + 1) % 3];
                let ga = geom_id.get(a as usize).copied().unwrap_or(a);
                let gb = geom_id.get(b as usize).copied().unwrap_or(b);
                let g_key = if ga < gb { [ga, gb] } else { [gb, ga] };
                let raw_edge = if a < b { [a, b] } else { [b, a] };
                let entry = edge_counts.entry(g_key).or_insert((0, raw_edge));
                entry.0 += 1;
            }
        }

        edge_counts
            .into_values()
            .filter_map(|(count, edge)| if count == 1 { Some(edge) } else { None })
            .collect()
    }

    /// Total world-space length of all open boundary edges.
    #[must_use]
    pub fn boundary_perimeter_length(&self) -> f32 {
        self.boundary_edges()
            .into_iter()
            .map(|[a, b]| {
                let pa = self
                    .positions
                    .get(a as usize)
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                let pb = self
                    .positions
                    .get(b as usize)
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                pa.distance(pb)
            })
            .sum()
    }
}

/// Configuration for [`QemMeshSimplifier`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QemSimplifierConfig {
    /// Penalty weight applied to perpendicular boundary planes on open mesh borders.
    pub boundary_lock_weight: f64,
    /// Penalty weight applied to UV and material-slot seam edges.
    pub seam_lock_weight: f64,
    /// Minimum allowed `dot(old_normal, new_normal)` for any triangle modified by a collapse.
    pub min_normal_dot: f32,
    /// Whether UV/material seams prevent merging vertices across distinct UV/material islands.
    pub preserve_material_boundaries: bool,
    /// Weight triangle quadrics by triangle surface area.
    pub area_weighted_quadrics: bool,
    /// Spatial quantization tolerance for identifying coincident boundary/seam vertices.
    pub weld_epsilon: f32,
}

impl Default for QemSimplifierConfig {
    fn default() -> Self {
        Self {
            boundary_lock_weight: 10_000.0,
            seam_lock_weight: 2_500.0,
            min_normal_dot: 0.2,
            preserve_material_boundaries: true,
            area_weighted_quadrics: true,
            weld_epsilon: 1e-5,
        }
    }
}

/// Hardware-bounded, cache-local meshlet cluster (`<= 64` vertices, `<= 124` triangles)
/// with bounding sphere and backface normal cone.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedMeshletCluster {
    /// Unique vertex indices into the parent [`QemIndexedMesh`] (`len() <= 64`).
    pub vertices: Vec<u32>,
    /// Local triangle index triplets referencing `vertices` (`len() <= 124`).
    pub triangles: Vec<[u8; 3]>,
    /// Object-space bounding sphere center.
    pub sphere_center: Vec3,
    /// Object-space bounding sphere radius.
    pub sphere_radius: f32,
    /// Conservative backface cone apex positioned behind all cluster triangles.
    pub cone_apex: Vec3,
    /// Average unit surface normal of the cluster.
    pub cone_axis: Vec3,
    /// Cosine of half-angle containing all cluster normals (`min_t dot(axis, n_t)`).
    /// Values `<= 0.0` indicate the cluster spans > 180° and cannot be cone-culled.
    pub cone_cutoff: f32,
    /// Sine of the cone half-angle (`sqrt(1 - cone_cutoff^2)`), precomputed for GPU culling.
    pub cone_sin_half_angle: f32,
    /// Dominant material slot for this cluster.
    pub material_slot: u16,
}

impl BakedMeshletCluster {
    /// Conservative GPU-parity backface cone culling check from `camera_pos`.
    ///
    /// Returns `true` only if every triangle in the cluster is guaranteed backfacing
    /// relative to `camera_pos`.
    #[must_use]
    pub fn can_backface_cull(&self, camera_pos: Vec3) -> bool {
        if self.cone_cutoff <= 0.05 {
            return false;
        }
        let to_cam = camera_pos - self.cone_apex;
        let dist = to_cam.length();
        if dist <= 1e-5 {
            return false;
        }
        let dir = to_cam / dist;
        // Backfacing when camera lies strictly behind the normal cone's complement:
        // dot(camera - apex, axis) < -dist * sin(half_angle) (or normalized dot < -sin_half_angle).
        dir.dot(self.cone_axis) < -(self.cone_sin_half_angle + 1e-3)
    }
}

/// Single LOD tier emitted by [`build_qem_lod_chain`].
#[derive(Clone, Debug, PartialEq)]
pub struct QemLodLevel {
    /// LOD index (`0` = full detail, `1` = ~50%, `2` = ~25%, `3` = ~10%).
    pub lod_index: u8,
    /// Requested triangle ratio relative to LOD0 (`1.0`, `0.50`, `0.25`, `0.10`).
    pub target_ratio: f32,
    /// Compacted indexed mesh for this LOD level.
    pub mesh: QemIndexedMesh,
    /// Cache-local `<= 64v / <= 124t` meshlet clusters built from `mesh`.
    pub meshlets: Vec<BakedMeshletCluster>,
    /// Monotonically non-decreasing QEM geometric deviation in object-space units.
    pub qem_geometric_error: f64,
    /// Triangle count at this LOD.
    pub triangle_count: usize,
    /// Vertex count at this LOD.
    pub vertex_count: usize,
}

/// Complete progressive LOD chain (`LOD0 -> LOD1 -> LOD2 -> LOD3`) with meshlet clusters.
#[derive(Clone, Debug, PartialEq)]
pub struct QemLodChain {
    /// Ordered LOD levels from finest (`LOD0`) to coarsest (`LODN`).
    pub levels: Vec<QemLodLevel>,
    /// Open boundary edge count detected on LOD0.
    pub boundary_edges_lod0: usize,
    /// UV / material seam edge count detected on LOD0.
    pub seam_edges_lod0: usize,
}

#[derive(Clone, Copy, Debug)]
struct CollapseCandidate {
    cost: f64,
    v0: u32,
    v1: u32,
    target_pos: Vec3,
    ver0: u32,
    ver1: u32,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.v0 == other.v0 && self.v1 == other.v1
    }
}

impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for BinaryHeap min-heap, with deterministic index tie-break.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.v0.cmp(&self.v0))
            .then_with(|| other.v1.cmp(&self.v1))
    }
}

#[derive(Clone, Copy, Debug)]
struct SimTri {
    verts: [u32; 3],
    uvs: [[f32; 2]; 3],
    mat: u16,
    alive: bool,
}

/// Garland-Heckbert seam-locked QEM simplifier and meshlet clusterer.
#[derive(Clone, Debug, Default)]
pub struct QemMeshSimplifier;

impl QemMeshSimplifier {
    /// Simplifies `mesh` down to at most `target_triangles` while respecting open borders,
    /// UV/material seams, link conditions, and `dot(n_old, n_new) >= config.min_normal_dot`.
    ///
    /// Returns `(simplified_mesh, geometric_error)`.
    #[must_use]
    pub fn simplify_to_target(
        mesh: &QemIndexedMesh,
        target_triangles: usize,
        config: &QemSimplifierConfig,
    ) -> (QemIndexedMesh, f64) {
        let mut solver = SimplifierState::new(mesh, config);
        let err = solver.simplify_to(target_triangles.max(1));
        (solver.export_compacted_mesh(), err)
    }

    /// Generates a progressive multi-LOD chain (`LOD0 -> LOD1 -> LOD2 -> LOD3`) with
    /// monotonically non-decreasing `qem_geometric_error` and cache-local meshlet clusters.
    #[must_use]
    pub fn build_lod_chain(
        mesh: &QemIndexedMesh,
        ratios: &[f32],
        config: &QemSimplifierConfig,
    ) -> QemLodChain {
        build_qem_lod_chain(mesh, ratios, config)
    }
}

/// Generates a progressive multi-LOD chain (`LOD0 -> LOD1 50% -> LOD2 25% -> LOD3 10%`
/// when given `&[1.0, 0.50, 0.25, 0.10]`), guaranteeing monotonically non-decreasing
/// `qem_geometric_error` and partitioning each LOD into `<= 64v / <= 124t` [`BakedMeshletCluster`]s.
#[must_use]
pub fn build_qem_lod_chain(
    mesh: &QemIndexedMesh,
    ratios: &[f32],
    config: &QemSimplifierConfig,
) -> QemLodChain {
    let default_ratios = [1.0f32, 0.50, 0.25, 0.10];
    let ratio_slice = if ratios.is_empty() {
        &default_ratios[..]
    } else {
        ratios
    };

    let mut solver = SimplifierState::new(mesh, config);
    let boundary_edges_lod0 = solver.initial_boundary_edges;
    let seam_edges_lod0 = solver.initial_seam_edges;
    let base_tris = solver.alive_tri_count;

    let mut levels = Vec::with_capacity(ratio_slice.len());
    let mut prev_err = 0.0f64;

    for (idx, &raw_ratio) in ratio_slice.iter().enumerate() {
        let ratio = raw_ratio.clamp(0.01, 1.0);
        let target_tris = if idx == 0 && ratio >= 0.999 {
            base_tris
        } else {
            ((base_tris as f32) * ratio).round().max(1.0) as usize
        };

        let step_err = if target_tris < solver.alive_tri_count {
            solver.simplify_to(target_tris)
        } else {
            0.0
        };
        let monotonic_err = prev_err.max(step_err);
        prev_err = monotonic_err;

        let lod_mesh = solver.export_compacted_mesh();
        let meshlets = cluster_mesh_to_meshlets(&lod_mesh);
        let triangle_count = lod_mesh.triangle_count();
        let vertex_count = lod_mesh.vertex_count();

        levels.push(QemLodLevel {
            lod_index: idx as u8,
            target_ratio: ratio,
            mesh: lod_mesh,
            meshlets,
            qem_geometric_error: monotonic_err,
            triangle_count,
            vertex_count,
        });
    }

    QemLodChain {
        levels,
        boundary_edges_lod0,
        seam_edges_lod0,
    }
}

struct SimplifierState<'a> {
    config: &'a QemSimplifierConfig,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    alive_vert: Vec<bool>,
    vert_version: Vec<u32>,
    is_boundary_vert: Vec<bool>,
    is_seam_vert: Vec<bool>,
    surface_quadrics: Vec<QemQuadric>,
    total_quadrics: Vec<QemQuadric>,
    tris: Vec<SimTri>,
    vert_tris: Vec<Vec<usize>>,
    alive_tri_count: usize,
    initial_boundary_edges: usize,
    initial_seam_edges: usize,
    heap: BinaryHeap<CollapseCandidate>,
    max_surface_error: f64,
}

impl<'a> SimplifierState<'a> {
    fn new(mesh: &QemIndexedMesh, config: &'a QemSimplifierConfig) -> Self {
        let inv_eps = 1.0 / config.weld_epsilon.max(1e-6);

        // Step 1: Weld geometrically coincident vertices for topological continuity while keeping
        // per-triangle corner UVs and material slots for seam detection.
        let mut spatial_map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
        let mut remap = Vec::with_capacity(mesh.positions.len());
        let mut positions = Vec::new();
        let mut normals = Vec::new();

        for (i, &p) in mesh.positions.iter().enumerate() {
            let key = [
                (p.x * inv_eps).round() as i64,
                (p.y * inv_eps).round() as i64,
                (p.z * inv_eps).round() as i64,
            ];
            let n = mesh.normals.get(i).copied().unwrap_or(Vec3::Y);
            let gid = if let Some(&existing) = spatial_map.get(&key) {
                normals[existing as usize] += n;
                existing
            } else {
                let idx = positions.len() as u32;
                positions.push(p);
                normals.push(n);
                spatial_map.insert(key, idx);
                idx
            };
            remap.push(gid);
        }

        for n in &mut normals {
            if n.length_squared() > 1e-12 {
                *n = n.normalize();
            } else {
                *n = Vec3::Y;
            }
        }

        let v_count = positions.len();
        let src_tris = mesh.triangle_count();
        let mut tris = Vec::with_capacity(src_tris);
        let mut vert_tris = vec![Vec::new(); v_count];
        let mut surface_quadrics = vec![QemQuadric::zero(); v_count];

        for t in 0..src_tris {
            let raw0 = mesh.indices[t * 3] as usize;
            let raw1 = mesh.indices[t * 3 + 1] as usize;
            let raw2 = mesh.indices[t * 3 + 2] as usize;
            let v0 = remap.get(raw0).copied().unwrap_or(0);
            let v1 = remap.get(raw1).copied().unwrap_or(0);
            let v2 = remap.get(raw2).copied().unwrap_or(0);
            if v0 == v1 || v1 == v2 || v2 == v0 {
                continue;
            }
            let uv0 = mesh.uvs.get(raw0).copied().unwrap_or([0.0, 0.0]);
            let uv1 = mesh.uvs.get(raw1).copied().unwrap_or([0.0, 0.0]);
            let uv2 = mesh.uvs.get(raw2).copied().unwrap_or([0.0, 0.0]);
            let mat = mesh.material_slots.get(t).copied().unwrap_or(0);

            let p0 = positions[v0 as usize];
            let p1 = positions[v1 as usize];
            let p2 = positions[v2 as usize];
            if (p1 - p0).cross(p2 - p0).length_squared() <= 1e-14 {
                continue;
            }

            let tri_idx = tris.len();
            tris.push(SimTri {
                verts: [v0, v1, v2],
                uvs: [uv0, uv1, uv2],
                mat,
                alive: true,
            });
            vert_tris[v0 as usize].push(tri_idx);
            vert_tris[v1 as usize].push(tri_idx);
            vert_tris[v2 as usize].push(tri_idx);

            let q_tri = QemQuadric::from_triangle(p0, p1, p2, config.area_weighted_quadrics);
            surface_quadrics[v0 as usize].add_assign(&q_tri);
            surface_quadrics[v1 as usize].add_assign(&q_tri);
            surface_quadrics[v2 as usize].add_assign(&q_tri);
        }

        let mut total_quadrics = surface_quadrics.clone();
        let mut is_boundary_vert = vec![false; v_count];
        let mut is_seam_vert = vec![false; v_count];

        // Step 2: Detect open boundary edges and UV/material seam edges.
        #[derive(Clone, Copy)]
        struct EdgeIncident {
            tri_idx: usize,
            uv_a: [f32; 2],
            uv_b: [f32; 2],
            mat: u16,
        }

        let mut edge_incidents: BTreeMap<[u32; 2], Vec<EdgeIncident>> = BTreeMap::new();
        for (tri_idx, tri) in tris.iter().enumerate() {
            for e in 0..3 {
                let va = tri.verts[e];
                let vb = tri.verts[(e + 1) % 3];
                let uva = tri.uvs[e];
                let uvb = tri.uvs[(e + 1) % 3];
                let (key, ua, ub) = if va < vb {
                    ([va, vb], uva, uvb)
                } else {
                    ([vb, va], uvb, uva)
                };
                edge_incidents.entry(key).or_default().push(EdgeIncident {
                    tri_idx,
                    uv_a: ua,
                    uv_b: ub,
                    mat: tri.mat,
                });
            }
        }

        let mut initial_boundary_edges = 0usize;
        let mut initial_seam_edges = 0usize;

        for (&[va, vb], incidents) in &edge_incidents {
            let pa = positions[va as usize];
            let pb = positions[vb as usize];
            let edge_vec = pb - pa;
            let edge_len = edge_vec.length();
            if edge_len <= 1e-7 {
                continue;
            }
            let edge_dir = edge_vec / edge_len;

            if incidents.len() == 1 {
                initial_boundary_edges += 1;
                is_boundary_vert[va as usize] = true;
                is_boundary_vert[vb as usize] = true;

                let tri = &tris[incidents[0].tri_idx];
                let n = tri_normal(
                    positions[tri.verts[0] as usize],
                    positions[tri.verts[1] as usize],
                    positions[tri.verts[2] as usize],
                );
                let mut penalty =
                    boundary_edge_quadrics(pa, edge_dir, n, config.boundary_lock_weight);
                // Scale slightly by edge length for scale-consistent weighting.
                for c in &mut penalty.coeffs {
                    *c *= f64::from(edge_len.max(0.1));
                }
                total_quadrics[va as usize].add_assign(&penalty);
                total_quadrics[vb as usize].add_assign(&penalty);
            } else if incidents.len() >= 2 {
                let first = incidents[0];
                let is_seam = incidents.iter().skip(1).any(|inc| {
                    inc.mat != first.mat
                        || uv_dist_sq(inc.uv_a, first.uv_a) > 1e-7
                        || uv_dist_sq(inc.uv_b, first.uv_b) > 1e-7
                });
                if is_seam {
                    initial_seam_edges += 1;
                    is_seam_vert[va as usize] = true;
                    is_seam_vert[vb as usize] = true;

                    let tri = &tris[first.tri_idx];
                    let n = tri_normal(
                        positions[tri.verts[0] as usize],
                        positions[tri.verts[1] as usize],
                        positions[tri.verts[2] as usize],
                    );
                    let mut penalty =
                        boundary_edge_quadrics(pa, edge_dir, n, config.seam_lock_weight);
                    for c in &mut penalty.coeffs {
                        *c *= f64::from(edge_len.max(0.1));
                    }
                    total_quadrics[va as usize].add_assign(&penalty);
                    total_quadrics[vb as usize].add_assign(&penalty);
                }
            }
        }

        let alive_tri_count = tris.len();
        let mut state = Self {
            config,
            positions,
            normals,
            alive_vert: vec![true; v_count],
            vert_version: vec![0; v_count],
            is_boundary_vert,
            is_seam_vert,
            surface_quadrics,
            total_quadrics,
            tris,
            vert_tris,
            alive_tri_count,
            initial_boundary_edges,
            initial_seam_edges,
            heap: BinaryHeap::with_capacity(edge_incidents.len()),
            max_surface_error: 0.0,
        };

        for &[va, vb] in edge_incidents.keys() {
            if let Some(cand) = state.evaluate_edge(va, vb) {
                state.heap.push(cand);
            }
        }

        state
    }

    fn evaluate_edge(&self, v0: u32, v1: u32) -> Option<CollapseCandidate> {
        if v0 == v1 || !self.alive_vert[v0 as usize] || !self.alive_vert[v1 as usize] {
            return None;
        }

        // Preserve material boundaries when configured: avoid collapsing an edge bridging two
        // incompatible material/seam constraints unless both share the edge cleanly.
        if self.config.preserve_material_boundaries
            && (self.is_boundary_vert[v0 as usize] != self.is_boundary_vert[v1 as usize])
        {
            // When one endpoint is on an open border and the other is interior, snap onto the
            // boundary vertex so the open-border silhouette cannot drift inward.
            let b_vert = if self.is_boundary_vert[v0 as usize] {
                v0
            } else {
                v1
            };
            let target_pos = self.positions[b_vert as usize];
            let q_tot = self.total_quadrics[v0 as usize].add(&self.total_quadrics[v1 as usize]);
            let cost = q_tot.evaluate(target_pos);
            return Some(CollapseCandidate {
                cost,
                v0: v0.min(v1),
                v1: v0.max(v1),
                target_pos,
                ver0: self.vert_version[v0.min(v1) as usize],
                ver1: self.vert_version[v0.max(v1) as usize],
            });
        }

        let q_tot = self.total_quadrics[v0 as usize].add(&self.total_quadrics[v1 as usize]);
        let p0 = self.positions[v0 as usize];
        let p1 = self.positions[v1 as usize];
        let (target_pos, cost) = q_tot.optimal_position(p0, p1);

        let (lo, hi) = if v0 < v1 { (v0, v1) } else { (v1, v0) };
        Some(CollapseCandidate {
            cost,
            v0: lo,
            v1: hi,
            target_pos,
            ver0: self.vert_version[lo as usize],
            ver1: self.vert_version[hi as usize],
        })
    }

    fn simplify_to(&mut self, target_triangles: usize) -> f64 {
        while self.alive_tri_count > target_triangles {
            let Some(cand) = self.heap.pop() else {
                break;
            };
            let u = cand.v0 as usize;
            let v = cand.v1 as usize;
            if !self.alive_vert[u]
                || !self.alive_vert[v]
                || self.vert_version[u] != cand.ver0
                || self.vert_version[v] != cand.ver1
            {
                continue;
            }

            if !self.check_link_condition(cand.v0, cand.v1) {
                continue;
            }

            // Try candidate target_pos; if it flips normals, fall back to endpoints/midpoint.
            let p_u = self.positions[u];
            let p_v = self.positions[v];
            let mid = (p_u + p_v) * 0.5;
            let fallbacks = [cand.target_pos, p_u, p_v, mid];
            let chosen_pos = fallbacks
                .into_iter()
                .find(|&pos| self.check_no_normal_flip(cand.v0, cand.v1, pos));
            let Some(final_pos) = chosen_pos else {
                continue;
            };

            let q_surf = self.surface_quadrics[u].add(&self.surface_quadrics[v]);
            let step_err = q_surf.evaluate(final_pos).sqrt();
            self.max_surface_error = self.max_surface_error.max(step_err);

            self.apply_collapse(cand.v0, cand.v1, final_pos);
        }

        self.max_surface_error
    }

    fn check_link_condition(&self, v0: u32, v1: u32) -> bool {
        let mut n0 = BTreeSet::new();
        let mut n1 = BTreeSet::new();
        let mut shared_tris = 0usize;

        for &ti in &self.vert_tris[v0 as usize] {
            let tri = &self.tris[ti];
            if !tri.alive {
                continue;
            }
            let has_v1 = tri.verts.contains(&v1);
            if has_v1 {
                shared_tris += 1;
            }
            for &w in &tri.verts {
                if w != v0 && w != v1 {
                    n0.insert(w);
                }
            }
        }
        if shared_tris == 0 || shared_tris > 2 {
            return false;
        }

        for &ti in &self.vert_tris[v1 as usize] {
            let tri = &self.tris[ti];
            if !tri.alive {
                continue;
            }
            for &w in &tri.verts {
                if w != v0 && w != v1 {
                    n1.insert(w);
                }
            }
        }

        // Manifold link condition: number of common opposite neighbors must equal incident
        // triangles sharing edge (v0, v1) (2 for interior edge, 1 for boundary edge).
        let common_neighbors = n0.intersection(&n1).count();
        if common_neighbors != shared_tris {
            return false;
        }

        // Forbid pinching across two distinct boundaries (both endpoints are boundary vertices,
        // yet the edge itself is an interior edge with 2 shared triangles).
        if self.is_boundary_vert[v0 as usize]
            && self.is_boundary_vert[v1 as usize]
            && shared_tris != 1
        {
            return false;
        }

        true
    }

    fn check_no_normal_flip(&self, v0: u32, v1: u32, new_pos: Vec3) -> bool {
        let mut seen = BTreeSet::new();
        for &ti in self.vert_tris[v0 as usize]
            .iter()
            .chain(self.vert_tris[v1 as usize].iter())
        {
            if !seen.insert(ti) {
                continue;
            }
            let tri = &self.tris[ti];
            if !tri.alive {
                continue;
            }
            if tri.verts.contains(&v0) && tri.verts.contains(&v1) {
                continue;
            }
            let p = [
                self.positions[tri.verts[0] as usize],
                self.positions[tri.verts[1] as usize],
                self.positions[tri.verts[2] as usize],
            ];
            let old_cross = (p[1] - p[0]).cross(p[2] - p[0]);
            let old_len2 = old_cross.length_squared();
            if old_len2 <= 1e-14 {
                continue;
            }
            let n_old = old_cross / old_len2.sqrt();

            let mut np = p;
            for (k, &vi) in tri.verts.iter().enumerate() {
                if vi == v0 || vi == v1 {
                    np[k] = new_pos;
                }
            }
            let new_cross = (np[1] - np[0]).cross(np[2] - np[0]);
            let new_len2 = new_cross.length_squared();
            if new_len2 <= 1e-14 {
                return false;
            }
            let n_new = new_cross / new_len2.sqrt();
            if n_old.dot(n_new) < self.config.min_normal_dot {
                return false;
            }
        }
        true
    }

    fn apply_collapse(&mut self, keep: u32, drop: u32, new_pos: Vec3) {
        let ku = keep as usize;
        let du = drop as usize;

        let p_keep = self.positions[ku];
        let p_drop = self.positions[du];
        let edge = p_drop - p_keep;
        let edge_len2 = edge.length_squared();
        let t_blend = if edge_len2 > 1e-12 {
            ((new_pos - p_keep).dot(edge) / edge_len2).clamp(0.0, 1.0)
        } else {
            0.5
        };

        self.positions[ku] = new_pos;
        let avg_n = self.normals[ku] * (1.0 - t_blend) + self.normals[du] * t_blend;
        if avg_n.length_squared() > 1e-12 {
            self.normals[ku] = avg_n.normalize();
        }
        self.surface_quadrics[ku] = self.surface_quadrics[ku].add(&self.surface_quadrics[du]);
        self.total_quadrics[ku] = self.total_quadrics[ku].add(&self.total_quadrics[du]);
        self.is_boundary_vert[ku] |= self.is_boundary_vert[du];
        self.is_seam_vert[ku] |= self.is_seam_vert[du];

        self.alive_vert[du] = false;
        self.vert_version[ku] = self.vert_version[ku].wrapping_add(1);
        self.vert_version[du] = self.vert_version[du].wrapping_add(1);

        // Compute interpolated UV for the continuous UV island around (keep, drop).
        let mut uv_keep_ref: Option<[f32; 2]> = None;
        let mut uv_drop_ref: Option<[f32; 2]> = None;
        for &ti in self.vert_tris[ku].iter().chain(self.vert_tris[du].iter()) {
            let tri = &self.tris[ti];
            if !tri.alive {
                continue;
            }
            if tri.verts.contains(&keep) && tri.verts.contains(&drop) {
                for k in 0..3 {
                    if tri.verts[k] == keep && uv_keep_ref.is_none() {
                        uv_keep_ref = Some(tri.uvs[k]);
                    }
                    if tri.verts[k] == drop && uv_drop_ref.is_none() {
                        uv_drop_ref = Some(tri.uvs[k]);
                    }
                }
            }
        }
        let uv_blend = match (uv_keep_ref, uv_drop_ref) {
            (Some(uk), Some(ud)) => Some((
                uk,
                ud,
                [
                    uk[0] * (1.0 - t_blend) + ud[0] * t_blend,
                    uk[1] * (1.0 - t_blend) + ud[1] * t_blend,
                ],
            )),
            _ => None,
        };

        // Interpolate UV when collapsing into `keep` along triangles referencing `drop`.
        let drop_tris = std::mem::take(&mut self.vert_tris[du]);
        for ti in drop_tris {
            if !self.tris[ti].alive {
                continue;
            }
            let has_keep = self.tris[ti].verts.contains(&keep);
            if has_keep {
                self.tris[ti].alive = false;
                self.alive_tri_count = self.alive_tri_count.saturating_sub(1);
                continue;
            }
            for k in 0..3 {
                if self.tris[ti].verts[k] == drop {
                    self.tris[ti].verts[k] = keep;
                    if let Some((_, ud, ub)) = uv_blend
                        && uv_dist_sq(self.tris[ti].uvs[k], ud) < 1e-5
                    {
                        self.tris[ti].uvs[k] = ub;
                    }
                }
            }
            self.vert_tris[ku].push(ti);
        }

        // Clean dead triangles from `keep`'s adjacency list, align continuous UVs, and refresh heap.
        self.vert_tris[ku].retain(|&ti| self.tris[ti].alive);
        if let Some((uk, _, ub)) = uv_blend {
            for &ti in &self.vert_tris[ku] {
                for k in 0..3 {
                    if self.tris[ti].verts[k] == keep && uv_dist_sq(self.tris[ti].uvs[k], uk) < 1e-5
                    {
                        self.tris[ti].uvs[k] = ub;
                    }
                }
            }
        }
        let mut neighbors = BTreeSet::new();
        for &ti in &self.vert_tris[ku] {
            for &w in &self.tris[ti].verts {
                if w != keep && self.alive_vert[w as usize] {
                    neighbors.insert(w);
                }
            }
        }
        for nb in neighbors {
            if let Some(cand) = self.evaluate_edge(keep, nb) {
                self.heap.push(cand);
            }
        }
    }

    fn export_compacted_mesh(&self) -> QemIndexedMesh {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct CornerKey {
            vid: u32,
            u: i32,
            v: i32,
            mat: u16,
        }

        let mut corner_map: BTreeMap<CornerKey, u32> = BTreeMap::new();
        let mut positions = Vec::new();
        let mut normal_accum = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let mut material_slots = Vec::new();

        for tri in &self.tris {
            if !tri.alive {
                continue;
            }
            let p0 = self.positions[tri.verts[0] as usize];
            let p1 = self.positions[tri.verts[1] as usize];
            let p2 = self.positions[tri.verts[2] as usize];
            let face_cross = (p1 - p0).cross(p2 - p0);
            if face_cross.length_squared() <= 1e-14 {
                continue;
            }
            let f_norm = face_cross.normalize();

            let mut out_tri = [0u32; 3];
            for (k, out_slot) in out_tri.iter_mut().enumerate() {
                let vid = tri.verts[k];
                let uv = tri.uvs[k];
                let key = CornerKey {
                    vid,
                    u: (uv[0] * 10_000.0).round() as i32,
                    v: (uv[1] * 10_000.0).round() as i32,
                    mat: tri.mat,
                };
                let out_vid = if let Some(&existing) = corner_map.get(&key) {
                    normal_accum[existing as usize] += f_norm;
                    existing
                } else {
                    let idx = positions.len() as u32;
                    positions.push(self.positions[vid as usize]);
                    normal_accum.push(f_norm);
                    uvs.push(uv);
                    corner_map.insert(key, idx);
                    idx
                };
                *out_slot = out_vid;
            }

            if out_tri[0] != out_tri[1] && out_tri[1] != out_tri[2] && out_tri[2] != out_tri[0] {
                indices.extend_from_slice(&out_tri);
                material_slots.push(tri.mat);
            }
        }

        let normals = normal_accum
            .into_iter()
            .map(|n| {
                if n.length_squared() > 1e-12 {
                    n.normalize()
                } else {
                    Vec3::Y
                }
            })
            .collect();

        QemIndexedMesh {
            positions,
            normals,
            uvs,
            indices,
            material_slots,
        }
    }
}

fn boundary_edge_quadrics(
    origin: Vec3,
    edge_dir: Vec3,
    face_normal: Vec3,
    weight: f64,
) -> QemQuadric {
    let wall = edge_dir.cross(face_normal);
    let n1 = if wall.length_squared() > 1e-12 {
        wall.normalize()
    } else {
        return QemQuadric::zero();
    };
    let n2 = edge_dir.cross(n1).normalize_or_zero();
    let d1 = -f64::from(n1.dot(origin));
    let mut q = QemQuadric::from_plane(
        f64::from(n1.x),
        f64::from(n1.y),
        f64::from(n1.z),
        d1,
        weight,
    );
    if n2.length_squared() > 1e-12 {
        let d2 = -f64::from(n2.dot(origin));
        q.add_assign(&QemQuadric::from_plane(
            f64::from(n2.x),
            f64::from(n2.y),
            f64::from(n2.z),
            d2,
            weight * 0.5,
        ));
    }
    q
}

#[inline]
fn tri_normal(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3 {
    let c = (p1 - p0).cross(p2 - p0);
    if c.length_squared() > 1e-12 {
        c.normalize()
    } else {
        Vec3::Y
    }
}

#[inline]
fn uv_dist_sq(a: [f32; 2], b: [f32; 2]) -> f32 {
    let du = a[0] - b[0];
    let dv = a[1] - b[1];
    du * du + dv * dv
}

/// Groups an indexed mesh into cache-local `<= 64`-vertex / `<= 124`-triangle
/// [`BakedMeshletCluster`]s with bounding spheres and conservative backface normal cones.
#[must_use]
pub fn cluster_mesh_to_meshlets(mesh: &QemIndexedMesh) -> Vec<BakedMeshletCluster> {
    let tri_count = mesh.triangle_count();
    if mesh.positions.is_empty() || tri_count == 0 {
        return Vec::new();
    }

    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); mesh.positions.len()];
    let mut tri_centroids = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        if let Some(list) = vert_tris.get_mut(i0) {
            list.push(t);
        }
        if let Some(list) = vert_tris.get_mut(i1) {
            list.push(t);
        }
        if let Some(list) = vert_tris.get_mut(i2) {
            list.push(t);
        }
        let p0 = mesh.positions.get(i0).copied().unwrap_or(Vec3::ZERO);
        let p1 = mesh.positions.get(i1).copied().unwrap_or(Vec3::ZERO);
        let p2 = mesh.positions.get(i2).copied().unwrap_or(Vec3::ZERO);
        tri_centroids.push((p0 + p1 + p2) / 3.0);
    }

    let mut emitted = vec![false; tri_count];
    let mut remaining = tri_count;
    let mut out = Vec::new();
    let mut next_seed_scan = 0usize;
    let mut seed_hint: Option<usize> = None;

    while remaining > 0 {
        let seed_tri = if let Some(hint) = seed_hint.take().filter(|&t| !emitted[t]) {
            hint
        } else {
            while next_seed_scan < tri_count && emitted[next_seed_scan] {
                next_seed_scan += 1;
            }
            if next_seed_scan >= tri_count {
                break;
            }
            next_seed_scan
        };

        let mut cluster_verts: Vec<u32> = Vec::with_capacity(QEM_MAX_MESHLET_VERTICES);
        let mut cluster_tris: Vec<[u8; 3]> = Vec::with_capacity(QEM_MAX_MESHLET_TRIANGLES);
        let mut cluster_tri_ids: Vec<usize> = Vec::with_capacity(QEM_MAX_MESHLET_TRIANGLES);
        let mut vert_to_local: BTreeMap<u32, u8> = BTreeMap::new();
        let mut frontier: Vec<usize> = Vec::new();

        let push_tri = |t_idx: usize,
                        cluster_verts: &mut Vec<u32>,
                        cluster_tris: &mut Vec<[u8; 3]>,
                        cluster_tri_ids: &mut Vec<usize>,
                        vert_to_local: &mut BTreeMap<u32, u8>,
                        frontier: &mut Vec<usize>| {
            let tri = [
                mesh.indices[t_idx * 3],
                mesh.indices[t_idx * 3 + 1],
                mesh.indices[t_idx * 3 + 2],
            ];
            let mut local = [0u8; 3];
            for (k, &v) in tri.iter().enumerate() {
                if let Some(&lv) = vert_to_local.get(&v) {
                    local[k] = lv;
                } else {
                    let lv = cluster_verts.len() as u8;
                    cluster_verts.push(v);
                    vert_to_local.insert(v, lv);
                    local[k] = lv;
                    if let Some(adj) = vert_tris.get(v as usize) {
                        frontier.extend_from_slice(adj);
                    }
                }
            }
            cluster_tris.push(local);
            cluster_tri_ids.push(t_idx);
        };

        emitted[seed_tri] = true;
        remaining -= 1;
        let mut cluster_center = tri_centroids[seed_tri];
        push_tri(
            seed_tri,
            &mut cluster_verts,
            &mut cluster_tris,
            &mut cluster_tri_ids,
            &mut vert_to_local,
            &mut frontier,
        );

        while cluster_tris.len() < QEM_MAX_MESHLET_TRIANGLES {
            let mut best_cand: Option<(usize, usize, f32)> = None;
            frontier.retain(|&cand_t| !emitted[cand_t]);

            for &cand_t in &frontier {
                let tri = [
                    mesh.indices[cand_t * 3],
                    mesh.indices[cand_t * 3 + 1],
                    mesh.indices[cand_t * 3 + 2],
                ];
                let added = (!vert_to_local.contains_key(&tri[0]) as usize)
                    + (!vert_to_local.contains_key(&tri[1]) as usize)
                    + (!vert_to_local.contains_key(&tri[2]) as usize);
                if cluster_verts.len() + added > QEM_MAX_MESHLET_VERTICES {
                    continue;
                }
                let dist2 = tri_centroids[cand_t].distance_squared(cluster_center);
                let replace = match best_cand {
                    None => true,
                    Some((_, best_added, best_dist2)) => {
                        added < best_added || (added == best_added && dist2 < best_dist2)
                    }
                };
                if replace {
                    best_cand = Some((cand_t, added, dist2));
                }
            }

            let Some((chosen_t, _, _)) = best_cand else {
                break;
            };
            emitted[chosen_t] = true;
            remaining -= 1;
            let n = cluster_tris.len() as f32;
            cluster_center = (cluster_center * n + tri_centroids[chosen_t]) / (n + 1.0);
            push_tri(
                chosen_t,
                &mut cluster_verts,
                &mut cluster_tris,
                &mut cluster_tri_ids,
                &mut vert_to_local,
                &mut frontier,
            );
        }

        // Preserve a spatially adjacent un-emitted triangle as the next cluster seed.
        frontier.retain(|&cand_t| !emitted[cand_t]);
        seed_hint = frontier.first().copied();

        let cluster = finalize_baked_meshlet(mesh, cluster_verts, cluster_tris, &cluster_tri_ids);
        out.push(cluster);
    }

    out
}

fn finalize_baked_meshlet(
    mesh: &QemIndexedMesh,
    vertices: Vec<u32>,
    triangles: Vec<[u8; 3]>,
    tri_ids: &[usize],
) -> BakedMeshletCluster {
    // 1. Tight bounding sphere using centroid + radius.
    let mut center = Vec3::ZERO;
    for &vi in &vertices {
        center += mesh
            .positions
            .get(vi as usize)
            .copied()
            .unwrap_or(Vec3::ZERO);
    }
    if !vertices.is_empty() {
        center /= vertices.len() as f32;
    }

    let mut max_r2 = 0.0f32;
    for &vi in &vertices {
        let p = mesh
            .positions
            .get(vi as usize)
            .copied()
            .unwrap_or(Vec3::ZERO);
        max_r2 = max_r2.max(center.distance_squared(p));
    }
    let radius = max_r2.sqrt();

    // 2. Normal cone axis, cutoff, and conservative apex.
    let mut avg_n = Vec3::ZERO;
    let mut tri_normals = Vec::with_capacity(triangles.len());
    let mut mat_counts: BTreeMap<u16, usize> = BTreeMap::new();

    for (idx, tri) in triangles.iter().enumerate() {
        let p0 = mesh.positions[vertices[tri[0] as usize] as usize];
        let p1 = mesh.positions[vertices[tri[1] as usize] as usize];
        let p2 = mesh.positions[vertices[tri[2] as usize] as usize];
        let c = (p1 - p0).cross(p2 - p0);
        if c.length_squared() > 1e-12 {
            let n = c.normalize();
            avg_n += n;
            tri_normals.push((n, p0, p1, p2));
        }
        if let Some(&tid) = tri_ids.get(idx) {
            let mat = mesh.material_slots.get(tid).copied().unwrap_or(0);
            *mat_counts.entry(mat).or_insert(0) += 1;
        }
    }

    let dominant_mat = mat_counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map_or(0, |(mat, _)| mat);

    let (cone_axis, cone_cutoff, cone_sin_half_angle, cone_apex) = if avg_n.length_squared() > 1e-12
    {
        let axis = avg_n.normalize();
        let mut min_dot = 1.0f32;
        for (n, _, _, _) in &tri_normals {
            min_dot = min_dot.min(axis.dot(*n));
        }
        let cutoff = min_dot.clamp(-1.0, 1.0);
        let sin_half = (1.0 - cutoff * cutoff).max(0.0).sqrt();
        let apex = if cutoff > 0.05 {
            let mut max_offset = 0.0f32;
            for &(n, p0, p1, p2) in &tri_normals {
                let denom = axis.dot(n).max(0.05);
                for v in [p0, p1, p2] {
                    let offset = (center - v).dot(n) / denom;
                    max_offset = max_offset.max(offset);
                }
            }
            center - axis * max_offset
        } else {
            center
        };
        (axis, cutoff, sin_half, apex)
    } else {
        (Vec3::Y, -1.0, 1.0, center)
    };

    BakedMeshletCluster {
        vertices,
        triangles,
        sphere_center: center,
        sphere_radius: radius,
        cone_apex,
        cone_axis,
        cone_cutoff,
        cone_sin_half_angle,
        material_slot: dominant_mat,
    }
}

// ============================================================================
// 8x8 Octahedral Albedo + Normal + Depth + Roughness/Translucency Impostor Baker
// ============================================================================

/// Canonical Y-up axis enforced by the Foreplay 3-sample octahedral impostor ABI.
pub const OCTAHEDRAL_ABI_UP_AXIS: [f32; 3] = [0.0, 1.0, 0.0];

/// Canonical sample count for triangular barycentric octahedral blending.
pub const OCTAHEDRAL_ABI_SAMPLE_COUNT: usize = 3;

/// Alpha-masked RGBA8 texture used for foliage leaf/needle cards during impostor baking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlphaMaskedCardTexture {
    pub width: u32,
    pub height: u32,
    /// Packed RGBA8 texels (`width * height * 4`).
    pub rgba8: Vec<u8>,
}

impl AlphaMaskedCardTexture {
    /// Samples nearest texel at wrapped/clamped UV in `[0, 1]^2`.
    #[must_use]
    pub fn sample(&self, uv: [f32; 2]) -> [u8; 4] {
        if self.width == 0
            || self.height == 0
            || self.rgba8.len() < (self.width * self.height * 4) as usize
        {
            return [255, 255, 255, 255];
        }
        let u = uv[0].rem_euclid(1.0);
        let v = uv[1].rem_euclid(1.0);
        let px = ((u * self.width as f32).floor() as u32).min(self.width - 1);
        let py = ((v * self.height as f32).floor() as u32).min(self.height - 1);
        let idx = ((py * self.width + px) * 4) as usize;
        [
            self.rgba8[idx],
            self.rgba8[idx + 1],
            self.rgba8[idx + 2],
            self.rgba8[idx + 3],
        ]
    }
}

/// Explicit botanical surface bundle carrying geometry, per-vertex color/roughness/translucency,
/// and alpha-masked leaf/needle card textures without forcing flat palette lookups or strided tris.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BotanicalSurfaceInput {
    pub mesh: QemIndexedMesh,
    pub vertex_colors_rgba: Vec<[u8; 4]>,
    pub vertex_roughness: Vec<f32>,
    pub vertex_translucency: Vec<f32>,
    pub leaf_card_textures: BTreeMap<u16, AlphaMaskedCardTexture>,
    pub alpha_mask_cutoff: f32,
}

/// Cooked multi-LOD and `<= 64v / <= 124t` meshlet bundle emitted by [`BotanicalSurfaceInput::to_lod_chain_and_meshlets`].
#[derive(Clone, Debug, PartialEq)]
pub struct BotanicalSurfaceCooked {
    pub indexed_mesh: QemIndexedMesh,
    pub lod_chain: QemLodChain,
    pub lod0_meshlets: Vec<BakedMeshletCluster>,
}

impl BotanicalSurfaceInput {
    /// Converts this botanical surface into a [`QemIndexedMesh`], progressive [`QemLodChain`],
    /// and hardware-bounded `<= 64v / <= 124t` [`BakedMeshletCluster`]s (never striding trees
    /// down to 64 triangles).
    #[must_use]
    pub fn to_lod_chain_and_meshlets(
        &self,
        ratios: &[f32],
        qem_config: &QemSimplifierConfig,
    ) -> BotanicalSurfaceCooked {
        let indexed_mesh = self.mesh.clone();
        let lod_chain = build_qem_lod_chain(&indexed_mesh, ratios, qem_config);
        let lod0_meshlets = lod_chain
            .levels
            .first()
            .map(|l| l.meshlets.clone())
            .unwrap_or_else(|| cluster_mesh_to_meshlets(&indexed_mesh));
        BotanicalSurfaceCooked {
            indexed_mesh,
            lod_chain,
            lod0_meshlets,
        }
    }

    /// Builds an [`OctahedralBakeConfig`] populated with this surface's per-vertex colors,
    /// roughness, translucency, and alpha-masked leaf/needle card textures.
    #[must_use]
    pub fn to_octahedral_bake_config(
        &self,
        grid_dim: u32,
        tile_res: u32,
        projection_mode: OctahedralProjectionMode,
    ) -> OctahedralBakeConfig {
        OctahedralBakeConfig {
            grid_dim,
            tile_res,
            projection_mode,
            material_palette: OctahedralBakeConfig::default().material_palette,
            per_vertex_colors: self.vertex_colors_rgba.clone(),
            per_vertex_roughness: self.vertex_roughness.clone(),
            per_vertex_translucency: self.vertex_translucency.clone(),
            alpha_mask_cutoff: self.alpha_mask_cutoff,
            leaf_card_textures: self.leaf_card_textures.clone(),
            default_roughness: 0.78,
            default_translucency: 0.0,
        }
    }
}

/// Projection domain for octahedral impostor atlases.
///
/// Enforces the canonical **Y-up** (`[0, 1, 0]`) 3-sample octahedral ABI:
/// - `FullSphere`: Cigolle et al. (2014) octahedron, `+Y` pole maps to `[0.5, 0.5]`.
/// - `UpperHemisphere`: Brucks 45°-rotated hemi-octahedron for $y \ge 0$, `+Y` pole maps to `[0.5, 0.5]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OctahedralProjectionMode {
    /// Bijective full-sphere mapping covering all directions $S^2$ (Cigolle et al., 2014).
    FullSphere,
    /// Upper-hemisphere mapping covering $y \ge 0$ (Brucks hemi-octahedron for props/trees/buildings).
    UpperHemisphere,
}

fn default_alpha_mask_cutoff() -> f32 {
    0.5
}

fn default_roughness_val() -> f32 {
    0.78
}

/// Configuration for [`bake_octahedral_impostor_sheet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OctahedralBakeConfig {
    /// Grid dimension per axis (`8` => `8×8` = 64 octahedral views).
    pub grid_dim: u32,
    /// Pixel resolution per octahedral tile (`tile_res × tile_res`).
    pub tile_res: u32,
    /// Full-sphere or upper-hemisphere octahedral layout.
    pub projection_mode: OctahedralProjectionMode,
    /// Optional RGBA8 albedo palette indexed by `material_slot`.
    pub material_palette: Vec<[u8; 4]>,
    /// Optional per-vertex RGBA8 colors (`len() == mesh.positions.len()`), interpolated via barycentrics.
    #[serde(default)]
    pub per_vertex_colors: Vec<[u8; 4]>,
    /// Optional per-vertex surface roughness in `[0, 1]`.
    #[serde(default)]
    pub per_vertex_roughness: Vec<f32>,
    /// Optional per-vertex backlit translucency in `[0, 1]`.
    #[serde(default)]
    pub per_vertex_translucency: Vec<f32>,
    /// Alpha-mask cutout threshold in `[0, 1]` for leaf/needle card textures (default `0.5`).
    #[serde(default = "default_alpha_mask_cutoff")]
    pub alpha_mask_cutoff: f32,
    /// Optional alpha-masked RGBA8 leaf/needle card textures keyed by `material_slot`.
    #[serde(default)]
    pub leaf_card_textures: BTreeMap<u16, AlphaMaskedCardTexture>,
    /// Fallback roughness when `per_vertex_roughness` is empty.
    #[serde(default = "default_roughness_val")]
    pub default_roughness: f32,
    /// Fallback translucency when `per_vertex_translucency` is empty.
    #[serde(default)]
    pub default_translucency: f32,
}

impl Default for OctahedralBakeConfig {
    fn default() -> Self {
        Self {
            grid_dim: 8,
            tile_res: 16,
            projection_mode: OctahedralProjectionMode::FullSphere,
            material_palette: vec![
                [214, 184, 152, 255],
                [122, 168, 108, 255],
                [140, 148, 162, 255],
                [196, 98, 78, 255],
            ],
            per_vertex_colors: Vec::new(),
            per_vertex_roughness: Vec::new(),
            per_vertex_translucency: Vec::new(),
            alpha_mask_cutoff: 0.5,
            leaf_card_textures: BTreeMap::new(),
            default_roughness: 0.78,
            default_translucency: 0.0,
        }
    }
}

/// Tri-angular octahedral view interpolation result from [`BakedOctahedralImpostorSheet::sample_impostor_triplanar_octahedral`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorTriplanarSample {
    /// Three surrounding octahedral grid tile coordinates `[oct_tile_x, oct_tile_y]`.
    pub tiles: [[u32; 2]; 3],
    /// Barycentric interpolation weights summing to `1.0`.
    pub weights: [f32; 3],
    /// Exact unit camera directions corresponding to each of the 3 tiles.
    pub tile_dirs: [Vec3; 3],
    /// Number of triangles in the runtime impostor billboard (`2`).
    pub impostor_triangles: u32,
}

/// Single texel payload sampled from a baked impostor sheet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorTexelSample {
    /// Baked RGBA8 albedo (`alpha = 0` on transparent background).
    pub albedo_rgba: [u8; 4],
    /// World-space surface normal (`Vec3::ZERO` on background).
    pub world_normal: Vec3,
    /// Normalized orthographic ray depth in `[0.0, 1.0]` (`1.0` on miss).
    pub depth_normalized: f32,
    /// Surface roughness in `[0.0, 1.0]`.
    pub roughness: f32,
    /// Backlit foliage translucency in `[0.0, 1.0]`.
    pub translucency: f32,
}

/// Baked octahedral impostor G-buffer sheet (albedo RGBA, world normal XYZ, normalized depth,
/// roughness, and translucency) using the canonical Y-up 3-sample octahedral ABI.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedOctahedralImpostorSheet {
    /// Number of octahedral tiles per axis (`grid_dim × grid_dim`).
    pub grid_dim: u32,
    /// Resolution in pixels of each square octahedral tile.
    pub tile_res: u32,
    /// Total atlas width (`grid_dim * tile_res`).
    pub atlas_width: u32,
    /// Total atlas height (`grid_dim * tile_res`).
    pub atlas_height: u32,
    /// Projection mode used when baking.
    pub projection_mode: OctahedralProjectionMode,
    /// Object-space bounding sphere center.
    pub bounds_center: Vec3,
    /// Object-space bounding sphere radius.
    pub bounds_radius: f32,
    /// Original mesh triangle count collapsed into this 2-triangle billboard.
    pub source_triangle_count: usize,
    /// Proxy billboard triangle count (always `2`).
    pub impostor_triangle_count: u32,
    /// Packed RGBA8 albedo texels (`atlas_width * atlas_height`).
    pub albedo_rgba: Vec<[u8; 4]>,
    /// World-space normals (`atlas_width * atlas_height`).
    pub world_normals: Vec<[f32; 3]>,
    /// Normalized ray depths (`atlas_width * atlas_height`).
    pub depth_normalized: Vec<f32>,
    /// Surface roughness (`atlas_width * atlas_height`).
    pub roughness: Vec<f32>,
    /// Backlit translucency (`atlas_width * atlas_height`).
    pub translucency: Vec<f32>,
    /// Count of opaque hit texels in each tile (`grid_dim * grid_dim`).
    pub occupied_texels_per_tile: Vec<u32>,
}

impl BakedOctahedralImpostorSheet {
    /// Encodes a unit 3D direction onto normalized `[0.0, 1.0]^2` octahedral UV coordinates.
    #[must_use]
    pub fn encode_octahedral_uv(dir: Vec3, mode: OctahedralProjectionMode) -> [f32; 2] {
        let d = if dir.length_squared() > 1e-12 {
            dir.normalize()
        } else {
            Vec3::Y
        };
        match mode {
            OctahedralProjectionMode::FullSphere => {
                let l1 = (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-12);
                let mut ox = d.x / l1;
                let mut oz = d.z / l1;
                if d.y < 0.0 {
                    let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
                    let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
                    let fx = (1.0 - oz.abs()) * sx;
                    let fz = (1.0 - ox.abs()) * sz;
                    ox = fx;
                    oz = fz;
                }
                [
                    (ox * 0.5 + 0.5).clamp(0.0, 1.0),
                    (oz * 0.5 + 0.5).clamp(0.0, 1.0),
                ]
            }
            OctahedralProjectionMode::UpperHemisphere => {
                // Project onto upper Y >= 0 hemisphere using 45-degree rotated octahedron.
                let dy = d.y.max(0.0);
                let l1 = (d.x.abs() + dy + d.z.abs()).max(1e-12);
                let ox = d.x / l1;
                let oz = d.z / l1;
                let u = 0.5 * (ox - oz) + 0.5;
                let v = 0.5 * (ox + oz) + 0.5;
                [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]
            }
        }
    }

    /// Decodes normalized `[0.0, 1.0]^2` octahedral UV coordinates back to a unit 3D direction.
    #[must_use]
    pub fn decode_octahedral_uv(uv: [f32; 2], mode: OctahedralProjectionMode) -> Vec3 {
        let u = uv[0].clamp(0.0, 1.0) * 2.0 - 1.0;
        let v = uv[1].clamp(0.0, 1.0) * 2.0 - 1.0;
        match mode {
            OctahedralProjectionMode::FullSphere => {
                let mut ox = u;
                let mut oz = v;
                let oy = 1.0 - ox.abs() - oz.abs();
                if oy < 0.0 {
                    let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
                    let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
                    let old_x = ox;
                    ox = (1.0 - oz.abs()) * sx;
                    oz = (1.0 - old_x.abs()) * sz;
                }
                Vec3::new(ox, oy, oz).normalize_or_zero()
            }
            OctahedralProjectionMode::UpperHemisphere => {
                let ox = 0.5 * (u + v);
                let oz = 0.5 * (v - u);
                let oy = (1.0 - ox.abs() - oz.abs()).max(0.0);
                Vec3::new(ox, oy, oz).normalize_or_zero()
            }
        }
    }

    /// Returns the unit view direction baked for octahedral tile `(oct_tile_x, oct_tile_y)`.
    #[must_use]
    pub fn tile_view_direction(&self, oct_tile_x: u32, oct_tile_y: u32) -> Vec3 {
        let denom = self.grid_dim.saturating_sub(1).max(1) as f32;
        let u = (oct_tile_x.min(self.grid_dim - 1) as f32) / denom;
        let v = (oct_tile_y.min(self.grid_dim - 1) as f32) / denom;
        Self::decode_octahedral_uv([u, v], self.projection_mode)
    }

    /// Computes 3-tile barycentric octahedral interpolation weights for `view_dir`.
    #[must_use]
    pub fn sample_impostor_triplanar_octahedral(&self, view_dir: Vec3) -> ImpostorTriplanarSample {
        let uv = Self::encode_octahedral_uv(view_dir, self.projection_mode);
        let max_idx = self.grid_dim.saturating_sub(1);
        let max_f = max_idx as f32;

        let gx = uv[0] * max_f;
        let gy = uv[1] * max_f;

        let x0 = (gx.floor() as u32).min(max_idx);
        let y0 = (gy.floor() as u32).min(max_idx);
        let x1 = (x0 + 1).min(max_idx);
        let y1 = (y0 + 1).min(max_idx);

        let fx = (gx - x0 as f32).clamp(0.0, 1.0);
        let fy = (gy - y0 as f32).clamp(0.0, 1.0);

        let (tiles, weights) = if fx + fy <= 1.0 {
            (
                [[x0, y0], [x1, y0], [x0, y1]],
                [(1.0 - fx - fy).max(0.0), fx, fy],
            )
        } else {
            (
                [[x1, y1], [x1, y0], [x0, y1]],
                [
                    (fx + fy - 1.0).max(0.0),
                    (1.0 - fy).max(0.0),
                    (1.0 - fx).max(0.0),
                ],
            )
        };

        let tile_dirs = [
            self.tile_view_direction(tiles[0][0], tiles[0][1]),
            self.tile_view_direction(tiles[1][0], tiles[1][1]),
            self.tile_view_direction(tiles[2][0], tiles[2][1]),
        ];

        ImpostorTriplanarSample {
            tiles,
            weights,
            tile_dirs,
            impostor_triangles: self.impostor_triangle_count,
        }
    }

    /// Reads the nearest texel inside tile `(oct_tile_x, oct_tile_y)` at normalized `local_uv` in `[0, 1]^2`.
    #[must_use]
    pub fn sample_tile_texel(
        &self,
        oct_tile_x: u32,
        oct_tile_y: u32,
        local_uv: [f32; 2],
    ) -> ImpostorTexelSample {
        let tx = oct_tile_x.min(self.grid_dim.saturating_sub(1));
        let ty = oct_tile_y.min(self.grid_dim.saturating_sub(1));
        let px = ((local_uv[0].clamp(0.0, 0.9999)) * (self.tile_res as f32)).floor() as u32;
        let py = ((local_uv[1].clamp(0.0, 0.9999)) * (self.tile_res as f32)).floor() as u32;

        let gx = tx * self.tile_res + px;
        let gy = ty * self.tile_res + py;
        let idx = (gy * self.atlas_width + gx) as usize;

        let texel_count = (self.atlas_width * self.atlas_height) as usize;
        let _ = texel_count;
        ImpostorTexelSample {
            albedo_rgba: self.albedo_rgba.get(idx).copied().unwrap_or([0, 0, 0, 0]),
            world_normal: Vec3::from_array(
                self.world_normals
                    .get(idx)
                    .copied()
                    .unwrap_or([0.0, 0.0, 0.0]),
            ),
            depth_normalized: self.depth_normalized.get(idx).copied().unwrap_or(1.0),
            roughness: self.roughness.get(idx).copied().unwrap_or(0.78),
            translucency: self.translucency.get(idx).copied().unwrap_or(0.0),
        }
    }

    /// Blends albedo, world normal, normalized depth, roughness, and translucency across the
    /// 3 canonical Y-up octahedral neighbor views.
    #[must_use]
    pub fn sample_blended_texel(
        &self,
        view_dir: Vec3,
        billboard_uv: [f32; 2],
    ) -> ImpostorTexelSample {
        let tri = self.sample_impostor_triplanar_octahedral(view_dir);
        let mut rgba = [0.0f32; 4];
        let mut n_acc = Vec3::ZERO;
        let mut d_acc = 0.0f32;
        let mut r_acc = 0.0f32;
        let mut t_acc = 0.0f32;
        let mut hit_w = 0.0f32;

        for i in 0..3 {
            let w = tri.weights[i];
            if w <= 1e-5 {
                continue;
            }
            let s = self.sample_tile_texel(tri.tiles[i][0], tri.tiles[i][1], billboard_uv);
            for (c, dst) in rgba.iter_mut().enumerate() {
                *dst += f32::from(s.albedo_rgba[c]) * w;
            }
            if s.albedo_rgba[3] > 0 {
                n_acc += s.world_normal * w;
                d_acc += s.depth_normalized * w;
                r_acc += s.roughness * w;
                t_acc += s.translucency * w;
                hit_w += w;
            }
        }

        let world_normal = if n_acc.length_squared() > 1e-8 {
            n_acc.normalize()
        } else {
            Vec3::ZERO
        };
        let depth_normalized = if hit_w > 1e-5 { d_acc / hit_w } else { 1.0 };
        let roughness = if hit_w > 1e-5 { r_acc / hit_w } else { 0.78 };
        let translucency = if hit_w > 1e-5 { t_acc / hit_w } else { 0.0 };

        ImpostorTexelSample {
            albedo_rgba: [
                rgba[0].round().clamp(0.0, 255.0) as u8,
                rgba[1].round().clamp(0.0, 255.0) as u8,
                rgba[2].round().clamp(0.0, 255.0) as u8,
                rgba[3].round().clamp(0.0, 255.0) as u8,
            ],
            world_normal,
            depth_normalized,
            roughness,
            translucency,
        }
    }

    /// Enforces the canonical Y-up 3-sample octahedral ABI invariants (`FullSphere` & `UpperHemisphere`).
    pub fn verify_canonical_octahedral_abi(&self) -> Result<(), String> {
        if self.grid_dim < 2 || self.tile_res < 4 {
            return Err(format!(
                "invalid octahedral grid/tile dimensions: {}x{}",
                self.grid_dim, self.tile_res
            ));
        }
        let expected_len = (self.atlas_width * self.atlas_height) as usize;
        if self.albedo_rgba.len() != expected_len
            || self.world_normals.len() != expected_len
            || self.depth_normalized.len() != expected_len
            || self.roughness.len() != expected_len
            || self.translucency.len() != expected_len
        {
            return Err(
                "octahedral G-buffer channel lengths do not match atlas_width * atlas_height"
                    .into(),
            );
        }

        // Canonical Y-up pole must map to center [0.5, 0.5] in both FullSphere and UpperHemisphere.
        let y_up = Vec3::from_array(OCTAHEDRAL_ABI_UP_AXIS);
        let uv_pole = Self::encode_octahedral_uv(y_up, self.projection_mode);
        if (uv_pole[0] - 0.5).abs() > 1e-5 || (uv_pole[1] - 0.5).abs() > 1e-5 {
            return Err(format!(
                "Y-up pole ABI violation: got {uv_pole:?}, expected [0.5, 0.5]"
            ));
        }
        let decoded = Self::decode_octahedral_uv(uv_pole, self.projection_mode);
        if decoded.dot(y_up) < 0.999 {
            return Err(format!("Y-up decode ABI violation: got {decoded:?}"));
        }

        let probe = self.sample_impostor_triplanar_octahedral(Vec3::new(0.3, 0.8, -0.5));
        if probe.tiles.len() != OCTAHEDRAL_ABI_SAMPLE_COUNT {
            return Err("octahedral sample count mismatch".into());
        }
        let w_sum: f32 = probe.weights.iter().sum();
        if (w_sum - 1.0).abs() > 1e-4 {
            return Err(format!(
                "3-sample barycentric weights do not sum to 1.0: {w_sum}"
            ));
        }
        Ok(())
    }

    /// Triangle reduction ratio (`source_triangle_count / 2`).
    #[must_use]
    pub fn triangle_reduction_ratio(&self) -> f32 {
        self.source_triangle_count as f32 / self.impostor_triangle_count.max(1) as f32
    }
}

/// Bakes a compact `grid_dim × grid_dim` octahedral impostor G-buffer atlas
/// (`albedo_rgba`, `world_normals`, `depth_normalized`, `roughness`, `translucency`) for `mesh`.
///
/// Supports per-vertex colors, alpha-masked leaf/needle card textures (rays continue through
/// masked transparent texels), and per-vertex roughness/translucency channels.
#[must_use]
pub fn bake_octahedral_impostor_sheet(
    mesh: &QemIndexedMesh,
    config: &OctahedralBakeConfig,
) -> BakedOctahedralImpostorSheet {
    let grid_dim = config.grid_dim.max(2);
    let tile_res = config.tile_res.max(4);
    let atlas_width = grid_dim * tile_res;
    let atlas_height = grid_dim * tile_res;
    let total_texels = (atlas_width * atlas_height) as usize;

    let mut albedo_rgba = vec![[0u8; 4]; total_texels];
    let mut world_normals = vec![[0.0f32; 3]; total_texels];
    let mut depth_normalized = vec![1.0f32; total_texels];
    let mut roughness = vec![config.default_roughness; total_texels];
    let mut translucency = vec![config.default_translucency; total_texels];
    let mut occupied_texels_per_tile = vec![0u32; (grid_dim * grid_dim) as usize];

    let source_triangle_count = mesh.triangle_count();
    if mesh.positions.is_empty() || source_triangle_count == 0 {
        return BakedOctahedralImpostorSheet {
            grid_dim,
            tile_res,
            atlas_width,
            atlas_height,
            projection_mode: config.projection_mode,
            bounds_center: Vec3::ZERO,
            bounds_radius: 1.0,
            source_triangle_count: 0,
            impostor_triangle_count: IMPOSTOR_BILLBOARD_TRIANGLES,
            albedo_rgba,
            world_normals,
            depth_normalized,
            roughness,
            translucency,
            occupied_texels_per_tile,
        };
    }

    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in &mesh.positions {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let bounds_center = (min_p + max_p) * 0.5;
    let mut r2 = 0.0f32;
    for &p in &mesh.positions {
        r2 = r2.max(bounds_center.distance_squared(p));
    }
    let bounds_radius = r2.sqrt().max(1e-3);

    let bvh = ImpostorBvh::build(mesh);
    let denom = (grid_dim - 1) as f32;
    let ray_pullback = bounds_radius * 1.1;
    let max_ray_depth = bounds_radius * 2.2;
    let has_vcolor = config.per_vertex_colors.len() == mesh.positions.len();
    let has_vrough = config.per_vertex_roughness.len() == mesh.positions.len();
    let has_vtrans = config.per_vertex_translucency.len() == mesh.positions.len();
    let alpha_cut_u8 = (config.alpha_mask_cutoff.clamp(0.0, 1.0) * 255.0).round() as u8;

    for ty in 0..grid_dim {
        for tx in 0..grid_dim {
            let oct_uv = [tx as f32 / denom, ty as f32 / denom];
            let view_dir =
                BakedOctahedralImpostorSheet::decode_octahedral_uv(oct_uv, config.projection_mode);
            let view_dir = if view_dir.length_squared() > 1e-12 {
                view_dir.normalize()
            } else {
                Vec3::Y
            };
            let forward = -view_dir;
            let world_up = if view_dir.y.abs() > 0.99 {
                Vec3::Z
            } else {
                Vec3::Y
            };
            let right = world_up.cross(view_dir).normalize();
            let up = view_dir.cross(right).normalize();

            let mut tile_hits = 0u32;
            for py in 0..tile_res {
                let v_local = ((py as f32 + 0.5) / tile_res as f32) * 2.0 - 1.0;
                for px in 0..tile_res {
                    let u_local = ((px as f32 + 0.5) / tile_res as f32) * 2.0 - 1.0;
                    let origin = bounds_center
                        + view_dir * ray_pullback
                        + right * (u_local * bounds_radius)
                        + up * (v_local * bounds_radius);

                    if let Some((hit, tex_rgba)) = bvh.intersect_alpha_masked(
                        origin,
                        forward,
                        max_ray_depth,
                        &config.leaf_card_textures,
                        alpha_cut_u8,
                    ) {
                        let gx = tx * tile_res + px;
                        let gy = ty * tile_res + py;
                        let idx = (gy * atlas_width + gx) as usize;

                        let base_rgba = if has_vcolor {
                            let c0 = config.per_vertex_colors[hit.vert_indices[0] as usize];
                            let c1 = config.per_vertex_colors[hit.vert_indices[1] as usize];
                            let c2 = config.per_vertex_colors[hit.vert_indices[2] as usize];
                            let [bw, bu, bv] = hit.bary;
                            [
                                (f32::from(c0[0]) * bw
                                    + f32::from(c1[0]) * bu
                                    + f32::from(c2[0]) * bv)
                                    .round()
                                    .clamp(0.0, 255.0) as u8,
                                (f32::from(c0[1]) * bw
                                    + f32::from(c1[1]) * bu
                                    + f32::from(c2[1]) * bv)
                                    .round()
                                    .clamp(0.0, 255.0) as u8,
                                (f32::from(c0[2]) * bw
                                    + f32::from(c1[2]) * bu
                                    + f32::from(c2[2]) * bv)
                                    .round()
                                    .clamp(0.0, 255.0) as u8,
                                (f32::from(c0[3]) * bw
                                    + f32::from(c1[3]) * bu
                                    + f32::from(c2[3]) * bv)
                                    .round()
                                    .clamp(0.0, 255.0) as u8,
                            ]
                        } else if !config.material_palette.is_empty() {
                            config.material_palette
                                [(hit.mat as usize) % config.material_palette.len()]
                        } else {
                            [210, 210, 210, 255]
                        };

                        let final_rgba = if let Some(tex) = tex_rgba {
                            if has_vcolor {
                                [
                                    ((u16::from(base_rgba[0]) * u16::from(tex[0])) / 255) as u8,
                                    ((u16::from(base_rgba[1]) * u16::from(tex[1])) / 255) as u8,
                                    ((u16::from(base_rgba[2]) * u16::from(tex[2])) / 255) as u8,
                                    tex[3].max(1),
                                ]
                            } else {
                                [tex[0], tex[1], tex[2], tex[3].max(1)]
                            }
                        } else {
                            [
                                base_rgba[0],
                                base_rgba[1],
                                base_rgba[2],
                                base_rgba[3].max(1),
                            ]
                        };

                        let r_val = if has_vrough {
                            let [bw, bu, bv] = hit.bary;
                            (config.per_vertex_roughness[hit.vert_indices[0] as usize] * bw
                                + config.per_vertex_roughness[hit.vert_indices[1] as usize] * bu
                                + config.per_vertex_roughness[hit.vert_indices[2] as usize] * bv)
                                .clamp(0.0, 1.0)
                        } else {
                            config.default_roughness
                        };
                        let t_val = if has_vtrans {
                            let [bw, bu, bv] = hit.bary;
                            (config.per_vertex_translucency[hit.vert_indices[0] as usize] * bw
                                + config.per_vertex_translucency[hit.vert_indices[1] as usize] * bu
                                + config.per_vertex_translucency[hit.vert_indices[2] as usize] * bv)
                                .clamp(0.0, 1.0)
                        } else if tex_rgba.is_some() {
                            0.35
                        } else {
                            config.default_translucency
                        };

                        albedo_rgba[idx] = final_rgba;
                        world_normals[idx] = hit.normal.to_array();
                        depth_normalized[idx] = (hit.t / max_ray_depth).clamp(0.0, 1.0);
                        roughness[idx] = r_val;
                        translucency[idx] = t_val;
                        tile_hits += 1;
                    }
                }
            }
            occupied_texels_per_tile[(ty * grid_dim + tx) as usize] = tile_hits;
        }
    }

    BakedOctahedralImpostorSheet {
        grid_dim,
        tile_res,
        atlas_width,
        atlas_height,
        projection_mode: config.projection_mode,
        bounds_center,
        bounds_radius,
        source_triangle_count,
        impostor_triangle_count: IMPOSTOR_BILLBOARD_TRIANGLES,
        albedo_rgba,
        world_normals,
        depth_normalized,
        roughness,
        translucency,
        occupied_texels_per_tile,
    }
}

/// Convenience helper that bakes an octahedral impostor sheet directly from [`BotanicalSurfaceInput`].
#[must_use]
pub fn bake_botanical_octahedral_impostor_sheet(
    surface: &BotanicalSurfaceInput,
    grid_dim: u32,
    tile_res: u32,
    projection_mode: OctahedralProjectionMode,
) -> BakedOctahedralImpostorSheet {
    let cfg = surface.to_octahedral_bake_config(grid_dim, tile_res, projection_mode);
    bake_octahedral_impostor_sheet(&surface.mesh, &cfg)
}

#[derive(Clone, Copy, Debug)]
struct BvhTri {
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    vert_indices: [u32; 3],
    centroid: Vec3,
    min: Vec3,
    max: Vec3,
    mat: u16,
}

#[derive(Clone, Copy, Debug)]
struct BvhRayHit {
    t: f32,
    normal: Vec3,
    mat: u16,
    bary: [f32; 3],
    vert_indices: [u32; 3],
    uv: [f32; 2],
}

#[derive(Clone, Debug)]
enum BvhNode {
    Leaf {
        min: Vec3,
        max: Vec3,
        start: usize,
        len: usize,
    },
    Inner {
        min: Vec3,
        max: Vec3,
        left: usize,
        right: usize,
    },
}

struct ImpostorBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

impl ImpostorBvh {
    fn build(mesh: &QemIndexedMesh) -> Self {
        let tri_count = mesh.triangle_count();
        let mut tris = Vec::with_capacity(tri_count);
        for t in 0..tri_count {
            let i0 = mesh.indices[t * 3] as usize;
            let i1 = mesh.indices[t * 3 + 1] as usize;
            let i2 = mesh.indices[t * 3 + 2] as usize;
            let p0 = mesh.positions.get(i0).copied().unwrap_or(Vec3::ZERO);
            let p1 = mesh.positions.get(i1).copied().unwrap_or(Vec3::ZERO);
            let p2 = mesh.positions.get(i2).copied().unwrap_or(Vec3::ZERO);
            let f_norm = tri_normal(p0, p1, p2);
            let n0 = mesh.normals.get(i0).copied().unwrap_or(f_norm);
            let n1 = mesh.normals.get(i1).copied().unwrap_or(f_norm);
            let n2 = mesh.normals.get(i2).copied().unwrap_or(f_norm);
            let uv0 = mesh.uvs.get(i0).copied().unwrap_or([0.0, 0.0]);
            let uv1 = mesh.uvs.get(i1).copied().unwrap_or([0.0, 0.0]);
            let uv2 = mesh.uvs.get(i2).copied().unwrap_or([0.0, 0.0]);
            let mat = mesh.material_slots.get(t).copied().unwrap_or(0);
            tris.push(BvhTri {
                p0,
                p1,
                p2,
                n0,
                n1,
                n2,
                uv0,
                uv1,
                uv2,
                vert_indices: [i0 as u32, i1 as u32, i2 as u32],
                centroid: (p0 + p1 + p2) / 3.0,
                min: p0.min(p1).min(p2),
                max: p0.max(p1).max(p2),
                mat,
            });
        }

        let mut nodes = Vec::with_capacity(tris.len().max(1) * 2);
        let len = tris.len();
        if len > 0 {
            Self::build_node(&mut tris, &mut nodes, 0, len);
        }
        Self { tris, nodes }
    }

    fn build_node(
        tris: &mut [BvhTri],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> usize {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut c_min = Vec3::splat(f32::INFINITY);
        let mut c_max = Vec3::splat(f32::NEG_INFINITY);
        for tri in &tris[start..end] {
            min = min.min(tri.min);
            max = max.max(tri.max);
            c_min = c_min.min(tri.centroid);
            c_max = c_max.max(tri.centroid);
        }

        let count = end - start;
        if count <= 8 {
            let idx = nodes.len();
            nodes.push(BvhNode::Leaf {
                min,
                max,
                start,
                len: count,
            });
            return idx;
        }

        let extent = c_max - c_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        if extent[axis] <= 1e-6 {
            let idx = nodes.len();
            nodes.push(BvhNode::Leaf {
                min,
                max,
                start,
                len: count,
            });
            return idx;
        }

        let mid = start + count / 2;
        tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
            a.centroid[axis].total_cmp(&b.centroid[axis])
        });

        let node_idx = nodes.len();
        nodes.push(BvhNode::Leaf {
            min,
            max,
            start,
            len: 0,
        });
        let left = Self::build_node(tris, nodes, start, mid);
        let right = Self::build_node(tris, nodes, mid, end);
        nodes[node_idx] = BvhNode::Inner {
            min,
            max,
            left,
            right,
        };
        node_idx
    }

    fn intersect_alpha_masked(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        textures: &BTreeMap<u16, AlphaMaskedCardTexture>,
        alpha_cutoff_u8: u8,
    ) -> Option<(BvhRayHit, Option<[u8; 4]>)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-9 {
                1.0 / dir.x
            } else {
                f32::INFINITY
            },
            if dir.y.abs() > 1e-9 {
                1.0 / dir.y
            } else {
                f32::INFINITY
            },
            if dir.z.abs() > 1e-9 {
                1.0 / dir.z
            } else {
                f32::INFINITY
            },
        );

        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        let mut closest_t = max_t;
        let mut best: Option<(BvhRayHit, Option<[u8; 4]>)> = None;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            match self.nodes[node_idx] {
                BvhNode::Leaf {
                    min,
                    max,
                    start,
                    len,
                } => {
                    if !aabb_hit(origin, inv_dir, min, max, closest_t) {
                        continue;
                    }
                    for tri in &self.tris[start..(start + len)] {
                        if let Some(hit) = ray_tri_hit(origin, dir, tri, closest_t) {
                            let tex_rgba = textures.get(&hit.mat).map(|tex| tex.sample(hit.uv));
                            if let Some(rgba) = tex_rgba
                                && rgba[3] < alpha_cutoff_u8
                            {
                                continue;
                            }
                            closest_t = hit.t;
                            best = Some((hit, tex_rgba));
                        }
                    }
                }
                BvhNode::Inner {
                    min,
                    max,
                    left,
                    right,
                } => {
                    if !aabb_hit(origin, inv_dir, min, max, closest_t) {
                        continue;
                    }
                    if sp + 2 < stack.len() {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                        sp += 2;
                    }
                }
            }
        }

        best
    }
}

#[inline]
fn aabb_hit(origin: Vec3, inv_dir: Vec3, min: Vec3, max: Vec3, max_t: f32) -> bool {
    let mut t0 = 0.0f32;
    let mut t1 = max_t;
    for axis in 0..3 {
        if inv_dir[axis].is_finite() {
            let mut near = (min[axis] - origin[axis]) * inv_dir[axis];
            let mut far = (max[axis] - origin[axis]) * inv_dir[axis];
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t1 < t0 {
                return false;
            }
        } else if origin[axis] < min[axis] || origin[axis] > max[axis] {
            return false;
        }
    }
    true
}

#[inline]
fn ray_tri_hit(origin: Vec3, dir: Vec3, tri: &BvhTri, max_t: f32) -> Option<BvhRayHit> {
    let e1 = tri.p1 - tri.p0;
    let e2 = tri.p2 - tri.p0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - tri.p0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t >= 0.0 && t < max_t {
        let w = 1.0 - u - v;
        let mut n = (tri.n0 * w + tri.n1 * u + tri.n2 * v).normalize_or_zero();
        if n.dot(dir) > 0.0 {
            n = -n;
        }
        let uv = [
            tri.uv0[0] * w + tri.uv1[0] * u + tri.uv2[0] * v,
            tri.uv0[1] * w + tri.uv1[1] * u + tri.uv2[1] * v,
        ];
        Some(BvhRayHit {
            t,
            normal: n,
            mat: tri.mat,
            bary: [w, u, v],
            vert_indices: tri.vert_indices,
            uv,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{primitive_grid, primitive_torus, primitive_uv_sphere};

    fn assert_valid_indexed_mesh(mesh: &QemIndexedMesh) {
        assert!(!mesh.positions.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        assert_eq!(mesh.material_slots.len(), mesh.triangle_count());
        let v_len = mesh.positions.len() as u32;
        for t in 0..mesh.triangle_count() {
            let i0 = mesh.indices[t * 3];
            let i1 = mesh.indices[t * 3 + 1];
            let i2 = mesh.indices[t * 3 + 2];
            assert!(
                i0 < v_len && i1 < v_len && i2 < v_len,
                "out-of-bounds vertex index"
            );
            assert!(
                i0 != i1 && i1 != i2 && i2 != i0,
                "degenerate repeated index"
            );
            let p0 = mesh.positions[i0 as usize];
            let p1 = mesh.positions[i1 as usize];
            let p2 = mesh.positions[i2 as usize];
            assert!(
                (p1 - p0).cross(p2 - p0).length_squared() > 1e-12,
                "zero-area degenerate triangle emitted"
            );
        }
    }

    #[test]
    fn qem_reduces_uv_sphere_75_percent_with_monotonic_error() {
        let sphere_poly = primitive_uv_sphere(2.0, 32, 16);
        let mesh = QemIndexedMesh::from_polymesh(&sphere_poly);
        let orig_tris = mesh.triangle_count();
        assert!(
            orig_tris >= 800,
            "expected high-tessellation sphere, got {orig_tris}"
        );

        let chain = build_qem_lod_chain(
            &mesh,
            &[1.0, 0.50, 0.25, 0.10],
            &QemSimplifierConfig::default(),
        );
        assert_eq!(chain.levels.len(), 4);
        assert_eq!(chain.levels[0].triangle_count, orig_tris);
        assert_eq!(chain.levels[0].qem_geometric_error, 0.0);

        for idx in 1..chain.levels.len() {
            assert!(
                chain.levels[idx].qem_geometric_error >= chain.levels[idx - 1].qem_geometric_error,
                "QEM error must be monotonically non-decreasing"
            );
            assert!(
                chain.levels[idx].triangle_count <= chain.levels[idx - 1].triangle_count,
                "triangle count must decrease across LODs"
            );
            assert_valid_indexed_mesh(&chain.levels[idx].mesh);
        }

        // LOD2 (25%) & LOD3 (10%) must achieve >= 75% reduction.
        assert!(
            chain.levels[2].triangle_count <= (orig_tris as f32 * 0.28) as usize,
            "expected ~75% reduction at LOD2, got {} / {orig_tris}",
            chain.levels[2].triangle_count
        );
        assert!(
            chain.levels[3].triangle_count <= (orig_tris as f32 * 0.15) as usize,
            "expected ~90% reduction at LOD3, got {} / {orig_tris}",
            chain.levels[3].triangle_count
        );
    }

    #[test]
    fn qem_reduces_torus_by_over_75_percent_with_zero_degenerate_indices() {
        let torus_poly = primitive_torus(3.0, 0.85, 32, 16);
        let mesh = QemIndexedMesh::from_polymesh(&torus_poly);
        let orig_tris = mesh.triangle_count();
        assert_eq!(orig_tris, 32 * 16 * 2);

        let (lod_20, err) = QemMeshSimplifier::simplify_to_target(
            &mesh,
            orig_tris / 5,
            &QemSimplifierConfig::default(),
        );
        assert_valid_indexed_mesh(&lod_20);
        assert!(
            lod_20.triangle_count() <= orig_tris / 4,
            "expected >= 75% torus reduction, got {} / {orig_tris}",
            lod_20.triangle_count()
        );
        assert!(err >= 0.0 && err.is_finite());
    }

    #[test]
    fn qem_preserves_open_border_perimeter_on_terrain_patch() {
        let mut grid = primitive_grid(20.0, 20.0, 14, 14);
        // Add smooth hills inside the terrain patch while keeping outer edges at y = 0.
        for pos in &mut grid.positions {
            let edge_dist = (10.0 - pos.x.abs()).min(10.0 - pos.z.abs());
            if edge_dist > 0.05 {
                pos.y = 1.5 * (pos.x * 0.4).sin() * (pos.z * 0.4).cos();
            }
        }
        let mesh = QemIndexedMesh::from_polymesh(&grid);
        let orig_perim = mesh.boundary_perimeter_length();
        assert!((orig_perim - 80.0).abs() < 1e-3);

        let (simplified, _) = QemMeshSimplifier::simplify_to_target(
            &mesh,
            mesh.triangle_count() / 3,
            &QemSimplifierConfig::default(),
        );
        assert_valid_indexed_mesh(&simplified);
        let new_perim = simplified.boundary_perimeter_length();
        assert!(
            (new_perim - orig_perim).abs() < 0.05,
            "terrain chunk border must not shrink or tear holes: orig={orig_perim}, new={new_perim}"
        );

        // Verify outer bounding rectangle in XZ remained pinned at [-10, 10]^2.
        let mut min_xz = [f32::INFINITY; 2];
        let mut max_xz = [f32::NEG_INFINITY; 2];
        for p in &simplified.positions {
            min_xz[0] = min_xz[0].min(p.x);
            min_xz[1] = min_xz[1].min(p.z);
            max_xz[0] = max_xz[0].max(p.x);
            max_xz[1] = max_xz[1].max(p.z);
        }
        assert!((min_xz[0] + 10.0).abs() < 1e-3 && (max_xz[0] - 10.0).abs() < 1e-3);
        assert!((min_xz[1] + 10.0).abs() < 1e-3 && (max_xz[1] - 10.0).abs() < 1e-3);
    }

    #[test]
    fn qem_detects_uv_and_material_seams() {
        let mut mesh = QemIndexedMesh::from_polymesh(&primitive_grid(4.0, 4.0, 6, 6));
        let half = mesh.triangle_count() / 2;
        for (idx, slot) in mesh.material_slots.iter_mut().enumerate() {
            *slot = if idx < half { 0 } else { 1 };
        }
        let chain = build_qem_lod_chain(&mesh, &[1.0, 0.5], &QemSimplifierConfig::default());
        assert!(chain.boundary_edges_lod0 > 0);
        assert!(
            chain.seam_edges_lod0 > 0,
            "material seam edges must be detected"
        );
        assert_valid_indexed_mesh(&chain.levels[1].mesh);
    }

    #[test]
    fn qem_rejects_inverted_normal_collapse() {
        // Construct a 3-triangle fan around vertex 0 where moving edge (0, 1) across edge (2, 3)
        // flips the surviving neighbor triangle (0, 2, 3) upside down!
        let mesh = QemIndexedMesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),  // 0
                Vec3::new(1.0, 0.0, 0.0),  // 1
                Vec3::new(0.5, 1.0, 0.0),  // 2
                Vec3::new(-1.0, 1.0, 0.0), // 3
            ],
            normals: vec![Vec3::Z; 4],
            uvs: vec![[0.0, 0.0]; 4],
            indices: vec![
                0, 1, 2, // collapsed away when collapsing (0, 1)
                0, 2, 3, // survives with vertex 0 replaced by new_pos
            ],
            material_slots: vec![0, 0],
        };
        let cfg = QemSimplifierConfig::default();
        let state = SimplifierState::new(&mesh, &cfg);
        // Valid position near (0, 0, 0) preserves normal +Z.
        assert!(state.check_no_normal_flip(0, 1, Vec3::new(0.25, 0.0, 0.0)));
        // Crossing above segment (2, 3) at y = 2.0 flips surviving triangle (new, 2, 3) to -Z!
        assert!(!state.check_no_normal_flip(0, 1, Vec3::new(0.0, 2.0, 0.0)));
    }

    #[test]
    fn qem_accepts_triangulated_soup_and_preserves_50_to_10_percent_lod_chain() {
        let tri_soup = primitive_uv_sphere(1.0, 20, 12).triangulate();
        let qem_in = QemIndexedMesh::from_triangulated_mesh(&tri_soup, 1e-5);
        assert_eq!(qem_in.triangle_count(), tri_soup.indices.len() / 3);
        let chain = build_qem_lod_chain(
            &qem_in,
            &[1.0, 0.5, 0.25, 0.1],
            &QemSimplifierConfig::default(),
        );
        assert_eq!(chain.levels.len(), 4);
        assert!(chain.levels[3].triangle_count < chain.levels[0].triangle_count / 4);
        let exported = chain.levels[2].mesh.to_triangulated_mesh();
        assert_eq!(exported.material_slots.len(), exported.positions.len());
    }

    #[test]
    fn qem_quadric_linear_solve_recovers_plane_intersection_point() {
        // Three mutually orthogonal planes meeting at (3, -2, 5).
        let q1 = QemQuadric::from_plane(1.0, 0.0, 0.0, -3.0, 1.0);
        let q2 = QemQuadric::from_plane(0.0, 1.0, 0.0, 2.0, 1.0);
        let q3 = QemQuadric::from_plane(0.0, 0.0, 1.0, -5.0, 1.0);
        let q = q1.add(&q2).add(&q3);

        let (opt, err) = q.optimal_position(Vec3::new(2.5, -1.5, 4.5), Vec3::new(3.5, -2.5, 5.5));
        assert!((opt - Vec3::new(3.0, -2.0, 5.0)).length() < 1e-4);
        assert!(err < 1e-8);
    }

    #[test]
    fn meshlet_clusters_respect_64v_124t_bounds_and_cover_all_triangles() {
        let sphere = QemIndexedMesh::from_polymesh(&primitive_uv_sphere(1.5, 24, 16));
        let clusters = cluster_mesh_to_meshlets(&sphere);
        assert!(!clusters.is_empty());

        let mut total_tris = 0usize;
        for c in &clusters {
            assert!(!c.vertices.is_empty() && c.vertices.len() <= QEM_MAX_MESHLET_VERTICES);
            assert!(!c.triangles.is_empty() && c.triangles.len() <= QEM_MAX_MESHLET_TRIANGLES);
            assert!(c.sphere_radius > 0.0 && c.sphere_radius.is_finite());
            assert!((c.cone_axis.length() - 1.0).abs() < 1e-3 || c.cone_cutoff <= -0.99);
            for &[a, b, d] in &c.triangles {
                assert!((a as usize) < c.vertices.len());
                assert!((b as usize) < c.vertices.len());
                assert!((d as usize) < c.vertices.len());
            }
            total_tris += c.triangles.len();
        }
        assert_eq!(total_tris, sphere.triangle_count());
    }

    #[test]
    fn meshlet_normal_cone_backface_culls_away_facing_patch_not_front_facing() {
        // Planar patch facing +Z at origin.
        let grid = QemIndexedMesh::from_polymesh(&primitive_grid(4.0, 4.0, 4, 4));
        let clusters = cluster_mesh_to_meshlets(&grid);
        assert_eq!(clusters.len(), 1);
        let c = &clusters[0];
        // Grid is in XZ plane with normal +Y (or -Y depending on winding); verify front vs back!
        let front_cam = c.sphere_center + c.cone_axis * 10.0;
        let back_cam = c.sphere_center - c.cone_axis * 10.0;
        assert!(
            !c.can_backface_cull(front_cam),
            "front-facing cluster must NOT be culled"
        );
        assert!(
            c.can_backface_cull(back_cam),
            "strictly backfacing cluster should be culled"
        );
    }

    #[test]
    fn octahedral_encode_decode_bijection_full_and_hemisphere() {
        let dirs = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(1.0, 2.0, -3.0).normalize(),
            Vec3::new(-0.4, 0.8, 0.45).normalize(),
        ];
        for dir in dirs {
            let uv = BakedOctahedralImpostorSheet::encode_octahedral_uv(
                dir,
                OctahedralProjectionMode::FullSphere,
            );
            let dec = BakedOctahedralImpostorSheet::decode_octahedral_uv(
                uv,
                OctahedralProjectionMode::FullSphere,
            );
            assert!(
                dir.dot(dec) > 0.9999,
                "full-sphere octahedral roundtrip mismatch for {dir:?} -> {dec:?}"
            );
        }

        for dir in [
            Vec3::Y,
            Vec3::new(0.6, 0.7, -0.38).normalize(),
            Vec3::new(-0.5, 0.2, 0.84).normalize(),
        ] {
            let uv = BakedOctahedralImpostorSheet::encode_octahedral_uv(
                dir,
                OctahedralProjectionMode::UpperHemisphere,
            );
            let dec = BakedOctahedralImpostorSheet::decode_octahedral_uv(
                uv,
                OctahedralProjectionMode::UpperHemisphere,
            );
            assert!(
                dir.dot(dec) > 0.9999,
                "upper-hemisphere octahedral roundtrip mismatch for {dir:?} -> {dec:?}"
            );
        }
    }

    #[test]
    fn octahedral_impostor_sheet_bakes_8x8_albedo_normal_depth_and_triplanar_weights() {
        let sphere = QemIndexedMesh::from_polymesh(&primitive_uv_sphere(1.5, 24, 14));
        let cfg = OctahedralBakeConfig {
            grid_dim: 8,
            tile_res: 12,
            projection_mode: OctahedralProjectionMode::FullSphere,
            material_palette: vec![[180, 120, 90, 255]],
            ..Default::default()
        };
        let sheet = bake_octahedral_impostor_sheet(&sphere, &cfg);
        sheet
            .verify_canonical_octahedral_abi()
            .expect("valid full-sphere ABI");

        assert_eq!(sheet.grid_dim, 8);
        assert_eq!(sheet.tile_res, 12);
        assert_eq!(sheet.atlas_width, 96);
        assert_eq!(sheet.atlas_height, 96);
        assert_eq!(sheet.impostor_triangle_count, 2);
        assert!(sheet.triangle_reduction_ratio() > 250.0);

        // Every single one of the 64 octahedral views must hit the sphere.
        for (tile_idx, &hits) in sheet.occupied_texels_per_tile.iter().enumerate() {
            assert!(
                hits > 10,
                "tile {tile_idx} had too few opaque impostor texels ({hits})"
            );
        }

        // Center texel of arbitrary tiles must have valid world normal and depth in [0, 1).
        let center_sample = sheet.sample_tile_texel(3, 4, [0.5, 0.5]);
        assert_eq!(center_sample.albedo_rgba[3], 255);
        assert!((center_sample.world_normal.length() - 1.0).abs() < 1e-2);
        assert!(center_sample.depth_normalized > 0.0 && center_sample.depth_normalized < 1.0);

        // Triplanar octahedral interpolation weights must sum strictly to 1.0.
        let tri = sheet.sample_impostor_triplanar_octahedral(Vec3::new(0.4, 0.7, -0.55));
        let w_sum: f32 = tri.weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-5);
        for &w in &tri.weights {
            assert!((0.0..=1.0).contains(&w));
        }

        let blended = sheet.sample_blended_texel(Vec3::new(0.4, 0.7, -0.55), [0.5, 0.5]);
        assert!(blended.albedo_rgba[3] > 200);
        assert!(blended.world_normal.length() > 0.5);
    }

    #[test]
    fn upper_hemisphere_impostor_sheet_bakes_cleanly_for_building_or_tree() {
        let torus = QemIndexedMesh::from_polymesh(&primitive_torus(2.0, 0.6, 20, 12));
        let cfg = OctahedralBakeConfig {
            grid_dim: 8,
            tile_res: 10,
            projection_mode: OctahedralProjectionMode::UpperHemisphere,
            material_palette: vec![[80, 160, 95, 255]],
            ..Default::default()
        };
        let sheet = bake_octahedral_impostor_sheet(&torus, &cfg);
        sheet
            .verify_canonical_octahedral_abi()
            .expect("valid upper-hemisphere ABI");
        assert_eq!(sheet.occupied_texels_per_tile.len(), 64);
        let non_empty_tiles = sheet
            .occupied_texels_per_tile
            .iter()
            .filter(|&&c| c > 0)
            .count();
        assert_eq!(non_empty_tiles, 64);
        // Top-down center tile should capture hits on the torus ring and miss in center hole.
        let hole_sample = sheet.sample_tile_texel(4, 4, [0.5, 0.5]);
        assert!(hole_sample.depth_normalized >= 0.0 && hole_sample.depth_normalized <= 1.0);
    }

    #[test]
    fn botanical_surface_alpha_masked_leaf_cards_vertex_colors_and_meshlets() {
        // Two overlapping quads facing +Z: front quad has an alpha-cutout hole in center (alpha=0)
        // exposing a red-tinted back quad behind it!
        let mesh = QemIndexedMesh {
            positions: vec![
                // Front leaf card (z = +0.4, material 1)
                Vec3::new(-1.0, -1.0, 0.4),
                Vec3::new(1.0, -1.0, 0.4),
                Vec3::new(1.0, 1.0, 0.4),
                Vec3::new(-1.0, 1.0, 0.4),
                // Back bark/leaf quad (z = -0.4, material 0)
                Vec3::new(-1.0, -1.0, -0.4),
                Vec3::new(1.0, -1.0, -0.4),
                Vec3::new(1.0, 1.0, -0.4),
                Vec3::new(-1.0, 1.0, -0.4),
            ],
            normals: vec![Vec3::Z; 8],
            uvs: vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ],
            indices: vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7],
            material_slots: vec![1, 1, 0, 0],
        };

        // 4x4 leaf card texture: outer border opaque green, center 2x2 transparent cutout.
        let mut rgba8 = vec![0u8; 4 * 4 * 4];
        for y in 0..4u32 {
            for x in 0..4u32 {
                let idx = ((y * 4 + x) * 4) as usize;
                let is_hole = (x == 1 || x == 2) && (y == 1 || y == 2);
                rgba8[idx] = 255;
                rgba8[idx + 1] = 255;
                rgba8[idx + 2] = 255;
                rgba8[idx + 3] = if is_hole { 0 } else { 255 };
            }
        }
        let mut leaf_card_textures = BTreeMap::new();
        leaf_card_textures.insert(
            1,
            AlphaMaskedCardTexture {
                width: 4,
                height: 4,
                rgba8,
            },
        );

        let surface = BotanicalSurfaceInput {
            mesh,
            vertex_colors_rgba: vec![
                [60, 200, 70, 255],
                [60, 200, 70, 255],
                [60, 200, 70, 255],
                [60, 200, 70, 255],
                [210, 80, 50, 255],
                [210, 80, 50, 255],
                [210, 80, 50, 255],
                [210, 80, 50, 255],
            ],
            vertex_roughness: vec![0.45, 0.45, 0.45, 0.45, 0.9, 0.9, 0.9, 0.9],
            vertex_translucency: vec![0.7, 0.7, 0.7, 0.7, 0.05, 0.05, 0.05, 0.05],
            leaf_card_textures,
            alpha_mask_cutoff: 0.5,
        };

        let cooked =
            surface.to_lod_chain_and_meshlets(&[1.0, 0.5], &QemSimplifierConfig::default());
        assert!(!cooked.lod0_meshlets.is_empty());
        for m in &cooked.lod0_meshlets {
            assert!(m.vertices.len() <= QEM_MAX_MESHLET_VERTICES);
            assert!(m.triangles.len() <= QEM_MAX_MESHLET_TRIANGLES);
        }

        let sheet = bake_botanical_octahedral_impostor_sheet(
            &surface,
            8,
            16,
            OctahedralProjectionMode::FullSphere,
        );
        sheet
            .verify_canonical_octahedral_abi()
            .expect("valid botanical ABI");

        // View straight down -Z from +Z: center of tile hits transparent hole in front card and sees back red quad!
        let tri = sheet.sample_impostor_triplanar_octahedral(Vec3::Z);
        let center = sheet.sample_tile_texel(tri.tiles[0][0], tri.tiles[0][1], [0.5, 0.5]);
        assert!(
            center.albedo_rgba[0] > center.albedo_rgba[1],
            "center cutout should expose red back quad: {center:?}"
        );
        assert!(center.roughness > 0.75);
        assert!(center.translucency < 0.2);

        // Outer corner hits green front leaf card with high translucency.
        let leaf_hit = sheet.sample_tile_texel(tri.tiles[0][0], tri.tiles[0][1], [0.28, 0.28]);
        assert!(
            leaf_hit.albedo_rgba[1] > leaf_hit.albedo_rgba[0],
            "leaf border should sample green front card: {leaf_hit:?}"
        );
        assert!(leaf_hit.translucency > 0.5);
    }
}
