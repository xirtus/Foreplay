// SPDX-License-Identifier: MPL-2.0
//! Nanite Cluster DAG Topology Heuristics, Adaptive Hi-Z Occlusion & Orthographic Shadow Culling (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` WGSL architecture upgrading [`crate::nanite_cluster_gpu`] with
//! production heuristics inspired by Three.js PR #35191 (`MeshletGeometryUtils.js` and
//! `MeshletDrawingPipeline.js`, MIT) and adapted natively to our zero-copy `wgpu 30` compute
//! pipeline:
//!
//! 1. **[`MeshTopologyProfile`] & [`AdaptiveDagBuilder`] (O(E) Topology Profiler + Adaptive DAG):**
//!    - Computes exact positional-welded edge topology in `O(E)`: `boundary_edge_ratio`,
//!      `hard_edge_ratio` (normal/UV seam splits), `duplicate_vertex_ratio`, `avg_valence`,
//!      `is_open_surface` (`boundary_edge_ratio >= 0.4`), and `is_faceted`.
//!    - Automatically selects:
//!      - [`DagBuildStrategy::LockedGroupDag`] for closed/watertight meshes (boundary-locked QEM
//!        cluster groups with watertight parent bounds & monotonic error cuts).
//!      - [`DagBuildStrategy::OpenSurfaceLodChain`] for foliage cards / thin open surfaces so
//!        locked borders never collapse or vanish triangles with near-zero quadric error.
//!      - [`VertexFetchMode::GlobalVertexPull`] (`max_meshlet_verts = max_tris * 3`) for faceted
//!        hard-edge architecture so meshlets pack to full triangle capacity instead of stalling at
//!        ~32–42 tris under local vertex-sharing limits, vs [`VertexFetchMode::CompactLocalIndexed`]
//!        for smooth organic meshes.
//!    - Implements **Permissive / Sloppy LOD fallback** (`MIN_LOD_REDUCTION = 0.85`,
//!      `SLOPPY_ERROR_SCALE = 4.0`): when a locked-border simplification pass removes `< 15%` of
//!      triangles, automatically re-simplifies with relaxed seam constraints (and spatial vertex
//!      clustering fallback if needed) with conservative `4.0x` error inflation so LOD chains never
//!      stall on hard-edged buildings.
//!
//! 2. **[`AdaptiveOcclusionController`] (Self-Tuning Hi-Z Occlusion Gate):**
//!    - Tracks rolling frame occlusion cull ratio (`occluded_clusters / frustum_visible_clusters`)
//!      and estimated Hi-Z pass cost vs rasterization savings.
//!    - Automatically disables Hi-Z occlusion culling when savings fall below the payoff threshold
//!      (preventing GPU regression on open scenes like Sponza) and periodically re-probes every
//!      `probe_interval_frames` frames—or immediately on large camera translation/rotation deltas.
//!
//! 3. **[`OrthoShadowClusterCullerGpu`] & [`NANITE_ORTHO_SHADOW_CULL_WGSL`] (Directional Cascade Culler):**
//!    - Dedicated `wgpu 30` compute shader for orthographic directional light shadow cascades
//!      where perspective `radius / dist` SSE projection fails.
//!    - Computes exact orthographic screen-space error in shadow map texels:
//!      `sse_px = (world_error / ortho_world_height) * shadow_map_height_px`, performs 6-plane
//!      cascade frustum sphere culling with conservative vertex-displacement expansion
//!      (`displacement_pad_m`), and optional parallel-ray local-space backface normal-cone culling
//!      (immune to non-uniform instance scale, zero eye-position division).
//!    - Compacts surviving shadow clusters into [`GpuDrawIndexedIndirectArgs`],
//!      [`GpuVisibleClusterDraw`], [`GpuDrawIndirectArgs`], and atomic [`GpuClusterCullStats`],
//!      paired with a bit-faithful CPU mirror [`cull_ortho_shadow_clusters_cpu`].

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::mem::{align_of, size_of};

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::nanite_cluster_gpu::{
    ClusterMeta, ClusterVertex, ClusteredMesh, DEFAULT_CLUSTER_GROUP_SIZE, DEFAULT_MAX_LOD_LEVELS,
    GpuClusterBounds, GpuClusterCullStats, GpuClusterDrawDesc, GpuClusterInstance,
    GpuDrawIndexedIndirectArgs, GpuDrawIndirectArgs, GpuHiZCullStats, GpuVisibleClusterDraw,
    INSTANCE_FLAG_DISABLE_BACKFACE, INSTANCE_FLAG_FORCE_LOD0, MAX_MESHLET_TRIS, MAX_MESHLET_VERTS,
    NANITE_CULL_WORKGROUP_SIZE, NaniteClusterError, ROOT_PARENT_ERROR, morton3d_10bit,
    pack_combined_cluster_scene,
};

// ============================================================================
// Constants
// ============================================================================

/// Boundary-edge fraction above which a mesh is treated as an open surface (e.g. foliage cards)
/// and routed to [`DagBuildStrategy::OpenSurfaceLodChain`].
pub const OPEN_BOUNDARY_RATIO: f32 = 0.4;

/// Hard-edge / attribute-seam fraction above which a mesh is classified as faceted architecture
/// and routed to [`VertexFetchMode::GlobalVertexPull`].
pub const FACETED_HARD_EDGE_RATIO: f32 = 0.25;

/// Duplicate-vertex fraction `(referenced_verts - unique_positions) / referenced_verts` above
/// which a mesh is classified as faceted architecture.
pub const FACETED_DUPLICATE_VERTEX_RATIO: f32 = 0.25;

/// Minimum reduction threshold (`0.85`): if a strict simplification pass leaves `> 85%` of the
/// previous triangles (i.e. removes `< 15%`), trigger permissive / sloppy fallback.
pub const MIN_LOD_REDUCTION: f32 = 0.85;

/// Conservative geometric error multiplier applied when a permissive / sloppy simplification pass
/// overrides a stalled strict pass.
pub const SLOPPY_ERROR_SCALE: f32 = 4.0;

/// Ortho shadow cull flag: enable 6-plane orthographic cascade frustum sphere culling.
pub const ORTHO_CULL_FLAG_FRUSTUM: u32 = 1 << 0;

/// Ortho shadow cull flag: enable parallel-ray local-space backface normal-cone culling.
pub const ORTHO_CULL_FLAG_BACKFACE: u32 = 1 << 1;

/// Ortho shadow cull flag: enable orthographic texel-space error LOD selection.
pub const ORTHO_CULL_FLAG_LOD: u32 = 1 << 2;

/// Ortho shadow cull flag: emit `first_instance = 0` for devices without `INDIRECT_FIRST_INSTANCE`.
pub const ORTHO_CULL_FLAG_ZERO_FIRST_INSTANCE: u32 = 1 << 3;

/// Default orthographic shadow cull flags (frustum + ortho texel LOD; backface opt-in).
pub const DEFAULT_ORTHO_SHADOW_CULL_FLAGS: u32 = ORTHO_CULL_FLAG_FRUSTUM | ORTHO_CULL_FLAG_LOD;

/// Default orthographic shadow texel error threshold (`1.0` shadow-map texel).
pub const DEFAULT_SHADOW_TEXEL_ERROR_THRESHOLD: f32 = 1.0;

// ============================================================================
// 1. O(E) Mesh Topology Profiler & Adaptive Cluster DAG Builder
// ============================================================================

/// Selected LOD hierarchy strategy based on mesh boundary topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DagBuildStrategy {
    /// Closed / watertight mesh: spatial cluster groups simplified with locked inter-group borders
    /// for crack-free per-region LOD cuts.
    LockedGroupDag,
    /// Thin open surface (foliage cards, billboards, cloth sheets): whole-mesh LOD chain with
    /// monotonic per-level error bands so locked borders never collapse triangles to zero error.
    OpenSurfaceLodChain,
}

/// Selected vertex-fetch mode determining per-meshlet unique vertex budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexFetchMode {
    /// Smooth organic mesh: local vertex sharing is high, compact `MAX_MESHLET_VERTS` (`128`) budget.
    CompactLocalIndexed,
    /// Faceted / hard-edge architecture: global storage-buffer vertex pulling removes local vertex
    /// sharing limits (`max_meshlet_verts = max_tris * 3`), keeping meshlets packed to full size.
    GlobalVertexPull,
}

/// Exact `O(E)` mesh topology profile driving [`AdaptiveDagBuilder`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshTopologyProfile {
    /// Number of unique vertex indices referenced by triangles.
    pub referenced_vertex_count: u32,
    /// Number of unique 3D vertex positions (welding normal/UV seam splits).
    pub unique_position_count: u32,
    /// Number of triangles analyzed.
    pub triangle_count: u32,
    /// Number of unique undirected positional edges.
    pub total_unique_edges: u32,
    /// Number of positional edges incident to exactly 1 triangle (open borders).
    pub boundary_edges: u32,
    /// Number of interior positional edges whose adjacent triangles use split vertex indices
    /// (normal/UV seams or hard edges).
    pub hard_seam_edges: u32,
    /// Number of positional edges incident to `> 2` triangles.
    pub non_manifold_edges: u32,
    /// Fraction `boundary_edges / total_unique_edges` in `[0.0, 1.0]`.
    pub boundary_edge_ratio: f32,
    /// Fraction `hard_seam_edges / total_unique_edges` in `[0.0, 1.0]`.
    pub hard_edge_ratio: f32,
    /// Fraction `(referenced_vertex_count - unique_position_count) / referenced_vertex_count`.
    pub duplicate_vertex_ratio: f32,
    /// Average number of incident unique positional edges per unique position (`2 * E / V_pos`).
    pub avg_valence: f32,
    /// `true` when `boundary_edge_ratio >= OPEN_BOUNDARY_RATIO`.
    pub is_open_surface: bool,
    /// `true` when `hard_edge_ratio >= FACETED_HARD_EDGE_RATIO` or
    /// `duplicate_vertex_ratio >= FACETED_DUPLICATE_VERTEX_RATIO`.
    pub is_faceted: bool,
}

impl MeshTopologyProfile {
    /// Compute exact mesh edge topology in `O(V + E)` time with zero heap thrashing.
    #[must_use]
    pub fn analyze(positions: &[[f32; 3]], indices: &[u32]) -> Self {
        Self::analyze_with_thresholds(
            positions,
            indices,
            OPEN_BOUNDARY_RATIO,
            FACETED_HARD_EDGE_RATIO,
            FACETED_DUPLICATE_VERTEX_RATIO,
        )
    }

    /// Compute exact mesh edge topology with custom classification thresholds.
    #[must_use]
    pub fn analyze_with_thresholds(
        positions: &[[f32; 3]],
        indices: &[u32],
        open_boundary_threshold: f32,
        faceted_hard_edge_threshold: f32,
        faceted_dup_vert_threshold: f32,
    ) -> Self {
        let vert_count = positions.len();
        let tri_count = indices.len() / 3;
        if vert_count == 0 || tri_count == 0 {
            return Self::default();
        }

        // Canonicalize positions (`-0.0` -> `+0.0`) so vertices split by normal/UV seams share a
        // single positional ID.
        let mut pos_map: HashMap<[u32; 3], u32> = HashMap::with_capacity(vert_count);
        let mut pos_ids: Vec<u32> = vec![0; vert_count];
        let mut referenced_mask: Vec<bool> = vec![false; vert_count];
        let mut referenced_pos_mask: Vec<bool> = Vec::new();

        for (v, p) in positions.iter().enumerate() {
            let key = canonical_pos_key(*p);
            let next_id = pos_map.len() as u32;
            let pid = *pos_map.entry(key).or_insert(next_id);
            pos_ids[v] = pid;
        }
        referenced_pos_mask.resize(pos_map.len(), false);

        #[derive(Clone, Copy)]
        struct EdgeIncidence {
            count: u32,
            first_vert_edge: (u32, u32),
            has_seam_split: bool,
        }

        // Track per-positional-edge incidence and whether adjacent triangles split vertex indices.
        let mut edge_table: HashMap<(u32, u32), EdgeIncidence> =
            HashMap::with_capacity(tri_count * 2);

        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]];
            if a as usize >= vert_count || b as usize >= vert_count || c as usize >= vert_count {
                continue;
            }
            for v in [a, b, c] {
                referenced_mask[v as usize] = true;
                referenced_pos_mask[pos_ids[v as usize] as usize] = true;
            }
            let pairs = [(a, b), (b, c), (c, a)];
            for (va, vb) in pairs {
                let pa = pos_ids[va as usize];
                let pb = pos_ids[vb as usize];
                if pa == pb {
                    continue;
                }
                let p_edge = if pa < pb { (pa, pb) } else { (pb, pa) };
                let v_edge = if va < vb { (va, vb) } else { (vb, va) };
                edge_table
                    .entry(p_edge)
                    .and_modify(|entry| {
                        entry.count += 1;
                        if entry.first_vert_edge != v_edge {
                            entry.has_seam_split = true;
                        }
                    })
                    .or_insert(EdgeIncidence {
                        count: 1,
                        first_vert_edge: v_edge,
                        has_seam_split: false,
                    });
            }
        }

        let referenced_vertex_count = referenced_mask.iter().filter(|&&r| r).count() as u32;
        let unique_position_count = referenced_pos_mask.iter().filter(|&&r| r).count() as u32;
        let total_unique_edges = edge_table.len() as u32;

        let mut boundary_edges = 0u32;
        let mut hard_seam_edges = 0u32;
        let mut non_manifold_edges = 0u32;

        for entry in edge_table.values() {
            if entry.count == 1 {
                boundary_edges += 1;
            } else {
                if entry.has_seam_split {
                    hard_seam_edges += 1;
                }
                if entry.count > 2 {
                    non_manifold_edges += 1;
                }
            }
        }

        let denom_edges = total_unique_edges.max(1) as f32;
        let boundary_edge_ratio = boundary_edges as f32 / denom_edges;
        let hard_edge_ratio = hard_seam_edges as f32 / denom_edges;
        let duplicate_vertex_ratio = if referenced_vertex_count > 0 {
            referenced_vertex_count.saturating_sub(unique_position_count) as f32
                / referenced_vertex_count as f32
        } else {
            0.0
        };
        let avg_valence = if unique_position_count > 0 {
            (2.0 * total_unique_edges as f32) / unique_position_count as f32
        } else {
            0.0
        };

        let is_open_surface = boundary_edge_ratio >= open_boundary_threshold;
        let is_faceted = hard_edge_ratio >= faceted_hard_edge_threshold
            || duplicate_vertex_ratio >= faceted_dup_vert_threshold;

        Self {
            referenced_vertex_count,
            unique_position_count,
            triangle_count: tri_count as u32,
            total_unique_edges,
            boundary_edges,
            hard_seam_edges,
            non_manifold_edges,
            boundary_edge_ratio,
            hard_edge_ratio,
            duplicate_vertex_ratio,
            avg_valence,
            is_open_surface,
            is_faceted,
        }
    }

    /// Recommend the optimal cluster LOD hierarchy strategy for this topology.
    #[inline]
    #[must_use]
    pub const fn recommended_strategy(&self) -> DagBuildStrategy {
        if self.is_open_surface {
            DagBuildStrategy::OpenSurfaceLodChain
        } else {
            DagBuildStrategy::LockedGroupDag
        }
    }

    /// Recommend the optimal meshlet vertex-fetch mode for this topology.
    #[inline]
    #[must_use]
    pub const fn recommended_vertex_fetch_mode(&self) -> VertexFetchMode {
        if self.is_faceted {
            VertexFetchMode::GlobalVertexPull
        } else {
            VertexFetchMode::CompactLocalIndexed
        }
    }
}

/// Configuration for [`AdaptiveDagBuilder`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveDagConfig {
    /// Maximum triangles packed per cluster (default `128`).
    pub max_tris_per_cluster: usize,
    /// Maximum LOD levels to generate (default `4`).
    pub max_lod_levels: usize,
    /// Target child clusters merged per parent group in `LockedGroupDag` mode (default `4`).
    pub group_size: usize,
    /// Open-boundary ratio threshold for `OpenSurfaceLodChain` (default `0.4`).
    pub open_boundary_ratio: f32,
    /// Hard-edge ratio threshold for `GlobalVertexPull` (default `0.25`).
    pub faceted_hard_edge_ratio: f32,
    /// Duplicate-vertex ratio threshold for `GlobalVertexPull` (default `0.25`).
    pub faceted_duplicate_vertex_ratio: f32,
    /// Minimum reduction ratio before permissive/sloppy fallback triggers (default `0.85`).
    pub min_lod_reduction: f32,
    /// Error multiplier applied when sloppy fallback overrides a stalled pass (default `4.0`).
    pub sloppy_error_scale: f32,
    /// Optional explicit strategy override (`None` = automatic from [`MeshTopologyProfile`]).
    pub strategy_override: Option<DagBuildStrategy>,
    /// Optional explicit vertex-fetch override (`None` = automatic from [`MeshTopologyProfile`]).
    pub vertex_fetch_override: Option<VertexFetchMode>,
}

impl Default for AdaptiveDagConfig {
    fn default() -> Self {
        Self {
            max_tris_per_cluster: MAX_MESHLET_TRIS,
            max_lod_levels: DEFAULT_MAX_LOD_LEVELS,
            group_size: DEFAULT_CLUSTER_GROUP_SIZE,
            open_boundary_ratio: OPEN_BOUNDARY_RATIO,
            faceted_hard_edge_ratio: FACETED_HARD_EDGE_RATIO,
            faceted_duplicate_vertex_ratio: FACETED_DUPLICATE_VERTEX_RATIO,
            min_lod_reduction: MIN_LOD_REDUCTION,
            sloppy_error_scale: SLOPPY_ERROR_SCALE,
            strategy_override: None,
            vertex_fetch_override: None,
        }
    }
}

/// Output of [`AdaptiveDagBuilder`], wrapping a standard [`ClusteredMesh`] plus topology and
/// fallback diagnostics.
#[derive(Clone, Debug)]
pub struct AdaptiveClusteredMesh {
    /// Ready-to-upload multi-LOD clustered mesh compatible with both `NaniteClusterCullerGpu`
    /// and [`OrthoShadowClusterCullerGpu`].
    pub mesh: ClusteredMesh,
    /// Exact `O(E)` topology profile computed on the input mesh.
    pub profile: MeshTopologyProfile,
    /// Build strategy executed for this mesh.
    pub strategy: DagBuildStrategy,
    /// Vertex-fetch mode executed for this mesh.
    pub vertex_fetch_mode: VertexFetchMode,
    /// Effective per-cluster unique vertex budget (`128` for compact, `max_tris * 3` for pull).
    pub max_verts_per_cluster: usize,
    /// Number of LOD simplification passes that triggered permissive / sloppy fallback.
    pub sloppy_fallback_count: u32,
    /// Actual triangle ratio (`lod_tris[k] / lod_tris[k - 1]`) for each LOD level `k >= 1`.
    pub lod_reduction_ratios: Vec<f32>,
}

/// Topology-aware adaptive cluster DAG builder with permissive/sloppy LOD fallback.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdaptiveDagBuilder;

impl AdaptiveDagBuilder {
    /// Profile the mesh and build an adaptive cluster DAG / LOD chain with default configuration.
    pub fn try_build(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<AdaptiveClusteredMesh, NaniteClusterError> {
        Self::try_build_with_config(
            &AdaptiveDagConfig::default(),
            positions,
            normals,
            uvs,
            indices,
        )
    }

    /// Profile the mesh and build an adaptive cluster DAG / LOD chain with explicit configuration.
    pub fn try_build_with_config(
        config: &AdaptiveDagConfig,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<AdaptiveClusteredMesh, NaniteClusterError> {
        if positions.is_empty() || indices.len() < 3 {
            return Err(NaniteClusterError::InvalidInput(
                "mesh must contain at least 1 vertex and 1 triangle".into(),
            ));
        }

        let vert_count = positions.len();
        let mut vertices = Vec::with_capacity(vert_count);
        let mut pos_vec = Vec::with_capacity(vert_count);
        for (i, &p) in positions.iter().enumerate() {
            let p_v = Vec3::from_array(p);
            if !p_v.is_finite() {
                return Err(NaniteClusterError::InvalidInput(format!(
                    "non-finite position at vertex {i}"
                )));
            }
            let raw_n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let n_v = Vec3::from_array(raw_n);
            let n = if n_v.is_finite() && n_v.length_squared() > 1e-10 {
                n_v.normalize().to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
            let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            vertices.push(ClusterVertex {
                pos: p,
                normal: n,
                uv,
            });
            pos_vec.push(p_v);
        }

        let mut raw_tris = Vec::with_capacity(indices.len() / 3);
        for chunk in indices.chunks_exact(3) {
            let [a, b, c] = [chunk[0], chunk[1], chunk[2]];
            if a as usize >= vert_count || b as usize >= vert_count || c as usize >= vert_count {
                return Err(NaniteClusterError::InvalidInput(format!(
                    "triangle index out of bounds ({a}, {b}, {c}) >= {vert_count}"
                )));
            }
            raw_tris.push([a, b, c]);
        }

        let profile = MeshTopologyProfile::analyze_with_thresholds(
            positions,
            indices,
            config.open_boundary_ratio,
            config.faceted_hard_edge_ratio,
            config.faceted_duplicate_vertex_ratio,
        );
        let strategy = config
            .strategy_override
            .unwrap_or_else(|| profile.recommended_strategy());
        let vertex_fetch_mode = config
            .vertex_fetch_override
            .unwrap_or_else(|| profile.recommended_vertex_fetch_mode());

        let max_tris = config.max_tris_per_cluster.clamp(1, MAX_MESHLET_TRIS);
        let max_verts = match vertex_fetch_mode {
            VertexFetchMode::CompactLocalIndexed => MAX_MESHLET_VERTS,
            VertexFetchMode::GlobalVertexPull => max_tris * 3,
        };
        let max_levels = config.max_lod_levels.max(1);
        let group_size = config.group_size.clamp(2, 16);

        let (mesh_center_v, mesh_radius) = compute_bounding_sphere(&pos_vec);
        let topo = build_positional_topology(&pos_vec, &raw_tris);

        let (mesh, sloppy_fallback_count, lod_reduction_ratios) = match strategy {
            DagBuildStrategy::LockedGroupDag => build_locked_group_dag(
                vertices,
                &pos_vec,
                &raw_tris,
                &topo,
                mesh_center_v,
                mesh_radius,
                max_tris,
                max_verts,
                max_levels,
                group_size,
                config.min_lod_reduction,
                config.sloppy_error_scale,
            ),
            DagBuildStrategy::OpenSurfaceLodChain => build_open_surface_lod_chain(
                vertices,
                &pos_vec,
                &raw_tris,
                &topo,
                mesh_center_v,
                mesh_radius,
                max_tris,
                max_verts,
                max_levels,
                config.min_lod_reduction,
                config.sloppy_error_scale,
            ),
        };

        Ok(AdaptiveClusteredMesh {
            mesh,
            profile,
            strategy,
            vertex_fetch_mode,
            max_verts_per_cluster: max_verts,
            sloppy_fallback_count,
            lod_reduction_ratios,
        })
    }
}

// ----------------------------------------------------------------------------
// 1A. Internal Positional Topology, Packing & Permissive/Sloppy QEM Simplifier
// ----------------------------------------------------------------------------

#[inline]
fn canonical_pos_key(p: [f32; 3]) -> [u32; 3] {
    [
        (p[0] + 0.0).to_bits(),
        (p[1] + 0.0).to_bits(),
        (p[2] + 0.0).to_bits(),
    ]
}

struct LocalPosTopology {
    pos_ids: Vec<u32>,
    num_pos_ids: usize,
    boundary_pos: Vec<bool>,
    seam_pos: Vec<bool>,
}

fn build_positional_topology(positions: &[Vec3], tris: &[[u32; 3]]) -> LocalPosTopology {
    let mut pos_map: HashMap<[u32; 3], u32> = HashMap::with_capacity(positions.len());
    let mut pos_ids = Vec::with_capacity(positions.len());
    let mut pos_vert_counts: Vec<u32> = Vec::new();

    for p in positions {
        let key = canonical_pos_key(p.to_array());
        let next_id = pos_map.len() as u32;
        let pid = *pos_map.entry(key).or_insert(next_id);
        pos_ids.push(pid);
        if pid as usize == pos_vert_counts.len() {
            pos_vert_counts.push(1);
        } else {
            pos_vert_counts[pid as usize] += 1;
        }
    }

    let num_pos_ids = pos_map.len();
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
    for &[a, b, c] in tris {
        for (va, vb) in [(a, b), (b, c), (c, a)] {
            let pa = pos_ids[va as usize];
            let pb = pos_ids[vb as usize];
            if pa == pb {
                continue;
            }
            let edge = if pa < pb { (pa, pb) } else { (pb, pa) };
            *edge_counts.entry(edge).or_insert(0) += 1;
        }
    }

    let mut boundary_pos = vec![false; num_pos_ids];
    for (&(pa, pb), &cnt) in &edge_counts {
        if cnt == 1 {
            boundary_pos[pa as usize] = true;
            boundary_pos[pb as usize] = true;
        }
    }

    let seam_pos = pos_vert_counts.into_iter().map(|c| c > 1).collect();

    LocalPosTopology {
        pos_ids,
        num_pos_ids,
        boundary_pos,
        seam_pos,
    }
}

fn morton_sort_triangles(tris: &[[u32; 3]], positions: &[Vec3]) -> Vec<[u32; 3]> {
    if tris.len() <= 1 {
        return tris.to_vec();
    }
    let mut min_c = Vec3::splat(f32::MAX);
    let mut max_c = Vec3::splat(f32::MIN);
    let mut centroids = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let centroid =
            (positions[a as usize] + positions[b as usize] + positions[c as usize]) * (1.0 / 3.0);
        min_c = min_c.min(centroid);
        max_c = max_c.max(centroid);
        centroids.push(centroid);
    }
    let extent = (max_c - min_c).max(Vec3::splat(1e-6));
    let inv_extent = Vec3::new(1.0 / extent.x, 1.0 / extent.y, 1.0 / extent.z);

    let mut keyed: Vec<(u32, usize)> = centroids
        .iter()
        .enumerate()
        .map(|(idx, &c)| {
            let qx = (((c.x - min_c.x) * inv_extent.x).clamp(0.0, 1.0) * 1023.0).round() as u32;
            let qy = (((c.y - min_c.y) * inv_extent.y).clamp(0.0, 1.0) * 1023.0).round() as u32;
            let qz = (((c.z - min_c.z) * inv_extent.z).clamp(0.0, 1.0) * 1023.0).round() as u32;
            (morton3d_10bit(qx, qy, qz), idx)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(code, idx)| (code, idx));
    keyed.into_iter().map(|(_, idx)| tris[idx]).collect()
}

#[allow(clippy::too_many_arguments)]
fn pack_morton_clusters(
    tris: &[[u32; 3]],
    positions: &[Vec3],
    lod_level: u32,
    self_error: f32,
    max_tris: usize,
    max_verts: usize,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
) -> Vec<usize> {
    if tris.is_empty() {
        return Vec::new();
    }
    let sorted = morton_sort_triangles(tris, positions);
    let mut vert_stamp = vec![0u32; positions.len()];
    let mut stamp = 1u32;
    let mut cur_tris: Vec<[u32; 3]> = Vec::with_capacity(max_tris);
    let mut cur_unique_verts = 0usize;
    let mut created = Vec::new();

    for tri in sorted {
        let [a, b, c] = tri;
        let mut new_verts = usize::from(vert_stamp[a as usize] != stamp);
        if b != a && vert_stamp[b as usize] != stamp {
            new_verts += 1;
        }
        if c != a && c != b && vert_stamp[c as usize] != stamp {
            new_verts += 1;
        }

        if !cur_tris.is_empty()
            && (cur_tris.len() >= max_tris || cur_unique_verts + new_verts > max_verts)
        {
            let cid = push_cluster_meta(
                &cur_tris,
                positions,
                lod_level,
                self_error,
                cur_unique_verts as u32,
                all_indices,
                clusters,
                cluster_tris_store,
            );
            created.push(cid);
            cur_tris.clear();
            cur_unique_verts = 0;
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                vert_stamp.fill(0);
                stamp = 1;
            }
        }

        for v in tri {
            if vert_stamp[v as usize] != stamp {
                vert_stamp[v as usize] = stamp;
                cur_unique_verts += 1;
            }
        }
        cur_tris.push(tri);
    }

    if !cur_tris.is_empty() {
        let cid = push_cluster_meta(
            &cur_tris,
            positions,
            lod_level,
            self_error,
            cur_unique_verts as u32,
            all_indices,
            clusters,
            cluster_tris_store,
        );
        created.push(cid);
    }

    created
}

#[allow(clippy::too_many_arguments)]
fn push_cluster_meta(
    tris: &[[u32; 3]],
    positions: &[Vec3],
    lod_level: u32,
    self_error: f32,
    unique_verts: u32,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
) -> usize {
    let first_index = all_indices.len() as u32;
    let index_count = (tris.len() * 3) as u32;
    let mut pts = Vec::with_capacity(tris.len() * 3);
    for &[a, b, c] in tris {
        all_indices.push(a);
        all_indices.push(b);
        all_indices.push(c);
        pts.push(positions[a as usize]);
        pts.push(positions[b as usize]);
        pts.push(positions[c as usize]);
    }
    let (center, radius) = compute_bounding_sphere(&pts);
    let (axis, cutoff) = compute_normal_cone(tris, positions);
    let cid = clusters.len();
    clusters.push(ClusterMeta {
        bounds_center: center.to_array(),
        bounds_radius: radius,
        cone_axis: axis.to_array(),
        cone_cutoff: cutoff,
        parent_center: center.to_array(),
        parent_radius: radius,
        self_error,
        parent_error: ROOT_PARENT_ERROR,
        first_index,
        index_count,
        unique_vertex_count: unique_verts,
        lod_level,
        parent_cluster: None,
    });
    cluster_tris_store.push(tris.to_vec());
    cid
}

fn compute_bounding_sphere(points: &[Vec3]) -> (Vec3, f32) {
    if points.is_empty() {
        return (Vec3::ZERO, 0.0);
    }
    let mut min_idx = [0usize; 3];
    let mut max_idx = [0usize; 3];
    for (i, &p) in points.iter().enumerate().skip(1) {
        for axis in 0..3 {
            if p[axis] < points[min_idx[axis]][axis] {
                min_idx[axis] = i;
            }
            if p[axis] > points[max_idx[axis]][axis] {
                max_idx[axis] = i;
            }
        }
    }
    let mut best_span = -1.0_f32;
    let mut best_pair = (0usize, 0usize);
    for axis in 0..3 {
        let span = points[max_idx[axis]].distance_squared(points[min_idx[axis]]);
        if span > best_span {
            best_span = span;
            best_pair = (min_idx[axis], max_idx[axis]);
        }
    }
    let mut r_center = (points[best_pair.0] + points[best_pair.1]) * 0.5;
    let mut r_radius = best_span.max(0.0).sqrt() * 0.5;
    for &p in points {
        let d = p.distance(r_center);
        if d > r_radius {
            let new_r = 0.5 * (r_radius + d);
            let k = (new_r - r_radius) / d.max(1e-12);
            r_center += (p - r_center) * k;
            r_radius = new_r;
        }
    }

    let mut c_center = Vec3::ZERO;
    for &p in points {
        c_center += p;
    }
    c_center /= points.len() as f32;
    let mut c_radius = 0.0_f32;
    for &p in points {
        c_radius = c_radius.max(p.distance_squared(c_center));
    }
    c_radius = c_radius.sqrt();

    let (center, mut radius) = if c_radius < r_radius {
        (c_center, c_radius)
    } else {
        (r_center, r_radius)
    };
    for &p in points {
        radius = radius.max(p.distance(center));
    }
    radius += radius * 1e-5 + 1e-6;
    (center, radius)
}

fn merge_spheres(spheres: &[(Vec3, f32)]) -> (Vec3, f32) {
    if spheres.is_empty() {
        return (Vec3::ZERO, 0.0);
    }
    let (mut c, mut r) = spheres[0];
    for &(sc, sr) in &spheres[1..] {
        let delta = sc - c;
        let d = delta.length();
        if d + sr <= r {
            continue;
        }
        if d + r <= sr {
            c = sc;
            r = sr;
            continue;
        }
        let new_r = 0.5 * (d + r + sr);
        let t = (new_r - r) / d.max(1e-12);
        c += delta * t;
        r = new_r;
    }
    // Guarantee strict enclosure with tiny epsilon.
    for &(sc, sr) in spheres {
        r = r.max(c.distance(sc) + sr);
    }
    r += r * 1e-5 + 1e-6;
    (c, r)
}

fn compute_normal_cone(tris: &[[u32; 3]], positions: &[Vec3]) -> (Vec3, f32) {
    let mut normals = Vec::with_capacity(tris.len());
    let mut sum = Vec3::ZERO;
    for &[a, b, c] in tris {
        let cross = (positions[b as usize] - positions[a as usize])
            .cross(positions[c as usize] - positions[a as usize]);
        let len_sq = cross.length_squared();
        if len_sq > 1e-20 {
            let n = cross / len_sq.sqrt();
            sum += n;
            normals.push(n);
        }
    }
    if normals.is_empty() || sum.length_squared() <= 1e-12 {
        return (Vec3::Y, 1.0);
    }
    let mut axis = sum.normalize();
    let min_dot_for = |ax: Vec3| -> (f32, Vec3) {
        let mut min_d = 1.0_f32;
        let mut worst = ax;
        for &n in &normals {
            let d = n.dot(ax);
            if d < min_d {
                min_d = d;
                worst = n;
            }
        }
        (min_d, worst)
    };
    let (mut best_min_dot, mut worst_n) = min_dot_for(axis);
    for _ in 0..4 {
        let cand = axis + worst_n * 0.35;
        if cand.length_squared() <= 1e-12 {
            break;
        }
        let cand_ax = cand.normalize();
        let (d, w) = min_dot_for(cand_ax);
        if d > best_min_dot {
            axis = cand_ax;
            best_min_dot = d;
            worst_n = w;
        } else {
            break;
        }
    }
    if best_min_dot <= 1e-4 {
        return (axis, 1.0);
    }
    let cos_half = best_min_dot.clamp(0.0, 1.0);
    let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
    let cutoff = (sin_half + 2e-4).min(1.0);
    if cutoff >= 0.9995 {
        (axis, 1.0)
    } else {
        (axis, cutoff)
    }
}

/// Symmetric 4x4 Garland-Heckbert quadric error matrix (`10` unique f64 entries).
#[derive(Clone, Copy, Debug, Default)]
struct Quadric {
    q: [f64; 10],
}

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Self {
        Self {
            q: [
                a * a * weight,
                a * b * weight,
                a * c * weight,
                a * d * weight,
                b * b * weight,
                b * c * weight,
                b * d * weight,
                c * c * weight,
                c * d * weight,
                d * d * weight,
            ],
        }
    }

    fn add_assign(&mut self, other: Self) {
        for i in 0..10 {
            self.q[i] += other.q[i];
        }
    }

    fn add(self, other: Self) -> Self {
        let mut out = self;
        out.add_assign(other);
        out
    }

    fn eval(&self, p: Vec3) -> f64 {
        let (x, y, z) = (f64::from(p.x), f64::from(p.y), f64::from(p.z));
        let q = &self.q;
        (q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9])
            .max(0.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct CollapseCandidate {
    cost: f64,
    src_pos: u32,
    dst_pos: u32,
    version: u32,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.src_pos == other.src_pos
            && self.dst_pos == other.dst_pos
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
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| self.src_pos.cmp(&other.src_pos))
            .then_with(|| self.dst_pos.cmp(&other.dst_pos))
    }
}

struct SimplifyOutcome {
    tris: Vec<[u32; 3]>,
    error: f32,
    used_sloppy_fallback: bool,
}

/// QEM edge-collapse simplifier operating in canonical positional-ID space while emitting valid
/// indices into the original vertex buffer.
fn simplify_qem_pass(
    tris: &[[u32; 3]],
    positions: &[Vec3],
    pos_ids: &[u32],
    locked_pos: &[bool],
    target_tris: usize,
    boundary_penalty_weight: f64,
) -> (Vec<[u32; 3]>, f32) {
    if tris.len() <= target_tris || tris.len() <= 1 {
        return (tris.to_vec(), 0.0);
    }

    // Build compact local mapping from canonical `pos_id` -> local `0..n_local`.
    let mut pid_to_local: HashMap<u32, u32> = HashMap::new();
    let mut local_rep_vert: Vec<u32> = Vec::new();
    let mut local_pos: Vec<Vec3> = Vec::new();
    let mut local_locked: Vec<bool> = Vec::new();

    for &[a, b, c] in tris {
        for v in [a, b, c] {
            let pid = pos_ids[v as usize];
            if let std::collections::hash_map::Entry::Vacant(slot) = pid_to_local.entry(pid) {
                let lid = local_rep_vert.len() as u32;
                slot.insert(lid);
                local_rep_vert.push(v);
                local_pos.push(positions[v as usize]);
                local_locked.push(locked_pos[pid as usize]);
            }
        }
    }

    let n_local = local_rep_vert.len();
    let mut quadrics = vec![Quadric::default(); n_local];
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);

    // Accumulate face plane quadrics and count edge incidences.
    let mut work_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let la = pid_to_local[&pos_ids[a as usize]];
        let lb = pid_to_local[&pos_ids[b as usize]];
        let lc = pid_to_local[&pos_ids[c as usize]];
        if la == lb || lb == lc || lc == la {
            continue;
        }
        work_tris.push([la, lb, lc]);

        let p0 = local_pos[la as usize];
        let p1 = local_pos[lb as usize];
        let p2 = local_pos[lc as usize];
        let cross = (p1 - p0).cross(p2 - p0);
        let area2 = cross.length();
        if area2 > 1e-12 {
            let n = cross / area2;
            let d = -n.dot(p0);
            let q = Quadric::from_plane(
                f64::from(n.x),
                f64::from(n.y),
                f64::from(n.z),
                f64::from(d),
                f64::from(area2).max(1e-6),
            );
            quadrics[la as usize].add_assign(q);
            quadrics[lb as usize].add_assign(q);
            quadrics[lc as usize].add_assign(q);
        }

        for (u, v) in [(la, lb), (lb, lc), (lc, la)] {
            let e = if u < v { (u, v) } else { (v, u) };
            *edge_map.entry(e).or_insert(0) += 1;
        }
    }

    // Add perpendicular border penalty planes for open boundary edges (prevents open foliage cards
    // from collapsing with zero quadric error).
    if boundary_penalty_weight > 0.0 {
        for &[la, lb, lc] in &work_tris {
            let p = [
                local_pos[la as usize],
                local_pos[lb as usize],
                local_pos[lc as usize],
            ];
            let face_n = (p[1] - p[0]).cross(p[2] - p[0]);
            if face_n.length_squared() <= 1e-18 {
                continue;
            }
            let face_n = face_n.normalize();
            let tri_edges = [
                (la, lb, p[0], p[1]),
                (lb, lc, p[1], p[2]),
                (lc, la, p[2], p[0]),
            ];
            for (u, v, pu, pv) in tri_edges {
                let e = if u < v { (u, v) } else { (v, u) };
                if edge_map.get(&e).copied().unwrap_or(0) == 1 {
                    let edge_dir = pv - pu;
                    let edge_len = edge_dir.length();
                    if edge_len > 1e-8 {
                        let perp = edge_dir.cross(face_n);
                        if perp.length_squared() > 1e-14 {
                            let pn = perp.normalize();
                            let d = -pn.dot(pu);
                            let q = Quadric::from_plane(
                                f64::from(pn.x),
                                f64::from(pn.y),
                                f64::from(pn.z),
                                f64::from(d),
                                f64::from(edge_len) * boundary_penalty_weight,
                            );
                            quadrics[u as usize].add_assign(q);
                            quadrics[v as usize].add_assign(q);
                        }
                    }
                }
            }
        }
    }

    // Build union-find redirect table + heap of valid directional collapses `src -> dst`.
    let mut parent: Vec<u32> = (0..n_local as u32).collect();
    let mut versions: Vec<u32> = vec![0; n_local];
    let mut heap = BinaryHeap::with_capacity(edge_map.len() * 2);

    let push_edge = |u: u32,
                     v: u32,
                     quadrics: &[Quadric],
                     local_pos: &[Vec3],
                     local_locked: &[bool],
                     versions: &[u32],
                     heap: &mut BinaryHeap<CollapseCandidate>| {
        let q_sum = quadrics[u as usize].add(quadrics[v as usize]);
        let edge_len = f64::from(local_pos[u as usize].distance(local_pos[v as usize]));
        let base_penalty = edge_len * edge_len * 1e-4;
        if !local_locked[u as usize] {
            let cost = q_sum.eval(local_pos[v as usize]) + base_penalty;
            heap.push(CollapseCandidate {
                cost,
                src_pos: u,
                dst_pos: v,
                version: versions[u as usize].wrapping_add(versions[v as usize]),
            });
        }
        if !local_locked[v as usize] {
            let cost = q_sum.eval(local_pos[u as usize]) + base_penalty;
            heap.push(CollapseCandidate {
                cost,
                src_pos: v,
                dst_pos: u,
                version: versions[u as usize].wrapping_add(versions[v as usize]),
            });
        }
    };

    for &(u, v) in edge_map.keys() {
        push_edge(
            u,
            v,
            &quadrics,
            &local_pos,
            &local_locked,
            &versions,
            &mut heap,
        );
    }

    // Track per-vertex incident triangle indices for fast live triangle counting.
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n_local];
    for (ti, &[a, b, c]) in work_tris.iter().enumerate() {
        vert_tris[a as usize].push(ti);
        vert_tris[b as usize].push(ti);
        vert_tris[c as usize].push(ti);
    }
    let mut tri_alive = vec![true; work_tris.len()];
    let mut alive_tris = work_tris.len();
    let mut max_error = 0.0_f32;

    fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    while alive_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        let src = find_root(&mut parent, cand.src_pos);
        let dst = find_root(&mut parent, cand.dst_pos);
        if src == dst || local_locked[src as usize] {
            continue;
        }
        let cur_ver = versions[src as usize].wrapping_add(versions[dst as usize]);
        if cur_ver != cand.version {
            // Re-evaluate stale candidate with updated quadrics.
            let q_sum = quadrics[src as usize].add(quadrics[dst as usize]);
            let edge_len = f64::from(local_pos[src as usize].distance(local_pos[dst as usize]));
            let cost = q_sum.eval(local_pos[dst as usize]) + edge_len * edge_len * 1e-4;
            heap.push(CollapseCandidate {
                cost,
                src_pos: src,
                dst_pos: dst,
                version: cur_ver,
            });
            continue;
        }

        // Collapse `src` into `dst`.
        let disp = local_pos[src as usize].distance(local_pos[dst as usize]);
        let q_err = cand.cost.max(0.0).sqrt() as f32;
        max_error = max_error.max(q_err).max(disp * 0.25);

        parent[src as usize] = dst;
        let q_src = quadrics[src as usize];
        quadrics[dst as usize].add_assign(q_src);
        versions[dst as usize] = versions[dst as usize].wrapping_add(1);

        let moved_tris = std::mem::take(&mut vert_tris[src as usize]);
        for ti in moved_tris {
            if !tri_alive[ti] {
                continue;
            }
            let t = &mut work_tris[ti];
            for idx in t.iter_mut() {
                if find_root(&mut parent, *idx) == dst {
                    *idx = dst;
                }
            }
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                tri_alive[ti] = false;
                alive_tris = alive_tris.saturating_sub(1);
            } else {
                vert_tris[dst as usize].push(ti);
            }
        }
    }

    // Reconstruct output triangles referencing original vertex indices.
    let mut out_tris = Vec::with_capacity(alive_tris);
    for (ti, &t) in work_tris.iter().enumerate() {
        if !tri_alive[ti] {
            continue;
        }
        let ra = find_root(&mut parent, t[0]);
        let rb = find_root(&mut parent, t[1]);
        let rc = find_root(&mut parent, t[2]);
        if ra == rb || rb == rc || rc == ra {
            continue;
        }
        out_tris.push([
            local_rep_vert[ra as usize],
            local_rep_vert[rb as usize],
            local_rep_vert[rc as usize],
        ]);
    }

    (out_tris, max_error)
}

/// Sloppy spatial-grid vertex clustering fallback (inspired by `meshopt_simplifySloppy`) used when
/// topological locks stall strict QEM simplification. Guarantees triangle reduction on hard-edged
/// buildings or disconnected card clusters while reporting conservative displacement error.
fn simplify_sloppy_grid(
    tris: &[[u32; 3]],
    positions: &[Vec3],
    target_tris: usize,
) -> (Vec<[u32; 3]>, f32) {
    if tris.len() <= target_tris || tris.len() <= 1 {
        return (tris.to_vec(), 0.0);
    }

    let mut min_p = Vec3::splat(f32::MAX);
    let mut max_p = Vec3::splat(f32::MIN);
    for &[a, b, c] in tris {
        for v in [a, b, c] {
            let p = positions[v as usize];
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
    }
    let extent = (max_p - min_p).max(Vec3::splat(1e-5));
    let max_extent = extent.x.max(extent.y).max(extent.z);

    // Try progressively coarser spatial grids until triangle count drops below target (or <= 1).
    let mut best_tris = tris.to_vec();
    let mut best_error = 0.0_f32;
    let mut grid_res = ((target_tris as f32).sqrt().ceil() as u32).clamp(2, 64);

    for _ in 0..8 {
        let cell_size = max_extent / (grid_res as f32);
        let inv_cell = 1.0 / cell_size.max(1e-6);
        let mut cell_rep: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut cell_max_disp = 0.0_f32;

        let mut candidate_tris = Vec::with_capacity(tris.len());
        for &[a, b, c] in tris {
            let mut mapped = [0u32; 3];
            for (slot, v) in mapped.iter_mut().zip([a, b, c]) {
                let p = positions[v as usize];
                let qx = (((p.x - min_p.x) * inv_cell).floor() as i64).clamp(0, i64::from(grid_res))
                    as u32;
                let qy = (((p.y - min_p.y) * inv_cell).floor() as i64).clamp(0, i64::from(grid_res))
                    as u32;
                let qz = (((p.z - min_p.z) * inv_cell).floor() as i64).clamp(0, i64::from(grid_res))
                    as u32;
                let rep = *cell_rep.entry((qx, qy, qz)).or_insert(v);
                cell_max_disp = cell_max_disp.max(p.distance(positions[rep as usize]));
                *slot = rep;
            }
            if mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[2] != mapped[0] {
                candidate_tris.push(mapped);
            }
        }

        if !candidate_tris.is_empty() && candidate_tris.len() < best_tris.len() {
            best_tris = candidate_tris;
            best_error = cell_max_disp.max(cell_size * 0.5);
            if best_tris.len() <= target_tris {
                break;
            }
        }

        if grid_res <= 2 {
            break;
        }
        grid_res = (grid_res * 2 / 3).max(2);
    }

    // Guarantee at least 1 triangle survives so geometry never vanishes.
    if best_tris.is_empty() && !tris.is_empty() {
        best_tris.push(tris[0]);
        best_error = best_error.max(max_extent * 0.25);
    }

    (best_tris, best_error)
}

/// Run strict simplification first; if it removes `< (1 - min_lod_reduction)` of triangles (i.e.
/// `> 85%` triangles remain), automatically re-simplify with relaxed seam locks and sloppy
/// clustering fallback, conservatively scaling error by `sloppy_error_scale` (`4.0x`).
#[allow(clippy::too_many_arguments)]
fn simplify_with_permissive_fallback(
    tris: &[[u32; 3]],
    positions: &[Vec3],
    pos_ids: &[u32],
    strict_locked_pos: &[bool],
    relaxed_locked_pos: &[bool],
    target_tris: usize,
    boundary_penalty_weight: f64,
    min_lod_reduction: f32,
    sloppy_error_scale: f32,
) -> SimplifyOutcome {
    let (strict_tris, strict_err) = simplify_qem_pass(
        tris,
        positions,
        pos_ids,
        strict_locked_pos,
        target_tris,
        boundary_penalty_weight,
    );

    let max_allowed_tris = ((tris.len() as f32) * min_lod_reduction).floor() as usize;
    let stalled = tris.len() > target_tris && strict_tris.len() > max_allowed_tris;

    if !stalled && !strict_tris.is_empty() {
        return SimplifyOutcome {
            tris: strict_tris,
            error: strict_err,
            used_sloppy_fallback: false,
        };
    }

    // Stage 1 fallback: Permissive QEM with relaxed interior seam locks.
    let (perm_tris, perm_err) = simplify_qem_pass(
        tris,
        positions,
        pos_ids,
        relaxed_locked_pos,
        target_tris,
        boundary_penalty_weight * 0.25,
    );

    if !perm_tris.is_empty()
        && perm_tris.len() <= max_allowed_tris
        && perm_tris.len() < strict_tris.len()
    {
        return SimplifyOutcome {
            tris: perm_tris,
            error: (perm_err.max(strict_err).max(1e-4)) * sloppy_error_scale,
            used_sloppy_fallback: true,
        };
    }

    // Stage 2 fallback: Sloppy spatial-grid vertex clustering (ignores topology locks).
    let (sloppy_tris, sloppy_err) = simplify_sloppy_grid(tris, positions, target_tris);
    if !sloppy_tris.is_empty() && sloppy_tris.len() < strict_tris.len() {
        return SimplifyOutcome {
            tris: sloppy_tris,
            error: (sloppy_err.max(perm_err).max(strict_err).max(1e-4)) * sloppy_error_scale,
            used_sloppy_fallback: true,
        };
    }

    // Keep whichever achieved the best non-empty reduction.
    let (chosen_tris, chosen_err) = if !perm_tris.is_empty() && perm_tris.len() < strict_tris.len()
    {
        (perm_tris, perm_err * sloppy_error_scale)
    } else {
        (strict_tris, strict_err)
    };

    SimplifyOutcome {
        tris: chosen_tris,
        error: chosen_err,
        used_sloppy_fallback: stalled,
    }
}

fn group_clusters_morton(
    level_cids: &[usize],
    clusters: &[ClusterMeta],
    group_size: usize,
) -> Vec<Vec<usize>> {
    if level_cids.is_empty() {
        return Vec::new();
    }
    let mut min_c = Vec3::splat(f32::MAX);
    let mut max_c = Vec3::splat(f32::MIN);
    for &cid in level_cids {
        let c = Vec3::from_array(clusters[cid].bounds_center);
        min_c = min_c.min(c);
        max_c = max_c.max(c);
    }
    let extent = (max_c - min_c).max(Vec3::splat(1e-6));
    let inv = Vec3::new(1.0 / extent.x, 1.0 / extent.y, 1.0 / extent.z);

    let mut ordered: Vec<(u32, usize)> = level_cids
        .iter()
        .map(|&cid| {
            let c = Vec3::from_array(clusters[cid].bounds_center);
            let qx = (((c.x - min_c.x) * inv.x).clamp(0.0, 1.0) * 1023.0).round() as u32;
            let qy = (((c.y - min_c.y) * inv.y).clamp(0.0, 1.0) * 1023.0).round() as u32;
            let qz = (((c.z - min_c.z) * inv.z).clamp(0.0, 1.0) * 1023.0).round() as u32;
            (morton3d_10bit(qx, qy, qz), cid)
        })
        .collect();
    ordered.sort_unstable_by_key(|&(code, cid)| (code, cid));

    let mut groups: Vec<Vec<usize>> = ordered
        .chunks(group_size)
        .map(|chunk| chunk.iter().map(|&(_, cid)| cid).collect())
        .collect();

    // Avoid dangling 1-cluster tail group by folding into the previous group when possible.
    if groups.len() >= 2
        && groups.last().is_some_and(|g| g.len() == 1)
        && let Some(last) = groups.pop()
        && let Some(prev) = groups.last_mut()
    {
        prev.extend(last);
    }
    groups
}

#[allow(clippy::too_many_arguments)]
fn build_locked_group_dag(
    vertices: Vec<ClusterVertex>,
    positions: &[Vec3],
    raw_tris: &[[u32; 3]],
    topo: &LocalPosTopology,
    mesh_center: Vec3,
    mesh_radius: f32,
    max_tris: usize,
    max_verts: usize,
    max_levels: usize,
    group_size: usize,
    min_lod_reduction: f32,
    sloppy_error_scale: f32,
) -> (ClusteredMesh, u32, Vec<f32>) {
    let mut all_indices = Vec::with_capacity(raw_tris.len() * 6);
    let mut clusters: Vec<ClusterMeta> = Vec::new();
    let mut cluster_tris_store: Vec<Vec<[u32; 3]>> = Vec::new();

    let lod0_cids = pack_morton_clusters(
        raw_tris,
        positions,
        0,
        0.0,
        max_tris,
        max_verts,
        &mut all_indices,
        &mut clusters,
        &mut cluster_tris_store,
    );

    let mut lod_cluster_counts = vec![lod0_cids.len() as u32];
    let mut lod_triangle_counts = vec![raw_tris.len() as u32];
    let mut lod_reduction_ratios = Vec::new();
    let mut sloppy_fallback_count = 0u32;

    let mut current_level_cids = lod0_cids;
    let mut group_owner: Vec<i32> = vec![-1; topo.num_pos_ids];
    let mut inter_group_locked: Vec<bool> = vec![false; topo.num_pos_ids];
    let mut strict_locked: Vec<bool> = vec![false; topo.num_pos_ids];

    for lod_level in 1..max_levels {
        if current_level_cids.len() < 2 {
            break;
        }
        let groups = group_clusters_morton(&current_level_cids, &clusters, group_size);

        // Identify inter-group boundary vertices in positional-ID space.
        group_owner.fill(-1);
        inter_group_locked.fill(false);
        for (gi, group) in groups.iter().enumerate() {
            let g_i32 = gi as i32;
            for &cid in group {
                for &[a, b, c] in &cluster_tris_store[cid] {
                    for v in [a, b, c] {
                        let pid = topo.pos_ids[v as usize] as usize;
                        if group_owner[pid] == -1 {
                            group_owner[pid] = g_i32;
                        } else if group_owner[pid] != g_i32 {
                            inter_group_locked[pid] = true;
                        }
                    }
                }
            }
        }

        // Strict lock = inter-group borders + open mesh borders + attribute seams.
        for pid in 0..topo.num_pos_ids {
            strict_locked[pid] =
                inter_group_locked[pid] || topo.boundary_pos[pid] || topo.seam_pos[pid];
        }

        let prev_level_tris = *lod_triangle_counts.last().unwrap_or(&1) as f32;
        let mut next_level_cids = Vec::new();
        let mut next_level_tris = 0u32;

        for group in &groups {
            if group.is_empty() {
                continue;
            }
            let mut group_tris: Vec<[u32; 3]> = Vec::new();
            let mut child_spheres: Vec<(Vec3, f32)> = Vec::with_capacity(group.len());
            let mut max_child_err = 0.0_f32;
            for &cid in group {
                group_tris.extend_from_slice(&cluster_tris_store[cid]);
                let cm = &clusters[cid];
                child_spheres.push((Vec3::from_array(cm.bounds_center), cm.bounds_radius));
                max_child_err = max_child_err.max(cm.self_error);
            }
            if group_tris.len() <= 2 {
                continue;
            }

            let target_tris = (group_tris.len() / 2).max(1);
            let outcome = simplify_with_permissive_fallback(
                &group_tris,
                positions,
                &topo.pos_ids,
                &strict_locked,
                &inter_group_locked,
                target_tris,
                0.5,
                min_lod_reduction,
                sloppy_error_scale,
            );
            if outcome.used_sloppy_fallback {
                sloppy_fallback_count += 1;
            }
            if outcome.tris.is_empty() || outcome.tris.len() >= group_tris.len() {
                continue;
            }

            let (parent_center, parent_radius) = merge_spheres(&child_spheres);
            // Guarantee strictly monotonic parent error so watertight LOD cuts never double-draw.
            let min_step = (mesh_radius * 1e-4).max(1e-4);
            let parent_error =
                (max_child_err + outcome.error.max(min_step)).max(max_child_err + min_step);

            let new_cids = pack_morton_clusters(
                &outcome.tris,
                positions,
                lod_level as u32,
                parent_error,
                max_tris,
                max_verts,
                &mut all_indices,
                &mut clusters,
                &mut cluster_tris_store,
            );
            if new_cids.is_empty() {
                continue;
            }

            let first_parent_cid = new_cids[0] as u32;
            for &cid in group {
                clusters[cid].parent_center = parent_center.to_array();
                clusters[cid].parent_radius = parent_radius;
                clusters[cid].parent_error = parent_error;
                clusters[cid].parent_cluster = Some(first_parent_cid);
            }
            // Ensure parent clusters also carry the unified parent sphere for consistent LOD cut.
            for &pcid in &new_cids {
                clusters[pcid].bounds_center = parent_center.to_array();
                clusters[pcid].bounds_radius = parent_radius;
                clusters[pcid].parent_center = parent_center.to_array();
                clusters[pcid].parent_radius = parent_radius;
            }

            next_level_tris += outcome.tris.len() as u32;
            next_level_cids.extend(new_cids);
        }

        if next_level_cids.is_empty() {
            break;
        }
        lod_cluster_counts.push(next_level_cids.len() as u32);
        lod_triangle_counts.push(next_level_tris);
        lod_reduction_ratios.push(next_level_tris as f32 / prev_level_tris.max(1.0));
        current_level_cids = next_level_cids;
    }

    let gpu_clusters: Vec<GpuClusterBounds> = clusters.iter().map(ClusterMeta::to_gpu).collect();
    let lod_count = lod_cluster_counts.len() as u32;

    (
        ClusteredMesh {
            vertices,
            indices: all_indices,
            clusters,
            gpu_clusters,
            lod_count,
            lod_cluster_counts,
            lod_triangle_counts,
            mesh_center: mesh_center.to_array(),
            mesh_radius,
        },
        sloppy_fallback_count,
        lod_reduction_ratios,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_open_surface_lod_chain(
    vertices: Vec<ClusterVertex>,
    positions: &[Vec3],
    raw_tris: &[[u32; 3]],
    topo: &LocalPosTopology,
    mesh_center: Vec3,
    mesh_radius: f32,
    max_tris: usize,
    max_verts: usize,
    max_levels: usize,
    min_lod_reduction: f32,
    sloppy_error_scale: f32,
) -> (ClusteredMesh, u32, Vec<f32>) {
    const LEVEL_RATIOS: [f32; 6] = [1.0, 0.55, 0.25, 0.10, 0.04, 0.015];

    let mut all_indices = Vec::with_capacity(raw_tris.len() * 4);
    let mut clusters: Vec<ClusterMeta> = Vec::new();
    let mut cluster_tris_store: Vec<Vec<[u32; 3]>> = Vec::new();

    let mut lod_level_cids: Vec<Vec<usize>> = Vec::new();
    let mut lod_level_errors: Vec<f32> = Vec::new();
    let mut lod_cluster_counts: Vec<u32> = Vec::new();
    let mut lod_triangle_counts: Vec<u32> = Vec::new();
    let mut lod_reduction_ratios: Vec<f32> = Vec::new();
    let mut sloppy_fallback_count = 0u32;

    // LOD 0: full fidelity.
    let lod0_cids = pack_morton_clusters(
        raw_tris,
        positions,
        0,
        0.0,
        max_tris,
        max_verts,
        &mut all_indices,
        &mut clusters,
        &mut cluster_tris_store,
    );
    lod_level_cids.push(lod0_cids.clone());
    lod_level_errors.push(0.0);
    lod_cluster_counts.push(lod0_cids.len() as u32);
    lod_triangle_counts.push(raw_tris.len() as u32);

    // For open surfaces, we do NOT hard-lock open borders (otherwise foliage cards stall completely);
    // instead we use strong boundary perpendicular quadric penalties in strict mode, and relax
    // seam locks / fall back to sloppy clustering if reduction stalls.
    let strict_locked = topo.seam_pos.clone();
    let unlocked = vec![false; topo.num_pos_ids];

    let mut cur_tris = raw_tris.to_vec();
    let mut prev_err = 0.0_f32;
    let min_step = (mesh_radius * 5e-4).max(1e-4);

    for lod_level in 1..max_levels {
        if cur_tris.len() <= 2 {
            break;
        }
        let ratio = LEVEL_RATIOS
            .get(lod_level)
            .copied()
            .unwrap_or_else(|| 0.5_f32.powi(lod_level as i32));
        let target_tris = ((raw_tris.len() as f32 * ratio).floor() as usize)
            .min(cur_tris.len().saturating_sub(1))
            .max(1);

        let outcome = simplify_with_permissive_fallback(
            &cur_tris,
            positions,
            &topo.pos_ids,
            &strict_locked,
            &unlocked,
            target_tris,
            2.0,
            min_lod_reduction,
            sloppy_error_scale,
        );
        if outcome.used_sloppy_fallback {
            sloppy_fallback_count += 1;
        }
        if outcome.tris.is_empty() || outcome.tris.len() >= cur_tris.len() {
            break;
        }

        let level_err = prev_err + outcome.error.max(min_step);
        let prev_count = cur_tris.len() as f32;
        cur_tris = outcome.tris;
        prev_err = level_err;

        let cids = pack_morton_clusters(
            &cur_tris,
            positions,
            lod_level as u32,
            level_err,
            max_tris,
            max_verts,
            &mut all_indices,
            &mut clusters,
            &mut cluster_tris_store,
        );
        if cids.is_empty() {
            break;
        }

        lod_cluster_counts.push(cids.len() as u32);
        lod_triangle_counts.push(cur_tris.len() as u32);
        lod_reduction_ratios.push(cur_tris.len() as f32 / prev_count.max(1.0));
        lod_level_cids.push(cids);
        lod_level_errors.push(level_err);
    }

    // Wire whole-level monotonic parent error bands (`level k` -> `level k + 1` error) and
    // enclosing mesh-level parent sphere so exactly one LOD level is selected at any threshold.
    for (lvl, cids) in lod_level_cids.iter().enumerate() {
        let next_err = lod_level_errors
            .get(lvl + 1)
            .copied()
            .unwrap_or(ROOT_PARENT_ERROR);
        let parent_cid = lod_level_cids
            .get(lvl + 1)
            .and_then(|v| v.first().copied())
            .map(|c| c as u32);
        for &cid in cids {
            clusters[cid].parent_center = mesh_center.to_array();
            clusters[cid].parent_radius = mesh_radius;
            clusters[cid].parent_error = next_err;
            clusters[cid].parent_cluster = parent_cid;
        }
    }

    let gpu_clusters: Vec<GpuClusterBounds> = clusters.iter().map(ClusterMeta::to_gpu).collect();
    let lod_count = lod_cluster_counts.len() as u32;

    (
        ClusteredMesh {
            vertices,
            indices: all_indices,
            clusters,
            gpu_clusters,
            lod_count,
            lod_cluster_counts,
            lod_triangle_counts,
            mesh_center: mesh_center.to_array(),
            mesh_radius,
        },
        sloppy_fallback_count,
        lod_reduction_ratios,
    )
}

// ============================================================================
// 2. Adaptive Hi-Z Occlusion Controller
// ============================================================================

/// Configuration for [`AdaptiveOcclusionController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveOcclusionConfig {
    /// Minimum occlusion cull ratio (`occluded / frustum_visible`) required to enable Hi-Z during
    /// a probe frame (default `0.15` = 15%).
    pub min_cull_ratio_to_enable: f32,
    /// Minimum rolling occlusion cull ratio to keep Hi-Z enabled (hysteresis, default `0.10`).
    pub min_cull_ratio_to_stay_enabled: f32,
    /// Estimated fixed GPU cost of the Hi-Z pyramid build + occlusion test pass in milliseconds
    /// (default `0.35 ms`).
    pub hiz_pass_cost_ms: f32,
    /// Estimated GPU rasterization + shading cost saved per occluded cluster in milliseconds
    /// (default `0.0008 ms`, so ~438 occluded clusters break even against `0.35 ms`).
    pub per_cluster_draw_cost_ms: f32,
    /// Number of recent Hi-Z-measured frames in the rolling average window (default `16`).
    pub rolling_window_frames: usize,
    /// Minimum measured frames before an active controller can auto-disable (default `4`).
    pub min_warmup_frames: usize,
    /// Re-probe interval in frames while Hi-Z is disabled (default `60`).
    pub probe_interval_frames: u32,
    /// Immediate re-probe camera translation threshold in meters (default `5.0 m`).
    pub camera_pos_probe_threshold_m: f32,
    /// Immediate re-probe camera rotation threshold in degrees (default `25.0 deg`).
    pub camera_dir_probe_threshold_deg: f32,
    /// Minimum frustum-visible clusters required before Hi-Z can pay off (default `64`).
    pub min_clusters_for_hiz: u32,
}

impl Default for AdaptiveOcclusionConfig {
    fn default() -> Self {
        Self {
            min_cull_ratio_to_enable: 0.15,
            min_cull_ratio_to_stay_enabled: 0.10,
            hiz_pass_cost_ms: 0.35,
            per_cluster_draw_cost_ms: 0.0008,
            rolling_window_frames: 16,
            min_warmup_frames: 4,
            probe_interval_frames: 60,
            camera_pos_probe_threshold_m: 5.0,
            camera_dir_probe_threshold_deg: 25.0,
            min_clusters_for_hiz: 64,
        }
    }
}

/// Current operating state of [`AdaptiveOcclusionController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcclusionMode {
    /// Hi-Z occlusion culling is active.
    Enabled,
    /// Hi-Z occlusion culling is bypassed to avoid net GPU regression on open views.
    Disabled,
    /// Single-frame diagnostic probe while disabled to check if the camera entered an occluded view.
    Probing,
}

/// Per-frame occlusion statistics fed back into [`AdaptiveOcclusionController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OcclusionFrameSample {
    /// Number of clusters surviving frustum/LOD culling before Hi-Z occlusion testing.
    pub frustum_visible_clusters: u32,
    /// Number of clusters rejected by Hi-Z occlusion culling.
    pub occluded_clusters: u32,
    /// World-space camera position for this frame.
    pub camera_pos: [f32; 3],
    /// Normalized world-space camera forward vector for this frame.
    pub camera_forward: [f32; 3],
}

/// Decision returned by [`AdaptiveOcclusionController::begin_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveOcclusionDecision {
    /// Active controller mode for this frame.
    pub mode: OcclusionMode,
    /// Whether the renderer should execute the Hi-Z pyramid + occlusion cull pass this frame.
    pub should_run_hiz: bool,
    /// Rolling mean occlusion cull ratio (`0.0..=1.0`).
    pub rolling_cull_ratio: f32,
    /// Estimated net GPU frame-time savings in milliseconds (`> 0` = Hi-Z pays for itself).
    pub estimated_net_savings_ms: f32,
    /// Frames elapsed since the last probe while disabled.
    pub frames_since_last_probe: u32,
}

/// Self-tuning Hi-Z occlusion controller that automatically disables Hi-Z on open scenes where
/// pass overhead exceeds cluster savings, and periodically (or on large camera moves) re-probes.
#[derive(Clone, Debug)]
pub struct AdaptiveOcclusionController {
    config: AdaptiveOcclusionConfig,
    mode: OcclusionMode,
    ratio_window: VecDeque<f32>,
    occluded_window: VecDeque<f32>,
    frames_since_last_probe: u32,
    last_probe_camera_pos: Option<Vec3>,
    last_probe_camera_fwd: Option<Vec3>,
    total_probes: u64,
    total_disables: u64,
    total_enables: u64,
}

impl AdaptiveOcclusionController {
    /// Create a new adaptive occlusion controller starting in [`OcclusionMode::Enabled`].
    #[must_use]
    pub fn new(config: AdaptiveOcclusionConfig) -> Self {
        let cap = config.rolling_window_frames.max(1);
        Self {
            config,
            mode: OcclusionMode::Enabled,
            ratio_window: VecDeque::with_capacity(cap),
            occluded_window: VecDeque::with_capacity(cap),
            frames_since_last_probe: 0,
            last_probe_camera_pos: None,
            last_probe_camera_fwd: None,
            total_probes: 0,
            total_disables: 0,
            total_enables: 0,
        }
    }

    /// Evaluate whether Hi-Z occlusion culling should run for the upcoming frame.
    #[must_use]
    pub fn begin_frame(
        &mut self,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
    ) -> AdaptiveOcclusionDecision {
        let cam_pos = Vec3::from_array(camera_pos);
        let cam_fwd = Vec3::from_array(camera_forward).normalize_or_zero();

        if self.mode == OcclusionMode::Disabled {
            self.frames_since_last_probe = self.frames_since_last_probe.saturating_add(1);

            let interval_hit =
                self.frames_since_last_probe >= self.config.probe_interval_frames.max(1);
            let pos_jump = self.last_probe_camera_pos.is_some_and(|prev| {
                prev.distance(cam_pos) >= self.config.camera_pos_probe_threshold_m
            });
            let dir_jump = self.last_probe_camera_fwd.is_some_and(|prev| {
                if prev.length_squared() < 1e-6 || cam_fwd.length_squared() < 1e-6 {
                    return false;
                }
                let cos_thresh = self
                    .config
                    .camera_dir_probe_threshold_deg
                    .to_radians()
                    .cos();
                prev.dot(cam_fwd) <= cos_thresh
            });

            if interval_hit || pos_jump || dir_jump {
                self.mode = OcclusionMode::Probing;
                self.total_probes += 1;
                self.frames_since_last_probe = 0;
            }
        }

        let should_run_hiz = matches!(self.mode, OcclusionMode::Enabled | OcclusionMode::Probing);
        AdaptiveOcclusionDecision {
            mode: self.mode,
            should_run_hiz,
            rolling_cull_ratio: self.rolling_cull_ratio(),
            estimated_net_savings_ms: self.estimated_net_savings_ms(),
            frames_since_last_probe: self.frames_since_last_probe,
        }
    }

    /// Record completed frame occlusion statistics and update the controller state machine.
    pub fn record_frame_stats(&mut self, sample: OcclusionFrameSample) {
        let cam_pos = Vec3::from_array(sample.camera_pos);
        let cam_fwd = Vec3::from_array(sample.camera_forward).normalize_or_zero();

        if self.mode == OcclusionMode::Disabled {
            return;
        }

        let visible = sample.frustum_visible_clusters;
        let occluded = sample.occluded_clusters.min(visible);
        let ratio = if visible > 0 {
            occluded as f32 / visible as f32
        } else {
            0.0
        };
        let sample_net_ms =
            (occluded as f32) * self.config.per_cluster_draw_cost_ms - self.config.hiz_pass_cost_ms;

        match self.mode {
            OcclusionMode::Probing => {
                self.last_probe_camera_pos = Some(cam_pos);
                self.last_probe_camera_fwd = Some(cam_fwd);
                self.frames_since_last_probe = 0;

                if visible >= self.config.min_clusters_for_hiz
                    && ratio >= self.config.min_cull_ratio_to_enable
                    && sample_net_ms >= 0.0
                {
                    // Probe succeeded: re-enable Hi-Z and seed rolling window with this sample.
                    self.ratio_window.clear();
                    self.occluded_window.clear();
                    self.push_sample(ratio, occluded as f32);
                    self.mode = OcclusionMode::Enabled;
                    self.total_enables += 1;
                } else {
                    // Still an open/low-occlusion view: stay disabled until next probe trigger.
                    self.mode = OcclusionMode::Disabled;
                }
            }
            OcclusionMode::Enabled => {
                self.push_sample(ratio, occluded as f32);
                let warmup = self.config.min_warmup_frames.max(1);
                if self.ratio_window.len() >= warmup {
                    let rolling_ratio = self.rolling_cull_ratio();
                    let net_ms = self.estimated_net_savings_ms();
                    let too_small = visible < self.config.min_clusters_for_hiz;
                    if too_small
                        || rolling_ratio < self.config.min_cull_ratio_to_stay_enabled
                        || net_ms < 0.0
                    {
                        self.mode = OcclusionMode::Disabled;
                        self.frames_since_last_probe = 0;
                        self.last_probe_camera_pos = Some(cam_pos);
                        self.last_probe_camera_fwd = Some(cam_fwd);
                        self.total_disables += 1;
                    }
                }
            }
            OcclusionMode::Disabled => {}
        }
    }

    /// Convenience adapter directly ingesting GPU readback stats from `NaniteClusterCullerGpu`.
    pub fn record_gpu_stats(
        &mut self,
        cull_stats: GpuClusterCullStats,
        hiz_stats: GpuHiZCullStats,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
    ) {
        let frustum_visible = cull_stats
            .visible_draws
            .saturating_add(hiz_stats.culled_hiz);
        self.record_frame_stats(OcclusionFrameSample {
            frustum_visible_clusters: frustum_visible,
            occluded_clusters: hiz_stats.culled_hiz,
            camera_pos,
            camera_forward,
        });
    }

    fn push_sample(&mut self, ratio: f32, occluded: f32) {
        let cap = self.config.rolling_window_frames.max(1);
        if self.ratio_window.len() >= cap {
            self.ratio_window.pop_front();
        }
        if self.occluded_window.len() >= cap {
            self.occluded_window.pop_front();
        }
        self.ratio_window.push_back(ratio);
        self.occluded_window.push_back(occluded);
    }

    /// Current operating mode.
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> OcclusionMode {
        self.mode
    }

    /// Rolling mean occlusion cull ratio in `[0.0, 1.0]`.
    #[must_use]
    pub fn rolling_cull_ratio(&self) -> f32 {
        if self.ratio_window.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.ratio_window.iter().sum();
        sum / (self.ratio_window.len() as f32)
    }

    /// Estimated net GPU frame-time savings in ms (`avg_occluded * per_cluster_ms - hiz_pass_ms`).
    #[must_use]
    pub fn estimated_net_savings_ms(&self) -> f32 {
        if self.occluded_window.is_empty() {
            return 0.0;
        }
        let avg_occluded =
            self.occluded_window.iter().sum::<f32>() / (self.occluded_window.len() as f32);
        avg_occluded * self.config.per_cluster_draw_cost_ms - self.config.hiz_pass_cost_ms
    }

    /// Total number of re-probe frames triggered while disabled.
    #[inline]
    #[must_use]
    pub const fn total_probes(&self) -> u64 {
        self.total_probes
    }

    /// Total number of times Hi-Z was auto-disabled due to insufficient payoff.
    #[inline]
    #[must_use]
    pub const fn total_disables(&self) -> u64 {
        self.total_disables
    }

    /// Total number of times Hi-Z was re-enabled after a successful probe.
    #[inline]
    #[must_use]
    pub const fn total_enables(&self) -> u64 {
        self.total_enables
    }
}

// ============================================================================
// 3. Orthographic / Directional Shadow-Cascade GPU Cluster Culler
// ============================================================================

/// 112-byte uniform block passed to `cs_cull_ortho_shadow_clusters` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuOrthoShadowCullUniforms {
    /// Orthographic shadow cascade `projection * view` matrix (6 frustum planes extracted on GPU).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = unit world-space directional light ray direction (from light toward scene),
    /// `w` = conservative vertex-displacement bounding-sphere expansion `displacement_pad_m`.
    pub light_dir_pad: [f32; 4],
    /// `x` = `ortho_world_height` (`> 0.0`), `y` = `shadow_map_height_px` (`> 0.0`),
    /// `z` = `texel_error_threshold` (`> 0.0`), `w` = `cascade_index as f32`.
    pub ortho_err_params: [f32; 4],
    /// `x` = `total_draw_descs`, `y` = `max_indirect_draws`, `z` = `cull_flags`, `w` = `cascade_index`.
    pub counts_flags: [u32; 4],
}

const _: () = assert!(size_of::<GpuOrthoShadowCullUniforms>() == 112);
const _: () = assert!(align_of::<GpuOrthoShadowCullUniforms>() == 16);

/// Per-cascade orthographic directional shadow culling parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthoShadowCullParams {
    /// Cascade orthographic `projection * view` matrix (`z in [0, 1]` WebGPU clip space).
    pub view_proj: Mat4,
    /// Unit directional light ray vector in world space (pointing from light toward scene).
    pub light_dir_world: Vec3,
    /// Orthographic frustum height in world meters (`top - bottom`).
    pub ortho_world_height: f32,
    /// Shadow map height in texels (e.g. `2048.0`).
    pub shadow_map_height_px: f32,
    /// Maximum allowed projected error in shadow map texels (default `1.0`).
    pub texel_error_threshold: f32,
    /// Conservative world-space bounding-sphere expansion in meters for wind-swayed foliage /
    /// vertex displacement shaders (`0.0` for rigid geometry).
    pub displacement_pad_m: f32,
    /// Cascade index (`0..4`).
    pub cascade_index: u32,
    /// Bitmask of `ORTHO_CULL_FLAG_*`.
    pub cull_flags: u32,
}

impl OrthoShadowCullParams {
    /// Convert parameters into packed 112-byte [`GpuOrthoShadowCullUniforms`].
    #[must_use]
    pub fn to_uniforms(
        &self,
        total_draw_descs: u32,
        max_indirect_draws: u32,
    ) -> GpuOrthoShadowCullUniforms {
        let dir = self.light_dir_world.normalize_or_zero();
        GpuOrthoShadowCullUniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            light_dir_pad: [dir.x, dir.y, dir.z, self.displacement_pad_m.max(0.0)],
            ortho_err_params: [
                self.ortho_world_height.max(1e-4),
                self.shadow_map_height_px.max(1.0),
                self.texel_error_threshold.max(1e-4),
                self.cascade_index as f32,
            ],
            counts_flags: [
                total_draw_descs,
                max_indirect_draws,
                self.cull_flags,
                self.cascade_index,
            ],
        }
    }
}

/// Dedicated `wgpu 30` WGSL compute shader for orthographic directional light shadow-cascade
/// cluster culling, exact orthographic texel-space error LOD selection, displacement-padded
/// frustum culling, and parallel-ray local-space backface normal-cone culling.
pub const NANITE_ORTHO_SHADOW_CULL_WGSL: &str = r#"
const ORTHO_CULL_FLAG_FRUSTUM: u32 = 1u;
const ORTHO_CULL_FLAG_BACKFACE: u32 = 2u;
const ORTHO_CULL_FLAG_LOD: u32 = 4u;
const ORTHO_CULL_FLAG_ZERO_FIRST_INSTANCE: u32 = 8u;

const INST_FLAG_DISABLE_BACKFACE: u32 = 1u;
const INST_FLAG_FORCE_LOD0: u32 = 2u;

const SINGLE_DRAW_VERTEX_COUNT: u32 = 384u;

struct GpuClusterBounds {
    bounds_sphere: vec4<f32>,
    normal_cone: vec4<f32>,
    parent_sphere: vec4<f32>,
    errors_and_draw: vec4<u32>,
};

struct GpuClusterInstance {
    model: mat4x4<f32>,
    tint_flags: vec4<f32>,
    mesh_info: vec4<u32>,
};

struct GpuClusterDrawDesc {
    instance_index: u32,
    cluster_index: u32,
    base_vertex: i32,
    draw_flags: u32,
};

struct GpuDrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct GpuVisibleClusterDraw {
    instance_index: u32,
    cluster_index: u32,
    lod_level: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    draw_flags: u32,
    reserved: u32,
};

struct GpuOrthoShadowCullUniforms {
    view_proj: mat4x4<f32>,
    light_dir_pad: vec4<f32>,
    ortho_err_params: vec4<f32>,
    counts_flags: vec4<u32>,
};

struct GpuClusterCullStatsAtomic {
    visible_draws: atomic<u32>,
    culled_frustum: atomic<u32>,
    culled_backface: atomic<u32>,
    culled_lod: atomic<u32>,
    lod0_drawn: atomic<u32>,
    lod1_drawn: atomic<u32>,
    lod2_plus_drawn: atomic<u32>,
    total_tested: atomic<u32>,
};

struct GpuDrawIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u_cull: GpuOrthoShadowCullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuClusterBounds>;
@group(0) @binding(2) var<storage, read> instances: array<GpuClusterInstance>;
@group(0) @binding(3) var<storage, read> draw_descs: array<GpuClusterDrawDesc>;
@group(0) @binding(4) var<storage, read_write> indirect_draws: array<GpuDrawIndexedIndirectArgs>;
@group(0) @binding(5) var<storage, read_write> visible_draws: array<GpuVisibleClusterDraw>;
@group(0) @binding(6) var<storage, read_write> stats: GpuClusterCullStatsAtomic;
@group(0) @binding(7) var<storage, read_write> single_draw_indirect: GpuDrawIndirectArgsAtomic;

var<workgroup> wg_planes: array<vec4<f32>, 6>;

fn normalize_plane(p: vec4<f32>) -> vec4<f32> {
    let len = length(p.xyz);
    return select(vec4<f32>(0.0, 0.0, 0.0, 1.0), p / len, len > 1e-8);
}

fn extract_frustum_planes(vp: mat4x4<f32>) -> array<vec4<f32>, 6> {
    let r0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let r1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let r2 = vec4<f32>(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    let r3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    return array<vec4<f32>, 6>(
        normalize_plane(r3 + r0),
        normalize_plane(r3 - r0),
        normalize_plane(r3 + r1),
        normalize_plane(r3 - r1),
        normalize_plane(r2),
        normalize_plane(r3 - r2),
    );
}

fn project_ortho_error_px(world_err_m: f32) -> f32 {
    if (world_err_m <= 0.0) {
        return 0.0;
    }
    if (world_err_m > 1.0e20) {
        return 1.0e20;
    }
    let ortho_h = max(u_cull.ortho_err_params.x, 1e-4);
    let shadow_h_px = u_cull.ortho_err_params.y;
    return (world_err_m / ortho_h) * shadow_h_px;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_ortho_shadow_clusters(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x == 0u) {
        wg_planes = extract_frustum_planes(u_cull.view_proj);
    }
    workgroupBarrier();

    let idx = gid.x;
    let total_descs = u_cull.counts_flags.x;
    if (idx == 0u && total_descs > 0u) {
        single_draw_indirect.vertex_count = SINGLE_DRAW_VERTEX_COUNT;
        atomicStore(&stats.total_tested, total_descs);
    }
    if (idx >= total_descs) {
        return;
    }

    let desc = draw_descs[idx];
    let inst = instances[desc.instance_index];
    let cluster = clusters[desc.cluster_index];
    let cull_flags = u_cull.counts_flags.z;
    let inst_flags = inst.mesh_info.w;

    let c0 = inst.model[0].xyz;
    let c1 = inst.model[1].xyz;
    let c2 = inst.model[2].xyz;
    let max_scale = max(max(length(c0), length(c1)), length(c2));
    let world_center = (inst.model * vec4<f32>(cluster.bounds_sphere.xyz, 1.0)).xyz;
    let displacement_pad = max(u_cull.light_dir_pad.w, 0.0);
    let world_radius = cluster.bounds_sphere.w * max_scale + displacement_pad;

    // 1. 6-plane orthographic cascade frustum culling (with conservative displacement expansion)
    if ((cull_flags & ORTHO_CULL_FLAG_FRUSTUM) != 0u) {
        for (var p: u32 = 0u; p < 6u; p = p + 1u) {
            let pl = wg_planes[p];
            if (dot(pl.xyz, world_center) + pl.w < -world_radius) {
                atomicAdd(&stats.culled_frustum, 1u);
                return;
            }
        }
    }

    // 2. Parallel-ray local-space backface normal-cone culling (no eye position division!)
    let cutoff = cluster.normal_cone.w;
    if ((cull_flags & ORTHO_CULL_FLAG_BACKFACE) != 0u
        && (inst_flags & INST_FLAG_DISABLE_BACKFACE) == 0u
        && cutoff < 0.9995
    ) {
        let row0 = cross(c1, c2);
        let row1 = cross(c2, c0);
        let row2 = cross(c0, c1);
        let det = dot(c0, row0);
        if (det > 1e-8) {
            let light_world = u_cull.light_dir_pad.xyz;
            let light_local_raw = vec3<f32>(
                dot(row0, light_world),
                dot(row1, light_world),
                dot(row2, light_world),
            ) / det;
            let light_len = length(light_local_raw);
            if (light_len > 1e-8) {
                let light_local = light_local_raw / light_len;
                if (dot(light_local, cluster.normal_cone.xyz) >= cutoff) {
                    atomicAdd(&stats.culled_backface, 1u);
                    return;
                }
            }
        }
    }

    // 3. Exact orthographic screen-space error LOD selection (distance-independent)
    let self_err_local = bitcast<f32>(cluster.errors_and_draw.x);
    let parent_err_local = bitcast<f32>(cluster.errors_and_draw.y);
    let packed_meta = cluster.errors_and_draw.w;
    let index_count = packed_meta & 0xFFFFu;
    let lod_level = (packed_meta >> 16u) & 0xFFu;

    if ((cull_flags & ORTHO_CULL_FLAG_LOD) != 0u && (inst_flags & INST_FLAG_FORCE_LOD0) == 0u) {
        let self_err_px = project_ortho_error_px(self_err_local * max_scale);
        let parent_err_px = project_ortho_error_px(parent_err_local * max_scale);
        let threshold_px = u_cull.ortho_err_params.z;

        if (!(self_err_px < threshold_px && parent_err_px >= threshold_px)) {
            atomicAdd(&stats.culled_lod, 1u);
            return;
        }
    } else if (lod_level != 0u) {
        atomicAdd(&stats.culled_lod, 1u);
        return;
    }

    // 4. Compact surviving shadow cluster atomically into indirect draw buffers
    let slot = atomicAdd(&stats.visible_draws, 1u);
    if (lod_level == 0u) {
        atomicAdd(&stats.lod0_drawn, 1u);
    } else if (lod_level == 1u) {
        atomicAdd(&stats.lod1_drawn, 1u);
    } else {
        atomicAdd(&stats.lod2_plus_drawn, 1u);
    }
    atomicAdd(&single_draw_indirect.instance_count, 1u);

    if (slot < u_cull.counts_flags.y) {
        let first_index = cluster.errors_and_draw.z;
        let out_first_instance = select(
            inst.mesh_info.z,
            0u,
            (cull_flags & ORTHO_CULL_FLAG_ZERO_FIRST_INSTANCE) != 0u,
        );
        indirect_draws[slot] = GpuDrawIndexedIndirectArgs(
            index_count,
            1u,
            first_index,
            desc.base_vertex,
            out_first_instance,
        );
        visible_draws[slot] = GpuVisibleClusterDraw(
            desc.instance_index,
            desc.cluster_index,
            lod_level,
            first_index,
            index_count,
            desc.base_vertex,
            desc.draw_flags,
            u_cull.counts_flags.w,
        );
    }
}
"#;

/// Deterministic CPU mirror of [`NANITE_ORTHO_SHADOW_CULL_WGSL`] for exact verification and
/// headless simulation parity.
#[must_use]
pub fn cull_ortho_shadow_clusters_cpu(
    clusters: &[GpuClusterBounds],
    instances: &[GpuClusterInstance],
    draw_descs: &[GpuClusterDrawDesc],
    params: &OrthoShadowCullParams,
) -> (
    GpuClusterCullStats,
    Vec<GpuDrawIndexedIndirectArgs>,
    Vec<GpuVisibleClusterDraw>,
) {
    let vp = params.view_proj.to_cols_array_2d();
    let planes = extract_frustum_planes_cpu(vp);
    let light_world = params.light_dir_world.normalize_or_zero();
    let ortho_h = params.ortho_world_height.max(1e-4);
    let shadow_h_px = params.shadow_map_height_px.max(1.0);
    let threshold_px = params.texel_error_threshold.max(1e-4);
    let displacement_pad = params.displacement_pad_m.max(0.0);
    let cull_flags = params.cull_flags;

    let project_ortho = |world_err_m: f32| -> f32 {
        if world_err_m <= 0.0 {
            0.0
        } else if world_err_m > 1.0e20 {
            1.0e20
        } else {
            (world_err_m / ortho_h) * shadow_h_px
        }
    };

    let mut stats = GpuClusterCullStats {
        total_tested: draw_descs.len() as u32,
        ..Default::default()
    };
    let mut indirect = Vec::new();
    let mut visible = Vec::new();

    for desc in draw_descs {
        let inst = instances[desc.instance_index as usize];
        let cluster = clusters[desc.cluster_index as usize];
        let inst_flags = inst.mesh_info[3];

        let model = Mat4::from_cols_array_2d(&inst.model);
        let c0 = Vec3::new(inst.model[0][0], inst.model[0][1], inst.model[0][2]);
        let c1 = Vec3::new(inst.model[1][0], inst.model[1][1], inst.model[1][2]);
        let c2 = Vec3::new(inst.model[2][0], inst.model[2][1], inst.model[2][2]);
        let max_scale = c0.length().max(c1.length()).max(c2.length());

        let local_center = Vec3::new(
            cluster.bounds_sphere[0],
            cluster.bounds_sphere[1],
            cluster.bounds_sphere[2],
        );
        let world_center = model.transform_point3(local_center);
        let world_radius = cluster.bounds_sphere[3] * max_scale + displacement_pad;

        // 1. 6-plane orthographic frustum sphere cull.
        if (cull_flags & ORTHO_CULL_FLAG_FRUSTUM) != 0 {
            let mut outside = false;
            for pl in &planes {
                let d = pl[0] * world_center.x
                    + pl[1] * world_center.y
                    + pl[2] * world_center.z
                    + pl[3];
                if d < -world_radius {
                    outside = true;
                    break;
                }
            }
            if outside {
                stats.culled_frustum += 1;
                continue;
            }
        }

        // 2. Parallel-ray local-space backface normal-cone cull.
        let cutoff = cluster.normal_cone[3];
        if (cull_flags & ORTHO_CULL_FLAG_BACKFACE) != 0
            && (inst_flags & INSTANCE_FLAG_DISABLE_BACKFACE) == 0
            && cutoff < 0.9995
        {
            let row0 = c1.cross(c2);
            let row1 = c2.cross(c0);
            let row2 = c0.cross(c1);
            let det = c0.dot(row0);
            if det > 1e-8 {
                let light_local_raw = Vec3::new(
                    row0.dot(light_world),
                    row1.dot(light_world),
                    row2.dot(light_world),
                ) / det;
                let light_len = light_local_raw.length();
                if light_len > 1e-8 {
                    let light_local = light_local_raw / light_len;
                    let cone_axis = Vec3::new(
                        cluster.normal_cone[0],
                        cluster.normal_cone[1],
                        cluster.normal_cone[2],
                    );
                    if light_local.dot(cone_axis) >= cutoff {
                        stats.culled_backface += 1;
                        continue;
                    }
                }
            }
        }

        // 3. Exact orthographic screen-space error LOD selection.
        let self_err_local = cluster.self_error();
        let parent_err_local = cluster.parent_error();
        let index_count = cluster.index_count();
        let lod_level = cluster.lod_level();

        if (cull_flags & ORTHO_CULL_FLAG_LOD) != 0 && (inst_flags & INSTANCE_FLAG_FORCE_LOD0) == 0 {
            let self_err_px = project_ortho(self_err_local * max_scale);
            let parent_err_px = project_ortho(parent_err_local * max_scale);
            if !(self_err_px < threshold_px && parent_err_px >= threshold_px) {
                stats.culled_lod += 1;
                continue;
            }
        } else if lod_level != 0 {
            stats.culled_lod += 1;
            continue;
        }

        // 4. Compact surviving draw.
        stats.visible_draws += 1;
        match lod_level {
            0 => stats.lod0_drawn += 1,
            1 => stats.lod1_drawn += 1,
            _ => stats.lod2_plus_drawn += 1,
        }

        let first_index = cluster.first_index();
        let out_first_instance = if (cull_flags & ORTHO_CULL_FLAG_ZERO_FIRST_INSTANCE) != 0 {
            0
        } else {
            inst.mesh_info[2]
        };

        indirect.push(GpuDrawIndexedIndirectArgs {
            index_count,
            instance_count: 1,
            first_index,
            base_vertex: desc.base_vertex,
            first_instance: out_first_instance,
        });
        visible.push(GpuVisibleClusterDraw {
            instance_index: desc.instance_index,
            cluster_index: desc.cluster_index,
            lod_level,
            first_index,
            index_count,
            base_vertex: desc.base_vertex,
            draw_flags: desc.draw_flags,
            reserved: params.cascade_index,
        });
    }

    (stats, indirect, visible)
}

fn normalize_plane_cpu(p: [f32; 4]) -> [f32; 4] {
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    if len > 1e-8 {
        [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn extract_frustum_planes_cpu(vp: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let r0 = [vp[0][0], vp[1][0], vp[2][0], vp[3][0]];
    let r1 = [vp[0][1], vp[1][1], vp[2][1], vp[3][1]];
    let r2 = [vp[0][2], vp[1][2], vp[2][2], vp[3][2]];
    let r3 = [vp[0][3], vp[1][3], vp[2][3], vp[3][3]];
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    [
        normalize_plane_cpu(add(r3, r0)),
        normalize_plane_cpu(sub(r3, r0)),
        normalize_plane_cpu(add(r3, r1)),
        normalize_plane_cpu(sub(r3, r1)),
        normalize_plane_cpu(r2),
        normalize_plane_cpu(sub(r3, r2)),
    ]
}

/// Hardware `wgpu 30` orthographic directional shadow-cascade cluster culler.
#[derive(Debug)]
pub struct OrthoShadowClusterCullerGpu {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    clusters_buffer: wgpu::Buffer,
    instances_buffer: wgpu::Buffer,
    draw_descs_buffer: wgpu::Buffer,
    indirect_buffer: wgpu::Buffer,
    visible_draws_buffer: wgpu::Buffer,
    stats_buffer: wgpu::Buffer,
    single_draw_indirect_buffer: wgpu::Buffer,
    total_draw_descs: u32,
    instance_capacity: u32,
    max_indirect_draws: u32,
    supports_indirect_first_instance: bool,
}

impl OrthoShadowClusterCullerGpu {
    /// Allocate resident GPU buffers and compile `cs_cull_ortho_shadow_clusters` on `device`.
    pub fn new(
        device: &wgpu::Device,
        clusters: &[GpuClusterBounds],
        instances: &[GpuClusterInstance],
        draw_descs: &[GpuClusterDrawDesc],
    ) -> Result<Self, NaniteClusterError> {
        let total_draw_descs = draw_descs.len() as u32;
        let max_indirect_draws = total_draw_descs.max(1);
        let instance_capacity = (instances.len() as u32).max(1);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_ortho_shadow_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_ORTHO_SHADOW_CULL_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_ortho_shadow_cull_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_ortho_shadow_cull_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_ortho_shadow_clusters"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_cull_ortho_shadow_clusters"),
            compilation_options: Default::default(),
            cache: None,
        });

        let init_uniform = GpuOrthoShadowCullUniforms::default();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_ortho_shadow_uniforms"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_cluster = [GpuClusterBounds::default()];
        let clusters_slice = if clusters.is_empty() {
            &dummy_cluster[..]
        } else {
            clusters
        };
        let clusters_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_ortho_shadow_clusters"),
            contents: bytemuck::cast_slice(clusters_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_instance = [GpuClusterInstance::default()];
        let instances_slice = if instances.is_empty() {
            &dummy_instance[..]
        } else {
            instances
        };
        let instances_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_ortho_shadow_instances"),
            contents: bytemuck::cast_slice(instances_slice),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_desc = [GpuClusterDrawDesc::default()];
        let descs_slice = if draw_descs.is_empty() {
            &dummy_desc[..]
        } else {
            draw_descs
        };
        let draw_descs_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_ortho_shadow_draw_descs"),
            contents: bytemuck::cast_slice(descs_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_bytes =
            (max_indirect_draws as u64) * (size_of::<GpuDrawIndexedIndirectArgs>() as u64);
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_shadow_indirect_draws"),
            size: indirect_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let visible_bytes =
            (max_indirect_draws as u64) * (size_of::<GpuVisibleClusterDraw>() as u64);
        let visible_draws_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_shadow_visible_draws"),
            size: visible_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let stats_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_shadow_stats"),
            size: size_of::<GpuClusterCullStats>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let single_draw_indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_shadow_single_draw_indirect"),
            size: size_of::<GpuDrawIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_ortho_shadow_cull_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: clusters_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instances_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: draw_descs_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: visible_draws_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: stats_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: single_draw_indirect_buffer.as_entire_binding(),
                },
            ],
        });

        let supports_indirect_first_instance = device
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);

        Ok(Self {
            pipeline,
            bind_group,
            uniform_buffer,
            clusters_buffer,
            instances_buffer,
            draw_descs_buffer,
            indirect_buffer,
            visible_draws_buffer,
            stats_buffer,
            single_draw_indirect_buffer,
            total_draw_descs,
            instance_capacity,
            max_indirect_draws,
            supports_indirect_first_instance,
        })
    }

    /// Build an orthographic shadow culler directly from clustered meshes and `(mesh_idx, model,
    /// tint, flags)` instance placements.
    pub fn from_clustered_meshes(
        device: &wgpu::Device,
        meshes: &[&ClusteredMesh],
        placements: &[(usize, Mat4, [f32; 4], u32)],
    ) -> Result<Self, NaniteClusterError> {
        let scene = pack_combined_cluster_scene(meshes, placements);
        Self::new(device, &scene.clusters, &scene.instances, &scene.draw_descs)
    }

    /// Update resident instance transforms in-place without reallocating GPU buffers.
    pub fn update_instances(
        &self,
        queue: &wgpu::Queue,
        instances: &[GpuClusterInstance],
    ) -> Result<(), NaniteClusterError> {
        if instances.len() as u32 > self.instance_capacity {
            return Err(NaniteClusterError::InvalidInput(format!(
                "instance count {} exceeds culler capacity {}",
                instances.len(),
                self.instance_capacity
            )));
        }
        if !instances.is_empty() {
            queue.write_buffer(&self.instances_buffer, 0, bytemuck::cast_slice(instances));
        }
        Ok(())
    }

    /// Encode orthographic shadow-cascade cluster culling into `encoder`.
    pub fn encode_cull(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        params: &OrthoShadowCullParams,
    ) {
        let mut effective = *params;
        if !self.supports_indirect_first_instance {
            effective.cull_flags |= ORTHO_CULL_FLAG_ZERO_FIRST_INSTANCE;
        }
        let uniforms = effective.to_uniforms(self.total_draw_descs, self.max_indirect_draws);
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        encoder.clear_buffer(&self.stats_buffer, 0, None);
        encoder.clear_buffer(&self.single_draw_indirect_buffer, 0, None);
        encoder.clear_buffer(&self.indirect_buffer, 0, None);

        if self.total_draw_descs == 0 {
            return;
        }

        let workgroups = self.total_draw_descs.div_ceil(NANITE_CULL_WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nanite_ortho_shadow_cull_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Read back atomic culling statistics after submitting `encode_cull`.
    pub fn stats_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuClusterCullStats, NaniteClusterError> {
        let byte_len = size_of::<GpuClusterCullStats>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_shadow_stats_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_ortho_shadow_stats_copy"),
        });
        enc.copy_buffer_to_buffer(&self.stats_buffer, 0, &staging, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(*bytemuck::from_bytes::<GpuClusterCullStats>(&raw))
    }

    /// Read back stats, compacted indirect draw arguments, and visible cluster draw descriptors.
    pub fn readback_indirect_draws(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<
        (
            GpuClusterCullStats,
            Vec<GpuDrawIndexedIndirectArgs>,
            Vec<GpuVisibleClusterDraw>,
        ),
        NaniteClusterError,
    > {
        let stats = self.stats_readback(device, queue)?;
        let count = (stats.visible_draws.min(self.max_indirect_draws)) as usize;
        if count == 0 {
            return Ok((stats, Vec::new(), Vec::new()));
        }

        let ind_bytes = (count * size_of::<GpuDrawIndexedIndirectArgs>()) as u64;
        let vis_bytes = (count * size_of::<GpuVisibleClusterDraw>()) as u64;

        let ind_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_ind_staging"),
            size: ind_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ortho_vis_staging"),
            size: vis_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_ortho_indirect_copy"),
        });
        enc.copy_buffer_to_buffer(&self.indirect_buffer, 0, &ind_staging, 0, ind_bytes);
        enc.copy_buffer_to_buffer(&self.visible_draws_buffer, 0, &vis_staging, 0, vis_bytes);
        queue.submit(Some(enc.finish()));

        let ind_raw = read_mapped_bytes(device, &ind_staging, ind_bytes as usize)?;
        let vis_raw = read_mapped_bytes(device, &vis_staging, vis_bytes as usize)?;
        let draws: Vec<GpuDrawIndexedIndirectArgs> = bytemuck::cast_slice(&ind_raw).to_vec();
        let visibles: Vec<GpuVisibleClusterDraw> = bytemuck::cast_slice(&vis_raw).to_vec();
        Ok((stats, draws, visibles))
    }

    /// Indirect draw buffer (`GpuDrawIndexedIndirectArgs`) ready for shadow render pass.
    #[inline]
    #[must_use]
    pub fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buffer
    }

    /// Atomic stats buffer (`visible_draws` at offset `0` for `multi_draw_indexed_indirect_count`).
    #[inline]
    #[must_use]
    pub fn draw_count_buffer(&self) -> &wgpu::Buffer {
        &self.stats_buffer
    }

    /// Compacted [`GpuVisibleClusterDraw`] buffer.
    #[inline]
    #[must_use]
    pub fn visible_draws_buffer(&self) -> &wgpu::Buffer {
        &self.visible_draws_buffer
    }

    /// Single-draw [`GpuDrawIndirectArgs`] buffer for vertex-pulling shadow passes.
    #[inline]
    #[must_use]
    pub fn single_draw_indirect_buffer(&self) -> &wgpu::Buffer {
        &self.single_draw_indirect_buffer
    }

    /// Resident [`GpuClusterBounds`] storage buffer.
    #[inline]
    #[must_use]
    pub fn clusters_buffer(&self) -> &wgpu::Buffer {
        &self.clusters_buffer
    }

    /// Resident [`GpuClusterInstance`] storage buffer.
    #[inline]
    #[must_use]
    pub fn instances_buffer(&self) -> &wgpu::Buffer {
        &self.instances_buffer
    }

    /// Resident [`GpuClusterDrawDesc`] storage buffer.
    #[inline]
    #[must_use]
    pub fn draw_descs_buffer(&self) -> &wgpu::Buffer {
        &self.draw_descs_buffer
    }
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn read_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, NaniteClusterError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|_| NaniteClusterError::Execution("GPU readback channel closed".into()))?
        .map_err(|e| NaniteClusterError::Execution(format!("GPU buffer map failed: {e}")))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| NaniteClusterError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

// ============================================================================
// 4. Unit & Live Apple Silicon Metal GPU Verification Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    type TestMeshData = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>);

    /// Closed smooth UV-sphere mesh (watertight, low hard-edge ratio).
    fn make_smooth_uv_sphere(stacks: usize, slices: usize, radius: f32) -> TestMeshData {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        // North pole (index 0)
        positions.push([0.0, radius, 0.0]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.5, 0.0]);

        for s in 1..stacks {
            let phi = std::f32::consts::PI * (s as f32) / (stacks as f32);
            let y = radius * phi.cos();
            let ring_r = radius * phi.sin();
            for sl in 0..slices {
                let theta = std::f32::consts::TAU * (sl as f32) / (slices as f32);
                let x = ring_r * theta.cos();
                let z = ring_r * theta.sin();
                let n = Vec3::new(x, y, z).normalize();
                positions.push([x, y, z]);
                normals.push(n.to_array());
                uvs.push([(sl as f32) / (slices as f32), (s as f32) / (stacks as f32)]);
            }
        }

        // South pole
        let south = positions.len() as u32;
        positions.push([0.0, -radius, 0.0]);
        normals.push([0.0, -1.0, 0.0]);
        uvs.push([0.5, 1.0]);

        // Top cap
        for sl in 0..slices {
            let a = 1 + sl as u32;
            let b = 1 + ((sl + 1) % slices) as u32;
            indices.extend_from_slice(&[0, b, a]);
        }
        // Middle bands
        for s in 0..(stacks - 2) {
            let r0 = 1 + (s * slices) as u32;
            let r1 = r0 + slices as u32;
            for sl in 0..slices {
                let next = ((sl + 1) % slices) as u32;
                let a = r0 + sl as u32;
                let b = r0 + next;
                let c = r1 + sl as u32;
                let d = r1 + next;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        // Bottom cap
        let last_ring = 1 + ((stacks - 2) * slices) as u32;
        for sl in 0..slices {
            let a = last_ring + sl as u32;
            let b = last_ring + ((sl + 1) % slices) as u32;
            indices.extend_from_slice(&[a, b, south]);
        }

        (positions, normals, uvs, indices)
    }

    /// Faceted hard-edge building mesh: closed watertight surface where every triangle has split
    /// flat-shaded vertices (simulating hard-edged architecture with sharp normals/UV seams).
    fn make_faceted_building_grid(nx: usize, ny: usize, nz: usize) -> TestMeshData {
        // Build a closed box subdivided into (nx, ny, nz) quads on all 6 faces, with split
        // vertices per quad so every interior edge across quads has distinct vertex indices.
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        let mut push_quad = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, n: Vec3| {
            let base = positions.len() as u32;
            for (p, uv) in [
                (p0, [0.0, 0.0]),
                (p1, [1.0, 0.0]),
                (p2, [1.0, 1.0]),
                (p3, [0.0, 1.0]),
            ] {
                positions.push(p.to_array());
                normals.push(n.to_array());
                uvs.push(uv);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };

        let sx = 10.0_f32;
        let sy = 10.0_f32;
        let sz = 10.0_f32;

        // +Z and -Z faces
        for iy in 0..ny {
            for ix in 0..nx {
                let x0 = (ix as f32 / nx as f32 - 0.5) * sx;
                let x1 = ((ix + 1) as f32 / nx as f32 - 0.5) * sx;
                let y0 = (iy as f32 / ny as f32 - 0.5) * sy;
                let y1 = ((iy + 1) as f32 / ny as f32 - 0.5) * sy;
                push_quad(
                    Vec3::new(x0, y0, sz * 0.5),
                    Vec3::new(x1, y0, sz * 0.5),
                    Vec3::new(x1, y1, sz * 0.5),
                    Vec3::new(x0, y1, sz * 0.5),
                    Vec3::Z,
                );
                push_quad(
                    Vec3::new(x1, y0, -sz * 0.5),
                    Vec3::new(x0, y0, -sz * 0.5),
                    Vec3::new(x0, y1, -sz * 0.5),
                    Vec3::new(x1, y1, -sz * 0.5),
                    Vec3::NEG_Z,
                );
            }
        }
        // +X and -X faces
        for iy in 0..ny {
            for iz in 0..nz {
                let z0 = (iz as f32 / nz as f32 - 0.5) * sz;
                let z1 = ((iz + 1) as f32 / nz as f32 - 0.5) * sz;
                let y0 = (iy as f32 / ny as f32 - 0.5) * sy;
                let y1 = ((iy + 1) as f32 / ny as f32 - 0.5) * sy;
                push_quad(
                    Vec3::new(sx * 0.5, y0, z1),
                    Vec3::new(sx * 0.5, y0, z0),
                    Vec3::new(sx * 0.5, y1, z0),
                    Vec3::new(sx * 0.5, y1, z1),
                    Vec3::X,
                );
                push_quad(
                    Vec3::new(-sx * 0.5, y0, z0),
                    Vec3::new(-sx * 0.5, y0, z1),
                    Vec3::new(-sx * 0.5, y1, z1),
                    Vec3::new(-sx * 0.5, y1, z0),
                    Vec3::NEG_X,
                );
            }
        }
        // +Y and -Y faces
        for iz in 0..nz {
            for ix in 0..nx {
                let x0 = (ix as f32 / nx as f32 - 0.5) * sx;
                let x1 = ((ix + 1) as f32 / nx as f32 - 0.5) * sx;
                let z0 = (iz as f32 / nz as f32 - 0.5) * sz;
                let z1 = ((iz + 1) as f32 / nz as f32 - 0.5) * sz;
                push_quad(
                    Vec3::new(x0, sy * 0.5, z1),
                    Vec3::new(x1, sy * 0.5, z1),
                    Vec3::new(x1, sy * 0.5, z0),
                    Vec3::new(x0, sy * 0.5, z0),
                    Vec3::Y,
                );
                push_quad(
                    Vec3::new(x0, -sy * 0.5, z0),
                    Vec3::new(x1, -sy * 0.5, z0),
                    Vec3::new(x1, -sy * 0.5, z1),
                    Vec3::new(x0, -sy * 0.5, z1),
                    Vec3::NEG_Y,
                );
            }
        }

        (positions, normals, uvs, indices)
    }

    /// Open foliage bush composed of many disconnected 2-triangle leaf cards (high boundary ratio).
    fn make_foliage_cards(card_count: usize) -> TestMeshData {
        let mut positions = Vec::with_capacity(card_count * 4);
        let mut normals = Vec::with_capacity(card_count * 4);
        let mut uvs = Vec::with_capacity(card_count * 4);
        let mut indices = Vec::with_capacity(card_count * 6);

        for i in 0..card_count {
            let t = i as f32;
            let angle = t * 2.399_963_1;
            let r = 0.2 + 1.8 * ((i as f32) / (card_count.max(1) as f32)).sqrt();
            let cx = r * angle.cos();
            let cz = r * angle.sin();
            let cy = 0.5 + (t * 0.37).sin() * 0.8;
            let s = 0.18;

            let base = positions.len() as u32;
            positions.push([cx - s, cy - s, cz]);
            positions.push([cx + s, cy - s, cz]);
            positions.push([cx + s, cy + s, cz]);
            positions.push([cx - s, cy + s, cz]);
            for _ in 0..4 {
                normals.push([0.0, 0.0, 1.0]);
            }
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        (positions, normals, uvs, indices)
    }

    /// Clean RH look-at + RH WebGPU `[0, 1]` orthographic projection matrix (zero deprecated APIs).
    fn make_ortho_view_proj(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        half_extent: f32,
        near: f32,
        far: f32,
    ) -> Mat4 {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        let view = Mat4::from_cols(
            bevy_math::Vec4::new(s.x, u.x, -f.x, 0.0),
            bevy_math::Vec4::new(s.y, u.y, -f.y, 0.0),
            bevy_math::Vec4::new(s.z, u.z, -f.z, 0.0),
            bevy_math::Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        );
        let inv_w = 1.0 / half_extent;
        let inv_h = 1.0 / half_extent;
        let inv_d = 1.0 / (near - far);
        let proj = Mat4::from_cols(
            bevy_math::Vec4::new(inv_w, 0.0, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, inv_h, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, inv_d, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, near * inv_d, 1.0),
        );
        proj * view
    }

    fn request_hardware_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;

        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nanite_dag_heuristics_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
            experimental_features: Default::default(),
        }))
        .ok()
    }

    #[test]
    fn topology_profiler_classifies_closed_smooth_faceted_and_open_foliage() {
        // 1. Closed smooth sphere -> LockedGroupDag + CompactLocalIndexed
        let (sp_p, _, _, sp_i) = make_smooth_uv_sphere(24, 32, 2.0);
        let sp_prof = MeshTopologyProfile::analyze(&sp_p, &sp_i);
        assert_eq!(sp_prof.boundary_edges, 0);
        assert!(sp_prof.boundary_edge_ratio < 0.01);
        assert!(!sp_prof.is_open_surface);
        assert!(!sp_prof.is_faceted);
        assert!(sp_prof.avg_valence > 5.0 && sp_prof.avg_valence < 7.0);
        assert_eq!(
            sp_prof.recommended_strategy(),
            DagBuildStrategy::LockedGroupDag
        );
        assert_eq!(
            sp_prof.recommended_vertex_fetch_mode(),
            VertexFetchMode::CompactLocalIndexed
        );

        // 2. Closed faceted building -> LockedGroupDag + GlobalVertexPull
        let (bd_p, _, _, bd_i) = make_faceted_building_grid(6, 6, 6);
        let bd_prof = MeshTopologyProfile::analyze(&bd_p, &bd_i);
        assert_eq!(bd_prof.boundary_edges, 0);
        assert!(!bd_prof.is_open_surface);
        assert!(bd_prof.is_faceted);
        assert!(bd_prof.hard_edge_ratio > 0.4);
        assert!(bd_prof.duplicate_vertex_ratio > 0.5);
        assert_eq!(
            bd_prof.recommended_strategy(),
            DagBuildStrategy::LockedGroupDag
        );
        assert_eq!(
            bd_prof.recommended_vertex_fetch_mode(),
            VertexFetchMode::GlobalVertexPull
        );

        // 3. Open foliage cards -> OpenSurfaceLodChain (boundary_edge_ratio == 4/5 = 0.8 >= 0.4)
        let (fg_p, _, _, fg_i) = make_foliage_cards(200);
        let fg_prof = MeshTopologyProfile::analyze(&fg_p, &fg_i);
        assert!(fg_prof.is_open_surface);
        assert!((fg_prof.boundary_edge_ratio - 0.8).abs() < 1e-4);
        assert_eq!(
            fg_prof.recommended_strategy(),
            DagBuildStrategy::OpenSurfaceLodChain
        );
    }

    #[test]
    fn adaptive_dag_builder_global_vertex_pull_packs_full_meshlets_and_sloppy_fallback_prevents_stall()
     {
        let (pos, norm, uv, idx) = make_faceted_building_grid(8, 8, 8);
        // 6 faces * 64 quads * 2 tris = 768 triangles, 4 split verts per quad = 1536 verts.
        let built = AdaptiveDagBuilder::try_build(&pos, &norm, &uv, &idx).unwrap();

        assert_eq!(built.strategy, DagBuildStrategy::LockedGroupDag);
        assert_eq!(built.vertex_fetch_mode, VertexFetchMode::GlobalVertexPull);
        assert_eq!(built.max_verts_per_cluster, MAX_MESHLET_TRIS * 3);

        // With GlobalVertexPull, 768 tris pack into exactly 768 / 128 = 6 full LOD0 clusters!
        // (Under CompactLocalIndexed 128-vert limit, 2 verts/tri would stall at 64 tris = 12 clusters.)
        assert_eq!(built.mesh.lod_cluster_counts[0], 6);
        assert_eq!(built.mesh.lod_triangle_counts[0], 768);

        // Because every interior quad seam was split, strict seam-locked QEM stalls and triggers
        // permissive/sloppy fallback so LOD1+ are generated instead of stalling at LOD0!
        assert!(
            built.mesh.lod_count >= 2,
            "expected multi-LOD hierarchy via permissive/sloppy fallback, got {} LODs",
            built.mesh.lod_count
        );
        assert!(
            built.sloppy_fallback_count >= 1,
            "expected permissive/sloppy fallback to fire on faceted building"
        );
        assert!(
            built.mesh.lod_triangle_counts[1] < built.mesh.lod_triangle_counts[0],
            "LOD1 triangles ({}) must be strictly fewer than LOD0 ({})",
            built.mesh.lod_triangle_counts[1],
            built.mesh.lod_triangle_counts[0]
        );
    }

    #[test]
    fn adaptive_dag_builder_open_surface_foliage_builds_monotonic_lod_chain_without_vanishing() {
        let (pos, norm, uv, idx) = make_foliage_cards(320); // 640 tris
        let built = AdaptiveDagBuilder::try_build(&pos, &norm, &uv, &idx).unwrap();

        assert_eq!(built.strategy, DagBuildStrategy::OpenSurfaceLodChain);
        assert!(
            built.mesh.lod_count >= 3,
            "expected >= 3 LOD levels for 640-tri foliage bush, got {}",
            built.mesh.lod_count
        );
        // Never vanishes: coarsest LOD still has triangles.
        assert!(*built.mesh.lod_triangle_counts.last().unwrap() >= 1);
        // Monotonic triangle reduction across levels.
        for w in built.mesh.lod_triangle_counts.windows(2) {
            assert!(
                w[1] < w[0],
                "expected monotonic tri reduction: {:?}",
                built.mesh.lod_triangle_counts
            );
        }
        // Strict monotonic self_error < parent_error on every cluster.
        for c in &built.mesh.clusters {
            assert!(
                c.self_error < c.parent_error,
                "cluster LOD {} has non-monotonic error {} >= {}",
                c.lod_level,
                c.self_error,
                c.parent_error
            );
        }
    }

    #[test]
    fn adaptive_occlusion_controller_disables_on_open_scene_and_reprobes_on_interval_and_camera_jump()
     {
        let cfg = AdaptiveOcclusionConfig {
            min_cull_ratio_to_enable: 0.20,
            min_cull_ratio_to_stay_enabled: 0.12,
            hiz_pass_cost_ms: 0.30,
            per_cluster_draw_cost_ms: 0.001, // need >= 300 occluded clusters to break even
            rolling_window_frames: 8,
            min_warmup_frames: 4,
            probe_interval_frames: 10,
            camera_pos_probe_threshold_m: 5.0,
            camera_dir_probe_threshold_deg: 25.0,
            min_clusters_for_hiz: 64,
        };
        let mut ctrl = AdaptiveOcclusionController::new(cfg);
        assert_eq!(ctrl.mode(), OcclusionMode::Enabled);

        // Open scene (Sponza-like): only 5% occluded (50 / 1000) -> net negative savings.
        for _ in 0..4 {
            let dec = ctrl.begin_frame([0.0, 2.0, 0.0], [0.0, 0.0, -1.0]);
            assert!(dec.should_run_hiz);
            ctrl.record_frame_stats(OcclusionFrameSample {
                frustum_visible_clusters: 1000,
                occluded_clusters: 50,
                camera_pos: [0.0, 2.0, 0.0],
                camera_forward: [0.0, 0.0, -1.0],
            });
        }
        assert_eq!(ctrl.mode(), OcclusionMode::Disabled);
        assert_eq!(ctrl.total_disables(), 1);

        // Next 9 stationary frames should skip Hi-Z completely.
        for f in 1..=9 {
            let dec = ctrl.begin_frame([0.0, 2.0, 0.0], [0.0, 0.0, -1.0]);
            assert_eq!(
                dec.mode,
                OcclusionMode::Disabled,
                "frame {f} should stay disabled"
            );
            assert!(!dec.should_run_hiz);
        }

        // Frame 10 hits probe_interval_frames -> Probing!
        let probe_dec = ctrl.begin_frame([0.0, 2.0, 0.0], [0.0, 0.0, -1.0]);
        assert_eq!(probe_dec.mode, OcclusionMode::Probing);
        assert!(probe_dec.should_run_hiz);
        assert_eq!(ctrl.total_probes(), 1);

        // Still open -> returns to Disabled.
        ctrl.record_frame_stats(OcclusionFrameSample {
            frustum_visible_clusters: 1000,
            occluded_clusters: 40,
            camera_pos: [0.0, 2.0, 0.0],
            camera_forward: [0.0, 0.0, -1.0],
        });
        assert_eq!(ctrl.mode(), OcclusionMode::Disabled);

        // Large camera jump (> 5m) into an occluded interior triggers immediate re-probe!
        let jump_dec = ctrl.begin_frame([12.0, 2.0, 0.0], [0.0, 0.0, -1.0]);
        assert_eq!(jump_dec.mode, OcclusionMode::Probing);
        assert!(jump_dec.should_run_hiz);
        assert_eq!(ctrl.total_probes(), 2);

        // Heavy occlusion (650 / 1000 = 65%, net +0.35ms) -> re-enables Hi-Z!
        ctrl.record_frame_stats(OcclusionFrameSample {
            frustum_visible_clusters: 1000,
            occluded_clusters: 650,
            camera_pos: [12.0, 2.0, 0.0],
            camera_forward: [0.0, 0.0, -1.0],
        });
        assert_eq!(ctrl.mode(), OcclusionMode::Enabled);
        assert_eq!(ctrl.total_enables(), 1);
        assert!(ctrl.estimated_net_savings_ms() > 0.0);
    }

    #[test]
    fn ortho_shadow_culler_cpu_and_live_metal_gpu_parity_lod_displacement_and_backface() {
        // Build a synthetic cluster scene testing:
        //  - Cluster 0 (LOD0, self_err=0, parent_err=0.02, normal facing light -Y -> frontface)
        //  - Cluster 1 (LOD1, self_err=0.02, parent_err=ROOT, normal facing light -Y -> frontface)
        //  - Cluster 2 (LOD0, self_err=0, parent_err=ROOT, normal facing +Y -> backface to light_dir=(0,-1,0)!)
        //    Wait: light ray goes (0, -1, 0). A surface with outward normal (0, +1, 0) faces TOWARD the light:
        //    dot((0,-1,0), (0,+1,0)) = -1 < 0 (front-facing).
        //    A surface with outward normal (0, -1, 0) faces AWAY from the light:
        //    dot((0,-1,0), (0,-1,0)) = +1 >= cutoff (back-facing!).
        //  - Cluster 3 (LOD0, placed just outside ortho X frustum at x = 11.2, r = 0.5 -> culled when pad=0,
        //    SURVIVES when displacement_pad_m = 1.0 because 11.2 - (0.5 + 1.0) = 9.7 < 10.0!)
        let clusters = vec![
            GpuClusterBounds::new(
                [0.0, 0.0, 0.0],
                1.0,
                [0.0, 1.0, 0.0],
                0.2,
                [0.0, 0.0, 0.0],
                1.0,
                0.0,
                0.02,
                0,
                36,
                0,
                0,
            ),
            GpuClusterBounds::new(
                [0.0, 0.0, 0.0],
                1.0,
                [0.0, 1.0, 0.0],
                0.2,
                [0.0, 0.0, 0.0],
                1.0,
                0.02,
                ROOT_PARENT_ERROR,
                36,
                18,
                1,
                0,
            ),
            GpuClusterBounds::new(
                [0.0, 0.0, 0.0],
                1.0,
                [0.0, -1.0, 0.0],
                0.2,
                [0.0, 0.0, 0.0],
                1.0,
                0.0,
                ROOT_PARENT_ERROR,
                54,
                36,
                0,
                0,
            ),
            GpuClusterBounds::new(
                [11.2, 0.0, 0.0],
                0.5,
                [0.0, 1.0, 0.0],
                0.2,
                [11.2, 0.0, 0.0],
                0.5,
                0.0,
                ROOT_PARENT_ERROR,
                90,
                36,
                0,
                0,
            ),
        ];

        let instances = vec![GpuClusterInstance::new(
            Mat4::IDENTITY,
            [1.0; 4],
            0,
            clusters.len() as u32,
            7,
            0,
        )];
        let draw_descs: Vec<GpuClusterDrawDesc> = (0..clusters.len() as u32)
            .map(|c| GpuClusterDrawDesc {
                instance_index: 0,
                cluster_index: c,
                base_vertex: 0,
                draw_flags: 0,
            })
            .collect();

        // Orthographic cascade looking straight down -Y from y = 20, covering X,Z in [-10, 10].
        let view_proj = make_ortho_view_proj(
            Vec3::new(0.0, 20.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
            10.0,
            0.1,
            50.0,
        );

        // Case A: Tight cascade (ortho_world_height = 20m, shadow_map_height_px = 2048px):
        //   parent_err = 0.02m -> sse_px = (0.02 / 20.0) * 2048 = 2.048 px >= 1.0 -> selects LOD0 (cluster 0)!
        //   Cluster 1 (LOD1) culled by LOD (self_err_px = 2.048 >= 1.0).
        //   Cluster 2 culled by parallel-ray backface cone cull.
        //   Cluster 3 culled by frustum (pad = 0.0).
        let params_near_cascade = OrthoShadowCullParams {
            view_proj,
            light_dir_world: Vec3::NEG_Y,
            ortho_world_height: 20.0,
            shadow_map_height_px: 2048.0,
            texel_error_threshold: 1.0,
            displacement_pad_m: 0.0,
            cascade_index: 0,
            cull_flags: ORTHO_CULL_FLAG_FRUSTUM
                | ORTHO_CULL_FLAG_BACKFACE
                | ORTHO_CULL_FLAG_LOD
                | ORTHO_CULL_FLAG_ZERO_FIRST_INSTANCE,
        };

        let (cpu_stats_a, cpu_ind_a, cpu_vis_a) = cull_ortho_shadow_clusters_cpu(
            &clusters,
            &instances,
            &draw_descs,
            &params_near_cascade,
        );
        assert_eq!(cpu_stats_a.visible_draws, 1);
        assert_eq!(cpu_stats_a.lod0_drawn, 1);
        assert_eq!(cpu_stats_a.lod1_drawn, 0);
        assert_eq!(cpu_stats_a.culled_frustum, 1);
        assert_eq!(cpu_stats_a.culled_backface, 1);
        assert_eq!(cpu_stats_a.culled_lod, 1);
        assert_eq!(cpu_vis_a[0].cluster_index, 0);
        assert_eq!(cpu_ind_a.len(), 1);

        // Case B: Wide cascade (ortho_world_height = 100m, shadow_map_height_px = 2048px) +
        // displacement_pad_m = 1.0m:
        //   parent_err = 0.02m -> sse_px = (0.02 / 100.0) * 2048 = 0.4096 px < 1.0 -> selects LOD1 (cluster 1)!
        //   Cluster 3 now SURVIVES frustum because displacement_pad_m = 1.0 expands radius to 1.5!
        let params_far_cascade_padded = OrthoShadowCullParams {
            ortho_world_height: 100.0,
            displacement_pad_m: 1.0,
            cascade_index: 2,
            ..params_near_cascade
        };
        let (cpu_stats_b, _, cpu_vis_b) = cull_ortho_shadow_clusters_cpu(
            &clusters,
            &instances,
            &draw_descs,
            &params_far_cascade_padded,
        );
        assert_eq!(cpu_stats_b.visible_draws, 2);
        assert_eq!(cpu_stats_b.lod0_drawn, 1); // cluster 3
        assert_eq!(cpu_stats_b.lod1_drawn, 1); // cluster 1
        assert_eq!(cpu_stats_b.culled_frustum, 0);
        assert_eq!(cpu_stats_b.culled_backface, 1); // cluster 2
        assert_eq!(cpu_stats_b.culled_lod, 1); // cluster 0
        assert!(
            cpu_vis_b
                .iter()
                .any(|v| v.cluster_index == 1 && v.reserved == 2)
        );
        assert!(
            cpu_vis_b
                .iter()
                .any(|v| v.cluster_index == 3 && v.reserved == 2)
        );

        // Live Apple Silicon Metal / wgpu 30 compute execution & bit-exact parity check!
        let Some((device, queue)) = request_hardware_device() else {
            return;
        };
        let culler =
            OrthoShadowClusterCullerGpu::new(&device, &clusters, &instances, &draw_descs).unwrap();

        for (label, params, expected_stats) in [
            ("near_cascade", &params_near_cascade, cpu_stats_a),
            (
                "far_cascade_padded",
                &params_far_cascade_padded,
                cpu_stats_b,
            ),
        ] {
            let mut enc = device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            culler.encode_cull(&mut enc, &queue, params);
            queue.submit(Some(enc.finish()));

            let (gpu_stats, gpu_ind, gpu_vis) =
                culler.readback_indirect_draws(&device, &queue).unwrap();
            assert_eq!(
                gpu_stats, expected_stats,
                "GPU vs CPU stats mismatch for {label}"
            );
            assert_eq!(gpu_ind.len(), expected_stats.visible_draws as usize);
            assert_eq!(gpu_vis.len(), expected_stats.visible_draws as usize);
        }
    }

    #[test]
    fn live_metal_gpu_ortho_shadow_culler_with_adaptive_dag_built_meshes() {
        let Some((device, queue)) = request_hardware_device() else {
            return;
        };
        let (sp_p, sp_n, sp_uv, sp_i) = make_smooth_uv_sphere(32, 48, 2.0);
        let adaptive_sphere = AdaptiveDagBuilder::try_build(&sp_p, &sp_n, &sp_uv, &sp_i).unwrap();

        let (fg_p, fg_n, fg_uv, fg_i) = make_foliage_cards(256);
        let adaptive_foliage = AdaptiveDagBuilder::try_build(&fg_p, &fg_n, &fg_uv, &fg_i).unwrap();

        let meshes = [&adaptive_sphere.mesh, &adaptive_foliage.mesh];
        let placements = vec![
            (
                0usize,
                Mat4::from_translation(Vec3::new(-3.0, 0.0, 0.0)),
                [1.0; 4],
                0u32,
            ),
            (
                1usize,
                Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
                [1.0; 4],
                INSTANCE_FLAG_DISABLE_BACKFACE,
            ),
            // Far outside shadow cascade frustum
            (
                0usize,
                Mat4::from_translation(Vec3::new(500.0, 0.0, 0.0)),
                [1.0; 4],
                0u32,
            ),
        ];

        let culler =
            OrthoShadowClusterCullerGpu::from_clustered_meshes(&device, &meshes, &placements)
                .unwrap();

        let view_proj = make_ortho_view_proj(
            Vec3::new(0.0, 40.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
            25.0,
            0.1,
            100.0,
        );
        let params = OrthoShadowCullParams {
            view_proj,
            light_dir_world: Vec3::NEG_Y,
            ortho_world_height: 50.0,
            shadow_map_height_px: 2048.0,
            texel_error_threshold: DEFAULT_SHADOW_TEXEL_ERROR_THRESHOLD,
            displacement_pad_m: 0.25,
            cascade_index: 1,
            cull_flags: ORTHO_CULL_FLAG_FRUSTUM | ORTHO_CULL_FLAG_BACKFACE | ORTHO_CULL_FLAG_LOD,
        };

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("adaptive_dag_ortho_shadow_test"),
        });
        culler.encode_cull(&mut enc, &queue, &params);
        queue.submit(Some(enc.finish()));

        let (stats, draws, visibles) = culler.readback_indirect_draws(&device, &queue).unwrap();
        assert!(
            stats.visible_draws > 0,
            "expected surviving shadow clusters"
        );
        assert!(
            stats.culled_frustum > 0,
            "expected distant instance clusters frustum-culled"
        );
        assert_eq!(draws.len(), stats.visible_draws as usize);
        assert_eq!(visibles.len(), stats.visible_draws as usize);
        assert!(visibles.iter().all(|v| v.reserved == 1));
    }

    #[test]
    fn adaptive_occlusion_controller_camera_rotation_and_gpu_stats_adapter() {
        let cfg = AdaptiveOcclusionConfig {
            min_warmup_frames: 2,
            probe_interval_frames: 100,
            camera_dir_probe_threshold_deg: 20.0,
            ..Default::default()
        };
        let mut ctrl = AdaptiveOcclusionController::new(cfg);

        // Two low-occlusion frames via GPU stats adapter disable Hi-Z.
        for _ in 0..2 {
            let _ = ctrl.begin_frame([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
            ctrl.record_gpu_stats(
                GpuClusterCullStats {
                    visible_draws: 980,
                    ..Default::default()
                },
                GpuHiZCullStats {
                    culled_hiz: 20,
                    tested_hiz: 1000,
                    ..Default::default()
                },
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            );
        }
        assert_eq!(ctrl.mode(), OcclusionMode::Disabled);

        // Small rotation (5 deg) does NOT probe.
        let small_rot = [5.0_f32.to_radians().sin(), 0.0, -5.0_f32.to_radians().cos()];
        let dec1 = ctrl.begin_frame([0.0, 0.0, 0.0], small_rot);
        assert_eq!(dec1.mode, OcclusionMode::Disabled);
        assert!(!dec1.should_run_hiz);

        // Large rotation (45 deg >= 20 deg) triggers immediate probe.
        let big_rot = [
            45.0_f32.to_radians().sin(),
            0.0,
            -45.0_f32.to_radians().cos(),
        ];
        let dec2 = ctrl.begin_frame([0.0, 0.0, 0.0], big_rot);
        assert_eq!(dec2.mode, OcclusionMode::Probing);
        assert!(dec2.should_run_hiz);
    }

    #[test]
    fn ortho_shadow_culler_non_uniform_scale_and_instance_flags() {
        let cluster = GpuClusterBounds::new(
            [0.0, 0.0, 0.0],
            1.0,
            [0.0, -1.0, 0.0], // faces -Y (backface to light_dir = -Y)
            0.25,
            [0.0, 0.0, 0.0],
            1.0,
            0.0,
            0.01,
            0,
            36,
            0,
            0,
        );
        // Instance 0: non-uniform scale (3, 1, 2), backface cull enabled -> culled by backface.
        // Instance 1: same transform, INSTANCE_FLAG_DISABLE_BACKFACE | INSTANCE_FLAG_FORCE_LOD0 -> survives!
        let model = Mat4::from_scale(Vec3::new(3.0, 1.0, 2.0));
        let instances = vec![
            GpuClusterInstance::new(model, [1.0; 4], 0, 1, 0, 0),
            GpuClusterInstance::new(
                model,
                [1.0; 4],
                0,
                1,
                1,
                INSTANCE_FLAG_DISABLE_BACKFACE | INSTANCE_FLAG_FORCE_LOD0,
            ),
        ];
        let descs = vec![
            GpuClusterDrawDesc {
                instance_index: 0,
                cluster_index: 0,
                base_vertex: 0,
                draw_flags: 0,
            },
            GpuClusterDrawDesc {
                instance_index: 1,
                cluster_index: 0,
                base_vertex: 0,
                draw_flags: 0,
            },
        ];
        let view_proj = make_ortho_view_proj(
            Vec3::new(0.0, 20.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
            20.0,
            0.1,
            50.0,
        );
        let params = OrthoShadowCullParams {
            view_proj,
            light_dir_world: Vec3::NEG_Y,
            ortho_world_height: 40.0,
            shadow_map_height_px: 1024.0,
            texel_error_threshold: 1.0,
            displacement_pad_m: 0.0,
            cascade_index: 0,
            cull_flags: ORTHO_CULL_FLAG_FRUSTUM | ORTHO_CULL_FLAG_BACKFACE | ORTHO_CULL_FLAG_LOD,
        };
        let (stats, _, vis) =
            cull_ortho_shadow_clusters_cpu(&[cluster], &instances, &descs, &params);
        assert_eq!(stats.culled_backface, 1);
        assert_eq!(stats.visible_draws, 1);
        assert_eq!(vis[0].instance_index, 1);
    }
}
