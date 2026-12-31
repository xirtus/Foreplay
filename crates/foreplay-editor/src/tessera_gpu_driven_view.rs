// SPDX-License-Identifier: GPL-3.0-only
//! Wave J G3s — the editor 3D viewport's **GPU-driven hierarchical Tessera VisBuf** view mode.
//!
//! The Wave D/E `TesseraVisBuf` view (see [`crate::tessera_view`]) chunks the editor draw items
//! into flat clusters and uploads a CPU-built `GpuCompressedClusterWorkItem` list. The Wave I
//! `tessera_gpu_driven_visbuf` proof replaced that with a real hierarchy: a cluster DAG is culled
//! on the GPU by [`NaniteClusterHierarchyCullerGpu`], and
//! [`HardwareCompressedVisBufRenderer::new_gpu_driven`] produces the visbuf work items on the GPU
//! from the culler's visible-record + atomic state buffers (no CPU-selected ids are uploaded).
//!
//! This module is the first editor integration of that GPU-driven path:
//!
//! * [`TesseraGpuDrivenScene::from_draw_items`] builds a real multi-LOD cluster DAG from the
//!   viewport's actual `HardwareDrawItem3D` mesh (the same list the legacy
//!   `UnifiedSceneRenderer` consumes). All draw items must share one geometry; each draw item is
//!   then one instance (the hierarchy culler traverses a single `ClusteredMesh` per view).
//! * the **static** identity-indexed geometry pool (DAG cluster `i` == pool header `i`, every LOD
//!   level encoded once) is a geometry asset, not a view selection. The CPU work-item list
//!   returned by the selection bridge is dropped (`let _ = identity.work_items;`).
//! * [`TesseraGpuDrivenViewState`] owns the persistent culler + GPU-driven visbuf renderer + the
//!   editor `ZeroCopyViewportBridge` target. Each frame records, in **one** submission:
//!   `NaniteClusterHierarchyCullerGpu::encode_cull` (one dispatch per LOD level) →
//!   `HardwareCompressedVisBufRenderer::encode_gpu_driven_frame` (produce → clear → indirect
//!   raster → finalize → HW fallback → shade) → `composite_into_view`.
//! * readbacks (`verification_cull_readback`, `verification_work_items`,
//!   `verification_snapshot`) are **verification-only** and never called from the draw path.
//! * Wave L G3x: opt-in conservative Hi-Z occlusion (`enable_hiz_occlusion`) built from the
//!   previous frame's compressed-VisBuf depth output. The pyramid is consulted only when the
//!   current `view_proj` is bit-identical to the one that produced that depth (a camera change
//!   invalidates it for one frame and re-captures); no temporal reprojection is claimed.
//!
//! Scope limits (all explicit, no claim of closure): one shared DAG geometry per view
//! (multi-mesh hierarchy traversal is not implemented by `NaniteClusterHierarchyCullerGpu`), no
//! skinning/streaming, the hierarchy cull dispatch grid is still the static per-level frontier
//! capacity, and the produce pass still uses the static capacity grid. The Hi-Z path is opt-in
//! (default off) and uses the existing VisBuf depth-output readback as its depth source.

use foreplay_render::det_math::{det_cos, det_sin, det_sin_cos};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use bevy_math::{Mat4, Vec3};
use eframe::wgpu;
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufInstance;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap, PackedClusterPool,
};
use foreplay_render::nanite_cluster_gpu::{
    ClusterBuildConfig, ClusterDagBuildDiagnostics, ClusterDagBuilder, ClusterDagStats,
    ClusteredMesh, CpuHiZPyramid, GpuClusterInstance, GpuHierarchyCullReadback,
    NaniteClusterHierarchyCullerGpu, NaniteCullParams, NaniteHiZPyramid, DEFAULT_HIZ_DEPTH_BIAS,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuDrivenWorkItemReadback,
    HardwareCompressedVisBufDispatchCounts, HardwareCompressedVisBufRenderer, MAT_DEFAULT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, HardwareLightType, WgpuRenderDevice,
    ZeroCopyViewportBridge,
};

use crate::tessera_view::{TESSERA_VISBUF_EXPOSURE, TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX};

/// Hierarchy cull screen-space error budget (pixels) used by the editor view. Same default as
/// the Wave I GPU-driven proof (`DEFAULT_PIXEL_ERROR_THRESHOLD`).
pub const TESSERA_GPU_DRIVEN_PIXEL_ERROR_THRESHOLD: f32 = 1.0;

/// Conservative Hi-Z depth bias (same default as the G3t hierarchy Hi-Z proof:
/// `DEFAULT_HIZ_DEPTH_BIAS`, 5e-4 in standard near-to-far depth).
pub const TESSERA_GPU_DRIVEN_HIZ_DEPTH_BIAS: f32 = DEFAULT_HIZ_DEPTH_BIAS;

/// What the editor's draw-item list became after the DAG build.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TesseraGpuDrivenSceneCounts {
    /// Input `HardwareDrawItem3D`s that carry geometry (non-empty ones).
    pub draw_items: usize,
    /// `GpuVisBufInstance` / `GpuClusterInstance` entries (one per geometry-bearing draw item).
    pub instances: usize,
    /// Vertices of the single shared geometry (before clustering; the DAG preserves all LOD0
    /// vertices).
    pub source_vertices: usize,
    /// LOD0 triangles of the shared geometry.
    pub source_triangles: usize,
    /// Total cluster DAG nodes over all LOD levels (`ClusteredMesh::clusters::len`).
    pub dag_clusters: usize,
    /// Number of LOD levels in the DAG.
    pub dag_lod_count: u32,
    /// Cluster count per LOD level.
    pub dag_clusters_per_lod: Vec<u32>,
    /// Triangle count per LOD level.
    pub dag_triangles_per_lod: Vec<u32>,
    /// Sum of triangles over every cluster at every LOD level (the identity pool encodes them
    /// all — the GPU cut selects a subset).
    pub dag_total_cluster_triangles: u64,
    /// Child -> parent links.
    pub dag_edges: u32,
    /// Root nodes (top LOD level only for a valid complete hierarchy).
    pub dag_roots: u32,
    /// Leaf nodes (LOD0 only for a valid complete hierarchy).
    pub dag_leaves: u32,
}

/// Wave L G3x: per-view conservative Hi-Z occlusion state for the GPU-driven editor view.
///
/// The depth source is the **previous frame's** compressed-VisBuf depth output
/// (`CompressedVisBufFrameOutput::depth_bits`), converted from the VisBuf's reverse-Z convention
/// (`0` = sky, larger = nearer) to the standard near-to-far `[0, 1]` depth that
/// [`NaniteHiZPyramid`] expects (`1.0` = far). The view captures it only when no valid depth
/// exists for the current view-projection (first enabled frame, after a camera change, after
/// [`TesseraGpuDrivenViewState::invalidate_hiz_depth`]).
///
/// Conservative rule: the pyramid is consulted only when the current `view_proj` is
/// bit-identical to the `view_proj` that produced the captured depth. A camera change therefore
/// runs one plain cull and re-captures instead of reprojecting old depth; temporal
/// reprojection under a moving camera is **not** claimed.
pub struct TesseraGpuDrivenHiZState {
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// Previous-frame standard depth upload (`R32Float`; copies to a depth format are forbidden).
    upload_texture: wgpu::Texture,
    /// Full-screen pass that writes the uploaded depth into the `Depth32Float` source texture
    /// via `@builtin(frag_depth)` (wgpu cannot `write_texture` into a depth format).
    depth_write_pipeline: wgpu::RenderPipeline,
    depth_upload_bind_group: wgpu::BindGroup,
    pyramid: NaniteHiZPyramid,
    /// `view_proj` that produced `depth_texture`'s current contents (`None` = no valid depth).
    depth_view_proj: Option<Mat4>,
    /// The pyramid mips must be rebuilt from `depth_texture` before the next Hi-Z cull.
    pyramid_dirty: bool,
    /// Bias added to the sampled Hi-Z max depth before the strict comparison.
    depth_bias: f32,
    depth_captures: u64,
    hiz_cull_frames: u64,
    plain_cull_frames: u64,
    pyramid_builds: u64,
    view_invalidations: u64,
    last_capture_ms: f64,
}

/// Snapshot of the editor view's Hi-Z occlusion state for receipts / tests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TesseraGpuDrivenHiZStats {
    /// Hi-Z occlusion was enabled with `enable_hiz_occlusion`.
    pub enabled: bool,
    /// A previous-frame depth exists for the current view-projection.
    pub depth_valid: bool,
    pub depth_bias: f32,
    /// Source `Depth32Float` texture size (= view size).
    pub depth_width: u32,
    pub depth_height: u32,
    /// Power-of-two `R32Float` Hi-Z pyramid dimensions.
    pub pyramid_width: u32,
    pub pyramid_height: u32,
    pub pyramid_mips: u32,
    /// Previous-frame depth captures (each is one VisBuf depth-output readback + upload).
    pub depth_captures: u64,
    /// Frames whose hierarchy cull ran the Hi-Z path.
    pub hiz_cull_frames: u64,
    /// Frames rendered while Hi-Z was enabled but no valid depth matched the view (plain cull).
    pub plain_cull_frames: u64,
    /// `cs_hiz_from_depth` + downsample mip builds executed.
    pub pyramid_builds: u64,
    /// Plain frames caused by a view-projection change after a valid capture.
    pub view_invalidations: u64,
    /// Wall time of the most recent depth capture (readback + conversion + upload).
    pub last_capture_ms: f64,
}

const TESSERA_GPU_DRIVEN_HIZ_DEPTH_WRITE_WGSL: &str = r#"
@group(0) @binding(0) var src_depth: texture_2d<f32>;

@vertex
fn vs_depth_write(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@fragment
fn fs_depth_write(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    let dims = textureDimensions(src_depth);
    let coord = clamp(
        vec2<i32>(i32(position.x), i32(position.y)),
        vec2<i32>(0, 0),
        vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1),
    );
    return textureLoad(src_depth, coord, 0).x;
}
"#;

/// The editor mesh's hierarchy asset: real multi-LOD DAG + identity-indexed compressed pool.
///
/// Everything here is a static geometry asset. No per-view selection is stored.
pub struct TesseraGpuDrivenScene {
    /// Multi-LOD cluster DAG built by [`ClusterDagBuilder`] from the editor mesh.
    pub mesh: ClusteredMesh,
    /// Encoding options (same `HighPrecision16B` + global grid snap as the Wave I proof).
    pub encode_options: ClusterEncodeOptions,
    /// The power-of-two grid snap exponent (`2^exponent` metres per cell) used by the pool.
    pub grid_snap_exponent: i32,
    /// Identity-indexed compressed geometry: header `i` is DAG cluster `i` for **all** clusters
    /// and all LOD levels. Built through `TesseraDagVisBufSelection::from_dag_selection_with_options`
    /// over the full cluster list; its returned CPU work-item list is dropped.
    pub identity_pool: PackedClusterPool,
    /// Per-DAG-cluster triangle count of the identity pool headers (for verification).
    pub header_triangles: Vec<u32>,
    /// `NaniteClusterHierarchyCullerGpu` placements (one per draw item).
    pub culler_instances: Vec<GpuClusterInstance>,
    /// `HardwareCompressedVisBufRenderer` instances, ordered by culler instance index.
    pub visbuf_instances: Vec<GpuVisBufInstance>,
    /// Build diagnostics from the DAG builder.
    pub dag_diagnostics: ClusterDagBuildDiagnostics,
    /// Structural DAG stats.
    pub dag_stats: ClusterDagStats,
    /// Counters above.
    pub counts: TesseraGpuDrivenSceneCounts,
}

impl TesseraGpuDrivenScene {
    /// Build the multi-LOD DAG + identity pool from the editor's actual draw items.
    ///
    /// Fails closed (never truncates or silently drops geometry):
    /// * no drawable geometry → error;
    /// * draw items with different vertex/index data → error (the hierarchical culler traverses
    ///   one `ClusteredMesh` per view: multi-mesh traversal is an explicit gap);
    /// * DAG validation / codec failure → error.
    pub fn from_draw_items(items: &[HardwareDrawItem3D]) -> Result<Self, String> {
        let drawable: Vec<&HardwareDrawItem3D> = items
            .iter()
            .filter(|item| !item.vertices.is_empty() && item.indices.len() >= 3)
            .collect();
        let Some(first) = drawable.first().copied() else {
            return Err(
                "Tessera GPU-driven VisBuf view: the viewport scene has no drawable geometry"
                    .into(),
            );
        };
        for (index, item) in drawable.iter().enumerate().skip(1) {
            if item.vertices != first.vertices || item.indices != first.indices {
                return Err(format!(
                    "Tessera GPU-driven VisBuf view: draw item {index} has different geometry than \
                     draw item 0; the hierarchical culler traverses one ClusteredMesh per view \
                     (multi-mesh hierarchy traversal is not implemented)"
                ));
            }
        }
        for (index, item) in drawable.iter().enumerate() {
            if let Some(&bad) = item
                .indices
                .iter()
                .find(|&&i| (i as usize) >= item.vertices.len())
            {
                return Err(format!(
                    "Tessera GPU-driven VisBuf view: draw item {index} index {bad} is out of \
                     range ({} vertices)",
                    item.vertices.len()
                ));
            }
            if !item.indices.len().is_multiple_of(3) {
                return Err(format!(
                    "Tessera GPU-driven VisBuf view: draw item {index} has {} indices (not a \
                     multiple of 3)",
                    item.indices.len()
                ));
            }
        }

        let positions: Vec<[f32; 3]> = first.vertices.iter().map(|v| v.position).collect();
        let normals: Vec<[f32; 3]> = first.vertices.iter().map(|v| v.normal).collect();
        let uvs: Vec<[f32; 2]> = first.vertices.iter().map(|v| v.uv).collect();
        let (mesh, dag_diagnostics) = ClusterDagBuilder::try_build_with_diagnostics(
            &ClusterBuildConfig::default(),
            &positions,
            &normals,
            &uvs,
            &first.indices,
        )
        .map_err(|e| format!("ClusterDagBuilder failed on the editor mesh: {e:?}"))?;
        let dag_stats = mesh
            .validate_cluster_dag()
            .map_err(|e| format!("ClusterDagBuilder produced an invalid hierarchy: {e}"))?;
        if mesh.clusters.is_empty() {
            return Err("ClusterDagBuilder produced an empty DAG".into());
        }

        let (encode_options, grid_snap_exponent) = choose_encode_options(&mesh)?;
        // STATIC geometry asset: every DAG cluster at every LOD is encoded once, identity
        // indexed. This is not a view selection. The returned work-item list is deliberately
        // discarded — the GPU culler + produce pass are the only producer of live work items.
        let all_clusters: Vec<(u32, u32)> = (0..mesh.clusters.len() as u32)
            .map(|cluster| (cluster, 0))
            .collect();
        let identity = TesseraDagVisBufSelection::from_dag_selection_with_options(
            &mesh,
            &all_clusters,
            encode_options,
        )
        .map_err(|e| format!("identity pool encoding failed: {e:?}"))?;
        let _cpu_selection_work_items = identity.work_items.len(); // dropped below, never uploaded
        debug_assert_eq!(_cpu_selection_work_items, mesh.clusters.len());
        if identity.packed_pool.headers.len() != mesh.clusters.len() {
            return Err(format!(
                "identity pool has {} headers for {} DAG clusters (must be identity-indexed)",
                identity.packed_pool.headers.len(),
                mesh.clusters.len()
            ));
        }
        let header_triangles: Vec<u32> = identity
            .packed_pool
            .headers
            .iter()
            .map(|header| u32::from(header.triangle_count()))
            .collect();
        for (cluster_index, cluster) in mesh.clusters.iter().enumerate() {
            if header_triangles[cluster_index] != cluster.index_count / 3 {
                return Err(format!(
                    "identity pool header {cluster_index} has {} tris, DAG cluster has {}",
                    header_triangles[cluster_index],
                    cluster.index_count / 3
                ));
            }
        }

        let mut culler_instances = Vec::with_capacity(drawable.len());
        let mut visbuf_instances = Vec::with_capacity(drawable.len());
        for (instance_index, item) in drawable.iter().enumerate() {
            let instance = instance_index as u32;
            culler_instances.push(GpuClusterInstance::new(
                item.model_matrix,
                [1.0, 1.0, 1.0, 1.0],
                0,
                mesh.clusters.len() as u32,
                instance,
                0,
            ));
            visbuf_instances.push(GpuVisBufInstance {
                model: item.model_matrix.to_cols_array_2d(),
                albedo_roughness: [
                    item.albedo_color[0],
                    item.albedo_color[1],
                    item.albedo_color[2],
                    item.roughness.max(0.0),
                ],
                emissive_metallic: [
                    item.emission[0],
                    item.emission[1],
                    item.emission[2],
                    item.metallic,
                ],
                material_params: [0, MAT_DEFAULT, 0, 0],
            });
        }

        let counts = TesseraGpuDrivenSceneCounts {
            draw_items: drawable.len(),
            instances: visbuf_instances.len(),
            source_vertices: first.vertices.len(),
            source_triangles: first.indices.len() / 3,
            dag_clusters: mesh.clusters.len(),
            dag_lod_count: mesh.lod_count,
            dag_clusters_per_lod: mesh.lod_cluster_counts.clone(),
            dag_triangles_per_lod: mesh.lod_triangle_counts.clone(),
            dag_total_cluster_triangles: mesh
                .clusters
                .iter()
                .map(|c| u64::from(c.index_count) / 3)
                .sum(),
            dag_edges: dag_stats.edge_count,
            dag_roots: dag_stats.root_count,
            dag_leaves: dag_stats.leaf_count,
        };
        Ok(Self {
            mesh,
            encode_options,
            grid_snap_exponent,
            identity_pool: identity.packed_pool,
            header_triangles,
            culler_instances,
            visbuf_instances,
            dag_diagnostics,
            dag_stats,
            counts,
        })
    }
}

/// Encode options for the identity pool: `HighPrecision16B` + a global grid snap (power-of-two
/// cell size chosen from the mesh axis span so the grid stays inside the codec's cell range) —
/// the same recipe as the Wave I GPU-driven proof. Returns the options and the exponent.
fn choose_encode_options(mesh: &ClusteredMesh) -> Result<(ClusterEncodeOptions, i32), String> {
    let mut max_axis_span_m = 0.0_f32;
    for cluster in &mesh.clusters {
        let start = cluster.first_index as usize;
        let end = start + cluster.index_count as usize;
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for &vi in &mesh.indices[start..end] {
            let p = mesh.vertices[vi as usize].pos;
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        for k in 0..3 {
            max_axis_span_m = max_axis_span_m.max(mx[k] - mn[k]);
        }
    }
    let mut grid_snap_exponent = -12i32;
    loop {
        let step = 2.0_f32.powi(grid_snap_exponent);
        let max_cells = (max_axis_span_m / step).ceil() as i64 + 2;
        if max_cells <= 65_535 {
            break;
        }
        grid_snap_exponent += 1;
        if grid_snap_exponent > 0 {
            return Err("no global grid snap exponent fits the editor mesh span".into());
        }
    }
    Ok((
        ClusterEncodeOptions {
            profile: ClusterVertexProfile::HighPrecision16B,
            global_grid_snap: Some(GlobalGridSnap::power_of_two(grid_snap_exponent)),
        },
        grid_snap_exponent,
    ))
}

/// Wave K G3u 1M-triangle editor scene: latitude segments of the deterministic displaced
/// UV-sphere (`700 x 720` => 1,006,560 triangles / 505,421 vertices, the same geometry as the
/// Wave I `tessera_gpu_driven_visbuf` proof).
pub const TESSERA_GPU_DRIVEN_1M_STACKS: usize = 700;
/// Longitude segments of the Wave K G3u 1M-triangle editor scene.
pub const TESSERA_GPU_DRIVEN_1M_SLICES: usize = 720;
/// Base radius (metres) of the Wave K G3u 1M-triangle displaced sphere.
pub const TESSERA_GPU_DRIVEN_1M_RADIUS: f32 = 5.0;

/// Wave L G3w: `polyamour_primitive` value that makes a normal `IrScene` node resolve to the
/// deterministic displaced UV-sphere. The node stores only these parameters — never the
/// 505,421 vertices / 3,019,680 indices — and `resolve_node_tri_mesh` regenerates the mesh while
/// the editor scene is synced. Any tick/scene resync therefore rebuilds the same draw item.
pub const TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE: &str = "tessera_displaced_sphere";
/// Scene-node property: latitude segments (default [`TESSERA_GPU_DRIVEN_1M_STACKS`]).
pub const TESSERA_GPU_DRIVEN_SPHERE_STACKS_PROPERTY: &str = "tessera_displaced_sphere_stacks";
/// Scene-node property: longitude segments (default [`TESSERA_GPU_DRIVEN_1M_SLICES`]).
pub const TESSERA_GPU_DRIVEN_SPHERE_SLICES_PROPERTY: &str = "tessera_displaced_sphere_slices";
/// Scene-node property: base radius in metres (default [`TESSERA_GPU_DRIVEN_1M_RADIUS`]).
pub const TESSERA_GPU_DRIVEN_SPHERE_RADIUS_PROPERTY: &str = "tessera_displaced_sphere_radius";
/// Upper bound accepted from a scene node for `stacks`/`slices` (editor guard against absurd
/// parameter values in an untrusted `.fscn`). The default 700/720 is below this.
pub const TESSERA_GPU_DRIVEN_SPHERE_MAX_SEGMENTS: usize = 1024;

/// Generate the deterministic displaced UV-sphere as a `TriangulatedMesh` (the format
/// `viewport_3d::resolve_node_tri_mesh` returns for every specialized scene geometry).
///
/// `stacks x slices` grid with the degenerate pole caps skipped: produced triangles are
/// `(stacks - 1) * 2 * slices` = 1,006,560 for the default arguments. This is the single geometry
/// generator shared by the scene-node resolver and the direct `HardwareDrawItem3D` helper.
#[must_use]
pub fn tessera_gpu_driven_displaced_sphere_tri_mesh(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> foreplay_polyamour::TriangulatedMesh {
    assert!(
        stacks >= 2 && slices >= 3,
        "displaced sphere needs stacks >= 2 and slices >= 3"
    );
    let vertex_count = (stacks + 1) * (slices + 1);
    let mut positions = Vec::with_capacity(vertex_count);
    let mut normals = Vec::with_capacity(vertex_count);
    let mut uvs = Vec::with_capacity(vertex_count);
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let rock_radius = |dir: Vec3| -> f32 {
        let n1 = det_sin(dir.x * 3.1 + dir.y * 2.3) * det_cos(dir.z * 2.7);
        let n2 = det_sin(dir.y * 6.7 - dir.z * 5.3) * 0.35;
        radius * (1.0 + 0.14 * n1 + 0.05 * n2)
    };
    for iy in 0..=stacks {
        let v = iy as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = det_sin_cos(theta);
        for ix in 0..=slices {
            let u = ix as f32 / slices as f32;
            let phi = if ix == slices {
                0.0
            } else {
                u * std::f32::consts::TAU
            };
            let (sin_p, cos_p) = det_sin_cos(phi);
            let dir = Vec3::new(sin_t * cos_p, cos_t, sin_t * sin_p).normalize();
            let p = dir * rock_radius(dir);
            positions.push(p);
            normals.push(dir);
            uvs.push([u, v]);
        }
    }
    let stride = slices + 1;
    for iy in 0..stacks {
        for ix in 0..slices {
            let a = (iy * stride + ix) as u32;
            let b = (iy * stride + ix + 1) as u32;
            let c = ((iy + 1) * stride + ix) as u32;
            let d = ((iy + 1) * stride + ix + 1) as u32;
            if iy != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if iy != stacks - 1 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    foreplay_polyamour::TriangulatedMesh {
        positions,
        normals,
        uvs,
        indices,
        material_slots: Vec::new(),
    }
}

/// Build the deterministic displaced UV-sphere as a real editor `HardwareDrawItem3D`.
///
/// This is the Wave K G3u 1M scene geometry: the same deterministically displaced sphere used
/// by the Wave I GPU-driven proof (`stacks = 700`, `slices = 720`, `radius = 5.0`), packed into
/// the same `HardwareVertex3D` / `u32` index form the editor viewport's draw-item list uses.
/// `stacks x slices` grid with the degenerate pole caps skipped: produced triangles are
/// `(stacks - 1) * 2 * slices` = 1,006,560 for the default arguments.
///
/// Wave L G3w: this is now the geometry helper only. The persistent editor path is the scene
/// node from [`tessera_gpu_driven_1m_scene_node`] resolved by `resolve_node_tri_mesh`; the
/// viewport's `sync_scene_into_reusable_input` rebuilds this same drawing item from that node on
/// every scene sync/tick.
pub fn tessera_gpu_driven_displaced_sphere_draw_item(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> HardwareDrawItem3D {
    let tri = tessera_gpu_driven_displaced_sphere_tri_mesh(stacks, slices, radius);
    let vertices = tri
        .positions
        .iter()
        .enumerate()
        .map(|(index, position)| foreplay_render::HardwareVertex3D {
            position: position.to_array(),
            normal: tri.normals[index].to_array(),
            uv: tri.uvs[index],
            ..Default::default()
        })
        .collect();
    HardwareDrawItem3D {
        vertices,
        indices: tri.indices,
        model_matrix: bevy_math::Mat4::IDENTITY,
        albedo_color: [0.37, 0.51, 1.0, 1.0],
        roughness: 0.35,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    }
}

/// The default Wave K G3u 1M-triangle editor scene (`700 x 720`, radius 5.0 m).
#[must_use]
pub fn tessera_gpu_driven_1m_scene_draw_item() -> HardwareDrawItem3D {
    tessera_gpu_driven_displaced_sphere_draw_item(
        TESSERA_GPU_DRIVEN_1M_STACKS,
        TESSERA_GPU_DRIVEN_1M_SLICES,
        TESSERA_GPU_DRIVEN_1M_RADIUS,
    )
}

/// Read the displaced-sphere parameters from a scene node, or `None` when the node is not using
/// this procedural primitive. Missing parameters take the 1M defaults; `stacks`/`slices` are
/// clamped to `2..=`[`TESSERA_GPU_DRIVEN_SPHERE_MAX_SEGMENTS`] and `radius` to `(0, 1000]`.
#[must_use]
pub fn tessera_gpu_driven_sphere_params_from_node(
    node: &foreplay_ir::IrNode,
) -> Option<(usize, usize, f32)> {
    match node.properties.get("polyamour_primitive") {
        Some(foreplay_ir::IrValue::String(name))
            if name.eq_ignore_ascii_case(TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE) => {}
        _ => return None,
    }
    let read_segments = |key: &str, default: usize, minimum: usize| -> usize {
        let raw = match node.properties.get(key) {
            Some(foreplay_ir::IrValue::I64(value)) => Some(*value),
            Some(foreplay_ir::IrValue::F64(value)) if value.is_finite() => Some(*value as i64),
            _ => None,
        };
        let value = raw.unwrap_or(default as i64);
        value.clamp(
            minimum as i64,
            TESSERA_GPU_DRIVEN_SPHERE_MAX_SEGMENTS as i64,
        ) as usize
    };
    let stacks = read_segments(
        TESSERA_GPU_DRIVEN_SPHERE_STACKS_PROPERTY,
        TESSERA_GPU_DRIVEN_1M_STACKS,
        2,
    );
    let slices = read_segments(
        TESSERA_GPU_DRIVEN_SPHERE_SLICES_PROPERTY,
        TESSERA_GPU_DRIVEN_1M_SLICES,
        3,
    );
    let radius = match node
        .properties
        .get(TESSERA_GPU_DRIVEN_SPHERE_RADIUS_PROPERTY)
    {
        Some(foreplay_ir::IrValue::F64(value)) if value.is_finite() => *value as f32,
        Some(foreplay_ir::IrValue::I64(value)) => *value as f32,
        _ => TESSERA_GPU_DRIVEN_1M_RADIUS,
    };
    let radius = if radius.is_finite() && radius > 0.0 {
        radius.min(1000.0)
    } else {
        TESSERA_GPU_DRIVEN_1M_RADIUS
    };
    Some((stacks, slices, radius))
}

/// Build the persistent `IrScene` node for the procedural displaced UV-sphere.
///
/// The node carries the primitive keyword plus the three numeric parameters only. It is a normal
/// scene asset: insert it with `EditorCommand::InsertNode`, and the viewport's
/// `sync_scene_into_reusable_input` resolves it through `resolve_node_tri_mesh` on every sync
/// (including every tick). Add more than one node to instance the same geometry.
#[must_use]
pub fn tessera_gpu_driven_displaced_sphere_node(
    id: foreplay_ir::NodeId,
    name: impl Into<String>,
    stacks: usize,
    slices: usize,
    radius: f32,
) -> foreplay_ir::IrNode {
    let mut properties = std::collections::BTreeMap::new();
    properties.insert(
        "polyamour_primitive".to_string(),
        foreplay_ir::IrValue::String(TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE.to_string()),
    );
    properties.insert(
        TESSERA_GPU_DRIVEN_SPHERE_STACKS_PROPERTY.to_string(),
        foreplay_ir::IrValue::I64(stacks as i64),
    );
    properties.insert(
        TESSERA_GPU_DRIVEN_SPHERE_SLICES_PROPERTY.to_string(),
        foreplay_ir::IrValue::I64(slices as i64),
    );
    properties.insert(
        TESSERA_GPU_DRIVEN_SPHERE_RADIUS_PROPERTY.to_string(),
        foreplay_ir::IrValue::F64(f64::from(radius)),
    );
    foreplay_ir::IrNode {
        id,
        name: name.into(),
        class_name: "MeshInstance3D".to_string(),
        parent: None,
        instance_scene: None,
        properties,
        groups: Vec::new(),
    }
}

/// Wave L G3w: the default persistent 1M scene node (`700 x 720`, radius 5.0 m) — the 1M
/// displaced sphere that used to be injected into `frame_input.draw_items` after UI frame 0.
#[must_use]
pub fn tessera_gpu_driven_1m_scene_node(id: foreplay_ir::NodeId) -> foreplay_ir::IrNode {
    tessera_gpu_driven_displaced_sphere_node(
        id,
        "Tessera1MDisplacedSphere",
        TESSERA_GPU_DRIVEN_1M_STACKS,
        TESSERA_GPU_DRIVEN_1M_SLICES,
        TESSERA_GPU_DRIVEN_1M_RADIUS,
    )
}

/// Digest of the draw-item list + viewport size, identical inputs to `tessera_view::scene_digest`.
/// Used to decide when the persistent GPU-driven view must be rebuilt.
pub fn gpu_driven_scene_digest(draw_items: &[HardwareDrawItem3D], width: u32, height: u32) -> u64 {
    let mut h = DefaultHasher::new();
    width.hash(&mut h);
    height.hash(&mut h);
    draw_items.len().hash(&mut h);
    for item in draw_items {
        item.vertices.len().hash(&mut h);
        item.indices.len().hash(&mut h);
        for v in &item.vertices {
            for c in v.position {
                c.to_bits().hash(&mut h);
            }
            for c in v.normal {
                c.to_bits().hash(&mut h);
            }
            for c in v.uv {
                c.to_bits().hash(&mut h);
            }
            for c in v.color {
                c.to_bits().hash(&mut h);
            }
        }
        for i in &item.indices {
            i.hash(&mut h);
        }
        for c in item.model_matrix.to_cols_array() {
            c.to_bits().hash(&mut h);
        }
        for c in item.albedo_color {
            c.to_bits().hash(&mut h);
        }
        item.roughness.to_bits().hash(&mut h);
        item.metallic.to_bits().hash(&mut h);
        for c in item.emission {
            c.to_bits().hash(&mut h);
        }
        item.skin_palette_index.hash(&mut h);
    }
    h.finish().max(1)
}

/// Shade config shared by the view frame and by verification oracles: the editor's fixed
/// exposure + the first directional `ClusteredLight3D` as the sun (same convention as the
/// existing `TesseraVisBuf` view).
pub fn gpu_driven_shade_config(
    camera_pos: Vec3,
    time_sec: f32,
    lights: &[ClusteredLight3D],
) -> CompressedVisBufShadeConfig {
    let mut cfg = CompressedVisBufShadeConfig {
        camera_pos,
        time_sec,
        exposure: TESSERA_VISBUF_EXPOSURE,
        ..Default::default()
    };
    if let Some(light) = lights
        .iter()
        .find(|l| matches!(l.light_type, HardwareLightType::Directional))
    {
        let toward_sun = -Vec3::from_array(light.direction);
        if toward_sun.length_squared() > 1e-12 {
            cfg.sun_dir = toward_sun.normalize();
        }
        cfg.sun_color = Vec3::from_array(light.color);
        cfg.sun_intensity = light.energy.max(0.0);
    }
    cfg
}

/// Persistent editor-view owner: the GPU hierarchy culler + the GPU-driven compressed VisBuf
/// renderer + the editor's `ZeroCopyViewportBridge` target texture.
pub struct TesseraGpuDrivenViewState {
    pub width: u32,
    pub height: u32,
    /// Digest of the scene/size this view was built for.
    pub scene_digest: u64,
    /// The DAG / identity-pool asset (kept for verification and oracle comparisons).
    pub scene: TesseraGpuDrivenScene,
    pub counts: TesseraGpuDrivenSceneCounts,
    /// Screen-space geometric error budget used by the hierarchy culler (pixels).
    pub pixel_error_threshold: f32,
    culler: NaniteClusterHierarchyCullerGpu,
    renderer: HardwareCompressedVisBufRenderer,
    bridge: ZeroCopyViewportBridge,
    /// Persistent staging buffer `(width, height, padded_bytes_per_row, buffer)` reused across
    /// fallback CPU presentation readbacks to avoid per-frame `device.create_buffer` churn.
    readback_staging: Option<(u32, u32, u32, wgpu::Buffer)>,
    /// Wave L G3x: conservative Hi-Z occlusion state (`None` = plain hierarchy cull, the default).
    hiz: Option<TesseraGpuDrivenHiZState>,
    /// `view_proj` of the most recent submitted frame (used by enable-time depth capture).
    last_view_proj: Option<Mat4>,
    /// Draw submissions since construction (both presentation routes).
    pub frames_rendered: u64,
    /// Frames that copied the composed bridge texture to the CPU for the egui `TextureHandle`.
    pub presentation_readbacks: u64,
    /// Frames submitted with the draw-only route (`render_frame_gpu_only`: no presentation
    /// copy, no staging buffer, no map_async).
    pub draw_only_frames: u64,
    /// Last frame's composed RGBA8 (row 0 = top).
    pub last_frame_rgba: Vec<u8>,
    pub last_dispatch: HardwareCompressedVisBufDispatchCounts,
    pub last_submit_ms: f64,
    pub adapter_name: String,
    pub validation_creation_checked: bool,
    pub validation_creation_error: Option<String>,
    pub validation_render_scopes: u64,
    pub validation_render_error: Option<String>,
    validation_scope_enabled: bool,
}

impl TesseraGpuDrivenViewState {
    /// Build the persistent GPU-driven view for `scene` at `width` × `height` (width must be a
    /// multiple of 64: the visbuf output copy is row aligned).
    pub fn new(
        device: &WgpuRenderDevice,
        scene: TesseraGpuDrivenScene,
        width: u32,
        height: u32,
        scene_digest: u64,
    ) -> Result<Self, String> {
        let (Some(wgpu_device), Some(_queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        // wgpu Validation error scope around culler + renderer + bridge creation.
        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let culler_result =
            NaniteClusterHierarchyCullerGpu::new(wgpu_device, &scene.mesh, &scene.culler_instances);
        let renderer_result = match &culler_result {
            Ok(culler) => HardwareCompressedVisBufRenderer::new_gpu_driven(
                wgpu_device,
                width,
                height,
                &scene.identity_pool,
                &scene.visbuf_instances,
                culler.visbuf_selection_source(),
            )
            .map_err(|e| format!("HardwareCompressedVisBufRenderer::new_gpu_driven failed: {e:?}")),
            Err(e) => Err(format!("NaniteClusterHierarchyCullerGpu::new failed: {e:?}")),
        };
        let mut bridge = ZeroCopyViewportBridge::new();
        bridge.ensure_target(wgpu_device, width, height);
        let creation_error = pollster::block_on(scope.pop());
        let culler =
            culler_result.map_err(|e| format!("NaniteClusterHierarchyCullerGpu::new failed: {e:?}"))?;
        let renderer = renderer_result?;
        if let Some(error) = creation_error {
            return Err(format!(
                "Tessera GPU-driven VisBuf view: wgpu validation error during creation: {error}"
            ));
        }
        let adapter_name = device
            .adapter()
            .map(|a| a.get_info().name)
            .unwrap_or_else(|| "unknown adapter".into());
        let last_dispatch = renderer.dispatch_counts();
        let counts = scene.counts.clone();
        Ok(Self {
            width,
            height,
            scene_digest,
            scene,
            counts,
            pixel_error_threshold: TESSERA_GPU_DRIVEN_PIXEL_ERROR_THRESHOLD,
            culler,
            renderer,
            bridge,
            readback_staging: None,
            hiz: None,
            last_view_proj: None,
            frames_rendered: 0,
            presentation_readbacks: 0,
            draw_only_frames: 0,
            last_frame_rgba: Vec::new(),
            last_dispatch,
            last_submit_ms: 0.0,
            adapter_name,
            validation_creation_checked: true,
            validation_creation_error: None,
            validation_render_scopes: 0,
            validation_render_error: None,
            validation_scope_enabled: false,
        })
    }

    /// Enable/disable the per-frame wgpu `Validation` error scope (disabled by default: popping
    /// a scope waits for the device).
    pub fn set_validation_scope(&mut self, enabled: bool) {
        self.validation_scope_enabled = enabled;
    }

    #[must_use]
    pub fn validation_scope_enabled(&self) -> bool {
        self.validation_scope_enabled
    }

    /// The GPU-resident composed view texture (editor `ZeroCopyViewportBridge` target).
    #[must_use]
    pub fn composite_texture(&self) -> Option<&wgpu::Texture> {
        self.bridge.texture()
    }

    #[must_use]
    pub fn dispatch_counts(&self) -> HardwareCompressedVisBufDispatchCounts {
        self.renderer.dispatch_counts()
    }

    #[must_use]
    pub fn vram_stats(
        &self,
    ) -> &foreplay_render::nanite_compressed_visbuf::CompressedVisBufVramStats {
        self.renderer.vram_stats()
    }

    /// `true` when the visbuf renderer was built by `new_gpu_driven` (GPU-produced work items,
    /// indirect raster dispatch).
    #[must_use]
    pub fn is_gpu_driven(&self) -> bool {
        self.renderer.is_gpu_driven()
    }

    /// Work-item capacity of the GPU-driven renderer (= the culler's `max_selected_draws`).
    #[must_use]
    pub fn work_item_capacity(&self) -> u32 {
        self.renderer.work_item_count()
    }

    /// `ceil(capacity / 64)`: the static workgroup grid of `cs_hierarchy_selection_to_visbuf_work_items`.
    #[must_use]
    pub fn produce_workgroups(&self) -> u32 {
        self.renderer.work_item_count().div_ceil(64)
    }

    /// Number of compute dispatches encoded by `encode_cull` (one per non-empty LOD level).
    #[must_use]
    pub fn cull_dispatch_count(&self) -> u32 {
        self.culler.dispatch_count()
    }

    /// `(lod_level, workgroups)` of the hierarchy cull, in submission order (top LOD first).
    #[must_use]
    pub fn cull_dispatch_schedule(&self) -> Vec<(u32, u32)> {
        self.culler
            .dispatch_schedule()
            .into_iter()
            .map(|entry| (entry.lod_level, entry.workgroups))
            .collect()
    }

    /// Total cull workgroups dispatched per frame across all LOD levels.
    #[must_use]
    pub fn cull_total_workgroups(&self) -> u32 {
        self.culler.total_workgroups_per_cull()
    }

    /// Number of single-workgroup `cs_hierarchy_prepare_dispatch` passes encoded by one cull
    /// (one after every non-bottom non-empty LOD level).
    #[must_use]
    pub fn prepare_dispatch_count(&self) -> u32 {
        self.culler.prepare_dispatch_count()
    }

    /// Total compute dispatches recorded by one GPU-driven frame: per-LOD hierarchy cull
    /// passes + the single-workgroup prepare passes between them + produce + clear + indirect
    /// raster + finalize + indirect HW fallback + shade.
    ///
    /// The Wave M G3u/G3w receipts recorded the old `cull_dispatch_count() + 6` formula, which
    /// omitted the three prepare passes (10 instead of 13); the old receipts stay frozen and a
    /// Wave N G3z correction note records the 10 -> 13 correction.
    #[must_use]
    pub fn total_compute_dispatches(&self) -> u32 {
        self.cull_dispatch_count() + self.prepare_dispatch_count() + 6
    }

    #[must_use]
    pub fn culler_buffer_count(&self) -> u32 {
        self.culler.buffer_count()
    }

    #[must_use]
    pub fn culler_buffer_bytes(&self) -> u64 {
        self.culler.buffer_usage().total_bytes()
    }

    /// Wave L G3x: enable conservative Hi-Z occlusion for subsequent GPU-driven frames using
    /// the previous frame's compressed-VisBuf depth output.
    ///
    /// Allocates one `Depth32Float` source texture (view size) + the `NaniteHiZPyramid`
    /// (`R32Float` max-depth mips). If a frame was already rendered, its depth output is
    /// captured immediately as the previous-frame depth (one VisBuf depth-output readback).
    /// From then on depth is captured automatically only when no valid depth matches the
    /// current `view_proj` (first frame / camera change / [`Self::invalidate_hiz_depth`]).
    /// The plain `encode_cull` path is untouched while Hi-Z is disabled (the default).
    pub fn enable_hiz_occlusion(&mut self, device: &WgpuRenderDevice) -> Result<(), String> {
        if self.hiz.is_some() {
            return Ok(());
        }
        let (Some(wgpu_device), Some(_queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        let depth_texture = wgpu_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_view"),
            ..Default::default()
        });
        let upload_texture = wgpu_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_upload"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let upload_view = upload_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_upload_view"),
            ..Default::default()
        });
        let depth_write_bgl = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_write_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let depth_write_module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_write_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                TESSERA_GPU_DRIVEN_HIZ_DEPTH_WRITE_WGSL.into(),
            ),
        });
        let depth_write_layout =
            wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tessera_gpu_driven_view_hiz_depth_write_pl"),
                bind_group_layouts: &[Some(&depth_write_bgl)],
                immediate_size: 0,
            });
        let depth_write_pipeline =
            wgpu_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tessera_gpu_driven_view_hiz_depth_write_pipe"),
                layout: Some(&depth_write_layout),
                vertex: wgpu::VertexState {
                    module: &depth_write_module,
                    entry_point: Some("vs_depth_write"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &depth_write_module,
                    entry_point: Some("fs_depth_write"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let depth_upload_bind_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_write_bg"),
            layout: &depth_write_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&upload_view),
            }],
        });
        let pyramid = NaniteHiZPyramid::new(wgpu_device, self.width, self.height);
        self.hiz = Some(TesseraGpuDrivenHiZState {
            depth_texture,
            depth_view,
            upload_texture,
            depth_write_pipeline,
            depth_upload_bind_group,
            pyramid,
            depth_view_proj: None,
            pyramid_dirty: false,
            depth_bias: TESSERA_GPU_DRIVEN_HIZ_DEPTH_BIAS,
            depth_captures: 0,
            hiz_cull_frames: 0,
            plain_cull_frames: 0,
            pyramid_builds: 0,
            view_invalidations: 0,
            last_capture_ms: 0.0,
        });
        if self.frames_rendered > 0 {
            if let Some(view_proj) = self.last_view_proj {
                self.capture_hiz_depth_from_last_frame(device, view_proj)?;
            }
        }
        Ok(())
    }

    /// Disable Hi-Z occlusion and drop the depth texture + pyramid. The next frame uses the
    /// plain `encode_cull` path (the existing default).
    pub fn disable_hiz_occlusion(&mut self) {
        self.hiz = None;
    }

    #[must_use]
    pub fn hiz_enabled(&self) -> bool {
        self.hiz.is_some()
    }

    /// Snapshot of the Hi-Z state/counters (see [`TesseraGpuDrivenHiZStats`]).
    #[must_use]
    pub fn hiz_stats(&self) -> TesseraGpuDrivenHiZStats {
        match &self.hiz {
            Some(hiz) => TesseraGpuDrivenHiZStats {
                enabled: true,
                depth_valid: hiz.depth_view_proj.is_some(),
                depth_bias: hiz.depth_bias,
                depth_width: self.width,
                depth_height: self.height,
                pyramid_width: hiz.pyramid.width(),
                pyramid_height: hiz.pyramid.height(),
                pyramid_mips: hiz.pyramid.mip_count(),
                depth_captures: hiz.depth_captures,
                hiz_cull_frames: hiz.hiz_cull_frames,
                plain_cull_frames: hiz.plain_cull_frames,
                pyramid_builds: hiz.pyramid_builds,
                view_invalidations: hiz.view_invalidations,
                last_capture_ms: hiz.last_capture_ms,
            },
            None => TesseraGpuDrivenHiZStats::default(),
        }
    }

    /// Override the Hi-Z depth bias (default [`TESSERA_GPU_DRIVEN_HIZ_DEPTH_BIAS`]). Larger
    /// values are more conservative; the comparison stays strict `z_min > hiz_max + bias`.
    pub fn set_hiz_depth_bias(&mut self, depth_bias: f32) {
        if let Some(hiz) = self.hiz.as_mut() {
            hiz.depth_bias = depth_bias.max(0.0);
        }
    }

    /// Invalidate the captured depth: the next frame runs the plain cull and re-captures its
    /// depth output for the following frame. Call after an external scene change that did not
    /// rebuild this view (the view rebuild path already resets Hi-Z).
    pub fn invalidate_hiz_depth(&mut self) {
        if let Some(hiz) = self.hiz.as_mut() {
            hiz.depth_view_proj = None;
            hiz.pyramid_dirty = true;
        }
    }

    /// `view_proj` that produced the captured previous-frame depth, if the depth is valid.
    #[must_use]
    pub fn hiz_source_view_proj(&self) -> Option<Mat4> {
        self.hiz.as_ref().and_then(|hiz| hiz.depth_view_proj)
    }

    /// **Verification-only** CPU mirror of the GPU Hi-Z pyramid (all mips read back), for the
    /// `hierarchical_cull_clusters_top_down_hiz` oracle.
    pub fn verification_hiz_cpu_pyramid(
        &self,
        device: &WgpuRenderDevice,
    ) -> Result<CpuHiZPyramid, String> {
        let Some(hiz) = &self.hiz else {
            return Err("Tessera GPU-driven VisBuf view: Hi-Z occlusion is not enabled".into());
        };
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        hiz.pyramid
            .readback_cpu_pyramid(wgpu_device, queue)
            .map_err(|e| format!("NaniteHiZPyramid::readback_cpu_pyramid failed: {e:?}"))
    }

    /// Capture the just-rendered frame's depth output as the Hi-Z source (previous-frame
    /// depth). Uses the existing VisBuf depth output API
    /// (`HardwareCompressedVisBufRenderer::read_back_frame`), converts the VisBuf reverse-Z
    /// depth (`0` = sky, larger = nearer) to standard near-to-far depth (`1` = far) and writes
    /// it into the `Depth32Float` source texture. This allocates staging buffers, so it runs
    /// only when no valid depth exists for the current `view_proj`; the steady-state Hi-Z frame
    /// path performs no readbacks.
    fn capture_hiz_depth_from_last_frame(
        &mut self,
        device: &WgpuRenderDevice,
        view_proj: Mat4,
    ) -> Result<(), String> {
        let Some(hiz) = self.hiz.as_mut() else {
            return Ok(());
        };
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        let started = std::time::Instant::now();
        let output = self
            .renderer
            .read_back_frame(wgpu_device, queue)
            .map_err(|e| format!("Hi-Z previous-frame depth readback failed: {e:?}"))?;
        let expected = (self.width as usize) * (self.height as usize);
        if output.depth_bits.len() != expected {
            return Err(format!(
                "Hi-Z previous-frame depth readback has {} pixels, expected {expected}",
                output.depth_bits.len()
            ));
        }
        let mut bytes = Vec::with_capacity(expected * size_of::<f32>());
        for &bits in &output.depth_bits {
            let reverse_z = f32::from_bits(bits);
            let standard = 1.0 - reverse_z;
            let depth = if standard.is_finite() {
                standard.clamp(0.0, 1.0)
            } else {
                1.0
            };
            bytes.extend_from_slice(&depth.to_le_bytes());
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &hiz.upload_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * size_of::<f32>() as u32),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        // wgpu forbids `write_texture` into a Depth32Float format: write the uploaded R32Float
        // values into the Depth32Float source through a full-screen `@builtin(frag_depth)` pass.
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_gpu_driven_view_hiz_depth_upload_encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_gpu_driven_view_hiz_depth_upload_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &hiz.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&hiz.depth_write_pipeline);
            pass.set_bind_group(0, &hiz.depth_upload_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        hiz.depth_view_proj = Some(view_proj);
        hiz.pyramid_dirty = true;
        hiz.depth_captures += 1;
        hiz.last_capture_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Bit-identical view-projection comparison: only a depth captured for exactly this
    /// projection may be used by the conservative Hi-Z test.
    fn same_view_proj(a: &Mat4, b: &Mat4) -> bool {
        a.to_cols_array()
            .iter()
            .zip(b.to_cols_array().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn shade_config(
        camera_pos: Vec3,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> CompressedVisBufShadeConfig {
        gpu_driven_shade_config(camera_pos, time_sec, lights)
    }

    /// Record + submit one GPU-driven frame (cull → produce → indirect raster → shade →
    /// composite) into the bridge target. Returns the shade config used by the frame so a
    /// verification oracle can reproduce it.
    fn submit_draw(
        &mut self,
        device: &WgpuRenderDevice,
        cam: &foreplay_render::PerspectiveCamera3D,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> Result<CompressedVisBufShadeConfig, String> {
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        let target_view = self
            .bridge
            .texture_view()
            .ok_or("Tessera GPU-driven VisBuf view: bridge target not allocated")?;
        let raster_config = SwRasterConfig {
            max_sw_raster_extent_px: TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX,
            ..SwRasterConfig::default()
        };
        let shade_config = Self::shade_config(cam.position, time_sec, lights);
        let view_proj = cam.view_projection_matrix();
        let mut params = NaniteCullParams::new(
            view_proj,
            cam.projection_matrix(),
            cam.position,
            cam.near.max(1e-4),
            self.width,
            self.height,
        );
        params.pixel_error_threshold = self.pixel_error_threshold;
        // Wave L G3x: use the previous-frame Hi-Z pyramid only when it was captured for this
        // exact view-projection (bit-identical). Otherwise this frame culls plain and captures
        // its depth output for the next frame.
        let use_hiz = self
            .hiz
            .as_ref()
            .and_then(|hiz| hiz.depth_view_proj)
            .is_some_and(|source| Self::same_view_proj(&source, &view_proj));
        let hiz_source_view_proj = if use_hiz {
            self.hiz.as_ref().and_then(|hiz| hiz.depth_view_proj)
        } else {
            None
        };
        let validation_scope = if self.validation_scope_enabled {
            Some(wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation))
        } else {
            None
        };
        let started = std::time::Instant::now();
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_editor_gpu_driven_encoder"),
        });
        if let Some(source_view_proj) = hiz_source_view_proj {
            let hiz = self
                .hiz
                .as_mut()
                .ok_or("Tessera GPU-driven VisBuf view: Hi-Z state disappeared")?;
            if hiz.pyramid_dirty {
                hiz.pyramid
                    .encode_build(wgpu_device, &mut encoder, &hiz.depth_view);
                hiz.pyramid_builds += 1;
                hiz.pyramid_dirty = false;
            }
            self.culler
                .encode_cull_with_hiz(
                    wgpu_device,
                    queue,
                    &mut encoder,
                    &params,
                    &hiz.pyramid,
                    source_view_proj,
                    hiz.depth_bias,
                )
                .map_err(|e| format!("hierarchy Hi-Z cull encode failed: {e:?}"))?;
        } else {
            self.culler
                .encode_cull(queue, &mut encoder, &params)
                .map_err(|e| format!("hierarchy cull encode failed: {e:?}"))?;
        }
        self.renderer
            .encode_gpu_driven_frame(
                queue,
                &mut encoder,
                view_proj,
                &raster_config,
                &shade_config,
                &[],
            )
            .map_err(|e| format!("gpu-driven visbuf encode failed: {e:?}"))?;
        self.renderer.composite_into_view(&mut encoder, target_view);
        queue.submit(Some(encoder.finish()));
        self.last_submit_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.frames_rendered += 1;
        self.last_view_proj = Some(view_proj);
        self.last_dispatch = self.renderer.dispatch_counts();
        if let Some(hiz) = self.hiz.as_mut() {
            if use_hiz {
                hiz.hiz_cull_frames += 1;
            } else {
                hiz.plain_cull_frames += 1;
                if hiz.depth_view_proj.is_some() {
                    hiz.view_invalidations += 1;
                }
            }
        }
        if let Some(scope) = validation_scope {
            let error = pollster::block_on(scope.pop());
            self.validation_render_scopes += 1;
            if let Some(error) = error {
                self.validation_render_error = Some(error.to_string());
                return Err(format!(
                    "Tessera GPU-driven VisBuf view: wgpu validation error during render: {error}"
                ));
            }
        }
        let needs_depth_capture = self.hiz.as_ref().is_some_and(|hiz| {
            hiz.depth_view_proj
                .map_or(true, |source| !Self::same_view_proj(&source, &view_proj))
        });
        if needs_depth_capture {
            self.capture_hiz_depth_from_last_frame(device, view_proj)?;
        }
        Ok(shade_config)
    }

    /// One editor view frame: GPU-driven cull + visbuf + composite into the bridge target, then
    /// the explicitly separate presentation copy for the egui `TextureHandle`.
    pub fn render_frame(
        &mut self,
        device: &WgpuRenderDevice,
        cam: &foreplay_render::PerspectiveCamera3D,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> Result<CompressedVisBufShadeConfig, String> {
        let shade_config = self.submit_draw(device, cam, time_sec, lights)?;
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        // ---- presentation copy (NOT the draw path) --------------------------------
        let texture = self
            .bridge
            .texture()
            .ok_or("Tessera GPU-driven VisBuf view: bridge target texture missing")?;
        read_texture_rgba8(
            wgpu_device,
            queue,
            texture,
            self.width,
            self.height,
            &mut self.readback_staging,
            &mut self.last_frame_rgba,
        )?;
        self.presentation_readbacks += 1;
        Ok(shade_config)
    }

    /// Same GPU-driven draw path **without** the presentation copy: the composed bridge texture
    /// stays GPU-resident. No staging buffer, no `map_async`, no `device.poll`. Used by the
    /// steady-state allocation measurement (the draw path itself must allocate nothing).
    pub fn render_frame_gpu_only(
        &mut self,
        device: &WgpuRenderDevice,
        cam: &foreplay_render::PerspectiveCamera3D,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> Result<CompressedVisBufShadeConfig, String> {
        let shade_config = self.submit_draw(device, cam, time_sec, lights)?;
        self.draw_only_frames += 1;
        Ok(shade_config)
    }

    /// **Verification-only** hierarchy cull readback (state + selected records).
    pub fn verification_cull_readback(
        &self,
        device: &WgpuRenderDevice,
    ) -> Result<GpuHierarchyCullReadback, String> {
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        self.culler
            .readback(wgpu_device, queue)
            .map_err(|e| format!("NaniteClusterHierarchyCullerGpu::readback failed: {e:?}"))
    }

    /// **Verification-only** readback of the GPU-produced work items + indirect dispatch block.
    pub fn verification_work_items(
        &self,
        device: &WgpuRenderDevice,
    ) -> Result<GpuDrivenWorkItemReadback, String> {
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        self.renderer
            .read_back_gpu_driven_work_items(wgpu_device, queue)
            .map_err(|e| format!("read_back_gpu_driven_work_items failed: {e:?}"))
    }

    /// **Verification-only** CPU snapshot of the last GPU-driven frame
    /// (rgba8/depth/payload/work-item index/routing counters).
    pub fn verification_snapshot(
        &self,
        device: &WgpuRenderDevice,
    ) -> Result<CompressedVisBufFrameOutput, String> {
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera GPU-driven VisBuf view: no live wgpu device/queue".into());
        };
        self.renderer
            .read_back_frame(wgpu_device, queue)
            .map_err(|e| format!("HardwareCompressedVisBufRenderer::read_back_frame failed: {e:?}"))
    }
}

/// Read the composed `Rgba8Unorm` target back for the egui texture upload (presentation copy).
///
/// Reuses `staging_cache` across fallback frames whenever `(width, height, padded_bpr)` matches so
/// repeated CPU presentation readbacks avoid per-frame `device.create_buffer` churn.
fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    staging_cache: &mut Option<(u32, u32, u32, wgpu::Buffer)>,
    out_rgba: &mut Vec<u8>,
) -> Result<(), String> {
    let unpadded_bpr = width * 4;
    let padded_bpr = unpadded_bpr.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let reuse = staging_cache
        .as_ref()
        .is_some_and(|(w, h, bpr, _)| *w == width && *h == height && *bpr == padded_bpr);
    if !reuse {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_gpu_driven_editor_view_presentation_staging"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *staging_cache = Some((width, height, padded_bpr, buf));
    }
    let read_result = (|| -> Result<(), String> {
        let staging = &staging_cache
            .as_ref()
            .expect("presentation staging buffer initialized")
            .3;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_gpu_driven_editor_view_presentation_readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("Tessera GPU-driven presentation copy poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("Tessera GPU-driven presentation copy map channel closed: {e}"))?
            .map_err(|e| format!("Tessera GPU-driven presentation copy map failed: {e:?}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Tessera GPU-driven presentation copy mapped range failed: {e:?}"))?;
        let bytes: &[u8] = &mapped;
        let expected_len = (unpadded_bpr as usize) * (height as usize);
        out_rgba.clear();
        if padded_bpr == unpadded_bpr {
            out_rgba.extend_from_slice(bytes);
        } else {
            out_rgba.reserve(expected_len);
            for row in bytes.chunks_exact(padded_bpr as usize) {
                out_rgba.extend_from_slice(&row[..unpadded_bpr as usize]);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok(())
    })();
    if let Err(err) = read_result {
        *staging_cache = None;
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;
    use foreplay_render::nanite_compressed_visbuf::GpuCompressedClusterWorkItem;
    use foreplay_render::PerspectiveCamera3D;

    fn cube_item(translation: Vec3) -> HardwareDrawItem3D {
        HardwareDrawItem3D::new_cube(
            1.6,
            Mat4::from_translation(translation),
            [0.62, 0.52, 0.40, 1.0],
            0.72,
            0.0,
        )
    }

    fn hardware_device_or_skip() -> Option<WgpuRenderDevice> {
        let device = WgpuRenderDevice::new_or_fallback();
        let info = device.adapter()?.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            eprintln!("skipping: only a CPU wgpu adapter is available");
            return None;
        }
        Some(device)
    }

    /// Wave K G3u: the procedural editor scene really is 1,006,560 triangles. Cheap (no GPU, no
    /// DAG build) so it runs in the normal `--lib tessera_gpu_driven` test filter.
    #[test]
    fn gpu_driven_1m_procedural_item_is_exactly_one_million_triangles() {
        let item = tessera_gpu_driven_1m_scene_draw_item();
        assert_eq!(TESSERA_GPU_DRIVEN_1M_STACKS, 700);
        assert_eq!(TESSERA_GPU_DRIVEN_1M_SLICES, 720);
        assert_eq!(item.vertices.len(), 505_421);
        assert_eq!(item.indices.len() / 3, 1_006_560);
        assert_eq!(item.indices.len(), 3_019_680);
        assert!(item
            .indices
            .iter()
            .all(|&i| (i as usize) < item.vertices.len()));
        assert!(item.indices.len().is_multiple_of(3));
        assert!(item
            .vertices
            .iter()
            .all(|v| v.position.iter().all(|c| c.is_finite())));
    }

    /// Wave L G3w: the 1M displaced sphere is an `IrScene` node carrying parameters only, and it
    /// round-trips through the normal `.fscn` scene serialization. The scene-node resolver's
    /// generator is the exact same geometry as the Wave K direct draw item.
    #[test]
    fn gpu_driven_1m_scene_node_round_trips_parameters_and_resolves_to_mesh() {
        let mut scene = foreplay_ir::IrScene::new("G3wPersistent1MScene");
        let id = foreplay_ir::NodeId::new(1, 1).expect("node id");
        let node = tessera_gpu_driven_1m_scene_node(id);
        assert_eq!(node.class_name, "MeshInstance3D");
        assert_eq!(node.name, "Tessera1MDisplacedSphere");
        assert_eq!(
            tessera_gpu_driven_sphere_params_from_node(&node),
            Some((TESSERA_GPU_DRIVEN_1M_STACKS, TESSERA_GPU_DRIVEN_1M_SLICES, TESSERA_GPU_DRIVEN_1M_RADIUS))
        );
        foreplay_ir::EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .expect("insert scene node through EditorCommand");
        let text = scene.to_fscn_string();
        assert!(
            text.len() < 1024,
            "the persisted 1M scene must carry parameters only, got {} bytes of fscn",
            text.len()
        );
        assert!(!text.contains("positions"));
        assert!(!text.contains("vertices"));
        let parsed = foreplay_ir::IrScene::from_fscn_str(&text).expect("fscn round-trip");
        let persisted = parsed.nodes.get(&id).expect("persisted scene node");
        assert_eq!(persisted.name, "Tessera1MDisplacedSphere");
        assert_eq!(
            tessera_gpu_driven_sphere_params_from_node(persisted),
            Some((700, 720, 5.0))
        );
        assert_eq!(
            persisted.properties.get("polyamour_primitive"),
            Some(&foreplay_ir::IrValue::String(
                TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE.into()
            ))
        );

        let tri = tessera_gpu_driven_displaced_sphere_tri_mesh(
            TESSERA_GPU_DRIVEN_1M_STACKS,
            TESSERA_GPU_DRIVEN_1M_SLICES,
            TESSERA_GPU_DRIVEN_1M_RADIUS,
        );
        assert_eq!(tri.positions.len(), 505_421);
        assert_eq!(tri.indices.len(), 3_019_680);
        let item = tessera_gpu_driven_1m_scene_draw_item();
        assert_eq!(tri.indices, item.indices, "scene-node geometry is unchanged");
        for (i, vertex) in item.vertices.iter().enumerate() {
            assert_eq!(tri.positions[i].to_array(), vertex.position);
            assert_eq!(tri.normals[i].to_array(), vertex.normal);
            assert_eq!(tri.uvs[i], vertex.uv);
        }

        let small = tessera_gpu_driven_displaced_sphere_node(id, "Small", 24, 32, 2.0);
        assert_eq!(
            tessera_gpu_driven_sphere_params_from_node(&small),
            Some((24, 32, 2.0))
        );
        let small_tri = tessera_gpu_driven_displaced_sphere_tri_mesh(24, 32, 2.0);
        assert_eq!(small_tri.indices.len() / 3, (24 - 1) * 2 * 32);
    }

    /// Wave K G3u: the full 1M-triangle DAG scene through the editor GPU-driven view state.
    /// Ignored by default because the DAG build is ~10 s in release (and the identity pool
    /// another ~0.5 s); run with
    /// `cargo test --release -p foreplay-editor --lib gpu_driven_1m_editor_view -- --ignored`.
    #[test]
    #[ignore = "1M DAG build: run with --release --ignored"]
    fn gpu_driven_1m_editor_view_culls_and_produces_on_gpu() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let item = tessera_gpu_driven_1m_scene_draw_item();
        let scene = TesseraGpuDrivenScene::from_draw_items(std::slice::from_ref(&item))
            .expect("1M DAG scene builds");
        assert_eq!(scene.counts.source_triangles, 1_006_560);
        assert_eq!(scene.counts.source_vertices, 505_421);
        assert_eq!(scene.counts.dag_clusters, 20_971);
        assert_eq!(scene.counts.dag_lod_count, 4);
        assert_eq!(scene.counts.dag_clusters_per_lod, vec![7923, 4647, 4276, 4125]);
        assert_eq!(
            scene.counts.dag_triangles_per_lod,
            vec![1_006_560, 585_608, 537_980, 518_602]
        );
        assert_eq!(scene.counts.dag_edges, 16_846);
        assert_eq!(scene.counts.dag_roots, 4_125);
        assert_eq!(scene.counts.dag_leaves, 7_923);
        assert_eq!(scene.identity_pool.headers.len(), 20_971);
        assert_eq!(
            scene
                .header_triangles
                .iter()
                .map(|&t| u64::from(t))
                .sum::<u64>(),
            scene.counts.dag_total_cluster_triangles
        );
        assert!(scene.identity_pool.headers.len() <= 65_535);

        let width = 256u32;
        let height = 192u32;
        let digest = gpu_driven_scene_digest(std::slice::from_ref(&item), width, height);
        let mut state =
            TesseraGpuDrivenViewState::new(&device, scene, width, height, digest).unwrap();
        assert!(state.is_gpu_driven());
        assert!(state.dispatch_counts().raster_indirect);
        assert_eq!(state.work_item_capacity(), 20_971);
        assert_eq!(state.cull_dispatch_count(), 4);
        assert_eq!(state.prepare_dispatch_count(), 3);
        assert_eq!(state.total_compute_dispatches(), 4 + 3 + 6);

        // Same primary-view camera as the Wave I 1M proof (view 18): eye (0,0,58.041), fov 15°.
        let mut cam = PerspectiveCamera3D::new(
            Vec3::new(0.0, 0.0, 58.041),
            15.0,
            width as f32 / height as f32,
        );
        cam.near = 50.4954;
        cam.far = 72.5508;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        state.render_frame(&device, &cam, 0.0, &[]).unwrap();
        assert_eq!(state.frames_rendered, 1);
        assert_eq!(state.last_frame_rgba.len(), (width * height * 4) as usize);
        assert!(state.last_frame_rgba.chunks_exact(4).any(|px| px[0] != 0));

        let cull = state.verification_cull_readback(&device).unwrap();
        let produced = state.verification_work_items(&device).unwrap();
        assert_eq!(cull.overflow, 0);
        assert_eq!(produced.overflow, 0);
        assert!(cull.selected_count > 0);
        assert_eq!(produced.selected_count, cull.selected_count);
        assert_eq!(produced.produced_count, cull.selected_count);
        assert_eq!(produced.raster_dispatch, [cull.selected_count, 1, 1]);
        assert_eq!(
            produced.raster_dispatch[0] as usize,
            cull.selected.len()
        );
        // GPU-produced work items equal the culler's visible records slot-for-slot.
        for i in 0..cull.selected_count as usize {
            let draw = &cull.selected[i];
            let work = &produced.work_items[i];
            assert_eq!(work.instance_id, draw.instance_index);
            assert_eq!(work.cluster_id, draw.cluster_index);
            assert_eq!(work.const_attr_mask, 0);
            assert_eq!(work.const_normal_oct, 0);
            assert_eq!(work.const_material_id, 0);
            assert_eq!(
                state.scene.header_triangles[work.cluster_id as usize],
                draw.index_count / 3
            );
        }
        let snapshot = state.verification_snapshot(&device).unwrap();
        assert!(snapshot.covered_pixel_count() > 0);
        assert_eq!(
            snapshot.routing_counters.sw_clusters_count,
            cull.selected_count
        );
        assert_eq!(
            snapshot.routing_counters.sw_triangles_count as u64,
            cull.selected_triangles()
        );
    }

    #[test]
    fn gpu_driven_scene_builds_dag_and_identity_pool_from_editor_draw_items() {
        let items = vec![cube_item(Vec3::ZERO), cube_item(Vec3::new(3.0, 0.0, 0.0))];
        let scene = TesseraGpuDrivenScene::from_draw_items(&items).expect("scene builds");
        assert_eq!(scene.counts.draw_items, 2);
        assert_eq!(scene.counts.instances, 2);
        assert_eq!(scene.counts.source_triangles, 12);
        assert_eq!(scene.counts.dag_clusters, scene.mesh.clusters.len());
        assert!(scene.counts.dag_clusters >= 1);
        assert!(scene.counts.dag_lod_count >= 1);
        assert_eq!(
            scene.counts.dag_clusters,
            scene.identity_pool.headers.len()
        );
        assert_eq!(scene.header_triangles.len(), scene.counts.dag_clusters);
        for (cluster_index, cluster) in scene.mesh.clusters.iter().enumerate() {
            assert_eq!(
                scene.header_triangles[cluster_index],
                cluster.index_count / 3,
                "identity pool header {cluster_index} must match the DAG cluster"
            );
        }
        assert_eq!(scene.culler_instances.len(), 2);
        assert_eq!(scene.visbuf_instances.len(), 2);
        for instance in &scene.culler_instances {
            assert_eq!(instance.mesh_info[0], 0);
            assert_eq!(instance.mesh_info[1] as usize, scene.counts.dag_clusters);
        }
        assert_eq!(
            scene.culler_instances[1].model,
            Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)).to_cols_array_2d()
        );
        assert_eq!(
            scene.visbuf_instances[1].model,
            Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)).to_cols_array_2d()
        );
        assert_eq!(scene.counts.dag_edges as usize, scene.counts.dag_clusters - 1);
        assert_eq!(scene.counts.dag_roots, 1);
    }

    #[test]
    fn gpu_driven_scene_fails_closed_for_empty_or_mixed_geometry() {
        let empty: Vec<HardwareDrawItem3D> = Vec::new();
        assert!(TesseraGpuDrivenScene::from_draw_items(&empty).is_err());

        // Two draw items with different geometry: the culler traverses one ClusteredMesh per
        // view (multi-mesh hierarchy traversal is an explicit gap) -> fail closed, not truncate.
        let mut other = cube_item(Vec3::new(1.0, 0.0, 0.0));
        other.indices.truncate(6);
        let err = TesseraGpuDrivenScene::from_draw_items(&[cube_item(Vec3::ZERO), other])
            .err()
            .expect("mixed geometry must be rejected");
        assert!(err.contains("different geometry"), "{err}");
    }

    #[test]
    fn gpu_driven_view_state_uses_indirect_raster_without_cpu_selection_upload() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let item = cube_item(Vec3::ZERO);
        let scene = TesseraGpuDrivenScene::from_draw_items(std::slice::from_ref(&item)).unwrap();
        let digest = gpu_driven_scene_digest(std::slice::from_ref(&item), 256, 192);
        let mut state =
            TesseraGpuDrivenViewState::new(&device, scene, 256, 192, digest).unwrap();

        // The work-item capacity buffer is zero at construction: no CPU-selected ids were
        // uploaded by the GPU-driven renderer.
        let initial = state.verification_work_items(&device).unwrap();
        assert_eq!(initial.produced_count, 0);
        assert_eq!(initial.selected_count, 0);
        assert!(initial
            .work_items
            .iter()
            .all(|w| *w == GpuCompressedClusterWorkItem::default()));

        assert!(state.is_gpu_driven());
        let dispatch = state.dispatch_counts();
        assert!(dispatch.raster_indirect);
        assert_eq!(
            dispatch.raster_workgroups,
            [state.work_item_capacity(), 1, 1]
        );
        assert_eq!(state.work_item_capacity(), initial.work_items.len() as u32);
        assert_eq!(
            state.total_compute_dispatches(),
            state.cull_dispatch_count() + state.prepare_dispatch_count() + 6
        );
        assert_eq!(
            state.cull_dispatch_schedule().len(),
            state.cull_dispatch_count() as usize
        );

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.6, 4.0), 55.0, 256.0 / 192.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        for _frame in 0..3 {
            state.render_frame(&device, &cam, 0.0, &[]).unwrap();
        }
        assert_eq!(state.frames_rendered, 3);
        assert_eq!(state.presentation_readbacks, 3);
        assert_eq!(state.last_frame_rgba.len(), 256 * 192 * 4);
        assert!(state.last_frame_rgba.chunks_exact(4).any(|px| px[0] != 0));

        let cull = state.verification_cull_readback(&device).unwrap();
        let produced = state.verification_work_items(&device).unwrap();
        assert_eq!(cull.overflow, 0);
        assert_eq!(produced.overflow, 0);
        assert_eq!(produced.selected_count, cull.selected_count);
        assert_eq!(produced.produced_count, cull.selected_count);
        assert_eq!(produced.raster_dispatch, [cull.selected_count, 1, 1]);
        assert!(cull.selected_count > 0);
        assert_eq!(
            produced.raster_dispatch[0] as usize,
            cull.selected.len()
        );
        for i in 0..cull.selected_count as usize {
            let draw = &cull.selected[i];
            let item = &produced.work_items[i];
            assert_eq!(item.instance_id, draw.instance_index);
            assert_eq!(item.cluster_id, draw.cluster_index);
            assert_eq!(item.const_attr_mask, 0);
            assert_eq!(item.const_normal_oct, 0);
            assert_eq!(item.const_material_id, 0);
            assert_eq!(
                state.scene.header_triangles[item.cluster_id as usize],
                draw.index_count / 3
            );
        }

        let snapshot = state.verification_snapshot(&device).unwrap();
        assert!(snapshot.covered_pixel_count() > 0);
        assert_eq!(
            snapshot.routing_counters.sw_clusters_count,
            cull.selected_count
        );
        assert_eq!(
            snapshot.routing_counters.sw_triangles_count as u64,
            cull.selected_triangles()
        );
    }

    fn hiz_test_camera(width: u32, height: u32) -> PerspectiveCamera3D {
        let mut cam = PerspectiveCamera3D::new(
            Vec3::new(0.0, 0.0, 36.0),
            35.0,
            width as f32 / height as f32,
        );
        // The editor viewport path uses near 0.1 / far 1000 (`draw_tessera_gpu_driven_viewport`).
        cam.near = 0.1;
        cam.far = 1000.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        cam
    }

    /// Two instances of one displaced-sphere mesh: the back sphere at the origin and an
    /// identical front sphere 20 m closer to the camera (camera eye z = 36).
    fn hiz_two_instance_items(stacks: usize, slices: usize) -> Vec<HardwareDrawItem3D> {
        let back = tessera_gpu_driven_displaced_sphere_draw_item(stacks, slices, 5.0);
        let mut front = back.clone();
        front.model_matrix = Mat4::from_translation(Vec3::new(0.0, 0.0, 20.0));
        front.albedo_color = [1.0, 0.55, 0.25, 1.0];
        vec![back, front]
    }

    /// Wave L G3x: previous-frame depth -> depth texture -> `NaniteHiZPyramid` ->
    /// `NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz` inside the real editor view
    /// state. The occluded instance must be rejected (selection subset), the rendered frame
    /// must be pixel-identical to the plain-cull frame, and the GPU must equal the CPU Hi-Z
    /// mirror. A camera change invalidates Hi-Z for one plain frame and re-captures.
    #[test]
    fn gpu_driven_view_hiz_previous_depth_reduces_selection_and_never_false_culls() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let width = 256u32;
        let height = 192u32;
        let items = hiz_two_instance_items(64, 72);
        let scene =
            TesseraGpuDrivenScene::from_draw_items(&items).expect("Hi-Z scene builds");
        assert_eq!(scene.counts.instances, 2);
        assert!(scene.counts.dag_clusters > 0);
        let digest = gpu_driven_scene_digest(&items, width, height);
        let mut state =
            TesseraGpuDrivenViewState::new(&device, scene, width, height, digest).unwrap();
        assert!(!state.hiz_enabled());
        assert!(!state.hiz_stats().enabled);
        let cam = hiz_test_camera(width, height);
        let time = 0.0f32;

        // Baseline: the existing plain hierarchy cull.
        state.render_frame(&device, &cam, time, &[]).unwrap();
        let baseline = state.verification_cull_readback(&device).unwrap();
        let baseline_produced = state.verification_work_items(&device).unwrap();
        let baseline_frame = state.verification_snapshot(&device).unwrap();
        let baseline_rgba = state.last_frame_rgba.clone();
        assert!(baseline.selected_count > 0);
        assert_eq!(baseline.hiz_tested, 0);
        assert_eq!(baseline.hiz_culled, 0);

        // Enable: the just-rendered frame's depth output becomes the previous-frame depth.
        state.enable_hiz_occlusion(&device).unwrap();
        let enabled = state.hiz_stats();
        assert!(enabled.enabled && enabled.depth_valid);
        assert_eq!(enabled.depth_captures, 1);
        assert_eq!(enabled.hiz_cull_frames, 0);
        assert_eq!(enabled.plain_cull_frames, 0);
        assert_eq!(state.hiz_source_view_proj(), Some(cam.view_projection_matrix()));
        assert_eq!(enabled.pyramid_width, 1u32 << (31 - width.leading_zeros()));
        assert_eq!(enabled.pyramid_height, 1u32 << (31 - height.leading_zeros()));
        assert_eq!(enabled.depth_width, width);
        assert_eq!(enabled.depth_height, height);

        // Next frame: Hi-Z cull against that previous-frame depth.
        state.render_frame(&device, &cam, time, &[]).unwrap();
        let stats = state.hiz_stats();
        assert_eq!(stats.hiz_cull_frames, 1);
        assert_eq!(stats.plain_cull_frames, 0);
        assert_eq!(stats.depth_captures, 1, "steady Hi-Z frame must not re-capture depth");
        assert_eq!(stats.pyramid_builds, 1);
        assert!(stats.pyramid_mips > 1);

        let hiz = state.verification_cull_readback(&device).unwrap();
        let hiz_produced = state.verification_work_items(&device).unwrap();
        let hiz_frame = state.verification_snapshot(&device).unwrap();
        let hiz_rgba = state.last_frame_rgba.clone();
        assert_eq!(baseline_produced.raster_dispatch[0], baseline.selected_count);
        assert_eq!(hiz_produced.raster_dispatch[0], hiz.selected_count);
        eprintln!(
            "G3x test: baseline {} clusters / {} tris visited {} -> Hi-Z {} / {} visited {} (hiz tested {}, culled {}, skipped {})",
            baseline.selected_count,
            baseline.selected_triangles(),
            baseline.nodes_visited(),
            hiz.selected_count,
            hiz.selected_triangles(),
            hiz.nodes_visited(),
            hiz.hiz_tested,
            hiz.hiz_culled,
            hiz.hiz_skipped
        );
        assert_eq!(baseline.overflow, 0);
        assert_eq!(hiz.overflow, 0);

        // Conservative subset of the same-view plain selection.
        let baseline_keys = baseline.sorted_selection_keys();
        let hiz_keys = hiz.sorted_selection_keys();
        assert!(hiz_keys.iter().all(|key| baseline_keys.binary_search(key).is_ok()));
        assert!(hiz.selected_count < baseline.selected_count);
        assert!(hiz.selected_triangles() < baseline.selected_triangles());
        assert!(hiz.hiz_culled > 0, "expected Hi-Z to reject the occluded sphere");
        assert_eq!(hiz.hiz_culled, hiz.hiz_culled_by_lod_total() as u32);
        assert!(hiz.hiz_tested >= hiz.hiz_culled);

        // End-to-end no-false-cull: the shaded frame, depth and resolved identity are identical.
        // (work_item_indices legitimately change when the selection compacts differently; the
        // depth-resolved payloads — instance/meshlet/prim — must not.)
        assert_eq!(hiz_frame.covered_pixel_count(), baseline_frame.covered_pixel_count());
        let depth_mismatches = hiz_frame
            .depth_bits
            .iter()
            .zip(&baseline_frame.depth_bits)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(depth_mismatches, 0, "Hi-Z changed rendered depth");
        // The raw payload meshlet field encodes the compacted work-item slot, so compare the
        // *resolved* identity: work_item_indices -> produced work item -> (instance, cluster, prim).
        let baseline_identity =
            resolved_pixel_identities(&baseline_frame, &baseline_produced.work_items);
        let hiz_identity = resolved_pixel_identities(&hiz_frame, &hiz_produced.work_items);
        let identity_mismatches = baseline_identity
            .iter()
            .zip(&hiz_identity)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(identity_mismatches, 0, "Hi-Z changed resolved visbuf identity");
        let rgba_mismatches = hiz_rgba
            .chunks_exact(4)
            .zip(baseline_rgba.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(rgba_mismatches, 0, "Hi-Z changed rendered pixels");

        // GPU Hi-Z selection == CPU mirror of the same conservative predicate (all GPU mips).
        let params = NaniteCullParams {
            view_proj: cam.view_projection_matrix(),
            projection: cam.projection_matrix(),
            camera_pos: cam.position,
            near_plane: cam.near,
            viewport_width: width,
            viewport_height: height,
            pixel_error_threshold: state.pixel_error_threshold,
            cull_flags: baseline_params_flags(),
        };
        let cpu_hiz = state.verification_hiz_cpu_pyramid(&device).unwrap();
        assert_eq!(cpu_hiz.mip_count(), stats.pyramid_mips);
        let source_view_proj = state.hiz_source_view_proj().unwrap();
        let oracle = foreplay_render::nanite_cluster_gpu::hierarchical_cull_clusters_top_down_hiz(
            &state.scene.mesh,
            &state.scene.culler_instances,
            &params,
            &cpu_hiz,
            &source_view_proj,
            stats.depth_bias,
        )
        .unwrap();
        let mut oracle_keys: Vec<(u32, u32)> = oracle
            .selected
            .iter()
            .map(|draw| (draw.instance_index, draw.cluster_index))
            .collect();
        oracle_keys.sort_unstable();
        assert_eq!(oracle_keys, hiz_keys, "GPU Hi-Z must equal the CPU Hi-Z mirror");
        assert_eq!(oracle.nodes_visited, hiz.nodes_visited());
        let oracle_baseline =
            foreplay_render::nanite_cluster_gpu::hierarchical_cull_clusters_top_down(
                &state.scene.mesh,
                &state.scene.culler_instances,
                &params,
            )
            .unwrap();
        let mut oracle_baseline_keys: Vec<(u32, u32)> = oracle_baseline
            .selected
            .iter()
            .map(|draw| (draw.instance_index, draw.cluster_index))
            .collect();
        oracle_baseline_keys.sort_unstable();
        assert_eq!(oracle_baseline_keys, baseline_keys);

        // Camera change: Hi-Z is invalid for the new view-projection for exactly one frame
        // (plain cull + re-capture), then resumes without further captures.
        let mut cam_moved = PerspectiveCamera3D::new(
            Vec3::new(0.75, 0.0, 36.0),
            35.0,
            width as f32 / height as f32,
        );
        cam_moved.near = 0.1;
        cam_moved.far = 1000.0;
        cam_moved.look_at(Vec3::ZERO, Vec3::Y);
        assert_ne!(cam_moved.view_projection_matrix(), cam.view_projection_matrix());
        state.render_frame(&device, &cam_moved, time, &[]).unwrap();
        let after_move = state.hiz_stats();
        assert_eq!(after_move.plain_cull_frames, 1);
        assert_eq!(after_move.hiz_cull_frames, 1);
        assert_eq!(after_move.view_invalidations, 1);
        assert_eq!(after_move.depth_captures, 2);
        state.render_frame(&device, &cam_moved, time, &[]).unwrap();
        let resumed = state.hiz_stats();
        assert_eq!(resumed.hiz_cull_frames, 2);
        assert_eq!(resumed.plain_cull_frames, 1);
        assert_eq!(resumed.depth_captures, 2);
        state.render_frame_gpu_only(&device, &cam_moved, time, &[]).unwrap();
        assert_eq!(state.hiz_stats().depth_captures, 2);
        assert_eq!(state.hiz_stats().hiz_cull_frames, 3);

        state.disable_hiz_occlusion();
        assert!(!state.hiz_enabled());
    }

    fn baseline_params_flags() -> u32 {
        foreplay_render::nanite_cluster_gpu::DEFAULT_CULL_FLAGS
    }

    /// Wave L G3x control: with no occluder (one sphere instance), enabling Hi-Z and rendering
    /// against its own previous-frame depth must keep the identical selection and cull nothing.
    #[test]
    fn gpu_driven_view_hiz_no_occluder_control_keeps_identical_selection() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let width = 256u32;
        let height = 192u32;
        let items = vec![tessera_gpu_driven_displaced_sphere_draw_item(64, 72, 5.0)];
        let scene = TesseraGpuDrivenScene::from_draw_items(&items).expect("control scene builds");
        let digest = gpu_driven_scene_digest(&items, width, height);
        let mut state =
            TesseraGpuDrivenViewState::new(&device, scene, width, height, digest).unwrap();
        let cam = hiz_test_camera(width, height);

        state.render_frame(&device, &cam, 0.0, &[]).unwrap();
        let baseline = state.verification_cull_readback(&device).unwrap();
        state.enable_hiz_occlusion(&device).unwrap();
        state.render_frame(&device, &cam, 0.0, &[]).unwrap();
        let hiz = state.verification_cull_readback(&device).unwrap();
        assert_eq!(state.hiz_stats().hiz_cull_frames, 1);
        assert!(hiz.hiz_tested > 0, "Hi-Z must have tested nodes");
        assert_eq!(hiz.hiz_culled, 0, "a lone sphere must not self-occlude via Hi-Z");
        assert_eq!(hiz.sorted_selection_keys(), baseline.sorted_selection_keys());
        assert_eq!(hiz.selected_triangles(), baseline.selected_triangles());
        assert_eq!(hiz.nodes_visited(), baseline.nodes_visited());
    }

    fn resolved_pixel_identities(
        frame: &CompressedVisBufFrameOutput,
        work_items: &[GpuCompressedClusterWorkItem],
    ) -> Vec<u64> {
        frame
            .work_item_indices
            .iter()
            .enumerate()
            .map(|(px, &wi)| {
                if frame.depth_bits[px] == 0 {
                    return 0;
                }
                if wi == u32::MAX {
                    return u64::MAX;
                }
                let item = &work_items[wi as usize];
                (1u64 << 63)
                    | ((item.cluster_id as u64) << 32)
                    | ((item.instance_id as u64) << 8)
                    | u64::from(frame.payloads[px] & 0x3F)
            })
            .collect()
    }

    /// The Hi-Z reuse guard is a bitwise view-projection equality, not an epsilon comparison.
    #[test]
    fn gpu_driven_hiz_view_proj_guard_is_bitwise() {
        let cam = hiz_test_camera(256, 192);
        let vp = cam.view_projection_matrix();
        assert!(TesseraGpuDrivenViewState::same_view_proj(&vp, &vp));
        let mut moved = vp;
        moved.w_axis.x += f32::EPSILON;
        assert!(!TesseraGpuDrivenViewState::same_view_proj(&vp, &moved));
    }
}
