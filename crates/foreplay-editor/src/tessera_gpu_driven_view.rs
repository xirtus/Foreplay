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
//!
//! Scope limits (all explicit, no claim of closure): one shared DAG geometry per view
//! (multi-mesh hierarchy traversal is not implemented by `NaniteClusterHierarchyCullerGpu`), no
//! skinning/streaming/Hi-Z in the hierarchy cull, the hierarchy cull dispatch grid is still the
//! static per-level frontier capacity, and the produce pass still uses the static capacity grid.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use bevy_math::Vec3;
use eframe::wgpu;
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufInstance;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap, PackedClusterPool,
};
use foreplay_render::nanite_cluster_gpu::{
    ClusterBuildConfig, ClusterDagBuildDiagnostics, ClusterDagBuilder, ClusterDagStats,
    ClusteredMesh, GpuClusterInstance, GpuHierarchyCullReadback, NaniteClusterHierarchyCullerGpu,
    NaniteCullParams,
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

/// Build the deterministic displaced UV-sphere as a real editor `HardwareDrawItem3D`.
///
/// This is the Wave K G3u 1M scene geometry: the same deterministically displaced sphere used
/// by the Wave I GPU-driven proof (`stacks = 700`, `slices = 720`, `radius = 5.0`), packed into
/// the same `HardwareVertex3D` / `u32` index form the editor viewport's draw-item list uses.
/// `stacks x slices` grid with the degenerate pole caps skipped: produced triangles are
/// `(stacks - 1) * 2 * slices` = 1,006,560 for the default arguments.
///
/// The returned item is a plain geometry carrier (identity model matrix, no scene-node state);
/// the capture example injects it into `Viewport3dResidentState::frame_input.draw_items` so the
/// real editor viewport path (`tabs::viewport_3d::show` →
/// `draw_tessera_gpu_driven_viewport` → `render_tessera_gpu_driven_frame`) builds the DAG and
/// runs the GPU hierarchy cull on it.
pub fn tessera_gpu_driven_displaced_sphere_draw_item(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> HardwareDrawItem3D {
    assert!(
        stacks >= 2 && slices >= 3,
        "displaced sphere needs stacks >= 2 and slices >= 3"
    );
    let vertex_count = (stacks + 1) * (slices + 1);
    let mut vertices = Vec::with_capacity(vertex_count);
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let rock_radius = |dir: Vec3| -> f32 {
        let n1 = (dir.x * 3.1 + dir.y * 2.3).sin() * (dir.z * 2.7).cos();
        let n2 = (dir.y * 6.7 - dir.z * 5.3).sin() * 0.35;
        radius * (1.0 + 0.14 * n1 + 0.05 * n2)
    };
    for iy in 0..=stacks {
        let v = iy as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = (theta.sin(), theta.cos());
        for ix in 0..=slices {
            let u = ix as f32 / slices as f32;
            let phi = if ix == slices {
                0.0
            } else {
                u * std::f32::consts::TAU
            };
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize();
            let p = dir * rock_radius(dir);
            vertices.push(foreplay_render::HardwareVertex3D {
                position: p.to_array(),
                normal: dir.to_array(),
                uv: [u, v],
                ..Default::default()
            });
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
    HardwareDrawItem3D {
        vertices,
        indices,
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

    /// Total compute dispatches recorded by one GPU-driven frame:
    /// cull levels + produce + clear + indirect raster + finalize + indirect HW fallback + shade.
    #[must_use]
    pub fn total_compute_dispatches(&self) -> u32 {
        self.cull_dispatch_count() + 6
    }

    #[must_use]
    pub fn culler_buffer_count(&self) -> u32 {
        self.culler.buffer_count()
    }

    #[must_use]
    pub fn culler_buffer_bytes(&self) -> u64 {
        self.culler.buffer_usage().total_bytes()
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
        let validation_scope = if self.validation_scope_enabled {
            Some(wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation))
        } else {
            None
        };
        let started = std::time::Instant::now();
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_editor_gpu_driven_encoder"),
        });
        self.culler
            .encode_cull(queue, &mut encoder, &params)
            .map_err(|e| format!("hierarchy cull encode failed: {e:?}"))?;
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
        self.last_dispatch = self.renderer.dispatch_counts();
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
        let rgba = read_texture_rgba8(wgpu_device, queue, texture, self.width, self.height)?;
        self.last_frame_rgba = rgba;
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
fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let bytes_per_row = width * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tessera_gpu_driven_editor_view_presentation_staging"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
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
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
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
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("Tessera GPU-driven presentation copy mapped range failed: {e:?}"))?
        .to_vec();
    staging.unmap();
    Ok(data)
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
        assert_eq!(state.total_compute_dispatches(), 4 + 6);

        // Same primary-view camera as the Wave I 1M proof (view 18): eye (0,0,58.041), fov 15°.
        let mut cam = PerspectiveCamera3D::new(
            Vec3::new(0.0, 0.0, 58.041),
            15.0f32.to_radians(),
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
            state.cull_dispatch_count() + 6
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
}
