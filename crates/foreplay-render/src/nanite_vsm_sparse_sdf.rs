// SPDX-License-Identifier: MPL-2.0
//! VSM Dirty-Page-Aware Shadow Cluster Culler & NanoVDB-Inspired Pointerless GPU Sparse SDF Tree
//! (`MPL-2.0`, zero `unsafe`).
//!
//! Delivers two Tier 2/3 GPU-driven rendering subsystems targeting `wgpu 30` (Apple Metal,
//! Vulkan, DX12):
//!
//! 1. **[`VsmDirtyShadowClusterCuller`] (`NANITE_VSM_DIRTY_CULL_WGSL`):**
//!    - Bridges [`crate::lumen_vsm_hair_volumes::VsmPageCacheManager`] / [`VsmPageState`] with
//!      [`crate::nanite_cluster_gpu::GpuClusterBounds`] & [`GpuClusterInstance`].
//!    - Packs a clipmap level's `AllocatedDirty` page states into a compact GPU bitmask via
//!      [`pack_vsm_dirty_bitmask`].
//!    - Compute shader `cs_cull_vsm_dirty_clusters` projects each shadow-casting cluster's world
//!      bounding sphere onto clipmap page coordinates `(min_px..=max_px, min_py..=max_py)`, tests
//!      the dirty-page bitmask, and skips the cluster completely when 100% of overlapping VSM
//!      pages are clean/cached.
//!    - Emits surviving dirty shadow cluster indirect draw arguments
//!      ([`GpuDrawIndexedIndirectArgs`]), compacted draw records ([`GpuVisibleClusterDraw`]), and
//!      atomic [`GpuVsmDirtyCullStats`], with a deterministic CPU mirror
//!      ([`cull_vsm_dirty_clusters_cpu`]).
//!
//! 2. **[`GpuSparseSdfTree`] & [`SparseSdfCarverGpu`] (`NANITE_SPARSE_SDF_WGSL`):**
//!    - Clean-room 2-level pointerless sparse SDF tree inspired by NanoVDB (`Root -> 8^3 Leaf`):
//!      - Flat root tile grid (`root_dims: [u32; 3]`), where each [`GpuSdfRootTile`] holds either
//!        a `u32` leaf brick index or a uniform sentinel (`SPARSE_SDF_EMPTY_TILE` /
//!        `SPARSE_SDF_SOLID_TILE`) with zero pointers.
//!      - Compact `8x8x8` narrow-band leaf bricks ([`GpuSdfLeafBrick8`], `608 B` each):
//!        512-bit occupancy bitmask (`value_mask: [u32; 16]`) + 512 quantized `i8` narrow-band SDF
//!        values packed into `128` `u32` words (`512 B`) + `brick_origin_and_voxel_size` +
//!        `brick_coord_and_flags` for O(1) HDDA empty-space skipping and direct integration with
//!        [`crate::destructible_meshlet::DestructibleWorldMutator`].
//!    - Compute shader `cs_sparse_sdf_carve` executes real-time GPU CSG sphere/box carving
//!      (`SubtractSphere`, `UnionSphere`, `SubtractBox`) directly into allocated leaf bricks,
//!      atomically updating `value_mask` and `dirty_brick_flags` with a bit-exact CPU mirror
//!      ([`carve_sparse_sdf_cpu`]).

use std::mem::size_of;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::lumen_vsm_hair_volumes::{VsmClipmapLevel, VsmPageCacheManager, VsmPageState};
use crate::nanite_cluster_gpu::{
    GpuClusterBounds, GpuClusterDrawDesc, GpuClusterInstance, GpuDrawIndexedIndirectArgs,
    GpuVisibleClusterDraw,
};

// ============================================================================
// Constants & Error Type
// ============================================================================

/// Compute workgroup size for VSM dirty-page shadow cluster culling (`64` threads).
pub const VSM_DIRTY_CULL_WORKGROUP_SIZE: u32 = 64;

/// Uniform flag: emit `first_instance = 0` for devices without `INDIRECT_FIRST_INSTANCE`.
pub const VSM_CULL_FLAG_ZERO_FIRST_INSTANCE: u32 = 1 << 0;

/// Voxel resolution per axis of a [`GpuSdfLeafBrick8`] (`8x8x8 = 512` voxels).
pub const SPARSE_SDF_BRICK_DIM: u32 = 8;

/// Total voxel count inside one [`GpuSdfLeafBrick8`].
pub const SPARSE_SDF_BRICK_VOXELS: usize = 512;

/// Number of `u32` bitmask words per [`GpuSdfLeafBrick8`] (`16 * 32 = 512` bits).
pub const SPARSE_SDF_MASK_WORDS: usize = 16;

/// Number of `u32` packed `i8` SDF words per [`GpuSdfLeafBrick8`] (`128 * 4 = 512` bytes).
pub const SPARSE_SDF_PACKED_WORDS: usize = 128;

/// Sentinel root-tile brick index denoting uniform empty air (`+narrow_band_m`).
pub const SPARSE_SDF_EMPTY_TILE: u32 = 0xFFFF_FFFF;

/// Sentinel root-tile brick index denoting uniform solid interior (`-narrow_band_m`).
pub const SPARSE_SDF_SOLID_TILE: u32 = 0xFFFF_FFFE;

/// Compute workgroup size for `cs_sparse_sdf_carve` (`64` threads/brick, 8 voxels/thread).
pub const SPARSE_SDF_CARVE_WORKGROUP_SIZE: u32 = 64;

/// Errors returned by VSM dirty-page shadow culling or sparse SDF GPU operations.
#[derive(Debug, Error)]
pub enum VsmSparseSdfError {
    /// Input dimensions, level index, or buffers failed validation.
    #[error("invalid vsm/sparse-sdf input: {0}")]
    InvalidInput(String),
    /// GPU buffer mapping or compute readback failed.
    #[error("vsm/sparse-sdf gpu execution error: {0}")]
    Execution(String),
    /// `wgpu` device polling failed.
    #[error("vsm/sparse-sdf gpu poll error: {0}")]
    Poll(#[from] wgpu::PollError),
}

// ============================================================================
// 1. VSM Dirty-Page-Aware Shadow Cluster Culler
// ============================================================================

/// Pack a [`VsmClipmapLevel`]'s `AllocatedDirty` page states into a compact GPU bitmask.
///
/// Each bit corresponds to local active-window page `(lx, ly)` in `0..virtual_grid_dim`, where
/// `bit_index = ly * virtual_grid_dim + lx`. A bit is set (`1`) if and only if the global page
/// `(win_min_x + lx, win_min_y + ly)` is currently resident and in [`VsmPageState::AllocatedDirty`].
/// Always returns at least one `u32` word so GPU storage buffer bindings remain non-empty.
#[must_use]
pub fn pack_vsm_dirty_bitmask(level: &VsmClipmapLevel) -> Vec<u32> {
    let dim = level.virtual_grid_dim;
    let total_pages = (dim as usize).saturating_mul(dim as usize);
    let word_count = total_pages.div_ceil(32).max(1);
    let mut bitmask = vec![0u32; word_count];

    let (win_min_x, _win_max_x, win_min_y, _win_max_y) = level.active_page_window();
    for ly in 0..dim {
        let gy = win_min_y + (ly as i64);
        let row_base = (ly as usize) * (dim as usize);
        for lx in 0..dim {
            let gx = win_min_x + (lx as i64);
            if let Some(entry) = level.page_at_global(gx, gy)
                && entry.state == VsmPageState::AllocatedDirty
            {
                let bit_idx = row_base + (lx as usize);
                bitmask[bit_idx >> 5] |= 1u32 << (bit_idx & 31);
            }
        }
    }
    bitmask
}

/// 64-byte uniform buffer for `cs_cull_vsm_dirty_clusters` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVsmDirtyCullUniforms {
    /// `xyz` = orthonormal light-space right axis, `w` = `page_world_size` (meters).
    pub light_right: [f32; 4],
    /// `xyz` = orthonormal light-space up axis, `w` = `1.0 / page_world_size`.
    pub light_up: [f32; 4],
    /// `[win_min_x, win_min_y, virtual_grid_dim, clipmap_level]`.
    pub window_origin_and_dim: [i32; 4],
    /// `[desc_count, max_emitted_draws, bitmask_word_count, cull_flags]`.
    pub dispatch_params: [u32; 4],
}

impl GpuVsmDirtyCullUniforms {
    /// Build GPU uniforms directly from a [`VsmPageCacheManager`] and clipmap `level_idx`.
    pub fn from_vsm_manager(
        manager: &VsmPageCacheManager,
        level_idx: usize,
        desc_count: u32,
        max_emitted_draws: u32,
        bitmask_word_count: u32,
        cull_flags: u32,
    ) -> Result<Self, VsmSparseSdfError> {
        let level = manager.clipmap_levels.get(level_idx).ok_or_else(|| {
            VsmSparseSdfError::InvalidInput(format!(
                "clipmap level {level_idx} out of range (len = {})",
                manager.clipmap_levels.len()
            ))
        })?;
        let (right, up) = manager.light_basis();
        let (win_min_x, _win_max_x, win_min_y, _win_max_y) = level.active_page_window();
        let page_size = level.page_world_size.max(1e-4);
        Ok(Self {
            light_right: [right.x, right.y, right.z, page_size],
            light_up: [up.x, up.y, up.z, 1.0 / page_size],
            window_origin_and_dim: [
                win_min_x as i32,
                win_min_y as i32,
                level.virtual_grid_dim as i32,
                level.level_idx as i32,
            ],
            dispatch_params: [
                desc_count,
                max_emitted_draws,
                bitmask_word_count,
                cull_flags,
            ],
        })
    }
}

/// 16-byte atomic telemetry counters emitted by `cs_cull_vsm_dirty_clusters` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuVsmDirtyCullStats {
    /// Total shadow-casting cluster descriptors tested.
    pub clusters_tested: u32,
    /// Clusters skipped because 100% of overlapping VSM pages were clean/cached.
    pub clusters_skipped_clean_cache: u32,
    /// Clusters emitted because at least one overlapping VSM page was `AllocatedDirty`.
    pub clusters_emitted_dirty: u32,
    /// Clusters completely outside the clipmap level's active virtual page window.
    pub clusters_outside_clipmap: u32,
}

impl GpuVsmDirtyCullStats {
    /// Fraction of tested clusters skipped due to clean VSM page cache (`[0.0, 1.0]`).
    #[inline]
    #[must_use]
    pub fn cache_hit_ratio(&self) -> f32 {
        if self.clusters_tested == 0 {
            0.0
        } else {
            (self.clusters_skipped_clean_cache as f32) / (self.clusters_tested as f32)
        }
    }
}

/// Output produced by [`cull_vsm_dirty_clusters_cpu`] and [`VsmDirtyShadowClusterCuller::cull_on_gpu`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VsmDirtyCullOutput {
    /// Atomic culling statistics.
    pub stats: GpuVsmDirtyCullStats,
    /// Compacted hardware indexed indirect draw arguments for dirty shadow clusters.
    pub draw_args: Vec<GpuDrawIndexedIndirectArgs>,
    /// Compacted visible shadow cluster records matching `draw_args`.
    pub visible_draws: Vec<GpuVisibleClusterDraw>,
}

/// Transform a local bounding sphere `(center, radius)` by a column-major 4x4 model matrix.
#[inline]
fn transform_sphere_world(model: &[[f32; 4]; 4], local_sphere: [f32; 4]) -> (Vec3, f32) {
    let c0 = Vec3::new(model[0][0], model[0][1], model[0][2]);
    let c1 = Vec3::new(model[1][0], model[1][1], model[1][2]);
    let c2 = Vec3::new(model[2][0], model[2][1], model[2][2]);
    let c3 = Vec3::new(model[3][0], model[3][1], model[3][2]);

    let world_center = c0 * local_sphere[0] + c1 * local_sphere[1] + c2 * local_sphere[2] + c3;
    let max_scale = c0.length().max(c1.length()).max(c2.length());
    let world_radius = local_sphere[3].max(0.0) * max_scale;
    (world_center, world_radius)
}

/// Deterministic CPU reference implementation mirroring `cs_cull_vsm_dirty_clusters` bit-for-bit.
#[must_use]
pub fn cull_vsm_dirty_clusters_cpu(
    uniforms: &GpuVsmDirtyCullUniforms,
    dirty_bitmask: &[u32],
    bounds: &[GpuClusterBounds],
    instances: &[GpuClusterInstance],
    descs: &[GpuClusterDrawDesc],
) -> VsmDirtyCullOutput {
    let desc_count = (uniforms.dispatch_params[0] as usize).min(descs.len());
    let max_emitted = uniforms.dispatch_params[1] as usize;
    let zero_first_instance =
        (uniforms.dispatch_params[3] & VSM_CULL_FLAG_ZERO_FIRST_INSTANCE) != 0;

    let light_right = Vec3::new(
        uniforms.light_right[0],
        uniforms.light_right[1],
        uniforms.light_right[2],
    );
    let light_up = Vec3::new(
        uniforms.light_up[0],
        uniforms.light_up[1],
        uniforms.light_up[2],
    );
    let inv_page_size = uniforms.light_up[3];
    let win_min_x = uniforms.window_origin_and_dim[0];
    let win_min_y = uniforms.window_origin_and_dim[1];
    let grid_dim = uniforms.window_origin_and_dim[2].max(0);
    let win_max_x_incl = win_min_x + grid_dim - 1;
    let win_max_y_incl = win_min_y + grid_dim - 1;

    let mut stats = GpuVsmDirtyCullStats::default();
    let mut draw_args = Vec::new();
    let mut visible_draws = Vec::new();

    for desc in descs.iter().take(desc_count) {
        stats.clusters_tested += 1;

        let Some(inst) = instances.get(desc.instance_index as usize) else {
            stats.clusters_outside_clipmap += 1;
            continue;
        };
        let Some(cluster) = bounds.get(desc.cluster_index as usize) else {
            stats.clusters_outside_clipmap += 1;
            continue;
        };

        let (world_center, world_radius) =
            transform_sphere_world(&inst.model, cluster.bounds_sphere);

        let lu = world_center.dot(light_right);
        let lv = world_center.dot(light_up);

        let raw_min_gx = ((lu - world_radius) * inv_page_size).floor() as i32;
        let raw_max_gx = ((lu + world_radius) * inv_page_size).floor() as i32;
        let raw_min_gy = ((lv - world_radius) * inv_page_size).floor() as i32;
        let raw_max_gy = ((lv + world_radius) * inv_page_size).floor() as i32;

        if grid_dim <= 0
            || raw_max_gx < win_min_x
            || raw_min_gx > win_max_x_incl
            || raw_max_gy < win_min_y
            || raw_min_gy > win_max_y_incl
        {
            stats.clusters_outside_clipmap += 1;
            continue;
        }

        let min_px = (raw_min_gx.max(win_min_x) - win_min_x) as u32;
        let max_px = (raw_max_gx.min(win_max_x_incl) - win_min_x) as u32;
        let min_py = (raw_min_gy.max(win_min_y) - win_min_y) as u32;
        let max_py = (raw_max_gy.min(win_max_y_incl) - win_min_y) as u32;
        let dim_u = grid_dim as u32;

        let mut touches_dirty = false;
        'page_scan: for py in min_py..=max_py {
            let row_base = py * dim_u;
            for px in min_px..=max_px {
                let bit_idx = row_base + px;
                let word_idx = (bit_idx >> 5) as usize;
                let mask = 1u32 << (bit_idx & 31);
                if word_idx < dirty_bitmask.len() && (dirty_bitmask[word_idx] & mask) != 0 {
                    touches_dirty = true;
                    break 'page_scan;
                }
            }
        }

        if !touches_dirty {
            stats.clusters_skipped_clean_cache += 1;
            continue;
        }

        let slot = stats.clusters_emitted_dirty as usize;
        stats.clusters_emitted_dirty += 1;
        if slot < max_emitted {
            let first_instance = if zero_first_instance {
                0
            } else {
                inst.mesh_info[2]
            };
            draw_args.push(GpuDrawIndexedIndirectArgs {
                index_count: cluster.index_count(),
                instance_count: 1,
                first_index: cluster.first_index(),
                base_vertex: desc.base_vertex,
                first_instance,
            });
            visible_draws.push(GpuVisibleClusterDraw {
                instance_index: desc.instance_index,
                cluster_index: desc.cluster_index,
                lod_level: cluster.lod_level(),
                first_index: cluster.first_index(),
                index_count: cluster.index_count(),
                base_vertex: desc.base_vertex,
                draw_flags: desc.draw_flags,
                reserved: 0,
            });
        }
    }

    VsmDirtyCullOutput {
        stats,
        draw_args,
        visible_draws,
    }
}

/// WGSL compute shader for VSM dirty-page-aware shadow cluster culling.
pub const NANITE_VSM_DIRTY_CULL_WGSL: &str = r#"
struct GpuVsmDirtyCullUniforms {
    light_right: vec4<f32>,
    light_up: vec4<f32>,
    window_origin_and_dim: vec4<i32>,
    dispatch_params: vec4<u32>,
};

struct GpuClusterBounds {
    bounds_sphere: vec4<f32>,
    normal_cone: vec4<f32>,
    parent_sphere: vec4<f32>,
    errors_and_draw: vec4<u32>,
};

struct GpuClusterInstance {
    model_c0: vec4<f32>,
    model_c1: vec4<f32>,
    model_c2: vec4<f32>,
    model_c3: vec4<f32>,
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

struct GpuVsmDirtyCullStats {
    clusters_tested: atomic<u32>,
    clusters_skipped_clean_cache: atomic<u32>,
    clusters_emitted_dirty: atomic<u32>,
    clusters_outside_clipmap: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u_cull: GpuVsmDirtyCullUniforms;
@group(0) @binding(1) var<storage, read> dirty_bitmask: array<u32>;
@group(0) @binding(2) var<storage, read> cluster_bounds: array<GpuClusterBounds>;
@group(0) @binding(3) var<storage, read> cluster_instances: array<GpuClusterInstance>;
@group(0) @binding(4) var<storage, read> draw_descs: array<GpuClusterDrawDesc>;
@group(0) @binding(5) var<storage, read_write> out_draw_args: array<GpuDrawIndexedIndirectArgs>;
@group(0) @binding(6) var<storage, read_write> out_visible_draws: array<GpuVisibleClusterDraw>;
@group(0) @binding(7) var<storage, read_write> out_stats: GpuVsmDirtyCullStats;

@compute @workgroup_size(64, 1, 1)
fn cs_cull_vsm_dirty_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let desc_idx = gid.x;
    let desc_count = u_cull.dispatch_params.x;
    if desc_idx >= desc_count {
        return;
    }

    atomicAdd(&out_stats.clusters_tested, 1u);

    let desc = draw_descs[desc_idx];
    if desc.instance_index >= arrayLength(&cluster_instances)
        || desc.cluster_index >= arrayLength(&cluster_bounds)
    {
        atomicAdd(&out_stats.clusters_outside_clipmap, 1u);
        return;
    }

    let inst = cluster_instances[desc.instance_index];
    let cluster = cluster_bounds[desc.cluster_index];

    let c0 = inst.model_c0.xyz;
    let c1 = inst.model_c1.xyz;
    let c2 = inst.model_c2.xyz;
    let c3 = inst.model_c3.xyz;
    let ls = cluster.bounds_sphere;
    let world_center = c0 * ls.x + c1 * ls.y + c2 * ls.z + c3;
    let max_scale = max(length(c0), max(length(c1), length(c2)));
    let world_radius = max(ls.w, 0.0) * max_scale;

    let lu = dot(world_center, u_cull.light_right.xyz);
    let lv = dot(world_center, u_cull.light_up.xyz);
    let inv_page_size = u_cull.light_up.w;

    let raw_min_gx = i32(floor((lu - world_radius) * inv_page_size));
    let raw_max_gx = i32(floor((lu + world_radius) * inv_page_size));
    let raw_min_gy = i32(floor((lv - world_radius) * inv_page_size));
    let raw_max_gy = i32(floor((lv + world_radius) * inv_page_size));

    let win_min_x = u_cull.window_origin_and_dim.x;
    let win_min_y = u_cull.window_origin_and_dim.y;
    let grid_dim = max(u_cull.window_origin_and_dim.z, 0);
    let win_max_x_incl = win_min_x + grid_dim - 1;
    let win_max_y_incl = win_min_y + grid_dim - 1;

    if grid_dim <= 0
        || raw_max_gx < win_min_x
        || raw_min_gx > win_max_x_incl
        || raw_max_gy < win_min_y
        || raw_min_gy > win_max_y_incl
    {
        atomicAdd(&out_stats.clusters_outside_clipmap, 1u);
        return;
    }

    let min_px = u32(max(raw_min_gx, win_min_x) - win_min_x);
    let max_px = u32(min(raw_max_gx, win_max_x_incl) - win_min_x);
    let min_py = u32(max(raw_min_gy, win_min_y) - win_min_y);
    let max_py = u32(min(raw_max_gy, win_max_y_incl) - win_min_y);
    let dim_u = u32(grid_dim);
    let mask_words = u_cull.dispatch_params.z;

    var touches_dirty = false;
    for (var py: u32 = min_py; py <= max_py; py = py + 1u) {
        let row_base = py * dim_u;
        for (var px: u32 = min_px; px <= max_px; px = px + 1u) {
            let bit_idx = row_base + px;
            let word_idx = bit_idx >> 5u;
            let bit_mask = 1u << (bit_idx & 31u);
            if word_idx < mask_words && (dirty_bitmask[word_idx] & bit_mask) != 0u {
                touches_dirty = true;
                break;
            }
        }
        if touches_dirty {
            break;
        }
    }

    if !touches_dirty {
        atomicAdd(&out_stats.clusters_skipped_clean_cache, 1u);
        return;
    }

    let slot = atomicAdd(&out_stats.clusters_emitted_dirty, 1u);
    let max_emitted = u_cull.dispatch_params.y;
    if slot < max_emitted {
        let packed_draw = cluster.errors_and_draw.w;
        let index_count = packed_draw & 0xFFFFu;
        let lod_level = (packed_draw >> 16u) & 0xFFu;
        let first_index = cluster.errors_and_draw.z;
        let zero_first = (u_cull.dispatch_params.w & 1u) != 0u;
        let first_inst = select(inst.mesh_info.z, 0u, zero_first);

        out_draw_args[slot] = GpuDrawIndexedIndirectArgs(
            index_count,
            1u,
            first_index,
            desc.base_vertex,
            first_inst,
        );
        out_visible_draws[slot] = GpuVisibleClusterDraw(
            desc.instance_index,
            desc.cluster_index,
            lod_level,
            first_index,
            index_count,
            desc.base_vertex,
            desc.draw_flags,
            0u,
        );
    }
}
"#;

/// Hardware `wgpu 30` compute pipeline for VSM dirty-page-aware shadow cluster culling.
#[derive(Debug)]
pub struct VsmDirtyShadowClusterCuller {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl VsmDirtyShadowClusterCuller {
    /// Compile `NANITE_VSM_DIRTY_CULL_WGSL` and create the compute pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_vsm_dirty_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_VSM_DIRTY_CULL_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vsm_dirty_cull_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vsm_dirty_cull_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_vsm_dirty_clusters"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_cull_vsm_dirty_clusters"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            pipeline,
        }
    }

    /// Dispatch `cs_cull_vsm_dirty_clusters` directly from a [`VsmPageCacheManager`] clipmap level.
    #[allow(clippy::too_many_arguments)]
    pub fn cull_from_vsm_manager(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        manager: &VsmPageCacheManager,
        level_idx: usize,
        bounds: &[GpuClusterBounds],
        instances: &[GpuClusterInstance],
        descs: &[GpuClusterDrawDesc],
        cull_flags: u32,
    ) -> Result<VsmDirtyCullOutput, VsmSparseSdfError> {
        let level = manager.clipmap_levels.get(level_idx).ok_or_else(|| {
            VsmSparseSdfError::InvalidInput(format!(
                "clipmap level {level_idx} out of range (len = {})",
                manager.clipmap_levels.len()
            ))
        })?;
        let dirty_bitmask = pack_vsm_dirty_bitmask(level);
        let uniforms = GpuVsmDirtyCullUniforms::from_vsm_manager(
            manager,
            level_idx,
            descs.len() as u32,
            descs.len() as u32,
            dirty_bitmask.len() as u32,
            cull_flags,
        )?;
        self.cull_on_gpu(
            device,
            queue,
            &uniforms,
            &dirty_bitmask,
            bounds,
            instances,
            descs,
        )
    }

    /// Execute `cs_cull_vsm_dirty_clusters` on hardware GPU and read back compacted draws + stats.
    #[allow(clippy::too_many_arguments)]
    pub fn cull_on_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &GpuVsmDirtyCullUniforms,
        dirty_bitmask: &[u32],
        bounds: &[GpuClusterBounds],
        instances: &[GpuClusterInstance],
        descs: &[GpuClusterDrawDesc],
    ) -> Result<VsmDirtyCullOutput, VsmSparseSdfError> {
        if descs.is_empty() || uniforms.dispatch_params[0] == 0 {
            return Ok(VsmDirtyCullOutput::default());
        }
        if bounds.is_empty() || instances.is_empty() {
            return Err(VsmSparseSdfError::InvalidInput(
                "bounds and instances buffers must be non-empty".to_string(),
            ));
        }

        let desc_count = (uniforms.dispatch_params[0] as usize).min(descs.len());
        let max_emitted = (uniforms.dispatch_params[1] as usize).max(1);
        let mask_slice: &[u32] = if dirty_bitmask.is_empty() {
            &[0u32]
        } else {
            dirty_bitmask
        };

        let mut patched_uniforms = *uniforms;
        patched_uniforms.dispatch_params[0] = desc_count as u32;
        patched_uniforms.dispatch_params[1] = max_emitted as u32;
        patched_uniforms.dispatch_params[2] = mask_slice.len() as u32;

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vsm_dirty_cull_uniforms"),
            contents: bytemuck::bytes_of(&patched_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mask_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vsm_dirty_bitmask"),
            contents: bytemuck::cast_slice(mask_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bounds_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vsm_cluster_bounds"),
            contents: bytemuck::cast_slice(bounds),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let inst_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vsm_cluster_instances"),
            contents: bytemuck::cast_slice(instances),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let desc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vsm_draw_descs"),
            contents: bytemuck::cast_slice(&descs[..desc_count]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let draw_args_bytes = (max_emitted * size_of::<GpuDrawIndexedIndirectArgs>()) as u64;
        let vis_draws_bytes = (max_emitted * size_of::<GpuVisibleClusterDraw>()) as u64;
        let stats_bytes = size_of::<GpuVsmDirtyCullStats>() as u64;

        let out_draw_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vsm_out_draw_args"),
            size: draw_args_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_vis_draws_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vsm_out_vis_draws"),
            size: vis_draws_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vsm_out_stats"),
            contents: bytemuck::bytes_of(&GpuVsmDirtyCullStats::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let stg_draw_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vsm_stg_draw_args"),
            size: draw_args_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_vis_draws = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vsm_stg_vis_draws"),
            size: vis_draws_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vsm_stg_stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vsm_dirty_cull_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bounds_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: desc_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_draw_args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_vis_draws_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_stats_buf.as_entire_binding(),
                },
            ],
        });

        let workgroups = (desc_count as u32).div_ceil(VSM_DIRTY_CULL_WORKGROUP_SIZE);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vsm_dirty_cull_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vsm_dirty_cull_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_stats_buf, 0, &stg_stats, 0, stats_bytes);
        encoder.copy_buffer_to_buffer(&out_draw_args_buf, 0, &stg_draw_args, 0, draw_args_bytes);
        encoder.copy_buffer_to_buffer(&out_vis_draws_buf, 0, &stg_vis_draws, 0, vis_draws_bytes);
        queue.submit(Some(encoder.finish()));

        let stats_vec: Vec<GpuVsmDirtyCullStats> = readback_pod_buffer(device, &stg_stats)?;
        let stats = stats_vec.first().copied().unwrap_or_default();
        let emitted = (stats.clusters_emitted_dirty as usize).min(max_emitted);

        let mut draw_args: Vec<GpuDrawIndexedIndirectArgs> =
            readback_pod_buffer(device, &stg_draw_args)?;
        draw_args.truncate(emitted);
        let mut visible_draws: Vec<GpuVisibleClusterDraw> =
            readback_pod_buffer(device, &stg_vis_draws)?;
        visible_draws.truncate(emitted);

        Ok(VsmDirtyCullOutput {
            stats,
            draw_args,
            visible_draws,
        })
    }
}

// ============================================================================
// 2. NanoVDB-Inspired Pointerless GPU Sparse SDF Tree
// ============================================================================

/// Quantize a signed distance `d` (meters) into narrow-band `i8` (`[-127, 127]`).
///
/// Uses `floor(scaled + 0.5)` so CPU Rust and WGSL compute shaders produce bit-exact results.
#[inline]
#[must_use]
pub fn quantize_sdf_snorm8(distance_m: f32, narrow_band_m: f32) -> i8 {
    let band = narrow_band_m.max(1e-4);
    let norm = (distance_m / band).clamp(-1.0, 1.0);
    let q = (norm * 127.0 + 0.5).floor() as i32;
    q.clamp(-127, 127) as i8
}

/// Dequantize a narrow-band `i8` back into signed distance in meters.
#[inline]
#[must_use]
pub fn dequantize_sdf_snorm8(q: i8, narrow_band_m: f32) -> f32 {
    ((q as f32) / 127.0) * narrow_band_m
}

/// Unpack a signed `i8` lane (`0..4`) from a packed `u32` word (matching WGSL bit-for-bit).
#[inline]
#[must_use]
const fn unpack_i8_lane(word: u32, lane: u32) -> i8 {
    let byte_u = (word >> (lane * 8)) & 0xFF;
    let signed_i = if byte_u >= 128 {
        (byte_u as i32) - 256
    } else {
        byte_u as i32
    };
    signed_i as i8
}

/// Pack four signed `i8` values into a single `u32` word.
#[inline]
#[must_use]
const fn pack_i8_lanes(q0: i8, q1: i8, q2: i8, q3: i8) -> u32 {
    ((q0 as u8) as u32)
        | (((q1 as u8) as u32) << 8)
        | (((q2 as u8) as u32) << 16)
        | (((q3 as u8) as u32) << 24)
}

/// 16-byte pointerless root tile mapping a 3D brick cell to a leaf brick index or uniform state.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSdfRootTile {
    /// 3D brick coordinate `[bx, by, bz]` in the root grid.
    pub brick_coord: [i32; 3],
    /// Index into [`GpuSparseSdfTree::leaf_bricks`], or [`SPARSE_SDF_EMPTY_TILE`] /
    /// [`SPARSE_SDF_SOLID_TILE`].
    pub brick_index: u32,
}

impl Default for GpuSdfRootTile {
    fn default() -> Self {
        Self {
            brick_coord: [0, 0, 0],
            brick_index: SPARSE_SDF_EMPTY_TILE,
        }
    }
}

/// 608-byte pointerless `8x8x8` narrow-band SDF leaf brick (`align(16)`).
///
/// Combines a NanoVDB-style 512-bit occupancy bitmask (`value_mask: [u32; 16]`) for O(1) HDDA
/// empty-space skipping with 512 quantized `i8` narrow-band signed distances packed into
/// `128` `u32` words (`512 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSdfLeafBrick8 {
    /// `xyz` = world-space origin of voxel `(0, 0, 0)`, `w` = `voxel_size_m`.
    pub brick_origin_and_voxel_size: [f32; 4],
    /// `[bx, by, bz, brick_flags]` matching `destructible_meshlet`'s `[i32; 3]` brick key.
    pub brick_coord_and_flags: [i32; 4],
    /// 512-bit active occupancy mask (`1` = voxel is inside narrow-band or solid, `q < 127`).
    pub value_mask: [u32; SPARSE_SDF_MASK_WORDS],
    /// 512 quantized `i8` narrow-band SDF values packed 4 per `u32`.
    pub sdf_snorm8: [u32; SPARSE_SDF_PACKED_WORDS],
}

impl Default for GpuSdfLeafBrick8 {
    fn default() -> Self {
        Self::new_uniform([0.0; 3], 0.25, [0, 0, 0], 127)
    }
}

impl GpuSdfLeafBrick8 {
    /// Create a leaf brick filled uniformly with quantized value `fill_q` (`127` = air, `-127` = solid).
    #[must_use]
    pub fn new_uniform(
        brick_origin_world: [f32; 3],
        voxel_size_m: f32,
        brick_key: [i32; 3],
        fill_q: i8,
    ) -> Self {
        let clamped_q = fill_q.clamp(-127, 127);
        let packed_word = pack_i8_lanes(clamped_q, clamped_q, clamped_q, clamped_q);
        let mask_word = if clamped_q < 127 { u32::MAX } else { 0u32 };
        Self {
            brick_origin_and_voxel_size: [
                brick_origin_world[0],
                brick_origin_world[1],
                brick_origin_world[2],
                voxel_size_m.max(1e-4),
            ],
            brick_coord_and_flags: [brick_key[0], brick_key[1], brick_key[2], 0],
            value_mask: [mask_word; SPARSE_SDF_MASK_WORDS],
            sdf_snorm8: [packed_word; SPARSE_SDF_PACKED_WORDS],
        }
    }

    /// World-space minimum corner of voxel `(0, 0, 0)`.
    #[inline]
    #[must_use]
    pub const fn brick_origin_world(&self) -> [f32; 3] {
        [
            self.brick_origin_and_voxel_size[0],
            self.brick_origin_and_voxel_size[1],
            self.brick_origin_and_voxel_size[2],
        ]
    }

    /// Edge length of a single voxel in meters.
    #[inline]
    #[must_use]
    pub const fn voxel_size_m(&self) -> f32 {
        self.brick_origin_and_voxel_size[3]
    }

    /// 3D brick coordinate key compatible with [`crate::destructible_meshlet::brick_mesh_id`].
    #[inline]
    #[must_use]
    pub const fn brick_key(&self) -> [i32; 3] {
        [
            self.brick_coord_and_flags[0],
            self.brick_coord_and_flags[1],
            self.brick_coord_and_flags[2],
        ]
    }

    /// Linear voxel index (`0..512`) for local coordinates `(x, y, z)` in `0..8`.
    #[inline]
    #[must_use]
    pub const fn voxel_index(x: u32, y: u32, z: u32) -> usize {
        ((z * 64) + (y * 8) + x) as usize
    }

    /// Read the quantized `i8` SDF value at local voxel `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn get_voxel_i8(&self, x: u32, y: u32, z: u32) -> i8 {
        let idx = Self::voxel_index(x, y, z);
        let word = self.sdf_snorm8[idx >> 2];
        unpack_i8_lane(word, (idx & 3) as u32)
    }

    /// Write a quantized `i8` SDF value at local voxel `(x, y, z)` and update `value_mask`.
    #[inline]
    pub fn set_voxel_i8(&mut self, x: u32, y: u32, z: u32, q: i8) {
        let clamped_q = q.clamp(-127, 127);
        let idx = Self::voxel_index(x, y, z);
        let word_idx = idx >> 2;
        let shift = ((idx & 3) * 8) as u32;
        let clear_mask = !(0xFFu32 << shift);
        self.sdf_snorm8[word_idx] =
            (self.sdf_snorm8[word_idx] & clear_mask) | (((clamped_q as u8) as u32) << shift);

        let mask_word = idx >> 5;
        let bit = 1u32 << (idx & 31);
        if clamped_q < 127 {
            self.value_mask[mask_word] |= bit;
        } else {
            self.value_mask[mask_word] &= !bit;
        }
    }

    /// True if voxel `(x, y, z)` has its active occupancy bit set in `value_mask`.
    #[inline]
    #[must_use]
    pub const fn is_voxel_active(&self, x: u32, y: u32, z: u32) -> bool {
        let idx = Self::voxel_index(x, y, z);
        (self.value_mask[idx >> 5] & (1u32 << (idx & 31))) != 0
    }

    /// Total number of active (non-empty-air) voxels in this brick (`0..=512`).
    #[inline]
    #[must_use]
    pub fn active_voxel_count(&self) -> u32 {
        self.value_mask.iter().map(|w| w.count_ones()).sum()
    }

    /// True if all 512 occupancy bits are zero (brick is 100% empty air, O(1) skippable).
    #[inline]
    #[must_use]
    pub fn is_completely_empty(&self) -> bool {
        self.value_mask.iter().all(|&w| w == 0)
    }
}

/// 2-level pointerless NanoVDB-inspired GPU sparse SDF tree (`Root Tile Grid -> 8x8x8 Leaf Bricks`).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSparseSdfTree {
    /// World-space minimum corner of root tile `(0, 0, 0)`.
    pub root_origin_world: [f32; 3],
    /// Root tile grid dimensions `[nx, ny, nz]` in bricks.
    pub root_dims: [u32; 3],
    /// Edge length of a single voxel in meters.
    pub voxel_size_m: f32,
    /// Half-width of the quantized narrow band in meters (`[-narrow_band_m, +narrow_band_m]`).
    pub narrow_band_m: f32,
    /// Flat pointerless root tile table (`nx * ny * nz` entries).
    pub root_tiles: Vec<GpuSdfRootTile>,
    /// Contiguous GPU-uploadable array of allocated `8x8x8` leaf bricks.
    pub leaf_bricks: Vec<GpuSdfLeafBrick8>,
    /// Per-brick dirty flags (`1` = modified and pending remeshing in `DestructibleWorldMutator`).
    pub dirty_brick_flags: Vec<u32>,
}

impl GpuSparseSdfTree {
    /// Create an empty pointerless sparse SDF tree with all root tiles initialized to
    /// [`SPARSE_SDF_EMPTY_TILE`].
    #[must_use]
    pub fn new(
        root_origin_world: [f32; 3],
        root_dims: [u32; 3],
        voxel_size_m: f32,
        narrow_band_m: f32,
    ) -> Self {
        let dims = [
            root_dims[0].max(1),
            root_dims[1].max(1),
            root_dims[2].max(1),
        ];
        let total = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        let mut root_tiles = Vec::with_capacity(total);
        for bz in 0..dims[2] {
            for by in 0..dims[1] {
                for bx in 0..dims[0] {
                    root_tiles.push(GpuSdfRootTile {
                        brick_coord: [bx as i32, by as i32, bz as i32],
                        brick_index: SPARSE_SDF_EMPTY_TILE,
                    });
                }
            }
        }
        Self {
            root_origin_world,
            root_dims: dims,
            voxel_size_m: voxel_size_m.max(1e-4),
            narrow_band_m: narrow_band_m.max(1e-3),
            root_tiles,
            leaf_bricks: Vec::new(),
            dirty_brick_flags: Vec::new(),
        }
    }

    /// World-space edge length of one `8x8x8` brick in meters.
    #[inline]
    #[must_use]
    pub fn brick_world_size(&self) -> f32 {
        self.voxel_size_m * (SPARSE_SDF_BRICK_DIM as f32)
    }

    /// Flat index into `self.root_tiles` for root brick coordinate `(bx, by, bz)`.
    #[inline]
    #[must_use]
    pub fn root_tile_index(&self, bx: u32, by: u32, bz: u32) -> Option<usize> {
        if bx >= self.root_dims[0] || by >= self.root_dims[1] || bz >= self.root_dims[2] {
            return None;
        }
        Some(((bz * self.root_dims[1] + by) * self.root_dims[0] + bx) as usize)
    }

    /// World-space origin of brick `(bx, by, bz)`.
    #[inline]
    #[must_use]
    pub fn brick_origin_world(&self, bx: u32, by: u32, bz: u32) -> [f32; 3] {
        let bs = self.brick_world_size();
        [
            self.root_origin_world[0] + (bx as f32) * bs,
            self.root_origin_world[1] + (by as f32) * bs,
            self.root_origin_world[2] + (bz as f32) * bs,
        ]
    }

    /// Allocate (or return existing) leaf brick at root coordinate `(bx, by, bz)`.
    pub fn allocate_brick(&mut self, bx: u32, by: u32, bz: u32, initial_sdf_m: f32) -> Option<u32> {
        let tile_idx = self.root_tile_index(bx, by, bz)?;
        let existing = self.root_tiles[tile_idx].brick_index;
        if existing < self.leaf_bricks.len() as u32 {
            return Some(existing);
        }
        let brick_idx = self.leaf_bricks.len() as u32;
        let q = quantize_sdf_snorm8(initial_sdf_m, self.narrow_band_m);
        let origin = self.brick_origin_world(bx, by, bz);
        self.leaf_bricks.push(GpuSdfLeafBrick8::new_uniform(
            origin,
            self.voxel_size_m,
            [bx as i32, by as i32, bz as i32],
            q,
        ));
        self.dirty_brick_flags.push(0);
        self.root_tiles[tile_idx].brick_index = brick_idx;
        Some(brick_idx)
    }

    /// Populate the sparse tree from an analytical world-space SDF `eval_sdf(pos) -> f32`.
    ///
    /// Uniform empty-air bricks stay [`SPARSE_SDF_EMPTY_TILE`] (0 leaf bytes) and uniform deep-solid
    /// bricks stay [`SPARSE_SDF_SOLID_TILE`] (0 leaf bytes); only narrow-band / mixed bricks
    /// allocate a [`GpuSdfLeafBrick8`]. Returns the number of allocated leaf bricks.
    pub fn populate_from_analytical_sdf<F>(&mut self, eval_sdf: F) -> usize
    where
        F: Fn(Vec3) -> f32,
    {
        let [nx, ny, nz] = self.root_dims;
        let vs = self.voxel_size_m;
        let band = self.narrow_band_m;

        for bz in 0..nz {
            for by in 0..ny {
                for bx in 0..nx {
                    let origin = self.brick_origin_world(bx, by, bz);
                    let mut all_air = true;
                    let mut all_solid = true;
                    let mut samples = [0i8; SPARSE_SDF_BRICK_VOXELS];

                    for vz in 0..SPARSE_SDF_BRICK_DIM {
                        let wz = origin[2] + (vz as f32 + 0.5) * vs;
                        for vy in 0..SPARSE_SDF_BRICK_DIM {
                            let wy = origin[1] + (vy as f32 + 0.5) * vs;
                            for vx in 0..SPARSE_SDF_BRICK_DIM {
                                let wx = origin[0] + (vx as f32 + 0.5) * vs;
                                let d = eval_sdf(Vec3::new(wx, wy, wz));
                                let q = quantize_sdf_snorm8(d, band);
                                let idx = GpuSdfLeafBrick8::voxel_index(vx, vy, vz);
                                samples[idx] = q;
                                if q < 127 {
                                    all_air = false;
                                }
                                if q > -127 {
                                    all_solid = false;
                                }
                            }
                        }
                    }

                    let Some(tile_idx) = self.root_tile_index(bx, by, bz) else {
                        continue;
                    };
                    if all_air {
                        self.root_tiles[tile_idx].brick_index = SPARSE_SDF_EMPTY_TILE;
                    } else if all_solid {
                        self.root_tiles[tile_idx].brick_index = SPARSE_SDF_SOLID_TILE;
                    } else {
                        let brick_idx = self.leaf_bricks.len() as u32;
                        let mut brick = GpuSdfLeafBrick8::new_uniform(
                            origin,
                            vs,
                            [bx as i32, by as i32, bz as i32],
                            127,
                        );
                        for vz in 0..SPARSE_SDF_BRICK_DIM {
                            for vy in 0..SPARSE_SDF_BRICK_DIM {
                                for vx in 0..SPARSE_SDF_BRICK_DIM {
                                    let idx = GpuSdfLeafBrick8::voxel_index(vx, vy, vz);
                                    brick.set_voxel_i8(vx, vy, vz, samples[idx]);
                                }
                            }
                        }
                        self.leaf_bricks.push(brick);
                        self.dirty_brick_flags.push(0);
                        self.root_tiles[tile_idx].brick_index = brick_idx;
                    }
                }
            }
        }
        self.leaf_bricks.len()
    }

    /// O(1) pointerless SDF lookup at `world_pos` (returns `+narrow_band_m` outside grid).
    #[must_use]
    pub fn sample_sdf_world(&self, world_pos: Vec3) -> f32 {
        let rel = world_pos - Vec3::from_array(self.root_origin_world);
        let bs = self.brick_world_size();
        let bx = (rel.x / bs).floor() as i32;
        let by = (rel.y / bs).floor() as i32;
        let bz = (rel.z / bs).floor() as i32;
        if bx < 0 || by < 0 || bz < 0 {
            return self.narrow_band_m;
        }
        let Some(tile_idx) = self.root_tile_index(bx as u32, by as u32, bz as u32) else {
            return self.narrow_band_m;
        };
        let bidx = self.root_tiles[tile_idx].brick_index;
        if bidx == SPARSE_SDF_EMPTY_TILE {
            return self.narrow_band_m;
        }
        if bidx == SPARSE_SDF_SOLID_TILE {
            return -self.narrow_band_m;
        }
        let Some(brick) = self.leaf_bricks.get(bidx as usize) else {
            return self.narrow_band_m;
        };
        let local = (world_pos - Vec3::from_array(brick.brick_origin_world())) / self.voxel_size_m;
        let vx = (local.x.floor() as i32).clamp(0, 7) as u32;
        let vy = (local.y.floor() as i32).clamp(0, 7) as u32;
        let vz = (local.z.floor() as i32).clamp(0, 7) as u32;
        dequantize_sdf_snorm8(brick.get_voxel_i8(vx, vy, vz), self.narrow_band_m)
    }

    /// Hierarchical DDA (HDDA) raymarch with O(1) empty-tile and empty-brick skipping.
    ///
    /// Returns `(hit_distance_m, root_tiles_skipped)` if the ray strikes `sdf <= 0.0` before
    /// `max_dist`.
    #[must_use]
    pub fn hdda_raymarch_hit(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, u32)> {
        let d = dir.normalize_or_zero();
        if d.length_squared() < 0.5 || max_dist <= 0.0 {
            return None;
        }
        let grid_min = Vec3::from_array(self.root_origin_world);
        let bs = self.brick_world_size();
        let grid_max = grid_min
            + Vec3::new(
                self.root_dims[0] as f32 * bs,
                self.root_dims[1] as f32 * bs,
                self.root_dims[2] as f32 * bs,
            );

        // Ray-AABB clip against the sparse root grid.
        let mut t_enter = 0.0f32;
        let mut t_exit = max_dist;
        for axis in 0..3 {
            let o = origin[axis];
            let v = d[axis];
            if v.abs() < 1e-8 {
                if o < grid_min[axis] || o > grid_max[axis] {
                    return None;
                }
            } else {
                let inv = 1.0 / v;
                let mut t0 = (grid_min[axis] - o) * inv;
                let mut t1 = (grid_max[axis] - o) * inv;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                t_enter = t_enter.max(t0);
                t_exit = t_exit.min(t1);
                if t_enter > t_exit {
                    return None;
                }
            }
        }

        let mut t = t_enter;
        let mut tiles_skipped = 0u32;
        let max_steps = 512u32;
        for _ in 0..max_steps {
            if t > t_exit {
                break;
            }
            let p = origin + d * t;
            let rel = p - grid_min;
            let bx = (rel.x / bs).floor() as i32;
            let by = (rel.y / bs).floor() as i32;
            let bz = (rel.z / bs).floor() as i32;
            if bx < 0
                || by < 0
                || bz < 0
                || bx >= self.root_dims[0] as i32
                || by >= self.root_dims[1] as i32
                || bz >= self.root_dims[2] as i32
            {
                t += self.voxel_size_m;
                continue;
            }
            let tile_idx = self.root_tile_index(bx as u32, by as u32, bz as u32)?;
            let bidx = self.root_tiles[tile_idx].brick_index;

            let is_empty_tile = bidx == SPARSE_SDF_EMPTY_TILE
                || (bidx < self.leaf_bricks.len() as u32
                    && self.leaf_bricks[bidx as usize].is_completely_empty());

            if is_empty_tile {
                // O(1) HDDA leap directly to the exit face of this empty 8^3 brick!
                tiles_skipped += 1;
                let bmin = grid_min + Vec3::new(bx as f32 * bs, by as f32 * bs, bz as f32 * bs);
                let bmax = bmin + Vec3::splat(bs);
                let mut t_next_face = f32::MAX;
                for axis in 0..3 {
                    if d[axis] > 1e-8 {
                        t_next_face = t_next_face.min((bmax[axis] - origin[axis]) / d[axis]);
                    } else if d[axis] < -1e-8 {
                        t_next_face = t_next_face.min((bmin[axis] - origin[axis]) / d[axis]);
                    }
                }
                t = t_next_face.max(t + self.voxel_size_m * 0.5) + 1e-4;
                continue;
            }

            if bidx == SPARSE_SDF_SOLID_TILE {
                return Some((t, tiles_skipped));
            }

            let sdf = self.sample_sdf_world(p);
            if sdf <= 0.0 {
                return Some((t, tiles_skipped));
            }
            t += sdf.max(self.voxel_size_m * 0.5);
        }
        None
    }

    /// Return the `[i32; 3]` brick keys for all leaf bricks currently flagged dirty
    /// (ready to hand off to [`crate::destructible_meshlet::DestructibleWorldMutator`]).
    #[must_use]
    pub fn dirty_brick_keys(&self) -> Vec<[i32; 3]> {
        self.leaf_bricks
            .iter()
            .zip(self.dirty_brick_flags.iter())
            .filter_map(|(brick, &flag)| {
                if flag != 0 {
                    Some(brick.brick_key())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Reset all per-brick dirty flags to `0` after incremental remeshing completes.
    pub fn clear_dirty_flags(&mut self) {
        self.dirty_brick_flags.fill(0);
    }

    /// Total GPU storage footprint in bytes (root tiles + allocated leaf bricks).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.root_tiles.len() * size_of::<GpuSdfRootTile>()
            + self.leaf_bricks.len() * size_of::<GpuSdfLeafBrick8>()
    }

    /// Equivalent uncompressed dense `f32` grid footprint in bytes for compression telemetry.
    #[must_use]
    pub fn dense_f32_equivalent_bytes(&self) -> usize {
        self.root_tiles.len() * SPARSE_SDF_BRICK_VOXELS * size_of::<f32>()
    }
}

/// Supported real-time GPU CSG carving primitives for `cs_sparse_sdf_carve`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseSdfCarveKind {
    /// Carve a spherical crater out of solid geometry: `max(old_sdf, -sphere_sdf)`.
    SubtractSphere = 0,
    /// Union a solid sphere into the volume: `min(old_sdf, sphere_sdf)`.
    UnionSphere = 1,
    /// Carve an axis-aligned box out of solid geometry: `max(old_sdf, -box_sdf)`.
    SubtractBox = 2,
}

/// 64-byte uniform buffer for `cs_sparse_sdf_carve` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSparseSdfCarveUniforms {
    /// `xyz` = primitive world-space center, `w` = sphere radius in meters.
    pub center_and_radius: [f32; 4],
    /// `xyz` = box half-extents in meters (for `SubtractBox`), `w` = `narrow_band_m`.
    pub box_half_extents_and_band: [f32; 4],
    /// `xyz` = tree `root_origin_world`, `w` = `voxel_size_m`.
    pub grid_origin_and_voxel: [f32; 4],
    /// `[brick_count, op_kind, _pad0, _pad1]`.
    pub carve_params: [u32; 4],
}

impl GpuSparseSdfCarveUniforms {
    /// Construct uniforms for a sphere subtract/union carve against `tree`.
    #[must_use]
    pub fn sphere(
        tree: &GpuSparseSdfTree,
        kind: SparseSdfCarveKind,
        center_world: [f32; 3],
        radius_m: f32,
    ) -> Self {
        Self {
            center_and_radius: [
                center_world[0],
                center_world[1],
                center_world[2],
                radius_m.max(0.0),
            ],
            box_half_extents_and_band: [
                radius_m.max(0.0),
                radius_m.max(0.0),
                radius_m.max(0.0),
                tree.narrow_band_m,
            ],
            grid_origin_and_voxel: [
                tree.root_origin_world[0],
                tree.root_origin_world[1],
                tree.root_origin_world[2],
                tree.voxel_size_m,
            ],
            carve_params: [tree.leaf_bricks.len() as u32, kind as u32, 0, 0],
        }
    }

    /// Construct uniforms for a box subtraction carve against `tree`.
    #[must_use]
    pub fn subtract_box(
        tree: &GpuSparseSdfTree,
        center_world: [f32; 3],
        half_extents_m: [f32; 3],
    ) -> Self {
        Self {
            center_and_radius: [center_world[0], center_world[1], center_world[2], 0.0],
            box_half_extents_and_band: [
                half_extents_m[0].max(0.0),
                half_extents_m[1].max(0.0),
                half_extents_m[2].max(0.0),
                tree.narrow_band_m,
            ],
            grid_origin_and_voxel: [
                tree.root_origin_world[0],
                tree.root_origin_world[1],
                tree.root_origin_world[2],
                tree.voxel_size_m,
            ],
            carve_params: [
                tree.leaf_bricks.len() as u32,
                SparseSdfCarveKind::SubtractBox as u32,
                0,
                0,
            ],
        }
    }
}

/// 16-byte atomic telemetry counters emitted by `cs_sparse_sdf_carve` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSparseSdfCarveStats {
    /// Total allocated leaf bricks dispatched.
    pub bricks_tested: u32,
    /// Bricks skipped in O(1) via conservative AABB rejection.
    pub bricks_skipped_aabb: u32,
    /// Bricks whose quantized SDF changed and were flagged dirty.
    pub bricks_dirtied: u32,
    /// Total individual voxels whose quantized `i8` SDF changed.
    pub voxels_modified: u32,
}

/// Evaluate the primitive SDF and conservative half-extent AABB for `uniforms`.
#[inline]
fn eval_carve_primitive_cpu(uniforms: &GpuSparseSdfCarveUniforms, world_pos: Vec3) -> f32 {
    let center = Vec3::new(
        uniforms.center_and_radius[0],
        uniforms.center_and_radius[1],
        uniforms.center_and_radius[2],
    );
    let op_kind = uniforms.carve_params[1];
    if op_kind == SparseSdfCarveKind::SubtractBox as u32 {
        let he = Vec3::new(
            uniforms.box_half_extents_and_band[0],
            uniforms.box_half_extents_and_band[1],
            uniforms.box_half_extents_and_band[2],
        );
        let q = (world_pos - center).abs() - he;
        q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
    } else {
        (world_pos - center).length() - uniforms.center_and_radius[3]
    }
}

/// Deterministic CPU reference implementation mirroring `cs_sparse_sdf_carve` bit-for-bit.
pub fn carve_sparse_sdf_cpu(
    tree: &mut GpuSparseSdfTree,
    uniforms: &GpuSparseSdfCarveUniforms,
) -> GpuSparseSdfCarveStats {
    let brick_count = (uniforms.carve_params[0] as usize).min(tree.leaf_bricks.len());
    let op_kind = uniforms.carve_params[1];
    let band = uniforms.box_half_extents_and_band[3].max(1e-4);

    let center = Vec3::new(
        uniforms.center_and_radius[0],
        uniforms.center_and_radius[1],
        uniforms.center_and_radius[2],
    );
    let prim_half_extents = if op_kind == SparseSdfCarveKind::SubtractBox as u32 {
        Vec3::new(
            uniforms.box_half_extents_and_band[0],
            uniforms.box_half_extents_and_band[1],
            uniforms.box_half_extents_and_band[2],
        )
    } else {
        Vec3::splat(uniforms.center_and_radius[3])
    };
    let prim_min = center - prim_half_extents - Vec3::splat(band);
    let prim_max = center + prim_half_extents + Vec3::splat(band);

    if tree.dirty_brick_flags.len() < tree.leaf_bricks.len() {
        tree.dirty_brick_flags.resize(tree.leaf_bricks.len(), 0);
    }

    let mut stats = GpuSparseSdfCarveStats::default();
    for brick_idx in 0..brick_count {
        stats.bricks_tested += 1;
        let brick = &mut tree.leaf_bricks[brick_idx];
        let origin = Vec3::from_array(brick.brick_origin_world());
        let vs = brick.voxel_size_m();
        let bmax = origin + Vec3::splat(vs * (SPARSE_SDF_BRICK_DIM as f32));

        if bmax.x < prim_min.x
            || origin.x > prim_max.x
            || bmax.y < prim_min.y
            || origin.y > prim_max.y
            || bmax.z < prim_min.z
            || origin.z > prim_max.z
        {
            stats.bricks_skipped_aabb += 1;
            continue;
        }

        let mut brick_dirty = false;
        let mut new_mask = [0u32; SPARSE_SDF_MASK_WORDS];

        for word_idx in 0..SPARSE_SDF_PACKED_WORDS {
            let old_word = brick.sdf_snorm8[word_idx];
            let mut qs = [0i8; 4];
            for lane in 0..4u32 {
                let voxel_idx = (word_idx as u32) * 4 + lane;
                let vx = voxel_idx & 7;
                let vy = (voxel_idx >> 3) & 7;
                let vz = voxel_idx >> 6;

                let old_q = unpack_i8_lane(old_word, lane);
                let old_d = dequantize_sdf_snorm8(old_q, band);

                let world_pos = Vec3::new(
                    origin.x + (vx as f32 + 0.5) * vs,
                    origin.y + (vy as f32 + 0.5) * vs,
                    origin.z + (vz as f32 + 0.5) * vs,
                );
                let prim_d = eval_carve_primitive_cpu(uniforms, world_pos);
                let new_d = if op_kind == SparseSdfCarveKind::UnionSphere as u32 {
                    old_d.min(prim_d)
                } else {
                    old_d.max(-prim_d)
                };

                let new_q = quantize_sdf_snorm8(new_d, band);
                qs[lane as usize] = new_q;
                if new_q != old_q {
                    brick_dirty = true;
                    stats.voxels_modified += 1;
                }
                if new_q < 127 {
                    new_mask[(voxel_idx >> 5) as usize] |= 1u32 << (voxel_idx & 31);
                }
            }
            brick.sdf_snorm8[word_idx] = pack_i8_lanes(qs[0], qs[1], qs[2], qs[3]);
        }

        brick.value_mask = new_mask;
        if brick_dirty {
            tree.dirty_brick_flags[brick_idx] = 1;
            stats.bricks_dirtied += 1;
        }
    }

    stats
}

/// WGSL compute shader for real-time pointerless sparse SDF CSG carving (`cs_sparse_sdf_carve`).
///
/// Dispatches 1 workgroup of 64 threads per allocated `8x8x8` leaf brick; each thread owns 2
/// exclusive `u32` words (8 contiguous voxels) of `sdf_snorm8` for race-free in-place updates
/// and merges its 8-bit occupancy mask into workgroup shared atomics before committing
/// `value_mask` and `dirty_brick_flags`.
pub const NANITE_SPARSE_SDF_WGSL: &str = r#"
struct GpuSparseSdfCarveUniforms {
    center_and_radius: vec4<f32>,
    box_half_extents_and_band: vec4<f32>,
    grid_origin_and_voxel: vec4<f32>,
    carve_params: vec4<u32>,
};

struct GpuSdfLeafBrick8 {
    brick_origin_and_voxel_size: vec4<f32>,
    brick_coord_and_flags: vec4<i32>,
    value_mask: array<u32, 16>,
    sdf_snorm8: array<u32, 128>,
};

struct GpuSparseSdfCarveStats {
    bricks_tested: atomic<u32>,
    bricks_skipped_aabb: atomic<u32>,
    bricks_dirtied: atomic<u32>,
    voxels_modified: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u_carve: GpuSparseSdfCarveUniforms;
@group(0) @binding(1) var<storage, read_write> leaf_bricks: array<GpuSdfLeafBrick8>;
@group(0) @binding(2) var<storage, read_write> dirty_brick_flags: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> out_carve_stats: GpuSparseSdfCarveStats;

var<workgroup> wg_mask_words: array<atomic<u32>, 16>;
var<workgroup> wg_brick_dirty: atomic<u32>;

fn unpack_i8_lane(word: u32, lane: u32) -> i32 {
    let byte_u = (word >> (lane * 8u)) & 0xFFu;
    return select(i32(byte_u), i32(byte_u) - 256, byte_u >= 128u);
}

fn quantize_snorm8(distance_m: f32, band_m: f32) -> i32 {
    let norm = clamp(distance_m / band_m, -1.0, 1.0);
    let q = i32(floor(norm * 127.0 + 0.5));
    return clamp(q, -127, 127);
}

fn eval_carve_primitive(world_pos: vec3<f32>) -> f32 {
    let center = u_carve.center_and_radius.xyz;
    let op_kind = u_carve.carve_params.y;
    if op_kind == 2u {
        let he = u_carve.box_half_extents_and_band.xyz;
        let q = abs(world_pos - center) - he;
        return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    }
    return length(world_pos - center) - u_carve.center_and_radius.w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_sparse_sdf_carve(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let brick_idx = wid.x;
    let brick_count = u_carve.carve_params.x;
    if brick_idx >= brick_count {
        return;
    }

    if lid == 0u {
        atomicAdd(&out_carve_stats.bricks_tested, 1u);
    }

    let origin_and_vs = leaf_bricks[brick_idx].brick_origin_and_voxel_size;
    let origin = origin_and_vs.xyz;
    let vs = origin_and_vs.w;
    let bmax = origin + vec3<f32>(vs * 8.0);

    let band = max(u_carve.box_half_extents_and_band.w, 1e-4);
    let op_kind = u_carve.carve_params.y;
    let center = u_carve.center_and_radius.xyz;
    let prim_he = select(
        vec3<f32>(u_carve.center_and_radius.w),
        u_carve.box_half_extents_and_band.xyz,
        op_kind == 2u,
    );
    let prim_min = center - prim_he - vec3<f32>(band);
    let prim_max = center + prim_he + vec3<f32>(band);

    // Uniform workgroup-level conservative AABB skip.
    let disjoint = bmax.x < prim_min.x
        || origin.x > prim_max.x
        || bmax.y < prim_min.y
        || origin.y > prim_max.y
        || bmax.z < prim_min.z
        || origin.z > prim_max.z;
    if disjoint {
        if lid == 0u {
            atomicAdd(&out_carve_stats.bricks_skipped_aabb, 1u);
        }
        return;
    }

    if lid < 16u {
        atomicStore(&wg_mask_words[lid], 0u);
    }
    if lid == 0u {
        atomicStore(&wg_brick_dirty, 0u);
    }
    workgroupBarrier();

    var local_bits: u32 = 0u;
    var local_modified: u32 = 0u;

    // Thread `lid` owns 2 exclusive u32 words = 8 contiguous voxels (`lid * 8 .. lid * 8 + 8`).
    for (var w_off: u32 = 0u; w_off < 2u; w_off = w_off + 1u) {
        let word_idx = lid * 2u + w_off;
        let old_word = leaf_bricks[brick_idx].sdf_snorm8[word_idx];
        var packed_word: u32 = 0u;

        for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
            let voxel_idx = word_idx * 4u + lane;
            let vx = voxel_idx & 7u;
            let vy = (voxel_idx >> 3u) & 7u;
            let vz = voxel_idx >> 6u;

            let old_q = unpack_i8_lane(old_word, lane);
            let old_d = (f32(old_q) / 127.0) * band;

            let world_pos = vec3<f32>(
                origin.x + (f32(vx) + 0.5) * vs,
                origin.y + (f32(vy) + 0.5) * vs,
                origin.z + (f32(vz) + 0.5) * vs,
            );
            let prim_d = eval_carve_primitive(world_pos);
            let new_d = select(max(old_d, -prim_d), min(old_d, prim_d), op_kind == 1u);
            let new_q = quantize_snorm8(new_d, band);

            if new_q != old_q {
                local_modified = local_modified + 1u;
            }
            if new_q < 127 {
                let local_bit = w_off * 4u + lane;
                local_bits = local_bits | (1u << local_bit);
            }
            packed_word = packed_word | ((u32(new_q) & 0xFFu) << (lane * 8u));
        }

        leaf_bricks[brick_idx].sdf_snorm8[word_idx] = packed_word;
    }

    let mask_word_idx = lid >> 2u;
    let byte_shift = (lid & 3u) * 8u;
    if local_bits != 0u {
        atomicOr(&wg_mask_words[mask_word_idx], local_bits << byte_shift);
    }
    if local_modified > 0u {
        atomicStore(&wg_brick_dirty, 1u);
        atomicAdd(&out_carve_stats.voxels_modified, local_modified);
    }

    workgroupBarrier();

    if lid < 16u {
        leaf_bricks[brick_idx].value_mask[lid] = atomicLoad(&wg_mask_words[lid]);
    }
    if lid == 0u && atomicLoad(&wg_brick_dirty) != 0u {
        atomicStore(&dirty_brick_flags[brick_idx], 1u);
        atomicAdd(&out_carve_stats.bricks_dirtied, 1u);
    }
}
"#;

/// Hardware `wgpu 30` compute pipeline for real-time pointerless sparse SDF CSG carving.
#[derive(Debug)]
pub struct SparseSdfCarverGpu {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl SparseSdfCarverGpu {
    /// Compile `NANITE_SPARSE_SDF_WGSL` and create the `cs_sparse_sdf_carve` compute pipeline.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_sparse_sdf_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_SPARSE_SDF_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sparse_sdf_carve_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sparse_sdf_carve_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_sparse_sdf_carve"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_sparse_sdf_carve"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            pipeline,
        }
    }

    /// Dispatch `cs_sparse_sdf_carve` on GPU, mutating `tree.leaf_bricks` and
    /// `tree.dirty_brick_flags` in-place via readback and returning atomic carve stats.
    pub fn carve_on_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tree: &mut GpuSparseSdfTree,
        uniforms: &GpuSparseSdfCarveUniforms,
    ) -> Result<GpuSparseSdfCarveStats, VsmSparseSdfError> {
        let brick_count = (uniforms.carve_params[0] as usize).min(tree.leaf_bricks.len());
        if brick_count == 0 {
            return Ok(GpuSparseSdfCarveStats::default());
        }
        if tree.dirty_brick_flags.len() < tree.leaf_bricks.len() {
            tree.dirty_brick_flags.resize(tree.leaf_bricks.len(), 0);
        }

        let mut patched_uniforms = *uniforms;
        patched_uniforms.carve_params[0] = brick_count as u32;

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sparse_sdf_carve_uniforms"),
            contents: bytemuck::bytes_of(&patched_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bricks_bytes = (brick_count * size_of::<GpuSdfLeafBrick8>()) as u64;
        let flags_bytes = (brick_count * size_of::<u32>()) as u64;
        let stats_bytes = size_of::<GpuSparseSdfCarveStats>() as u64;

        let bricks_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sparse_sdf_leaf_bricks"),
            contents: bytemuck::cast_slice(&tree.leaf_bricks[..brick_count]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let flags_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sparse_sdf_dirty_flags"),
            contents: bytemuck::cast_slice(&tree.dirty_brick_flags[..brick_count]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sparse_sdf_carve_stats"),
            contents: bytemuck::bytes_of(&GpuSparseSdfCarveStats::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let stg_bricks = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse_sdf_stg_bricks"),
            size: bricks_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_flags = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse_sdf_stg_flags"),
            size: flags_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse_sdf_stg_stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sparse_sdf_carve_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sparse_sdf_carve_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sparse_sdf_carve_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(brick_count as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&bricks_buf, 0, &stg_bricks, 0, bricks_bytes);
        encoder.copy_buffer_to_buffer(&flags_buf, 0, &stg_flags, 0, flags_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &stg_stats, 0, stats_bytes);
        queue.submit(Some(encoder.finish()));

        let out_bricks: Vec<GpuSdfLeafBrick8> = readback_pod_buffer(device, &stg_bricks)?;
        let out_flags: Vec<u32> = readback_pod_buffer(device, &stg_flags)?;
        let out_stats: Vec<GpuSparseSdfCarveStats> = readback_pod_buffer(device, &stg_stats)?;

        tree.leaf_bricks[..brick_count].copy_from_slice(&out_bricks[..brick_count]);
        tree.dirty_brick_flags[..brick_count].copy_from_slice(&out_flags[..brick_count]);

        Ok(out_stats.first().copied().unwrap_or_default())
    }
}

// ============================================================================
// Internal `wgpu 30` Helpers
// ============================================================================

#[inline]
const fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn readback_pod_buffer<T: Pod>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
) -> Result<Vec<T>, VsmSparseSdfError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let map_res = rx
        .recv()
        .map_err(|e| VsmSparseSdfError::Execution(format!("staging channel recv failed: {e}")))?;
    map_res.map_err(|e| VsmSparseSdfError::Execution(format!("staging map failed: {e:?}")))?;

    let data = slice.get_mapped_range().map_err(|e| {
        VsmSparseSdfError::Execution(format!("staging get_mapped_range failed: {e:?}"))
    })?;
    let typed: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    Ok(typed)
}

// ============================================================================
// Unit & Live Apple Metal Hardware GPU Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};
    use std::time::Instant;

    use bevy_math::Mat4;

    use super::*;
    use crate::destructible_meshlet::brick_mesh_id;
    use crate::nanite_cluster_gpu::ROOT_PARENT_ERROR;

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
            label: Some("nanite_vsm_sparse_sdf_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
            experimental_features: Default::default(),
        }))
        .ok()
    }

    fn build_static_city_vsm_scene() -> (
        VsmPageCacheManager,
        Vec<GpuClusterBounds>,
        Vec<GpuClusterInstance>,
        Vec<GpuClusterDrawDesc>,
    ) {
        // 32x32 virtual VSM grid at 4.0m/page = 128m x 128m city footprint.
        let mut vsm = VsmPageCacheManager::new(
            2,
            4.0,
            32,
            2048,
            Vec3::new(0.0, -1.0, 0.0), // Top-down sun for crisp deterministic city layout.
        );

        // Populate receiver footprint across the entire 128m x 128m city and commit all pages clean.
        let mut receivers = Vec::with_capacity(32 * 32);
        for gy in -16..16 {
            for gx in -16..16 {
                let wx = (gx as f32 + 0.5) * 4.0;
                let wz = (gy as f32 + 0.5) * 4.0;
                receivers.push(Vec3::new(wx, 0.0, wz));
            }
        }
        let _ = vsm.mark_receiver_footprint(&receivers);
        let committed = vsm.commit_rendered_dirty_pages();
        assert!(
            committed >= 512,
            "expected city pages committed clean, got {committed}"
        );

        // One dynamic vehicle moves near (2.0, 1.0, 2.0), dirtying only a small ~3x3 page patch.
        let invalidated = vsm
            .invalidate_dynamic_caster_aabb(Vec3::new(-1.5, 0.0, -1.5), Vec3::new(5.5, 4.0, 5.5));
        assert!(
            invalidated > 0 && invalidated <= 16,
            "expected small dynamic dirty patch, got {invalidated} pages"
        );

        // Scatter 1,024 static building clusters (32x32 grid) across the city.
        let mut bounds = Vec::with_capacity(1024);
        let mut instances = Vec::with_capacity(1024);
        let mut descs = Vec::with_capacity(1024);
        for iy in 0..32u32 {
            for ix in 0..32u32 {
                let idx = iy * 32 + ix;
                let wx = (ix as f32 - 16.0 + 0.5) * 4.0;
                let wz = (iy as f32 - 16.0 + 0.5) * 4.0;
                bounds.push(GpuClusterBounds::new(
                    [0.0, 1.0, 0.0],
                    1.25,
                    [0.0, 1.0, 0.0],
                    1.0,
                    [0.0, 1.0, 0.0],
                    1.25,
                    0.0,
                    ROOT_PARENT_ERROR,
                    idx * 384,
                    384,
                    0,
                    0,
                ));
                instances.push(GpuClusterInstance::new(
                    Mat4::from_translation(Vec3::new(wx, 0.0, wz)),
                    [1.0, 1.0, 1.0, 1.0],
                    idx,
                    1,
                    idx + 1000,
                    0,
                ));
                descs.push(GpuClusterDrawDesc {
                    instance_index: idx,
                    cluster_index: idx,
                    base_vertex: (idx as i32) * 128,
                    draw_flags: idx & 7,
                });
            }
        }

        (vsm, bounds, instances, descs)
    }

    #[test]
    fn gpu_struct_abi_sizes_and_alignment() {
        assert_eq!(size_of::<GpuVsmDirtyCullUniforms>(), 64);
        assert_eq!(align_of::<GpuVsmDirtyCullUniforms>(), 16);
        assert_eq!(size_of::<GpuVsmDirtyCullStats>(), 16);
        assert_eq!(align_of::<GpuVsmDirtyCullStats>(), 16);

        assert_eq!(size_of::<GpuSdfRootTile>(), 16);
        assert_eq!(align_of::<GpuSdfRootTile>(), 16);
        assert_eq!(size_of::<GpuSdfLeafBrick8>(), 608);
        assert_eq!(align_of::<GpuSdfLeafBrick8>(), 16);
        assert_eq!(size_of::<GpuSparseSdfCarveUniforms>(), 64);
        assert_eq!(align_of::<GpuSparseSdfCarveUniforms>(), 16);
        assert_eq!(size_of::<GpuSparseSdfCarveStats>(), 16);
        assert_eq!(align_of::<GpuSparseSdfCarveStats>(), 16);
    }

    #[test]
    fn vsm_dirty_culler_cpu_and_metal_gpu_parity_and_80pct_skip() {
        let (vsm, bounds, instances, descs) = build_static_city_vsm_scene();
        let bitmask = pack_vsm_dirty_bitmask(&vsm.clipmap_levels[0]);
        let uniforms = GpuVsmDirtyCullUniforms::from_vsm_manager(
            &vsm,
            0,
            descs.len() as u32,
            descs.len() as u32,
            bitmask.len() as u32,
            VSM_CULL_FLAG_ZERO_FIRST_INSTANCE,
        )
        .expect("uniforms build");

        let cpu_out = cull_vsm_dirty_clusters_cpu(&uniforms, &bitmask, &bounds, &instances, &descs);
        assert_eq!(cpu_out.stats.clusters_tested, 1024);
        assert!(
            cpu_out.stats.clusters_emitted_dirty > 0,
            "dirty patch must emit at least one shadow cluster"
        );
        assert!(
            cpu_out.stats.cache_hit_ratio() >= 0.80,
            "expected >= 80% static shadow cluster skip rate, got {:.2}%",
            cpu_out.stats.cache_hit_ratio() * 100.0
        );

        let Some((device, queue)) = request_hardware_device() else {
            panic!("expected hardware Metal/Vulkan GPU device for live VSM dirty cull test");
        };

        let culler = VsmDirtyShadowClusterCuller::new(&device);
        let mut gpu_out = culler
            .cull_from_vsm_manager(
                &device,
                &queue,
                &vsm,
                0,
                &bounds,
                &instances,
                &descs,
                VSM_CULL_FLAG_ZERO_FIRST_INSTANCE,
            )
            .expect("Metal GPU VSM dirty cull dispatch");

        eprintln!(
            "[VSM Dirty Cull Metal GPU] tested={}, skipped_clean={}, emitted_dirty={}, skip_rate={:.2}%",
            gpu_out.stats.clusters_tested,
            gpu_out.stats.clusters_skipped_clean_cache,
            gpu_out.stats.clusters_emitted_dirty,
            gpu_out.stats.cache_hit_ratio() * 100.0
        );

        // Exact bit-for-bit stats parity between CPU reference and live Metal GPU.
        assert_eq!(gpu_out.stats, cpu_out.stats);
        assert!(
            gpu_out.stats.cache_hit_ratio() >= 0.80,
            "Metal GPU skip rate must be >= 80%, got {:.2}%",
            gpu_out.stats.cache_hit_ratio() * 100.0
        );

        // Sort compacted draw outputs deterministically to verify exact 1:1 draw parity.
        let mut cpu_vis = cpu_out.visible_draws.clone();
        cpu_vis.sort_by_key(|d| (d.instance_index, d.cluster_index));
        gpu_out
            .visible_draws
            .sort_by_key(|d| (d.instance_index, d.cluster_index));
        assert_eq!(gpu_out.visible_draws, cpu_vis);

        let mut cpu_args = cpu_out.draw_args.clone();
        cpu_args.sort_by_key(|a| (a.first_index, a.base_vertex));
        gpu_out
            .draw_args
            .sort_by_key(|a| (a.first_index, a.base_vertex));
        assert_eq!(gpu_out.draw_args, cpu_args);
    }

    #[test]
    fn sparse_sdf_tree_hdda_and_metal_gpu_blast_carve_parity() {
        // 8x4x8 root grid of 8^3 bricks at 0.25m voxels => 16m x 8m x 16m terrain slab.
        // Terrain surface at y = 3.0m: below y=3.0m is solid rock (sdf < 0), above is air (sdf > 0).
        let mut cpu_tree = GpuSparseSdfTree::new([0.0, 0.0, 0.0], [8, 4, 8], 0.25, 1.0);
        let allocated = cpu_tree.populate_from_analytical_sdf(|p| p.y - 3.0);
        assert!(
            allocated > 0,
            "terrain surface must allocate narrow-band bricks"
        );
        assert!(
            cpu_tree.memory_bytes() < cpu_tree.dense_f32_equivalent_bytes() / 4,
            "sparse pointerless tree must be >4x smaller than dense f32 ({} B vs {} B)",
            cpu_tree.memory_bytes(),
            cpu_tree.dense_f32_equivalent_bytes()
        );

        // Verify HDDA raymarching skips empty air tiles above the terrain and hits y = 3.0m.
        let (hit_t, skipped_tiles) = cpu_tree
            .hdda_raymarch_hit(Vec3::new(8.0, 7.5, 8.0), Vec3::NEG_Y, 10.0)
            .expect("HDDA ray must strike terrain surface");
        assert!(
            skipped_tiles >= 1,
            "HDDA must skip empty upper air root tiles"
        );
        assert!(
            (hit_t - 4.5).abs() <= 0.35,
            "expected hit near distance 4.5m (y=3.0m), got {hit_t:.3}m"
        );

        let mut gpu_tree = cpu_tree.clone();
        let blast_uniforms = GpuSparseSdfCarveUniforms::sphere(
            &cpu_tree,
            SparseSdfCarveKind::SubtractSphere,
            [8.0, 3.0, 8.0],
            1.75,
        );

        let cpu_stats = carve_sparse_sdf_cpu(&mut cpu_tree, &blast_uniforms);
        assert_eq!(cpu_stats.bricks_tested, allocated as u32);
        assert!(
            cpu_stats.bricks_skipped_aabb > 0,
            "untouched bricks must be AABB-skipped"
        );
        assert!(
            cpu_stats.bricks_dirtied > 0,
            "blast crater must dirty affected bricks"
        );
        assert!(
            cpu_stats.voxels_modified > 0,
            "blast crater must carve voxels"
        );

        // Center of the blast crater must now be carved out to positive air (> 0.0).
        assert!(
            cpu_tree.sample_sdf_world(Vec3::new(8.0, 2.5, 8.0)) > 0.0,
            "blast crater interior must be carved to empty air"
        );
        // Far untouched terrain must remain solid (< 0.0).
        assert!(
            cpu_tree.sample_sdf_world(Vec3::new(1.0, 2.5, 1.0)) < 0.0,
            "untouched terrain must remain solid"
        );

        // Verify dirty brick keys bridge cleanly to `destructible_meshlet::brick_mesh_id`.
        let dirty_keys = cpu_tree.dirty_brick_keys();
        assert_eq!(dirty_keys.len(), cpu_stats.bricks_dirtied as usize);
        let unique_ids: std::collections::BTreeSet<u64> =
            dirty_keys.iter().map(|&k| brick_mesh_id(k)).collect();
        assert_eq!(unique_ids.len(), dirty_keys.len());

        let Some((device, queue)) = request_hardware_device() else {
            panic!("expected hardware Metal/Vulkan GPU device for live sparse SDF carve test");
        };

        let carver = SparseSdfCarverGpu::new(&device);
        let t0 = Instant::now();
        let gpu_stats = carver
            .carve_on_gpu(&device, &queue, &mut gpu_tree, &blast_uniforms)
            .expect("Metal GPU sparse SDF blast carve");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Exact bit-for-bit parity on stats, dirty brick flags, value_mask, and packed i8 SDF!
        assert_eq!(gpu_stats, cpu_stats);
        assert_eq!(gpu_tree.dirty_brick_flags, cpu_tree.dirty_brick_flags);
        assert_eq!(gpu_tree.leaf_bricks, cpu_tree.leaf_bricks);

        // Warm steady-state dispatch timing for a second carve op.
        let box_uniforms =
            GpuSparseSdfCarveUniforms::subtract_box(&gpu_tree, [4.0, 3.0, 4.0], [0.8, 0.8, 0.8]);
        let cpu_box_stats = carve_sparse_sdf_cpu(&mut cpu_tree, &box_uniforms);
        let t_warm = Instant::now();
        let gpu_box_stats = carver
            .carve_on_gpu(&device, &queue, &mut gpu_tree, &box_uniforms)
            .expect("Metal GPU sparse SDF box carve");
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[Sparse SDF Metal GPU] bricks_tested={}, skipped_aabb={}, dirtied={}, voxels_mod={}, cold_ms={:.3}, warm_ms={:.3}, mem={}B vs dense={}B",
            gpu_stats.bricks_tested,
            gpu_stats.bricks_skipped_aabb,
            gpu_stats.bricks_dirtied,
            gpu_stats.voxels_modified,
            elapsed_ms,
            warm_ms,
            gpu_tree.memory_bytes(),
            gpu_tree.dense_f32_equivalent_bytes()
        );
        assert_eq!(gpu_box_stats, cpu_box_stats);
        assert_eq!(gpu_tree.leaf_bricks, cpu_tree.leaf_bricks);
        assert_eq!(gpu_tree.dirty_brick_flags, cpu_tree.dirty_brick_flags);
        assert!(
            warm_ms < 50.0,
            "warm GPU blast carve + readback exceeded budget: {warm_ms:.3} ms"
        );
    }

    #[test]
    fn sparse_sdf_union_sphere_restores_solid_and_updates_value_mask() {
        let mut tree = GpuSparseSdfTree::new([0.0, 0.0, 0.0], [2, 2, 2], 0.25, 1.0);
        let brick_idx = tree
            .allocate_brick(0, 0, 0, 1.0)
            .expect("allocate empty air brick");
        assert!(tree.leaf_bricks[brick_idx as usize].is_completely_empty());

        let union_uniforms = GpuSparseSdfCarveUniforms::sphere(
            &tree,
            SparseSdfCarveKind::UnionSphere,
            [1.0, 1.0, 1.0],
            0.75,
        );
        let stats = carve_sparse_sdf_cpu(&mut tree, &union_uniforms);
        assert_eq!(stats.bricks_dirtied, 1);
        assert!(!tree.leaf_bricks[brick_idx as usize].is_completely_empty());
        assert!(tree.sample_sdf_world(Vec3::new(1.0, 1.0, 1.0)) < 0.0);
    }
}
