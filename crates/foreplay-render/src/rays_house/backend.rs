// SPDX-License-Identifier: MPL-2.0
//! Dual Hardware GPU Ray-Tracing Backends (`foreplay-render::rays_house::backend`).
//!
//! Both [`Cwbvh8ComputeBackend`] and [`WgpuRayQueryBackend`] implement [`RayBackend`]
//! over the exact same decoupled [`GpuSceneContract`]:
//! - [`Cwbvh8ComputeBackend`]: resident GPU storage buffers (zero per-frame rebuilds when
//!   unchanged, zero per-frame buffer allocations, zero forced readbacks in steady state),
//!   bounded 2D/tiled dispatch (`<= 65,535` workgroups per axis, `<= 128 MiB` storage buffers
//!   safe for 4K), WGSL `Cwbvh8` traversal with `SoftwareOmm64` alpha-cutout pre-rejection,
//!   `TetCage` $F^{-1}$ rest-pose ray transform, and `GaussianSplat48` / `HoloPrismFace64` hooks.
//! - [`WgpuRayQueryBackend`]: probes [`wgpu::Features::EXPERIMENTAL_RAY_QUERY`] on
//!   [`WgpuRenderDevice`]; when supported (Apple Silicon Metal / DX12 / Vulkan), builds
//!   hardware BLAS/TLAS (`create_blas` / `create_tlas`) and executes WGSL `enable wgpu_ray_query;`
//!   compute kernels with `SoftwareOmm64` candidate-intersection filtering; otherwise falls
//!   back cleanly to [`Cwbvh8ComputeBackend`] with explicit telemetry.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::arbor_nanite_gpu::{SoftwareOmm64, eval_software_omm_cpu};
use crate::gaussian_causal_splats::{
    CausalGaussianSplat, CausalSplatBvhBridge, CausalSplatBvhPackUniforms,
    RelightableCausalSplat48, pack_causal_splats_to_bvh_leaves_cpu,
};
use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::sexos_gpu::{Aabb3, Cwbvh8Node};

use super::handle_table::{BindingResourceKey, FixedBindingTable, PersistentBindingStats};
use super::scene_contract::{
    GpuInstanceRecord, GpuMaterialDesc, GpuSceneContract, GpuSceneSnapshot, HeterogeneousLeafKind,
    SceneDirtyState,
};
use super::{INSTANCE_FLAG_CUTOUT_OMM, RayBackendKind, RaysHouseLight};

/// Conservative storage-buffer binding cap (`128 MiB`) safe across Metal/Vulkan/DX12/WebGPU.
pub const MAX_SAFE_STORAGE_BINDING_BYTES: u64 = 128 * 1024 * 1024;
/// WebGPU core & baseline Vulkan limit on total storage buffers per shader stage across all bind groups.
pub const WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE: u32 = 8;
/// Total storage buffers bound by `Cwbvh8ComputeBackend` batch trace compute shader (`<= 8`).
pub const CWBVH8_TRACE_STORAGE_BUFFER_COUNT: u32 = 8;
/// Total storage buffers bound by `Cwbvh8ComputeBackend` direct-lit compute shader (`<= 8`).
pub const CWBVH8_LIT_STORAGE_BUFFER_COUNT: u32 = 7;
/// Total storage buffers bound by `WgpuRayQueryBackend` batch trace compute shader (`<= 8`).
pub const RAY_QUERY_TRACE_STORAGE_BUFFER_COUNT: u32 = 8;
/// Total storage buffers bound by `WgpuRayQueryBackend` direct-lit compute shader (`<= 8`).
pub const RAY_QUERY_LIT_STORAGE_BUFFER_COUNT: u32 = 7;
/// Hardware `wgpu` per-dimension workgroup dispatch ceiling (`65,535`).
pub const MAX_DISPATCH_WORKGROUPS_PER_AXIS: u32 = 65_535;
/// Maximum rays per `trace_rays` batch so ray (`48 B`) + hit (`64 B`) buffers stay `<= 128 MiB`.
pub const MAX_RAYS_PER_BATCH: usize = 1_500_000;

const _: () =
    assert!(CWBVH8_TRACE_STORAGE_BUFFER_COUNT <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE);
const _: () =
    assert!(CWBVH8_LIT_STORAGE_BUFFER_COUNT <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE);
const _: () =
    assert!(RAY_QUERY_TRACE_STORAGE_BUFFER_COUNT <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE);
const _: () =
    assert!(RAY_QUERY_LIT_STORAGE_BUFFER_COUNT <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE);

/// Compute bounded 2D workgroup dispatch `(wg_x, wg_y)` for `total_items` with `@workgroup_size(wg_size, 1, 1)`
/// guaranteeing `wg_x <= 65_535` and `wg_y <= 65_535` (safe up to `> 274 billion` items, including 4K).
#[inline]
#[must_use]
pub const fn compute_2d_dispatch_dims(total_items: u32, wg_size: u32) -> (u32, u32) {
    let wg = if wg_size == 0 { 64 } else { wg_size };
    let total_wg = total_items.div_ceil(wg);
    let total_wg = if total_wg == 0 { 1 } else { total_wg };
    let x = if total_wg > MAX_DISPATCH_WORKGROUPS_PER_AXIS {
        MAX_DISPATCH_WORKGROUPS_PER_AXIS
    } else {
        total_wg
    };
    let y = total_wg.div_ceil(MAX_DISPATCH_WORKGROUPS_PER_AXIS);
    (x, y)
}

/// Compute 2D image tile dispatch `(tiles_x, tiles_y)` for `@workgroup_size(8, 8, 1)` (4K `3840x2160` => `480x270`).
#[inline]
#[must_use]
pub const fn compute_image_dispatch_dims(width: u32, height: u32) -> (u32, u32) {
    let wx = width.div_ceil(8);
    let wy = height.div_ceil(8);
    (if wx == 0 { 1 } else { wx }, if wy == 0 { 1 } else { wy })
}

/// One non-overlapping rectangular tile inside a chunked full-frame ray-tracing dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTileRect {
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    pub workgroups: [u32; 2],
    pub binding_bytes: u64,
}

/// Lossless tile-chunked dispatch plan guaranteeing every tile's storage buffer binding stays
/// `<= max_binding_bytes` (e.g. `128 MiB` for 4K `rh_trace_surf` / 8K `RGBA32F`) and every
/// dispatch axis stays `<= MAX_DISPATCH_WORKGROUPS_PER_AXIS`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageTilePlan {
    pub full_width: u32,
    pub full_height: u32,
    pub bytes_per_pixel: u32,
    pub max_binding_bytes: u64,
    pub max_tile_bytes: u64,
    pub tiles: Vec<ImageTileRect>,
}

/// Plan a lossless, non-overlapping tile partition of `width x height` so every tile's storage
/// binding (`tile_w * tile_h * bytes_per_pixel`) is strictly `<= max_binding_bytes` and every
/// `@workgroup_size(8, 8, 1)` dispatch axis is `<= MAX_DISPATCH_WORKGROUPS_PER_AXIS`.
pub fn plan_image_tile_chunks(
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
    max_binding_bytes: u64,
) -> Result<ImageTilePlan, RayBackendError> {
    if width == 0 || height == 0 {
        return Err(RayBackendError::InvalidDimensions([width, height]));
    }
    let bpp = u64::from(bytes_per_pixel);
    if bpp == 0 || max_binding_bytes < bpp {
        return Err(RayBackendError::StorageLimitExceeded {
            requested_bytes: bpp.max(1),
            limit_bytes: max_binding_bytes,
        });
    }

    let max_axis = MAX_DISPATCH_WORKGROUPS_PER_AXIS.saturating_mul(8);
    let max_pixels_per_tile = max_binding_bytes / bpp;
    let total_pixels = u64::from(width) * u64::from(height);

    if total_pixels <= max_pixels_per_tile && width <= max_axis && height <= max_axis {
        let (wx, wy) = compute_image_dispatch_dims(width, height);
        let binding_bytes = total_pixels * bpp;
        return Ok(ImageTilePlan {
            full_width: width,
            full_height: height,
            bytes_per_pixel,
            max_binding_bytes,
            max_tile_bytes: binding_bytes,
            tiles: vec![ImageTileRect {
                origin_x: 0,
                origin_y: 0,
                width,
                height,
                workgroups: [wx, wy],
                binding_bytes,
            }],
        });
    }

    let align_tile = |v: u32| -> u32 {
        if v >= 8 { v & !7 } else { v.max(1) }
    };

    let (tile_w, tile_h) = if u64::from(width) <= max_pixels_per_tile && width <= max_axis {
        // Full-width horizontal strips keep scanline memory contiguous and avoid horizontal seams.
        let raw_h = (max_pixels_per_tile / u64::from(width))
            .min(u64::from(height))
            .min(u64::from(max_axis)) as u32;
        (width, align_tile(raw_h))
    } else {
        let raw_w = max_pixels_per_tile
            .min(u64::from(width))
            .min(u64::from(max_axis)) as u32;
        let tw = align_tile(raw_w);
        let raw_h = (max_pixels_per_tile / u64::from(tw))
            .min(u64::from(height))
            .min(u64::from(max_axis))
            .max(1) as u32;
        (tw, align_tile(raw_h))
    };

    let mut tiles = Vec::new();
    let mut max_tile_bytes = 0u64;
    let mut y = 0u32;
    while y < height {
        let th = tile_h.min(height - y);
        let mut x = 0u32;
        while x < width {
            let tw = tile_w.min(width - x);
            let (wx, wy) = compute_image_dispatch_dims(tw, th);
            let binding_bytes = u64::from(tw) * u64::from(th) * bpp;
            max_tile_bytes = max_tile_bytes.max(binding_bytes);
            tiles.push(ImageTileRect {
                origin_x: x,
                origin_y: y,
                width: tw,
                height: th,
                workgroups: [wx, wy],
                binding_bytes,
            });
            x += tw;
        }
        y += th;
    }

    Ok(ImageTilePlan {
        full_width: width,
        full_height: height,
        bytes_per_pixel,
        max_binding_bytes,
        max_tile_bytes,
        tiles,
    })
}

/// Errors returned by [`RayBackend`] operations.
#[derive(Debug, Error)]
pub enum RayBackendError {
    #[error("dispatch dimensions {0:?} exceed hardware limits")]
    InvalidDimensions([u32; 2]),
    #[error("storage buffer size {requested_bytes} B exceeds safe 128 MiB limit {limit_bytes} B")]
    StorageLimitExceeded {
        requested_bytes: u64,
        limit_bytes: u64,
    },
    #[error("hardware ray-query capability unavailable: {0}")]
    RayQueryUnsupported(String),
    #[error("GPU readback mapping failed: {0}")]
    ReadbackFailed(String),
}

/// GPU-aligned ray query descriptor (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RayQueryDesc {
    /// `xyz` = world origin, `w` = `t_min`.
    pub origin_tmin: [f32; 4],
    /// `xyz` = world direction (normalized), `w` = `t_max`.
    pub dir_tmax: [f32; 4],
    /// `x` = ray flags (`1` = terminate on first hit / shadow ray), `y` = cull mask, `z` = user tag, `w` = pixel idx.
    pub flags_mask_tag: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<RayQueryDesc>() == 48);

/// GPU-aligned ray hit record (`64` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RayHitResult {
    /// `xyz` = world hit position, `w` = hit distance `t` (`< 0.0` on miss).
    pub pos_t: [f32; 4],
    /// `xyz` = world shading normal, `w` = `bitcast<f32>(instance_slot)`.
    pub normal_inst: [f32; 4],
    /// `xy` = barycentric `(u, v)`, `z` = `bitcast<f32>(primitive_idx)`, `w` = `bitcast<f32>(leaf_kind)`.
    pub bary_prim_leaf: [f32; 4],
    /// `rgb` = linear surface albedo, `a` = roughness.
    pub albedo_roughness: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RayHitResult>() == 64);

impl RayHitResult {
    #[inline]
    #[must_use]
    pub const fn miss() -> Self {
        Self {
            pos_t: [0.0, 0.0, 0.0, -1.0],
            normal_inst: [0.0, 1.0, 0.0, 0.0],
            bary_prim_leaf: [0.0, 0.0, 0.0, 0.0],
            albedo_roughness: [0.0, 0.0, 0.0, 1.0],
        }
    }

    #[inline]
    #[must_use]
    pub fn is_hit(&self) -> bool {
        self.pos_t[3] >= 0.0
    }

    #[inline]
    #[must_use]
    pub fn instance_slot(&self) -> u32 {
        self.normal_inst[3].to_bits()
    }

    #[inline]
    #[must_use]
    pub fn primitive_index(&self) -> u32 {
        self.bary_prim_leaf[2].to_bits()
    }
}

/// Configuration for direct-lit linear HDR frame rendering across both backends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectLightingConfig {
    pub camera: GpuPathCamera,
    pub width: u32,
    pub height: u32,
    pub shadow_bias: f32,
    pub ambient_sky: [f32; 3],
}

impl Default for DirectLightingConfig {
    fn default() -> Self {
        Self {
            camera: GpuPathCamera::default(),
            width: 64,
            height: 64,
            shadow_bias: 1e-3,
            ambient_sky: [0.02, 0.025, 0.035],
        }
    }
}

/// Sync statistics emitted by [`RayBackend::sync_scene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendSyncStats {
    pub backend_used: RayBackendKind,
    pub blas_rebuilt: bool,
    pub tlas_updated: bool,
    pub blas_count: u32,
    pub instance_count: u32,
    pub bytes_uploaded: u64,
}

/// Execution telemetry emitted by [`RayBackend::render_direct_lit_hdr`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RayBackendTelemetry {
    pub backend_used: RayBackendKind,
    pub hardware_gpu: bool,
    pub ray_query_supported: bool,
    pub fallback_reason: Option<String>,
    pub blas_builds: u32,
    pub tlas_updates: u32,
    pub dispatch_workgroups: [u32; 3],
    pub resident_storage_bytes: u64,
    pub elapsed_ms: f64,
}

/// Output of [`RayBackend::render_direct_lit_hdr`]: pre-tonemap linear `RGBA32F` + telemetry.
#[derive(Clone, Debug, Default)]
pub struct BackendRenderOutput {
    pub width: u32,
    pub height: u32,
    /// Pre-tonemap exposure-independent linear HDR `RGBA32F` pixels (`[r, g, b, a]`).
    pub linear_hdr_rgba32f: Vec<[f32; 4]>,
    pub telemetry: RayBackendTelemetry,
}

/// Common ray-tracing backend trait operating over [`GpuSceneContract`].
pub trait RayBackend {
    fn kind(&self) -> RayBackendKind;
    fn is_hardware_accelerated(&self) -> bool;
    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError>;
    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError>;
    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError>;
}

// ============================================================================
// Resident GPU Buffer Helper (Zero Per-Frame Reallocations in Steady State)
// ============================================================================

static NEXT_RESIDENT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_resident_buffer_id() -> u64 {
    NEXT_RESIDENT_BUFFER_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
const fn next_u64_generation(current: u64) -> u64 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

/// Fixed-slot GPU bind-group cache backed by [`FixedBindingTable`] from `handle_table`.
///
/// Eliminates redundant per-frame `create_bind_group()` calls in steady state while
/// invalidating immediately whenever any bound resource's `(resource_id, generation, size_bytes)`
/// changes (buffer replacement, resize, reallocation, or TLAS rebuild).
#[derive(Debug)]
struct CachedFixedBindGroup<const N: usize> {
    table: FixedBindingTable<N>,
    bind_group: Option<wgpu::BindGroup>,
}

impl<const N: usize> CachedFixedBindGroup<N> {
    const fn new() -> Self {
        Self {
            table: FixedBindingTable::new(),
            bind_group: None,
        }
    }

    /// Returns the cached bind group if all `N` resource keys match, otherwise rebuilds it.
    fn get_or_rebuild<F>(
        &mut self,
        next_keys: &[BindingResourceKey; N],
        build: F,
    ) -> &wgpu::BindGroup
    where
        F: FnOnce() -> wgpu::BindGroup,
    {
        let dirty = self.table.sync_if_dirty(next_keys);
        if dirty || self.bind_group.is_none() {
            self.bind_group = Some(build());
        }
        self.bind_group
            .as_ref()
            .expect("bind_group was just populated")
    }

    #[inline]
    const fn stats(&self) -> PersistentBindingStats {
        self.table.stats()
    }
}

#[inline]
const fn sum_binding_stats(a: PersistentBindingStats, b: PersistentBindingStats) -> PersistentBindingStats {
    PersistentBindingStats {
        hits: a.hits.saturating_add(b.hits),
        rebuilds: a.rebuilds.saturating_add(b.rebuilds),
        table_uploads: a.table_uploads.saturating_add(b.table_uploads),
        bind_group_rebuilds: a.bind_group_rebuilds.saturating_add(b.bind_group_rebuilds),
        unchanged_checks: a.unchanged_checks.saturating_add(b.unchanged_checks),
        stale_rejections: a.stale_rejections.saturating_add(b.stale_rejections),
        live_entries: a.live_entries.saturating_add(b.live_entries),
        dirty_entries: a.dirty_entries.saturating_add(b.dirty_entries),
        epoch: a.epoch.saturating_add(b.epoch),
        built_epoch: a.built_epoch.saturating_add(b.built_epoch),
    }
}

#[derive(Debug)]
struct ResidentGpuBuffer {
    label: &'static str,
    buffer: wgpu::Buffer,
    resource_id: u64,
    generation: u64,
    capacity_bytes: u64,
    used_bytes: u64,
    usage: wgpu::BufferUsages,
}

impl ResidentGpuBuffer {
    fn new(
        device: &wgpu::Device,
        label: &'static str,
        initial_bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Result<Self, RayBackendError> {
        let cap = (initial_bytes.len() as u64).max(256).next_power_of_two();
        if cap > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: cap,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            label,
            buffer,
            resource_id: next_resident_buffer_id(),
            generation: 1,
            capacity_bytes: cap,
            used_bytes: initial_bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
        })
    }

    #[inline]
    const fn binding_key(&self) -> BindingResourceKey {
        BindingResourceKey::new(self.resource_id, self.generation, self.capacity_bytes)
    }

    #[inline]
    const fn binding_key_with_size(&self, bound_bytes: u64) -> BindingResourceKey {
        BindingResourceKey::new(self.resource_id, self.generation, bound_bytes)
    }

    /// Upload bytes into the resident GPU buffer. Returns `(reallocated, bytes_written)`.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Result<(bool, u64), RayBackendError> {
        let needed = (bytes.len() as u64).max(16);
        if needed > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: needed,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        let mut reallocated = false;
        if needed > self.capacity_bytes {
            let new_cap = needed
                .next_power_of_two()
                .min(MAX_SAFE_STORAGE_BINDING_BYTES);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.generation = next_u64_generation(self.generation);
            self.capacity_bytes = new_cap;
            reallocated = true;
        }
        self.used_bytes = bytes.len() as u64;
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        Ok((reallocated, bytes.len() as u64))
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        needed_bytes: u64,
    ) -> Result<bool, RayBackendError> {
        let needed = needed_bytes.max(16);
        if needed > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: needed,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        if needed > self.capacity_bytes {
            let new_cap = needed
                .next_power_of_two()
                .min(MAX_SAFE_STORAGE_BINDING_BYTES);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.generation = next_u64_generation(self.generation);
            self.capacity_bytes = new_cap;
            self.used_bytes = needed;
            return Ok(true);
        }
        self.used_bytes = needed;
        Ok(false)
    }
}

// ============================================================================
// GPU Uniform Layouts
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BackendSceneUniforms {
    cam_pos_bias: [f32; 4],
    cam_forward_fov: [f32; 4],
    cam_right_aspect: [f32; 4],
    cam_up_pad: [f32; 4],
    ambient_pad: [f32; 4],
    /// `x` = tile_width / ray_count, `y` = tile_height, `z` = instance_count, `w` = light_count.
    counts0: [u32; 4],
    /// `x` = cwbvh_node_count, `y` = tri_count, `z` = omm_count, `w` = splat_count.
    counts1: [u32; 4],
    /// `x` = relight_splat_count, `y` = relight_splat_bvh_node_count, `z` = max_reflection_bounces, `w` = relight_splat_bvh_node_offset.
    counts2: [u32; 4],
    /// `x` = tile_origin_x, `y` = tile_origin_y, `z` = full_width, `w` = full_height.
    tile_rect: [u32; 4],
    /// `u32` word offsets in `aux_slab`: `[omm, tet, canopy_splat, prism]`.
    aux_offsets0: [u32; 4],
    /// `x` = relight_splat `u32` word offset in `aux_slab`, `y` = tet_count, `z` = prism_count, `w` = reserved.
    aux_offsets1: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<BackendSceneUniforms>() == 176);

/// Per-instance metadata uploaded for `WgpuRayQueryBackend` mapping `instance_custom_data`
/// to sequential raw triangles (`raw_tris` / `raw_omm_masks`) and material/flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RayQueryInstanceMeta {
    pub raw_tri_offset: u32,
    pub raw_tri_count: u32,
    pub material_slot: u32,
    pub flags: u32,
    pub leaf_kind: u32,
    pub splat_or_prism_offset: u32,
    pub splat_or_prism_count: u32,
    pub tet_offset: u32,
}

const _: () = assert!(std::mem::size_of::<RayQueryInstanceMeta>() == 32);

// ============================================================================
// Shared WGSL Math: SoftwareOmm64, Tet F^-1, GaussianSplat48, HoloPrism, Direct Shading
// ============================================================================

const WGSL_RAYS_HOUSE_COMMON: &str = r#"
const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_MOVING_CASTER: u32 = 2u;
const INSTANCE_FLAG_CUTOUT_OMM: u32 = 4u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;

const LEAF_DGF_TRI_OMM: u32 = 0u;
const LEAF_GAUSSIAN_SPLAT_48: u32 = 1u;
const LEAF_HOLO_PRISM_BRICK: u32 = 2u;
const LEAF_TET_REST_FINV: u32 = 3u;

const PI: f32 = 3.14159265359;

struct SceneUniforms {
    cam_pos_bias: vec4<f32>,
    cam_forward_fov: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_pad: vec4<f32>,
    ambient_pad: vec4<f32>,
    counts0: vec4<u32>,
    counts1: vec4<u32>,
    counts2: vec4<u32>,
    tile_rect: vec4<u32>,
    aux_offsets0: vec4<u32>,
    aux_offsets1: vec4<u32>,
};

struct GpuTransform3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct GpuInstanceRecord {
    local_to_world: GpuTransform3x4,
    prev_local_to_world: GpuTransform3x4,
    world_to_local: GpuTransform3x4,
    mesh_slot: u32,
    material_slot: u32,
    flags: u32,
    leaf_kind: u32,
    blas_node_offset: u32,
    blas_node_count: u32,
    tri_offset: u32,
    tri_count: u32,
    omm_offset: u32,
    tet_offset: u32,
    splat_or_prism_offset: u32,
    splat_or_prism_count: u32,
};

struct GpuMaterialDesc {
    albedo_opacity: vec4<f32>,
    emissive_power: vec4<f32>,
    pbr_params: vec4<f32>,
    beer_tint_flags: vec4<f32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

struct TetRestPoseTransform {
    row0_rest_x: vec4<f32>,
    row1_rest_y: vec4<f32>,
    row2_rest_z: vec4<f32>,
    deformed_v0_valid: vec4<f32>,
};

struct CanopyGaussianSplat48 {
    center_quat: vec4<u32>,
    scale_density_fp16: vec2<u32>,
    sh_l1_0: vec2<u32>,
    sh_l1_1: vec2<u32>,
    sh_l1_2: vec2<u32>,
};

struct RelightableCausalSplat48 {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    rot_spz_u32: u32,
    scale_xy_fp16: u32,
    scale_z_op_fp16: u32,
    albedo_rg11b10_wet: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_rg11b10: u32,
    flags_lod: u32,
};

struct SplatRayHit {
    t: f32,
    alpha: f32,
    splat_idx: u32,
    world_n: vec3<f32>,
};

struct RayQueryDesc {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    flags_mask_tag: vec4<u32>,
};

struct RayHitResult {
    pos_t: vec4<f32>,
    normal_inst: vec4<f32>,
    bary_prim_leaf: vec4<f32>,
    albedo_roughness: vec4<f32>,
};

fn xf_point(m: GpuTransform3x4, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(m.row0.xyz, p) + m.row0.w,
        dot(m.row1.xyz, p) + m.row1.w,
        dot(m.row2.xyz, p) + m.row2.w,
    );
}

fn xf_vector(m: GpuTransform3x4, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(m.row0.xyz, v),
        dot(m.row1.xyz, v),
        dot(m.row2.xyz, v),
    );
}

fn xf_normal_inv_transpose(w2l: GpuTransform3x4, n: vec3<f32>) -> vec3<f32> {
    let wn = vec3<f32>(
        w2l.row0.x * n.x + w2l.row1.x * n.y + w2l.row2.x * n.z,
        w2l.row0.y * n.x + w2l.row1.y * n.y + w2l.row2.y * n.z,
        w2l.row0.z * n.x + w2l.row1.z * n.y + w2l.row2.z * n.z,
    );
    let len = length(wn);
    return select(vec3<f32>(0.0, 1.0, 0.0), wn / len, len > 1e-7);
}

fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let bu = clamp(bary.y, 0.0, 1.0);
    let bv = clamp(bary.z, 0.0, 1.0);
    let su = bu * 8.0;
    let sv = bv * 8.0;
    let iv = min(u32(floor(sv)), 7u);
    let max_iu = 7u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 7u));
    let row_start = iv * (16u - iv);
    return min(row_start + 2u * iu + upper, 63u);
}

fn eval_software_omm(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> u32 {
    let idx = bary_to_microtri_index(bary);
    let word = select(mask_lo_hi.x, mask_lo_hi.y, idx >= 32u);
    return (word >> (idx & 31u)) & 1u;
}

fn decode_quat_snorm8x4(packed: u32) -> vec4<f32> {
    let x = f32((bitcast<i32>(packed << 24u)) >> 24) / 127.0;
    let y = f32((bitcast<i32>(packed << 16u)) >> 24) / 127.0;
    let z = f32((bitcast<i32>(packed << 8u)) >> 24) / 127.0;
    let w = f32((bitcast<i32>(packed)) >> 24) / 127.0;
    return normalize(vec4<f32>(x, y, z, w));
}

fn rotate_vec_conj_quat(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec3<f32>(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(qc, v);
    return v + q.w * t + cross(qc, t);
}

fn rotate_vec_quat_rh(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = vec3<f32>(q.x, q.y, q.z);
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

fn unpack_quat_spz_10_10_10_2_rh(packed: u32) -> vec4<f32> {
    let sqrt1_2 = 0.70710678;
    let largest_idx = (packed >> 30u) & 3u;
    let c0 = ((f32(packed & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c1 = ((f32((packed >> 10u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c2 = ((f32((packed >> 20u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let rem_sq = c0 * c0 + c1 * c1 + c2 * c2;
    let largest = sqrt(max(0.0, 1.0 - rem_sq));
    var out = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (largest_idx == 0u) {
        out = vec4<f32>(largest, c0, c1, c2);
    } else if (largest_idx == 1u) {
        out = vec4<f32>(c0, largest, c1, c2);
    } else if (largest_idx == 2u) {
        out = vec4<f32>(c0, c1, largest, c2);
    } else {
        out = vec4<f32>(c0, c1, c2, largest);
    }
    return normalize(out);
}

fn unpack_rg11b10f_rh(packed: u32) -> vec3<f32> {
    let r11 = (packed & 0x7FFu) << 4u;
    let g11 = ((packed >> 11u) & 0x7FFu) << 4u;
    let b10 = ((packed >> 22u) & 0x3FFu) << 5u;
    let rg = unpack2x16float(r11 | (g11 << 16u));
    let b = unpack2x16float(b10).x;
    return vec3<f32>(rg.x, rg.y, b);
}

fn unpack_oct_normal_snorm16x2_rh(packed: u32) -> vec3<f32> {
    let o = unpack2x16snorm(packed);
    let nz = 1.0 - abs(o.x) - abs(o.y);
    var x = o.x;
    var y = o.y;
    if (nz < 0.0) {
        let sx = select(-1.0, 1.0, o.x >= 0.0);
        let sy = select(-1.0, 1.0, o.y >= 0.0);
        x = (1.0 - abs(o.y)) * sx;
        y = (1.0 - abs(o.x)) * sy;
    }
    return normalize(vec3<f32>(x, y, nz));
}

fn unpack_pbr_u8x4_rh(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu) / 255.0,
        f32((packed >> 8u) & 0xFFu) / 255.0,
        f32((packed >> 16u) & 0xFFu) / 255.0,
        f32((packed >> 24u) & 0xFFu) / 255.0,
    );
}

fn intersect_relightable_causal_splat(
    ro: vec3<f32>,
    rd: vec3<f32>,
    splat: RelightableCausalSplat48,
    splat_idx: u32,
) -> SplatRayHit {
    let center = vec3<f32>(splat.pos_x, splat.pos_y, splat.pos_z);
    let q = unpack_quat_spz_10_10_10_2_rh(splat.rot_spz_u32);
    let sxy = unpack2x16float(splat.scale_xy_fp16);
    let sz_op = unpack2x16float(splat.scale_z_op_fp16);
    let scale = max(vec3<f32>(sxy.x, sxy.y, sz_op.x), vec3<f32>(1e-4));
    let opacity = clamp(sz_op.y, 0.0, 1.0);
    if (opacity <= 1e-4) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let inv_scale = 1.0 / scale;
    let o_local = rotate_vec_conj_quat(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let alpha = clamp(opacity * exp(-0.5 * dist_sq), 0.0, 0.999);
    if (alpha < 0.002) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }

    // Ellipsoid entry normal blended with RelightableCausalSplat48 octahedral normal
    let dt_entry = sqrt(max(1.0 - min(dist_sq, 1.0), 0.0) / dd);
    let p_entry_local = o_local + d_local * max(t_star - dt_entry, 0.0);
    let n_ellip_local = p_entry_local * inv_scale;
    let n_ellip = select(
        -rd,
        normalize(rotate_vec_quat_rh(q, n_ellip_local)),
        dot(n_ellip_local, n_ellip_local) > 1e-8,
    );
    let splat_n = unpack_oct_normal_snorm16x2_rh(splat.normal_oct_snorm16x2);
    let world_n = normalize(mix(splat_n, n_ellip, 0.35));
    return SplatRayHit(t_star, alpha, splat_idx, world_n);
}

fn intersect_canopy_gaussian_splat(
    ro: vec3<f32>,
    rd: vec3<f32>,
    splat: CanopyGaussianSplat48,
) -> vec2<f32> {
    let center = vec3<f32>(
        bitcast<f32>(splat.center_quat.x),
        bitcast<f32>(splat.center_quat.y),
        bitcast<f32>(splat.center_quat.z),
    );
    let q = decode_quat_snorm8x4(splat.center_quat.w);
    let sxy = unpack2x16float(splat.scale_density_fp16.x);
    let szd = unpack2x16float(splat.scale_density_fp16.y);
    let inv_scale = 1.0 / max(vec3<f32>(sxy.x, sxy.y, szd.x), vec3<f32>(1e-3));
    let o_local = rotate_vec_conj_quat(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return vec2<f32>(-1.0, 0.0);
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let alpha = szd.y * exp(-0.5 * dist_sq);
    return vec2<f32>(t_star, alpha);
}

fn eval_ggx_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let a = max(roughness * roughness, 0.0004);
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom + 1e-7);

    let k = (roughness + 1.0);
    let k_g = (k * k) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k_g) + k_g);
    let gl = ndotl / (ndotl * (1.0 - k_g) + k_g);
    let g = gv * gl;

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = kd * albedo / PI;
    return (diff + spec) * ndotl;
}

fn generate_primary_ray(px: u32, py: u32, width: u32, height: u32) -> vec3<f32> {
    let u_ndc = ((f32(px) + 0.5) / f32(width)) * 2.0 - 1.0;
    let v_ndc = 1.0 - ((f32(py) + 0.5) / f32(height)) * 2.0;
    let tan_half = tan(u.cam_forward_fov.w * 0.5);
    let aspect = u.cam_right_aspect.w;
    return normalize(
        u.cam_forward_fov.xyz
        + u.cam_right_aspect.xyz * (u_ndc * aspect * tan_half)
        + u.cam_up_pad.xyz * (v_ndc * tan_half)
    );
}
"#;

const WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL: &str = r#"
struct Cwbvh8NodeGpu {
    p_x: f32,
    p_y: f32,
    p_z: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta_0: u32,
    meta_1: u32,
    qlo_x0: u32,
    qlo_x1: u32,
    qlo_y0: u32,
    qlo_y1: u32,
    qlo_z0: u32,
    qlo_z1: u32,
    qhi_x0: u32,
    qhi_x1: u32,
    qhi_y0: u32,
    qhi_y1: u32,
    qhi_z0: u32,
    qhi_z1: u32,
};

struct HoloPrismFace64Gpu {
    w: array<u32, 16>,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(2) var<storage, read> materials: array<GpuMaterialDesc>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
// Packed auxiliary slab: [omm_masks | tets | canopy_splats | prisms | relight_splats].
// Keeps total storage buffers strictly <= 8 (WebGPU core max_storage_buffers_per_shader_stage).
@group(0) @binding(6) var<storage, read> aux_slab: array<u32>;

fn load_omm_mask(idx: u32) -> vec2<u32> {
    let b = u.aux_offsets0.x + idx * 2u;
    return vec2<u32>(aux_slab[b], aux_slab[b + 1u]);
}

fn load_tet(idx: u32) -> TetRestPoseTransform {
    let b = u.aux_offsets0.y + idx * 16u;
    return TetRestPoseTransform(
        vec4<f32>(
            bitcast<f32>(aux_slab[b]),
            bitcast<f32>(aux_slab[b + 1u]),
            bitcast<f32>(aux_slab[b + 2u]),
            bitcast<f32>(aux_slab[b + 3u]),
        ),
        vec4<f32>(
            bitcast<f32>(aux_slab[b + 4u]),
            bitcast<f32>(aux_slab[b + 5u]),
            bitcast<f32>(aux_slab[b + 6u]),
            bitcast<f32>(aux_slab[b + 7u]),
        ),
        vec4<f32>(
            bitcast<f32>(aux_slab[b + 8u]),
            bitcast<f32>(aux_slab[b + 9u]),
            bitcast<f32>(aux_slab[b + 10u]),
            bitcast<f32>(aux_slab[b + 11u]),
        ),
        vec4<f32>(
            bitcast<f32>(aux_slab[b + 12u]),
            bitcast<f32>(aux_slab[b + 13u]),
            bitcast<f32>(aux_slab[b + 14u]),
            bitcast<f32>(aux_slab[b + 15u]),
        ),
    );
}

fn load_canopy_splat(idx: u32) -> CanopyGaussianSplat48 {
    let b = u.aux_offsets0.z + idx * 12u;
    return CanopyGaussianSplat48(
        vec4<u32>(aux_slab[b], aux_slab[b + 1u], aux_slab[b + 2u], aux_slab[b + 3u]),
        vec2<u32>(aux_slab[b + 4u], aux_slab[b + 5u]),
        vec2<u32>(aux_slab[b + 6u], aux_slab[b + 7u]),
        vec2<u32>(aux_slab[b + 8u], aux_slab[b + 9u]),
        vec2<u32>(aux_slab[b + 10u], aux_slab[b + 11u]),
    );
}

fn load_prism(idx: u32) -> HoloPrismFace64Gpu {
    let b = u.aux_offsets0.w + idx * 16u;
    var pf: HoloPrismFace64Gpu;
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
        pf.w[k] = aux_slab[b + k];
    }
    return pf;
}

fn load_relight_splat(idx: u32) -> RelightableCausalSplat48 {
    let b = u.aux_offsets1.x + idx * 12u;
    return RelightableCausalSplat48(
        bitcast<f32>(aux_slab[b]),
        bitcast<f32>(aux_slab[b + 1u]),
        bitcast<f32>(aux_slab[b + 2u]),
        aux_slab[b + 3u],
        aux_slab[b + 4u],
        aux_slab[b + 5u],
        aux_slab[b + 6u],
        aux_slab[b + 7u],
        aux_slab[b + 8u],
        aux_slab[b + 9u],
        aux_slab[b + 10u],
        aux_slab[b + 11u],
    );
}

fn extract_byte8(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    let shift = (slot & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn intersect_aabb_ray(
    ro: vec3<f32>,
    inv_rd: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min_in: f32,
    t_max_in: f32,
) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, t_min_in));
    let t_exit = min(min(tmax.x, tmax.y), min(tmax.z, t_max_in));
    return vec2<f32>(t_enter, t_exit);
}

struct TraceHitInternal {
    t: f32,
    inst_slot: u32,
    prim_idx: u32,
    bary_u: f32,
    bary_v: f32,
    local_n: vec3<f32>,
    leaf_kind: u32,
};

fn trace_cwbvh8_scene(world_ro: vec3<f32>, world_rd: vec3<f32>, t_min: f32, t_max: f32, any_hit: bool) -> TraceHitInternal {
    var best = TraceHitInternal(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
    var best_t = t_max;
    let inst_count = u.counts0.z;
    let total_nodes = u.counts1.x;
    let total_tris = u.counts1.y;
    let total_omm = u.counts1.z;

    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = instances[ii];
        var local_ro = xf_point(inst.world_to_local, world_ro);
        var local_rd = xf_vector(inst.world_to_local, world_rd);

        if (inst.leaf_kind == LEAF_TET_REST_FINV && inst.tet_offset < u.aux_offsets1.y) {
            let tet = load_tet(inst.tet_offset);
            if (tet.deformed_v0_valid.w > 0.5) {
                let r0 = vec3<f32>(tet.row0_rest_x.w, tet.row1_rest_y.w, tet.row2_rest_z.w);
                let d0 = tet.deformed_v0_valid.xyz;
                let diff_o = local_ro - d0;
                local_ro = r0 + vec3<f32>(
                    dot(tet.row0_rest_x.xyz, diff_o),
                    dot(tet.row1_rest_y.xyz, diff_o),
                    dot(tet.row2_rest_z.xyz, diff_o),
                );
                local_rd = vec3<f32>(
                    dot(tet.row0_rest_x.xyz, local_rd),
                    dot(tet.row1_rest_y.xyz, local_rd),
                    dot(tet.row2_rest_z.xyz, local_rd),
                );
            }
        }

        if (inst.leaf_kind == LEAF_GAUSSIAN_SPLAT_48) {
            let s_off = inst.splat_or_prism_offset;
            let s_cnt = inst.splat_or_prism_count;
            for (var si: u32 = 0u; si < s_cnt; si = si + 1u) {
                let res = intersect_canopy_gaussian_splat(local_ro, local_rd, load_canopy_splat(s_off + si));
                if (res.x > t_min && res.x < best_t && res.y > 0.25) {
                    best_t = res.x;
                    best.t = res.x;
                    best.inst_slot = ii;
                    best.prim_idx = si;
                    best.local_n = normalize(-local_rd);
                    best.leaf_kind = LEAF_GAUSSIAN_SPLAT_48;
                    if (any_hit) {
                        return best;
                    }
                }
            }
            continue;
        }

        if (inst.leaf_kind == LEAF_HOLO_PRISM_BRICK && inst.splat_or_prism_count > 0u) {
            let p_off = inst.splat_or_prism_offset;
            for (var pi: u32 = 0u; pi < inst.splat_or_prism_count; pi = pi + 1u) {
                let pf = load_prism(p_off + pi);
                let po = vec3<f32>(bitcast<f32>(pf.w[0]), bitcast<f32>(pf.w[1]), bitcast<f32>(pf.w[2]));
                let pu = vec3<f32>(bitcast<f32>(pf.w[3]), bitcast<f32>(pf.w[4]), bitcast<f32>(pf.w[5]));
                let pv = vec3<f32>(bitcast<f32>(pf.w[6]), bitcast<f32>(pf.w[7]), bitcast<f32>(pf.w[8]));
                let pn = normalize(cross(pu, pv));
                let denom = dot(local_rd, pn);
                if (abs(denom) > 1e-6) {
                    let pt = dot(po - local_ro, pn) / denom;
                    if (pt > t_min && pt < best_t) {
                        let rel = local_ro + local_rd * pt - po;
                        let u_c = dot(rel, pu) / max(dot(pu, pu), 1e-6);
                        let v_c = dot(rel, pv) / max(dot(pv, pv), 1e-6);
                        if (u_c >= 0.0 && u_c <= 1.0 && v_c >= 0.0 && v_c <= 1.0) {
                            best_t = pt;
                            best.t = pt;
                            best.inst_slot = ii;
                            best.prim_idx = pi;
                            best.bary_u = u_c;
                            best.bary_v = v_c;
                            best.local_n = pn;
                            best.leaf_kind = LEAF_HOLO_PRISM_BRICK;
                            if (any_hit) {
                                return best;
                            }
                        }
                    }
                }
            }
            continue;
        }

        if (inst.blas_node_count == 0u || inst.tri_count == 0u) {
            continue;
        }
        let inv_rd = 1.0 / select(local_rd, vec3<f32>(1e-6), abs(local_rd) < vec3<f32>(1e-6));
        let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u;
        var stack: array<u32, 32>;
        var sp: u32 = 1u;
        stack[0] = 0u;

        while (sp > 0u) {
            sp = sp - 1u;
            let rel_node = stack[sp];
            if (rel_node >= inst.blas_node_count) {
                continue;
            }
            let abs_node = inst.blas_node_offset + rel_node;
            if (abs_node >= total_nodes) {
                continue;
            }
            let node = cwbvh_nodes[abs_node];
            let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
            let step = vec3<f32>(
                bitcast<f32>((node.e_imask & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
            );
            let imask = (node.e_imask >> 24u) & 0xFFu;

            for (var s: u32 = 0u; s < 8u; s = s + 1u) {
                let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
                if (meta_b == 0u) {
                    continue;
                }
                let qlo = vec3<f32>(
                    f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                    f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                    f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
                );
                let qhi = vec3<f32>(
                    f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                    f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                    f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
                );
                let cmin = p + qlo * step;
                let cmax = p + qhi * step;
                let hit_box = intersect_aabb_ray(local_ro, inv_rd, cmin, cmax, t_min, best_t);
                if (hit_box.y < hit_box.x) {
                    continue;
                }

                if ((imask & (1u << s)) != 0u) {
                    let inner_slot = meta_b & 0x1Fu;
                    if (sp < 32u) {
                        stack[sp] = node.child_base_idx + inner_slot;
                        sp = sp + 1u;
                    }
                } else {
                    let leaf_tris = (meta_b >> 5u) & 0x07u;
                    let leaf_off = meta_b & 0x1Fu;
                    let base_tri = node.tri_base_idx + leaf_off;
                    for (var k: u32 = 0u; k < leaf_tris; k = k + 1u) {
                        let rel_tri = base_tri + k;
                        if (rel_tri >= inst.tri_count) {
                            continue;
                        }
                        let abs_tri = inst.tri_offset + rel_tri;
                        if (abs_tri >= total_tris) {
                            continue;
                        }
                        let tri = tris[abs_tri];
                        let e1 = tri.p1.xyz - tri.p0.xyz;
                        let e2 = tri.p2.xyz - tri.p0.xyz;
                        let h = cross(local_rd, e2);
                        let a = dot(e1, h);
                        if (abs(a) < 1e-7) {
                            continue;
                        }
                        let f = 1.0 / a;
                        let sv = local_ro - tri.p0.xyz;
                        let bu = f * dot(sv, h);
                        if (bu < 0.0 || bu > 1.0) {
                            continue;
                        }
                        let q = cross(sv, e1);
                        let bv = f * dot(local_rd, q);
                        if (bv < 0.0 || bu + bv > 1.0) {
                            continue;
                        }
                        let t = f * dot(e2, q);
                        if (t > t_min && t < best_t) {
                            let bw = 1.0 - bu - bv;
                            if (use_omm) {
                                let omm_idx = inst.omm_offset + rel_tri;
                                if (omm_idx < total_omm) {
                                    if (eval_software_omm(load_omm_mask(omm_idx), vec3<f32>(bw, bu, bv)) == 0u) {
                                        continue;
                                    }
                                }
                            }
                            best_t = t;
                            best.t = t;
                            best.inst_slot = ii;
                            best.prim_idx = rel_tri;
                            best.bary_u = bu;
                            best.bary_v = bv;
                            best.local_n = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
                            best.leaf_kind = inst.leaf_kind;
                            if (any_hit) {
                                return best;
                            }
                        }
                    }
                }
            }
        }
    }
    return best;
}

fn trace_relight_splat_bvh_closest(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> SplatRayHit {
    var best = SplatRayHit(-1.0, 0.0, 0u, vec3<f32>(0.0, 1.0, 0.0));
    let splat_cnt = u.counts2.x;
    let node_cnt = u.counts2.y;
    if (splat_cnt == 0u || node_cnt == 0u) {
        return best;
    }
    var best_t = t_max;
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_cnt) {
            continue;
        }
        let node = cwbvh_nodes[u.counts2.w + node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) {
                continue;
            }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, best_t);
            if (hit_box.y < hit_box.x) {
                continue;
            }
            if ((imask & (1u << s)) != 0u) {
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) {
                        continue;
                    }
                    let h = intersect_relightable_causal_splat(ro, rd, load_relight_splat(si), si);
                    if (h.t > t_min && h.t < best_t && h.alpha >= 0.25) {
                        best_t = h.t;
                        best = h;
                    }
                }
            }
        }
    }
    return best;
}

fn trace_relight_splat_bvh_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    var transmittance = 1.0;

    // Also include CanopyGaussianSplat48 instances in Beer-Lambert shadow transmittance
    let inst_count = u.counts0.z;
    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = instances[ii];
        if (inst.leaf_kind == LEAF_GAUSSIAN_SPLAT_48) {
            let local_ro = xf_point(inst.world_to_local, ro);
            let local_rd = xf_vector(inst.world_to_local, rd);
            let s_off = inst.splat_or_prism_offset;
            let s_cnt = inst.splat_or_prism_count;
            for (var si: u32 = 0u; si < s_cnt; si = si + 1u) {
                let res = intersect_canopy_gaussian_splat(local_ro, local_rd, load_canopy_splat(s_off + si));
                if (res.x > t_min && res.x < t_max && res.y > 0.002) {
                    transmittance = transmittance * (1.0 - clamp(res.y, 0.0, 0.999));
                    if (transmittance < 1e-3) {
                        return 0.0;
                    }
                }
            }
        }
    }

    let splat_cnt = u.counts2.x;
    let node_cnt = u.counts2.y;
    if (splat_cnt == 0u || node_cnt == 0u) {
        return transmittance;
    }
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_cnt) {
            continue;
        }
        let node = cwbvh_nodes[u.counts2.w + node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) {
                continue;
            }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, t_max);
            if (hit_box.y < hit_box.x) {
                continue;
            }
            if ((imask & (1u << s)) != 0u) {
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) {
                        continue;
                    }
                    let h = intersect_relightable_causal_splat(ro, rd, load_relight_splat(si), si);
                    if (h.t > t_min && h.t < t_max && h.alpha > 0.002) {
                        transmittance = transmittance * (1.0 - h.alpha);
                        if (transmittance < 1e-3) {
                            return 0.0;
                        }
                    }
                }
            }
        }
    }
    return transmittance;
}

fn trace_cwbvh8_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let occ = trace_cwbvh8_scene(ro, rd, t_min, t_max, true);
    if (occ.t >= 0.0) {
        return 0.0;
    }
    return trace_relight_splat_bvh_transmittance(ro, rd, t_min, t_max);
}

fn shade_relightable_splat(
    s: RelightableCausalSplat48,
    world_p: vec3<f32>,
    world_n_in: vec3<f32>,
    view_dir: vec3<f32>,
    bias: f32,
) -> vec3<f32> {
    let albedo_raw = unpack_rg11b10f_rh(s.albedo_rg11b10_wet);
    let emissive = unpack_rg11b10f_rh(s.emissive_rg11b10);
    let pbr = unpack_pbr_u8x4_rh(s.pbr_u8x4);
    let darken = clamp(1.0 - 0.42 * pbr.z, 0.25, 1.0);
    let albedo = albedo_raw * darken;
    let rough = clamp(pbr.x * (1.0 - 0.65 * pbr.z), 0.04, 1.0);
    let metal = clamp(pbr.y, 0.0, 1.0);
    var n = normalize(world_n_in);
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    var accum = emissive + albedo * (u.ambient_pad.rgb + vec3<f32>(0.02));
    let light_count = u.counts0.w;
    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = lights[li];
        let kind = u32(round(light.dir_kind.w));
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var l_dist = 1000.0;
        var rad = light.color_power.rgb;
        if (kind == 1u) {
            l_dir = normalize(-light.dir_kind.xyz);
            l_dist = 1e5;
        } else {
            let to_l = light.pos_radius.xyz - world_p;
            let d2 = max(dot(to_l, to_l), 1e-4);
            l_dist = sqrt(d2);
            l_dir = to_l / l_dist;
            if (kind == 3u) {
                let emit_n = normalize(light.dir_kind.xyz);
                let cos_emit = max(dot(emit_n, -l_dir), 0.0);
                let area_est = max(light.color_power.w / max(PI * (0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z), 1e-5), 1e-4);
                rad = rad * ((cos_emit * area_est) / d2);
            } else {
                rad = rad / d2;
            }
        }
        // Check opaque mesh occlusion along shadow ray (avoid self-shadowing inside same splat)
        let occ_mesh = trace_cwbvh8_scene(world_p + l_dir * max(bias * 2.0, 0.02), l_dir, bias, max(l_dist - bias * 2.0, bias), true);
        if (occ_mesh.t < 0.0) {
            let brdf = eval_ggx_brdf(n, view_dir, l_dir, albedo, rough, metal);
            // Soft wrap scattering for thin foliage/mist/smoke splats
            let wrap_diff = (albedo / PI) * max(dot(n, l_dir) * 0.5 + 0.5, 0.12) * 0.35;
            accum = accum + (brdf + wrap_diff) * rad;
        }
    }
    return accum;
}

fn trace_relight_splat_bvh_radiance(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_min: f32,
    t_max: f32,
    bg_rgb: vec3<f32>,
    bias: f32,
) -> vec3<f32> {
    let splat_cnt = u.counts2.x;
    let node_cnt = u.counts2.y;
    if (splat_cnt == 0u || node_cnt == 0u) {
        return bg_rgb;
    }

    var hits: array<SplatRayHit, 8>;
    var hit_count: u32 = 0u;
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_cnt) {
            continue;
        }
        let node = cwbvh_nodes[u.counts2.w + node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) {
                continue;
            }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, t_max);
            if (hit_box.y < hit_box.x) {
                continue;
            }
            if ((imask & (1u << s)) != 0u) {
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) {
                        continue;
                    }
                    let h = intersect_relightable_causal_splat(ro, rd, load_relight_splat(si), si);
                    if (h.t > t_min && h.t < t_max && h.alpha > 0.004) {
                        // Insertion sort front-to-back into top-8 splat hits
                        if (hit_count < 8u || h.t < hits[7u].t) {
                            let lim = min(hit_count, 7u);
                            var ins = lim;
                            for (var m: u32 = 0u; m < lim; m = m + 1u) {
                                if (h.t < hits[m].t) {
                                    ins = m;
                                    break;
                                }
                            }
                            let upper = min(hit_count, 7u);
                            for (var sh: u32 = upper; sh > ins; sh = sh - 1u) {
                                hits[sh] = hits[sh - 1u];
                            }
                            hits[ins] = h;
                            if (hit_count < 8u) {
                                hit_count = hit_count + 1u;
                            }
                        }
                    }
                }
            }
        }
    }

    if (hit_count == 0u) {
        return bg_rgb;
    }

    var accum = vec3<f32>(0.0);
    var transmittance = 1.0;
    let view_dir = -rd;
    for (var i: u32 = 0u; i < hit_count; i = i + 1u) {
        let h = hits[i];
        let wp = ro + rd * h.t;
        let splat_rgb = shade_relightable_splat(load_relight_splat(h.splat_idx), wp, h.world_n, view_dir, bias);
        accum = accum + transmittance * h.alpha * splat_rgb;
        transmittance = transmittance * (1.0 - h.alpha);
        if (transmittance < 1e-3) {
            break;
        }
    }
    return accum + transmittance * bg_rgb;
}
"#;

const WGSL_CWBVH8_TRACE_BATCH_COMPUTE: &str = r#"
@group(0) @binding(7) var<storage, read> ray_batch: array<RayQueryDesc>;
@group(0) @binding(8) var<storage, read_write> hit_batch: array<RayHitResult>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    let total = u.counts0.x;
    if (idx >= total) {
        return;
    }
    let ray = ray_batch[idx];
    let any_hit = (ray.flags_mask_tag.x & 1u) != 0u;
    let h = trace_cwbvh8_scene(ray.origin_tmin.xyz, ray.dir_tmax.xyz, ray.origin_tmin.w, ray.dir_tmax.w, any_hit);
    let max_splat_t = select(ray.dir_tmax.w, h.t, h.t >= 0.0);
    let sh = trace_relight_splat_bvh_closest(ray.origin_tmin.xyz, ray.dir_tmax.xyz, ray.origin_tmin.w, max_splat_t);
    if (sh.t >= 0.0 && (h.t < 0.0 || sh.t < h.t)) {
        let rs = load_relight_splat(sh.splat_idx);
        let world_p = ray.origin_tmin.xyz + ray.dir_tmax.xyz * sh.t;
        let alb = unpack_rg11b10f_rh(rs.albedo_rg11b10_wet);
        let pbr = unpack_pbr_u8x4_rh(rs.pbr_u8x4);
        hit_batch[idx] = RayHitResult(
            vec4<f32>(world_p, sh.t),
            vec4<f32>(sh.world_n, bitcast<f32>(0xFFFFFFFFu)),
            vec4<f32>(sh.alpha, 0.0, bitcast<f32>(sh.splat_idx), bitcast<f32>(LEAF_GAUSSIAN_SPLAT_48)),
            vec4<f32>(alb, pbr.x),
        );
        return;
    }
    if (h.t < 0.0) {
        hit_batch[idx] = RayHitResult(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        return;
    }
    let inst = instances[h.inst_slot];
    let mat = materials[inst.material_slot];
    let world_p = ray.origin_tmin.xyz + ray.dir_tmax.xyz * h.t;
    let world_n = xf_normal_inv_transpose(inst.world_to_local, h.local_n);
    hit_batch[idx] = RayHitResult(
        vec4<f32>(world_p, h.t),
        vec4<f32>(world_n, bitcast<f32>(h.inst_slot)),
        vec4<f32>(h.bary_u, h.bary_v, bitcast<f32>(h.prim_idx), bitcast<f32>(h.leaf_kind)),
        vec4<f32>(mat.albedo_opacity.rgb, mat.pbr_params.x),
    );
}
"#;

const WGSL_CWBVH8_DIRECT_LIT_COMPUTE: &str = r#"
@group(0) @binding(7) var<storage, read_write> hdr_out: array<vec4<f32>>;

fn shade_cwbvh8_surface(
    hit: TraceHitInternal,
    ro: vec3<f32>,
    rd: vec3<f32>,
    bias: f32,
) -> vec3<f32> {
    let inst = instances[hit.inst_slot];
    let mat = materials[inst.material_slot];
    let world_p = ro + rd * hit.t;
    var world_n = xf_normal_inv_transpose(inst.world_to_local, hit.local_n);
    if (dot(world_n, -rd) < 0.0) {
        world_n = -world_n;
    }

    var accum = mat.emissive_power.rgb + mat.albedo_opacity.rgb * u.ambient_pad.rgb;
    let light_count = u.counts0.w;
    let view_dir = -rd;

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = lights[li];
        let kind = u32(round(light.dir_kind.w));
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var l_dist = 1000.0;
        var rad = light.color_power.rgb;

        if (kind == 1u) {
            l_dir = normalize(-light.dir_kind.xyz);
            l_dist = 1e5;
        } else {
            let to_l = light.pos_radius.xyz - world_p;
            let d2 = max(dot(to_l, to_l), 1e-4);
            l_dist = sqrt(d2);
            l_dir = to_l / l_dist;
            if (kind == 3u) {
                let emit_n = normalize(light.dir_kind.xyz);
                let cos_emit = max(dot(emit_n, -l_dir), 0.0);
                let area_est = max(light.color_power.w / max(PI * (0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z), 1e-5), 1e-4);
                rad = rad * ((cos_emit * area_est) / d2);
            } else {
                rad = rad / d2;
            }
        }

        let ndotl = dot(world_n, l_dir);
        if (ndotl > 0.0) {
            let shadow_ro = world_p + world_n * bias;
            let shadow_tmax = max(l_dist - bias * 2.0, bias);
            let transmittance = trace_cwbvh8_transmittance(shadow_ro, l_dir, bias, shadow_tmax);
            if (transmittance > 1e-4) {
                let brdf = eval_ggx_brdf(
                    world_n,
                    view_dir,
                    l_dir,
                    mat.albedo_opacity.rgb,
                    mat.pbr_params.x,
                    mat.pbr_params.y,
                );
                accum = accum + brdf * rad * transmittance;
            }
        }
    }
    return accum;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_w = u.counts0.x;
    let tile_h = u.counts0.y;
    if (gid.x >= tile_w || gid.y >= tile_h) {
        return;
    }
    let px_idx = gid.y * tile_w + gid.x;
    let full_x = u.tile_rect.x + gid.x;
    let full_y = u.tile_rect.y + gid.y;
    let full_w = max(u.tile_rect.z, tile_w);
    let full_h = max(u.tile_rect.w, tile_h);
    let ro = u.cam_pos_bias.xyz;
    let rd = generate_primary_ray(full_x, full_y, full_w, full_h);
    let bias = max(u.cam_pos_bias.w, 1e-4);

    let hit = trace_cwbvh8_scene(ro, rd, 1e-4, 1e6, false);
    var surface_rgb = u.ambient_pad.rgb;
    var t_opaque = 1e6;

    if (hit.t >= 0.0) {
        t_opaque = hit.t;
        surface_rgb = shade_cwbvh8_surface(hit, ro, rd, bias);

        let inst = instances[hit.inst_slot];
        let mat = materials[inst.material_slot];
        let rough = mat.pbr_params.x;
        let metal = mat.pbr_params.y;
        let is_glossy = (rough < 0.5) || (metal > 0.05) || ((inst.flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u);
        if (is_glossy && u.counts2.z > 0u) {
            let world_p = ro + rd * hit.t;
            var world_n = xf_normal_inv_transpose(inst.world_to_local, hit.local_n);
            if (dot(world_n, -rd) < 0.0) {
                world_n = -world_n;
            }
            let refl_dir = reflect(rd, world_n);
            let refl_ro = world_p + world_n * bias;
            let refl_hit = trace_cwbvh8_scene(refl_ro, refl_dir, bias, 1e6, false);
            var refl_bg = u.ambient_pad.rgb;
            var refl_tmax = 1e6;
            if (refl_hit.t >= 0.0) {
                refl_tmax = refl_hit.t;
                refl_bg = shade_cwbvh8_surface(refl_hit, refl_ro, refl_dir, bias);
            }
            let refl_rad = trace_relight_splat_bvh_radiance(refl_ro, refl_dir, bias, refl_tmax, refl_bg, bias);
            let ndotv = clamp(dot(world_n, -rd), 0.02, 1.0);
            let f0 = mix(vec3<f32>(0.04), mat.albedo_opacity.rgb, metal);
            let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndotv, 5.0);
            let gloss_w = clamp(1.0 - rough * 1.5, 0.05, 1.0);
            surface_rgb = surface_rgb + f_schlick * gloss_w * refl_rad;
        }
    }

    let final_rgb = trace_relight_splat_bvh_radiance(ro, rd, 1e-4, t_opaque, surface_rgb, bias);
    hdr_out[px_idx] = vec4<f32>(final_rgb, 1.0);
}
"#;

// ============================================================================
// Backend 1: Cwbvh8ComputeBackend (Portable Resident Hardware Compute)
// ============================================================================

/// Resident GPU `Cwbvh8` compute ray-tracing backend.
///
/// Reuses GPU storage buffers across frames with zero per-frame allocations in steady state,
/// zero BLAS rebuilds on transform-only edits, bounded 2D/tiled dispatches (`<= 65,535` WGs/axis,
/// `<= 128 MiB` per storage binding), `<= 8` storage buffers per shader stage (WebGPU core limit),
/// and zero forced readbacks in steady-state [`Self::dispatch_direct_lit_resident`].
#[derive(Debug)]
pub struct Cwbvh8ComputeBackend {
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    trace_pipeline: Option<wgpu::ComputePipeline>,
    direct_lit_pipeline: Option<wgpu::ComputePipeline>,
    last_synced_versions: SceneDirtyState,
    cached_snapshot: GpuSceneSnapshot,
    // Resident GPU buffers (6 scene storage buffers + 1..2 I/O storage buffers <= 8 WebGPU limit)
    uniform_buf: Option<ResidentGpuBuffer>,
    instance_buf: Option<ResidentGpuBuffer>,
    material_buf: Option<ResidentGpuBuffer>,
    light_buf: Option<ResidentGpuBuffer>,
    /// Combined `Cwbvh8Node` storage buffer: `[mesh_cwbvh_nodes..., relight_splat_bvh_nodes...]`.
    node_buf: Option<ResidentGpuBuffer>,
    tri_buf: Option<ResidentGpuBuffer>,
    /// Packed `u32` auxiliary slab: `[omm_masks | tets | canopy_splats | prisms | relight_splats]`.
    aux_slab_buf: Option<ResidentGpuBuffer>,
    aux_offsets0: [u32; 4],
    aux_offsets1: [u32; 4],
    cached_relight_splats: Vec<RelightableCausalSplat48>,
    cached_relight_splat_bvh_nodes: Vec<Cwbvh8Node>,
    relight_splat_count: u32,
    relight_splat_bvh_node_count: u32,
    relight_splat_bvh_node_offset: u32,
    max_reflection_bounces: u32,
    ray_buf: Option<ResidentGpuBuffer>,
    hit_buf: Option<ResidentGpuBuffer>,
    hdr_buf: Option<ResidentGpuBuffer>,
    readback_buf: Option<ResidentGpuBuffer>,
    /// 1 uniform + 7 storage bindings (`CWBVH8_LIT_STORAGE_BUFFER_COUNT = 7 <= 8`).
    lit_bg: CachedFixedBindGroup<8>,
    /// 1 uniform + 8 storage bindings (`CWBVH8_TRACE_STORAGE_BUFFER_COUNT = 8 <= 8`).
    trace_bg: CachedFixedBindGroup<9>,
    last_sync_stats: BackendSyncStats,
}

impl Cwbvh8ComputeBackend {
    /// Cumulative bind-group cache statistics across `lit_bg` and `trace_bg`.
    #[must_use]
    pub const fn binding_stats(&self) -> PersistentBindingStats {
        sum_binding_stats(self.lit_bg.stats(), self.trace_bg.stats())
    }

    #[must_use]
    pub fn new(render_device: &WgpuRenderDevice) -> Self {
        let (device, queue) = match (render_device.device(), render_device.queue()) {
            (Some(d), Some(q)) => (Some(d.clone()), Some(q.clone())),
            _ => (None, None),
        };
        Self::from_device_queue(device, queue)
    }

    /// Construct a [`Cwbvh8ComputeBackend`] directly from an existing `wgpu::Device` and `wgpu::Queue`
    /// (or `None` for CPU parity fallback).
    #[must_use]
    pub fn from_device_queue(device: Option<wgpu::Device>, queue: Option<wgpu::Queue>) -> Self {
        let mut this = Self {
            device,
            queue,
            trace_pipeline: None,
            direct_lit_pipeline: None,
            last_synced_versions: SceneDirtyState::default(),
            cached_snapshot: GpuSceneSnapshot::default(),
            uniform_buf: None,
            instance_buf: None,
            material_buf: None,
            light_buf: None,
            node_buf: None,
            tri_buf: None,
            aux_slab_buf: None,
            aux_offsets0: [0; 4],
            aux_offsets1: [0; 4],
            cached_relight_splats: Vec::new(),
            cached_relight_splat_bvh_nodes: Vec::new(),
            relight_splat_count: 0,
            relight_splat_bvh_node_count: 0,
            relight_splat_bvh_node_offset: 0,
            max_reflection_bounces: 1,
            ray_buf: None,
            hit_buf: None,
            hdr_buf: None,
            readback_buf: None,
            lit_bg: CachedFixedBindGroup::new(),
            trace_bg: CachedFixedBindGroup::new(),
            last_sync_stats: BackendSyncStats::default(),
        };
        this.init_pipelines_and_buffers();
        this
    }

    fn init_pipelines_and_buffers(&mut self) {
        let Some(device) = self.device.as_ref() else {
            return;
        };

        let bgl_entry_uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_entry_storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        // 1 uniform + 8 storage buffers == WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE (8).
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays_house_cwbvh8_trace_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                bgl_entry_storage(1, true),
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, true),
                bgl_entry_storage(4, true),
                bgl_entry_storage(5, true),
                bgl_entry_storage(6, true),
                bgl_entry_storage(7, true),
                bgl_entry_storage(8, false),
            ],
        });
        let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays_house_cwbvh8_trace_pl"),
            bind_group_layouts: &[Some(&trace_bgl)],
            immediate_size: 0,
        });

        let trace_src = format!(
            "{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL}\n{WGSL_CWBVH8_TRACE_BATCH_COMPUTE}"
        );
        let trace_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_cwbvh8_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_src.into()),
        });
        self.trace_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_cwbvh8_trace_pipe"),
                layout: Some(&trace_pl),
                module: &trace_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        // 1 uniform + 7 storage buffers <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE (8).
        let lit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays_house_cwbvh8_lit_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                bgl_entry_storage(1, true),
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, true),
                bgl_entry_storage(4, true),
                bgl_entry_storage(5, true),
                bgl_entry_storage(6, true),
                bgl_entry_storage(7, false),
            ],
        });
        let lit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays_house_cwbvh8_lit_pl"),
            bind_group_layouts: &[Some(&lit_bgl)],
            immediate_size: 0,
        });

        let lit_src = format!(
            "{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL}\n{WGSL_CWBVH8_DIRECT_LIT_COMPUTE}"
        );
        let lit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_cwbvh8_direct_lit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(lit_src.into()),
        });
        self.direct_lit_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_cwbvh8_direct_lit_pipe"),
                layout: Some(&lit_pl),
                module: &lit_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let make_storage = |label: &'static str, init: &[u8]| {
            ResidentGpuBuffer::new(device, label, init, wgpu::BufferUsages::STORAGE).ok()
        };
        self.uniform_buf = ResidentGpuBuffer::new(
            device,
            "rh_uniforms",
            bytemuck::bytes_of(&BackendSceneUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        )
        .ok();
        self.instance_buf = make_storage("rh_instances", &[0u8; 192]);
        self.material_buf = make_storage("rh_materials", &[0u8; 64]);
        self.light_buf = make_storage("rh_lights", &[0u8; 48]);
        self.node_buf = make_storage("rh_cwbvh_nodes", &[0u8; 80]);
        self.tri_buf = make_storage("rh_tris", &[0u8; 144]);
        self.aux_slab_buf = make_storage("rh_aux_slab", &[0u8; 64]);
        self.ray_buf = make_storage("rh_ray_batch", &[0u8; 48]);
        self.hit_buf = ResidentGpuBuffer::new(
            device,
            "rh_hit_batch",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.hdr_buf = ResidentGpuBuffer::new(
            device,
            "rh_hdr_out",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.readback_buf = ResidentGpuBuffer::new(
            device,
            "rh_readback",
            &[0u8; 64],
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
        .ok();
    }

    /// Pack `[omm_masks | tets | canopy_splats | prisms | relight_splats]` into `aux_slab_buf`.
    fn upload_aux_slab(
        &mut self,
        snap: &GpuSceneSnapshot,
    ) -> Result<u64, RayBackendError> {
        let mut words: Vec<u32> = Vec::with_capacity(
            snap.cwbvh_omm_masks.len() * 2
                + snap.tet_rest_transforms.len() * 16
                + snap.gaussian_splats.len() * 12
                + snap.holo_prisms.len() * 16
                + self.cached_relight_splats.len() * 12
                + 4,
        );
        let omm_off = words.len() as u32;
        words.extend_from_slice(bytemuck::cast_slice(&snap.cwbvh_omm_masks));
        let tet_off = words.len() as u32;
        words.extend_from_slice(bytemuck::cast_slice(&snap.tet_rest_transforms));
        let splat_off = words.len() as u32;
        words.extend_from_slice(bytemuck::cast_slice(&snap.gaussian_splats));
        let prism_off = words.len() as u32;
        words.extend_from_slice(bytemuck::cast_slice(&snap.holo_prisms));
        let relight_off = words.len() as u32;
        words.extend_from_slice(bytemuck::cast_slice(&self.cached_relight_splats));
        if words.is_empty() {
            words.extend_from_slice(&[0u32; 4]);
        }

        self.aux_offsets0 = [omm_off, tet_off, splat_off, prism_off];
        self.aux_offsets1 = [
            relight_off,
            snap.tet_rest_transforms.len() as u32,
            snap.holo_prisms.len() as u32,
            0,
        ];

        let mut uploaded = 0u64;
        if let (Some(device), Some(queue), Some(buf)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.aux_slab_buf.as_mut(),
        ) {
            uploaded = buf.upload(device, queue, bytemuck::cast_slice(&words))?.1;
        }
        Ok(uploaded)
    }

    /// Update only the `tet_rest_transforms` subrange inside `aux_slab_buf` on transform-only
    /// scene edits, preserving the rest of the packed slab (e.g. static splats/OMM/prisms).
    /// Skips upload entirely when there are no tet transforms.
    fn upload_aux_slab_tets_only(
        &mut self,
        snap: &GpuSceneSnapshot,
    ) -> Result<u64, RayBackendError> {
        let new_tet_count = snap.tet_rest_transforms.len() as u32;
        if new_tet_count == 0 {
            if self.aux_offsets1[1] != 0 {
                self.aux_offsets1[1] = 0;
            }
            return Ok(0);
        }
        if new_tet_count != self.aux_offsets1[1] {
            return self.upload_aux_slab(snap);
        }
        let tet_bytes: &[u8] = bytemuck::cast_slice(&snap.tet_rest_transforms);
        let byte_offset = u64::from(self.aux_offsets0[1]) * 4;
        if let (Some(queue), Some(buf)) = (self.queue.as_ref(), self.aux_slab_buf.as_ref()) {
            if byte_offset + tet_bytes.len() as u64 <= buf.capacity_bytes {
                queue.write_buffer(&buf.buffer, byte_offset, tet_bytes);
                return Ok(tet_bytes.len() as u64);
            }
        }
        self.upload_aux_slab(snap)
    }

    /// Upload combined `[mesh_cwbvh_nodes..., relight_splat_bvh_nodes...]` into `node_buf`.
    fn upload_combined_cwbvh_nodes(
        &mut self,
        mesh_nodes: &[Cwbvh8Node],
    ) -> Result<u64, RayBackendError> {
        self.relight_splat_bvh_node_offset = mesh_nodes.len() as u32;
        let mut combined =
            Vec::with_capacity((mesh_nodes.len() + self.cached_relight_splat_bvh_nodes.len()).max(1));
        combined.extend_from_slice(mesh_nodes);
        combined.extend_from_slice(&self.cached_relight_splat_bvh_nodes);
        if combined.is_empty() {
            combined.push(Cwbvh8Node::default());
        }
        let mut uploaded = 0u64;
        if let (Some(device), Some(queue), Some(buf)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.node_buf.as_mut(),
        ) {
            uploaded = buf
                .upload(device, queue, bytemuck::cast_slice(&combined))?
                .1;
        }
        Ok(uploaded)
    }

    /// Total resident GPU storage capacity in bytes currently held by this backend.
    #[must_use]
    pub fn resident_storage_bytes(&self) -> u64 {
        [
            &self.instance_buf,
            &self.material_buf,
            &self.light_buf,
            &self.node_buf,
            &self.tri_buf,
            &self.aux_slab_buf,
            &self.ray_buf,
            &self.hit_buf,
            &self.hdr_buf,
        ]
        .iter()
        .filter_map(|b| b.as_ref().map(|buf| buf.capacity_bytes))
        .sum()
    }

    /// Build a resident 8-wide `Cwbvh8` BVH8 over live [`RelightableCausalSplat48`] ellipsoids
    /// and upload both reordered splats (into `aux_slab_buf`) and 80-byte [`Cwbvh8Node`]s
    /// (appended in `node_buf`) into GPU VRAM.
    pub fn sync_relightable_causal_splats(
        &mut self,
        splats: &[RelightableCausalSplat48],
    ) -> Result<BackendSyncStats, RayBackendError> {
        let (bvh_nodes, reordered_splats) = build_relightable_splat_cwbvh8(splats);
        self.relight_splat_count = reordered_splats.len() as u32;
        self.relight_splat_bvh_node_count = bvh_nodes.len() as u32;
        self.cached_relight_splats = reordered_splats;
        self.cached_relight_splat_bvh_nodes = bvh_nodes;

        let mesh_nodes = self.cached_snapshot.cwbvh_nodes.clone();
        let snap = self.cached_snapshot.clone();
        let mut bytes_uploaded = 0u64;
        bytes_uploaded += self.upload_aux_slab(&snap)?;
        bytes_uploaded += self.upload_combined_cwbvh_nodes(&mesh_nodes)?;

        Ok(BackendSyncStats {
            backend_used: RayBackendKind::ComputeCwbvh8,
            blas_rebuilt: true,
            tlas_updated: true,
            blas_count: self.cached_snapshot.mesh_slices.len() as u32
                + u32::from(!splats.is_empty()),
            instance_count: self.cached_snapshot.instances.len() as u32,
            bytes_uploaded,
        })
    }

    /// Pack live advected [`CausalGaussianSplat`]s on GPU via [`CausalSplatBvhBridge`]
    /// (`WGSL_PACK_RELEASABLE_CAUSAL_SPLATS`) and sync their [`RelightableCausalSplat48`] BVH8
    /// leaves directly into this [`Cwbvh8ComputeBackend`].
    pub fn sync_causal_splats_with_bridge(
        &mut self,
        bridge: &mut CausalSplatBvhBridge,
        splats: &[CausalGaussianSplat],
        pack_u: &CausalSplatBvhPackUniforms,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let packed =
            if let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) {
                bridge
                    .pack_slice(device, queue, splats, pack_u)
                    .map_err(|e| RayBackendError::ReadbackFailed(format!("{e}")))?
            } else {
                pack_causal_splats_to_bvh_leaves_cpu(splats, pack_u)
            };
        self.sync_relightable_causal_splats(&packed.relightable_splats)
    }

    /// Pack a live GPU-resident `CausalGaussianSplat` buffer via [`CausalSplatBvhBridge`]
    /// (`WGSL_PACK_RELEASABLE_CAUSAL_SPLATS`) and sync its [`RelightableCausalSplat48`] BVH8 leaves.
    pub fn sync_causal_splat_buffer_with_bridge(
        &mut self,
        bridge: &mut CausalSplatBvhBridge,
        live_splat_buf: &wgpu::Buffer,
        pack_u: &CausalSplatBvhPackUniforms,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) else {
            return Ok(BackendSyncStats::default());
        };
        let packed = bridge
            .pack_from_gpu_buffer(device, queue, live_splat_buf, pack_u)
            .map_err(|e| RayBackendError::ReadbackFailed(format!("{e}")))?;
        self.sync_relightable_causal_splats(&packed.relightable_splats)
    }

    fn populate_cwbvh8_uniforms(
        &self,
        config: &DirectLightingConfig,
        tile: ImageTileRect,
    ) -> BackendSceneUniforms {
        let mut uniforms = build_scene_uniforms(config, &self.cached_snapshot);
        uniforms.counts0[0] = tile.width;
        uniforms.counts0[1] = tile.height;
        uniforms.counts2 = [
            self.relight_splat_count,
            self.relight_splat_bvh_node_count,
            self.max_reflection_bounces,
            self.relight_splat_bvh_node_offset,
        ];
        uniforms.tile_rect = [tile.origin_x, tile.origin_y, config.width, config.height];
        uniforms.aux_offsets0 = self.aux_offsets0;
        uniforms.aux_offsets1 = self.aux_offsets1;
        uniforms
    }

    fn dispatch_lit_tile_internal(
        &mut self,
        config: &DirectLightingConfig,
        tile: ImageTileRect,
        bound_hdr_bytes: u64,
    ) -> Result<[u32; 2], RayBackendError> {
        let (Some(device), Some(queue), Some(pipe)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.direct_lit_pipeline.as_ref(),
        ) else {
            return Ok([0, 0]);
        };

        let uniforms = self.populate_cwbvh8_uniforms(config, tile);
        if let Some(ubuf) = self.uniform_buf.as_mut() {
            ubuf.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
        }

        let lit_keys = [
            self.uniform_buf.as_ref().unwrap().binding_key(),
            self.instance_buf.as_ref().unwrap().binding_key(),
            self.material_buf.as_ref().unwrap().binding_key(),
            self.light_buf.as_ref().unwrap().binding_key(),
            self.node_buf.as_ref().unwrap().binding_key(),
            self.tri_buf.as_ref().unwrap().binding_key(),
            self.aux_slab_buf.as_ref().unwrap().binding_key(),
            self.hdr_buf
                .as_ref()
                .unwrap()
                .binding_key_with_size(bound_hdr_bytes),
        ];
        let uniform_buf = &self.uniform_buf.as_ref().unwrap().buffer;
        let instance_buf = &self.instance_buf.as_ref().unwrap().buffer;
        let material_buf = &self.material_buf.as_ref().unwrap().buffer;
        let light_buf = &self.light_buf.as_ref().unwrap().buffer;
        let node_buf = &self.node_buf.as_ref().unwrap().buffer;
        let tri_buf = &self.tri_buf.as_ref().unwrap().buffer;
        let aux_slab_buf = &self.aux_slab_buf.as_ref().unwrap().buffer;
        let hdr_buf = &self.hdr_buf.as_ref().unwrap().buffer;
        let bg = self.lit_bg.get_or_rebuild(&lit_keys, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rh_cwbvh8_lit_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: instance_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: material_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: light_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: node_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tri_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: aux_slab_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: hdr_buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(bound_hdr_bytes),
                        }),
                    },
                ],
            })
        });

        let [wx, wy] = tile.workgroups;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_cwbvh8_lit_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_cwbvh8_lit_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        queue.submit(Some(encoder.finish()));
        Ok([wx, wy])
    }

    /// Steady-state GPU dispatch with **zero forced CPU readbacks**, automatically tile-chunked
    /// under [`MAX_SAFE_STORAGE_BINDING_BYTES`] (`128 MiB`) when needed.
    pub fn dispatch_direct_lit_resident(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<RayBackendTelemetry, RayBackendError> {
        let t0 = Instant::now();
        let plan = plan_image_tile_chunks(
            config.width,
            config.height,
            16,
            MAX_SAFE_STORAGE_BINDING_BYTES,
        )?;
        let Some(device) = self.device.as_ref() else {
            return Ok(RayBackendTelemetry {
                backend_used: RayBackendKind::ComputeCwbvh8,
                hardware_gpu: false,
                ray_query_supported: false,
                fallback_reason: Some("No hardware wgpu::Device available".to_string()),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                ..Default::default()
            });
        };
        if self.queue.is_none() || self.direct_lit_pipeline.is_none() {
            return Ok(RayBackendTelemetry::default());
        }

        let bound_hdr_bytes = plan.max_tile_bytes.max(16);
        if let Some(hdr_buf) = self.hdr_buf.as_mut() {
            hdr_buf.ensure_capacity(device, bound_hdr_bytes)?;
        }

        let mut last_wg = [0u32; 2];
        for &tile in &plan.tiles {
            last_wg = self.dispatch_lit_tile_internal(config, tile, bound_hdr_bytes)?;
        }

        Ok(RayBackendTelemetry {
            backend_used: RayBackendKind::ComputeCwbvh8,
            hardware_gpu: true,
            ray_query_supported: false,
            fallback_reason: None,
            blas_builds: u32::from(self.last_sync_stats.blas_rebuilt),
            tlas_updates: u32::from(self.last_sync_stats.tlas_updated),
            dispatch_workgroups: [last_wg[0], last_wg[1], plan.tiles.len() as u32],
            resident_storage_bytes: self.resident_storage_bytes(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Render a direct-lit linear HDR frame using tile chunks bounded by `max_binding_bytes`
    /// (clamped to [`MAX_SAFE_STORAGE_BINDING_BYTES`]), producing bit-exact parity vs single-tile.
    pub fn render_direct_lit_hdr_with_binding_limit(
        &mut self,
        config: &DirectLightingConfig,
        max_binding_bytes: u64,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        let t0 = Instant::now();
        let cap = max_binding_bytes.min(MAX_SAFE_STORAGE_BINDING_BYTES);
        let plan = plan_image_tile_chunks(config.width, config.height, 16, cap)?;

        if self.device.is_none()
            || self.queue.is_none()
            || self.direct_lit_pipeline.is_none()
        {
            return Ok(BackendRenderOutput {
                width: config.width,
                height: config.height,
                linear_hdr_rgba32f: render_direct_lit_cpu(&self.cached_snapshot, config),
                telemetry: RayBackendTelemetry {
                    backend_used: RayBackendKind::ComputeCwbvh8,
                    hardware_gpu: false,
                    ray_query_supported: false,
                    fallback_reason: Some("No hardware wgpu::Device available".to_string()),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    ..Default::default()
                },
            });
        }

        let bound_hdr_bytes = plan.max_tile_bytes.max(16);
        if let (Some(device), Some(hdr_buf)) = (self.device.as_ref(), self.hdr_buf.as_mut()) {
            hdr_buf.ensure_capacity(device, bound_hdr_bytes)?;
        }

        let mut last_wg = [0u32; 2];
        let linear_hdr_rgba32f = if plan.tiles.len() == 1 {
            let tile = plan.tiles[0];
            last_wg = self.dispatch_lit_tile_internal(config, tile, bound_hdr_bytes)?;
            let pixel_count = (tile.width as usize) * (tile.height as usize);
            Self::readback_buffer_vec::<[f32; 4]>(
                self.device.as_ref().unwrap(),
                self.queue.as_ref().unwrap(),
                &self.hdr_buf.as_ref().unwrap().buffer,
                self.readback_buf.as_mut().unwrap(),
                pixel_count,
            )?
        } else {
            let full_w = config.width as usize;
            let full_h = config.height as usize;
            let mut full_pixels = vec![[0.0f32; 4]; full_w * full_h];
            for &tile in &plan.tiles {
                last_wg = self.dispatch_lit_tile_internal(config, tile, bound_hdr_bytes)?;
                let tile_pixels = Self::readback_buffer_vec::<[f32; 4]>(
                    self.device.as_ref().unwrap(),
                    self.queue.as_ref().unwrap(),
                    &self.hdr_buf.as_ref().unwrap().buffer,
                    self.readback_buf.as_mut().unwrap(),
                    (tile.width as usize) * (tile.height as usize),
                )?;
                let tw = tile.width as usize;
                let ox = tile.origin_x as usize;
                let oy = tile.origin_y as usize;
                for row in 0..tile.height as usize {
                    let src_start = row * tw;
                    let dst_start = (oy + row) * full_w + ox;
                    full_pixels[dst_start..dst_start + tw]
                        .copy_from_slice(&tile_pixels[src_start..src_start + tw]);
                }
            }
            full_pixels
        };

        Ok(BackendRenderOutput {
            width: config.width,
            height: config.height,
            linear_hdr_rgba32f,
            telemetry: RayBackendTelemetry {
                backend_used: RayBackendKind::ComputeCwbvh8,
                hardware_gpu: true,
                ray_query_supported: false,
                fallback_reason: None,
                blas_builds: u32::from(self.last_sync_stats.blas_rebuilt),
                tlas_updates: u32::from(self.last_sync_stats.tlas_updated),
                dispatch_workgroups: [last_wg[0], last_wg[1], plan.tiles.len() as u32],
                resident_storage_bytes: self.resident_storage_bytes(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }

    fn readback_buffer_vec<T: Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        readback: &mut ResidentGpuBuffer,
        count: usize,
    ) -> Result<Vec<T>, RayBackendError> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        readback.ensure_capacity(device, byte_len)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_readback_enc"),
        });
        enc.copy_buffer_to_buffer(src, 0, &readback.buffer, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let slice = readback.buffer.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RayBackendError::ReadbackFailed(e.to_string()))?
            .map_err(|e| RayBackendError::ReadbackFailed(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RayBackendError::ReadbackFailed(format!("{e:?}")))?;
        let out: Vec<T> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.buffer.unmap();
        Ok(out)
    }
}

impl RayBackend for Cwbvh8ComputeBackend {
    fn kind(&self) -> RayBackendKind {
        RayBackendKind::ComputeCwbvh8
    }

    fn is_hardware_accelerated(&self) -> bool {
        self.device.is_some() && self.direct_lit_pipeline.is_some()
    }

    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let new_versions = scene.versions();
        if new_versions == self.last_synced_versions
            && self.cached_snapshot.versions == new_versions
        {
            let stats = BackendSyncStats {
                backend_used: RayBackendKind::ComputeCwbvh8,
                blas_rebuilt: false,
                tlas_updated: false,
                blas_count: self.cached_snapshot.mesh_slices.len() as u32,
                instance_count: self.cached_snapshot.instances.len() as u32,
                bytes_uploaded: 0,
            };
            self.last_sync_stats = stats;
            return Ok(stats);
        }

        let struct_changed = new_versions.needs_structure_rebuild(self.last_synced_versions)
            || self.last_synced_versions == SceneDirtyState::default();
        let xf_changed = new_versions.needs_transform_update(self.last_synced_versions);
        let mat_changed = new_versions.needs_material_update(self.last_synced_versions);
        let light_changed = new_versions.needs_light_rebuild(self.last_synced_versions);

        let snap = scene.compile_snapshot();
        let mut bytes_uploaded = 0u64;

        if let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) {
            if struct_changed || xf_changed {
                let dummy = [GpuInstanceRecord::default()];
                let data = if snap.instances.is_empty() {
                    &dummy[..]
                } else {
                    &snap.instances[..]
                };
                if let Some(buf) = self.instance_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
                }
            }
            if struct_changed || mat_changed {
                let dummy = [GpuMaterialDesc::default()];
                let data = if snap.materials.is_empty() {
                    &dummy[..]
                } else {
                    &snap.materials[..]
                };
                if let Some(buf) = self.material_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
                }
            }
            if struct_changed || light_changed {
                let dummy = [RaysHouseLight::default()];
                let data = if snap.lights.is_empty() {
                    &dummy[..]
                } else {
                    &snap.lights[..]
                };
                if let Some(buf) = self.light_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
                }
            }
            if struct_changed {
                let dummy_t = [GpuPathTriangle::default()];
                let t_data = if snap.cwbvh_tris.is_empty() {
                    &dummy_t[..]
                } else {
                    &snap.cwbvh_tris[..]
                };
                if let Some(buf) = self.tri_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(t_data))?.1;
                }
            }
        }
        if struct_changed {
            bytes_uploaded += self.upload_combined_cwbvh_nodes(&snap.cwbvh_nodes)?;
            bytes_uploaded += self.upload_aux_slab(&snap)?;
        } else if xf_changed {
            bytes_uploaded += self.upload_aux_slab_tets_only(&snap)?;
        }

        let stats = BackendSyncStats {
            backend_used: RayBackendKind::ComputeCwbvh8,
            blas_rebuilt: struct_changed,
            tlas_updated: struct_changed || xf_changed,
            blas_count: snap.mesh_slices.len() as u32,
            instance_count: snap.instances.len() as u32,
            bytes_uploaded,
        };
        self.cached_snapshot = snap;
        self.last_synced_versions = new_versions;
        self.last_sync_stats = stats;
        Ok(stats)
    }

    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError> {
        if rays.is_empty() {
            return Ok(Vec::new());
        }
        let (Some(device), Some(queue), Some(pipe)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.trace_pipeline.as_ref(),
        ) else {
            return Ok(rays
                .iter()
                .map(|r| trace_snapshot_cpu(&self.cached_snapshot, r))
                .collect());
        };

        let mut all_hits = Vec::with_capacity(rays.len());
        for chunk in rays.chunks(MAX_RAYS_PER_BATCH) {
            let ray_bytes = bytemuck::cast_slice(chunk);
            if let Some(rb) = self.ray_buf.as_mut() {
                rb.upload(device, queue, ray_bytes)?;
            }
            let hit_bytes = (chunk.len() * std::mem::size_of::<RayHitResult>()) as u64;
            if let Some(hb) = self.hit_buf.as_mut() {
                hb.ensure_capacity(device, hit_bytes)?;
            }

            let mut uniforms =
                build_scene_uniforms(&DirectLightingConfig::default(), &self.cached_snapshot);
            uniforms.counts0[0] = chunk.len() as u32;
            uniforms.counts0[1] = 1;
            uniforms.counts2 = [
                self.relight_splat_count,
                self.relight_splat_bvh_node_count,
                self.max_reflection_bounces,
                self.relight_splat_bvh_node_offset,
            ];
            uniforms.aux_offsets0 = self.aux_offsets0;
            uniforms.aux_offsets1 = self.aux_offsets1;
            if let Some(ub) = self.uniform_buf.as_mut() {
                ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
            }

            let trace_keys = [
                self.uniform_buf.as_ref().unwrap().binding_key(),
                self.instance_buf.as_ref().unwrap().binding_key(),
                self.material_buf.as_ref().unwrap().binding_key(),
                self.light_buf.as_ref().unwrap().binding_key(),
                self.node_buf.as_ref().unwrap().binding_key(),
                self.tri_buf.as_ref().unwrap().binding_key(),
                self.aux_slab_buf.as_ref().unwrap().binding_key(),
                self.ray_buf.as_ref().unwrap().binding_key(),
                self.hit_buf.as_ref().unwrap().binding_key(),
            ];
            let uniform_buf = &self.uniform_buf.as_ref().unwrap().buffer;
            let instance_buf = &self.instance_buf.as_ref().unwrap().buffer;
            let material_buf = &self.material_buf.as_ref().unwrap().buffer;
            let light_buf = &self.light_buf.as_ref().unwrap().buffer;
            let node_buf = &self.node_buf.as_ref().unwrap().buffer;
            let tri_buf = &self.tri_buf.as_ref().unwrap().buffer;
            let aux_slab_buf = &self.aux_slab_buf.as_ref().unwrap().buffer;
            let ray_buf = &self.ray_buf.as_ref().unwrap().buffer;
            let hit_buf = &self.hit_buf.as_ref().unwrap().buffer;
            let bg = self.trace_bg.get_or_rebuild(&trace_keys, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_cwbvh8_trace_bg"),
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: instance_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: material_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: light_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: node_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: tri_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: aux_slab_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: ray_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: hit_buf.as_entire_binding(),
                        },
                    ],
                })
            });

            let (wx, wy) = compute_2d_dispatch_dims(chunk.len() as u32, 64);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_cwbvh8_trace_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_cwbvh8_trace_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));

            let hits = Self::readback_buffer_vec::<RayHitResult>(
                device,
                queue,
                &self.hit_buf.as_ref().unwrap().buffer,
                self.readback_buf.as_mut().unwrap(),
                chunk.len(),
            )?;
            all_hits.extend(hits);
        }
        Ok(all_hits)
    }

    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        self.render_direct_lit_hdr_with_binding_limit(config, MAX_SAFE_STORAGE_BINDING_BYTES)
    }
}

// ============================================================================
// Backend 2: WgpuRayQueryBackend (`EXPERIMENTAL_RAY_QUERY` + Clean Fallback)
// ============================================================================

const WGSL_RAY_QUERY_COMMON: &str = r#"
enable wgpu_ray_query;
"#;

const WGSL_RAY_QUERY_BINDINGS_AND_FUNCS: &str = r#"
struct RayQueryInstanceMeta {
    raw_tri_offset: u32,
    raw_tri_count: u32,
    material_slot: u32,
    flags: u32,
    leaf_kind: u32,
    splat_or_prism_offset: u32,
    splat_or_prism_count: u32,
    tet_offset: u32,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterialDesc>;
@group(0) @binding(4) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(5) var<storage, read> raw_tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> instances: array<GpuInstanceRecord>;

struct HwTraceHit {
    t: f32,
    inst_slot: u32,
    prim_idx: u32,
    bary_u: f32,
    bary_v: f32,
    world_n: vec3<f32>,
    leaf_kind: u32,
};

fn rq_trace_closest(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> HwTraceHit {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let committed = rayQueryGetCommittedIntersection(&rq);
    if (committed.kind == 0u) {
        return HwTraceHit(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
    }
    let inst_slot = committed.instance_custom_data;
    let imeta = inst_meta[inst_slot];
    let tri_idx = imeta.raw_tri_offset + committed.primitive_index;
    let tri = raw_tris[tri_idx];
    let bu = committed.barycentrics.x;
    let bv = committed.barycentrics.y;
    let bw = 1.0 - bu - bv;
    let local_n = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
    let inst = instances[inst_slot];
    let world_n = xf_normal_inv_transpose(inst.world_to_local, local_n);
    return HwTraceHit(
        committed.t,
        inst_slot,
        committed.primitive_index,
        bu,
        bv,
        world_n,
        imeta.leaf_kind,
    );
}

fn rq_trace_shadow(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let committed = rayQueryGetCommittedIntersection(&rq);
    return committed.kind != 0u;
}
"#;

const WGSL_RAY_QUERY_TRACE_BATCH_COMPUTE: &str = r#"
@group(0) @binding(8) var<storage, read> ray_batch: array<RayQueryDesc>;
@group(0) @binding(9) var<storage, read_write> hit_batch: array<RayHitResult>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    let total = u.counts0.x;
    if (idx >= total) {
        return;
    }
    let ray = ray_batch[idx];
    let h = rq_trace_closest(ray.origin_tmin.xyz, ray.dir_tmax.xyz, ray.origin_tmin.w, ray.dir_tmax.w);
    if (h.t < 0.0) {
        hit_batch[idx] = RayHitResult(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        return;
    }
    let imeta = inst_meta[h.inst_slot];
    let mat = materials[imeta.material_slot];
    let world_p = ray.origin_tmin.xyz + ray.dir_tmax.xyz * h.t;
    hit_batch[idx] = RayHitResult(
        vec4<f32>(world_p, h.t),
        vec4<f32>(h.world_n, bitcast<f32>(h.inst_slot)),
        vec4<f32>(h.bary_u, h.bary_v, bitcast<f32>(h.prim_idx), bitcast<f32>(h.leaf_kind)),
        vec4<f32>(mat.albedo_opacity.rgb, mat.pbr_params.x),
    );
}
"#;

const WGSL_RAY_QUERY_DIRECT_LIT_COMPUTE: &str = r#"
@group(0) @binding(8) var<storage, read_write> hdr_out: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_w = u.counts0.x;
    let tile_h = u.counts0.y;
    if (gid.x >= tile_w || gid.y >= tile_h) {
        return;
    }
    let px_idx = gid.y * tile_w + gid.x;
    let full_x = u.tile_rect.x + gid.x;
    let full_y = u.tile_rect.y + gid.y;
    let full_w = max(u.tile_rect.z, tile_w);
    let full_h = max(u.tile_rect.w, tile_h);
    let ro = u.cam_pos_bias.xyz;
    let rd = generate_primary_ray(full_x, full_y, full_w, full_h);
    let bias = max(u.cam_pos_bias.w, 1e-4);

    let hit = rq_trace_closest(ro, rd, 1e-4, 1e6);
    if (hit.t < 0.0) {
        hdr_out[px_idx] = vec4<f32>(u.ambient_pad.rgb, 1.0);
        return;
    }

    let imeta = inst_meta[hit.inst_slot];
    let mat = materials[imeta.material_slot];
    let world_p = ro + rd * hit.t;
    var world_n = hit.world_n;
    if (dot(world_n, -rd) < 0.0) {
        world_n = -world_n;
    }

    var accum = mat.emissive_power.rgb + mat.albedo_opacity.rgb * u.ambient_pad.rgb;
    let light_count = u.counts0.w;
    let view_dir = -rd;

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = lights[li];
        let kind = u32(round(light.dir_kind.w));
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var l_dist = 1000.0;
        var rad = light.color_power.rgb;

        if (kind == 1u) {
            l_dir = normalize(-light.dir_kind.xyz);
            l_dist = 1e5;
        } else {
            let to_l = light.pos_radius.xyz - world_p;
            let d2 = max(dot(to_l, to_l), 1e-4);
            l_dist = sqrt(d2);
            l_dir = to_l / l_dist;
            if (kind == 3u) {
                let emit_n = normalize(light.dir_kind.xyz);
                let cos_emit = max(dot(emit_n, -l_dir), 0.0);
                let area_est = max(light.color_power.w / max(PI * (0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z), 1e-5), 1e-4);
                rad = rad * ((cos_emit * area_est) / d2);
            } else {
                rad = rad / d2;
            }
        }

        let ndotl = dot(world_n, l_dir);
        if (ndotl > 0.0) {
            let shadow_ro = world_p + world_n * bias;
            let shadow_tmax = max(l_dist - bias * 2.0, bias);
            if (!rq_trace_shadow(shadow_ro, l_dir, bias, shadow_tmax)) {
                let brdf = eval_ggx_brdf(
                    world_n,
                    view_dir,
                    l_dir,
                    mat.albedo_opacity.rgb,
                    mat.pbr_params.x,
                    mat.pbr_params.y,
                );
                accum = accum + brdf * rad;
            }
        }
    }

    hdr_out[px_idx] = vec4<f32>(accum, 1.0);
}
"#;

struct HardwareBlasEntry {
    blas: wgpu::Blas,
    _vertex_buf: wgpu::Buffer,
    _vertex_count: u32,
}

/// Hardware ray-query backend (`wgpu::Features::EXPERIMENTAL_RAY_QUERY`).
///
/// Single-device-first: checks whether `WgpuRenderDevice::device()` already has
/// `EXPERIMENTAL_RAY_QUERY` enabled. When supported (Metal RT / DX12 / Vulkan), builds
/// hardware BLAS/TLAS acceleration structures via `device.create_blas` / `device.create_tlas`
/// on that shared device and executes `enable wgpu_ray_query;` WGSL shaders without ever
/// eagerly building [`Cwbvh8ComputeBackend`]. When unavailable, never silently spawns a second
/// `wgpu::Device`; instead, either fails explicitly via [`Self::try_new_strict`] or lazily
/// initializes [`Cwbvh8ComputeBackend`] on first fallback use with explicit `fallback_reason`.
pub struct WgpuRayQueryBackend {
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    ray_query_supported: bool,
    fallback_reason: Option<String>,
    fallback_device: Option<(wgpu::Device, wgpu::Queue)>,
    fallback_compute: Option<Cwbvh8ComputeBackend>,
    trace_pipeline: Option<wgpu::ComputePipeline>,
    direct_lit_pipeline: Option<wgpu::ComputePipeline>,
    blas_entries: Vec<Option<HardwareBlasEntry>>,
    tlas: Option<wgpu::Tlas>,
    tlas_capacity: u32,
    tlas_resource_id: u64,
    tlas_gen: u64,
    last_synced_versions: SceneDirtyState,
    cached_snapshot: GpuSceneSnapshot,
    uniform_buf: Option<ResidentGpuBuffer>,
    inst_meta_buf: Option<ResidentGpuBuffer>,
    instance_buf: Option<ResidentGpuBuffer>,
    material_buf: Option<ResidentGpuBuffer>,
    light_buf: Option<ResidentGpuBuffer>,
    raw_tri_buf: Option<ResidentGpuBuffer>,
    raw_omm_buf: Option<ResidentGpuBuffer>,
    ray_buf: Option<ResidentGpuBuffer>,
    hit_buf: Option<ResidentGpuBuffer>,
    hdr_buf: Option<ResidentGpuBuffer>,
    readback_buf: Option<ResidentGpuBuffer>,
    trace_bg: CachedFixedBindGroup<10>,
    lit_bg: CachedFixedBindGroup<9>,
    last_sync_stats: BackendSyncStats,
}

impl std::fmt::Debug for WgpuRayQueryBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuRayQueryBackend")
            .field("ray_query_supported", &self.ray_query_supported)
            .field("fallback_reason", &self.fallback_reason)
            .field("fallback_initialized", &self.fallback_compute.is_some())
            .field("blas_count", &self.blas_entries.len())
            .field("tlas_capacity", &self.tlas_capacity)
            .finish()
    }
}

impl WgpuRayQueryBackend {
    /// Probe [`WgpuRenderDevice`] (single-device-first) for `EXPERIMENTAL_RAY_QUERY`.
    ///
    /// Never spawns a second `wgpu::Device`/`wgpu::Queue` and never eagerly constructs
    /// [`Cwbvh8ComputeBackend`]; compute fallback is initialized lazily only if needed.
    #[must_use]
    pub fn new(render_device: &WgpuRenderDevice) -> Self {
        let adapter_has_rq = render_device
            .adapter()
            .is_some_and(|a| a.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        Self::from_device_queue(
            render_device.device().cloned(),
            render_device.queue().cloned(),
            adapter_has_rq,
        )
    }

    /// Strictly construct a hardware ray-query backend on `render_device`'s existing device.
    ///
    /// Returns [`RayBackendError::RayQueryUnsupported`] instead of falling back or spawning
    /// a second `wgpu::Device` when `EXPERIMENTAL_RAY_QUERY` is not enabled on `render_device`.
    pub fn try_new_strict(render_device: &WgpuRenderDevice) -> Result<Self, RayBackendError> {
        let backend = Self::new(render_device);
        if backend.ray_query_supported {
            Ok(backend)
        } else {
            Err(RayBackendError::RayQueryUnsupported(
                backend
                    .fallback_reason
                    .unwrap_or_else(|| "EXPERIMENTAL_RAY_QUERY unavailable".to_string()),
            ))
        }
    }

    /// Construct a [`WgpuRayQueryBackend`] from an existing `(device, queue)` pair
    /// (single-device-first, lazy compute fallback).
    #[must_use]
    pub fn from_device_queue(
        device: Option<wgpu::Device>,
        queue: Option<wgpu::Queue>,
        adapter_has_ray_query: bool,
    ) -> Self {
        let mut device_opt = None;
        let mut queue_opt = None;
        let mut fallback_device = None;
        let mut supported = false;
        let mut reason = None;

        match (device, queue) {
            (Some(dev), Some(q)) => {
                if dev
                    .features()
                    .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
                {
                    device_opt = Some(dev);
                    queue_opt = Some(q);
                    supported = true;
                } else {
                    fallback_device = Some((dev, q));
                    reason = Some(if adapter_has_ray_query {
                        "WgpuRenderDevice lacks wgpu::Features::EXPERIMENTAL_RAY_QUERY (adapter supports it; single-device-first mode avoids spawning a second wgpu::Device)".to_string()
                    } else {
                        "WgpuRenderDevice lacks wgpu::Features::EXPERIMENTAL_RAY_QUERY".to_string()
                    });
                }
            }
            _ => {
                reason = Some("No hardware wgpu::Device available".to_string());
            }
        }

        let mut this = Self {
            device: device_opt,
            queue: queue_opt,
            ray_query_supported: supported,
            fallback_reason: reason,
            fallback_device,
            fallback_compute: None,
            trace_pipeline: None,
            direct_lit_pipeline: None,
            blas_entries: Vec::new(),
            tlas: None,
            tlas_capacity: 0,
            tlas_resource_id: next_resident_buffer_id(),
            tlas_gen: 0,
            last_synced_versions: SceneDirtyState::default(),
            cached_snapshot: GpuSceneSnapshot::default(),
            uniform_buf: None,
            inst_meta_buf: None,
            instance_buf: None,
            material_buf: None,
            light_buf: None,
            raw_tri_buf: None,
            raw_omm_buf: None,
            ray_buf: None,
            hit_buf: None,
            hdr_buf: None,
            readback_buf: None,
            trace_bg: CachedFixedBindGroup::new(),
            lit_bg: CachedFixedBindGroup::new(),
            last_sync_stats: BackendSyncStats::default(),
        };
        if supported {
            this.init_hw_pipelines();
        }
        this
    }

    /// Strict variant of [`Self::from_device_queue`] that returns an explicit capability error
    /// instead of falling back when `EXPERIMENTAL_RAY_QUERY` is absent.
    pub fn try_from_device_queue_strict(
        device: Option<wgpu::Device>,
        queue: Option<wgpu::Queue>,
    ) -> Result<Self, RayBackendError> {
        let backend = Self::from_device_queue(device, queue, false);
        if backend.ray_query_supported {
            Ok(backend)
        } else {
            Err(RayBackendError::RayQueryUnsupported(
                backend
                    .fallback_reason
                    .unwrap_or_else(|| "EXPERIMENTAL_RAY_QUERY unavailable".to_string()),
            ))
        }
    }

    /// Whether the lazy [`Cwbvh8ComputeBackend`] fallback has been initialized.
    #[must_use]
    pub const fn has_fallback_initialized(&self) -> bool {
        self.fallback_compute.is_some()
    }

    fn ensure_fallback_compute(&mut self) -> &mut Cwbvh8ComputeBackend {
        if self.fallback_compute.is_none() {
            let (dev, q) = match self.fallback_device.as_ref() {
                Some((d, q)) => (Some(d.clone()), Some(q.clone())),
                None => (None, None),
            };
            self.fallback_compute = Some(Cwbvh8ComputeBackend::from_device_queue(dev, q));
        }
        self.fallback_compute
            .as_mut()
            .expect("fallback_compute was just initialized")
    }

    /// Cumulative bind-group cache statistics across hardware RT and fallback compute paths.
    #[must_use]
    pub fn binding_stats(&self) -> PersistentBindingStats {
        let hw = sum_binding_stats(self.trace_bg.stats(), self.lit_bg.stats());
        let fb = self
            .fallback_compute
            .as_ref()
            .map_or_else(PersistentBindingStats::default, Cwbvh8ComputeBackend::binding_stats);
        sum_binding_stats(hw, fb)
    }

    #[must_use]
    pub const fn is_ray_query_supported(&self) -> bool {
        self.ray_query_supported
    }

    #[must_use]
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    fn init_hw_pipelines(&mut self) {
        let Some(device) = self.device.as_ref() else {
            return;
        };

        let bgl_entry_uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_entry_storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rq_trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays_house_hw_rq_trace_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, true),
                bgl_entry_storage(4, true),
                bgl_entry_storage(5, true),
                bgl_entry_storage(6, true),
                bgl_entry_storage(7, true),
                bgl_entry_storage(8, true),
                bgl_entry_storage(9, false),
            ],
        });
        let rq_trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays_house_hw_rq_trace_pl"),
            bind_group_layouts: &[Some(&rq_trace_bgl)],
            immediate_size: 0,
        });

        let trace_src = format!(
            "{WGSL_RAY_QUERY_COMMON}\n{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_RAY_QUERY_BINDINGS_AND_FUNCS}\n{WGSL_RAY_QUERY_TRACE_BATCH_COMPUTE}"
        );
        let trace_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_hw_rq_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_src.into()),
        });
        self.trace_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_hw_rq_trace_pipe"),
                layout: Some(&rq_trace_pl),
                module: &trace_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let lit_src = format!(
            "{WGSL_RAY_QUERY_COMMON}\n{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_RAY_QUERY_BINDINGS_AND_FUNCS}\n{WGSL_RAY_QUERY_DIRECT_LIT_COMPUTE}"
        );
        let lit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_hw_rq_lit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(lit_src.into()),
        });
        self.direct_lit_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_hw_rq_lit_pipe"),
                layout: None,
                module: &lit_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let make_storage = |label: &'static str, init: &[u8]| {
            ResidentGpuBuffer::new(device, label, init, wgpu::BufferUsages::STORAGE).ok()
        };
        self.uniform_buf = ResidentGpuBuffer::new(
            device,
            "rq_uniforms",
            bytemuck::bytes_of(&BackendSceneUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        )
        .ok();
        self.inst_meta_buf = make_storage("rq_inst_meta", &[0u8; 32]);
        self.instance_buf = make_storage("rq_instances", &[0u8; 192]);
        self.material_buf = make_storage("rq_materials", &[0u8; 64]);
        self.light_buf = make_storage("rq_lights", &[0u8; 48]);
        self.raw_tri_buf = make_storage("rq_raw_tris", &[0u8; 144]);
        self.raw_omm_buf = make_storage("rq_raw_omm", &[0xFFu8; 8]);
        self.ray_buf = make_storage("rq_ray_batch", &[0u8; 48]);
        self.hit_buf = ResidentGpuBuffer::new(
            device,
            "rq_hit_batch",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.hdr_buf = ResidentGpuBuffer::new(
            device,
            "rq_hdr_out",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.readback_buf = ResidentGpuBuffer::new(
            device,
            "rq_readback",
            &[0u8; 64],
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
        .ok();
    }

    #[must_use]
    pub fn resident_storage_bytes(&self) -> u64 {
        if !self.ray_query_supported {
            return self
                .fallback_compute
                .as_ref()
                .map_or(0, Cwbvh8ComputeBackend::resident_storage_bytes);
        }
        [
            &self.inst_meta_buf,
            &self.instance_buf,
            &self.material_buf,
            &self.light_buf,
            &self.raw_tri_buf,
            &self.raw_omm_buf,
            &self.ray_buf,
            &self.hit_buf,
            &self.hdr_buf,
        ]
        .iter()
        .filter_map(|b| b.as_ref().map(|buf| buf.capacity_bytes))
        .sum()
    }

    /// Render a direct-lit linear HDR frame using tile chunks bounded by `max_binding_bytes`
    /// (clamped to [`MAX_SAFE_STORAGE_BINDING_BYTES`]), producing bit-exact parity vs single-tile.
    pub fn render_direct_lit_hdr_with_binding_limit(
        &mut self,
        config: &DirectLightingConfig,
        max_binding_bytes: u64,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        if !self.ray_query_supported {
            let reason = self.fallback_reason.clone();
            let mut out = self
                .ensure_fallback_compute()
                .render_direct_lit_hdr_with_binding_limit(config, max_binding_bytes)?;
            out.telemetry.ray_query_supported = false;
            out.telemetry.fallback_reason = reason;
            return Ok(out);
        }
        let t0 = Instant::now();
        let cap = max_binding_bytes.min(MAX_SAFE_STORAGE_BINDING_BYTES);
        let plan = plan_image_tile_chunks(config.width, config.height, 16, cap)?;

        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let pipe = self.direct_lit_pipeline.as_ref().unwrap();
        let tlas = self.tlas.as_ref().unwrap();

        let bound_hdr_bytes = plan.max_tile_bytes.max(16);
        if let Some(hb) = self.hdr_buf.as_mut() {
            hb.ensure_capacity(device, bound_hdr_bytes)?;
        }

        let tlas_key = BindingResourceKey::new(
            self.tlas_resource_id,
            self.tlas_gen,
            u64::from(self.tlas_capacity),
        );
        let lit_keys = [
            self.uniform_buf.as_ref().unwrap().binding_key(),
            tlas_key,
            self.inst_meta_buf.as_ref().unwrap().binding_key(),
            self.material_buf.as_ref().unwrap().binding_key(),
            self.light_buf.as_ref().unwrap().binding_key(),
            self.raw_tri_buf.as_ref().unwrap().binding_key(),
            self.raw_omm_buf.as_ref().unwrap().binding_key(),
            self.instance_buf.as_ref().unwrap().binding_key(),
            self.hdr_buf
                .as_ref()
                .unwrap()
                .binding_key_with_size(bound_hdr_bytes),
        ];
        let uniform_buf = &self.uniform_buf.as_ref().unwrap().buffer;
        let inst_meta_buf = &self.inst_meta_buf.as_ref().unwrap().buffer;
        let material_buf = &self.material_buf.as_ref().unwrap().buffer;
        let light_buf = &self.light_buf.as_ref().unwrap().buffer;
        let raw_tri_buf = &self.raw_tri_buf.as_ref().unwrap().buffer;
        let raw_omm_buf = &self.raw_omm_buf.as_ref().unwrap().buffer;
        let instance_buf = &self.instance_buf.as_ref().unwrap().buffer;
        let hdr_buf = &self.hdr_buf.as_ref().unwrap().buffer;
        let _ = self.lit_bg.get_or_rebuild(&lit_keys, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rh_hw_rq_lit_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tlas.as_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: inst_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: material_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: light_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: raw_tri_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: raw_omm_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: instance_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: hdr_buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(bound_hdr_bytes),
                        }),
                    },
                ],
            })
        });

        let mut last_wg = [0u32; 2];
        let linear_hdr_rgba32f = if plan.tiles.len() == 1 {
            let tile = plan.tiles[0];
            let mut uniforms = build_scene_uniforms(config, &self.cached_snapshot);
            uniforms.counts0[0] = tile.width;
            uniforms.counts0[1] = tile.height;
            uniforms.tile_rect = [tile.origin_x, tile.origin_y, config.width, config.height];
            if let Some(ub) = self.uniform_buf.as_mut() {
                ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
            }
            let [wx, wy] = tile.workgroups;
            last_wg = [wx, wy];
            let bg = self.lit_bg.bind_group.as_ref().unwrap();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_hw_rq_lit_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_hw_rq_lit_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            Cwbvh8ComputeBackend::readback_buffer_vec::<[f32; 4]>(
                device,
                queue,
                &self.hdr_buf.as_ref().unwrap().buffer,
                self.readback_buf.as_mut().unwrap(),
                (tile.width as usize) * (tile.height as usize),
            )?
        } else {
            let full_w = config.width as usize;
            let full_h = config.height as usize;
            let mut full_pixels = vec![[0.0f32; 4]; full_w * full_h];
            for &tile in &plan.tiles {
                let mut uniforms = build_scene_uniforms(config, &self.cached_snapshot);
                uniforms.counts0[0] = tile.width;
                uniforms.counts0[1] = tile.height;
                uniforms.tile_rect = [tile.origin_x, tile.origin_y, config.width, config.height];
                if let Some(ub) = self.uniform_buf.as_mut() {
                    ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
                }
                let [wx, wy] = tile.workgroups;
                last_wg = [wx, wy];
                let bg = self.lit_bg.bind_group.as_ref().unwrap();
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rh_hw_rq_lit_enc"),
                });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rh_hw_rq_lit_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(wx, wy, 1);
                }
                queue.submit(Some(enc.finish()));
                let tile_pixels = Cwbvh8ComputeBackend::readback_buffer_vec::<[f32; 4]>(
                    device,
                    queue,
                    &self.hdr_buf.as_ref().unwrap().buffer,
                    self.readback_buf.as_mut().unwrap(),
                    (tile.width as usize) * (tile.height as usize),
                )?;
                let tw = tile.width as usize;
                let ox = tile.origin_x as usize;
                let oy = tile.origin_y as usize;
                for row in 0..tile.height as usize {
                    let src_start = row * tw;
                    let dst_start = (oy + row) * full_w + ox;
                    full_pixels[dst_start..dst_start + tw]
                        .copy_from_slice(&tile_pixels[src_start..src_start + tw]);
                }
            }
            full_pixels
        };

        Ok(BackendRenderOutput {
            width: config.width,
            height: config.height,
            linear_hdr_rgba32f,
            telemetry: RayBackendTelemetry {
                backend_used: RayBackendKind::WgpuRayQuery,
                hardware_gpu: true,
                ray_query_supported: true,
                fallback_reason: None,
                blas_builds: u32::from(self.last_sync_stats.blas_rebuilt),
                tlas_updates: u32::from(self.last_sync_stats.tlas_updated),
                dispatch_workgroups: [last_wg[0], last_wg[1], plan.tiles.len() as u32],
                resident_storage_bytes: self.resident_storage_bytes(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }
}

impl RayBackend for WgpuRayQueryBackend {
    fn kind(&self) -> RayBackendKind {
        if self.ray_query_supported {
            RayBackendKind::WgpuRayQuery
        } else {
            RayBackendKind::ComputeCwbvh8
        }
    }

    fn is_hardware_accelerated(&self) -> bool {
        if self.ray_query_supported {
            self.device.is_some() && self.direct_lit_pipeline.is_some()
        } else if let Some(fb) = self.fallback_compute.as_ref() {
            fb.is_hardware_accelerated()
        } else {
            self.fallback_device.is_some()
        }
    }

    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError> {
        if !self.ray_query_supported {
            return self.ensure_fallback_compute().sync_scene(scene);
        }
        let new_versions = scene.versions();
        if new_versions == self.last_synced_versions && self.tlas.is_some() {
            let stats = BackendSyncStats {
                backend_used: RayBackendKind::WgpuRayQuery,
                blas_rebuilt: false,
                tlas_updated: false,
                blas_count: self.blas_entries.len() as u32,
                instance_count: self.cached_snapshot.instances.len() as u32,
                bytes_uploaded: 0,
            };
            self.last_sync_stats = stats;
            return Ok(stats);
        }

        let struct_changed =
            new_versions.needs_structure_rebuild(self.last_synced_versions) || self.tlas.is_none();
        let xf_changed = new_versions.needs_transform_update(self.last_synced_versions);
        let mat_changed = new_versions.needs_material_update(self.last_synced_versions);
        let light_changed = new_versions.needs_light_rebuild(self.last_synced_versions);

        let snap = scene.compile_snapshot();
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let mut bytes_uploaded = 0u64;

        if struct_changed {
            self.blas_entries.clear();
            for (m_idx, slice) in snap.mesh_slices.iter().enumerate() {
                let start = slice.raw_tri_offset as usize;
                let count = slice.raw_tri_count as usize;
                if count == 0 {
                    self.blas_entries.push(None);
                    continue;
                }
                let mut verts: Vec<[f32; 3]> = Vec::with_capacity(count * 3);
                for tri in &snap.raw_tris[start..start + count] {
                    verts.push([tri.p0[0], tri.p0[1], tri.p0[2]]);
                    verts.push([tri.p1[0], tri.p1[1], tri.p1[2]]);
                    verts.push([tri.p2[0], tri.p2[1], tri.p2[2]]);
                }
                let v_bytes = bytemuck::cast_slice(&verts);
                bytes_uploaded += v_bytes.len() as u64;
                let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rq_blas_verts"),
                    contents: v_bytes,
                    usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE,
                });
                let geom_flags = if slice.has_cutout_omm {
                    wgpu::AccelerationStructureGeometryFlags::empty()
                } else {
                    wgpu::AccelerationStructureGeometryFlags::OPAQUE
                };
                let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: (count * 3) as u32,
                    index_format: None,
                    index_count: None,
                    flags: geom_flags,
                };
                let blas = device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some(&format!("rh_blas_{m_idx}")),
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size_desc],
                    },
                );
                self.blas_entries.push(Some(HardwareBlasEntry {
                    blas,
                    _vertex_buf: vertex_buf,
                    _vertex_count: (count * 3) as u32,
                }));
            }

            let dummy_t = [GpuPathTriangle::default()];
            let t_data = if snap.raw_tris.is_empty() {
                &dummy_t[..]
            } else {
                &snap.raw_tris[..]
            };
            if let Some(buf) = self.raw_tri_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(t_data))?.1;
            }
            let dummy_o = [SoftwareOmm64::all_opaque()];
            let o_data = if snap.raw_omm_masks.is_empty() {
                &dummy_o[..]
            } else {
                &snap.raw_omm_masks[..]
            };
            if let Some(buf) = self.raw_omm_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(o_data))?.1;
            }
        }

        if struct_changed || mat_changed {
            let dummy = [GpuMaterialDesc::default()];
            let data = if snap.materials.is_empty() {
                &dummy[..]
            } else {
                &snap.materials[..]
            };
            if let Some(buf) = self.material_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
            }
        }

        if struct_changed || light_changed {
            let dummy = [RaysHouseLight::default()];
            let data = if snap.lights.is_empty() {
                &dummy[..]
            } else {
                &snap.lights[..]
            };
            if let Some(buf) = self.light_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
            }
        }

        if struct_changed || xf_changed {
            let mut metas = Vec::with_capacity(snap.instances.len().max(1));
            for inst in &snap.instances {
                let slice = snap.mesh_slices[inst.mesh_slot as usize];
                metas.push(RayQueryInstanceMeta {
                    raw_tri_offset: slice.raw_tri_offset,
                    raw_tri_count: slice.raw_tri_count,
                    material_slot: inst.material_slot,
                    flags: inst.flags,
                    leaf_kind: inst.leaf_kind,
                    splat_or_prism_offset: inst.splat_or_prism_offset,
                    splat_or_prism_count: inst.splat_or_prism_count,
                    tet_offset: inst.tet_offset,
                });
            }
            if metas.is_empty() {
                metas.push(RayQueryInstanceMeta::default());
            }
            if let Some(buf) = self.inst_meta_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(&metas))?.1;
            }
            let dummy_i = [GpuInstanceRecord::default()];
            let i_data = if snap.instances.is_empty() {
                &dummy_i[..]
            } else {
                &snap.instances[..]
            };
            if let Some(buf) = self.instance_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(i_data))?.1;
            }

            let req_instances = (snap.instances.len() as u32).max(1);
            if self.tlas.is_none() || req_instances > self.tlas_capacity {
                let cap = req_instances.next_power_of_two();
                self.tlas = Some(device.create_tlas(&wgpu::CreateTlasDescriptor {
                    label: Some("rh_hw_tlas"),
                    max_instances: cap,
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                        | wgpu::AccelerationStructureFlags::ALLOW_UPDATE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::PreferUpdate,
                }));
                self.tlas_capacity = cap;
                self.tlas_gen = next_u64_generation(self.tlas_gen);
            }

            let tlas = self.tlas.as_mut().unwrap();
            for slot in tlas.get_mut_slice(0..self.tlas_capacity as usize).unwrap() {
                *slot = None;
            }
            for (idx, inst) in snap.instances.iter().enumerate() {
                if let Some(Some(blas_entry)) = self.blas_entries.get(inst.mesh_slot as usize) {
                    let mask = snap.instance_cull_masks.get(idx).copied().unwrap_or(0xFF);
                    tlas[idx] = Some(wgpu::TlasInstance::new(
                        &blas_entry.blas,
                        inst.local_to_world.to_wgpu_row_major_12(),
                        idx as u32,
                        mask,
                    ));
                }
            }

            let mut blas_build_descs = Vec::new();
            let mut size_descs_holder = Vec::new();
            if struct_changed {
                for (m_idx, slice) in snap.mesh_slices.iter().enumerate() {
                    if let Some(Some(_)) = self.blas_entries.get(m_idx) {
                        let geom_flags = if slice.has_cutout_omm {
                            wgpu::AccelerationStructureGeometryFlags::empty()
                        } else {
                            wgpu::AccelerationStructureGeometryFlags::OPAQUE
                        };
                        size_descs_holder.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                            vertex_format: wgpu::VertexFormat::Float32x3,
                            vertex_count: slice.raw_tri_count * 3,
                            index_format: None,
                            index_count: None,
                            flags: geom_flags,
                        });
                    } else {
                        size_descs_holder.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                            vertex_format: wgpu::VertexFormat::Float32x3,
                            vertex_count: 0,
                            index_format: None,
                            index_count: None,
                            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                        });
                    }
                }
                for (m_idx, slice) in snap.mesh_slices.iter().enumerate() {
                    if let Some(Some(entry)) = self.blas_entries.get(m_idx) {
                        blas_build_descs.push(wgpu::BlasBuildEntry {
                            blas: &entry.blas,
                            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                                wgpu::BlasTriangleGeometry {
                                    size: &size_descs_holder[m_idx],
                                    vertex_buffer: &entry._vertex_buf,
                                    first_vertex: 0,
                                    vertex_stride: 12,
                                    index_buffer: None,
                                    first_index: None,
                                    transform_buffer: None,
                                    transform_buffer_offset: None,
                                },
                            ]),
                        });
                    }
                    let _ = slice;
                }
            }

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_hw_as_build_enc"),
            });
            enc.build_acceleration_structures(
                blas_build_descs.iter(),
                std::iter::once(self.tlas.as_ref().unwrap()),
            );
            queue.submit(Some(enc.finish()));
        }

        let stats = BackendSyncStats {
            backend_used: RayBackendKind::WgpuRayQuery,
            blas_rebuilt: struct_changed,
            tlas_updated: struct_changed || xf_changed,
            blas_count: self.blas_entries.iter().filter(|e| e.is_some()).count() as u32,
            instance_count: snap.instances.len() as u32,
            bytes_uploaded,
        };
        self.cached_snapshot = snap;
        self.last_synced_versions = new_versions;
        self.last_sync_stats = stats;
        Ok(stats)
    }

    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError> {
        if !self.ray_query_supported {
            return self.ensure_fallback_compute().trace_rays(rays);
        }
        if rays.is_empty() {
            return Ok(Vec::new());
        }
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let pipe = self.trace_pipeline.as_ref().unwrap();
        let tlas = self.tlas.as_ref().unwrap();

        let mut all_hits = Vec::with_capacity(rays.len());
        for chunk in rays.chunks(MAX_RAYS_PER_BATCH) {
            if let Some(rb) = self.ray_buf.as_mut() {
                rb.upload(device, queue, bytemuck::cast_slice(chunk))?;
            }
            let hit_bytes = (chunk.len() * std::mem::size_of::<RayHitResult>()) as u64;
            if let Some(hb) = self.hit_buf.as_mut() {
                hb.ensure_capacity(device, hit_bytes)?;
            }
            let mut uniforms =
                build_scene_uniforms(&DirectLightingConfig::default(), &self.cached_snapshot);
            uniforms.counts0[0] = chunk.len() as u32;
            uniforms.counts0[1] = 1;
            if let Some(ub) = self.uniform_buf.as_mut() {
                ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
            }

            let tlas_key = BindingResourceKey::new(
                self.tlas_resource_id,
                self.tlas_gen,
                u64::from(self.tlas_capacity),
            );
            let trace_keys = [
                self.uniform_buf.as_ref().unwrap().binding_key(),
                tlas_key,
                self.inst_meta_buf.as_ref().unwrap().binding_key(),
                self.material_buf.as_ref().unwrap().binding_key(),
                self.light_buf.as_ref().unwrap().binding_key(),
                self.raw_tri_buf.as_ref().unwrap().binding_key(),
                self.raw_omm_buf.as_ref().unwrap().binding_key(),
                self.instance_buf.as_ref().unwrap().binding_key(),
                self.ray_buf.as_ref().unwrap().binding_key(),
                self.hit_buf.as_ref().unwrap().binding_key(),
            ];
            let uniform_buf = &self.uniform_buf.as_ref().unwrap().buffer;
            let inst_meta_buf = &self.inst_meta_buf.as_ref().unwrap().buffer;
            let material_buf = &self.material_buf.as_ref().unwrap().buffer;
            let light_buf = &self.light_buf.as_ref().unwrap().buffer;
            let raw_tri_buf = &self.raw_tri_buf.as_ref().unwrap().buffer;
            let raw_omm_buf = &self.raw_omm_buf.as_ref().unwrap().buffer;
            let instance_buf = &self.instance_buf.as_ref().unwrap().buffer;
            let ray_buf = &self.ray_buf.as_ref().unwrap().buffer;
            let hit_buf = &self.hit_buf.as_ref().unwrap().buffer;
            let bg = self.trace_bg.get_or_rebuild(&trace_keys, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_hw_rq_trace_bg"),
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: tlas.as_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: inst_meta_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: material_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: light_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: raw_tri_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: raw_omm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: instance_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: ray_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: hit_buf.as_entire_binding(),
                        },
                    ],
                })
            });

            let (wx, wy) = compute_2d_dispatch_dims(chunk.len() as u32, 64);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_hw_rq_trace_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_hw_rq_trace_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));

            let hits = Cwbvh8ComputeBackend::readback_buffer_vec::<RayHitResult>(
                device,
                queue,
                &self.hit_buf.as_ref().unwrap().buffer,
                self.readback_buf.as_mut().unwrap(),
                chunk.len(),
            )?;
            all_hits.extend(hits);
        }
        Ok(all_hits)
    }

    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        self.render_direct_lit_hdr_with_binding_limit(config, MAX_SAFE_STORAGE_BINDING_BYTES)
    }
}

// ============================================================================
// Shared Helpers & CPU Parity Fallback
// ============================================================================

fn build_scene_uniforms(
    config: &DirectLightingConfig,
    snap: &GpuSceneSnapshot,
) -> BackendSceneUniforms {
    let cam = &config.camera;
    let forward = (cam.target - cam.origin).normalize_or_zero();
    let right = forward.cross(cam.up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = (config.width.max(1) as f32) / (config.height.max(1) as f32);
    BackendSceneUniforms {
        cam_pos_bias: [cam.origin.x, cam.origin.y, cam.origin.z, config.shadow_bias],
        cam_forward_fov: [forward.x, forward.y, forward.z, cam.fov_y_radians],
        cam_right_aspect: [right.x, right.y, right.z, aspect],
        cam_up_pad: [up.x, up.y, up.z, 0.0],
        ambient_pad: [
            config.ambient_sky[0],
            config.ambient_sky[1],
            config.ambient_sky[2],
            0.0,
        ],
        counts0: [
            config.width,
            config.height,
            snap.instances.len() as u32,
            snap.lights.len() as u32,
        ],
        counts1: [
            snap.cwbvh_nodes.len() as u32,
            snap.cwbvh_tris.len() as u32,
            snap.cwbvh_omm_masks.len() as u32,
            snap.gaussian_splats.len() as u32,
        ],
        counts2: [0, 0, 0, 0],
        tile_rect: [0, 0, config.width, config.height],
        aux_offsets0: [0, 0, 0, 0],
        aux_offsets1: [0, 0, 0, 0],
    }
}

#[derive(Clone, Copy, Debug)]
struct SplatBvh2Node {
    bounds: Aabb3,
    children: Option<(usize, usize)>,
    first_prim: usize,
    prim_count: usize,
}

#[inline]
fn relight_splat_world_aabb(s: &RelightableCausalSplat48) -> Aabb3 {
    let pos = s.position();
    let scale = s.scale().max(Vec3::splat(1e-4));
    let rot_m = Mat3::from_quat(s.rotation());
    let m0 = rot_m.x_axis * scale.x;
    let m1 = rot_m.y_axis * scale.y;
    let m2 = rot_m.z_axis * scale.z;
    let half_ext = 3.0
        * Vec3::new(
            (m0.x * m0.x + m1.x * m1.x + m2.x * m2.x).sqrt(),
            (m0.y * m0.y + m1.y * m1.y + m2.y * m2.y).sqrt(),
            (m0.z * m0.z + m1.z * m1.z + m2.z * m2.z).sqrt(),
        );
    Aabb3 {
        min: pos - half_ext,
        max: pos + half_ext,
    }
}

fn build_splat_bvh2_recursive(
    indices: &mut [usize],
    first: usize,
    count: usize,
    aabbs: &[Aabb3],
    centroids: &[Vec3],
    nodes: &mut Vec<SplatBvh2Node>,
) -> usize {
    let mut bounds = Aabb3::EMPTY;
    let mut c_bounds = Aabb3::EMPTY;
    for &pi in &indices[first..first + count] {
        bounds = bounds.union(aabbs[pi]);
        c_bounds = c_bounds.grow_point(centroids[pi]);
    }
    let idx = nodes.len();
    if count <= 3 {
        nodes.push(SplatBvh2Node {
            bounds,
            children: None,
            first_prim: first,
            prim_count: count,
        });
        return idx;
    }
    let ext = c_bounds.extent();
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    let mid_coord = 0.5 * (c_bounds.min[axis] + c_bounds.max[axis]);
    let slice = &mut indices[first..first + count];
    let mut split = 0usize;
    for i in 0..count {
        if centroids[slice[i]][axis] < mid_coord {
            slice.swap(i, split);
            split += 1;
        }
    }
    if split == 0 || split == count {
        split = count / 2;
        slice.select_nth_unstable_by(split, |&a, &b| {
            centroids[a][axis]
                .partial_cmp(&centroids[b][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    nodes.push(SplatBvh2Node {
        bounds,
        children: None,
        first_prim: first,
        prim_count: count,
    });
    let left = build_splat_bvh2_recursive(indices, first, split, aabbs, centroids, nodes);
    let right = build_splat_bvh2_recursive(
        indices,
        first + split,
        count - split,
        aabbs,
        centroids,
        nodes,
    );
    nodes[idx].children = Some((left, right));
    idx
}

#[inline]
fn quantize_splat_bvh_exponent(extent: f32) -> (u8, f32) {
    let safe = extent.max(1e-5);
    let step_target = safe / 255.0;
    let exp_unbiased = step_target.log2().ceil() as i32;
    let biased = (exp_unbiased + 127).clamp(1, 254) as u8;
    let step = f32::from_bits(u32::from(biased) << 23);
    (biased, step)
}

fn collapse_splat_bvh2_to_cwbvh8(
    bvh2_idx: usize,
    out_idx: usize,
    bvh2_nodes: &[SplatBvh2Node],
    indices: &[usize],
    splats: &[RelightableCausalSplat48],
    out_nodes: &mut Vec<Cwbvh8Node>,
    out_splats: &mut Vec<RelightableCausalSplat48>,
) {
    let root = &bvh2_nodes[bvh2_idx];
    let mut slots: Vec<usize> = match root.children {
        Some((l, r)) => vec![l, r],
        None => vec![bvh2_idx],
    };
    while slots.len() < 8 {
        let mut best_pos = None;
        let mut best_area = -1.0_f32;
        for (pos, &cid) in slots.iter().enumerate() {
            if bvh2_nodes[cid].children.is_some() {
                let area = bvh2_nodes[cid].bounds.surface_area();
                if area > best_area {
                    best_area = area;
                    best_pos = Some(pos);
                }
            }
        }
        let Some(pos) = best_pos else { break };
        let exp_id = slots.remove(pos);
        if let Some((l, r)) = bvh2_nodes[exp_id].children {
            slots.push(l);
            slots.push(r);
        }
    }

    let p = root.bounds.min;
    let ext = root.bounds.extent();
    let (ex, sx) = quantize_splat_bvh_exponent(ext.x);
    let (ey, sy) = quantize_splat_bvh_exponent(ext.y);
    let (ez, sz) = quantize_splat_bvh_exponent(ext.z);

    let mut inner_children = Vec::new();
    let mut node = Cwbvh8Node {
        p: [p.x, p.y, p.z],
        e: [ex, ey, ez],
        imask: 0,
        child_base_idx: 0,
        tri_base_idx: out_splats.len() as u32,
        ..Cwbvh8Node::default()
    };

    let mut local_off = 0usize;
    for (s, &cid) in slots.iter().enumerate() {
        let child = &bvh2_nodes[cid];
        let b = child.bounds;
        node.qlo_x[s] = ((b.min.x - p.x) / sx).floor().clamp(0.0, 255.0) as u8;
        node.qlo_y[s] = ((b.min.y - p.y) / sy).floor().clamp(0.0, 255.0) as u8;
        node.qlo_z[s] = ((b.min.z - p.z) / sz).floor().clamp(0.0, 255.0) as u8;
        node.qhi_x[s] = ((b.max.x - p.x) / sx).ceil().clamp(0.0, 255.0) as u8;
        node.qhi_y[s] = ((b.max.y - p.y) / sy).ceil().clamp(0.0, 255.0) as u8;
        node.qhi_z[s] = ((b.max.z - p.z) / sz).ceil().clamp(0.0, 255.0) as u8;

        if child.children.is_some() {
            let inner_slot = inner_children.len() as u8;
            node.imask |= 1u8 << s;
            node.meta[s] = 0x20 | (inner_slot & 0x1F);
            inner_children.push(cid);
        } else {
            let count = child.prim_count.min(3);
            node.meta[s] = ((count as u8) << 5) | ((local_off as u8) & 0x1F);
            for k in 0..count {
                out_splats.push(splats[indices[child.first_prim + k]]);
            }
            local_off += count;
        }
    }

    let child_base = out_nodes.len() as u32;
    node.child_base_idx = child_base;
    for _ in 0..inner_children.len() {
        out_nodes.push(Cwbvh8Node::default());
    }
    out_nodes[out_idx] = node;

    for (off, cid) in inner_children.into_iter().enumerate() {
        collapse_splat_bvh2_to_cwbvh8(
            cid,
            child_base as usize + off,
            bvh2_nodes,
            indices,
            splats,
            out_nodes,
            out_splats,
        );
    }
}

/// Build an 80-byte-per-node `Cwbvh8` BVH8 over [`RelightableCausalSplat48`] 3-sigma rotated ellipsoid AABBs.
#[must_use]
pub fn build_relightable_splat_cwbvh8(
    splats: &[RelightableCausalSplat48],
) -> (Vec<Cwbvh8Node>, Vec<RelightableCausalSplat48>) {
    if splats.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let aabbs: Vec<Aabb3> = splats.iter().map(relight_splat_world_aabb).collect();
    let centroids: Vec<Vec3> = aabbs.iter().map(|b| b.centroid()).collect();
    let mut indices: Vec<usize> = (0..splats.len()).collect();
    let mut bvh2_nodes = Vec::with_capacity(splats.len() * 2);
    let root = build_splat_bvh2_recursive(
        &mut indices,
        0,
        splats.len(),
        &aabbs,
        &centroids,
        &mut bvh2_nodes,
    );
    let mut out_nodes = vec![Cwbvh8Node::default()];
    let mut out_splats = Vec::with_capacity(splats.len());
    collapse_splat_bvh2_to_cwbvh8(
        root,
        0,
        &bvh2_nodes,
        &indices,
        splats,
        &mut out_nodes,
        &mut out_splats,
    );
    (out_nodes, out_splats)
}

#[inline]
fn intersect_tri_bary(
    ro: Vec3,
    rd: Vec3,
    tri: &GpuPathTriangle,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
    let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
    let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let h = rd.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro - p0;
    let bu = f * s.dot(h);
    if !(0.0..=1.0).contains(&bu) {
        return None;
    }
    let q = s.cross(e1);
    let bv = f * rd.dot(q);
    if bv < 0.0 || bu + bv > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > t_min && t < t_max {
        Some((t, bu, bv))
    } else {
        None
    }
}

#[inline]
pub(crate) fn slab_inv_dir(d: Vec3) -> (Vec3, u8) {
    let axis = |c: f32| -> (f32, bool) {
        let inv = 1.0 / c;
        if c != 0.0 && inv.is_finite() {
            (inv, false)
        } else {
            (0.0, true)
        }
    };
    let (ix, px) = axis(d.x);
    let (iy, py) = axis(d.y);
    let (iz, pz) = axis(d.z);
    let mask = (px as u8) | ((py as u8) << 1) | ((pz as u8) << 2);
    (Vec3::new(ix, iy, iz), mask)
}

#[inline]
pub(crate) fn slab_axis_eps(scale: f32) -> f32 {
    // 4 ULPs of coordinate magnitude so error padding never rounds away at large coordinates,
    // with a tight floor for origin/unit-scale geometry.
    (scale * (4.0 * f32::EPSILON)).max(1e-6)
}

#[inline]
pub(crate) fn update_slab_axis(
    d_lo: f32,
    d_hi: f32,
    inv_d: f32,
    parallel: bool,
    eps: f32,
    t_near: &mut f32,
    t_far: &mut f32,
) -> bool {
    if parallel {
        return d_lo <= eps && d_hi >= -eps;
    }
    let t0 = (d_lo - eps) * inv_d;
    let t1 = (d_hi + eps) * inv_d;
    let a = t0.min(t1);
    let b = t0.max(t1);
    if a > *t_near {
        *t_near = a;
    }
    if b < *t_far {
        *t_far = b;
    }
    *t_far >= *t_near
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn ray_aabb_near_padded(
    ro: Vec3,
    inv_rd: Vec3,
    parallel_mask: u8,
    extra_pad: f32,
    bmin: Vec3,
    bmax: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let mut t_near = t_min;
    let mut t_far = t_max;
    let eps_x = slab_axis_eps(ro.x.abs().max(bmin.x.abs()).max(bmax.x.abs())).max(extra_pad);
    if !update_slab_axis(
        bmin.x - ro.x,
        bmax.x - ro.x,
        inv_rd.x,
        (parallel_mask & 1) != 0,
        eps_x,
        &mut t_near,
        &mut t_far,
    ) {
        return None;
    }
    let eps_y = slab_axis_eps(ro.y.abs().max(bmin.y.abs()).max(bmax.y.abs())).max(extra_pad);
    if !update_slab_axis(
        bmin.y - ro.y,
        bmax.y - ro.y,
        inv_rd.y,
        (parallel_mask & 2) != 0,
        eps_y,
        &mut t_near,
        &mut t_far,
    ) {
        return None;
    }
    let eps_z = slab_axis_eps(ro.z.abs().max(bmin.z.abs()).max(bmax.z.abs())).max(extra_pad);
    if !update_slab_axis(
        bmin.z - ro.z,
        bmax.z - ro.z,
        inv_rd.z,
        (parallel_mask & 4) != 0,
        eps_z,
        &mut t_near,
        &mut t_far,
    ) {
        return None;
    }
    Some(t_near)
}

#[inline]
fn finalize_snapshot_ray_hit(
    snap: &GpuSceneSnapshot,
    ro: Vec3,
    rd: Vec3,
    best_t: f32,
    best: Option<(u32, u32, f32, f32, u32)>,
) -> RayHitResult {
    let Some((inst_slot, prim_idx, bu, bv, leaf_kind)) = best else {
        return RayHitResult::miss();
    };
    let inst = &snap.instances[inst_slot as usize];
    let tri = &snap.cwbvh_tris[inst.tri_offset as usize + prim_idx as usize];
    let bw = 1.0 - bu - bv;
    let n0 = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
    let n1 = Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
    let n2 = Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);
    let ln = (n0 * bw + n1 * bu + n2 * bv).normalize_or_zero();
    let rows = &inst.world_to_local.rows;
    let wn = Vec3::new(
        rows[0][0] * ln.x + rows[1][0] * ln.y + rows[2][0] * ln.z,
        rows[0][1] * ln.x + rows[1][1] * ln.y + rows[2][1] * ln.z,
        rows[0][2] * ln.x + rows[1][2] * ln.y + rows[2][2] * ln.z,
    )
    .normalize_or_zero();
    let mat = snap.materials[inst.material_slot as usize];
    let world_p = ro + rd * best_t;
    RayHitResult {
        pos_t: [world_p.x, world_p.y, world_p.z, best_t],
        normal_inst: [wn.x, wn.y, wn.z, f32::from_bits(inst_slot)],
        bary_prim_leaf: [bu, bv, f32::from_bits(prim_idx), f32::from_bits(leaf_kind)],
        albedo_roughness: [
            mat.albedo_opacity[0],
            mat.albedo_opacity[1],
            mat.albedo_opacity[2],
            mat.pbr_params[0],
        ],
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn trace_snapshot_instance_cpu(
    snap: &GpuSceneSnapshot,
    ii: usize,
    ro: Vec3,
    rd: Vec3,
    t_min: f32,
    any_hit: bool,
    best_t: &mut f32,
    best: &mut Option<(u32, u32, f32, f32, u32)>,
) -> bool {
    let inst = &snap.instances[ii];
    if inst.tri_count == 0 {
        return false;
    }
    let mut local_ro = inst.world_to_local.transform_point(ro);
    let mut local_rd = inst.world_to_local.transform_vector(rd);
    let leaf_kind = HeterogeneousLeafKind::from_bits(inst.leaf_kind);
    if leaf_kind == HeterogeneousLeafKind::TetRestPoseFInv
        && let Some(tet) = snap.tet_rest_transforms.get(inst.tet_offset as usize)
        && let Some((tro, trd)) = tet.transform_ray(local_ro, local_rd)
    {
        local_ro = tro;
        local_rd = trd;
    }
    let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0;
    let node_offset = inst.blas_node_offset as usize;
    let node_count = inst.blas_node_count as usize;
    let has_cwbvh = node_count > 0 && node_offset.saturating_add(node_count) <= snap.cwbvh_nodes.len();

    if has_cwbvh {
        let (inv_rd, parallel_mask) = slab_inv_dir(local_rd);
        let par_x = (parallel_mask & 1) != 0;
        let par_y = (parallel_mask & 2) != 0;
        let par_z = (parallel_mask & 4) != 0;
        let mut stack = [(0u32, 0.0_f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, t_min);

        while sp > 0 {
            sp -= 1;
            let (rel_node, node_t_near) = stack[sp];
            if node_t_near > *best_t || rel_node >= inst.blas_node_count {
                continue;
            }
            let n = &snap.cwbvh_nodes[node_offset + rel_node as usize];
            let p = Vec3::from_array(n.p);
            let step = Vec3::new(
                f32::from_bits((n.e[0] as u32) << 23),
                f32::from_bits((n.e[1] as u32) << 23),
                f32::from_bits((n.e[2] as u32) << 23),
            );
            let p_ro = p - local_ro;
            let node_max = p + step * 255.0;
            let eps_x = slab_axis_eps(local_ro.x.abs().max(p.x.abs()).max(node_max.x.abs()));
            let eps_y = slab_axis_eps(local_ro.y.abs().max(p.y.abs()).max(node_max.y.abs()));
            let eps_z = slab_axis_eps(local_ro.z.abs().max(p.z.abs()).max(node_max.z.abs()));

            let mut inner_hits = [(0u32, 0.0_f32); 8];
            let mut inner_count = 0usize;

            for s in 0..8usize {
                let meta = n.meta[s];
                if meta == 0 {
                    continue;
                }
                let mut t_near = t_min;
                let mut t_far = *best_t;
                if !update_slab_axis(
                    (n.qlo_x[s] as f32) * step.x + p_ro.x,
                    (n.qhi_x[s] as f32) * step.x + p_ro.x,
                    inv_rd.x,
                    par_x,
                    eps_x,
                    &mut t_near,
                    &mut t_far,
                ) || !update_slab_axis(
                    (n.qlo_y[s] as f32) * step.y + p_ro.y,
                    (n.qhi_y[s] as f32) * step.y + p_ro.y,
                    inv_rd.y,
                    par_y,
                    eps_y,
                    &mut t_near,
                    &mut t_far,
                ) || !update_slab_axis(
                    (n.qlo_z[s] as f32) * step.z + p_ro.z,
                    (n.qhi_z[s] as f32) * step.z + p_ro.z,
                    inv_rd.z,
                    par_z,
                    eps_z,
                    &mut t_near,
                    &mut t_far,
                ) {
                    continue;
                }

                if ((n.imask >> s) & 1) != 0 {
                    let child = n.child_base_idx + (meta & 0x1F) as u32;
                    inner_hits[inner_count] = (child, t_near);
                    inner_count += 1;
                } else if (meta & 0x80) == 0 {
                    let tri_off = (meta & 0x1F) as u32;
                    let tri_cnt = ((meta >> 5) & 0x07) as u32;
                    let base_tri = n.tri_base_idx + tri_off;
                    for k in 0..tri_cnt {
                        let rel_ti = base_tri + k;
                        if rel_ti >= inst.tri_count {
                            continue;
                        }
                        let abs_tri = inst.tri_offset as usize + rel_ti as usize;
                        let Some(tri) = snap.cwbvh_tris.get(abs_tri) else {
                            continue;
                        };
                        if let Some((t, bu, bv)) =
                            intersect_tri_bary(local_ro, local_rd, tri, t_min, *best_t)
                        {
                            let bw = 1.0 - bu - bv;
                            if use_omm
                                && let Some(&omm) = snap
                                    .cwbvh_omm_masks
                                    .get(inst.omm_offset as usize + rel_ti as usize)
                                && !eval_software_omm_cpu(omm, [bw, bu, bv])
                            {
                                continue;
                            }
                            *best_t = t;
                            *best = Some((ii as u32, rel_ti, bu, bv, inst.leaf_kind));
                            if any_hit {
                                return true;
                            }
                        }
                    }
                }
            }

            // Push farthest child first so LIFO pops closest child first and shrinks best_t early.
            for a in 1..inner_count {
                let key = inner_hits[a];
                let mut b = a;
                while b > 0 && inner_hits[b - 1].1 < key.1 {
                    inner_hits[b] = inner_hits[b - 1];
                    b -= 1;
                }
                inner_hits[b] = key;
            }
            for &(child, c_near) in &inner_hits[..inner_count] {
                if c_near <= *best_t && sp < stack.len() {
                    stack[sp] = (child, c_near);
                    sp += 1;
                }
            }
        }
    } else {
        // Linear fallback ONLY when this instance has no CWBVH8 nodes (`blas_node_count == 0`).
        let start = inst.tri_offset as usize;
        let end = (start + inst.tri_count as usize).min(snap.cwbvh_tris.len());
        for (rel_ti, tri) in snap.cwbvh_tris[start..end].iter().enumerate() {
            if let Some((t, bu, bv)) = intersect_tri_bary(local_ro, local_rd, tri, t_min, *best_t) {
                let bw = 1.0 - bu - bv;
                if use_omm
                    && let Some(&omm) = snap.cwbvh_omm_masks.get(inst.omm_offset as usize + rel_ti)
                    && !eval_software_omm_cpu(omm, [bw, bu, bv])
                {
                    continue;
                }
                *best_t = t;
                *best = Some((ii as u32, rel_ti as u32, bu, bv, inst.leaf_kind));
                if any_hit {
                    return true;
                }
            }
        }
    }
    false
}

/// CPU parity ray query across [`GpuSceneSnapshot`] (used in driverless environments).
///
/// Uses world-space TLAS AABB pre-rejection, front-to-back instance & `Cwbvh8` traversal,
/// and hoisted post-traversal normal transformation (linear fallback only when an instance
/// has `blas_node_count == 0`).
#[must_use]
pub fn trace_snapshot_cpu(snap: &GpuSceneSnapshot, ray: &RayQueryDesc) -> RayHitResult {
    let ro = Vec3::new(ray.origin_tmin[0], ray.origin_tmin[1], ray.origin_tmin[2]);
    let rd = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
    let t_min = ray.origin_tmin[3];
    let mut best_t = ray.dir_tmax[3];
    let any_hit = (ray.flags_mask_tag[0] & 1) != 0;
    let mut best: Option<(u32, u32, f32, f32, u32)> = None;

    if snap.instances.is_empty() {
        return RayHitResult::miss();
    }

    let (world_inv_rd, world_parallel_mask) = slab_inv_dir(rd);
    let world_eps = 1e-4_f32;

    if snap.instances.len() == 1 {
        let inst = &snap.instances[0];
        let leaf_kind = HeterogeneousLeafKind::from_bits(inst.leaf_kind);
        let pass_tlas = if leaf_kind != HeterogeneousLeafKind::TetRestPoseFInv
            && let Some(tlas) = snap.tlas_instances.first().filter(|t| t.instance_id == 0)
            && tlas.world_bounds.min.x <= tlas.world_bounds.max.x
        {
            ray_aabb_near_padded(
                ro,
                world_inv_rd,
                world_parallel_mask,
                world_eps,
                tlas.world_bounds.min,
                tlas.world_bounds.max,
                t_min,
                best_t,
            )
            .is_some()
        } else {
            true
        };
        if pass_tlas {
            trace_snapshot_instance_cpu(snap, 0, ro, rd, t_min, any_hit, &mut best_t, &mut best);
        }
        return finalize_snapshot_ray_hit(snap, ro, rd, best_t, best);
    }

    // Multi-instance: world-space TLAS AABB pre-rejection + stack-buffered front-to-back ordering.
    let mut candidates = [(0u32, 0.0_f32); 64];
    let mut cand_count = 0usize;
    let mut tlas_cursor = 0usize;

    for (ii, inst) in snap.instances.iter().enumerate() {
        if inst.tri_count == 0 {
            continue;
        }
        while tlas_cursor < snap.tlas_instances.len()
            && (snap.tlas_instances[tlas_cursor].instance_id as usize) < ii
        {
            tlas_cursor += 1;
        }
        let leaf_kind = HeterogeneousLeafKind::from_bits(inst.leaf_kind);
        let inst_t_near = if leaf_kind != HeterogeneousLeafKind::TetRestPoseFInv
            && let Some(tlas) = snap
                .tlas_instances
                .get(tlas_cursor)
                .filter(|t| t.instance_id as usize == ii)
            && tlas.world_bounds.min.x <= tlas.world_bounds.max.x
        {
            match ray_aabb_near_padded(
                ro,
                world_inv_rd,
                world_parallel_mask,
                world_eps,
                tlas.world_bounds.min,
                tlas.world_bounds.max,
                t_min,
                best_t,
            ) {
                Some(tn) => tn,
                None => continue,
            }
        } else {
            t_min
        };

        if cand_count < candidates.len() {
            candidates[cand_count] = (ii as u32, inst_t_near);
            cand_count += 1;
        } else if trace_snapshot_instance_cpu(
            snap,
            ii,
            ro,
            rd,
            t_min,
            any_hit,
            &mut best_t,
            &mut best,
        ) {
            return finalize_snapshot_ray_hit(snap, ro, rd, best_t, best);
        }
    }

    // Insertion sort candidate instances ascending by entry distance `inst_t_near`.
    for a in 1..cand_count {
        let key = candidates[a];
        let mut b = a;
        while b > 0 && candidates[b - 1].1 > key.1 {
            candidates[b] = candidates[b - 1];
            b -= 1;
        }
        candidates[b] = key;
    }

    for &(ii, inst_t_near) in &candidates[..cand_count] {
        if inst_t_near > best_t {
            break;
        }
        if trace_snapshot_instance_cpu(
            snap,
            ii as usize,
            ro,
            rd,
            t_min,
            any_hit,
            &mut best_t,
            &mut best,
        ) {
            break;
        }
    }

    finalize_snapshot_ray_hit(snap, ro, rd, best_t, best)
}

fn render_direct_lit_cpu(snap: &GpuSceneSnapshot, config: &DirectLightingConfig) -> Vec<[f32; 4]> {
    let w = config.width.max(1);
    let h = config.height.max(1);
    let cam = &config.camera;
    let forward = (cam.target - cam.origin).normalize_or_zero();
    let right = forward.cross(cam.up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let tan_half = (cam.fov_y_radians * 0.5).tan();
    let aspect = (w as f32) / (h as f32);
    let mut out = Vec::with_capacity((w * h) as usize);
    for py in 0..h {
        for px in 0..w {
            let u_ndc = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let v_ndc = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
            let rd = (forward + right * (u_ndc * aspect * tan_half) + up * (v_ndc * tan_half))
                .normalize_or_zero();
            let hit = trace_snapshot_cpu(
                snap,
                &RayQueryDesc {
                    origin_tmin: [cam.origin.x, cam.origin.y, cam.origin.z, 1e-4],
                    dir_tmax: [rd.x, rd.y, rd.z, 1e6],
                    flags_mask_tag: [0, 0xFF, 0, py * w + px],
                },
            );
            if !hit.is_hit() {
                out.push([
                    config.ambient_sky[0],
                    config.ambient_sky[1],
                    config.ambient_sky[2],
                    1.0,
                ]);
                continue;
            }
            let inst_slot = hit.instance_slot() as usize;
            let mat = snap.materials[snap.instances[inst_slot].material_slot as usize];
            let wp = Vec3::new(hit.pos_t[0], hit.pos_t[1], hit.pos_t[2]);
            let mut wn = Vec3::new(hit.normal_inst[0], hit.normal_inst[1], hit.normal_inst[2]);
            if wn.dot(-rd) < 0.0 {
                wn = -wn;
            }
            let mut accum = Vec3::new(
                mat.emissive_power[0],
                mat.emissive_power[1],
                mat.emissive_power[2],
            ) + Vec3::new(
                mat.albedo_opacity[0] * config.ambient_sky[0],
                mat.albedo_opacity[1] * config.ambient_sky[1],
                mat.albedo_opacity[2] * config.ambient_sky[2],
            );
            for l in &snap.lights {
                let lp = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
                let to_l = lp - wp;
                let d2 = to_l.length_squared().max(1e-4);
                let dist = d2.sqrt();
                let l_dir = to_l / dist;
                let ndotl = wn.dot(l_dir);
                if ndotl > 0.0 {
                    let s_ro = wp + wn * config.shadow_bias;
                    let occ = trace_snapshot_cpu(
                        snap,
                        &RayQueryDesc {
                            origin_tmin: [s_ro.x, s_ro.y, s_ro.z, config.shadow_bias],
                            dir_tmax: [
                                l_dir.x,
                                l_dir.y,
                                l_dir.z,
                                (dist - config.shadow_bias * 2.0).max(config.shadow_bias),
                            ],
                            flags_mask_tag: [1, 0xFF, 0, 0],
                        },
                    );
                    if !occ.is_hit() {
                        let alb = Vec3::new(
                            mat.albedo_opacity[0],
                            mat.albedo_opacity[1],
                            mat.albedo_opacity[2],
                        );
                        let rad =
                            Vec3::new(l.color_power[0], l.color_power[1], l.color_power[2]) / d2;
                        accum += (alb / std::f32::consts::PI) * ndotl * rad;
                    }
                }
            }
            out.push([accum.x, accum.y, accum.z, 1.0]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::scene_contract::{
        ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_CUTOUT_OMM, GPU_INSTANCE_MOVING_CASTER,
    };
    use bevy_math::Mat4;

    fn make_quad_tris(half_extent: f32, y: f32, normal: [f32; 3]) -> Vec<GpuPathTriangle> {
        vec![
            GpuPathTriangle {
                p0: [-half_extent, y, -half_extent, 1.0],
                p1: [half_extent, y, -half_extent, 1.0],
                p2: [half_extent, y, half_extent, 1.0],
                n0: [normal[0], normal[1], normal[2], 0.0],
                n1: [normal[0], normal[1], normal[2], 0.0],
                n2: [normal[0], normal[1], normal[2], 0.0],
                ..Default::default()
            },
            GpuPathTriangle {
                p0: [-half_extent, y, -half_extent, 1.0],
                p1: [half_extent, y, half_extent, 1.0],
                p2: [-half_extent, y, half_extent, 1.0],
                n0: [normal[0], normal[1], normal[2], 0.0],
                n1: [normal[0], normal[1], normal[2], 0.0],
                n2: [normal[0], normal[1], normal[2], 0.0],
                ..Default::default()
            },
        ]
    }

    /// Exports a small, self-checking ray-query scene for driver bring-up (NVK on SexOS):
    /// 3 instances of triangle BLASes (one shared by two instances), 192 rays (closest-hit and
    /// terminate-on-first-hit), then a TLAS-only move of one instance and the same rays again.
    /// Ground truth comes from the portable compute backend and is cross-checked against the
    /// hardware ray-query backend when the adapter has one. Writes JSON to
    /// `$RAYS_HOUSE_RQ_CHECK_OUT` when set.
    #[test]
    fn ray_query_driver_check_scene_matches_across_backends() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut cw = Cwbvh8ComputeBackend::new(&rd);
        let mut rq = WgpuRayQueryBackend::new(&rd);

        let floor = make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]);
        let plate = make_quad_tris(0.8, 0.0, [0.0, 1.0, 0.0]);
        let mut scene = GpuSceneContract::new();
        let (m_floor, m_plate) = (scene.alloc_mesh_id(), scene.alloc_mesh_id());
        let mat = scene.alloc_material_id();
        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.8, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(m_floor, floor.clone(), None));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(m_plate, plate.clone(), None));
        let (i_floor, i_a, i_b) = (scene.alloc_instance_id(), scene.alloc_instance_id(), scene.alloc_instance_id());
        let xf_a0 = Mat4::from_translation(Vec3::new(6.0, 1.8, 0.0));
        let xf_a1 = Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0));
        let xf_b = Mat4::from_translation(Vec3::new(-1.6, 1.0, 0.8))
            * Mat4::from_rotation_z(0.35);
        scene.upsert_instance(i_floor, m_floor, mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_a, m_plate, mat, xf_a0, GPU_INSTANCE_MOVING_CASTER);
        scene.upsert_instance(i_b, m_plate, mat, xf_b, 0);

        // 8x8 grid of down rays from y=3.6, 8x8 grid of up "shadow" rays from the floor,
        // and 64 slanted rays; the second half uses terminate-on-first-hit.
        let mut rays = Vec::new();
        for k in 0..192u32 {
            let (gx, gy) = ((k % 8) as f32, ((k / 8) % 8) as f32);
            let x = -3.0 + 6.0 * (gx + 0.5) / 8.0;
            let z = -3.0 + 6.0 * (gy + 0.5) / 8.0;
            let (o, d) = match k / 64 {
                0 => ([x, 3.6, z], [0.0, -1.0, 0.0]),
                1 => ([x * 0.5, 0.001, z * 0.5], [0.0, 1.0, 0.0]),
                _ => ([x, 3.0, 5.0], [-0.1 * x, -0.55, -0.83]),
            };
            let dl = Vec3::from_array(d).normalize();
            rays.push(RayQueryDesc {
                origin_tmin: [o[0], o[1], o[2], 1e-4],
                dir_tmax: [dl.x, dl.y, dl.z, 100.0],
                flags_mask_tag: [u32::from(k % 2 == 1), 0xFF, 0, k],
            });
        }

        let run = |cw: &mut Cwbvh8ComputeBackend, rq: &mut WgpuRayQueryBackend, scene: &mut GpuSceneContract| {
            cw.sync_scene(scene).unwrap();
            rq.sync_scene(scene).unwrap();
            (cw.trace_rays(&rays).unwrap(), rq.trace_rays(&rays).unwrap())
        };
        let (c0, r0) = run(&mut cw, &mut rq, &mut scene);
        assert!(scene.set_instance_transform(i_a, xf_a1));
        let (c1, r1) = run(&mut cw, &mut rq, &mut scene);

        let compare = |c: &[RayHitResult], r: &[RayHitResult]| {
            for (i, (a, b)) in c.iter().zip(r).enumerate() {
                assert_eq!(a.is_hit(), b.is_hit(), "ray {i} hit/miss differs");
                if a.is_hit() && rays[i].flags_mask_tag[0] == 0 {
                    assert!((a.pos_t[3] - b.pos_t[3]).abs() < 1e-3, "ray {i} t differs");
                }
            }
        };
        let hw = rq.is_ray_query_supported();
        if hw {
            compare(&c0, &r0);
            compare(&c1, &r1);
        }
        let hits0 = c0.iter().filter(|h| h.is_hit()).count();
        let hits1 = c1.iter().filter(|h| h.is_hit()).count();
        assert_ne!(hits0, 0);
        assert_ne!(c0.iter().map(|h| h.is_hit()).collect::<Vec<_>>(), c1.iter().map(|h| h.is_hit()).collect::<Vec<_>>(),
            "moving instance A must change some answers");
        println!("[RQ-check] hw_ray_query={hw} rays={} hits before move={hits0} after={hits1}", rays.len());

        if let Ok(path) = std::env::var("RAYS_HOUSE_RQ_CHECK_OUT") {
            let tri_json = |t: &[GpuPathTriangle]| {
                t.iter()
                    .map(|t| format!("[[{},{},{}],[{},{},{}],[{},{},{}]]", t.p0[0], t.p0[1], t.p0[2], t.p1[0], t.p1[1], t.p1[2], t.p2[0], t.p2[1], t.p2[2]))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let m34 = |m: Mat4| {
                let r = m.transpose().to_cols_array();
                format!("[{}]", r[..12].iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(","))
            };
            let hits = |h: &[RayHitResult]| {
                h.iter()
                    .map(|h| if h.is_hit() { format!("{{\"t\":{:.5},\"instance\":{}}}", h.pos_t[3], h.normal_inst[3].to_bits()) } else { "null".into() })
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let ray_json = rays
                .iter()
                .map(|r| format!("{{\"o\":[{},{},{}],\"d\":[{},{},{}],\"tmin\":{},\"tmax\":{},\"terminate_on_first_hit\":{}}}",
                    r.origin_tmin[0], r.origin_tmin[1], r.origin_tmin[2], r.dir_tmax[0], r.dir_tmax[1], r.dir_tmax[2],
                    r.origin_tmin[3], r.dir_tmax[3], r.flags_mask_tag[0] == 1))
                .collect::<Vec<_>>()
                .join(",\n  ");
            let json = format!(
                "{{\n\"about\":\"Rays House ray-query driver check. Non-indexed float32x3 triangles, all OPAQUE, cull mask 0xFF. Transforms are row-major 3x4 (VkTransformMatrixKHR). Hits for terminate_on_first_hit rays: only hit/miss is meaningful. 'instance' = instanceCustomIndex (== instance slot). Step 2 moves instance 1 with a TLAS update (no BLAS rebuild).\",\n\
\"blas\":{{\"floor\":[{}],\"plate\":[{}]}},\n\
\"instances_step1\":[{{\"blas\":\"floor\",\"custom_index\":0,\"transform\":{}}},{{\"blas\":\"plate\",\"custom_index\":1,\"transform\":{}}},{{\"blas\":\"plate\",\"custom_index\":2,\"transform\":{}}}],\n\
\"instances_step2_change\":{{\"custom_index\":1,\"transform\":{}}},\n\
\"rays\":[\n  {}\n],\n\"expected_step1\":[{}],\n\"expected_step2\":[{}],\n\"cross_checked_on_hw_ray_query\":{}\n}}\n",
                tri_json(&floor), tri_json(&plate), m34(Mat4::IDENTITY), m34(xf_a0), m34(xf_b), m34(xf_a1),
                ray_json, hits(&c0), hits(&c1), hw
            );
            std::fs::write(&path, json).expect("write RQ check scene");
        }
    }

    fn fixture_camera() -> DirectLightingConfig {
        DirectLightingConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 2.2, 4.2),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_radians: 50.0_f32.to_radians(),
                aspect_ratio: 1.0,
                aperture: 0.0,
                focus_dist: 4.0,
            },
            width: 32,
            height: 32,
            shadow_bias: 1e-3,
            ambient_sky: [0.01, 0.01, 0.01],
        }
    }

    #[inline]
    fn luma(px: [f32; 4]) -> f32 {
        0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
    }

    #[test]
    fn four_k_dispatch_and_128mib_bounds_are_respected() {
        let (wx, wy) = compute_image_dispatch_dims(3840, 2160);
        assert_eq!((wx, wy), (480, 270));
        assert!(wx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && wy <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);

        let (bx, by) = compute_2d_dispatch_dims(3840 * 2160, 64);
        assert!(bx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && by <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
        assert!((bx as u64) * (by as u64) * 64 >= (3840 * 2160) as u64);
    }

    /// Runs the 3 Milestone-1 shadow fixtures on BOTH `Cwbvh8ComputeBackend` and `WgpuRayQueryBackend`
    /// on hardware Apple Silicon Metal, verifying lit-vs-occluded linear HDR values & backend identity.
    #[test]
    fn dual_backends_pass_all_3_milestone1_shadow_fixtures_on_metal() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut cwbvh_backend = Cwbvh8ComputeBackend::new(&rd);
        let mut rq_backend = WgpuRayQueryBackend::new(&rd);

        assert!(
            cwbvh_backend.is_hardware_accelerated(),
            "Cwbvh8ComputeBackend must run on hardware Metal"
        );
        assert_eq!(cwbvh_backend.kind(), RayBackendKind::ComputeCwbvh8);

        // On Apple Silicon Metal (`wgpu 30.0.2`), `EXPERIMENTAL_RAY_QUERY` should be supported!
        let rq_expected_kind = if rq_backend.is_ray_query_supported() {
            RayBackendKind::WgpuRayQuery
        } else {
            RayBackendKind::ComputeCwbvh8
        };
        assert_eq!(rq_backend.kind(), rq_expected_kind);
        println!(
            "[Milestone-1] Cwbvh8Compute={:?} (hw={}), WgpuRayQuery={:?} (rq_supported={}, fallback={:?})",
            cwbvh_backend.kind(),
            cwbvh_backend.is_hardware_accelerated(),
            rq_backend.kind(),
            rq_backend.is_ray_query_supported(),
            rq_backend.fallback_reason()
        );

        let cfg = fixture_camera();
        let center_idx = (cfg.height as usize / 2) * cfg.width as usize + (cfg.width as usize / 2);

        // --------------------------------------------------------------------
        // Fixture (a): Analytic Point Light + Moving Blocker
        // --------------------------------------------------------------------
        {
            let mut scene = GpuSceneContract::new();
            let floor_mesh = scene.alloc_mesh_id();
            let blocker_mesh = scene.alloc_mesh_id();
            let floor_mat = scene.alloc_material_id();
            let blocker_mat = scene.alloc_material_id();
            let floor_inst = scene.alloc_instance_id();
            let blocker_inst = scene.alloc_instance_id();
            let light_id = scene.alloc_light_id();

            scene.upsert_material(
                floor_mat,
                GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
            );
            scene.upsert_material(
                blocker_mat,
                GpuMaterialDesc::pbr([0.2, 0.2, 0.25], 0.7, 0.0),
            );
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                floor_mesh,
                make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                blocker_mesh,
                make_quad_tris(0.8, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                blocker_inst,
                blocker_mesh,
                blocker_mat,
                Mat4::from_translation(Vec3::new(6.0, 1.8, 0.0)), // Off to side -> UNOCCLUDED
                GPU_INSTANCE_MOVING_CASTER,
            );
            scene.upsert_light(ContractLightEntry {
                id: light_id,
                light: RaysHouseLight {
                    pos_radius: [0.0, 3.6, 0.0, 0.1],
                    color_power: [32.0, 30.0, 28.0, 30.0],
                    dir_kind: [0.0, -1.0, 0.0, 0.0],
                },
                tri_vertices: None,
                source_instance: None,
            });

            let s0_c = cwbvh_backend.sync_scene(&mut scene).unwrap();
            let s0_r = rq_backend.sync_scene(&mut scene).unwrap();
            assert!(s0_c.blas_rebuilt && s0_r.blas_rebuilt);

            let out_lit_c = cwbvh_backend.render_direct_lit_hdr(&cfg).unwrap();
            let out_lit_r = rq_backend.render_direct_lit_hdr(&cfg).unwrap();
            assert_eq!(
                out_lit_c.telemetry.backend_used,
                RayBackendKind::ComputeCwbvh8
            );
            assert_eq!(out_lit_r.telemetry.backend_used, rq_expected_kind);

            // Second sync without changes: zero BLAS rebuilds & zero bytes uploaded!
            let s_noop = cwbvh_backend.sync_scene(&mut scene).unwrap();
            assert!(!s_noop.blas_rebuilt && !s_noop.tlas_updated && s_noop.bytes_uploaded == 0);

            // Move blocker directly between light (0, 3.6, 0) and floor center (0, 0, 0)
            // Must update TLAS ONLY with ZERO BLAS rebuilds!
            assert!(scene.set_instance_transform(
                blocker_inst,
                Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0))
            ));
            let s1_c = cwbvh_backend.sync_scene(&mut scene).unwrap();
            let s1_r = rq_backend.sync_scene(&mut scene).unwrap();
            assert!(!s1_c.blas_rebuilt && s1_c.tlas_updated);
            assert!(!s1_r.blas_rebuilt && s1_r.tlas_updated);

            let out_occ_c = cwbvh_backend.render_direct_lit_hdr(&cfg).unwrap();
            let out_occ_r = rq_backend.render_direct_lit_hdr(&cfg).unwrap();

            let lit_luma_c = luma(out_lit_c.linear_hdr_rgba32f[center_idx]);
            let occ_luma_c = luma(out_occ_c.linear_hdr_rgba32f[center_idx]);
            let lit_luma_r = luma(out_lit_r.linear_hdr_rgba32f[center_idx]);
            let occ_luma_r = luma(out_occ_r.linear_hdr_rgba32f[center_idx]);

            assert!(
                lit_luma_c > 0.35 && occ_luma_c < 0.03,
                "Cwbvh8 lit={lit_luma_c} occ={occ_luma_c}"
            );
            assert!(
                lit_luma_r > 0.35 && occ_luma_r < 0.03,
                "WgpuRayQuery lit={lit_luma_r} occ={occ_luma_r}"
            );
            assert!((lit_luma_c - lit_luma_r).abs() < 0.05);
            assert!((occ_luma_c - occ_luma_r).abs() < 0.01);
        }

        // --------------------------------------------------------------------
        // Fixture (b): Emissive Panel (No Point Lights)
        // --------------------------------------------------------------------
        {
            let mut scene = GpuSceneContract::new();
            let floor_mesh = scene.alloc_mesh_id();
            let panel_mesh = scene.alloc_mesh_id();
            let blocker_mesh = scene.alloc_mesh_id();
            let floor_mat = scene.alloc_material_id();
            let panel_mat = scene.alloc_material_id();
            let blocker_mat = scene.alloc_material_id();

            scene.upsert_material(
                floor_mat,
                GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
            );
            scene.upsert_material(
                panel_mat,
                GpuMaterialDesc::emissive([1.0, 0.9, 0.7], [14.0, 11.0, 8.0], 1.0),
            );
            scene.upsert_material(blocker_mat, GpuMaterialDesc::pbr([0.1, 0.1, 0.1], 0.9, 0.0));

            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                floor_mesh,
                make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                panel_mesh,
                make_quad_tris(0.9, 0.0, [0.0, -1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                blocker_mesh,
                make_quad_tris(1.2, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));

            let floor_inst = scene.alloc_instance_id();
            let panel_inst = scene.alloc_instance_id();
            let blocker_inst = scene.alloc_instance_id();
            scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                panel_inst,
                panel_mesh,
                panel_mat,
                Mat4::from_translation(Vec3::new(0.0, 3.0, 0.0)),
                0,
            );
            scene.upsert_instance(
                blocker_inst,
                blocker_mesh,
                blocker_mat,
                Mat4::from_translation(Vec3::new(8.0, 1.5, 0.0)),
                GPU_INSTANCE_MOVING_CASTER,
            );
            let emitted_lights = scene.register_emissive_mesh_lights(panel_inst, [14.0, 11.0, 8.0]);
            assert_eq!(emitted_lights.len(), 2);

            cwbvh_backend.sync_scene(&mut scene).unwrap();
            rq_backend.sync_scene(&mut scene).unwrap();
            let lit_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let lit_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            scene.set_instance_transform(
                blocker_inst,
                Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0)),
            );
            cwbvh_backend.sync_scene(&mut scene).unwrap();
            rq_backend.sync_scene(&mut scene).unwrap();
            let occ_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let occ_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            assert!(
                lit_c > 0.45 && occ_c < 0.03,
                "Emissive Cwbvh8 lit={lit_c} occ={occ_c}"
            );
            assert!(
                lit_r > 0.45 && occ_r < 0.03,
                "Emissive WgpuRayQuery lit={lit_r} occ={occ_r}"
            );
            assert!((lit_c - lit_r).abs() < 0.05);
        }

        // --------------------------------------------------------------------
        // Fixture (c): SoftwareOmm64 Alpha Cutout Shadow Filtering
        // --------------------------------------------------------------------
        {
            let build_omm_scene = |mask: SoftwareOmm64| {
                let mut scene = GpuSceneContract::new();
                let floor_mesh = scene.alloc_mesh_id();
                let leaf_mesh = scene.alloc_mesh_id();
                let floor_mat = scene.alloc_material_id();
                let leaf_mat = scene.alloc_material_id();
                scene.upsert_material(
                    floor_mat,
                    GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
                );
                scene.upsert_material(leaf_mat, GpuMaterialDesc::pbr([0.1, 0.5, 0.1], 0.6, 0.0));
                scene.upsert_mesh(ContractMeshAsset::from_triangles(
                    floor_mesh,
                    make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
                    None,
                ));
                let leaf_tris = make_quad_tris(1.0, 0.0, [0.0, 1.0, 0.0]);
                scene.upsert_mesh(ContractMeshAsset::from_triangles(
                    leaf_mesh,
                    leaf_tris,
                    Some(vec![mask, mask]),
                ));
                let fi = scene.alloc_instance_id();
                let li = scene.alloc_instance_id();
                scene.upsert_instance(fi, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
                // Placed directly between light (0, 3.6, 0) and floor center (0, 0, 0)
                scene.upsert_instance(
                    li,
                    leaf_mesh,
                    leaf_mat,
                    Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0)),
                    GPU_INSTANCE_CUTOUT_OMM,
                );
                let lid = scene.alloc_light_id();
                scene.upsert_light(ContractLightEntry {
                    id: lid,
                    light: RaysHouseLight {
                        pos_radius: [0.0, 3.6, 0.0, 0.1],
                        color_power: [32.0, 32.0, 32.0, 32.0],
                        dir_kind: [0.0, -1.0, 0.0, 0.0],
                    },
                    tri_vertices: None,
                    source_instance: None,
                });
                scene
            };

            let mut scene_transp = build_omm_scene(SoftwareOmm64::all_transparent());
            cwbvh_backend.sync_scene(&mut scene_transp).unwrap();
            rq_backend.sync_scene(&mut scene_transp).unwrap();
            let transp_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let transp_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            let mut scene_opaque = build_omm_scene(SoftwareOmm64::all_opaque());
            cwbvh_backend.sync_scene(&mut scene_opaque).unwrap();
            rq_backend.sync_scene(&mut scene_opaque).unwrap();
            let opaque_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let opaque_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            assert!(
                transp_c > 0.35 && opaque_c < 0.03,
                "OMM Cwbvh8 transparent={transp_c} opaque={opaque_c}"
            );
            assert!(
                transp_r > 0.35 && opaque_r < 0.03,
                "OMM WgpuRayQuery transparent={transp_r} opaque={opaque_r}"
            );
            assert!((transp_c - transp_r).abs() < 0.05);
            assert!((opaque_c - opaque_r).abs() < 0.01);
            println!(
                "[Milestone-1 OMM] Cwbvh8(transp={transp_c:.4}, opaque={opaque_c:.4}) | WgpuRayQuery(transp={transp_r:.4}, opaque={opaque_r:.4})"
            );
        }
    }

    #[test]
    fn cwbvh8_tet_cage_f_inv_hits_deformed_mesh_without_blas_rebuild() {
        use crate::arbor_nanite_gpu::{TetCageDeformed, TetCageRestBind};

        let rd = WgpuRenderDevice::new_or_fallback();
        let mut backend = Cwbvh8ComputeBackend::new(&rd);

        let mut scene = GpuSceneContract::new();
        let mesh_id = scene.alloc_mesh_id();
        let mat_id = scene.alloc_material_id();
        let inst_id = scene.alloc_instance_id();

        let rest_cage = TetCageRestBind {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
        };
        // Quad resting at y = 0.0
        scene.upsert_material(mat_id, GpuMaterialDesc::pbr([0.5, 0.8, 0.5], 0.5, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_tet_rest_pose(
            mesh_id,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            rest_cage,
            None,
        ));
        scene.upsert_instance(inst_id, mesh_id, mat_id, Mat4::IDENTITY, 0);

        let s0 = backend.sync_scene(&mut scene).unwrap();
        assert!(s0.blas_rebuilt);

        // Deform tet cage vertically by +2.5 m (NO BLAS rebuild!)
        let deformed_cage = TetCageDeformed {
            v: [
                [0.0, 2.5, 0.0, 1.0],
                [1.0, 2.5, 0.0, 1.0],
                [0.0, 3.5, 0.0, 1.0],
                [0.0, 2.5, 1.0, 1.0],
            ],
        };
        assert!(scene.set_instance_tet_deformed(inst_id, deformed_cage));
        let s1 = backend.sync_scene(&mut scene).unwrap();
        assert!(!s1.blas_rebuilt && s1.tlas_updated);

        let hits = backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 5.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 100.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(hits[0].is_hit());
        assert!(
            (hits[0].pos_t[1] - 2.5).abs() < 1e-3,
            "expected deformed hit at y=2.5 via F^-1 without BLAS rebuild, got y={}",
            hits[0].pos_t[1]
        );

        // Also verify WgpuRayQueryBackend::trace_rays on an opaque mesh
        let mut rq_backend = WgpuRayQueryBackend::new(&rd);
        let mut static_scene = GpuSceneContract::new();
        let m2 = static_scene.alloc_mesh_id();
        let mat2 = static_scene.alloc_material_id();
        let i2 = static_scene.alloc_instance_id();
        static_scene.upsert_material(mat2, GpuMaterialDesc::pbr([0.8, 0.4, 0.2], 0.5, 0.0));
        static_scene.upsert_mesh(ContractMeshAsset::from_triangles(
            m2,
            make_quad_tris(2.0, 1.25, [0.0, 1.0, 0.0]),
            None,
        ));
        static_scene.upsert_instance(i2, m2, mat2, Mat4::IDENTITY, 0);
        rq_backend.sync_scene(&mut static_scene).unwrap();
        let rq_hits = rq_backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 5.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 100.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(rq_hits[0].is_hit());
        assert!((rq_hits[0].pos_t[1] - 1.25).abs() < 1e-3);
    }

    #[test]
    fn raytraced_causal_gaussian_splats_cast_shadows_and_reflect_on_metal() {
        use crate::PerspectiveCamera3D;
        use crate::gaussian_causal_splats::{
            CausalFieldUniforms, CausalGaussianSplatPipeline, CausalMaterialKind, CausalSplatAnchor,
        };
        use bevy_math::Quat;

        let rd = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = rd.device().zip(rd.queue()) else {
            assert!(!cfg!(target_os = "macos"), "Metal hardware required");
            return;
        };
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        assert!(backend.is_hardware_accelerated());

        // Glossy metallic floor at y=0, overhead point light at (0, 4.0, 0)
        let mut scene = GpuSceneContract::new();
        let floor_mesh = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let floor_inst = scene.alloc_instance_id();
        let light_id = scene.alloc_light_id();

        scene.upsert_material(
            floor_mat,
            GpuMaterialDesc::pbr([0.85, 0.85, 0.88], 0.12, 0.20),
        );
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_mesh,
            make_quad_tris(5.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_light(ContractLightEntry {
            id: light_id,
            light: RaysHouseLight {
                pos_radius: [0.0, 4.0, 0.0, 0.15],
                color_power: [45.0, 42.0, 40.0, 40.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        backend.sync_scene(&mut scene).unwrap();

        let cfg = DirectLightingConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 1.6, 3.6),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_radians: 45.0_f32.to_radians(),
                aspect_ratio: 1.0,
                aperture: 0.0,
                focus_dist: 3.6,
            },
            width: 32,
            height: 32,
            shadow_bias: 1e-3,
            ambient_sky: [0.01, 0.01, 0.015],
        };
        let center_idx = (cfg.height as usize / 2) * cfg.width as usize + (cfg.width as usize / 2);

        // 1. Baseline unoccluded glossy floor (no splats)
        let out_lit = backend.render_direct_lit_hdr(&cfg).unwrap();
        let lit_luma = luma(out_lit.linear_hdr_rgba32f[center_idx]);
        assert!(
            lit_luma > 0.25,
            "expected lit glossy floor luma > 0.25, got {lit_luma}"
        );

        // 2. Advect CausalGaussianSplats on Metal under wind/gravity so they move between light & floor,
        //    pack via CausalSplatBvhBridge (WGSL_PACK_RELEASABLE_CAUSAL_SPLATS), and sync into BVH8
        let splat_pipe = CausalGaussianSplatPipeline::new(device);
        let mut bridge = CausalSplatBvhBridge::new(device);

        // Place splat cluster slightly left of center and advect +X into (0, 2.0, 0) to occlude center shadow ray
        let mut seed_splats = Vec::new();
        let mut anchors = Vec::new();
        for iz in -1..=1 {
            for ix in -1..=1 {
                let p = Vec3::new(-0.35 + ix as f32 * 0.25, 2.0, iz as f32 * 0.25);
                seed_splats.push(CausalGaussianSplat::new(
                    p,
                    Vec3::new(7.0, 0.0, 0.0),
                    Vec3::new(0.45, 0.35, 0.45),
                    Quat::IDENTITY,
                    [0.2, 0.75, 0.25],
                    0.96,
                    CausalMaterialKind::Foliage,
                    0.85,
                    0.1,
                    0.1,
                ));
                anchors.push(CausalSplatAnchor::free());
            }
        }
        let field_u = CausalFieldUniforms {
            dt: 0.05,
            time: 0.1,
            splat_count: seed_splats.len() as u32,
            shockwave_count: 0,
            wind_dir_gust: [7.0, 0.0, 0.0, 0.0],
            wind_vortex_center_omega: [0.0, 0.0, 0.0, 0.0],
            fluid_current_vel_level: [0.0, 0.0, 0.0, -10.0],
            gravity_stretch: [0.0, 0.0, 0.0, 0.05],
            scale_clamp: [0.1, 1.5, 2.0, 0.0],
            ..Default::default()
        };
        let mut pcam = PerspectiveCamera3D::new(cfg.camera.origin, 45.0, 1.0);
        pcam.look_at(cfg.camera.target, Vec3::Y);
        let advected = splat_pipe
            .execute_frame(
                device,
                queue,
                &seed_splats,
                &anchors,
                &field_u,
                &pcam,
                32,
                32,
            )
            .expect("GPU splat advection must succeed");
        // Verify splats actually advected +X toward x=0
        let avg_x = advected
            .advected_splats
            .iter()
            .map(|s| s.position().x)
            .sum::<f32>()
            / advected.advected_splats.len() as f32;
        assert!(
            avg_x > -0.1,
            "splats must advect toward x=0, got avg_x={avg_x}"
        );

        let pack_u = CausalSplatBvhPackUniforms::from_cameras(
            &pcam,
            &pcam,
            cfg.width,
            cfg.height,
            advected.advected_splats.len() as u32,
            field_u.dt,
        );
        backend
            .sync_causal_splats_with_bridge(&mut bridge, &advected.advected_splats, &pack_u)
            .expect("BVH8 splat sync must succeed");

        let out_occ = backend.render_direct_lit_hdr(&cfg).unwrap();
        let occ_luma = luma(out_occ.linear_hdr_rgba32f[center_idx]);
        assert!(
            occ_luma < lit_luma * 0.5,
            "advected RelightableCausalSplat48 BVH8 must cast real RT shadow (occ={occ_luma:.4} vs lit={lit_luma:.4})"
        );

        // 3. Verify Beer-Lambert partial transmittance with a semi-transparent Smoke splat (opacity = 0.45)
        let smoke_splat = vec![RelightableCausalSplat48::new(
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.65, 0.4, 0.65),
            0.45,
            [0.5, 0.5, 0.55],
            Vec3::Y,
            0.9,
            0.0,
            0.0,
            0.0,
            0,
            [0.0, 0.0, 0.0],
            0,
            0,
            CausalMaterialKind::Smoke,
        )];
        backend
            .sync_relightable_causal_splats(&smoke_splat)
            .unwrap();
        let out_semi = backend.render_direct_lit_hdr(&cfg).unwrap();
        let semi_luma = luma(out_semi.linear_hdr_rgba32f[center_idx]);
        assert!(
            semi_luma > occ_luma + 0.05 && semi_luma < lit_luma * 0.85,
            "semi-transparent Smoke splat must transmit partial Beer-Lambert attenuation (occ={occ_luma:.4}, semi={semi_luma:.4}, lit={lit_luma:.4})"
        );

        // 4. Verify glossy reflection: place a bright glowing red/orange RelightableCausalSplat48
        //    along the floor center's reflection vector: cam=(0,1.6,3.6) -> floor=(0,0,0) -> refl_dir = normalize(0, 1.6, -3.6)
        //    At t_refl = 2.0 along refl_dir, position = (0, 0.81, -1.83), completely outside the overhead shadow cone!
        let refl_dir = Vec3::new(0.0, 1.6, -3.6).normalize();
        let refl_pos = refl_dir * 2.0;
        let refl_splat = vec![RelightableCausalSplat48::new(
            refl_pos,
            Quat::IDENTITY,
            Vec3::new(0.7, 0.7, 0.7),
            0.95,
            [1.0, 0.15, 0.05],
            -refl_dir,
            0.35,
            0.0,
            0.2,
            0.0,
            0,
            [6.0, 0.6, 0.1],
            0,
            0,
            CausalMaterialKind::Debris,
        )];
        backend.sync_relightable_causal_splats(&refl_splat).unwrap();
        let out_refl = backend.render_direct_lit_hdr(&cfg).unwrap();
        let lit_r = out_lit.linear_hdr_rgba32f[center_idx][0];
        let refl_r = out_refl.linear_hdr_rgba32f[center_idx][0];
        assert!(
            refl_r > lit_r + 0.4,
            "glossy floor must reflect RelightableCausalSplat48 red radiance (refl_r={refl_r:.4} vs baseline_r={lit_r:.4})"
        );

        // 5. Verify trace_rays hits RelightableCausalSplat48 BVH8 leaf directly
        let splat_rays = backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [refl_pos.x, refl_pos.y + 3.0, refl_pos.z, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 20.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(
            splat_rays[0].is_hit(),
            "trace_rays must intersect RelightableCausalSplat48 BVH8"
        );
        assert_eq!(
            splat_rays[0].bary_prim_leaf[3].to_bits(),
            1,
            "expected LEAF_GAUSSIAN_SPLAT_48"
        );
        println!(
            "[Moonshot-4 RT Splats on Metal] lit_luma={lit_luma:.4} occ_luma={occ_luma:.4} semi_luma={semi_luma:.4} | glossy_refl_red: base={lit_r:.4} -> refl={refl_r:.4}"
        );
    }

    #[test]
    fn fixed_binding_table_steady_state_and_invalidation() {
        let mut table = FixedBindingTable::<3>::new();
        let initial = [
            BindingResourceKey::new(1, 1, 256),
            BindingResourceKey::new(2, 1, 1024),
            BindingResourceKey::new(3, 1, 4096),
        ];
        assert!(table.sync_if_dirty(&initial));
        for _ in 0..8 {
            assert!(!table.sync_if_dirty(&initial));
        }
        let s = table.stats();
        assert_eq!(s.bind_group_rebuilds, 1);
        assert_eq!(s.hits, 8);

        // Buffer resize invalidates immediately.
        let resized = [
            initial[0],
            BindingResourceKey::new(2, 1, 2048),
            initial[2],
        ];
        assert!(table.sync_if_dirty(&resized));
        assert!(!table.sync_if_dirty(&resized));

        // Generation bump invalidates immediately.
        let gen_bump = [
            BindingResourceKey::new(1, 2, 256),
            resized[1],
            resized[2],
        ];
        assert!(table.sync_if_dirty(&gen_bump));

        // Buffer replacement (resource_id change) invalidates immediately.
        let replaced = [
            gen_bump[0],
            gen_bump[1],
            BindingResourceKey::new(99, 1, 4096),
        ];
        assert!(table.sync_if_dirty(&replaced));

        let final_stats = table.stats();
        assert_eq!(final_stats.bind_group_rebuilds, 4);
        assert_eq!(final_stats.hits, 9);
    }

    #[test]
    fn cwbvh8_backend_reuses_bind_groups_and_rebuilds_on_resize_metal() {
        let rd = WgpuRenderDevice::new_or_fallback();
        if !rd.is_hardware_accelerated() {
            return;
        }
        let mut scene = GpuSceneContract::new();
        let mesh = scene.alloc_mesh_id();
        let mat = scene.alloc_material_id();
        let inst = scene.alloc_instance_id();
        let light_id = scene.alloc_light_id();

        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.5, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(inst, mesh, mat, Mat4::IDENTITY, 0);
        scene.upsert_light(ContractLightEntry {
            id: light_id,
            light: RaysHouseLight {
                pos_radius: [0.0, 4.0, 0.0, 0.1],
                color_power: [2.0, 2.0, 2.0, 1.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });

        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        backend.sync_scene(&mut scene).unwrap();

        let cfg_small = DirectLightingConfig {
            width: 8,
            height: 8,
            ..Default::default()
        };
        let _ = backend.dispatch_direct_lit_resident(&cfg_small).unwrap();
        let after_first_lit = backend.binding_stats();
        assert_eq!(after_first_lit.bind_group_rebuilds, 1);

        // Steady-state frames reuse cached lit_bg with 0 redundant rebuilds.
        for _ in 0..5 {
            let _ = backend.dispatch_direct_lit_resident(&cfg_small).unwrap();
        }
        let after_steady_lit = backend.binding_stats();
        assert_eq!(
            after_steady_lit.bind_group_rebuilds, after_first_lit.bind_group_rebuilds,
            "steady-state dispatches must trigger 0 bind-group rebuilds"
        );
        assert_eq!(after_steady_lit.hits, after_first_lit.hits + 5);

        // Steady-state trace_rays reuses cached trace_bg with 0 redundant rebuilds.
        let one_ray = [RayQueryDesc {
            origin_tmin: [0.0, 2.0, 0.0, 1e-4],
            dir_tmax: [0.0, -1.0, 0.0, 10.0],
            flags_mask_tag: [0, 0xFF, 0, 0],
        }];
        let hit0 = backend.trace_rays(&one_ray).unwrap();
        assert!(hit0[0].is_hit());
        let after_first_trace = backend.binding_stats();
        assert_eq!(after_first_trace.bind_group_rebuilds, 2);

        for _ in 0..4 {
            let h = backend.trace_rays(&one_ray).unwrap();
            assert!(h[0].is_hit());
        }
        let after_steady_trace = backend.binding_stats();
        assert_eq!(
            after_steady_trace.bind_group_rebuilds, after_first_trace.bind_group_rebuilds,
            "steady-state trace_rays must trigger 0 bind-group rebuilds"
        );
        assert_eq!(after_steady_trace.hits, after_first_trace.hits + 4);

        // Grow output resolution so hdr_buf reallocates (generation + capacity_bytes change).
        let cfg_big = DirectLightingConfig {
            width: 32,
            height: 32,
            ..Default::default()
        };
        let out_big = backend.render_direct_lit_hdr(&cfg_big).unwrap();
        assert_eq!(out_big.linear_hdr_rgba32f.len(), 32 * 32);
        let after_resize = backend.binding_stats();
        assert_eq!(
            after_resize.bind_group_rebuilds,
            after_steady_trace.bind_group_rebuilds + 1,
            "resizing hdr_buf must immediately rebuild lit_bg"
        );
    }

    #[test]
    fn webgpu_eight_storage_buffer_limit_verified_on_strict_default_limits_device() {
        let count_storage = |src: &str| src.matches("var<storage").count() as u32;
        let cw_trace_src = format!(
            "{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL}\n{WGSL_CWBVH8_TRACE_BATCH_COMPUTE}"
        );
        let cw_lit_src = format!(
            "{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL}\n{WGSL_CWBVH8_DIRECT_LIT_COMPUTE}"
        );
        let rq_trace_src = format!(
            "{WGSL_RAY_QUERY_COMMON}\n{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_RAY_QUERY_BINDINGS_AND_FUNCS}\n{WGSL_RAY_QUERY_TRACE_BATCH_COMPUTE}"
        );
        let rq_lit_src = format!(
            "{WGSL_RAY_QUERY_COMMON}\n{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_RAY_QUERY_BINDINGS_AND_FUNCS}\n{WGSL_RAY_QUERY_DIRECT_LIT_COMPUTE}"
        );

        assert_eq!(count_storage(&cw_trace_src), CWBVH8_TRACE_STORAGE_BUFFER_COUNT);
        assert_eq!(count_storage(&cw_lit_src), CWBVH8_LIT_STORAGE_BUFFER_COUNT);
        assert_eq!(count_storage(&rq_trace_src), RAY_QUERY_TRACE_STORAGE_BUFFER_COUNT);
        assert_eq!(count_storage(&rq_lit_src), RAY_QUERY_LIT_STORAGE_BUFFER_COUNT);
        assert!(CWBVH8_TRACE_STORAGE_BUFFER_COUNT <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE);
        assert!(CWBVH8_LIT_STORAGE_BUFFER_COUNT <= WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE);

        // Request a strict WebGPU-core-limits device (max_storage_buffers_per_shader_stage == 8).
        let rd = WgpuRenderDevice::new_or_fallback();
        let Some(adapter) = rd.adapter() else {
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(
            strict_limits.max_storage_buffers_per_shader_stage,
            WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE
        );
        let (dev, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rh_strict_webgpu_8_storage_test_dev"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict WebGPU default-limits device must initialize");

        let mut backend = Cwbvh8ComputeBackend::from_device_queue(Some(dev), Some(q));
        assert!(backend.is_hardware_accelerated());

        let mut scene = GpuSceneContract::new();
        let mesh = scene.alloc_mesh_id();
        let mat = scene.alloc_material_id();
        let inst = scene.alloc_instance_id();
        let light = scene.alloc_light_id();
        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.7, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh,
            make_quad_tris(3.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(inst, mesh, mat, Mat4::IDENTITY, 0);
        scene.upsert_light(ContractLightEntry {
            id: light,
            light: RaysHouseLight {
                pos_radius: [0.0, 3.0, 0.0, 0.1],
                color_power: [24.0, 24.0, 24.0, 24.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        backend.sync_scene(&mut scene).unwrap();

        let hits = backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 2.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 10.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(hits[0].is_hit());

        let out = backend.render_direct_lit_hdr(&fixture_camera()).unwrap();
        assert_eq!(out.linear_hdr_rgba32f.len(), 32 * 32);
    }

    #[test]
    fn four_k_tile_chunk_plan_under_128mib_and_bit_exact_parity() {
        // 1. 4K rh_trace_surf (24 B/px = 199 MiB) chunks cleanly under 128 MiB.
        let plan_4k_24 = plan_image_tile_chunks(3840, 2160, 24, MAX_SAFE_STORAGE_BINDING_BYTES)
            .expect("4K 24B/px plan must succeed");
        assert!(plan_4k_24.tiles.len() >= 2);
        assert!(plan_4k_24.max_tile_bytes <= MAX_SAFE_STORAGE_BINDING_BYTES);
        let covered_4k: u64 = plan_4k_24
            .tiles
            .iter()
            .map(|t| {
                assert!(t.binding_bytes <= MAX_SAFE_STORAGE_BINDING_BYTES);
                assert!(t.workgroups[0] <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
                assert!(t.workgroups[1] <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
                u64::from(t.width) * u64::from(t.height)
            })
            .sum();
        assert_eq!(covered_4k, 3840 * 2160);

        // 2. 8K RGBA32F (16 B/px = 530.8 MiB) chunks cleanly under 128 MiB.
        let plan_8k_16 = plan_image_tile_chunks(7680, 4320, 16, MAX_SAFE_STORAGE_BINDING_BYTES)
            .expect("8K 16B/px plan must succeed");
        assert!(plan_8k_16.tiles.len() >= 4);
        assert!(plan_8k_16.max_tile_bytes <= MAX_SAFE_STORAGE_BINDING_BYTES);
        let covered_8k: u64 = plan_8k_16
            .tiles
            .iter()
            .map(|t| u64::from(t.width) * u64::from(t.height))
            .sum();
        assert_eq!(covered_8k, 7680 * 4320);

        // 3. Odd dimensions with tiny binding cap (forces 2D tiling) have exact non-overlapping coverage.
        let plan_odd = plan_image_tile_chunks(37, 29, 16, 2048).expect("odd 2D tile plan");
        assert!(plan_odd.tiles.len() > 4);
        let mut mask = vec![0u32; 37 * 29];
        for tile in &plan_odd.tiles {
            assert!(tile.binding_bytes <= 2048);
            for dy in 0..tile.height {
                for dx in 0..tile.width {
                    let idx = ((tile.origin_y + dy) * 37 + (tile.origin_x + dx)) as usize;
                    mask[idx] += 1;
                }
            }
        }
        assert!(mask.iter().all(|&c| c == 1), "tiles must cover every pixel exactly once");

        // 4. Live GPU bit-exact parity: single-tile vs multi-tile on BOTH backends.
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut cw = Cwbvh8ComputeBackend::new(&rd);
        let mut rq = WgpuRayQueryBackend::new(&rd);

        let mut scene = GpuSceneContract::new();
        let floor_mesh = scene.alloc_mesh_id();
        let box_mesh = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let box_mat = scene.alloc_material_id();
        scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.85, 0.82, 0.78], 0.75, 0.0));
        scene.upsert_material(box_mat, GpuMaterialDesc::pbr([0.2, 0.45, 0.8], 0.3, 0.1));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_mesh,
            make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            box_mesh,
            make_quad_tris(0.9, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        let fi = scene.alloc_instance_id();
        let bi = scene.alloc_instance_id();
        scene.upsert_instance(fi, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(
            bi,
            box_mesh,
            box_mat,
            Mat4::from_translation(Vec3::new(0.25, 1.4, -0.15)),
            0,
        );
        let lid = scene.alloc_light_id();
        scene.upsert_light(ContractLightEntry {
            id: lid,
            light: RaysHouseLight {
                pos_radius: [0.5, 3.6, 0.4, 0.1],
                color_power: [34.0, 31.0, 28.0, 30.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        cw.sync_scene(&mut scene).unwrap();
        rq.sync_scene(&mut scene).unwrap();

        let mut cfg = fixture_camera();
        cfg.width = 37;
        cfg.height = 29;

        let assert_bit_exact = |label: &str, a: &[[f32; 4]], b: &[[f32; 4]]| {
            assert_eq!(a.len(), b.len(), "{label} length mismatch");
            for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
                for c in 0..4 {
                    assert_eq!(
                        pa[c].to_bits(),
                        pb[c].to_bits(),
                        "{label} pixel {i} channel {c} differs: {} vs {}",
                        pa[c],
                        pb[c]
                    );
                }
            }
        };

        let cw_single = cw
            .render_direct_lit_hdr_with_binding_limit(&cfg, MAX_SAFE_STORAGE_BINDING_BYTES)
            .unwrap();
        let cw_tiled = cw
            .render_direct_lit_hdr_with_binding_limit(&cfg, 4096)
            .unwrap();
        assert_eq!(cw_single.telemetry.dispatch_workgroups[2], 1);
        assert!(cw_tiled.telemetry.dispatch_workgroups[2] > 1);
        assert_bit_exact(
            "Cwbvh8ComputeBackend",
            &cw_single.linear_hdr_rgba32f,
            &cw_tiled.linear_hdr_rgba32f,
        );

        let rq_single = rq
            .render_direct_lit_hdr_with_binding_limit(&cfg, MAX_SAFE_STORAGE_BINDING_BYTES)
            .unwrap();
        let rq_tiled = rq
            .render_direct_lit_hdr_with_binding_limit(&cfg, 4096)
            .unwrap();
        assert_eq!(rq_single.telemetry.dispatch_workgroups[2], 1);
        assert!(rq_tiled.telemetry.dispatch_workgroups[2] > 1);
        assert_bit_exact(
            "WgpuRayQueryBackend",
            &rq_single.linear_hdr_rgba32f,
            &rq_tiled.linear_hdr_rgba32f,
        );
    }

    #[test]
    fn ray_query_backend_is_single_device_first_and_lazy_fallback() {
        let rd = WgpuRenderDevice::new_or_fallback();

        // 1. On the shared render_device: if it supports EXPERIMENTAL_RAY_QUERY, fallback is NEVER initialized.
        let mut rq_shared = WgpuRayQueryBackend::new(&rd);
        assert!(
            !rq_shared.has_fallback_initialized(),
            "WgpuRayQueryBackend::new must never eagerly build Cwbvh8ComputeBackend"
        );
        if rq_shared.is_ray_query_supported() {
            let strict = WgpuRayQueryBackend::try_new_strict(&rd);
            assert!(strict.is_ok(), "try_new_strict must succeed when render_device has RAY_QUERY");
            let mut scene = GpuSceneContract::new();
            let mesh = scene.alloc_mesh_id();
            let mat = scene.alloc_material_id();
            let inst = scene.alloc_instance_id();
            scene.upsert_material(mat, GpuMaterialDesc::pbr([0.7, 0.7, 0.7], 0.5, 0.0));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                mesh,
                make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_instance(inst, mesh, mat, Mat4::IDENTITY, 0);
            rq_shared.sync_scene(&mut scene).unwrap();
            let _ = rq_shared
                .trace_rays(&[RayQueryDesc {
                    origin_tmin: [0.0, 2.0, 0.0, 1e-4],
                    dir_tmax: [0.0, -1.0, 0.0, 10.0],
                    flags_mask_tag: [0, 0xFF, 0, 0],
                }])
                .unwrap();
            assert!(
                !rq_shared.has_fallback_initialized(),
                "hardware ray-query path must never initialize compute fallback"
            );
        }

        // 2. On a device WITHOUT EXPERIMENTAL_RAY_QUERY: never spawns a second device,
        //    try_from_device_queue_strict returns RayQueryUnsupported, and fallback is lazy.
        let Some(adapter) = rd.adapter() else {
            return;
        };
        let (dev_no_rq, q_no_rq) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rh_no_rq_single_device_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("default device without RAY_QUERY must initialize");

        let strict_err = WgpuRayQueryBackend::try_from_device_queue_strict(
            Some(dev_no_rq.clone()),
            Some(q_no_rq.clone()),
        );
        assert!(
            matches!(strict_err, Err(RayBackendError::RayQueryUnsupported(_))),
            "strict constructor must return RayQueryUnsupported when device lacks EXPERIMENTAL_RAY_QUERY"
        );

        let mut rq_lazy =
            WgpuRayQueryBackend::from_device_queue(Some(dev_no_rq), Some(q_no_rq), true);
        assert!(!rq_lazy.is_ray_query_supported());
        assert!(rq_lazy.fallback_reason().is_some());
        assert!(!rq_lazy.has_fallback_initialized());
        assert_eq!(rq_lazy.resident_storage_bytes(), 0);

        // First fallback call lazily initializes Cwbvh8ComputeBackend on the SAME device.
        let mut scene = GpuSceneContract::new();
        let mesh = scene.alloc_mesh_id();
        let mat = scene.alloc_material_id();
        let inst = scene.alloc_instance_id();
        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.5, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(inst, mesh, mat, Mat4::IDENTITY, 0);
        rq_lazy.sync_scene(&mut scene).unwrap();
        assert!(rq_lazy.has_fallback_initialized());
        let hits = rq_lazy
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 2.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 10.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(hits[0].is_hit());
    }

    #[test]
    fn transform_only_sync_skips_full_aux_slab_reupload_and_bounds_hdr_binding() {
        use crate::arbor_nanite_gpu::{TetCageDeformed, TetCageRestBind};
        use crate::gaussian_causal_splats::CausalMaterialKind;
        use bevy_math::Quat;

        let rd = WgpuRenderDevice::new_or_fallback();
        if !rd.is_hardware_accelerated() {
            return;
        }
        let mut backend = Cwbvh8ComputeBackend::new(&rd);

        // Attach 64 static relightable splats (3,072 B in aux_slab).
        let static_splats: Vec<RelightableCausalSplat48> = (0..64)
            .map(|i| {
                RelightableCausalSplat48::new(
                    Vec3::new(10.0 + i as f32 * 0.1, 2.0, 0.0),
                    Quat::IDENTITY,
                    Vec3::splat(0.1),
                    0.8,
                    [0.5, 0.5, 0.5],
                    Vec3::Y,
                    0.5,
                    0.0,
                    0.0,
                    0.0,
                    0,
                    [0.0; 3],
                    0,
                    0,
                    CausalMaterialKind::Foliage,
                )
            })
            .collect();
        backend
            .sync_relightable_causal_splats(&static_splats)
            .unwrap();

        // 1. Rigid-body transform-only update (0 tets): must upload ONLY instances (0 B to aux_slab).
        let mut rigid_scene = GpuSceneContract::new();
        let mesh = rigid_scene.alloc_mesh_id();
        let mat = rigid_scene.alloc_material_id();
        let inst = rigid_scene.alloc_instance_id();
        rigid_scene.upsert_material(mat, GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.6, 0.0));
        rigid_scene.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        rigid_scene.upsert_instance(inst, mesh, mat, Mat4::IDENTITY, 0);
        backend.sync_scene(&mut rigid_scene).unwrap();

        assert!(rigid_scene.set_instance_transform(inst, Mat4::from_translation(Vec3::Y)));
        let xf_stats = backend.sync_scene(&mut rigid_scene).unwrap();
        assert!(!xf_stats.blas_rebuilt && xf_stats.tlas_updated);
        assert_eq!(
            xf_stats.bytes_uploaded,
            std::mem::size_of::<GpuInstanceRecord>() as u64,
            "transform-only rigid update must NOT re-upload aux_slab (splats)"
        );

        // 2. Tet-cage transform-only update: must upload ONLY instances + 64 B tet subrange.
        let mut tet_scene = GpuSceneContract::new();
        let tmesh = tet_scene.alloc_mesh_id();
        let tmat = tet_scene.alloc_material_id();
        let tinst = tet_scene.alloc_instance_id();
        let rest_cage = TetCageRestBind {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
        };
        tet_scene.upsert_material(tmat, GpuMaterialDesc::pbr([0.5, 0.8, 0.5], 0.5, 0.0));
        tet_scene.upsert_mesh(ContractMeshAsset::from_tet_rest_pose(
            tmesh,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            rest_cage,
            None,
        ));
        tet_scene.upsert_instance(tinst, tmesh, tmat, Mat4::IDENTITY, 0);
        backend.sync_scene(&mut tet_scene).unwrap();

        let deformed = TetCageDeformed {
            v: [
                [0.0, 2.5, 0.0, 1.0],
                [1.0, 2.5, 0.0, 1.0],
                [0.0, 3.5, 0.0, 1.0],
                [0.0, 2.5, 1.0, 1.0],
            ],
        };
        assert!(tet_scene.set_instance_tet_deformed(tinst, deformed));
        let tet_stats = backend.sync_scene(&mut tet_scene).unwrap();
        assert!(!tet_stats.blas_rebuilt && tet_stats.tlas_updated);
        assert_eq!(
            tet_stats.bytes_uploaded,
            std::mem::size_of::<GpuInstanceRecord>() as u64 + 64,
            "tet-only transform update must write only the 64 B tet subrange, not the 3 KB splat slab"
        );
        let hit = backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 5.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 100.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(hit[0].is_hit() && (hit[0].pos_t[1] - 2.5).abs() < 1e-3);

        // 3. Tightening tile binding limit must invalidate cached lit_bg to rebind bounded BufferBinding::size.
        let cfg = DirectLightingConfig {
            width: 32,
            height: 32,
            ..Default::default()
        };
        let _ = backend
            .render_direct_lit_hdr_with_binding_limit(&cfg, MAX_SAFE_STORAGE_BINDING_BYTES)
            .unwrap();
        let before_tight = backend.binding_stats().bind_group_rebuilds;
        let _ = backend
            .render_direct_lit_hdr_with_binding_limit(&cfg, 4096)
            .unwrap();
        let after_tight = backend.binding_stats().bind_group_rebuilds;
        assert_eq!(
            after_tight,
            before_tight + 1,
            "tightening bound_hdr_bytes must invalidate lit_bg cache and rebind bounded HDR range"
        );
    }

    /// Pre-optimization brute-force CPU oracle over `GpuSceneSnapshot` for parity & benchmarking.
    fn trace_snapshot_cpu_bruteforce_oracle(
        snap: &GpuSceneSnapshot,
        ray: &RayQueryDesc,
    ) -> RayHitResult {
        let ro = Vec3::new(ray.origin_tmin[0], ray.origin_tmin[1], ray.origin_tmin[2]);
        let rd = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
        let t_min = ray.origin_tmin[3];
        let mut best_t = ray.dir_tmax[3];
        let any_hit = (ray.flags_mask_tag[0] & 1) != 0;
        let mut best: Option<(u32, u32, f32, f32, Vec3, u32)> = None;

        for (ii, inst) in snap.instances.iter().enumerate() {
            let mut local_ro = inst.world_to_local.transform_point(ro);
            let mut local_rd = inst.world_to_local.transform_vector(rd);
            let leaf_kind = HeterogeneousLeafKind::from_bits(inst.leaf_kind);
            if leaf_kind == HeterogeneousLeafKind::TetRestPoseFInv
                && let Some(tet) = snap.tet_rest_transforms.get(inst.tet_offset as usize)
                && let Some((tro, trd)) = tet.transform_ray(local_ro, local_rd)
            {
                local_ro = tro;
                local_rd = trd;
            }
            let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0;
            let start = inst.tri_offset as usize;
            let end = (start + inst.tri_count as usize).min(snap.cwbvh_tris.len());
            for (rel_ti, tri) in snap.cwbvh_tris[start..end].iter().enumerate() {
                if let Some((t, bu, bv)) =
                    intersect_tri_bary(local_ro, local_rd, tri, t_min, best_t)
                {
                    let bw = 1.0 - bu - bv;
                    if use_omm
                        && let Some(&omm) =
                            snap.cwbvh_omm_masks.get(inst.omm_offset as usize + rel_ti)
                        && !eval_software_omm_cpu(omm, [bw, bu, bv])
                    {
                        continue;
                    }
                    let n0 = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
                    let n1 = Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
                    let n2 = Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);
                    let ln = (n0 * bw + n1 * bu + n2 * bv).normalize_or_zero();
                    let w2l_m3 = Mat3::from_cols(
                        Vec3::new(
                            inst.world_to_local.rows[0][0],
                            inst.world_to_local.rows[1][0],
                            inst.world_to_local.rows[2][0],
                        ),
                        Vec3::new(
                            inst.world_to_local.rows[0][1],
                            inst.world_to_local.rows[1][1],
                            inst.world_to_local.rows[2][1],
                        ),
                        Vec3::new(
                            inst.world_to_local.rows[0][2],
                            inst.world_to_local.rows[1][2],
                            inst.world_to_local.rows[2][2],
                        ),
                    );
                    let wn = (w2l_m3.transpose() * ln).normalize_or_zero();
                    best_t = t;
                    best = Some((ii as u32, rel_ti as u32, bu, bv, wn, inst.leaf_kind));
                    if any_hit {
                        break;
                    }
                }
            }
            if any_hit && best.is_some() {
                break;
            }
        }

        let Some((inst_slot, prim_idx, bu, bv, wn, leaf_kind)) = best else {
            return RayHitResult::miss();
        };
        let mat = snap.materials[snap.instances[inst_slot as usize].material_slot as usize];
        let world_p = ro + rd * best_t;
        RayHitResult {
            pos_t: [world_p.x, world_p.y, world_p.z, best_t],
            normal_inst: [wn.x, wn.y, wn.z, f32::from_bits(inst_slot)],
            bary_prim_leaf: [bu, bv, f32::from_bits(prim_idx), f32::from_bits(leaf_kind)],
            albedo_roughness: [
                mat.albedo_opacity[0],
                mat.albedo_opacity[1],
                mat.albedo_opacity[2],
                mat.pbr_params[0],
            ],
        }
    }

    fn make_tessellated_uv_sphere(rings: usize, sectors: usize, radius: f32) -> Vec<GpuPathTriangle> {
        let mut tris = Vec::with_capacity(rings * sectors * 2);
        let sphere_pt = |r: usize, s: usize| -> (Vec3, Vec3) {
            let theta = std::f32::consts::PI * (r as f32 / rings as f32);
            let phi = std::f32::consts::TAU * (s as f32 / sectors as f32);
            let n = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
            (n * radius, n)
        };
        for r in 0..rings {
            for s in 0..sectors {
                let (p00, n00) = sphere_pt(r, s);
                let (p10, n10) = sphere_pt(r + 1, s);
                let (p11, n11) = sphere_pt(r + 1, s + 1);
                let (p01, n01) = sphere_pt(r, s + 1);
                if r > 0 {
                    tris.push(GpuPathTriangle {
                        p0: [p00.x, p00.y, p00.z, 1.0],
                        p1: [p10.x, p10.y, p10.z, 1.0],
                        p2: [p01.x, p01.y, p01.z, 1.0],
                        n0: [n00.x, n00.y, n00.z, 0.0],
                        n1: [n10.x, n10.y, n10.z, 0.0],
                        n2: [n01.x, n01.y, n01.z, 0.0],
                        ..Default::default()
                    });
                }
                if r + 1 < rings {
                    tris.push(GpuPathTriangle {
                        p0: [p10.x, p10.y, p10.z, 1.0],
                        p1: [p11.x, p11.y, p11.z, 1.0],
                        p2: [p01.x, p01.y, p01.z, 1.0],
                        n0: [n10.x, n10.y, n10.z, 0.0],
                        n1: [n11.x, n11.y, n11.z, 0.0],
                        n2: [n01.x, n01.y, n01.z, 0.0],
                        ..Default::default()
                    });
                }
            }
        }
        tris
    }

    #[test]
    fn trace_snapshot_cpu_cwbvh8_matches_brute_force_oracle() {
        use crate::arbor_nanite_gpu::{TetCageDeformed, TetCageRestBind};

        let mut scene = GpuSceneContract::new();
        let mat_a = scene.alloc_material_id();
        let mat_b = scene.alloc_material_id();
        scene.upsert_material(mat_a, GpuMaterialDesc::pbr([0.8, 0.25, 0.2], 0.4, 0.0));
        scene.upsert_material(mat_b, GpuMaterialDesc::pbr([0.2, 0.7, 0.85], 0.2, 0.8));

        let sphere_mesh = scene.alloc_mesh_id();
        let sphere_tris = make_tessellated_uv_sphere(10, 14, 0.85);
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            sphere_mesh,
            sphere_tris,
            None,
        ));

        // Cutout OMM checkerboard quad
        let omm_mesh = scene.alloc_mesh_id();
        let omm_tris = make_quad_tris(1.5, 0.0, [0.0, 1.0, 0.0]);
        let omm_masks = vec![
            SoftwareOmm64 {
                words: [0xAAAA_5555, 0xAAAA_5555],
            };
            omm_tris.len()
        ];
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            omm_mesh,
            omm_tris,
            Some(omm_masks),
        ));

        // TetRestPoseFInv deformed instance
        let tet_mesh = scene.alloc_mesh_id();
        let rest_cage = TetCageRestBind {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
        };
        scene.upsert_mesh(ContractMeshAsset::from_tet_rest_pose(
            tet_mesh,
            make_quad_tris(1.2, 0.0, [0.0, 1.0, 0.0]),
            rest_cage,
            None,
        ));

        // Place rotated, non-uniformly scaled, and shared-BLAS instances
        for gx in -2..=2i32 {
            for gz in -2..=2i32 {
                let id = scene.alloc_instance_id();
                let xf = Mat4::from_translation(Vec3::new(
                    gx as f32 * 2.1,
                    ((gx * 3 + gz) as f32).sin() * 0.6,
                    gz as f32 * 2.1,
                )) * Mat4::from_rotation_y((gx + gz) as f32 * 0.45)
                    * Mat4::from_rotation_x(gx as f32 * 0.2)
                    * Mat4::from_scale(Vec3::new(0.85, 1.25, 0.95));
                scene.upsert_instance(
                    id,
                    sphere_mesh,
                    if (gx + gz) % 2 == 0 { mat_a } else { mat_b },
                    xf,
                    0,
                );
            }
        }
        let omm_inst = scene.alloc_instance_id();
        scene.upsert_instance(
            omm_inst,
            omm_mesh,
            mat_b,
            Mat4::from_translation(Vec3::new(0.0, 1.4, 0.0)) * Mat4::from_rotation_z(0.15),
            GPU_INSTANCE_CUTOUT_OMM,
        );
        let tet_inst = scene.alloc_instance_id();
        scene.upsert_instance(
            tet_inst,
            tet_mesh,
            mat_a,
            Mat4::from_translation(Vec3::new(1.0, -0.5, 1.0)),
            0,
        );
        assert!(scene.set_instance_tet_deformed(
            tet_inst,
            TetCageDeformed {
                v: [
                    [0.0, 2.2, 0.0, 1.0],
                    [1.1, 2.2, 0.0, 1.0],
                    [0.0, 3.2, 0.0, 1.0],
                    [0.0, 2.2, 1.1, 1.0],
                ],
            },
        ));

        let mut snap = scene.compile_snapshot();
        // Verify node_count == 0 linear fallback works identically on one instance too.
        let mut snap_with_fallback = snap.clone();
        snap_with_fallback.instances[0].blas_node_count = 0;

        // Build deterministic mix of primary, grazing/axis-aligned, inside-box, and any_hit rays.
        let mut rays = Vec::with_capacity(640);
        let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for i in 0..512u32 {
            let (ro, rd) = if i < 256 {
                let px = (i % 16) as f32;
                let py = (i / 16) as f32;
                let u = ((px + 0.5) / 16.0) * 2.0 - 1.0;
                let v = 1.0 - ((py + 0.5) / 16.0) * 2.0;
                let o = Vec3::new(0.0, 4.5, 9.5);
                let d = Vec3::new(u * 0.75, v * 0.5 - 0.35, -1.0).normalize();
                (o, d)
            } else if i < 384 {
                // Axis-aligned rays (including exact zero components)
                let k = i - 256;
                let x = -4.5 + (k % 16) as f32 * 0.6;
                let z = -4.5 + (k / 16) as f32 * 1.2;
                match k % 3 {
                    0 => (Vec3::new(x, 6.0, z), Vec3::new(0.0, -1.0, 0.0)),
                    1 => (Vec3::new(-8.0, (k % 7) as f32 * 0.4 - 0.8, z), Vec3::new(1.0, 0.0, 0.0)),
                    _ => (Vec3::new(x, (k % 5) as f32 * 0.5 - 0.5, 8.0), Vec3::new(0.0, 0.0, -1.0)),
                }
            } else {
                let o = Vec3::new(
                    (next_f() - 0.5) * 12.0,
                    (next_f() - 0.5) * 6.0 + 1.0,
                    (next_f() - 0.5) * 12.0,
                );
                let d = Vec3::new(next_f() - 0.5, next_f() - 0.5, next_f() - 0.5).normalize_or_zero();
                (o, if d.length_squared() > 0.5 { d } else { Vec3::NEG_Z })
            };
            rays.push(RayQueryDesc {
                origin_tmin: [ro.x, ro.y, ro.z, 1e-4],
                dir_tmax: [rd.x, rd.y, rd.z, 100.0],
                flags_mask_tag: [0, 0xFF, 0, i],
            });
        }
        // Any-hit shadow rays
        for i in 0..128u32 {
            let mut r = rays[i as usize * 3];
            r.flags_mask_tag[0] = 1;
            rays.push(r);
        }

        let mut hit_count = 0usize;
        for (ri, ray) in rays.iter().enumerate() {
            let expected = trace_snapshot_cpu_bruteforce_oracle(&snap, ray);
            let actual = trace_snapshot_cpu(&snap, ray);
            assert_eq!(actual.is_hit(), expected.is_hit(), "ray {ri} hit/miss mismatch");
            if expected.is_hit() {
                hit_count += 1;
                let any_hit = (ray.flags_mask_tag[0] & 1) != 0;
                if any_hit {
                    assert!(
                        actual.pos_t[3] > ray.origin_tmin[3] && actual.pos_t[3] < ray.dir_tmax[3],
                        "ray {ri} any_hit t out of range"
                    );
                } else {
                    assert_eq!(actual.instance_slot(), expected.instance_slot(), "ray {ri} inst_slot mismatch");
                    assert_eq!(
                        actual.bary_prim_leaf[2].to_bits(),
                        expected.bary_prim_leaf[2].to_bits(),
                        "ray {ri} prim_idx mismatch"
                    );
                    assert_eq!(
                        actual.bary_prim_leaf[3].to_bits(),
                        expected.bary_prim_leaf[3].to_bits(),
                        "ray {ri} leaf_kind mismatch"
                    );
                    assert!(
                        (actual.pos_t[3] - expected.pos_t[3]).abs() < 1e-6,
                        "ray {ri} t mismatch: {} vs {}",
                        actual.pos_t[3],
                        expected.pos_t[3]
                    );
                    assert!((actual.bary_prim_leaf[0] - expected.bary_prim_leaf[0]).abs() < 1e-6);
                    assert!((actual.bary_prim_leaf[1] - expected.bary_prim_leaf[1]).abs() < 1e-6);
                    for c in 0..3 {
                        assert!(
                            (actual.normal_inst[c] - expected.normal_inst[c]).abs() < 1e-5,
                            "ray {ri} normal[{c}] mismatch: {} vs {}",
                            actual.normal_inst[c],
                            expected.normal_inst[c]
                        );
                    }
                }
            }
            // Verify blas_node_count == 0 linear fallback parity as well.
            let fb_exp = trace_snapshot_cpu_bruteforce_oracle(&snap_with_fallback, ray);
            let fb_act = trace_snapshot_cpu(&snap_with_fallback, ray);
            assert_eq!(fb_act.is_hit(), fb_exp.is_hit(), "fallback ray {ri} hit/miss mismatch");
            if fb_exp.is_hit() && (ray.flags_mask_tag[0] & 1) == 0 {
                assert_eq!(fb_act.instance_slot(), fb_exp.instance_slot());
                assert!((fb_act.pos_t[3] - fb_exp.pos_t[3]).abs() < 1e-6);
            }
        }
        assert!(hit_count > 100, "parity suite must exercise many hits, got {hit_count}");
        // Silence unused mut warning if snapshot isn't mutated further
        let _ = &mut snap;
    }

    #[test]
    fn trace_snapshot_cpu_parallel_axis_large_coords_no_cancellation() {
        use crate::rays_house::scene_contract::{GpuTransform3x4, SceneDirtyState};
        use crate::sexos_gpu::{Aabb3, Cwbvh8Node, TlasInstanceDesc};

        // Exact Codex P2 counterexample:
        // p.x = -8192, step.x = 0.03125 (2^-5), qlo_x = 5 => child min x = -8191.84375.
        // Ray lies exactly on the child's minimum X plane with local_rd.x = 0.
        // Old factored FMA `(qlo * (step * inv_rd)) + ((p - pad - ro) * inv_rd)` produced
        // t0x = 2048.0 instead of 0.0, culling the triangle hit at t = 1.0 for t_max = 100.0.
        let p_x = -8192.0_f32;
        let step_exp_x: u8 = (-5_i32 + 127) as u8; // 0.03125
        let step_x = f32::from_bits((step_exp_x as u32) << 23);
        assert_eq!(step_x, 0.03125_f32);
        let qlo_x: u8 = 5;
        let qhi_x: u8 = 69; // spans [-8191.84375, -8189.84375]
        let child_min_x = p_x + qlo_x as f32 * step_x;
        let child_max_x = p_x + qhi_x as f32 * step_x;
        assert_eq!(child_min_x, -8191.84375_f32);

        let mut node = Cwbvh8Node {
            p: [p_x, -1.0, -1.0],
            e: [step_exp_x, 120, 120], // step.y = step.z = 2^-7
            imask: 0,
            child_base_idx: 0,
            tri_base_idx: 0,
            ..Cwbvh8Node::default()
        };
        node.meta[0] = 0x20; // leaf with 1 triangle at tri_off = 0
        node.qlo_x[0] = qlo_x;
        node.qhi_x[0] = qhi_x;
        node.qlo_y[0] = 0;
        node.qhi_y[0] = 255;
        node.qlo_z[0] = 0;
        node.qhi_z[0] = 255;

        // Triangle perpendicular to +Z at z = 1.0 spanning x in [child_min_x - 0.5, child_min_x + 1.5], y in [-1, 1].
        let tri = GpuPathTriangle {
            p0: [child_min_x - 0.5, -1.0, 1.0, 1.0],
            p1: [child_min_x + 1.5, -1.0, 1.0, 1.0],
            p2: [child_min_x + 0.25, 1.0, 1.0, 1.0],
            n0: [0.0, 0.0, -1.0, 0.0],
            n1: [0.0, 0.0, -1.0, 0.0],
            n2: [0.0, 0.0, -1.0, 0.0],
            ..Default::default()
        };

        let id_xf = GpuTransform3x4::from_mat4(Mat4::IDENTITY);
        let snap = GpuSceneSnapshot {
            versions: SceneDirtyState::default(),
            instances: vec![GpuInstanceRecord {
                local_to_world: id_xf,
                prev_local_to_world: id_xf,
                world_to_local: id_xf,
                mesh_slot: 0,
                material_slot: 0,
                flags: 0,
                leaf_kind: 0,
                blas_node_offset: 0,
                blas_node_count: 1,
                tri_offset: 0,
                tri_count: 1,
                omm_offset: 0,
                tet_offset: 0,
                splat_or_prism_offset: 0,
                splat_or_prism_count: 0,
            }],
            instance_ids: vec![],
            instance_cull_masks: vec![0xFF],
            materials: vec![GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.5, 0.0)],
            lights: vec![],
            light_entries: vec![],
            light_remap: Default::default(),
            cwbvh_nodes: vec![node],
            cwbvh_tris: vec![tri],
            cwbvh_omm_masks: vec![],
            raw_tris: vec![tri],
            raw_omm_masks: vec![],
            tet_rest_transforms: vec![],
            gaussian_splats: vec![],
            holo_prisms: vec![],
            holo_bricks: vec![],
            mesh_slices: vec![],
            tlas_instances: vec![TlasInstanceDesc {
                instance_id: 0,
                mesh_id: 0,
                local_to_world: Mat4::IDENTITY,
                world_to_local: Mat4::IDENTITY,
                world_bounds: Aabb3 {
                    min: Vec3::new(child_min_x, -1.0, -1.0),
                    max: Vec3::new(child_max_x, 1.0, 2.0),
                },
                flags: 0,
            }],
        };

        // 1. Exact counterexample: parallel X on min plane, hit at t = 1.0, t_max = 100.0.
        let ray_min_plane = RayQueryDesc {
            origin_tmin: [child_min_x, 0.0, 0.0, 1e-4],
            dir_tmax: [0.0, 0.0, 1.0, 100.0],
            flags_mask_tag: [0, 0xFF, 0, 0],
        };
        let expected = trace_snapshot_cpu_bruteforce_oracle(&snap, &ray_min_plane);
        let actual = trace_snapshot_cpu(&snap, &ray_min_plane);
        assert!(expected.is_hit(), "oracle must hit triangle at t=1");
        assert!(
            actual.is_hit(),
            "parallel X ray on qlo_x plane at x={child_min_x} must not be culled"
        );
        assert!((actual.pos_t[3] - 1.0).abs() < 1e-6);

        // 2. Parallel X on max plane at large coords (must also hit).
        let ray_max_plane = RayQueryDesc {
            origin_tmin: [child_max_x, 0.0, 0.0, 1e-4],
            dir_tmax: [0.0, 0.0, 1.0, 100.0],
            flags_mask_tag: [0, 0xFF, 0, 1],
        };
        let mut max_snap = snap.clone();
        max_snap.cwbvh_tris[0] = GpuPathTriangle {
            p0: [child_max_x - 1.5, -1.0, 1.0, 1.0],
            p1: [child_max_x + 0.5, -1.0, 1.0, 1.0],
            p2: [child_max_x - 0.25, 1.0, 1.0, 1.0],
            n0: [0.0, 0.0, -1.0, 0.0],
            n1: [0.0, 0.0, -1.0, 0.0],
            n2: [0.0, 0.0, -1.0, 0.0],
            ..Default::default()
        };
        let hit_max = trace_snapshot_cpu(&max_snap, &ray_max_plane);
        assert!(hit_max.is_hit(), "parallel X ray on qhi_x plane must hit");
        assert!((hit_max.pos_t[3] - 1.0).abs() < 1e-6);

        // 3. Nearly parallel ray (just above old 1e-12 threshold) on min plane at x = -8191.84375.
        let ray_near_parallel = RayQueryDesc {
            origin_tmin: [child_min_x, 0.0, 0.0, 1e-4],
            dir_tmax: [1e-11, 0.0, 1.0, 100.0],
            flags_mask_tag: [0, 0xFF, 0, 2],
        };
        let exp_np = trace_snapshot_cpu_bruteforce_oracle(&snap, &ray_near_parallel);
        let act_np = trace_snapshot_cpu(&snap, &ray_near_parallel);
        assert!(exp_np.is_hit());
        assert!(
            act_np.is_hit(),
            "nearly-parallel ray (d.x=1e-11) on qlo_x plane at x={child_min_x} must not be culled"
        );
        assert!((act_np.pos_t[3] - exp_np.pos_t[3]).abs() < 1e-6);

        // 4. Parallel X ray strictly outside the slab must miss cleanly.
        let ray_outside = RayQueryDesc {
            origin_tmin: [child_min_x - 0.25, 0.0, 0.0, 1e-4],
            dir_tmax: [0.0, 0.0, 1.0, 100.0],
            flags_mask_tag: [0, 0xFF, 0, 3],
        };
        assert!(!trace_snapshot_cpu(&snap, &ray_outside).is_hit());

        // 5. Parallel Y and Z axes on large positive min planes (+8192.0) must also hit.
        let pos_p = 8192.0_f32;
        let pos_min = pos_p + qlo_x as f32 * step_x;
        let pos_max = pos_p + qhi_x as f32 * step_x;
        let mut y_snap = snap.clone();
        y_snap.cwbvh_nodes[0] = Cwbvh8Node {
            p: [-1.0, pos_p, -1.0],
            e: [120, step_exp_x, 120],
            ..y_snap.cwbvh_nodes[0]
        };
        y_snap.cwbvh_nodes[0].qlo_x[0] = 0;
        y_snap.cwbvh_nodes[0].qhi_x[0] = 255;
        y_snap.cwbvh_nodes[0].qlo_y[0] = qlo_x;
        y_snap.cwbvh_nodes[0].qhi_y[0] = qhi_x;
        y_snap.cwbvh_tris[0] = GpuPathTriangle {
            p0: [-1.0, pos_min - 0.5, 1.0, 1.0],
            p1: [1.0, pos_min - 0.5, 1.0, 1.0],
            p2: [0.0, pos_min + 1.5, 1.0, 1.0],
            n0: [0.0, 0.0, -1.0, 0.0],
            n1: [0.0, 0.0, -1.0, 0.0],
            n2: [0.0, 0.0, -1.0, 0.0],
            ..Default::default()
        };
        y_snap.tlas_instances[0].world_bounds = Aabb3 {
            min: Vec3::new(-1.0, pos_min, -1.0),
            max: Vec3::new(1.0, pos_max, 2.0),
        };
        let ray_y = RayQueryDesc {
            origin_tmin: [0.0, pos_min, 0.0, 1e-4],
            dir_tmax: [0.0, 0.0, 1.0, 100.0],
            flags_mask_tag: [0, 0xFF, 0, 4],
        };
        assert!(trace_snapshot_cpu(&y_snap, &ray_y).is_hit(), "parallel Y on +8192 qlo_y plane must hit");

        let mut z_snap = snap.clone();
        z_snap.cwbvh_nodes[0] = Cwbvh8Node {
            p: [-1.0, -1.0, pos_p],
            e: [120, 120, step_exp_x],
            ..z_snap.cwbvh_nodes[0]
        };
        z_snap.cwbvh_nodes[0].qlo_x[0] = 0;
        z_snap.cwbvh_nodes[0].qhi_x[0] = 255;
        z_snap.cwbvh_nodes[0].qlo_z[0] = qlo_x;
        z_snap.cwbvh_nodes[0].qhi_z[0] = qhi_x;
        z_snap.cwbvh_tris[0] = GpuPathTriangle {
            p0: [1.0, -1.0, pos_min - 0.5, 1.0],
            p1: [1.0, 1.0, pos_min - 0.5, 1.0],
            p2: [1.0, 0.0, pos_min + 1.5, 1.0],
            n0: [-1.0, 0.0, 0.0, 0.0],
            n1: [-1.0, 0.0, 0.0, 0.0],
            n2: [-1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        z_snap.tlas_instances[0].world_bounds = Aabb3 {
            min: Vec3::new(-1.0, -1.0, pos_min),
            max: Vec3::new(2.0, 1.0, pos_max),
        };
        let ray_z = RayQueryDesc {
            origin_tmin: [0.0, 0.0, pos_min, 1e-4],
            dir_tmax: [1.0, 0.0, 0.0, 100.0],
            flags_mask_tag: [0, 0xFF, 0, 5],
        };
        assert!(trace_snapshot_cpu(&z_snap, &ray_z).is_hit(), "parallel Z on +8192 qlo_z plane must hit");
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn bench_w14b_render_cwbvh8_trace_snapshot_cpu() {
        use std::hint::black_box;

        let mut scene = GpuSceneContract::new();
        let mat = scene.alloc_material_id();
        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.7, 0.7, 0.75], 0.5, 0.1));
        let mesh = scene.alloc_mesh_id();
        // ~512 triangles per UV sphere × 36 instances = 18,432 triangles
        let sphere_tris = make_tessellated_uv_sphere(16, 17, 0.7);
        scene.upsert_mesh(ContractMeshAsset::from_triangles(mesh, sphere_tris, None));
        for gx in 0..6i32 {
            for gz in 0..6i32 {
                let id = scene.alloc_instance_id();
                let xf = Mat4::from_translation(Vec3::new(
                    (gx as f32 - 2.5) * 2.2,
                    ((gx * 5 + gz) as f32 * 0.4).sin() * 0.5,
                    (gz as f32 - 2.5) * 2.2,
                )) * Mat4::from_rotation_y((gx + gz) as f32 * 0.3);
                scene.upsert_instance(id, mesh, mat, xf, 0);
            }
        }
        let snap = scene.compile_snapshot();

        // 32x32 = 1,024 camera rays spanning the 36-instance grid
        let mut rays = Vec::with_capacity(1024);
        for py in 0..32u32 {
            for px in 0..32u32 {
                let u = ((px as f32 + 0.5) / 32.0) * 2.0 - 1.0;
                let v = 1.0 - ((py as f32 + 0.5) / 32.0) * 2.0;
                let rd = Vec3::new(u * 0.85, v * 0.65 - 0.32, -1.0).normalize();
                rays.push(RayQueryDesc {
                    origin_tmin: [0.0, 5.0, 11.5, 1e-4],
                    dir_tmax: [rd.x, rd.y, rd.z, 100.0],
                    flags_mask_tag: [0, 0xFF, 0, py * 32 + px],
                });
            }
        }

        // Verify parity before timing
        let mut hits = 0usize;
        for r in &rays {
            let a = trace_snapshot_cpu(&snap, r);
            let b = trace_snapshot_cpu_bruteforce_oracle(&snap, r);
            assert_eq!(a.is_hit(), b.is_hit());
            if a.is_hit() {
                hits += 1;
                assert_eq!(a.instance_slot(), b.instance_slot());
                assert!((a.pos_t[3] - b.pos_t[3]).abs() < 1e-6);
            }
        }

        let t0 = Instant::now();
        let mut acc_before = 0.0_f64;
        for r in &rays {
            let h = trace_snapshot_cpu_bruteforce_oracle(black_box(&snap), black_box(r));
            acc_before += h.pos_t[3] as f64;
        }
        let before_ns = t0.elapsed().as_secs_f64() * 1e9 / rays.len() as f64;

        let fast_rounds = 40usize;
        let t1 = Instant::now();
        let mut acc_after = 0.0_f64;
        for _ in 0..fast_rounds {
            for r in &rays {
                let h = trace_snapshot_cpu(black_box(&snap), black_box(r));
                acc_after += h.pos_t[3] as f64;
            }
        }
        let after_ns = t1.elapsed().as_secs_f64() * 1e9 / (rays.len() * fast_rounds) as f64;
        black_box((acc_before, acc_after));

        let speedup = before_ns / after_ns.max(1e-3);
        let total_tris: u32 = snap.instances.iter().map(|i| i.tri_count).sum();
        println!(
            "[bench_w14b_render_cwbvh8_trace_snapshot_cpu] insts={} tris={} rays={} hits={}: BEFORE(brute)={before_ns:.1} ns/ray, AFTER(cwbvh8+tlas)={after_ns:.1} ns/ray, speedup={speedup:.1}x",
            snap.instances.len(),
            total_tris,
            rays.len(),
            hits
        );
        assert!(speedup >= 50.0, "expected >=50x speedup on multi-instance CWBVH8, got {speedup:.1}x");
    }
}
